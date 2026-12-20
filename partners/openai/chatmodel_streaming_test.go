package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/streamevents"
)

const responsesAPIBody = `{"id":"resp_1","model":"gpt-test","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}`

func TestChatModelBatch(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = w.Write([]byte(responsesAPIBody))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	outputs, err := model.Batch(t.Context(), [][]messages.Message{
		{messages.Human("one")},
		{messages.Human("two")},
	})
	if err != nil {
		t.Fatalf("Batch: %v", err)
	}
	if len(outputs) != 2 || outputs[0].Content != "ok" || outputs[1].Content != "ok" {
		t.Fatalf("outputs = %#v", outputs)
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("server calls = %d, want 2", got)
	}
}

func TestChatModelSchemasAndLLMType(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	if model.LLMType() != "openai-chat" {
		t.Fatalf("LLMType = %q, want openai-chat", model.LLMType())
	}
	out := model.OutputSchema()
	if out["type"] != "object" {
		t.Fatalf("OutputSchema = %#v", out)
	}
	in := model.InputSchema()
	if in["type"] != "array" {
		t.Fatalf("InputSchema = %#v", in)
	}
}

func TestChatModelEmptyResponseIsError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Gateways sometimes wrap errors in HTTP 200 bodies that decode into an
		// all-zero payload; Invoke must surface that loudly.
		_, _ = w.Write([]byte(`{}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	_, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "response parsed but empty") {
		t.Fatalf("expected empty-response error, got %v", err)
	}
}

func TestChatModelInvokeErrorEmitsErrorCallback(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusBadGateway)
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithMaxRetries(0),
	)
	_, err := model.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err == nil {
		t.Fatal("expected invoke error")
	}
	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events = %d, want 2 (start + error)", len(events))
	}
	if events[0].Kind != callbacks.EventChatModelStart || events[1].Kind != callbacks.EventChatModelError {
		t.Fatalf("events = %+v", events)
	}
	if events[1].Error == "" {
		t.Fatal("error event must carry the error message")
	}
}

func TestChatModelStreamErrorEmitsErrorCallback(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err == nil {
		if stream != nil {
			_ = stream.Close()
		}
		t.Fatal("expected stream construction error")
	}
	events := recorder.Events()
	if len(events) != 2 || events[1].Kind != callbacks.EventChatModelError {
		t.Fatalf("events = %+v", events)
	}
}

func TestChatModelCallbackMetadataPropagated(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(responsesAPIBody))
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	_, err := model.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithMetadata("request_id", "req-1"),
	)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	events := recorder.Events()
	if len(events) == 0 {
		t.Fatal("expected events")
	}
	if events[0].Metadata["request_id"] != "req-1" {
		t.Fatalf("metadata = %#v", events[0].Metadata)
	}
}

func TestOutputItemUnmarshalJSONError(t *testing.T) {
	// Valid JSON that cannot decode into an outputItem exercises the decode
	// error branch (note: json.Unmarshal rejects malformed JSON itself before
	// UnmarshalJSON runs, so the input must be well-formed).
	var item outputItem
	if err := json.Unmarshal([]byte(`"just a string"`), &item); err == nil {
		t.Fatal("expected unmarshal error")
	}
}

func TestResponseStreamNextCanceledContext(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.delta","delta":"hi"}`+"\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := stream.Next(ctx); err == nil {
		t.Fatal("expected context error")
	}
}

func TestResponseStreamMalformedEvent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {bad json}\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	_, _, err = stream.Next(t.Context())
	if err == nil || !strings.Contains(err.Error(), "decode openai stream event") {
		t.Fatalf("expected decode error, got %v", err)
	}
}

func TestResponseStreamRefusal(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			`data: {"type":"response.refusal.done","refusal":"cannot help with that"}`+"\n\n"+
				`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`+"\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	if len(chunk.ContentBlocks) != 1 {
		t.Fatalf("content blocks = %#v", chunk.ContentBlocks)
	}
	block := messages.BlockToMap(chunk.ContentBlocks[0])
	if block["type"] != "refusal" || block["refusal"] != "cannot help with that" {
		t.Fatalf("refusal block = %#v", block)
	}
}

// TestResponseStreamIgnoredEvents exercises the non-chunk branches: empty text
// deltas, unknown event types, and non-protocol output items are skipped.
func TestResponseStreamIgnoredEvents(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			`data: {"type":"response.output_text.delta","delta":""}`+"\n\n"+
				`data: {"type":"response.some_future_event","foo":1}`+"\n\n"+
				`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant"}}`+"\n\n"+
				`data: {"type":"response.output_text.delta","delta":"real"}`+"\n\n"+
				`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`+"\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	// Python parity: response.completed yields an unconditional terminal
	// chunk (base.py:5865-5889), so 'real' + the empty terminal chunk.
	if len(chunks) != 2 || chunks[0].Content != "real" || chunks[1].Content != "" {
		t.Fatalf("chunks = %#v, want 'real' + terminal chunk", chunks)
	}
}

func TestResponseStreamFailedEventWithoutMessage(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"type":"response.failed"}`+"\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	_, _, err = stream.Next(t.Context())
	if err == nil || err.Error() != "openai stream error" {
		t.Fatalf("expected generic stream error, got %v", err)
	}
}

// TestResponseStreamCompletedWithoutResponse covers response.completed events
// that carry no response payload while a text block is still open.
func TestResponseStreamCompletedWithoutResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			`data: {"type":"response.output_text.delta","output_index":0,"delta":"hi"}`+"\n\n"+
				`data: {"type":"response.completed"}`+"\n\n",
		)
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok || chunk.Content != "hi" {
		t.Fatalf("chunk = %+v ok=%v err=%v", chunk, ok, err)
	}
	// Python parity: completed yields the terminal chunk even without a
	// response payload or usage (base.py:5865-5889).
	terminal, ok, err := stream.Next(t.Context())
	if err != nil || !ok || terminal.Content != "" {
		t.Fatalf("terminal chunk = %+v ok=%v err=%v", terminal, ok, err)
	}
	if _, ok, err := stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected stream end, ok=%v err=%v", ok, err)
	}
	// The still-open text block must be finished before the message finish.
	endEvents := filterEvents(recorder.Events(), callbacks.EventChatModelEnd)
	if len(endEvents) != 1 {
		t.Fatalf("end events = %+v", endEvents)
	}
}

// TestResponseStreamFunctionCallWithoutArguments covers the empty-arguments
// path of streamToolCall.toToolCall.
func TestResponseStreamFunctionCallWithoutArguments(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			`data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_1","name":"noop","arguments":""}}`+"\n\n"+
				`data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_1","name":"noop","arguments":""}}`+"\n\n"+
				`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`+"\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	// Python parity (issue #1): a no-args call forwards as its start slice
	// only — the done item re-emits nothing (empty tail), assembly is the
	// consumer's merge job.
	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) != 2 {
		t.Fatalf("chunks = %d, want 2 (start slice + terminal): %+v", len(chunks), chunks)
	}
	slice := messages.BlockToMap(chunks[0].ContentBlocks[0])
	if slice["type"] != "tool_call_chunk" || slice["id"] != "call_1" || slice["name"] != "noop" {
		t.Fatalf("start slice = %#v", slice)
	}
}

func TestChatCompletionsStreamNextCanceledContext(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := stream.Next(ctx); err == nil {
		t.Fatal("expected context error")
	}
}

func TestChatCompletionsStreamMalformedEvent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {bad json}\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	_, _, err = stream.Next(t.Context())
	if err == nil || !strings.Contains(err.Error(), "decode openai chat completions stream event") {
		t.Fatalf("expected decode error, got %v", err)
	}
}

func TestChatCompletionsStreamInvalidToolCallArguments(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{bad json}\"}}]}}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	// The unparseable args slice is forwarded incrementally (#41257); the
	// stream ends there — flagging the args as an invalid tool call is the
	// consumer's parse job (Python's parse_partial_json in init_tool_calls),
	// never a re-assembly on [DONE] (issue #1).
	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	if block := messages.BlockToMap(chunk.ContentBlocks[0]); block["id"] != "call_1" || block["args"] != "{bad json}" {
		t.Fatalf("slice block = %#v", block)
	}
	if _, ok, err = stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected stream end, ok=%v err=%v", ok, err)
	}
}

// TestChatCompletionsStreamEOFWithoutDone covers the scanner-EOF path: the
// server closes the connection without a terminal [DONE] event, and non-data
// SSE lines (comments) and choice-less events are skipped along the way.
func TestChatCompletionsStreamEOFWithoutDone(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			": keep-alive comment\n\n"+
				"data: {\"choices\":[]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	// Python yields an empty chunk for every choices-less event (base.py:
	// 1698-1714) — the keepalive comment stays skipped, the {"choices":[]}
	// event yields an empty chunk, then the content chunk.
	empty, ok, err := stream.Next(t.Context())
	if err != nil || !ok || empty.Content != "" {
		t.Fatalf("empty chunk = %+v ok=%v err=%v", empty, ok, err)
	}
	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok || chunk.Content != "hi" {
		t.Fatalf("chunk = %+v ok=%v err=%v", chunk, ok, err)
	}
	if _, ok, err := stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected stream end after EOF, ok=%v err=%v", ok, err)
	}
	// A subsequent Next stays done.
	if _, ok, err := stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected stream to stay done, ok=%v err=%v", ok, err)
	}
}

func TestChatCompletionsStreamNon2xx(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "bad request", http.StatusBadRequest)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil {
		if stream != nil {
			_ = stream.Close()
		}
		t.Fatal("expected error for 400 response")
	}
}

func TestChatCompletionsStreamBadBaseURL(t *testing.T) {
	model := NewChatModel(
		modelconfig.WithBaseURL("://bad-url"),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil {
		if stream != nil {
			_ = stream.Close()
		}
		t.Fatal("expected request construction error")
	}
}

// TestChatCompletionsRequestSamplingParamsAndToolCalls locks the request
// mapping for temperature/max_tokens and for assistant messages that carry
// tool calls (the multi-turn function-calling shape).
func TestChatCompletionsRequestSamplingParamsAndToolCalls(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{"id":"x","model":"gpt-test","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithTemperature(0.7),
		modelconfig.WithMaxTokens(64),
	).WithChatCompletions()

	ai := messages.AI("let me search")
	ai.ToolCalls = []messages.ToolCall{{ID: "call_1", Name: "search", Args: map[string]any{"q": "hi"}}}
	_, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("search please"),
		ai,
		messages.Tool("call_1", "result"),
	})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	if gotBody["temperature"] != 0.7 {
		t.Fatalf("temperature = %v, want 0.7", gotBody["temperature"])
	}
	// Python parity: the Chat Completions wire key is max_completion_tokens
	// (base.py:3941-3942).
	if gotBody["max_completion_tokens"] != float64(64) {
		t.Fatalf("max_completion_tokens = %v, want 64", gotBody["max_completion_tokens"])
	}
	msgs, ok := gotBody["messages"].([]any)
	if !ok || len(msgs) != 3 {
		t.Fatalf("messages = %v", gotBody["messages"])
	}
	assistant, _ := msgs[1].(map[string]any)
	toolCalls, ok := assistant["tool_calls"].([]any)
	if !ok || len(toolCalls) != 1 {
		t.Fatalf("assistant tool_calls = %v", assistant["tool_calls"])
	}
	call, _ := toolCalls[0].(map[string]any)
	if call["id"] != "call_1" || call["type"] != "function" {
		t.Fatalf("tool call = %v", call)
	}
	fn, _ := call["function"].(map[string]any)
	if fn["name"] != "search" || fn["arguments"] != `{"q":"hi"}` {
		t.Fatalf("tool call function = %v", fn)
	}
}

// blockStartIndices returns the Index of every ContentBlockStart protocol
// event, in emission order.
func blockStartIndices(t *testing.T, recorder *callbacks.Recorder) []int {
	t.Helper()
	var indices []int
	for _, event := range filterEvents(recorder.Events(), callbacks.EventChatModelProtocol) {
		chunk, ok := event.Chunk.(streamevents.Event)
		if !ok || chunk.Event != streamevents.EventContentBlockStart {
			continue
		}
		indices = append(indices, chunk.Index)
	}
	return indices
}

// blockFinishes returns every ContentBlockFinish protocol event, in emission
// order.
func blockFinishes(t *testing.T, recorder *callbacks.Recorder) []streamevents.Event {
	t.Helper()
	var finishes []streamevents.Event
	for _, event := range filterEvents(recorder.Events(), callbacks.EventChatModelProtocol) {
		chunk, ok := event.Chunk.(streamevents.Event)
		if !ok || chunk.Event != streamevents.EventContentBlockFinish {
			continue
		}
		finishes = append(finishes, chunk)
	}
	return finishes
}

// protocolEvents returns every v3 protocol event, in emission order.
func protocolEvents(t *testing.T, recorder *callbacks.Recorder) []streamevents.Event {
	t.Helper()
	var out []streamevents.Event
	for _, event := range filterEvents(recorder.Events(), callbacks.EventChatModelProtocol) {
		chunk, ok := event.Chunk.(streamevents.Event)
		if !ok {
			continue
		}
		out = append(out, chunk)
	}
	return out
}

// TestResponseStreamToolCallDeltaProtocolSequence locks the #41257 wire shape
// for streamed function calls: a content-block-start skeleton carrying the
// call's id/name/index, content-block-delta events carrying ONLY the
// incremental args slices (tool-call-delta), and the late id/name/args riding
// content-block-finish.
func TestResponseStreamToolCallDeltaProtocolSequence(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"search","arguments":""}}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"q\":"}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"\"x\"}"}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"search","arguments":"{\"q\":\"x\"}"}}`+"\n\n"+
			sseCompleted,
	)
	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	for {
		if _, ok, err := stream.Next(t.Context()); err != nil {
			t.Fatalf("Next: %v", err)
		} else if !ok {
			break
		}
	}

	events := protocolEvents(t, recorder)
	type step struct {
		event streamevents.EventName
		index int
		block map[string]any
	}
	want := []step{
		{streamevents.EventMessageStart, 0, nil},
		{streamevents.EventContentBlockStart, 0, map[string]any{
			"type":  "tool_call_chunk",
			"id":    "call_1",
			"name":  "search",
			"args":  "",
			"index": 0,
		}},
		{streamevents.EventContentBlockDelta, 0, map[string]any{
			"type": "tool-call-delta",
			"args": `{"q":`,
		}},
		{streamevents.EventContentBlockDelta, 0, map[string]any{
			"type": "tool-call-delta",
			"args": `"x"}`,
		}},
		{streamevents.EventContentBlockFinish, 0, map[string]any{
			"type": "tool_call",
			"id":   "call_1",
			"name": "search",
			"args": map[string]any{"q": "x"},
		}},
		{streamevents.EventMessageFinish, 0, nil},
	}
	if len(events) != len(want) {
		t.Fatalf("protocol events: got %d want %d: %+v", len(events), len(want), events)
	}
	for i, w := range want {
		got := events[i]
		if got.Event != w.event || got.Index != w.index {
			t.Fatalf("event[%d]: got %s/%d want %s/%d", i, got.Event, got.Index, w.event, w.index)
		}
		switch got.Event {
		case streamevents.EventContentBlockStart, streamevents.EventContentBlockFinish:
			if got.Delta != nil {
				t.Fatalf("event[%d]: unexpected delta %+v", i, got.Delta)
			}
			m := messages.BlockToMap(got.Content)
			if m["type"] != w.block["type"] || m["id"] != w.block["id"] ||
				(w.block["name"] != nil && m["name"] != w.block["name"]) {
				t.Fatalf("event[%d] content: got %#v want %#v", i, m, w.block)
			}
			if got.Event == streamevents.EventContentBlockStart {
				// The skeleton must not carry an args payload (BlockToMap
				// drops empty args; either way args arrive only on deltas).
				if args, ok := m["args"].(string); ok && args != "" {
					t.Fatalf("event[%d] start must not carry args: %#v", i, m)
				}
			}
			if wantArgs, ok := w.block["args"].(map[string]any); ok && got.Event == streamevents.EventContentBlockFinish {
				// The finish carries the parsed late args (the assembled call).
				if !reflect.DeepEqual(m["args"], wantArgs) {
					t.Fatalf("event[%d] finish args: got %#v want %#v", i, m["args"], wantArgs)
				}
			}
		case streamevents.EventContentBlockDelta:
			if got.Content != nil {
				t.Fatalf("event[%d]: unexpected content %+v", i, got.Content)
			}
			m := messages.BlockToMap(got.Delta)
			if m["type"] != w.block["type"] || m["args"] != w.block["args"] {
				t.Fatalf("event[%d] delta: got %#v want %#v", i, m, w.block)
			}
			if _, hasID := m["id"]; hasID {
				t.Fatalf("event[%d] delta must not carry id: %#v", i, m)
			}
			if _, hasName := m["name"]; hasName {
				t.Fatalf("event[%d] delta must not carry name: %#v", i, m)
			}
		}
	}
}

// TestResponseStreamOutputIndexDriftToolCalls covers #41121: after several
// built-in tool calls the API reports a later output_index on an item's done
// events than on its added events. Each item's args and id must land on the
// content block the item started on, so block starts and finishes stay paired.
func TestResponseStreamOutputIndexDriftToolCalls(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_a","type":"function_call","call_id":"call_a","name":"alpha","arguments":""}}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_a","delta":"{\"x\":"}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_a","delta":"1}"}`+"\n\n"+
			// Done events below drift one index higher than the added events.
			`data: {"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_a","arguments":"{\"x\":1}"}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":1,"item":{"id":"fc_a","type":"function_call","call_id":"call_a","name":"alpha","arguments":"{\"x\":1}"}}`+"\n\n"+
			`data: {"type":"response.output_item.added","output_index":1,"item":{"id":"fc_b","type":"function_call","call_id":"call_b","name":"beta","arguments":""}}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_b","delta":"{\"y\":2}"}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":2,"item":{"id":"fc_b","type":"function_call","call_id":"call_b","name":"beta","arguments":"{\"y\":2}"}}`+"\n\n"+
			sseCompleted,
	)
	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	// Python parity (issue #1): the chunk stream is slice-only, so the test
	// plays the consumer — merging tool_call_chunk slices per index and
	// parsing the concatenated args — and asserts each item's call keeps its
	// own id and arguments despite the index drift on the done events.
	type mergedCall struct {
		id, name, args string
	}
	merged := make(map[int]*mergedCall)
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		if len(chunk.ToolCalls) != 0 {
			t.Fatalf("chunk must not carry assembled tool calls: %+v", chunk.ToolCalls)
		}
		for i, block := range chunk.ContentBlocks {
			m := messages.BlockToMap(block)
			if m["type"] != "tool_call_chunk" {
				continue
			}
			index := i
			switch v := m["index"].(type) {
			case int:
				index = v
			case float64:
				index = int(v)
			}
			call := merged[index]
			if call == nil {
				call = &mergedCall{}
				merged[index] = call
			}
			if id, _ := m["id"].(string); id != "" && call.id == "" {
				call.id = id
			}
			if name, _ := m["name"].(string); name != "" && call.name == "" {
				call.name = name
			}
			if args, _ := m["args"].(string); args != "" {
				call.args += args
			}
		}
	}
	var toolCalls []messages.ToolCall
	for _, index := range slices.Sorted(maps.Keys(merged)) {
		call := merged[index]
		parsed := messages.ToolCall{ID: call.id, Name: call.name, Args: map[string]any{}}
		if call.args != "" {
			if err := json.Unmarshal([]byte(call.args), &parsed.Args); err != nil {
				t.Fatalf("merge args %q: %v", call.args, err)
			}
		}
		toolCalls = append(toolCalls, parsed)
	}
	if len(toolCalls) != 2 {
		t.Fatalf("tool calls = %#v, want 2", toolCalls)
	}
	if toolCalls[0].ID != "call_a" || toolCalls[0].Name != "alpha" ||
		toolCalls[0].Args["x"] != float64(1) {
		t.Fatalf("tool call[0] = %#v, want call_a/alpha/{x:1}", toolCalls[0])
	}
	if toolCalls[1].ID != "call_b" || toolCalls[1].Name != "beta" ||
		toolCalls[1].Args["y"] != float64(2) {
		t.Fatalf("tool call[1] = %#v, want call_b/beta/{y:2}", toolCalls[1])
	}

	// Blocks must start and finish on the same index: item A on 0, item B on 1.
	if got, want := blockStartIndices(t, recorder), []int{0, 1}; !slices.Equal(got, want) {
		t.Fatalf("block start indices = %v, want %v", got, want)
	}
	finishes := blockFinishes(t, recorder)
	if len(finishes) != 2 {
		t.Fatalf("block finishes = %d, want 2: %+v", len(finishes), finishes)
	}
	wantFinishIDs := []string{"call_a", "call_b"}
	for i, finish := range finishes {
		if finish.Index != i {
			t.Fatalf("finish[%d] index = %d, want %d (items must finish on their first-seen output_index)", i, finish.Index, i)
		}
		if id := finish.Content.(messages.ToolCallBlock).ID; id != wantFinishIDs[i] {
			t.Fatalf("finish[%d] id = %q, want %q", i, id, wantFinishIDs[i])
		}
	}
}

// TestResponseStreamOutputIndexDriftReasoning mirrors the Python regression
// test for #41121: a reasoning item added at output_index 0 whose done event
// announces output_index 1, followed by a text item that legitimately owns
// output_index 1. The reasoning item must stay on block 0 (keeping its summary
// text) instead of splitting onto the text item's block.
func TestResponseStreamOutputIndexDriftReasoning(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"rs_123","type":"reasoning","summary":[]}}`+"\n\n"+
			`data: {"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"thinking"}`+"\n\n"+
			// Drifted: done announces output_index 1, one higher than added.
			`data: {"type":"response.output_item.done","output_index":1,"item":{"id":"rs_123","type":"reasoning","summary":[]}}`+"\n\n"+
			`data: {"type":"response.output_item.added","output_index":1,"item":{"id":"msg_123","type":"message","role":"assistant","status":"in_progress"}}`+"\n\n"+
			`data: {"type":"response.output_text.delta","output_index":1,"item_id":"msg_123","delta":"{\"news_items\": []}"}`+"\n\n"+
			// Drifted: text done announces output_index 2.
			`data: {"type":"response.output_text.done","output_index":2,"item_id":"msg_123","text":"{\"news_items\": []}"}`+"\n\n"+
			sseCompleted,
	)
	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}

	// The text item's delta must survive the reasoning drift untouched.
	var text string
	for _, chunk := range chunks {
		text += chunk.Content
	}
	if text != `{"news_items": []}` {
		t.Fatalf("streamed text = %q", text)
	}

	// Python parity: only the ADDED reasoning item carries a "summary" key —
	// a done item without encrypted_content yields no chunk
	// (base.py:6012-6026, test_responses_stream.py:820-848) — and it stays
	// on index 0 despite the drifted done event.
	var itemBlocks []map[string]any
	for _, chunk := range chunks {
		for _, block := range chunk.ContentBlocks {
			m := messages.BlockToMap(block)
			if m["type"] == "reasoning" && m["summary"] != nil {
				itemBlocks = append(itemBlocks, m)
			}
		}
	}
	if len(itemBlocks) != 1 {
		t.Fatalf("reasoning item blocks = %d, want 1 (added only): %+v", len(itemBlocks), itemBlocks)
	}
	for i, m := range itemBlocks {
		if m["index"] != 0 {
			t.Fatalf("reasoning item block[%d] index = %v, want 0 (pinned to first-seen output_index)", i, m["index"])
		}
	}

	// Protocol finish for the reasoning block must stay on index 0 and carry
	// the summary text accumulated before the drifted done event.
	var reasoningFinish *streamevents.Event
	for _, finish := range blockFinishes(t, recorder) {
		if messages.BlockToMap(finish.Content)["type"] != "reasoning" {
			continue
		}
		if reasoningFinish != nil {
			t.Fatalf("multiple reasoning finishes: %+v", blockFinishes(t, recorder))
		}
		reasoningFinish = &finish
	}
	if reasoningFinish == nil {
		t.Fatalf("no reasoning finish event: %+v", blockFinishes(t, recorder))
	}
	if reasoningFinish.Index != 0 {
		t.Fatalf("reasoning finish index = %d, want 0", reasoningFinish.Index)
	}
	if got := messages.BlockToMap(reasoningFinish.Content)["reasoning"]; got != "thinking" {
		t.Fatalf("reasoning finish text = %v, want %q (summary text must attach to the pinned block)", got, "thinking")
	}
}

// TestResponseStreamArgsOnlyOnDoneForwardedAsTail locks the Python-parity
// reconciliation (base.py:5696-5705, 5941-5948): when a function call's args
// never streamed as deltas, the done event forwards the full arguments as one
// tail slice — never an assembled tool call — and a done payload that
// diverges from what was streamed (not a prefix) corrects nothing.
func TestResponseStreamArgsOnlyOnDoneForwardedAsTail(t *testing.T) {
	t.Run("no deltas forwards full args as one slice", func(t *testing.T) {
		server := sseServer(t,
			`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":""}}`+"\n\n"+
				`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":"{\"x\":1}"}}`+"\n\n"+
				sseCompleted,
		)
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		defer stream.Close()

		var chunks []messages.Message
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("Next: %v", err)
			}
			if !ok {
				break
			}
			chunks = append(chunks, chunk)
		}
		// start slice + full-args tail + the unconditional completed
		// terminal chunk
		if len(chunks) != 3 {
			t.Fatalf("chunks = %d, want 3: %+v", len(chunks), chunks)
		}
		if start := messages.BlockToMap(chunks[0].ContentBlocks[0]); start["id"] != "call_1" || start["name"] != "echo" {
			t.Fatalf("start slice = %#v", start)
		}
		tail := messages.BlockToMap(chunks[1].ContentBlocks[0])
		if tail["type"] != "tool_call_chunk" || tail["args"] != `{"x":1}` {
			t.Fatalf("tail slice = %#v", tail)
		}
	})

	t.Run("divergent done payload corrects nothing", func(t *testing.T) {
		server := sseServer(t,
			`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":""}}`+"\n\n"+
				`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"x\":"}`+"\n\n"+
				`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":"totally different"}}`+"\n\n"+
				sseCompleted,
		)
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		defer stream.Close()

		var chunks []messages.Message
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("Next: %v", err)
			}
			if !ok {
				break
			}
			chunks = append(chunks, chunk)
		}
		// start slice + delta + the unconditional completed terminal chunk
		if len(chunks) != 3 {
			t.Fatalf("chunks = %d, want 3: %+v", len(chunks), chunks)
		}
	})
}

// TestResponseStreamCompletedRecoversNeverStreamedArgs ports Python's
// test_responses_stream_function_call_arguments_done final_event="
// response.completed" parametrization (test_responses_stream.py:1369-1385):
// when both done events are stripped, the full tool arguments still reach
// the chunk stream through the final chunk's tail slices.
func TestResponseStreamCompletedRecoversNeverStreamedArgs(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":""}}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"x\":"}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":""}}`+"\n\n"+
			`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":"{\"x\":1}"}],"usage":{}}}`+"\n\n",
	)
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) != 3 {
		t.Fatalf("chunks = %d, want 3 (start slice + delta + completed tail): %+v", len(chunks), chunks)
	}
	tail := messages.BlockToMap(chunks[2].ContentBlocks[0])
	if tail["type"] != "tool_call_chunk" || tail["args"] != `1}` || tail["index"] != 0 {
		t.Fatalf("completed tail = %#v", tail)
	}
}

// TestResponseStreamCreatedCarriesResponseID ports Python's shape
// (base.py:5844-5847, test_responses_stream.py:764): response.created yields
// a chunk carrying the provider id so aggregated messages keep it.
func TestResponseStreamCreatedCarriesResponseID(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.created","response":{"id":"resp_9","model":"gpt-test"}}`+"\n\n"+
			`data: {"type":"response.output_text.delta","output_index":0,"delta":"hi"}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	if chunk.ID != "resp_9" || chunk.ResponseMetadata["id"] != "resp_9" {
		t.Fatalf("created chunk = %+v (id=%q)", chunk.ResponseMetadata, chunk.ID)
	}
}

// TestResponseStreamAnnotationAddedForwarded ports Python's shape
// (base.py:5819-5833): each output_text.annotation.added yields a text block
// chunk carrying the formatted annotation.
func TestResponseStreamAnnotationAddedForwarded(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_text.annotation.added","output_index":0,"annotation":{"type":"url_citation","url":"https://x"}}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	block := messages.BlockToMap(chunk.ContentBlocks[0])
	if block["type"] != "text" {
		t.Fatalf("annotation block = %#v", block)
	}
	annotations, _ := block["annotations"].([]any)
	if len(annotations) != 1 {
		t.Fatalf("annotations = %#v", block["annotations"])
	}
	if ann, _ := annotations[0].(map[string]any); ann["url"] != "https://x" {
		t.Fatalf("annotation = %#v", annotations[0])
	}
}

// TestResponseStreamCustomToolCallEmitsArg1Slice ports Python's shape
// (base.py:5976-5984): a custom_tool_call done item appends a tool_call_chunk
// carrying the text input wrapped as {"__arg1": ...}.
func TestResponseStreamCustomToolCallEmitsArg1Slice(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ct_1","type":"custom_tool_call","call_id":"call_ct","name":"grammar","input":"abc"}}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	var sawArg1 bool
	for _, block := range chunk.ContentBlocks {
		m := messages.BlockToMap(block)
		if m["type"] == "tool_call_chunk" {
			if m["id"] != "call_ct" || m["args"] != `{"__arg1":"abc"}` {
				t.Fatalf("__arg1 slice = %#v", m)
			}
			sawArg1 = true
		}
	}
	if !sawArg1 {
		t.Fatalf("no __arg1 slice on chunk: %+v", chunk.ContentBlocks)
	}
}

// TestResponseStreamEncryptedReasoningShapes ports both encrypted-content
// rules: the added item pops encrypted_content (base.py:6006-6011 — keeping it
// doubles the merged string), and the done item synthesizes
// {id, summary:[], encrypted_content} (base.py:6012-6026).
func TestResponseStreamEncryptedReasoningShapes(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"rs_1","type":"reasoning","summary":[],"encrypted_content":"enc"}}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"rs_1","type":"reasoning","summary":[{"type":"summary_text","text":"t"}],"encrypted_content":"enc"}}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	added, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("added chunk: ok=%v err=%v", ok, err)
	}
	addedBlock := messages.BlockToMap(added.ContentBlocks[0])
	if _, has := addedBlock["encrypted_content"]; has {
		t.Fatalf("added reasoning must drop encrypted_content: %#v", addedBlock)
	}

	done, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("done chunk: ok=%v err=%v", ok, err)
	}
	doneBlock := messages.BlockToMap(done.ContentBlocks[0])
	if doneBlock["id"] != "rs_1" || doneBlock["encrypted_content"] != "enc" {
		t.Fatalf("done reasoning block = %#v", doneBlock)
	}
	if summary, _ := doneBlock["summary"].([]any); len(summary) != 0 {
		t.Fatalf("done reasoning must synthesize summary []: %#v", doneBlock)
	}
}

// TestResponseStreamBuiltInToolAddedYieldsNothing locks the added-event rule
// (base.py:5890-5911): only message/function_call/reasoning items yield on
// added; built-in tool items yield nothing until their done event.
func TestResponseStreamBuiltInToolAddedYieldsNothing(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"ws_1","type":"web_search_call","status":"in_progress"}}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ws_1","type":"web_search_call","status":"completed"}}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	// First chunk is the done item's raw dump, not an added skeleton.
	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	block := messages.BlockToMap(chunk.ContentBlocks[0])
	if block["type"] != "web_search_call" || block["status"] != "completed" {
		t.Fatalf("first chunk must be the done dump: %#v", block)
	}
}

// TestResponseStreamMultiPartTextSplitsBlocks ports Python's multi-part
// shape (base.py:5760-5778 docstring, test_responses_stream.py:673-679): one
// message item with two output_text parts yields TWO text blocks on running
// indexes — content_index drives the sub-block counter — and the parts do
// not concatenate into one block.
func TestResponseStreamMultiPartTextSplitsBlocks(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant"}}`+"\n\n"+
			`data: {"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"msg_1","delta":"text block one"}`+"\n\n"+
			`data: {"type":"response.output_text.done","output_index":0,"content_index":0,"item_id":"msg_1","text":"text block one"}`+"\n\n"+
			`data: {"type":"response.output_text.delta","output_index":0,"content_index":1,"item_id":"msg_1","delta":"another text block"}`+"\n\n"+
			`data: {"type":"response.output_text.done","output_index":0,"content_index":1,"item_id":"msg_1","text":"another text block"}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	type part struct {
		index int
		id    any
	}
	var parts []part
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		for _, block := range chunk.ContentBlocks {
			m := messages.BlockToMap(block)
			if m["type"] == "text" {
				parts = append(parts, part{index: m["index"].(int), id: m["id"]})
			}
		}
	}
	// The two done chunks each stamp their part: running indexes 0 and 1
	// (the first content block of the stream), both carrying msg_1.
	if len(parts) != 2 {
		t.Fatalf("text parts = %+v, want 2 (one per sub-block)", parts)
	}
	if parts[0].id != "msg_1" || parts[1].id != "msg_1" {
		t.Fatalf("part ids = %+v", parts)
	}
}

// TestResponseStreamMessagePhaseAddedBlock ports Python's phase handling
// (base.py:5893-5902): a phased message item yields an empty text block
// carrying the phase on its running index.
func TestResponseStreamMessagePhaseAddedBlock(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","phase":"reasoning"}}`+"\n\n"+
			sseCompleted,
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("phase chunk: ok=%v err=%v", ok, err)
	}
	block := messages.BlockToMap(chunk.ContentBlocks[0])
	if block["type"] != "text" || block["phase"] != "reasoning" || block["index"] != 0 {
		t.Fatalf("phase block = %#v", block)
	}
}

// TestResponseStreamCompletedSkipsUnknownFunctionCallItems covers the
// completed-recovery guard (base.py:5869-5870): function_call items the
// stream never saw (no added event) recover nothing, and an output_item.done
// carrying an untracked item id falls back to the per-index accumulation.
func TestResponseStreamCompletedSkipsUnknownFunctionCallItems(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"echo","arguments":""}}`+"\n\n"+
			`data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"x\":"}`+"\n\n"+
			// A done event for an item the added map never saw exercises the
			// argsByID fallback.
			`data: {"type":"response.output_item.done","output_index":1,"item":{"id":"fc_unknown","type":"function_call","call_id":"call_2","name":"other","arguments":"{}"}}`+"\n\n"+
			// The completed payload carries an unknown function_call plus a
			// non-function item; neither recovers a tail.
			`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[{"id":"fc_other","type":"function_call","call_id":"call_9","name":"x","arguments":"{\"z\":1}"},{"id":"m_1","type":"message","role":"assistant"}],"usage":{}}}`+"\n\n",
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var tailArgs []string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		for _, block := range chunk.ContentBlocks {
			m := messages.BlockToMap(block)
			if m["type"] == "tool_call_chunk" {
				if args, _ := m["args"].(string); args != "" {
					tailArgs = append(tailArgs, args)
				}
			}
		}
	}
	// Only fc_1's streamed delta and fc_unknown's full-args tail (untracked
	// id → fallback to the per-index accumulation, which was empty) appear;
	// fc_other recovers nothing (unknown id at completed).
	want := []string{`{"x":`, `{}`}
	if len(tailArgs) != len(want) {
		t.Fatalf("tail args = %v, want %v", tailArgs, want)
	}
	for i := range want {
		if tailArgs[i] != want[i] {
			t.Fatalf("tail args = %v, want %v", tailArgs, want)
		}
	}
}

// customToolStream builds the SSE body of a custom_tool_call stream the way
// Python's _custom_tool_stream does (langchain PR #42388): response.created,
// optionally output_item.added (input ""), the input deltas, optionally
// custom_tool_call_input.done, optionally output_item.done (optionally marked
// incomplete), then the terminal completed/incomplete event.
func customToolStream(deltas []string, fullInput string, includeAdded, includeInputDone, includeItemDone, incomplete bool) string {
	itemID, callID := "ctc_123", "call_ctc_123"
	var events []string
	events = append(events, `data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`)
	if includeAdded {
		events = append(events, fmt.Sprintf(`data: {"type":"response.output_item.added","output_index":0,"item":{"id":%q,"type":"custom_tool_call","call_id":%q,"name":"eval","input":""}}`, itemID, callID))
	}
	for _, delta := range deltas {
		events = append(events, fmt.Sprintf(`data: {"type":"response.custom_tool_call_input.delta","item_id":%q,"output_index":0,"delta":%s}`, itemID, mustJSONString(delta)))
	}
	finalItem := fmt.Sprintf(`{"id":%q,"type":"custom_tool_call","call_id":%q,"name":"eval","input":%s}`, itemID, callID, mustJSONString(fullInput))
	if incomplete {
		finalItem = fmt.Sprintf(`{"id":%q,"type":"custom_tool_call","call_id":%q,"name":"eval","input":%s,"status":"incomplete"}`, itemID, callID, mustJSONString(fullInput))
	}
	if includeInputDone {
		events = append(events, fmt.Sprintf(`data: {"type":"response.custom_tool_call_input.done","item_id":%q,"output_index":0,"input":%s}`, itemID, mustJSONString(fullInput)))
	}
	if includeItemDone {
		events = append(events, fmt.Sprintf(`data: {"type":"response.output_item.done","output_index":0,"item":%s}`, finalItem))
	}
	if incomplete {
		events = append(events, fmt.Sprintf(`data: {"type":"response.incomplete","response":{"id":"resp_1","model":"gpt-test","status":"incomplete","output":[%s],"usage":{}}}`, finalItem))
	} else {
		events = append(events, fmt.Sprintf(`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[%s],"usage":{}}}`, finalItem))
	}
	return strings.Join(events, "\n\n") + "\n\n"
}

// mustJSONString renders s as a JSON string literal for SSE payloads.
func mustJSONString(s string) string {
	encoded, err := json.Marshal(s)
	if err != nil {
		panic(err)
	}
	return string(encoded)
}

// assembleCustomToolCall folds a stream's chunks the way Python's test merges
// AIMessageChunks: tool_call_chunk args concatenate per index (the
// {"__arg1": ...} wrapper opens on added, grows on deltas, closes on done),
// custom_tool_call block inputs concatenate, and the other block keys merge
// (later keys win, first-wins for non-input fields).
func assembleCustomToolCall(chunks []messages.Message) (args string, block map[string]any) {
	for _, chunk := range chunks {
		for _, blockAny := range chunk.ContentBlocks {
			m := messages.BlockToMap(blockAny)
			switch m["type"] {
			case "tool_call_chunk":
				if index, _ := m["index"].(int); index == 0 || m["index"] == 0 {
					args += fmt.Sprint(m["args"])
				}
			case "custom_tool_call":
				if block == nil {
					block = map[string]any{}
				}
				if text, ok := m["input"].(string); ok {
					prev, _ := block["input"].(string)
					block["input"] = prev + text
				}
				for k, v := range m {
					if k == "type" || k == "input" {
						continue
					}
					if _, exists := block[k]; !exists {
						block[k] = v
					}
				}
			}
		}
	}
	if block != nil {
		block["type"] = "custom_tool_call"
	}
	return args, block
}

// TestResponseStreamCustomToolCallInputDeltas ports
// test_responses_stream_custom_tool_call_deltas (langchain PR #42388):
// custom tool call input streams incrementally — the added event opens the
// {"__arg1": ...} wrapper, each input delta appends to it, and the done
// events add any input not streamed yet and close it — so the assembled call
// equals a whole-dump one, whatever subset of the added/done events the API
// sent.
func TestResponseStreamCustomToolCallInputDeltas(t *testing.T) {
	deltas := []string{"console.log(\"hi\\n", "there\");\n", "const x = `a\"b`;"}
	fullInput := strings.Join(deltas, "")
	for _, tc := range []struct {
		includeAdded, includeInputDone, includeItemDone bool
	}{
		{true, true, true},
		{true, false, true},
		{true, false, false},
		{false, false, true},
	} {
		// Python's _custom_tool_stream sends the deltas only when the added
		// event is present: without it the whole call is rebuilt from
		// output_item.done (the pre-#42388 path).
		streamDeltas := deltas
		if !tc.includeAdded {
			streamDeltas = nil
		}
		body := customToolStream(streamDeltas, fullInput, tc.includeAdded, tc.includeInputDone, tc.includeItemDone, false)
		server := sseServer(t, body)
		model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		var chunks []messages.Message
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("Next: %v", err)
			}
			if !ok {
				break
			}
			chunks = append(chunks, chunk)
		}
		stream.Close()
		if tc.includeAdded {
			// At least the opener plus one slice per delta.
			slices := 0
			for _, chunk := range chunks {
				for _, blockAny := range chunk.ContentBlocks {
					if messages.BlockToMap(blockAny)["type"] == "tool_call_chunk" {
						slices++
					}
				}
			}
			if slices < len(deltas)+1 {
				t.Fatalf("case %+v: expected >= %d tool_call_chunk slices, got %d", tc, len(deltas)+1, slices)
			}
		}
		args, block := assembleCustomToolCall(chunks)
		var parsed map[string]any
		if err := json.Unmarshal([]byte(args), &parsed); err != nil {
			t.Fatalf("case %+v: assembled args %q do not parse: %v", tc, args, err)
		}
		if parsed["__arg1"] != fullInput {
			t.Fatalf("case %+v: assembled __arg1 = %q, want %q", tc, parsed["__arg1"], fullInput)
		}
		if block == nil {
			t.Fatalf("case %+v: no assembled custom_tool_call block", tc)
		}
		if block["input"] != fullInput {
			t.Fatalf("case %+v: assembled block input = %q, want %q", tc, block["input"], fullInput)
		}
		if block["call_id"] != "call_ctc_123" || block["name"] != "eval" {
			t.Fatalf("case %+v: assembled block identity = %#v", tc, block)
		}
	}
}

// TestResponseStreamIncompleteCustomToolCall ports
// test_responses_stream_incomplete_custom_tool_call (langchain PR #42388): a
// call cut off by the output limit still receives input.done and
// output_item.done with the item marked incomplete — the wrapper closes and
// the block carries that status — while a stream that ends before those
// events leaves the wrapper unclosed (the assembled args do not parse).
func TestResponseStreamIncompleteCustomToolCall(t *testing.T) {
	for _, includeDoneEvents := range []bool{true, false} {
		body := customToolStream([]string{"console.log(\"cut"}, "console.log(\"cut", true, includeDoneEvents, includeDoneEvents, true)
		server := sseServer(t, body)
		model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		var chunks []messages.Message
		var finalMetadata map[string]any
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("Next: %v", err)
			}
			if !ok {
				break
			}
			chunks = append(chunks, chunk)
			if chunk.ResponseMetadata != nil {
				finalMetadata = chunk.ResponseMetadata
			}
		}
		stream.Close()
		if finalMetadata["status"] != "incomplete" {
			t.Fatalf("includeDoneEvents=%v: response metadata status = %v, want incomplete", includeDoneEvents, finalMetadata["status"])
		}
		args, block := assembleCustomToolCall(chunks)
		if block == nil || block["input"] != "console.log(\"cut" {
			t.Fatalf("includeDoneEvents=%v: assembled block input = %#v", includeDoneEvents, block)
		}
		if includeDoneEvents {
			var parsed map[string]any
			if err := json.Unmarshal([]byte(args), &parsed); err != nil {
				t.Fatalf("includeDoneEvents=%v: args %q must parse: %v", includeDoneEvents, args, err)
			}
			if parsed["__arg1"] != "console.log(\"cut" {
				t.Fatalf("includeDoneEvents=%v: __arg1 = %v", includeDoneEvents, parsed["__arg1"])
			}
			if block["status"] != "incomplete" {
				t.Fatalf("includeDoneEvents=%v: block status = %v, want incomplete", includeDoneEvents, block["status"])
			}
		} else if json.Valid([]byte(args)) && strings.HasPrefix(args, "{") {
			// The wrapper stayed open (no closing quote), so the assembled
			// args must not parse as JSON (Python asserts json.JSONDecodeError).
			var parsed map[string]any
			if err := json.Unmarshal([]byte(args), &parsed); err == nil {
				t.Fatalf("includeDoneEvents=%v: open wrapper args %q must not parse", includeDoneEvents, args)
			}
		}
	}
}

// TestResponseStreamCustomToolCallPreservesMetadataAndStatus ports
// test_responses_stream_custom_tool_call_preserves_metadata_and_status
// (langchain PR #42388): the streamed block is built from the full item dump,
// so metadata fields (namespace, async, caller) survive and the final status
// reconciles without repeating fields already sent.
func TestResponseStreamCustomToolCallPreservesMetadataAndStatus(t *testing.T) {
	body := strings.Join([]string{
		`data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`,
		`data: {"type":"response.output_item.added","output_index":0,"item":{"id":"ctc_meta_1","type":"custom_tool_call","call_id":"call_meta_1","name":"execute_code","input":"","namespace":"sandbox","async":true,"status":"in_progress"}}`,
		`data: {"type":"response.custom_tool_call_input.delta","item_id":"ctc_meta_1","output_index":0,"delta":"print(1)"}`,
		`data: {"type":"response.custom_tool_call_input.done","item_id":"ctc_meta_1","output_index":0,"input":"print(1)"}`,
		`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ctc_meta_1","type":"custom_tool_call","call_id":"call_meta_1","name":"execute_code","input":"print(1)","namespace":"sandbox","async":true,"caller":{"type":"program","caller_id":"prog_1"},"status":"completed"}}`,
		`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[{"id":"ctc_meta_1","type":"custom_tool_call","call_id":"call_meta_1","name":"execute_code","input":"print(1)","namespace":"sandbox","async":true,"caller":{"type":"program","caller_id":"prog_1"},"status":"completed"}],"usage":{}}}`,
		"",
	}, "\n\n")
	server := sseServer(t, body)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	stream.Close()
	_, block := assembleCustomToolCall(chunks)
	want := map[string]any{
		"type":      "custom_tool_call",
		"id":        "ctc_meta_1",
		"call_id":   "call_meta_1",
		"name":      "execute_code",
		"input":     "print(1)",
		"namespace": "sandbox",
		"async":     true,
		"caller":    map[string]any{"type": "program", "caller_id": "prog_1"},
		"status":    "completed",
		"index":     0,
	}
	if !reflect.DeepEqual(block, want) {
		t.Fatalf("assembled block = %#v, want %#v", block, want)
	}
}

// TestResponseStreamCustomToolCallDeltasWithoutAdded builds the call purely
// from input deltas — no output_item.added — exercising the unknown-item
// state allocation (customToolCallStateFor's advance branch) and the
// done-event recovery of first-known fields. Also covers jsonQuoteValue's
// marshal-error guard being unreachable for valid UTF-8 (empty string).
func TestResponseStreamCustomToolCallDeltasWithoutAdded(t *testing.T) {
	server := sseServer(t,
		`data: {"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"ct_x","delta":"partial "}`+"\n\n"+
			`data: {"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"ct_x","delta":"code()"}`+"\n\n"+
			`data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ct_x","type":"custom_tool_call","call_id":"call_ct","name":"run","input":"partial code()","status":"completed"}}`+"\n\n"+
			`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","usage":{}}}`+"\n\n",
	)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	stream.Close()
	// Python's no-added shape (test_responses_stream.py: include_added=False)
	// never opens the {"__arg1": ...} wrapper — only the added event does —
	// so the assembled args are the raw deltas plus the finisher's closing
	// brace and do NOT parse as JSON. The assertions mirror Python's:
	// slice count and content, not wrapper parseability.
	slices := 0
	for _, chunk := range chunks {
		for _, blockAny := range chunk.ContentBlocks {
			if messages.BlockToMap(blockAny)["type"] == "tool_call_chunk" {
				slices++
			}
		}
	}
	if slices < 2 {
		t.Fatalf("expected >= 2 tool_call_chunk slices (deltas), got %d", slices)
	}
	args, block := assembleCustomToolCall(chunks)
	if !strings.Contains(args, "partial ") || !strings.Contains(args, "code()") {
		t.Fatalf("assembled args %q must carry both deltas", args)
	}
	if block == nil {
		t.Fatal("no assembled custom_tool_call block")
	}
	if block["input"] != "partial code()" {
		t.Fatalf("assembled block input = %q, want the full input from the done event", block["input"])
	}
	if got := jsonQuoteValue(""); got != "" {
		t.Errorf("jsonQuoteValue(empty) = %q, want empty", got)
	}
}
