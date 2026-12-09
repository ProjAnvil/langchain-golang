package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	coretools "github.com/projanvil/langchain-golang/core/tools"
)

func TestChatCompletionsStreamText(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("path = %q", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n"+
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

	var got []string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		got = append(got, chunk.Content)
	}
	if len(got) != 2 || got[0] != "Hello" || got[1] != " world" {
		t.Fatalf("streamed content = %#v, want [Hello, ' world']", got)
	}
}

// TestChatCompletionsStreamToolCalls locks the basic streamed tool-call
// shape: each delta yields a tool_call_chunk slice block and the stream ends
// after the last slice — [DONE] never re-emits assembled tool calls
// (Python parity, issue #1; assembly is the consumer's chunk-merge job).
func TestChatCompletionsStreamToolCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"hi\\\"}\"}}]}}]}\n\n"+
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
		t.Fatalf("chunks = %d, want 2 (slices only): %+v", len(chunks), chunks)
	}
	first := messages.BlockToMap(chunks[0].ContentBlocks[0])
	if first["type"] != "tool_call_chunk" || first["id"] != "call_1" || first["name"] != "search" || first["args"] != `{"q":` {
		t.Fatalf("first slice = %#v", first)
	}
	second := messages.BlockToMap(chunks[1].ContentBlocks[0])
	if second["args"] != `"hi"}` {
		t.Fatalf("second slice = %#v", second)
	}
}

// TestChatCompletionsStreamToolArgsForwardedIncrementally locks #41257's
// chat-completions shape: each tool_calls delta yields a message chunk
// carrying the per-slice args as a tool_call_chunk block (id/name only on the
// chunk where the API sent them), instead of buffering everything until
// [DONE]. Python parity (issue #1): the [DONE] terminal chunk never carries
// re-assembled tool calls — assembly is the consumer's chunk-merge job, so
// the stream ends after the last slice.
func TestChatCompletionsStreamToolArgsForwardedIncrementally(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"hi\\\"}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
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
		t.Fatalf("chunks = %d, want 3 (two slices + finish-only terminal): %+v", len(chunks), chunks)
	}

	slice := func(i int) map[string]any {
		t.Helper()
		if len(chunks[i].ContentBlocks) != 1 {
			t.Fatalf("chunk[%d] content blocks: %+v", i, chunks[i].ContentBlocks)
		}
		m := messages.BlockToMap(chunks[i].ContentBlocks[0])
		if m["type"] != "tool_call_chunk" {
			t.Fatalf("chunk[%d] block type: %v", i, m["type"])
		}
		return m
	}
	first := slice(0)
	if first["id"] != "call_1" || first["name"] != "search" || first["args"] != `{"q":` || first["index"] != 0 {
		t.Fatalf("first slice block: %#v", first)
	}
	second := slice(1)
	if second["args"] != `"hi"}` {
		t.Fatalf("second slice block: %#v", second)
	}
	if _, ok := second["id"]; ok {
		t.Fatalf("later slice must not repeat id: %#v", second)
	}
	if _, ok := second["name"]; ok {
		t.Fatalf("later slice must not repeat name: %#v", second)
	}

	// The terminal chunk is finish-only: no re-assembled tool calls, and the
	// streamed tool calls still drive the normalized finish reason.
	final := chunks[len(chunks)-1]
	if len(final.ToolCalls) != 0 {
		t.Fatalf("terminal chunk must not carry assembled tool calls: %+v", final.ToolCalls)
	}
	if final.ResponseMetadata["finish_reason"] != "stop" {
		t.Fatalf("terminal finish_reason: %#v", final.ResponseMetadata)
	}
	if final.ResponseMetadata["normalized_finish_reason"] != "tool_call" {
		t.Fatalf("terminal normalized_finish_reason: %#v", final.ResponseMetadata)
	}
}

// TestChatCompletionsStreamToolCallIDNameStickyFirstWins locks the sticky
// first-wins accumulation of tool-call id/name, mirroring Python core's
// _merge_chunk_into_store (introduced with content-block streaming, #36834):
// `if block.get("id") and "id" not in existing` — a later slice for the same
// index carrying a DIFFERENT non-empty id/name must not overwrite the
// first-seen values, while args keep concatenating. The per-slice forwarding
// (#41257) emits the raw slice values untouched; the accumulated sticky
// state surfaces through the finish-field normalization (a streamed tool
// call turns a stop finish into tool_call), not through re-assembly on the
// terminal chunk (issue #1).
func TestChatCompletionsStreamToolCallIDNameStickyFirstWins(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_2\",\"function\":{\"name\":\"other\",\"arguments\":\"\\\"hi\\\"}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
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
		t.Fatalf("chunks = %d, want 3 (two slices + finish-only terminal): %+v", len(chunks), chunks)
	}

	// The #41257 per-slice forwarding is raw: the second slice repeats the
	// (different) id/name the API sent on it.
	second := messages.BlockToMap(chunks[1].ContentBlocks[0])
	if second["id"] != "call_2" || second["name"] != "other" || second["args"] != `"hi"}` {
		t.Fatalf("second forwarded slice must carry raw values: %#v", second)
	}

	// The sticky first-wins accumulation now surfaces only through the
	// finish-field normalization on the terminal chunk: a stop finish with a
	// streamed tool call normalizes to tool_call, and the terminal chunk
	// itself stays assembly-free (issue #1).
	final := chunks[len(chunks)-1]
	if len(final.ToolCalls) != 0 {
		t.Fatalf("terminal chunk must not carry assembled tool calls: %+v", final.ToolCalls)
	}
	if final.ResponseMetadata["normalized_finish_reason"] != "tool_call" {
		t.Fatalf("terminal normalized_finish_reason: %#v", final.ResponseMetadata)
	}
}

// TestChatCompletionsStreamToolsNestedFunctionShape locks the STREAM request
// payload to the Chat Completions tools shape: the function descriptor must be
// nested under "function" (regression test for the flat toolSpec leak that
// OpenAI-compatible gateways reject with 400 "missing field `function`").
func TestChatCompletionsStreamToolsNestedFunctionShape(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request body: %v", err)
			return
		}
		if err := json.Unmarshal(body, &gotBody); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	tool, err := coretools.FromFunc("search", "search the web", func(ctx context.Context, args struct{ Q string }) (coretools.Result, error) {
		return coretools.Result{Content: args.Q}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	bound, err := model.BindTools([]coretools.Tool{tool})
	if err != nil {
		t.Fatal(err)
	}
	stream, err := bound.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
	}

	if gotBody["stream"] != true {
		t.Fatalf("stream flag = %v, want true", gotBody["stream"])
	}
	toolsList, ok := gotBody["tools"].([]any)
	if !ok || len(toolsList) != 1 {
		t.Fatalf("tools = %v", gotBody["tools"])
	}
	entry, _ := toolsList[0].(map[string]any)
	if entry["type"] != "function" {
		t.Fatalf("tools[0].type = %v, want function", entry["type"])
	}
	fn, ok := entry["function"].(map[string]any)
	if !ok || fn["name"] != "search" {
		t.Fatalf("stream request tools[0] must nest the descriptor under function (Chat Completions shape), got %v", entry)
	}
	if _, flat := entry["name"]; flat {
		t.Fatalf("flat Responses-style toolSpec leaked into Chat Completions stream request: %v", entry)
	}
}

// TestChatCompletionsStreamReasoningContent locks Python's stance
// (base.py:1-12 module docstring): non-standard reasoning_content /
// reasoning delta fields are NOT extracted or preserved — the deltas fall
// through to empty chunks, and only the standard content survives.
func TestChatCompletionsStreamReasoningContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"let me \"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning\":\" (openrouter)\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("deepseek-reasoner"),
	).WithChatCompletions()

	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var blocks, content string
	var chunks int
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks++
		content += chunk.Content
		for _, b := range chunk.ContentBlocks {
			blocks += fmt.Sprint(b.BlockType())
		}
	}
	if blocks != "" {
		t.Fatalf("reasoning deltas must not surface blocks: %q", blocks)
	}
	if content != "answer" {
		t.Fatalf("content = %q, want %q", content, "answer")
	}
	// Python yields one chunk per delta (base.py:598-604, 1999): the three
	// reasoning deltas each yield an empty chunk, the content delta yields
	// its text.
	if chunks != 4 {
		t.Fatalf("chunks = %d, want 4 (three empty + one content)", chunks)
	}
}

// TestChatCompletionsStreamReasoningContentOptIn locks the provider-specific
// opt-in (WithReasoningContentKwargs, the stand-in for
// langchain_deepseek.ChatDeepSeek's _convert_chunk_to_generation_chunk
// override, chat_models.py:470-487): a DeepSeek-reasoner-shaped stream with
// reasoning deltas interleaved between text and tool deltas surfaces each
// slice on its chunk's additional_kwargs["reasoning_content"] — never a
// content block — with OpenRouter's "reasoning" spelling as fallback, and the
// stream-end aggregate concatenates the slices (merge_dicts sums strings).
func TestChatCompletionsStreamReasoningContentOptIn(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"let me \"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think, \"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning\":\" (via openrouter)\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("deepseek-reasoner"),
	).WithChatCompletions().WithReasoningContentKwargs()
	recorder := callbacks.NewRecorder()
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
	if len(chunks) != 6 {
		t.Fatalf("chunks = %d, want 6: %+v", len(chunks), chunks)
	}
	// Per-chunk slices: reasoning chunks carry their slice in kwargs (and no
	// content blocks), the text and tool chunks carry none.
	wantKwargs := []any{"let me ", "think, ", nil, nil, " (via openrouter)", nil}
	for i, want := range wantKwargs {
		got, present := chunks[i].AdditionalKwargs["reasoning_content"]
		if want == nil {
			if present {
				t.Fatalf("chunk %d kwargs = %v, want absent", i, got)
			}
			continue
		}
		if got != want {
			t.Fatalf("chunk %d kwargs = %v, want %v", i, got, want)
		}
		if len(chunks[i].ContentBlocks) != 0 {
			t.Fatalf("chunk %d must not carry content blocks: %+v", i, chunks[i].ContentBlocks)
		}
	}
	if chunks[2].Content != "answer" {
		t.Fatalf("content chunk = %q", chunks[2].Content)
	}
	// The stream-end aggregate concatenates the reasoning slices alongside
	// the merged content and assembled tool calls.
	var endPayload any
	for _, event := range recorder.Events() {
		if event.Kind == callbacks.EventChatModelEnd {
			endPayload = event.Output
		}
	}
	agg, ok := endPayload.(messages.Message)
	if !ok {
		t.Fatalf("end payload = %T, want messages.Message", endPayload)
	}
	if got := agg.AdditionalKwargs["reasoning_content"]; got != "let me think,  (via openrouter)" {
		t.Fatalf("aggregate reasoning_content = %v", got)
	}
	if agg.Content != "answer" || len(agg.ToolCalls) != 1 || agg.ToolCalls[0].Name != "f" {
		t.Fatalf("aggregate = %+v", agg)
	}
}

// TestChatCompletionsReasoningEffort locks the reasoning_effort request field:
// WithReasoningEffort must serialize it on Chat Completions requests and the
// unset copy must omit it.
func TestChatCompletionsReasoningEffort(t *testing.T) {
	var gotEffort any
	var gotEffortUnset any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		if err := json.Unmarshal(body, &req); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		if _, ok := req["messages"]; ok {
			if _, present := req["reasoning_effort"]; present {
				gotEffort, _ = req["reasoning_effort"].(string)
			} else {
				gotEffortUnset = "<absent>"
			}
		}
		resp := map[string]any{
			"id": "1", "model": "o-test",
			"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": "ok"}}},
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(resp)
	}))
	defer server.Close()

	base := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("o-test"),
	).WithChatCompletions()
	if _, err := base.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("unset Invoke: %v", err)
	}
	effort := base.WithChatCompletions().WithReasoningEffort("high")
	if _, err := effort.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("effort Invoke: %v", err)
	}
	if gotEffort != "high" {
		t.Fatalf("reasoning_effort = %v, want high", gotEffort)
	}
	if gotEffortUnset != "<absent>" {
		t.Fatalf("unset model must omit reasoning_effort, got %v", gotEffortUnset)
	}
}

// TestChatCompletionsStreamUsageOnChoiceChunk ports Python's
// test_glm4_stream shape (test_base.py:501): gateways like GLM/DeepSeek
// attach usage to the choice-bearing finish chunk, not a choices-less tail,
// and the stream must surface it either way (base.py:1686-1697, 1739-1740).
func TestChatCompletionsStreamUsageOnChoiceChunk(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n\n"+
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions().WithStreamUsage(true)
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
		t.Fatalf("chunks = %d, want 3 (text + finish-with-usage + usage tail): %+v", len(chunks), chunks)
	}
	um := chunks[1].UsageMetadata
	if um.InputTokens != 10 || um.OutputTokens != 20 || um.TotalTokens != 30 {
		t.Fatalf("usage on choice-bearing chunk = %#v", um)
	}
}

// TestChatCompletionsStreamContentAndToolCallsSameDelta locks the combined
// chunk shape: one delta carrying content AND tool_calls yields ONE chunk
// with both, mirroring _convert_delta_to_message_chunk (base.py:599-604) —
// dropping the tool slices here lost tool calls outright.
func TestChatCompletionsStreamContentAndToolCallsSameDelta(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"content\":\"let me check\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\\\"x\\\"}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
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

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	if chunk.Content != "let me check" {
		t.Fatalf("combined chunk content = %q", chunk.Content)
	}
	if len(chunk.ContentBlocks) != 1 {
		t.Fatalf("combined chunk blocks = %+v", chunk.ContentBlocks)
	}
	block := messages.BlockToMap(chunk.ContentBlocks[0])
	if block["type"] != "tool_call_chunk" || block["id"] != "call_1" || block["args"] != `{"q":"x"}` {
		t.Fatalf("combined chunk tool slice = %#v", block)
	}
}

// TestChatCompletionsStreamModelProviderStamp locks Python's per-chunk
// provider stamp (base.py:1742): every choice-bearing chunk carries
// response_metadata["model_provider"]="openai".
func TestChatCompletionsStreamModelProviderStamp(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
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

	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next: ok=%v err=%v", ok, err)
	}
	if chunk.ResponseMetadata["model_provider"] != "openai" {
		t.Fatalf("model_provider stamp = %#v", chunk.ResponseMetadata)
	}
}

// TestChatCompletionsStreamUsageDefaultOffForCustomBaseURL ports Python's
// negative stream_usage lock (test_base.py:677-694): with a custom base URL
// the default does NOT send stream_options.include_usage; an explicit
// WithStreamUsage(true) opts back in.
func TestChatCompletionsStreamUsageDefaultOffForCustomBaseURL(t *testing.T) {
	var gotBodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		gotBodies = append(gotBodies, body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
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
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("Next: %v", err)
	}
	_ = stream.Close()
	if _, present := gotBodies[0]["stream_options"]; present {
		t.Fatalf("custom base URL must not send stream_options by default: %#v", gotBodies[0]["stream_options"])
	}

	pinned := model.WithStreamUsage(true)
	stream2, err := pinned.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if _, _, err := stream2.Next(t.Context()); err != nil {
		t.Fatalf("Next: %v", err)
	}
	_ = stream2.Close()
	opts, ok := gotBodies[1]["stream_options"].(map[string]any)
	if !ok || opts["include_usage"] != true {
		t.Fatalf("pinned stream_options = %#v", gotBodies[1]["stream_options"])
	}
}

// TestChatCompletionsStreamFinishFieldsRideArrivingChunk locks Python's
// placement (base.py:1725-1737): finish_reason, its normalized form, and the
// chunk-level model/system_fingerprint/service_tier/logprobs metadata ride
// the chunk that carried finish_reason — never a synthetic terminal chunk.
func TestChatCompletionsStreamFinishFieldsRideArrivingChunk(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"+
				"data: {\"model\":\"gpt-test-2026\",\"system_fingerprint\":\"fp_9\",\"service_tier\":\"priority\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\",\"logprobs\":{\"content\":[{\"token\":\"hi\"}]}}]}\n\n"+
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
		t.Fatalf("chunks = %d, want 2 (content + finish), no [DONE] terminal: %+v", len(chunks), chunks)
	}
	md := chunks[1].ResponseMetadata
	if md["finish_reason"] != "stop" || md["normalized_finish_reason"] != "stop" {
		t.Fatalf("finish fields: %#v", md)
	}
	if md["model_name"] != "gpt-test-2026" || md["system_fingerprint"] != "fp_9" || md["service_tier"] != "priority" {
		t.Fatalf("finish metadata: %#v", md)
	}
	if md["logprobs"] == nil {
		t.Fatalf("logprobs missing: %#v", md)
	}
}

// TestChatCompletionsStreamLegacyFunctionCallDeltas ports Python's legacy
// function_call accumulation (base.py:576-580, test_messages.py:73-93): the
// deltas ride additional_kwargs["function_call"] instead of being dropped.
func TestChatCompletionsStreamLegacyFunctionCallDeltas(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"function_call\":{\"name\":\"web_search\",\"arguments\":\"\"}}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"function_call\":{\"arguments\":\"{\\\"q\\\":\\\"x\\\"}\"}}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"function_call\"}]}\n\n"+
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

	var merged map[string]any
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		merged = messages.MergeDicts(merged, chunk.AdditionalKwargs)
	}
	fc, _ := merged["function_call"].(map[string]any)
	if fc == nil || fc["name"] != "web_search" || fc["arguments"] != `{"q":"x"}` {
		t.Fatalf("merged function_call = %#v", merged)
	}
}

// TestChatCompletionsStreamEndPayloadIsAggregate locks the on_llm_end shape
// (chat_models.py:921-927): the stream-end event carries the merged chunk —
// concatenated content, index-ordered tool calls, summed usage, merged
// metadata — not the last chunk or nil.
func TestChatCompletionsStreamEndPayloadIsAggregate(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7}}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions().WithStreamUsage(true)
	recorder := callbacks.NewRecorder()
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
		if _, ok, err := stream.Next(t.Context()); err != nil || !ok {
			break
		}
	}

	var endPayload any
	for _, event := range recorder.Events() {
		if event.Kind == callbacks.EventChatModelEnd {
			endPayload = event.Output
		}
	}
	agg, ok := endPayload.(messages.Message)
	if !ok {
		t.Fatalf("end payload = %#v, want a merged message", endPayload)
	}
	if agg.Content != "hello" {
		t.Fatalf("aggregate content = %q", agg.Content)
	}
	if len(agg.ToolCalls) != 1 || agg.ToolCalls[0].ID != "call_1" {
		t.Fatalf("aggregate tool calls = %+v", agg.ToolCalls)
	}
	if agg.UsageMetadata.TotalTokens != 7 {
		t.Fatalf("aggregate usage = %+v", agg.UsageMetadata)
	}
	if agg.ResponseMetadata["finish_reason"] != "tool_calls" {
		t.Fatalf("aggregate metadata = %#v", agg.ResponseMetadata)
	}
}
