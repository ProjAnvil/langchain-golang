package anthropic

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/streamevents"
)

// sse formats one server-sent event frame.
func sse(event, data string) string {
	return "event: " + event + "\ndata: " + data + "\n\n"
}

// streamServer serves the given pre-rendered SSE frames.
func streamServer(frames ...string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range frames {
			_, _ = fmt.Fprint(w, frame)
		}
	}))
}

const streamMessageStart = `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":3,"output_tokens":0}}}`

// drainStream reads the stream to completion and returns the emitted chunks.
func drainStream(t *testing.T, stream runnables.Stream[messages.Message]) []messages.Message {
	t.Helper()
	defer stream.Close()
	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			return chunks
		}
		chunks = append(chunks, chunk)
	}
}

// finalOutput extracts the terminal message from the recorder's
// EventChatModelEnd event.
func finalOutput(t *testing.T, recorder *callbacks.Recorder) messages.Message {
	t.Helper()
	for _, event := range recorder.Events() {
		if event.Kind == callbacks.EventChatModelEnd {
			if msg, ok := event.Output.(messages.Message); ok {
				return msg
			}
		}
	}
	t.Fatal("no EventChatModelEnd with message output recorded")
	return messages.Message{}
}

func streamWithRecorder(t *testing.T, server *httptest.Server) (runnables.Stream[messages.Message], *callbacks.Recorder) {
	t.Helper()
	recorder := callbacks.NewRecorder()
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithMetadata("origin", "test"),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	return stream, recorder
}

// TestStreamToolUseProtocolEventSequence locks the #41257 wire shape for
// streamed tool_use blocks: content_block_start maps to a content-block-start
// skeleton carrying the call's id/name/index with empty args, each
// input_json_delta maps to a tool-call-delta carrying ONLY the args slice,
// and content_block_stop carries the late id/name/args on
// content-block-finish.
func TestStreamToolUseProtocolEventSequence(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"search","input":{}}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"weather\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)

	type step struct {
		event streamevents.EventName
		index int
	}
	want := []step{
		{streamevents.EventMessageStart, 0},
		{streamevents.EventContentBlockStart, 0},
		{streamevents.EventContentBlockDelta, 0},
		{streamevents.EventContentBlockDelta, 0},
		{streamevents.EventContentBlockFinish, 0},
		{streamevents.EventMessageFinish, 0},
	}
	var events []streamevents.Event
	for _, event := range recorder.Events() {
		if event.Kind != callbacks.EventChatModelProtocol {
			continue
		}
		if protocol, ok := event.Chunk.(streamevents.Event); ok {
			events = append(events, protocol)
		}
	}
	if len(events) != len(want) {
		t.Fatalf("protocol events: got %d want %d: %+v", len(events), len(want), events)
	}
	for i, w := range want {
		if events[i].Event != w.event || events[i].Index != w.index {
			t.Fatalf("event[%d]: got %s/%d want %s/%d", i, events[i].Event, events[i].Index, w.event, w.index)
		}
	}

	start := messages.BlockToMap(events[1].Content)
	if start["type"] != "tool_call_chunk" || start["id"] != "toolu_1" || start["name"] != "search" {
		t.Fatalf("start skeleton: %#v", start)
	}
	// The skeleton must not carry an args payload (BlockToMap drops empty
	// args; either way args arrive only on the deltas).
	if args, ok := start["args"].(string); ok && args != "" {
		t.Fatalf("start skeleton must not carry args: %#v", start)
	}
	for i, wantArgs := range []string{`{"q":`, `"weather"}`} {
		delta := messages.BlockToMap(events[2+i].Delta)
		if delta["type"] != streamevents.ToolCallDeltaType || delta["args"] != wantArgs {
			t.Fatalf("delta[%d]: %#v", i, delta)
		}
		if _, ok := delta["id"]; ok {
			t.Fatalf("delta[%d] must not carry id: %#v", i, delta)
		}
		if _, ok := delta["name"]; ok {
			t.Fatalf("delta[%d] must not carry name: %#v", i, delta)
		}
	}
	finish := messages.BlockToMap(events[4].Content)
	if finish["type"] != "tool_call" || finish["id"] != "toolu_1" ||
		finish["name"] != "search" || finish["args"].(map[string]any)["q"] != "weather" {
		t.Fatalf("finish block: %#v", finish)
	}
}

func TestStreamToolUseBlock(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"search"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"weather\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	// Python parity (issue #1): the chunk stream is slice-only — the
	// message_start identity chunk, the start skeleton, both input_json_delta
	// slices, then (content_block_stop yields no chunk) the terminal chunk
	// from message_delta (see TestStreamYieldsUsageChunk). Assembly happens
	// downstream.
	if len(chunks) != 5 {
		t.Fatalf("chunks: %+v", chunks)
	}
	if chunks[0].ResponseMetadata["model_name"] != "m" {
		t.Fatalf("message_start chunk: %+v", chunks[0])
	}
	startBlock := messages.BlockToMap(chunks[1].ContentBlocks[0])
	if startBlock["type"] != "tool_call_chunk" || startBlock["id"] != "toolu_1" || startBlock["name"] != "search" {
		t.Fatalf("start chunk block: %+v", startBlock)
	}
	if args := messages.BlockToMap(chunks[2].ContentBlocks[0]); args["args"] != `{"q":` {
		t.Fatalf("first args slice: %+v", args)
	}
	if args := messages.BlockToMap(chunks[3].ContentBlocks[0]); args["args"] != `"weather"}` {
		t.Fatalf("second args slice: %+v", args)
	}
	for i, chunk := range chunks {
		if len(chunk.ToolCalls) != 0 {
			t.Fatalf("chunk[%d] must not carry assembled tool calls: %+v", i, chunk.ToolCalls)
		}
	}
	if chunks[4].UsageMetadata.OutputTokens != 7 || chunks[4].ResponseMetadata["stop_reason"] != "tool_use" {
		t.Fatalf("terminal chunk: %+v %+v", chunks[4].UsageMetadata, chunks[4].ResponseMetadata)
	}

	output := finalOutput(t, recorder)
	if len(output.ToolCalls) != 1 {
		t.Fatalf("output tool calls: %+v", output.ToolCalls)
	}
	call := output.ToolCalls[0]
	if call.ID != "toolu_1" || call.Name != "search" || call.Args["q"] != "weather" {
		t.Fatalf("output tool call: %+v", call)
	}
	// Python parity: the provider-side output usage comes from the
	// message_delta event alone (chat_models.py:2810-2812); message_start's
	// input tokens never merge in.
	if output.UsageMetadata.OutputTokens != 7 || output.UsageMetadata.TotalTokens != 7 {
		t.Fatalf("output usage: %+v", output.UsageMetadata)
	}
	if output.ResponseMetadata["stop_reason"] != "tool_use" {
		t.Fatalf("output metadata: %+v", output.ResponseMetadata)
	}
}

func TestStreamToolUseStartWithInput(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_2","name":"lookup","input":{"a":1}}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)

	output := finalOutput(t, recorder)
	if len(output.ToolCalls) != 1 || output.ToolCalls[0].Args["a"] != float64(1) {
		t.Fatalf("output tool calls: %+v", output.ToolCalls)
	}
}

func TestStreamRedactedThinkingBlock(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"ZW5j","id":"rt_1"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)

	output := finalOutput(t, recorder)
	if len(output.ContentBlocks) != 1 {
		t.Fatalf("output blocks: %+v", output.ContentBlocks)
	}
	bm := messages.BlockToMap(output.ContentBlocks[0])
	if bm["type"] != "reasoning" || bm["data"] != "ZW5j" || bm["id"] != "rt_1" {
		t.Fatalf("redacted thinking block: %+v", bm)
	}
}

func TestStreamThinkingStartPrefilled(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"initial","signature":"sig_0"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)

	output := finalOutput(t, recorder)
	if len(output.ContentBlocks) != 1 {
		t.Fatalf("output blocks: %+v", output.ContentBlocks)
	}
	bm := messages.BlockToMap(output.ContentBlocks[0])
	if bm["reasoning"] != "initial" || bm["signature"] != "sig_0" {
		t.Fatalf("thinking block: %+v", bm)
	}
}

func TestStreamFinishOpenBlocksOnMessageStop(t *testing.T) {
	// message_stop without content_block_stop must flush the open text block.
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	// Python parity: message_start yields an identity chunk (model_name) even
	// with empty usage, so 2 chunks: identity + the flushed text.
	if len(chunks) != 2 || chunks[0].ResponseMetadata["model_name"] != "m" || chunks[1].Content != "hi" {
		t.Fatalf("chunks: %+v", chunks)
	}
	output := finalOutput(t, recorder)
	if output.Content != "hi" {
		t.Fatalf("output content: %q", output.Content)
	}
	if len(output.ContentBlocks) != 1 || messages.BlockToMap(output.ContentBlocks[0])["text"] != "hi" {
		t.Fatalf("output blocks not flushed: %+v", output.ContentBlocks)
	}
}

func TestStreamErrorEvent(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`),
	)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	defer stream.Close()
	// The message_start identity chunk yields first (Python parity); the
	// error surfaces on the following Next.
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); err == nil ||
		!strings.Contains(err.Error(), "Overloaded") {
		t.Fatalf("stream error event: %v", err)
	}
}

func TestStreamErrorEventWithoutMessage(t *testing.T) {
	server := streamServer(
		sse("error", `{"type":"error","error":{"type":"api_error"}}`),
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	_, _, err = stream.Next(t.Context())
	if err == nil || err.Error() != "anthropic stream error" {
		t.Fatalf("stream error event without message: %v", err)
	}
}

func TestStreamDoneMarker(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		"event: message_stop\ndata: [DONE]\n\n",
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)
	// Python parity: the message_start identity chunk is the only chunk; the
	// [DONE] marker contributes nothing.
	if len(chunks) != 1 || chunks[0].ResponseMetadata["model_name"] != "m" {
		t.Fatalf("chunks: %+v", chunks)
	}
	if output := finalOutput(t, recorder); output.ID != "msg_1" {
		t.Fatalf("output: %+v", output)
	}
}

func TestStreamInvalidEventJSON(t *testing.T) {
	server := streamServer("event: message_start\ndata: {not json}\n\n")
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	_, _, err = stream.Next(t.Context())
	if err == nil || !strings.Contains(err.Error(), "decode anthropic stream event") {
		t.Fatalf("invalid event json: %v", err)
	}
}

func TestStreamUnknownEventsIgnored(t *testing.T) {
	server := streamServer(
		sse("ping", `{"type":"ping"}`),
		sse("message_start", streamMessageStart),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"mystery_delta","text":"x"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":5}`),
		sse("message_delta", `{"type":"message_delta","delta":{},"usage":{}}`),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		// data payload without "type": the event name line drives dispatch.
		sse("message_stop", `{}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)
	// Python parity: message_start yields the identity chunk, message_delta
	// yields the terminal chunk unconditionally (empty usage counts as zero),
	// then the text delta; unknown events contribute nothing.
	if len(chunks) != 3 || chunks[0].ResponseMetadata["model_name"] != "m" || chunks[2].Content != "ok" {
		t.Fatalf("chunks: %+v", chunks)
	}
	if output := finalOutput(t, recorder); output.Content != "ok" {
		t.Fatalf("output: %+v", output)
	}
}

func TestStreamNextWithCanceledContext(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := stream.Next(canceled); err == nil {
		t.Fatal("Next with canceled context should fail")
	}
}

func TestStreamEOFWithoutMessageStop(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)
	if len(chunks) != 2 || chunks[0].ResponseMetadata["model_name"] != "m" || chunks[1].Content != "partial" {
		t.Fatalf("chunks: %+v", chunks)
	}
	if output := finalOutput(t, recorder); output.ID != "msg_1" {
		t.Fatalf("output: %+v", output)
	}
}

func TestStreamBuildRequestError(t *testing.T) {
	bad := messages.Human("")
	bad.ContentBlocks = []messages.ContentBlock{
		messages.ParseContentBlock(map[string]any{"type": "image"}),
	}
	model := NewChatModel(modelconfig.WithBaseURL("http://127.0.0.1:1"), modelconfig.WithModel("m"))
	if _, err := model.Stream(t.Context(), []messages.Message{bad}); err == nil {
		t.Fatal("stream with invalid content block should fail")
	}
}

func TestStreamTransportError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
	url := server.URL
	server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(url), modelconfig.WithModel("m"))
	if _, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")}); err == nil {
		t.Fatal("stream to a dead server should fail")
	}
}

// stubHandler fails events of a single kind, to exercise callback error paths.
type stubHandler struct {
	failOn callbacks.EventKind
	err    error
}

func (h stubHandler) HandleEvent(_ context.Context, event callbacks.Event) error {
	if event.Kind == h.failOn {
		return h.err
	}
	return nil
}

var errStub = errors.New("stub callback failure")

func TestStreamProtocolCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(stubHandler{failOn: callbacks.EventChatModelProtocol, err: errStub})),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	// The message_start identity chunk carries no protocol event; the
	// content_block_start skeleton on the next event is what fails.
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); !errors.Is(err, errStub) {
		t.Fatalf("protocol callback error should propagate: %v", err)
	}
}

func TestStreamChunkCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`),
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(stubHandler{failOn: callbacks.EventChatModelStream, err: errStub})),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	if _, _, err := stream.Next(t.Context()); !errors.Is(err, errStub) {
		t.Fatalf("stream callback error should propagate: %v", err)
	}
}

func TestStreamFlushOpenToolAndThinkingBlocks(t *testing.T) {
	// message_stop with tool and thinking blocks still open must flush both.
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"search"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":\"x\"}"}}`),
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"hmm"}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)

	output := finalOutput(t, recorder)
	if len(output.ToolCalls) != 1 || output.ToolCalls[0].Args["q"] != "x" {
		t.Fatalf("flushed tool call: %+v", output.ToolCalls)
	}
	foundReasoning := false
	for _, block := range output.ContentBlocks {
		if messages.BlockToMap(block)["reasoning"] == "hmm" {
			foundReasoning = true
		}
	}
	if !foundReasoning {
		t.Fatalf("flushed thinking block missing: %+v", output.ContentBlocks)
	}
}

func TestStreamScannerError(t *testing.T) {
	// A truncated body (Content-Length larger than what is sent) makes the
	// stream reader fail mid-scan.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Length", "10000")
		_, _ = fmt.Fprint(w, sse("message_start", streamMessageStart))
	}))
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	// The message_start identity chunk yields before the truncated body
	// fails the scan.
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); err == nil {
		t.Fatal("truncated stream body should fail")
	}
}

func TestStreamInvalidBaseURL(t *testing.T) {
	model := NewChatModel(modelconfig.WithBaseURL("://invalid-url"), modelconfig.WithModel("m"))
	if _, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")}); err == nil {
		t.Fatal("stream with invalid base URL should fail")
	}
}

// failAfterHandler fails the (after+1)-th callback event of a kind, so tests
// can force an error at each successive emit site along the stream pipeline.
type failAfterHandler struct {
	kind  callbacks.EventKind
	after int
	count int
	err   error
}

func (h *failAfterHandler) HandleEvent(_ context.Context, event callbacks.Event) error {
	if event.Kind == h.kind {
		h.count++
		if h.count > h.after {
			return h.err
		}
	}
	return nil
}

// richStreamFrames exercises every content-block kind in a deterministic
// order: text, tool_use, thinking, redacted_thinking.
func richStreamFrames() []string {
	return []string{
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"search"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
		sse("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"thinking","thinking":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"t"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":2}`),
		sse("content_block_start", `{"type":"content_block_start","index":3,"content_block":{"type":"redacted_thinking","data":"ZW5j"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":3}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	}
}

func TestStreamProtocolCallbackFailureAtEachStep(t *testing.T) {
	// Protocol events for richStreamFrames: message start, then one event per
	// content-block start/delta/stop, then message finish (13 total). Failing
	// at each successive event exercises every emitProtocol error branch.
	for step := 1; step <= 13; step++ {
		t.Run(fmt.Sprintf("step_%d", step), func(t *testing.T) {
			server := streamServer(richStreamFrames()...)
			defer server.Close()

			handler := &failAfterHandler{kind: callbacks.EventChatModelProtocol, after: step - 1, err: errStub}
			model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
			stream, err := model.Stream(
				t.Context(),
				[]messages.Message{messages.Human("hi")},
				runnables.WithCallbacks(callbacks.NewManager(handler)),
			)
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			defer stream.Close()
			for {
				if _, _, err := stream.Next(t.Context()); err != nil {
					if !errors.Is(err, errStub) {
						t.Fatalf("unexpected error: %v", err)
					}
					return
				}
			}
		})
	}
}

func TestStreamChunkCallbackFailureAtEachStep(t *testing.T) {
	// Stream chunks for richStreamFrames: text delta, tool start, tool delta,
	// thinking delta, tool stop (5 total).
	for step := 1; step <= 5; step++ {
		t.Run(fmt.Sprintf("step_%d", step), func(t *testing.T) {
			server := streamServer(richStreamFrames()...)
			defer server.Close()

			handler := &failAfterHandler{kind: callbacks.EventChatModelStream, after: step - 1, err: errStub}
			model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
			stream, err := model.Stream(
				t.Context(),
				[]messages.Message{messages.Human("hi")},
				runnables.WithCallbacks(callbacks.NewManager(handler)),
			)
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			defer stream.Close()
			for {
				if _, _, err := stream.Next(t.Context()); err != nil {
					if !errors.Is(err, errStub) {
						t.Fatalf("unexpected error: %v", err)
					}
					return
				}
			}
		})
	}
}

func TestStreamEndCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(stubHandler{failOn: callbacks.EventChatModelEnd, err: errStub})),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	// The message_start identity chunk yields first; the end event fires at
	// message_stop on the following Next.
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); !errors.Is(err, errStub) {
		t.Fatalf("end callback error should propagate: %v", err)
	}
}

func TestStreamFlushCallbackError(t *testing.T) {
	// Flushing an open text block at message_stop can also surface a callback
	// error from finishOpenBlocks.
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	handler := &failAfterHandler{kind: callbacks.EventChatModelProtocol, after: 2, err: errStub}
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(handler)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		if _, _, err := stream.Next(t.Context()); err != nil {
			if !errors.Is(err, errStub) {
				t.Fatalf("unexpected error: %v", err)
			}
			return
		}
	}
}

func TestStreamWithoutCallbacks(t *testing.T) {
	// With no callbacks registered, emitStream/emitProtocol short-circuit.
	server := streamServer(richStreamFrames()...)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	chunks := drainStream(t, stream)
	if len(chunks) == 0 {
		t.Fatal("expected chunks without callbacks")
	}
}

func TestStreamEmptyEventIgnored(t *testing.T) {
	// A blank line with no accumulated data is skipped.
	server := streamServer(
		"event: noop\n\n",
		sse("message_start", streamMessageStart),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)
	if output := finalOutput(t, recorder); output.ID != "msg_1" {
		t.Fatalf("output: %+v", output)
	}
}

func TestStreamDoneMarkerEndCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		"event: message_stop\ndata: [DONE]\n\n",
	)
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(stubHandler{failOn: callbacks.EventChatModelEnd, err: errStub})),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); !errors.Is(err, errStub) {
		t.Fatalf("end callback error on [DONE] should propagate: %v", err)
	}
}

func TestStreamEOFEndCallbackError(t *testing.T) {
	server := streamServer(sse("message_start", streamMessageStart))
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(stubHandler{failOn: callbacks.EventChatModelEnd, err: errStub})),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("message_start chunk: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); !errors.Is(err, errStub) {
		t.Fatalf("end callback error on EOF should propagate: %v", err)
	}
}

func TestStreamMessageDeltaWithoutMessageStart(t *testing.T) {
	// Without message_start the accumulated output has no ResponseMetadata;
	// message_delta must initialize it before recording the stop reason.
	server := streamServer(
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	drainStream(t, stream)
	if output := finalOutput(t, recorder); output.ResponseMetadata["stop_reason"] != "end_turn" {
		t.Fatalf("output metadata: %+v", output.ResponseMetadata)
	}
}

func TestStreamFlushToolBlockCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"search"}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	handler := &failAfterHandler{kind: callbacks.EventChatModelProtocol, after: 2, err: errStub}
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(handler)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		if _, _, err := stream.Next(t.Context()); err != nil {
			if !errors.Is(err, errStub) {
				t.Fatalf("unexpected error: %v", err)
			}
			return
		}
	}
}

func TestStreamFlushThinkingBlockCallbackError(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"t"}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	handler := &failAfterHandler{kind: callbacks.EventChatModelProtocol, after: 2, err: errStub}
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(handler)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		if _, _, err := stream.Next(t.Context()); err != nil {
			if !errors.Is(err, errStub) {
				t.Fatalf("unexpected error: %v", err)
			}
			return
		}
	}
}

func TestStreamUnmarshalableToolArgs(t *testing.T) {
	ai := messages.AI("")
	ai.ToolCalls = []messages.ToolCall{{
		ID:   "toolu_1",
		Name: "search",
		Args: map[string]any{"bad": func() {}},
	}}
	model := NewChatModel(modelconfig.WithBaseURL("http://127.0.0.1:1"), modelconfig.WithModel("m"))
	if _, err := model.Stream(t.Context(), []messages.Message{ai}); err == nil {
		t.Fatal("stream with unmarshalable tool args should fail")
	}
}

// TestStreamMalformedToolArgumentsDegradeToInvalid locks Python's stance:
// the stream path never parses tool args (chat_models.py appends nothing at
// content_block_stop) — invalid JSON degrades to an invalid tool call in the
// assembled output (the consumer's parse_partial_json job), and the stream
// completes without an error event.
func TestStreamMalformedToolArgumentsDegradeToInvalid(t *testing.T) {
	// The accumulated input_json_delta payload is not valid JSON.
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_bad","name":"search"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{not json"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("m"))
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("malformed args must not fail the stream: %v", err)
		}
		if !ok {
			break
		}
	}
	var errorEvents int
	for _, event := range recorder.Events() {
		if event.Kind == callbacks.EventChatModelError {
			errorEvents++
		}
	}
	if errorEvents != 0 {
		t.Fatal("malformed args must not emit a chat-model error callback")
	}
	output := finalOutput(t, recorder)
	if len(output.InvalidToolCalls) != 1 || output.InvalidToolCalls[0].ID != "toolu_bad" {
		t.Fatalf("invalid tool calls: %+v", output.InvalidToolCalls)
	}
	if len(output.ToolCalls) != 0 {
		t.Fatalf("tool calls: %+v", output.ToolCalls)
	}
}

func TestStreamAcceptsLargeToolArgumentDeltas(t *testing.T) {
	// A single SSE data line well beyond bufio.Scanner's 64KB default. The
	// delta is a valid JSON string (arguments are validated at block stop),
	// so the stream must complete rather than fail on "token too long".
	bigArgs := strings.Repeat("x", 200*1024)
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_big","name":"search"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":\"`+bigArgs+`\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, recorder := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)
	if len(chunks) == 0 {
		t.Fatal("expected chunks from a >64KB delta stream")
	}
	output := finalOutput(t, recorder)
	if len(output.ToolCalls) != 1 || output.ToolCalls[0].ID != "toolu_big" {
		t.Fatalf("output tool calls: %+v", output.ToolCalls)
	}
	if got, _ := output.ToolCalls[0].Args["q"].(string); got != bigArgs {
		t.Fatalf("args[q] length = %d, want %d", len(got), len(bigArgs))
	}
}

// TestAnthropicStreamSignatureDeltaChunk ports Python's
// test_signature_delta_preserves_empty_thinking_field (test_chat_models.py:4485):
// a signature_delta yields a thinking-block chunk whose thinking field is
// empty but whose signature is present — the signature is mandatory for
// replaying the block to the API, so consumers aggregating chunks must see it.
func TestAnthropicStreamSignatureDeltaChunk(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think."}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	var signatureSeen bool
	for _, chunk := range chunks {
		for _, block := range chunk.ContentBlocks {
			if rb, ok := block.(messages.ReasoningBlock); ok {
				if rb.Extras["signature"] == "sig_abc" {
					signatureSeen = true
					if rb.Reasoning != "" {
						t.Fatalf("signature chunk must carry empty reasoning: %+v", rb)
					}
				}
			}
		}
	}
	if !signatureSeen {
		t.Fatalf("no signature_delta chunk in stream: %+v", chunks)
	}
}

// TestAnthropicStreamServerToolAndAdvisorBlocksForwarded ports Python's
// test_encrypted_advisor_stream_aggregate_replay (test_sonnet55.py:231):
// server_tool_use and advisor_tool_result blocks forward whole (advisor
// filtered to its documented keys, caller dropped) so the aggregated message
// can replay mid-conversation server-tool turns.
func TestAnthropicStreamServerToolAndAdvisorBlocksForwarded(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvu_1","name":"advisor","input":{"q":"hi"}}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"advisor_tool_result","tool_use_id":"srvu_1","content":[{"type":"text","text":"answer"}],"caller":{"ignored":true}}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	var serverTool, advisor bool
	for _, chunk := range chunks {
		for _, block := range chunk.ContentBlocks {
			if ns, ok := block.(messages.NonStandardContentBlock); ok {
				switch ns.Type {
				case "server_tool_use":
					serverTool = true
					if ns.Value["id"] != "srvu_1" || ns.Value["name"] != "advisor" || ns.Value["index"] != 0 {
						t.Fatalf("server_tool_use block = %#v", ns.Value)
					}
				case "advisor_tool_result":
					advisor = true
					if ns.Value["tool_use_id"] != "srvu_1" || ns.Value["index"] != 1 {
						t.Fatalf("advisor block = %#v", ns.Value)
					}
					if _, has := ns.Value["caller"]; has {
						t.Fatalf("advisor block must drop caller: %#v", ns.Value)
					}
					if _, has := ns.Value["content"]; !has {
						t.Fatalf("advisor block must keep content: %#v", ns.Value)
					}
				}
			}
		}
	}
	if !serverTool || !advisor {
		t.Fatalf("forwarded blocks: server_tool_use=%v advisor=%v", serverTool, advisor)
	}
}

// TestAnthropicStreamCitationsAndCompactionDeltas locks the forwarded shapes:
// a citations_delta chunk carries citations=[citation] on a text block
// (chat_models.py:2749-2758) and a compaction_delta a "compaction" block
// (chat_models.py:2797-2806).
func TestAnthropicStreamCitationsAndCompactionDeltas(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":{"type":"citation","cited_text":"doc"}}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"compaction_delta","encrypted_content":"enc_1"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	var citationSeen, compactionSeen bool
	for _, chunk := range chunks {
		for _, block := range chunk.ContentBlocks {
			switch b := block.(type) {
			case messages.TextBlock:
				if cits, ok := b.Extras["citations"].([]any); ok && len(cits) == 1 {
					citationSeen = true
					if cit, _ := cits[0].(map[string]any); cit["cited_text"] != "doc" {
						t.Fatalf("citation = %#v", cits[0])
					}
				}
			case messages.NonStandardContentBlock:
				if b.Type == "compaction" {
					compactionSeen = true
					if b.Value["encrypted_content"] != "enc_1" {
						t.Fatalf("compaction block = %#v", b.Value)
					}
				}
			}
		}
	}
	if !citationSeen || !compactionSeen {
		t.Fatalf("citation=%v compaction=%v", citationSeen, compactionSeen)
	}
}
