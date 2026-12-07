package anthropic

import (
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
)

const streamUsageMessageStart = `{"type":"message_start","message":{"id":"msg_u","type":"message","role":"assistant","model":"claude","content":[],"usage":{"input_tokens":25,"cache_read_input_tokens":100,"cache_creation_input_tokens":50,"output_tokens":1}}}`

// streamUsageServer yields one text block plus a message_delta carrying final
// usage, mirroring the wire shape Python's _stream tests rely on.
func streamUsageServer(t *testing.T, deltaFrame string) *httptest.Server {
	t.Helper()
	return streamServer(
		sse("message_start", streamUsageMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_delta", deltaFrame),
		sse("message_stop", `{"type":"message_stop"}`),
	)
}

func usageCarryingChunks(chunks []messages.Message) []messages.Message {
	var out []messages.Message
	for _, c := range chunks {
		u := c.UsageMetadata
		if u.InputTokens > 0 || u.OutputTokens > 0 || u.TotalTokens > 0 {
			out = append(out, c)
		}
	}
	return out
}

// TestStreamYieldsUsageChunk mirrors Python's _stream (chat_models.py:1702-1725):
// the message_delta event yields a terminal empty-content chunk carrying
// usage_metadata and stop_reason, so consumers aggregating over chunks see the
// token counts without touching callbacks.
func TestStreamYieldsUsageChunk(t *testing.T) {
	// Python computes the chunk's usage from the message_delta event alone
	// (chat_models.py:2810-2812): the current API reports the COMPLETE usage
	// there (input tokens + cache breakdown), and message_start's chunk
	// deliberately carries no usage (chat_models.py:2649-2650).
	server := streamUsageServer(t, `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":25,"cache_read_input_tokens":100,"cache_creation_input_tokens":50,"output_tokens":5}}`)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	usageChunks := usageCarryingChunks(chunks)
	if len(usageChunks) != 1 {
		t.Fatalf("usage chunks: got %d want 1 (chunks: %+v)", len(usageChunks), chunks)
	}
	u := usageChunks[0].UsageMetadata
	// Anthropic's input_tokens excludes cached tokens; the true total adds
	// cache_read + cache_creation back (chat_models.py:3704-3711): 25 + 100
	// + 50 = 175.
	if u.InputTokens != 175 || u.OutputTokens != 5 || u.TotalTokens != 180 {
		t.Fatalf("usage: %+v", u)
	}
	if u.InputTokenDetails == nil ||
		u.InputTokenDetails.CacheRead != 100 ||
		u.InputTokenDetails.CacheCreation != 50 {
		t.Fatalf("input token details: %+v", u.InputTokenDetails)
	}
	if usageChunks[0].Content != "" {
		t.Fatalf("usage chunk content: %q", usageChunks[0].Content)
	}
	if got := usageChunks[0].ResponseMetadata["stop_reason"]; got != "end_turn" {
		t.Fatalf("usage chunk stop_reason: %v", got)
	}
	// The message_start chunk carries model identity but no usage; text
	// deltas keep zero usage too.
	for i, c := range chunks {
		if i == 0 && (c.UsageMetadata.InputTokens != 0 || c.UsageMetadata.OutputTokens != 0) {
			t.Fatalf("message_start chunk must not carry usage: %+v", c.UsageMetadata)
		}
		if c.Content == "Hi" && (c.UsageMetadata.InputTokens != 0 || c.UsageMetadata.OutputTokens != 0) {
			t.Fatalf("text chunk carries usage: %+v", c.UsageMetadata)
		}
	}
}

// TestStreamOldShapeDeltaUsageStaysDeltaOnly locks Python's old-shape
// behavior (chat_models.py:2810-2812): a message_delta carrying only
// output_tokens reports input_tokens 0 on the chunk — the provider never
// merges message_start usage into it.
func TestStreamOldShapeDeltaUsageStaysDeltaOnly(t *testing.T) {
	server := streamUsageServer(t, `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`)
	defer server.Close()

	stream, _ := streamWithRecorder(t, server)
	chunks := drainStream(t, stream)

	usageChunks := usageCarryingChunks(chunks)
	if len(usageChunks) != 1 {
		t.Fatalf("usage chunks: got %d want 1", len(usageChunks))
	}
	u := usageChunks[0].UsageMetadata
	if u.InputTokens != 0 || u.OutputTokens != 5 {
		t.Fatalf("old-shape usage must stay delta-only: %+v", u)
	}
	if d := u.InputTokenDetails; d != nil && (d.CacheRead != 0 || d.CacheCreation != 0) {
		t.Fatalf("old-shape usage must not fabricate cache details: %+v", d)
	}
}

// TestStreamUsageChunkDisabled verifies WithStreamUsage(false) suppresses the
// usage chunk, mirroring Python's stream_usage=False.
func TestStreamUsageChunkDisabled(t *testing.T) {
	server := streamUsageServer(t, `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`)
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("m"),
		WithStreamUsage(false),
	)
	stream, err := model.Stream(t.Context(),
		[]messages.Message{messages.Human("hi")},
		runnables.WithCallbacks(callbacks.NewManager(callbacks.NewRecorder())),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	chunks := drainStream(t, stream)
	if got := usageCarryingChunks(chunks); len(got) != 0 {
		t.Fatalf("usage chunks with stream usage disabled: %+v", got)
	}
}
