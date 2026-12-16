package anthropic

import (
	"context"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// echoTool is a minimal bound tool for the repro.
type echoTool struct{}

func (echoTool) Name() string        { return "Echo" }
func (echoTool) Description() string { return "echo the input" }
func (echoTool) ArgsSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{"q": schema.String("query")}, "q")
}
func (echoTool) Invoke(_ context.Context, _ map[string]any) (tools.Result, error) {
	return tools.Result{Content: "ok"}, nil
}

// TestStreamThinkingToolRound locks issue #4's surface: thinking_delta text
// chunks reach the Stream iterator on tool rounds (here WITHOUT a
// content_block_start for the thinking block — a compatible-endpoint
// omission), and the aggregated output keeps the thinking block.
func TestIssue4ThinkingDeltasReachIteratorOnToolRounds(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"call the tool."}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo","input":{}}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"hi\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	recorder := callbacks.NewRecorder()
	base := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("deepseek-v4-flash"),
	).WithThinking(map[string]any{"type": "enabled"})
	bound, err := base.BindTools([]tools.Tool{echoTool{}})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	stream, err := bound.Stream(
		t.Context(),
		[]messages.Message{messages.Human("call Echo")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	chunks := drainStream(t, stream)

	textChunks := 0
	for _, chunk := range chunks {
		for _, block := range chunk.ContentBlocks {
			if rb, ok := block.(messages.ReasoningBlock); ok && rb.Reasoning != "" {
				textChunks++
			}
		}
	}
	if textChunks != 2 {
		t.Errorf("iterator yielded %d non-empty ReasoningBlock chunks, want 2", textChunks)
	}
	output := finalOutput(t, recorder)
	hasThinking := false
	for _, block := range output.ContentBlocks {
		if rb, ok := block.(messages.ReasoningBlock); ok && rb.Reasoning != "" {
			hasThinking = true
		}
	}
	if !hasThinking {
		t.Errorf("aggregated output has no thinking block: %+v", output.ContentBlocks)
	}
}
