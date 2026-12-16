package agents

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	anthropic "github.com/projanvil/langchain-golang/partners/anthropic"
)

// issue4SSE serves one frame per write in SSE shape.
func issue4SSE(w http.ResponseWriter, event, data string) {
	_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, data)
}

// TestIssue4AgentToolRoundKeepsThinkingBlocks reproduces issue #4 at the
// agent level: a thinking + tool_use streamed round must assemble a final
// message carrying BOTH the thinking blocks (with text and signature) and the
// tool calls, so replaying the history satisfies thinking-continuity checks.
func TestIssue4AgentToolRoundKeepsThinkingBlocks(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		issue4SSE(w, "message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":3,"output_tokens":0}}}`)
		issue4SSE(w, "content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}`)
		issue4SSE(w, "content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}`)
		issue4SSE(w, "content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"call Echo."}}`)
		issue4SSE(w, "content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc"}}`)
		issue4SSE(w, "content_block_stop", `{"type":"content_block_stop","index":0}`)
		issue4SSE(w, "content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"Echo","input":{}}}`)
		issue4SSE(w, "content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}`)
		issue4SSE(w, "content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"hi\"}"}}`)
		issue4SSE(w, "content_block_stop", `{"type":"content_block_stop","index":1}`)
		issue4SSE(w, "message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`)
		issue4SSE(w, "message_stop", `{"type":"message_stop"}`)
	}))
	defer server.Close()

	model := anthropic.NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("m"),
	).WithThinking(map[string]any{"type": "enabled"})
	echo, err := tools.NewFunc("Echo", "echo the input",
		schema.Object(map[string]schema.Schema{"q": schema.String("query")}, "q"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "echoed"}, nil
		})
	if err != nil {
		t.Fatalf("NewFunc: %v", err)
	}
	agent, err := CreateAgent(model, []tools.Tool{echo})
	if err != nil {
		t.Fatalf("CreateAgent: %v", err)
	}

	stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("call Echo")})
	if err != nil {
		t.Fatalf("StreamEvents: %v", err)
	}
	defer stream.Close()

	var endMsg messages.Message
	var reasoningDeltas int
	for {
		ev, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		if ev.Type == StreamModelDelta && ev.Delta != nil {
			if delta, ok := ev.Delta.Delta.(messages.NonStandardContentBlock); ok && delta.Type == "reasoning-delta" {
				reasoningDeltas++
			}
		}
		if ev.Type == StreamModelEnd && ev.Message != nil {
			endMsg = *ev.Message
		}
	}

	var hasThinkingText, hasSignature, hasToolCall bool
	for _, block := range endMsg.ContentBlocks {
		switch b := block.(type) {
		case messages.ReasoningBlock:
			if b.Reasoning != "" {
				hasThinkingText = true
			}
			if sig, _ := b.Extras["signature"].(string); sig != "" {
				hasSignature = true
			}
		case messages.ToolCallBlock:
			hasToolCall = true
		}
	}
	if reasoningDeltas == 0 {
		t.Errorf("no reasoning-delta model_delta events observed")
	}
	if !hasThinkingText || !hasSignature {
		t.Errorf("model_end message lost thinking (text=%v signature=%v): %+v", hasThinkingText, hasSignature, endMsg.ContentBlocks)
	}
	if !hasToolCall {
		t.Errorf("model_end message lost the tool call: %+v", endMsg.ContentBlocks)
	}
}
