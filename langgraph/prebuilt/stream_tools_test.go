package prebuilt

import (
	"context"
	"errors"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/langchain/tools"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/graph"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// Mirrors TestSyncGraphSyncTool.test_started_finished_cycle and
// test_emit_output_delta_produces_delta_events in
// libs/langgraph/tests/test_tool_stream_handler.py (#9778/#9779).
func TestToolsStreamModeEvents(t *testing.T) {
	echo, err := tools.NewFunc("echo", "echo", schema.Object(map[string]schema.Schema{"text": schema.String("")}),
		func(ctx context.Context, args map[string]any) (tools.Result, error) {
			if err := tools.EmitOutputDelta(ctx, "tc1", "a"); err != nil {
				return tools.Result{}, err
			}
			if err := tools.EmitOutputDelta(ctx, "tc1", "b"); err != nil {
				return tools.Result{}, err
			}
			return tools.Result{Content: "echoed:hi"}, nil
		})
	if err != nil {
		t.Fatalf("NewFunc() error = %v", err)
	}
	toolNode, err := tools.NewToolNode([]tools.Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	g := graph.NewStateGraph()
	g.AddReducer("messages", channels.MessagesReducer)
	g.AddNode("caller", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		msg := messages.AI("")
		msg.ToolCalls = []messages.ToolCall{{ID: "tc1", Name: "echo", Args: map[string]any{"text": "hi"}}}
		return map[string]any{"messages": []messages.Message{msg}}, nil
	})
	AddToolNode(g, "tools", toolNode)
	g.AddEdge(types.START, "caller")
	g.AddEdge("caller", "tools")
	g.AddEdge("tools", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	var events []graph.ToolsPayload
	for chunk, err := range cg.Stream(t.Context(), map[string]any{"messages": []messages.Message{}},
		graph.StreamOptions{Modes: []graph.StreamMode{graph.StreamTools}}) {
		if err != nil {
			t.Fatalf("Stream() error = %v", err)
		}
		if chunk.Mode != graph.StreamTools {
			continue
		}
		payload, ok := chunk.Payload.(graph.ToolsPayload)
		if !ok {
			t.Fatalf("payload = %T, want ToolsPayload", chunk.Payload)
		}
		events = append(events, payload)
	}
	if len(events) != 4 {
		t.Fatalf("events = %+v, want 4", events)
	}
	want := []string{"tool-started", "tool-output-delta", "tool-output-delta", "tool-finished"}
	for i, name := range want {
		if events[i]["event"] != name {
			t.Errorf("event[%d] = %v, want %s", i, events[i]["event"], name)
		}
		if events[i]["tool_call_id"] != "tc1" {
			t.Errorf("event[%d] tool_call_id = %v", i, events[i]["tool_call_id"])
		}
	}
	if events[0]["tool_name"] != "echo" {
		t.Fatalf("tool_name = %v", events[0]["tool_name"])
	}
	input, ok := events[0]["input"].(map[string]any)
	if !ok || input["text"] != "hi" {
		t.Fatalf("tool input = %v, want text=hi", events[0]["input"])
	}
	if events[1]["delta"] != "a" || events[2]["delta"] != "b" {
		t.Fatalf("deltas = %v / %v, want a / b", events[1]["delta"], events[2]["delta"])
	}
	output, ok := events[3]["output"].(messages.Message)
	if !ok || output.Content != "echoed:hi" {
		t.Fatalf("tool output = %v, want echoed:hi", events[3]["output"])
	}
}

func TestToolsStreamModeErrorEvent(t *testing.T) {
	boom, err := tools.NewFunc("boom", "boom", schema.Object(nil),
		func(context.Context, map[string]any) (tools.Result, error) {
			return tools.Result{}, errors.New("boom failed")
		})
	if err != nil {
		t.Fatalf("NewFunc() error = %v", err)
	}
	toolNode, err := tools.NewToolNode([]tools.Tool{boom})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	g := graph.NewStateGraph()
	g.AddReducer("messages", channels.MessagesReducer)
	g.AddNode("caller", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		msg := messages.AI("")
		msg.ToolCalls = []messages.ToolCall{{ID: "tc1", Name: "boom", Args: map[string]any{}}}
		return map[string]any{"messages": []messages.Message{msg}}, nil
	})
	AddToolNode(g, "tools", toolNode)
	g.AddEdge(types.START, "caller")
	g.AddEdge("caller", "tools")
	g.AddEdge("tools", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	var events []graph.ToolsPayload
	for chunk, err := range cg.Stream(t.Context(), map[string]any{"messages": []messages.Message{}},
		graph.StreamOptions{Modes: []graph.StreamMode{graph.StreamTools}}) {
		if err != nil {
			t.Fatalf("Stream() error = %v", err)
		}
		if payload, ok := chunk.Payload.(graph.ToolsPayload); ok {
			events = append(events, payload)
		}
	}
	if len(events) != 2 || events[0]["event"] != "tool-started" || events[1]["event"] != "tool-error" {
		t.Fatalf("events = %+v, want started then error", events)
	}
	if events[1]["message"] != "boom failed" {
		t.Fatalf("error message = %v", events[1]["message"])
	}
}
