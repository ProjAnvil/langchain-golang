package openai

// Direct tests of the projection stream's tool-name resolution: the bound
// structured tool names the key_name filter (Python derives the same name
// from convert_to_openai_tool(schema), chat_models.py:2804-2807), the forced
// tool_choice is the fallback shape of the same bind, and neither resolvable
// disables the filter.

import (
	"context"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/tools"
)

func nameTool(t *testing.T, name string) tools.Tool {
	t.Helper()
	tool, err := tools.NewSimple(name, "names the structured tool", func(_ context.Context, _ string) (tools.Result, error) {
		return tools.Result{}, nil
	})
	if err != nil {
		t.Fatalf("tool: %v", err)
	}
	return tool
}

func TestStructuredToolNameResolution(t *testing.T) {
	single := ChatModel{boundTools: []tools.Tool{nameTool(t, "person")}}
	if got := single.structuredToolName(); got != "person" {
		t.Fatalf("single bound tool = %q, want person", got)
	}

	// Multiple bound tools fall back to the forced tool-choice name.
	forced := ChatModel{
		boundTools: []tools.Tool{nameTool(t, "a"), nameTool(t, "b")},
		toolChoice: func() *ToolChoice { tc := ToolChoiceFunction("person"); return &tc }(),
	}
	if got := forced.structuredToolName(); got != "person" {
		t.Fatalf("tool_choice fallback = %q, want person", got)
	}

	// Neither resolvable disables the filter.
	if got := (ChatModel{}).structuredToolName(); got != "" {
		t.Fatalf("unbound = %q, want empty", got)
	}
}

func TestToolChoiceToolNameShapes(t *testing.T) {
	if _, ok := toolChoiceToolName(nil); ok {
		t.Fatal("nil choice resolves nothing")
	}
	if _, ok := toolChoiceToolName(ptrToolChoice(ToolChoiceAuto())); ok {
		t.Fatal("mode strings resolve nothing")
	}
	if name, ok := toolChoiceToolName(ptrToolChoice(ToolChoiceFunction("person"))); !ok || name != "person" {
		t.Fatalf("function choice = %q ok=%v", name, ok)
	}
	if _, ok := toolChoiceToolName(ptrToolChoice(ToolChoiceRaw(map[string]any{"type": "file_search"}))); ok {
		t.Fatal("raw passthrough objects resolve nothing")
	}
	// An empty function name disables the filter rather than matching "".
	if name, ok := toolChoiceToolName(ptrToolChoice(ToolChoice{value: map[string]any{
		"type":     "function",
		"function": map[string]any{"name": ""},
	}})); ok || name != "" {
		t.Fatalf("empty name = %q ok=%v, want ok=false", name, ok)
	}
}

func ptrToolChoice(tc ToolChoice) *ToolChoice { return &tc }

// The projection with a disabled filter (empty name, the unresolvable-bind
// fallback) forwards every slice — the pre-filter behavior preserved.
func TestToolArgsProjectionUnfilteredStillForwards(t *testing.T) {
	wrong := messages.AI("")
	wrong.ContentBlocks = []messages.ContentBlock{
		messages.ToolCallChunkBlock{ID: "w", Name: "Wrong", Index: 0},
		messages.ToolCallChunkBlock{Args: `{"unrelated": 1}`, Index: 0},
	}
	stream := &toolArgsProjectionStream{
		upstream: runnables.NewSliceStream([]messages.Message{wrong}),
		filter:   messages.NewToolArgsFilter(""),
	}
	forwarded, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	joined := ""
	for _, msg := range forwarded {
		joined += msg.Content
	}
	if !strings.Contains(joined, "unrelated") {
		t.Fatalf("forwarded = %q, want every slice", joined)
	}
}
