package openai

import (
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// TestBuildRequestVerbosityOnly covers verbosity without a response format:
// text.verbosity rides alone (base.py:4966-4971), an empty format object on
// the wire.
func TestBuildRequestVerbosityOnly(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test")).WithVerbosity("low")
	payload, err := model.buildRequest(nil)
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if payload.Text == nil || payload.Text.Verbosity != "low" || payload.Text.Format.Type != "" {
		t.Fatalf("text config = %+v", payload.Text)
	}
}

// TestBuildRequestSystemContentBlocks covers the system-message arm that
// converts structured content blocks into Responses input parts
// (base.py:5321-5362: system messages are regular message items, never
// instructions).
func TestBuildRequestSystemContentBlocks(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	payload, err := model.buildRequest([]messages.Message{{
		Role:          messages.RoleSystem,
		ContentBlocks: []messages.ContentBlock{messages.TextBlock{Text: "be nice"}},
	}})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if len(payload.Input) != 1 {
		t.Fatalf("input items: %d", len(payload.Input))
	}
	parts, ok := payload.Input[0].Content.([]any)
	if !ok || len(parts) == 0 {
		t.Fatalf("system content must be structured parts, got %#v", payload.Input[0].Content)
	}
}

// TestBuildRequestAssistantProviderIDReplay covers the provider-issued id
// ride-along on a plain-content assistant item: non-lc_ ids forward when
// store is not pinned false (base.py:5241-5249).
func TestBuildRequestAssistantProviderIDReplay(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	payload, err := model.buildRequest([]messages.Message{{
		Role: messages.RoleAI, Content: "hi", ID: "msg_9",
	}})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if payload.Input[0].ID != "msg_9" {
		t.Fatalf("item id = %q, want msg_9", payload.Input[0].ID)
	}
}

// TestBuildRequestNativeBlockReplay covers the provider-native block replay
// arms (base.py:5250-5267): a reasoning block with no payload synthesizes
// the bare {type:reasoning} item, and builtin call blocks forward as
// {type,id} items with the store default on.
func TestBuildRequestNativeBlockReplay(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	payload, err := model.buildRequest([]messages.Message{{
		Role: messages.RoleAI,
		ContentBlocks: []messages.ContentBlock{
			messages.NonStandardContentBlock{Type: "reasoning"},
			messages.NonStandardContentBlock{Type: "web_search_call", Value: map[string]any{"id": "ws_1"}},
		},
	}})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	var sawReasoning, sawSearch bool
	for _, item := range payload.Input {
		switch item.Type {
		case "reasoning":
			sawReasoning = true
			if item.Raw["type"] != "reasoning" {
				t.Fatalf("bare reasoning item = %v", item.Raw)
			}
			if _, hasIndex := item.Raw["index"]; hasIndex {
				t.Fatalf("index must be dropped: %v", item.Raw)
			}
		case "web_search_call":
			sawSearch = true
			if item.ID != "ws_1" {
				t.Fatalf("web_search_call id = %q", item.ID)
			}
		}
	}
	if !sawReasoning || !sawSearch {
		t.Fatalf("missing replay items: reasoning=%v search=%v", sawReasoning, sawSearch)
	}
}

// TestBuildRequestCustomToolCallReplayDedup covers the custom_tool_call
// replay with its provider id (store default) plus the function_call skip
// for a call already carried by a content block (base.py:4661-4677,
// 5310-5324).
func TestBuildRequestCustomToolCallReplayDedup(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	payload, err := model.buildRequest([]messages.Message{{
		Role: messages.RoleAI,
		ContentBlocks: []messages.ContentBlock{
			messages.NonStandardContentBlock{Type: "custom_tool_call", Value: map[string]any{
				"call_id": "call_1", "name": "draft", "input": "x", "id": "ct_1",
			}},
		},
		ToolCalls: []messages.ToolCall{{ID: "call_1", Name: "draft", Args: map[string]any{}}},
	}})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if len(payload.Input) != 1 {
		t.Fatalf("deduplicated input items: %d (%+v)", len(payload.Input), payload.Input)
	}
	item := payload.Input[0]
	if item.Type != "custom_tool_call" || item.CallID != "call_1" || item.ID != "ct_1" {
		t.Fatalf("custom_tool_call item = %+v", item)
	}
}

// TestBuildRequestToolCallArgsMarshalError: unmarshalable tool-call
// arguments surface as a request error rather than corrupting the payload.
func TestBuildRequestToolCallArgsMarshalError(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	_, err := model.buildRequest([]messages.Message{{
		Role:      messages.RoleAI,
		ToolCalls: []messages.ToolCall{{ID: "call_2", Name: "g", Args: map[string]any{"bad": make(chan int)}}},
	}})
	if err == nil || !strings.Contains(err.Error(), "marshal tool call arguments") {
		t.Fatalf("err = %v, want marshal failure", err)
	}
}

// TestBindToolsWithOptionsUnknownNameStaysFunction covers the final arm of
// Python's string tool_choice resolution: a name matching neither a bound
// tool nor a well-known builtin type stays a named function choice
// (base.py:2693-2694 leaves the string, which this adapter normalizes to
// the function form).
func TestBindToolsWithOptionsUnknownNameStaysFunction(t *testing.T) {
	server, got := toolChoiceServer(t, toolChoiceResponsesBody)
	model := toolBinderBoundModel(t, server.URL, false, language.ToolChoice("NoSuchTool"))
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	choice, ok := (*got)["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "function" || choice["name"] != "NoSuchTool" {
		t.Fatalf("tool_choice = %v, want named function NoSuchTool", (*got)["tool_choice"])
	}
}
