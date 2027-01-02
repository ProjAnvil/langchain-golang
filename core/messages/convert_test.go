package messages

import (
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestConvertToMessagesStringToHuman(t *testing.T) {
	msgs, err := ConvertToMessages([]any{"hello"})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("len = %d, want 1", len(msgs))
	}
	if msgs[0].Role != RoleHuman {
		t.Fatalf("role = %q, want %q", msgs[0].Role, RoleHuman)
	}
	if msgs[0].Content != "hello" {
		t.Fatalf("content = %q, want %q", msgs[0].Content, "hello")
	}
}

func TestConvertToMessagesDictAssistant(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{"role": "assistant", "content": "hi"}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("len = %d, want 1", len(msgs))
	}
	if msgs[0].Role != RoleAI {
		t.Fatalf("role = %q, want %q", msgs[0].Role, RoleAI)
	}
	if msgs[0].Content != "hi" {
		t.Fatalf("content = %q, want %q", msgs[0].Content, "hi")
	}
}

func TestConvertToMessagesDictContentBlocksRoundTrip(t *testing.T) {
	input := map[string]any{
		"role": "user",
		"content": []any{
			map[string]any{"type": "text", "text": "look at this"},
			map[string]any{"type": "image", "url": "https://example.com/img.png"},
		},
	}
	msgs, err := ConvertToMessages([]any{input})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("len = %d, want 1", len(msgs))
	}
	if msgs[0].Role != RoleHuman {
		t.Fatalf("role = %q, want %q", msgs[0].Role, RoleHuman)
	}
	if len(msgs[0].ContentBlocks) != 2 {
		t.Fatalf("content blocks len = %d, want 2", len(msgs[0].ContentBlocks))
	}
	tb, ok := msgs[0].ContentBlocks[0].(TextBlock)
	if !ok {
		t.Fatalf("block[0] type = %T, want TextBlock", msgs[0].ContentBlocks[0])
	}
	if tb.Text != "look at this" {
		t.Fatalf("block[0] text = %q, want %q", tb.Text, "look at this")
	}
	ib, ok := msgs[0].ContentBlocks[1].(ImageBlock)
	if !ok {
		t.Fatalf("block[1] type = %T, want ImageBlock", msgs[0].ContentBlocks[1])
	}
	if ib.URL != "https://example.com/img.png" {
		t.Fatalf("block[1] url = %q", ib.URL)
	}
}

func TestConvertToMessagesPassesThroughMessage(t *testing.T) {
	original := AI("hi")
	original.Name = "assistant-1"
	original.ID = "m1"
	original.ToolCalls = []ToolCall{{ID: "c1", Name: "search", Args: map[string]any{"q": "x"}}}

	msgs, err := ConvertToMessages([]any{original})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("len = %d, want 1", len(msgs))
	}
	if !reflect.DeepEqual(msgs[0], original) {
		t.Fatalf("message changed in pass-through:\n got %#v\nwant %#v", msgs[0], original)
	}
}

func TestConvertToMessagesUnsupportedInput(t *testing.T) {
	if _, err := ConvertToMessages([]any{42}); err == nil {
		t.Fatal("expected error for int input")
	}
	if _, err := ConvertToMessages([]any{map[string]any{"content": "missing role"}}); err == nil {
		t.Fatal("expected error for dict missing role")
	}
	if _, err := ConvertToMessages([]any{map[string]any{"role": "unknown-role", "content": "x"}}); err == nil {
		t.Fatal("expected error for unknown role")
	}
}

func TestConvertToOpenAIMessages(t *testing.T) {
	msgs := []Message{
		System("rules"),
		Human("hello"),
		AI("answer"),
		Tool("call-1", "result"),
	}
	out, err := ConvertToOpenAIMessages(msgs)
	if err != nil {
		t.Fatalf("ConvertToOpenAIMessages: %v", err)
	}
	wantRoles := []string{"system", "user", "assistant", "tool"}
	if len(out) != len(wantRoles) {
		t.Fatalf("len = %d, want %d", len(out), len(wantRoles))
	}
	for i, want := range wantRoles {
		if out[i]["role"] != want {
			t.Fatalf("out[%d] role = %v, want %q", i, out[i]["role"], want)
		}
	}
	if out[1]["content"] != "hello" {
		t.Fatalf("out[1] content = %v, want %q", out[1]["content"], "hello")
	}
	if out[3]["tool_call_id"] != "call-1" {
		t.Fatalf("out[3] tool_call_id = %v, want %q", out[3]["tool_call_id"], "call-1")
	}
}

func TestConvertToOpenAIMessagesToolCalls(t *testing.T) {
	msg := AI("")
	msg.ToolCalls = []ToolCall{
		{ID: "call_1", Name: "search", Args: map[string]any{"query": "langchain go"}},
	}
	out, err := ConvertToOpenAIMessages([]Message{msg})
	if err != nil {
		t.Fatalf("ConvertToOpenAIMessages: %v", err)
	}
	if len(out) != 1 {
		t.Fatalf("len = %d, want 1", len(out))
	}
	if out[0]["role"] != "assistant" {
		t.Fatalf("role = %v, want assistant", out[0]["role"])
	}
	toolCalls, ok := out[0]["tool_calls"].([]map[string]any)
	if !ok || len(toolCalls) != 1 {
		t.Fatalf("tool_calls = %#v, want 1 element", out[0]["tool_calls"])
	}
	first := toolCalls[0]
	if first["type"] != "function" || first["id"] != "call_1" {
		t.Fatalf("tool_call = %#v", first)
	}
	fn, ok := first["function"].(map[string]any)
	if !ok || fn["name"] != "search" {
		t.Fatalf("function = %#v", first["function"])
	}
	if fn["arguments"] != `{"query":"langchain go"}` {
		t.Fatalf("arguments = %v", fn["arguments"])
	}
}

func TestConvertToOpenAIMessagesContentBlocks(t *testing.T) {
	msg := Human("")
	msg.ContentBlocks = []ContentBlock{
		TextBlock{Text: "look at this"},
		ImageBlock{URL: "https://example.com/img.png"},
	}
	out, err := ConvertToOpenAIMessages([]Message{msg})
	if err != nil {
		t.Fatalf("ConvertToOpenAIMessages: %v", err)
	}
	content, ok := out[0]["content"].([]map[string]any)
	if !ok || len(content) != 2 {
		t.Fatalf("content = %#v, want 2 blocks", out[0]["content"])
	}
	if content[0]["type"] != "text" || content[0]["text"] != "look at this" {
		t.Fatalf("content[0] = %#v", content[0])
	}
	if content[1]["type"] != "image" || content[1]["url"] != "https://example.com/img.png" {
		t.Fatalf("content[1] = %#v", content[1])
	}
}

// Dict-with-name / developer / tool_call_id / tool_calls scenarios mirroring
// Python's test_base.py `_convert_dict_to_message_*` tests.

func TestConvertToMessagesDictWithName(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "human", "content": "hi", "name": "alice",
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].Name != "alice" {
		t.Fatalf("name = %q, want alice", msgs[0].Name)
	}
}

func TestConvertToMessagesDictDeveloperRole(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "developer", "content": "instructions",
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].Role != RoleSystem {
		t.Fatalf("role = %q, want system (developer alias)", msgs[0].Role)
	}
}

func TestConvertToMessagesDictToolCallID(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "tool", "content": "result", "tool_call_id": "call-1",
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].Role != RoleTool || msgs[0].ToolCallID != "call-1" {
		t.Fatalf("message = %#v", msgs[0])
	}
}

func TestConvertToMessagesDictAIToolCalls(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "",
		"tool_calls": []any{map[string]any{
			"id": "c1", "type": "function",
			"function": map[string]any{"name": "search", "arguments": `{"q":"x"}`},
		}},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs[0].ToolCalls) != 1 {
		t.Fatalf("tool calls = %d, want 1", len(msgs[0].ToolCalls))
	}
	tc := msgs[0].ToolCalls[0]
	if tc.ID != "c1" || tc.Name != "search" || tc.Args["q"] != "x" {
		t.Fatalf("tool call = %#v", tc)
	}
}

func TestConvertToMessagesPointer(t *testing.T) {
	msg := AI("hi")
	msgs, err := ConvertToMessages([]any{&msg})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 || msgs[0].Content != "hi" {
		t.Fatalf("pointer pass-through = %#v", msgs)
	}

	var nilMsg *Message
	if _, err := ConvertToMessages([]any{nilMsg}); err == nil {
		t.Fatal("expected error for nil *Message")
	}
}

func TestConvertToMessagesDictEdgeCases(t *testing.T) {
	// "type" is accepted as an alias for "role".
	msgs, err := ConvertToMessages([]any{map[string]any{"type": "user", "content": "hi"}})
	if err != nil {
		t.Fatalf("ConvertToMessages with type key: %v", err)
	}
	if msgs[0].Role != RoleHuman || msgs[0].Content != "hi" {
		t.Fatalf("message = %#v", msgs[0])
	}

	// Non-string role is rejected.
	if _, err := ConvertToMessages([]any{map[string]any{"role": 42, "content": "x"}}); err == nil {
		t.Fatal("expected error for non-string role")
	}

	// Missing content key is rejected.
	if _, err := ConvertToMessages([]any{map[string]any{"role": "human"}}); err == nil {
		t.Fatal("expected error for missing content")
	}

	// nil content becomes the empty string.
	msgs, err = ConvertToMessages([]any{map[string]any{"role": "human", "content": nil}})
	if err != nil {
		t.Fatalf("ConvertToMessages with nil content: %v", err)
	}
	if msgs[0].Content != "" {
		t.Fatalf("nil content = %q, want empty", msgs[0].Content)
	}

	// Unsupported content types are rejected.
	if _, err := ConvertToMessages([]any{map[string]any{"role": "human", "content": 42}}); err == nil {
		t.Fatal("expected error for int content")
	}

	// Unsupported elements inside a content list are rejected.
	if _, err := ConvertToMessages([]any{map[string]any{"role": "human", "content": []any{42}}}); err == nil {
		t.Fatal("expected error for int content block")
	}

	// Strings inside a content list become text blocks.
	msgs, err = ConvertToMessages([]any{map[string]any{"role": "human", "content": []any{"plain"}}})
	if err != nil {
		t.Fatalf("ConvertToMessages with string block: %v", err)
	}
	tb, ok := msgs[0].ContentBlocks[0].(TextBlock)
	if !ok || tb.Text != "plain" {
		t.Fatalf("string content block = %#v", msgs[0].ContentBlocks[0])
	}

	// id, response_metadata and additional_kwargs are carried over.
	msgs, err = ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "x", "id": "m1",
		"response_metadata": map[string]any{"model": "fake"},
		"additional_kwargs": map[string]any{"extra": true},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages with metadata: %v", err)
	}
	if msgs[0].ID != "m1" {
		t.Fatalf("id = %q, want m1", msgs[0].ID)
	}
	if msgs[0].ResponseMetadata["model"] != "fake" {
		t.Fatalf("response_metadata = %#v", msgs[0].ResponseMetadata)
	}
	if msgs[0].AdditionalKwargs["extra"] != true {
		t.Fatalf("additional_kwargs = %#v", msgs[0].AdditionalKwargs)
	}
}

func TestConvertToMessagesToolCallShapes(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "",
		"tool_calls": []any{
			"not-a-map", // skipped
			map[string]any{"id": "c1", "name": "search", "args": map[string]any{"q": "x"}}, // LangChain shape
			map[string]any{"id": "c2", "type": "function", "function": map[string]any{ // invalid JSON args
				"name": "bad", "arguments": "{invalid"}},
			map[string]any{"id": "c3", "type": "function", "function": map[string]any{ // args already a map
				"name": "m", "arguments": map[string]any{"k": "v"}}},
		},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	calls := msgs[0].ToolCalls
	if len(calls) != 3 {
		t.Fatalf("tool calls = %d, want 3 (non-map skipped)", len(calls))
	}
	if calls[0].ID != "c1" || calls[0].Name != "search" || calls[0].Args["q"] != "x" {
		t.Fatalf("langchain-shape tool call = %#v", calls[0])
	}
	if calls[1].ID != "c2" || calls[1].Name != "bad" || calls[1].Args != nil {
		t.Fatalf("invalid-JSON tool call = %#v, want nil args", calls[1])
	}
	if calls[2].ID != "c3" || calls[2].Name != "m" || calls[2].Args["k"] != "v" {
		t.Fatalf("map-args tool call = %#v", calls[2])
	}
}

func TestConvertToOpenAIMessagesEdgeCases(t *testing.T) {
	// Unknown roles are rejected.
	if _, err := ConvertToOpenAIMessages([]Message{{Role: "weird", Content: "x"}}); err == nil {
		t.Fatal("expected error for unknown role")
	}

	// The name field is emitted when set.
	named := Human("hi")
	named.Name = "alice"
	out, err := ConvertToOpenAIMessages([]Message{named})
	if err != nil {
		t.Fatalf("ConvertToOpenAIMessages: %v", err)
	}
	if out[0]["name"] != "alice" {
		t.Fatalf("name = %v, want alice", out[0]["name"])
	}
}

// TestConvertToOpenAIMessagesToolUseSynthesis ports Python's merge rules
// (utils.py:565-600, 590-597): tool_use content blocks synthesize into
// tool_calls deduped by id against explicit ToolCalls, tool_result blocks
// expand into ToolMessages ahead of the carrying message, and an AI message
// reduced to tool_calls carries content:null.
func TestConvertToOpenAIMessagesToolUseSynthesis(t *testing.T) {
	human := Human("results")
	human.ContentBlocks = []ContentBlock{
		NonStandardContentBlock{Type: "tool_result", Value: map[string]any{
			"tool_use_id": "toolu_1",
			"content":     "lookup done",
		}},
		TextBlock{Text: "then this"},
	}
	ai := AI("")
	ai.ToolCalls = []ToolCall{{ID: "call_1", Name: "explicit", Args: map[string]any{}}}
	ai.ContentBlocks = []ContentBlock{
		NonStandardContentBlock{Type: "tool_use", Value: map[string]any{
			"id": "call_1", "name": "from_block", "input": map[string]any{"k": 1},
		}},
		NonStandardContentBlock{Type: "tool_use", Value: map[string]any{
			"id": "call_2", "name": "block_only", "input": map[string]any{},
		}},
	}
	got, err := ConvertToOpenAIMessages([]Message{Human("go"), ai, human})
	if err != nil {
		t.Fatalf("convert: %v", err)
	}
	if len(got) != 4 {
		t.Fatalf("messages = %d, want 4 (human, ai, expanded tool, remaining human): %+v", len(got), got)
	}
	aiOut := got[1]
	calls, _ := aiOut["tool_calls"].([]map[string]any)
	if len(calls) != 2 {
		t.Fatalf("tool_calls = %+v, want explicit + block_only (deduped by id)", aiOut["tool_calls"])
	}
	if calls[0]["id"] != "call_1" {
		t.Fatalf("first call = %+v (explicit wins on id clash)", calls[0])
	}
	if aiOut["content"] != nil {
		t.Fatalf("tool_calls-only AI content = %#v, want null", aiOut["content"])
	}
	tool := got[2]
	if tool["role"] != "tool" || tool["tool_call_id"] != "toolu_1" || tool["content"] != "lookup done" {
		t.Fatalf("expanded tool message = %#v", tool)
	}
	rest := got[3]
	if rest["role"] != "user" {
		t.Fatalf("remaining human = %#v", rest)
	}
	blocks, _ := rest["content"].([]map[string]any)
	if len(blocks) != 1 || blocks[0]["text"] != "then this" {
		t.Fatalf("remaining blocks = %#v", rest["content"])
	}
}

// The tests below port the #42696 additions to Python's test_utils.py
// (test_convert_to_messages_ai_message_round_trip and the model_dump
// round-trip / unknown-keys / assistant-role cases that follow it): dumped
// messages carry their declared fields (usage_metadata, invalid_tool_calls)
// at the dict top level, and convert_to_messages must put them back on the
// struct instead of stranding them in additional_kwargs.

func TestConvertToMessagesAIMessageDumpRoundTrip(t *testing.T) {
	// Ports test_convert_to_messages_ai_message_round_trip
	// (libs/core/tests/unit_tests/messages/test_utils.py:950-970).
	original := Message{Role: RoleAI, Content: "hi", ID: "1"}
	original.UsageMetadata = UsageMetadata{InputTokens: 1, OutputTokens: 2, TotalTokens: 3}
	original.InvalidToolCalls = []InvalidToolCall{{
		Name: "search", Args: "{", ID: "call_1", Err: "bad JSON",
	}}
	original.AdditionalKwargs = map[string]any{"foo": "bar"}
	original.ResponseMetadata = map[string]any{"model_name": "fake"}

	dumped, err := MessagesToDict([]Message{original})
	if err != nil {
		t.Fatalf("MessagesToDict: %v", err)
	}
	msgs, err := ConvertToMessages([]any{dumped[0]})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("len = %d, want 1", len(msgs))
	}
	if !reflect.DeepEqual(msgs[0], original) {
		t.Fatalf("round trip changed the message:\n got %#v\nwant %#v", msgs[0], original)
	}
	if msgs[0].UsageMetadata.TotalTokens != 3 {
		t.Fatalf("usage_metadata = %+v, want the dumped counts", msgs[0].UsageMetadata)
	}
	if len(msgs[0].AdditionalKwargs) != 1 || msgs[0].AdditionalKwargs["foo"] != "bar" {
		t.Fatalf("additional_kwargs polluted: %#v", msgs[0].AdditionalKwargs)
	}
}

// TestConvertToMessagesModelDumpRoundTrip ports the parametrized
// test_convert_to_messages_model_dump_round_trip
// (libs/core/tests/unit_tests/messages/test_utils.py:972-990). The upstream
// FunctionMessage and RemoveMessage cases have no Go counterpart here: Go's
// Role enum has no "function" member and RemoveMessage is a separate struct
// outside the Message conversion path.
func TestConvertToMessagesModelDumpRoundTrip(t *testing.T) {
	human := Message{Role: RoleHuman, Content: "hi", ID: "1"}
	human.AdditionalKwargs = map[string]any{"example": true} // Python: HumanMessage.example constructor field
	human.ResponseMetadata = map[string]any{"a": float64(1)} // JSON decode turns numbers into float64

	ai := Message{Role: RoleAI, Content: "hi", ID: "1"}
	ai.AdditionalKwargs = map[string]any{"example": true} // Python: AIMessage.example constructor field

	sys := Message{Role: RoleSystem, Content: "hi", ID: "1", Name: "sys"}

	tool := Message{Role: RoleTool, Content: "hi", ID: "1", ToolCallID: "call_1"}
	tool.AdditionalKwargs = map[string]any{"status": "error"} // Python: ToolMessage.status constructor field
	tool.Artifact = map[string]any{"x": float64(1)}

	for name, message := range map[string]Message{"human": human, "ai": ai, "system": sys, "tool": tool} {
		dumped, err := MessagesToDict([]Message{message})
		if err != nil {
			t.Fatalf("%s: MessagesToDict: %v", name, err)
		}
		msgs, err := ConvertToMessages([]any{dumped[0]})
		if err != nil {
			t.Fatalf("%s: ConvertToMessages: %v", name, err)
		}
		if !reflect.DeepEqual(msgs[0], message) {
			t.Fatalf("%s round trip changed the message:\n got %#v\nwant %#v", name, msgs[0], message)
		}
	}
}

func TestConvertToMessagesAssistantRoleDictUsageMetadata(t *testing.T) {
	// Ports test_convert_to_messages_assistant_role_dict
	// (libs/core/tests/unit_tests/messages/test_utils.py:992-1000).
	usage := map[string]any{"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "assistant", "content": "hi", "usage_metadata": usage,
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	want := Message{Role: RoleAI, Content: "hi"}
	want.UsageMetadata = UsageMetadata{InputTokens: 1, OutputTokens: 2, TotalTokens: 3}
	if !reflect.DeepEqual(msgs[0], want) {
		t.Fatalf("message = %#v, want %#v", msgs[0], want)
	}
	if len(msgs[0].AdditionalKwargs) != 0 {
		t.Fatalf("additional_kwargs = %#v, want empty (no usage_metadata pollution)", msgs[0].AdditionalKwargs)
	}
}

func TestConvertToMessagesUnknownKeysGoToAdditionalKwargs(t *testing.T) {
	// Ports test_convert_to_messages_unknown_keys_go_to_additional_kwargs
	// (libs/core/tests/unit_tests/messages/test_utils.py:1002-1016): the
	// unknown "refusal" key merges with the dict's nested additional_kwargs,
	// and the legacy nested usage_metadata stays nested — no hoisting.
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role":    "assistant",
		"content": "hi",
		"refusal": "no",
		"additional_kwargs": map[string]any{
			"foo":            "bar",
			"usage_metadata": map[string]any{"x": 1},
		},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	want := Message{Role: RoleAI, Content: "hi"}
	want.AdditionalKwargs = map[string]any{
		"refusal":        "no",
		"foo":            "bar",
		"usage_metadata": map[string]any{"x": 1},
	}
	if !reflect.DeepEqual(msgs[0], want) {
		t.Fatalf("message = %#v, want %#v", msgs[0], want)
	}
	if msgs[0].UsageMetadata != (UsageMetadata{}) {
		t.Fatalf("nested usage_metadata was hoisted: %+v", msgs[0].UsageMetadata)
	}
}

// TestConvertToMessagesNestedAdditionalKwargsMerge pins the merge order of
// Python's extra.update(nested_additional_kwargs)
// (libs/core/langchain_core/messages/utils.py:712): nested keys win on
// conflicts with top-level unknown keys.
func TestConvertToMessagesNestedAdditionalKwargsMerge(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "human", "content": "x", "foo": "top",
		"additional_kwargs": map[string]any{"foo": "nested"},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].AdditionalKwargs["foo"] != "nested" {
		t.Fatalf("nested additional_kwargs lost the conflict: %#v", msgs[0].AdditionalKwargs)
	}
}

func TestConvertToMessagesDeveloperRoleMarker(t *testing.T) {
	// Python stamps __openai_role__=developer on the developer dict's
	// additional_kwargs (libs/core/langchain_core/messages/utils.py:713-714).
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "developer", "content": "instructions",
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].Role != RoleSystem {
		t.Fatalf("role = %q, want system (developer alias)", msgs[0].Role)
	}
	if msgs[0].AdditionalKwargs["__openai_role__"] != "developer" {
		t.Fatalf("additional_kwargs = %#v, want the __openai_role__ marker", msgs[0].AdditionalKwargs)
	}
}

// TestConvertToMessagesExampleKeyLandsInAdditionalKwargs pins the example
// divergence: Python special-cases "example" into the message constructor
// (utils.py:707 `or key == "example"` — an extra="allow" attribute on
// HumanMessage/AIMessage), while the Go Message struct has no Example field,
// so the key rides in AdditionalKwargs.
func TestConvertToMessagesExampleKeyLandsInAdditionalKwargs(t *testing.T) {
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "user", "content": "hi", "example": true,
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	if msgs[0].AdditionalKwargs["example"] != true {
		t.Fatalf("example = %#v, want the key in additional_kwargs", msgs[0].AdditionalKwargs)
	}
}

func TestConvertToMessagesPartialUsageMetadataErrors(t *testing.T) {
	// Python raises ValidationError for a partial usage_metadata dict, the
	// same as its constructor (#42696 behavior change); Go returns the typed
	// *FieldValidationError naming the field and the missing required keys
	// (ai.py:138-144 makes input_tokens/output_tokens/total_tokens required).
	_, err := ConvertToMessages([]any{map[string]any{
		"role": "assistant", "content": "hi",
		"usage_metadata": map[string]any{"total_tokens": 3},
	}})
	var fieldErr *FieldValidationError
	if !errors.As(err, &fieldErr) {
		t.Fatalf("error = %v (%T), want *FieldValidationError", err, err)
	}
	if fieldErr.Field != "usage_metadata" {
		t.Fatalf("field = %q, want usage_metadata", fieldErr.Field)
	}
	for _, key := range []string{"input_tokens", "output_tokens"} {
		if !strings.Contains(err.Error(), key) {
			t.Fatalf("error text %q does not name the missing key %q", err, key)
		}
	}

	// A non-object usage_metadata errors too.
	if _, err := ConvertToMessages([]any{map[string]any{
		"role": "assistant", "content": "hi", "usage_metadata": "1/2/3",
	}}); !errors.As(err, &fieldErr) {
		t.Fatalf("string usage_metadata error = %v (%T), want *FieldValidationError", err, err)
	}

	// The all-zero counts Go dumps for usage-less messages stay valid.
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "assistant", "content": "hi",
		"usage_metadata": map[string]any{
			"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
		},
	}})
	if err != nil {
		t.Fatalf("zero-count usage_metadata: %v", err)
	}
	if msgs[0].UsageMetadata != (UsageMetadata{}) {
		t.Fatalf("usage = %+v, want the zero struct", msgs[0].UsageMetadata)
	}
}

func TestConvertToMessagesInvalidToolCallsShapes(t *testing.T) {
	// A well-formed list decodes with the raw args string preserved.
	msgs, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "",
		"invalid_tool_calls": []any{map[string]any{
			"type": "invalid_tool_call", "id": "call_1",
			"name": "search", "args": "{", "error": "bad JSON",
		}},
	}})
	if err != nil {
		t.Fatalf("ConvertToMessages: %v", err)
	}
	want := []InvalidToolCall{{Name: "search", Args: "{", ID: "call_1", Err: "bad JSON"}}
	if !reflect.DeepEqual(msgs[0].InvalidToolCalls, want) {
		t.Fatalf("invalid_tool_calls = %#v, want %#v", msgs[0].InvalidToolCalls, want)
	}

	// Malformed entries raise the typed error, not a panic.
	if _, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "", "invalid_tool_calls": []any{"not-a-map"},
	}}); !errors.As(err, new(*FieldValidationError)) {
		t.Fatalf("non-map entry error = %v (%T), want *FieldValidationError", err, err)
	}
	if _, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "",
		"invalid_tool_calls": []any{map[string]any{
			"name": "search", "args": map[string]any{"q": "x"},
		}},
	}}); !errors.As(err, new(*FieldValidationError)) {
		t.Fatalf("non-string args error = %v (%T), want *FieldValidationError", err, err)
	}

	// A non-list invalid_tool_calls errors as well.
	if _, err := ConvertToMessages([]any{map[string]any{
		"role": "ai", "content": "", "invalid_tool_calls": "nope",
	}}); !errors.As(err, new(*FieldValidationError)) {
		t.Fatalf("non-list error = %v (%T), want *FieldValidationError", err, err)
	}
}

func TestMessageFromDictFieldRoutingEdgePaths(t *testing.T) {
	t.Run("unconsumed role/type key lands in additional kwargs", func(t *testing.T) {
		msg, err := messageFromDict(map[string]any{
			"role": "ai", "type": "assistant", "content": "",
		})
		if err != nil {
			t.Fatalf("messageFromDict: %v", err)
		}
		if got := msg.AdditionalKwargs["type"]; got != "assistant" {
			t.Fatalf("AdditionalKwargs[type] = %v, want assistant", got)
		}
	})

	t.Run("provider native event routes when it is a map", func(t *testing.T) {
		msg, err := messageFromDict(map[string]any{
			"role": "ai", "content": "",
			"provider_native_event": map[string]any{"kind": "ping"},
		})
		if err != nil {
			t.Fatalf("messageFromDict: %v", err)
		}
		if !reflect.DeepEqual(msg.ProviderNativeEvent, map[string]any{"kind": "ping"}) {
			t.Fatalf("ProviderNativeEvent = %#v", msg.ProviderNativeEvent)
		}
		// A non-map value is skipped, like the other typed keys.
		msg, err = messageFromDict(map[string]any{
			"role": "ai", "content": "", "provider_native_event": "ping",
		})
		if err != nil {
			t.Fatalf("messageFromDict(non-map event): %v", err)
		}
		if msg.ProviderNativeEvent != nil {
			t.Fatalf("ProviderNativeEvent = %#v, want nil", msg.ProviderNativeEvent)
		}
	})

	t.Run("content_blocks field routes into the struct", func(t *testing.T) {
		msg, err := messageFromDict(map[string]any{
			"role": "ai", "content": "",
			"content_blocks": []any{map[string]any{"type": "text", "text": "hi"}},
		})
		if err != nil {
			t.Fatalf("messageFromDict: %v", err)
		}
		blocks, ok := msg.ContentBlocks[0].(TextBlock)
		if !ok || blocks.Text != "hi" {
			t.Fatalf("ContentBlocks = %#v, want one text block", msg.ContentBlocks)
		}
		// nil is absent; a non-list is the typed error.
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "content_blocks": nil,
		}); err != nil {
			t.Fatalf("nil content_blocks: %v", err)
		}
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "content_blocks": "nope",
		}); !errors.As(err, new(*FieldValidationError)) {
			t.Fatalf("non-list content_blocks error = %v (%T), want *FieldValidationError", err, err)
		}
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "content_blocks": []any{42},
		}); err == nil {
			t.Fatal("bad block entry error = nil, want an error")
		}
	})

	t.Run("non-object additional kwargs raises the typed error", func(t *testing.T) {
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "additional_kwargs": "nope",
		}); !errors.As(err, new(*FieldValidationError)) {
			t.Fatalf("non-map additional_kwargs error = %v (%T), want *FieldValidationError", err, err)
		}
	})

	t.Run("usage metadata accepts already-typed values", func(t *testing.T) {
		typed := UsageMetadata{InputTokens: 1, OutputTokens: 2, TotalTokens: 3}
		for name, value := range map[string]any{
			"value":   typed,
			"pointer": &typed,
		} {
			msg, err := messageFromDict(map[string]any{
				"role": "ai", "content": "", "usage_metadata": value,
			})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if msg.UsageMetadata != typed {
				t.Fatalf("%s: UsageMetadata = %#v, want %#v", name, msg.UsageMetadata, typed)
			}
		}
		var nilPtr *UsageMetadata
		if _, err := parseUsageMetadata(nilPtr); err != nil {
			t.Fatalf("nil pointer usage_metadata: %v", err)
		}
		if _, err := parseUsageMetadata(map[string]any{
			"input_tokens": "5", "output_tokens": 1, "total_tokens": 6,
		}); !errors.As(err, new(*FieldValidationError)) {
			t.Fatalf("string token count error = %v (%T), want *FieldValidationError", err, err)
		}
	})

	t.Run("invalid tool calls accept already-typed values", func(t *testing.T) {
		typed := []InvalidToolCall{{Name: "search", Args: "{", ID: "call_1", Err: "bad JSON"}}
		msg, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "invalid_tool_calls": typed,
		})
		if err != nil {
			t.Fatalf("messageFromDict: %v", err)
		}
		if !reflect.DeepEqual(msg.InvalidToolCalls, typed) {
			t.Fatalf("InvalidToolCalls = %#v, want %#v", msg.InvalidToolCalls, typed)
		}
		mixed := []any{typed[0]}
		msg, err = messageFromDict(map[string]any{
			"role": "ai", "content": "", "invalid_tool_calls": mixed,
		})
		if err != nil {
			t.Fatalf("messageFromDict(mixed): %v", err)
		}
		if !reflect.DeepEqual(msg.InvalidToolCalls, typed) {
			t.Fatalf("mixed InvalidToolCalls = %#v, want %#v", msg.InvalidToolCalls, typed)
		}
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "",
			"invalid_tool_calls": []any{map[string]any{"name": 42}},
		}); !errors.As(err, new(*FieldValidationError)) {
			t.Fatalf("non-string name error = %v (%T), want *FieldValidationError", err, err)
		}
		if _, err := messageFromDict(map[string]any{
			"role": "ai", "content": "", "invalid_tool_calls": nil,
		}); err != nil {
			t.Fatalf("nil invalid_tool_calls: %v", err)
		}
	})

	t.Run("field validation error renders without a value", func(t *testing.T) {
		err := &FieldValidationError{Field: "usage_metadata", Reason: "missing"}
		if got := err.Error(); !strings.Contains(got, "usage_metadata") || strings.Contains(got, "got") {
			t.Fatalf("Error() = %q, want the no-value form", got)
		}
	})
}
