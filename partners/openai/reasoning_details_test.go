package openai

// Ports of the langchain_openrouter reasoning_details unit tests
// (libs/partners/openrouter/tests/unit_tests/test_chat_models.py,
// TestReasoningDetails / serialization classes): the merge / strip helpers,
// their request-shape behavior under WithReasoningReplay, and the
// WithReasoningDetailsKwargs inbound capture on both the non-stream and
// stream paths (issue-#2 follow-up; Python issue #36400 for the
// fragmented-stream round trip).

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
)

// fragmentedDetails mirrors the float-indexed fragment list Python's
// test_ai_message_with_fragmented_reasoning_details_merged builds (streaming
// chunks carry float indexes; chunk concatenation keeps them separate).
var fragmentedDetails = []any{
	map[string]any{"type": "reasoning.text", "text": "The", "format": "anthropic-claude-v1", "index": 0.0},
	map[string]any{"type": "reasoning.text", "text": " user wants", "format": "anthropic-claude-v1", "index": 0.0},
	map[string]any{"type": "reasoning.text", "signature": "sig_abc123", "format": "anthropic-claude-v1", "index": 0.0},
}

// TestMergeReasoningDetailsFragmented ports
// test_ai_message_with_fragmented_reasoning_details_merged: consecutive
// same-(type, index) fragments merge into one entry with text concatenated
// in order and other keys last-non-None-wins.
func TestMergeReasoningDetailsFragmented(t *testing.T) {
	got := mergeReasoningDetails(fragmentedDetails)
	want := []any{map[string]any{
		"type":      "reasoning.text",
		"text":      "The user wants",
		"format":    "anthropic-claude-v1",
		"signature": "sig_abc123",
		"index":     0.0,
	}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("mergeReasoningDetails = %#v, want %#v", got, want)
	}
}

// TestMergeReasoningDetailsDistinctIndexesPreserved ports
// test_ai_message_distinct_reasoning_details_preserved: entries with
// different indexes never merge.
func TestMergeReasoningDetailsDistinctIndexesPreserved(t *testing.T) {
	details := []any{
		map[string]any{"type": "reasoning.text", "text": "First thought", "index": 0.0},
		map[string]any{"type": "reasoning.text", "text": "Second thought", "index": 1.0},
	}
	if got := mergeReasoningDetails(details); !reflect.DeepEqual(got, details) {
		t.Fatalf("mergeReasoningDetails = %#v, want entries preserved", got)
	}
}

// TestMergeReasoningDetailsUnindexedPreserved ports
// test_ai_message_unindexed_reasoning_details_not_merged: entries without an
// index pass through unchanged (non-streaming responses legitimately carry
// multiple entries). Non-dict items pass through too.
func TestMergeReasoningDetailsUnindexedPreserved(t *testing.T) {
	details := []any{
		map[string]any{"type": "reasoning.text", "text": "First"},
		map[string]any{"type": "reasoning.text", "text": "Second"},
		"stray",
	}
	if got := mergeReasoningDetails(details); !reflect.DeepEqual(got, details) {
		t.Fatalf("mergeReasoningDetails = %#v, want passthrough", got)
	}
}

// TestMergeReasoningDetailsInterleavedRunsPreserved ports
// test_ai_message_interleaved_index_fragments_preserved: only consecutive
// same-index runs merge; interleaved runs stay split.
func TestMergeReasoningDetailsInterleavedRunsPreserved(t *testing.T) {
	details := []any{
		map[string]any{"type": "reasoning.text", "text": "A", "index": 0.0},
		map[string]any{"type": "reasoning.text", "text": "B", "index": 1.0},
		map[string]any{"type": "reasoning.text", "text": "C", "index": 0.0},
		map[string]any{"type": "reasoning.text", "text": "D", "index": 1.0},
	}
	if got := mergeReasoningDetails(details); !reflect.DeepEqual(got, details) {
		t.Fatalf("mergeReasoningDetails = %#v, want interleaved runs preserved", got)
	}
}

// TestMergeReasoningRunMetadataPreserved ports
// test_ai_message_fragment_metadata_preserved: a later fragment's metadata
// (signature) survives the merge alongside concatenated text.
func TestMergeReasoningRunMetadataPreserved(t *testing.T) {
	got := mergeReasoningDetails([]any{
		map[string]any{"type": "reasoning.text", "text": "thinking...", "index": 0.0},
		map[string]any{"type": "reasoning.text", "text": " done", "index": 0.0, "signature": "sig_abc123"},
	})
	want := []any{map[string]any{
		"type":      "reasoning.text",
		"text":      "thinking... done",
		"index":     0.0,
		"signature": "sig_abc123",
	}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("mergeReasoningDetails = %#v, want %#v", got, want)
	}
}

// TestMergeReasoningDetailsSingletonAndIntIndexes covers the edges Python
// guards explicitly: zero/one-item lists pass through unchanged, and an
// int-built index (a hand-assembled kwargs value) still groups with the
// JSON-decoded float64 spelling of the same number (Python 0 == 0.0).
func TestMergeReasoningDetailsSingletonAndIntIndexes(t *testing.T) {
	single := []any{map[string]any{"type": "reasoning.text", "text": "a", "index": 0.0}}
	if got := mergeReasoningDetails(single); !reflect.DeepEqual(got, single) {
		t.Fatalf("singleton = %#v, want unchanged", got)
	}
	if got := mergeReasoningDetails(nil); got != nil {
		t.Fatalf("nil = %#v, want nil", got)
	}
	got := mergeReasoningDetails([]any{
		map[string]any{"type": "reasoning.text", "text": "a", "index": 0},
		map[string]any{"type": "reasoning.text", "text": "b", "index": 0.0},
	})
	want := []any{map[string]any{"type": "reasoning.text", "text": "ab", "index": 0.0}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("mixed int/float indexes = %#v, want %#v", got, want)
	}
}

// TestReasoningValueEqualNumericWidths locks the Python-== approximation for
// the numeric widths a hand-built kwargs value could carry: the same value in
// any numeric width compares equal to the JSON-decoded float64, non-numbers
// compare by deep equality, and genuinely different values differ.
func TestReasoningValueEqualNumericWidths(t *testing.T) {
	cases := []struct {
		a, b any
		want bool
	}{
		{0, 0.0, true},
		{int64(1), 1.0, true},
		{uint8(2), 2.0, true},
		{int32(3), float32(3), true},
		{uint(4), float64(4), true},
		{int16(-5), -5.0, true},
		{uint64(6), 6.0, true},
		{"", nil, false},
		{"x", "x", true},
		{nil, nil, true},
		{0, 1, false},
		{map[string]any{"i": 0}, map[string]any{"i": 0}, true},
		{map[string]any{"i": 0}, map[string]any{"i": 1.0}, false},
		{"0.0", 0.0, false},
	}
	for _, tc := range cases {
		if got := reasoningValueEqual(tc.a, tc.b); got != tc.want {
			t.Fatalf("reasoningValueEqual(%#v, %#v) = %v, want %v", tc.a, tc.b, got, tc.want)
		}
	}
	// A missing "type" equals an explicit empty-string type (Python's
	// .get("type", "") default).
	if !reasoningValueEqual(reasoningTypeOf(map[string]any{}), "") {
		t.Fatal("missing type must equal the empty default")
	}
	if reasoningValueEqual(reasoningTypeOf(map[string]any{"type": "reasoning.text"}), "") {
		t.Fatal("present type must not equal the empty default")
	}
}

// TestReasoningKwargsEdgeBranches covers the reasoningKwargs branches the
// opt-in invoke tests do not reach: a choice-less response yields nil, and
// details without any reasoning text still surface under the details opt-in.
func TestReasoningKwargsEdgeBranches(t *testing.T) {
	if got := (chatCompletionsResponse{}).reasoningKwargs(true); got != nil {
		t.Fatalf("choice-less reasoningKwargs = %#v, want nil", got)
	}
	detailsOnly := chatCompletionsResponse{Choices: []chatCompletionsChoice{{
		Message: chatCompletionsMessage{
			ReasoningDetails: []any{map[string]any{"type": "reasoning.text", "text": "x", "index": 0.0}},
		},
	}}}
	got := detailsOnly.reasoningKwargs(true)
	if _, hasText := got["reasoning_content"]; hasText {
		t.Fatalf("details-only kwargs must not carry reasoning_content: %#v", got)
	}
	if len(got["reasoning_details"].([]any)) != 1 {
		t.Fatalf("details-only kwargs = %#v", got)
	}
	if got := detailsOnly.reasoningKwargs(false); got != nil {
		t.Fatalf("details-only kwargs without the opt-in = %#v, want nil", got)
	}
}

// TestStripEphemeralReasoningIDs ports
// test_ai_message_reasoning_details_strips_responses_ids and
// test_ai_message_reasoning_details_preserves_non_responses_ids: `rs_`-typed
// ids drop (recursively, in nested lists and dicts) while other ids — and
// every non-id key — survive; the input is never mutated.
func TestStripEphemeralReasoningIDs(t *testing.T) {
	responseID := "rs_053a05e24b0da75e0169fa358ea9fc81908b18aff8157798c1"
	details := []any{
		map[string]any{"type": "reasoning.text", "id": responseID, "text": "step-by-step", "index": 0.0},
	}
	got := stripEphemeralReasoningIDs(details)
	want := []any{map[string]any{"type": "reasoning.text", "text": "step-by-step", "index": 0.0}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("strip = %#v, want %#v", got, want)
	}
	// The input (what the message still carries) is untouched.
	if details[0].(map[string]any)["id"] != responseID {
		t.Fatal("strip must not mutate its input")
	}

	// Non-Responses ids survive.
	kept := []any{map[string]any{"type": "reasoning.text", "id": "reasoning_abc123", "text": "step-by-step"}}
	if got := stripEphemeralReasoningIDs(kept); !reflect.DeepEqual(got, kept) {
		t.Fatalf("non-rs_ id stripped: %#v", got)
	}

	// Recursion reaches nested structures; scalars pass through.
	nested := []any{map[string]any{
		"details": []any{map[string]any{"id": "rs_nested", "text": "x"}},
		"note":    "rs_lookalike text",
		"count":   3,
	}}
	gotNested := stripEphemeralReasoningIDs(nested)
	wantNested := []any{map[string]any{
		"details": []any{map[string]any{"text": "x"}},
		"note":    "rs_lookalike text",
		"count":   3,
	}}
	if !reflect.DeepEqual(gotNested, wantNested) {
		t.Fatalf("nested strip = %#v, want %#v", gotNested, wantNested)
	}
}

// replayRequest round-trips an assistant message carrying reasoning kwargs
// through buildChatCompletionsRequest + JSON, returning the wire message
// object — the Go analog of Python's _convert_message_to_dict assertions.
func replayRequest(t *testing.T, model ChatModel, ai messages.Message) map[string]any {
	t.Helper()
	request, err := model.buildChatCompletionsRequest([]messages.Message{ai})
	if err != nil {
		t.Fatalf("buildChatCompletionsRequest: %v", err)
	}
	encoded, err := json.Marshal(request)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(encoded, &body); err != nil {
		t.Fatalf("unmarshal request: %v", err)
	}
	msgs, ok := body["messages"].([]any)
	if !ok || len(msgs) != 1 {
		t.Fatalf("messages = %#v, want one entry", body["messages"])
	}
	out, _ := msgs[0].(map[string]any)
	return out
}

// TestReplayFragmentedDetailsMergedOnWire ports
// test_ai_message_with_fragmented_reasoning_details_merged and
// test_streamed_reasoning_details_roundtrip_to_next_turn_payload (issue
// #36400) to the request shape: fragmented stream-carried details serialize
// merged, with no `reasoning` field when only details were captured.
func TestReplayFragmentedDetailsMergedOnWire(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("openrouter/auto")).
		WithChatCompletions().WithReasoningReplay()
	ai := messages.AI("Answer")
	ai.AdditionalKwargs = map[string]any{"reasoning_details": fragmentedDetails}

	wire := replayRequest(t, model, ai)
	want := []any{map[string]any{
		"type":      "reasoning.text",
		"text":      "The user wants",
		"format":    "anthropic-claude-v1",
		"signature": "sig_abc123",
		"index":     0.0,
	}}
	if !reflect.DeepEqual(wire["reasoning_details"], want) {
		t.Fatalf("wire reasoning_details = %#v, want %#v", wire["reasoning_details"], want)
	}
	if _, present := wire["reasoning"]; present {
		t.Fatalf("wire must not carry reasoning without reasoning_content kwargs: %#v", wire)
	}
}

// TestReplayBothReasoningFields ports test_ai_message_with_both_reasoning_fields_to_dict:
// both kwargs serialize side by side.
func TestReplayBothReasoningFields(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("openrouter/auto")).
		WithChatCompletions().WithReasoningReplay()
	ai := messages.AI("Answer")
	ai.AdditionalKwargs = map[string]any{
		"reasoning_content": "I thought about it",
		"reasoning_details": []any{map[string]any{"type": "reasoning.text", "text": "detailed thinking"}},
	}
	wire := replayRequest(t, model, ai)
	if wire["reasoning"] != "I thought about it" {
		t.Fatalf("wire reasoning = %#v", wire["reasoning"])
	}
	want := []any{map[string]any{"type": "reasoning.text", "text": "detailed thinking"}}
	if !reflect.DeepEqual(wire["reasoning_details"], want) {
		t.Fatalf("wire reasoning_details = %#v, want %#v", wire["reasoning_details"], want)
	}
}

// TestReplayStripsResponsesIdsOnWire ports
// test_ai_message_reasoning_details_strips_responses_ids to the wire shape:
// rs_ ids drop before serialization, non-rs_ ids survive.
func TestReplayStripsResponsesIdsOnWire(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("openrouter/auto")).
		WithChatCompletions().WithReasoningReplay()
	ai := messages.AI("Answer")
	ai.AdditionalKwargs = map[string]any{"reasoning_details": []any{
		map[string]any{
			"type":  "reasoning.text",
			"id":    "rs_053a05e24b0da75e0169fa358ea9fc81908b18aff8157798c1",
			"text":  "step-by-step",
			"index": 0.0,
		},
		map[string]any{"type": "reasoning.text", "id": "reasoning_abc123", "text": "more"},
	}}
	wire := replayRequest(t, model, ai)
	want := []any{
		map[string]any{"type": "reasoning.text", "text": "step-by-step", "index": 0.0},
		map[string]any{"type": "reasoning.text", "id": "reasoning_abc123", "text": "more"},
	}
	if !reflect.DeepEqual(wire["reasoning_details"], want) {
		t.Fatalf("wire reasoning_details = %#v, want %#v", wire["reasoning_details"], want)
	}
}

// TestNoReplayWithoutOptIn locks the generic-path drop: without
// WithReasoningReplay the reasoning kwargs never reach the wire (Python's
// generic BaseChatOpenAI _convert_message_to_dict never emits these fields).
func TestNoReplayWithoutOptIn(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("openrouter/auto")).WithChatCompletions()
	ai := messages.AI("Answer")
	ai.AdditionalKwargs = map[string]any{
		"reasoning_content": "thinking",
		"reasoning_details": fragmentedDetails,
	}
	wire := replayRequest(t, model, ai)
	for _, field := range []string{"reasoning", "reasoning_details"} {
		if _, present := wire[field]; present {
			t.Fatalf("generic path must not send %q: %#v", field, wire[field])
		}
	}
}

// TestReplayOnToolLoopMessage covers the multi-turn tool-loop replay shape
// Python's comment at _convert_message_to_dict calls out: the assistant
// message with tool calls carries the merged reasoning fields next to its
// tool_calls, and non-assistant messages never carry them.
func TestReplayOnToolLoopMessage(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("openrouter/auto")).
		WithChatCompletions().WithReasoningReplay()
	ai := messages.AI("")
	ai.AdditionalKwargs = map[string]any{
		"reasoning_content": "I should call the tool",
		"reasoning_details": fragmentedDetails,
	}
	ai.ToolCalls = []messages.ToolCall{{ID: "call_1", Name: "lookup", Args: map[string]any{"q": "x"}}}

	request, err := model.buildChatCompletionsRequest([]messages.Message{
		messages.Human("hi"), ai, {Role: messages.RoleTool, Content: "result", ToolCallID: "call_1"},
	})
	if err != nil {
		t.Fatalf("buildChatCompletionsRequest: %v", err)
	}
	encoded, err := json.Marshal(request)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(encoded, &body); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	msgs := body["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d entries, want 3", len(msgs))
	}
	assistant := msgs[1].(map[string]any)
	if assistant["reasoning"] != "I should call the tool" {
		t.Fatalf("assistant reasoning = %#v", assistant["reasoning"])
	}
	details := assistant["reasoning_details"].([]any)
	if len(details) != 1 || details[0].(map[string]any)["text"] != "The user wants" {
		t.Fatalf("assistant reasoning_details = %#v, want one merged entry", details)
	}
	if _, has := assistant["tool_calls"].([]any); !has {
		t.Fatalf("assistant tool_calls missing: %#v", assistant)
	}
	for _, idx := range []int{0, 2} {
		other := msgs[idx].(map[string]any)
		for _, field := range []string{"reasoning", "reasoning_details"} {
			if _, present := other[field]; present {
				t.Fatalf("messages[%d] must not carry %q", idx, field)
			}
		}
	}
}

// TestInvokeReasoningDetailsCapture ports TestReasoningDetails's
// test_reasoning_details_in_non_streaming_response and
// test_reasoning_and_reasoning_details_coexist to the invoke path: the
// response message's reasoning_details land in additional_kwargs next to
// reasoning_content, an empty array does not surface (Python truthy gate),
// and deepseek-style models without the details opt-in keep the text-only
// contract.
func TestInvokeReasoningDetailsCapture(t *testing.T) {
	newServer := func() *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{
				"id":"chatcmpl-or-1",
				"model":"openai/gpt-5.4",
				"choices":[{"message":{
					"role":"assistant",
					"content":"9.9 is larger than 9.11",
					"reasoning":"Comparing decimals",
					"reasoning_details":[
						{"type":"reasoning.text","text":"Step 1: analyze the problem"},
						{"type":"reasoning.text","text":"Step 2: solve it"}
					]
				},"finish_reason":"stop"}],
				"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}
			}`))
		}))
	}

	t.Run("openrouter capture captures text and details", func(t *testing.T) {
		server := newServer()
		defer server.Close()
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("openai/gpt-5.4"),
		).WithChatCompletions().WithReasoningContentKwargs().WithReasoningDetailsKwargs()
		resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		if got := resp.AdditionalKwargs["reasoning_content"]; got != "Comparing decimals" {
			t.Fatalf("reasoning_content = %#v", got)
		}
		want := []any{
			map[string]any{"type": "reasoning.text", "text": "Step 1: analyze the problem"},
			map[string]any{"type": "reasoning.text", "text": "Step 2: solve it"},
		}
		if !reflect.DeepEqual(resp.AdditionalKwargs["reasoning_details"], want) {
			t.Fatalf("reasoning_details = %#v, want %#v", resp.AdditionalKwargs["reasoning_details"], want)
		}
	})

	t.Run("deepseek contract stays text-only", func(t *testing.T) {
		server := newServer()
		defer server.Close()
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("deepseek-reasoner"),
		).WithChatCompletions().WithReasoningContentKwargs()
		resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		if _, present := resp.AdditionalKwargs["reasoning_details"]; present {
			t.Fatalf("deepseek contract must not capture reasoning_details: %#v", resp.AdditionalKwargs)
		}
	})

	t.Run("empty details do not surface", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			_, _ = w.Write([]byte(`{
				"choices":[{"message":{"role":"assistant","content":"x","reasoning_details":[]}}]
			}`))
		}))
		defer server.Close()
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("m"),
		).WithChatCompletions().WithReasoningDetailsKwargs()
		resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		if _, present := resp.AdditionalKwargs["reasoning_details"]; present {
			t.Fatalf("empty reasoning_details must not surface: %#v", resp.AdditionalKwargs)
		}
	})

	t.Run("generic path drops details", func(t *testing.T) {
		server := newServer()
		defer server.Close()
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("m"),
		).WithChatCompletions()
		resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		for _, key := range []string{"reasoning_content", "reasoning_details"} {
			if _, present := resp.AdditionalKwargs[key]; present {
				t.Fatalf("generic path must drop %q: %#v", key, resp.AdditionalKwargs)
			}
		}
	})
}

// TestStreamReasoningDetailsCapture ports TestReasoningDetails's
// test_reasoning_details_in_streaming_chunk plus the chunk-concatenation
// half of test_streamed_reasoning_details_roundtrip_to_next_turn_payload:
// each delta's details slice rides its own chunk, the stream-end aggregate
// list-concatenates the fragments (Python chunk __add__ via merge_lists),
// and no reasoning_details chunk ever grows content blocks.
func TestStreamReasoningDetailsCapture(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\"The\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\" user wants\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"signature\":\"sig_abc123\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"Answer\"},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("openai/gpt-5.4"),
	).WithChatCompletions().WithReasoningContentKwargs().WithReasoningDetailsKwargs()
	recorder := callbacks.NewRecorder()
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("Think about this")},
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
	// Per-chunk slices ride kwargs only (Python: additional_kwargs, never
	// content blocks); chunks 1-3 carry one fragment each, the rest none.
	for i, chunk := range chunks {
		details, present := chunk.AdditionalKwargs["reasoning_details"]
		if i < 1 || i > 3 {
			if present {
				t.Fatalf("chunk %d must not carry reasoning_details: %#v", i, details)
			}
			continue
		}
		list, ok := details.([]any)
		if !ok || len(list) != 1 {
			t.Fatalf("chunk %d reasoning_details = %#v, want one fragment", i, details)
		}
		if len(chunk.ContentBlocks) != 0 {
			t.Fatalf("chunk %d must not carry content blocks: %+v", i, chunk.ContentBlocks)
		}
	}

	// The stream-end aggregate carries all three fragments list-concatenated
	// (chunk __add__ parity), next to the concatenated content.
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
	details, ok := agg.AdditionalKwargs["reasoning_details"].([]any)
	if !ok || len(details) != 3 {
		t.Fatalf("aggregate reasoning_details = %#v, want 3 concatenated fragments", agg.AdditionalKwargs["reasoning_details"])
	}
	if agg.Content != "Answer" {
		t.Fatalf("aggregate content = %q", agg.Content)
	}
}

// TestStreamedDetailsReplayToNextTurnWire is the end-to-end multi-turn wire
// test for the issue-#36400 round trip: turn one streams fragmented
// reasoning_details (plus the reasoning text), the assembled message —
// exactly what a tool loop replays — carries the two fragments, and turn
// two's request serializes them merged and id-stripped on the wire next to
// the tool message.
func TestStreamedDetailsReplayToNextTurnWire(t *testing.T) {
	var turnBodies []map[string]any
	turn := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		turnBodies = append(turnBodies, body)
		turn++
		w.Header().Set("Content-Type", "text/event-stream")
		if turn == 1 {
			_, _ = fmt.Fprint(w,
				"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"index\":0}]}\n\n"+
					"data: {\"choices\":[{\"delta\":{\"reasoning\":\"The user wants the answer\",\"reasoning_details\":[{\"type\":\"reasoning.text\",\"id\":\"rs_turn1\",\"text\":\"The\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
					"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\" carefully\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
					"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n\n"+
					"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
					"data: [DONE]\n\n",
			)
			return
		}
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("openai/gpt-5.4"),
	).WithChatCompletions().WithReasoningContentKwargs().WithReasoningDetailsKwargs().WithReasoningReplay()

	// streamToMessage assembles the stream the way a tool-loop consumer does:
	// it drains the chunks and takes the stream-end aggregate, which carries
	// concatenated content, assembled tool calls, and kwargs with details
	// list-concatenated (Python AIMessageChunk.__add__ parity).
	streamToMessage := func(t *testing.T, input []messages.Message) messages.Message {
		t.Helper()
		recorder := callbacks.NewRecorder()
		stream, err := model.Stream(t.Context(), input, runnables.WithCallbacks(callbacks.NewManager(recorder)))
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
		return agg
	}

	first := streamToMessage(t, []messages.Message{messages.Human("hi")})
	if len(first.ToolCalls) != 1 || first.ToolCalls[0].ID != "call_1" {
		t.Fatalf("first turn tool calls = %+v", first.ToolCalls)
	}
	details, ok := first.AdditionalKwargs["reasoning_details"].([]any)
	if !ok || len(details) != 2 {
		t.Fatalf("assembled reasoning_details = %#v, want 2 fragments", first.AdditionalKwargs["reasoning_details"])
	}

	if second := streamToMessage(t, []messages.Message{
		messages.Human("hi"), first, {Role: messages.RoleTool, Content: "{}", ToolCallID: "call_1"},
	}); second.Content != "done" {
		t.Fatalf("second turn content = %q, want done", second.Content)
	}

	// The second request's assistant message replays the reasoning text and
	// the two fragments merged into one entry with the rs_ id stripped.
	second := turnBodies[1]
	msgs := second["messages"].([]any)
	assistant := msgs[1].(map[string]any)
	if assistant["reasoning"] != "The user wants the answer" {
		t.Fatalf("second-turn reasoning = %#v", assistant["reasoning"])
	}
	replayed, ok := assistant["reasoning_details"].([]any)
	want := []any{map[string]any{
		"type":   "reasoning.text",
		"text":   "The carefully",
		"format": "anthropic-claude-v1",
		"index":  0.0,
	}}
	if !ok || !reflect.DeepEqual(replayed, want) {
		t.Fatalf("second-turn reasoning_details = %#v, want %#v", replayed, want)
	}
	toolMsg := msgs[2].(map[string]any)
	if toolMsg["tool_call_id"] != "call_1" {
		t.Fatalf("tool message = %#v", toolMsg)
	}
	if _, present := toolMsg["reasoning_details"]; present {
		t.Fatalf("tool message must not carry reasoning_details: %#v", toolMsg)
	}
}
