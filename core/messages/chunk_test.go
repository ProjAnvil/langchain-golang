package messages

import (
	"reflect"
	"testing"
)

// MergeChunk mirrors AIMessageChunk.__add__ / add_ai_message_chunks
// (ai.py:644-735): content concatenates.
func TestMergeChunkContentConcatenates(t *testing.T) {
	acc := MergeChunk(AI(`{"a`), AI(`": 1}`))
	if acc.Content != `{"a": 1}` {
		t.Fatalf("content: %q", acc.Content)
	}
	if acc.Role != RoleAI {
		t.Fatalf("role: %q", acc.Role)
	}
}

// The first chunk into an empty accumulator becomes the base (transform.py's
// acc_gen starts as None).
func TestMergeChunkFirstChunkBecomesBase(t *testing.T) {
	chunk := AI("hello")
	chunk.ID = "provider-1"
	acc := MergeChunk(Message{}, chunk)
	if acc.Content != "hello" || acc.ID != "provider-1" {
		t.Fatalf("base: %+v", acc)
	}
}

// Text block deltas merge by block index (merge_content's dict-index merge);
// other blocks append.
func TestMergeChunkTextBlocksByIndex(t *testing.T) {
	base := Message{
		Role: RoleAI,
		ContentBlocks: []ContentBlock{
			TextBlock{Index: 0, Text: "thi"},
			TextBlock{Index: 1, Text: "ok"},
		},
	}
	delta := Message{
		Role: RoleAI,
		ContentBlocks: []ContentBlock{
			TextBlock{Index: 0, Text: "s is"},
		},
	}
	merged := MergeChunk(base, delta)
	blocks := merged.ContentBlocks
	if len(blocks) != 2 {
		t.Fatalf("blocks: %#v", blocks)
	}
	if blocks[0].(TextBlock).Text != "this is" {
		t.Fatalf("block 0: %#v", blocks[0])
	}
	if blocks[1].(TextBlock).Text != "ok" {
		t.Fatalf("block 1: %#v", blocks[1])
	}
	if Text(merged) != "this isok" {
		t.Fatalf("text projection: %q", Text(merged))
	}
}

// A delta without an index appends as a new block rather than merging.
func TestMergeChunkUnindexedTextBlockAppends(t *testing.T) {
	base := Message{Role: RoleAI, ContentBlocks: []ContentBlock{TextBlock{Text: "a"}}}
	merged := MergeChunk(base, Message{Role: RoleAI, ContentBlocks: []ContentBlock{TextBlock{Text: "b"}}})
	if len(merged.ContentBlocks) != 2 {
		t.Fatalf("blocks: %#v", merged.ContentBlocks)
	}
	if Text(merged) != "ab" {
		t.Fatalf("text: %q", Text(merged))
	}
}

// Tool calls merge by ID with a deep Args merge (MergeDicts: missing keys fill
// in, strings concatenate, nested maps recurse).
func TestMergeChunkToolCallsMergeByID(t *testing.T) {
	base := Message{Role: RoleAI, ToolCalls: []ToolCall{{
		ID:   "call_1",
		Name: "person",
		Args: map[string]any{"name": "Ad", "nested": map[string]any{"k": "v1"}},
	}}}
	delta := Message{Role: RoleAI, ToolCalls: []ToolCall{{
		ID:   "call_1",
		Name: "person",
		Args: map[string]any{"name": "a", "age": 37, "nested": map[string]any{"j": "v2"}},
	}}}
	merged := MergeChunk(base, delta)
	if len(merged.ToolCalls) != 1 {
		t.Fatalf("tool calls: %#v", merged.ToolCalls)
	}
	args := merged.ToolCalls[0].Args
	if args["name"] != "Ada" {
		t.Fatalf("string args concatenate: %#v", args)
	}
	if args["age"] != 37 {
		t.Fatalf("missing keys fill in: %#v", args)
	}
	nested := args["nested"].(map[string]any)
	if nested["k"] != "v1" || nested["j"] != "v2" {
		t.Fatalf("nested maps recurse: %#v", nested)
	}
}

// Different IDs append as separate calls.
func TestMergeChunkDistinctToolCallsAppend(t *testing.T) {
	base := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "a", Name: "one"}}}
	delta := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "b", Name: "two"}}}
	merged := MergeChunk(base, delta)
	if len(merged.ToolCalls) != 2 {
		t.Fatalf("tool calls: %#v", merged.ToolCalls)
	}
}

// AdditionalKwargs/ResponseMetadata merge via MergeDicts and usage sums via
// AddUsage (ai.py:664-669, 712-714); the ID picks the best-ranked chunk id.
func TestMergeChunkMetadataUsageAndID(t *testing.T) {
	base := AI("")
	base.ResponseMetadata = map[string]any{"finish_reason": "tool_calls", "model": "m-1"}
	base.AdditionalKwargs = map[string]any{"foo": "bar"}
	base.UsageMetadata = UsageMetadata{InputTokens: 3, OutputTokens: 4, TotalTokens: 7}
	base.ID = "lc_run-abc"

	delta := AI("")
	delta.ResponseMetadata = map[string]any{"finish_reason": "stop"}
	delta.UsageMetadata = UsageMetadata{InputTokens: 3, OutputTokens: 6, TotalTokens: 9}
	delta.ID = "provider-9"

	merged := MergeChunk(base, delta)
	// Python applies merge_dicts to response_metadata (ai.py:664-669), whose
	// string rule is concatenation when both chunks carry the same key —
	// faithful parity even though the work-item shorthand says "override";
	// providers send finish_reason once, so the case is rare.
	if merged.ResponseMetadata["finish_reason"] != "tool_callsstop" {
		t.Fatalf("response metadata follows merge_dicts: %#v", merged.ResponseMetadata)
	}
	if merged.ResponseMetadata["model"] != "m-1" {
		t.Fatalf("response metadata keeps absent keys: %#v", merged.ResponseMetadata)
	}
	if merged.AdditionalKwargs["foo"] != "bar" {
		t.Fatalf("additional kwargs: %#v", merged.AdditionalKwargs)
	}
	if merged.UsageMetadata != (UsageMetadata{InputTokens: 6, OutputTokens: 10, TotalTokens: 16}) {
		t.Fatalf("usage sums: %+v", merged.UsageMetadata)
	}
	// Provider ids outrank lc_run- ids (PreferMessageChunkID).
	if merged.ID != "provider-9" {
		t.Fatalf("id ranking: %q", merged.ID)
	}
}

// Merging must not alias the inputs: later mutation of the chunk must not
// leak into the accumulated message.
func TestMergeChunkDoesNotAliasInputs(t *testing.T) {
	base := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "c", Name: "n", Args: map[string]any{"a": "x"}}}}
	delta := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "c", Name: "n", Args: map[string]any{"a": "y"}}}}
	merged := MergeChunk(base, delta)
	delta.ToolCalls[0].Args["a"] = "mutated"
	if !reflect.DeepEqual(merged.ToolCalls[0].Args["a"], "xy") {
		t.Fatalf("merged args aliased the chunk: %#v", merged.ToolCalls[0].Args)
	}
}

// merge_dicts concatenates same-key strings except identification keys:
// equal "id"/"output_version"/"model_provider" are kept as-is and an
// "lc_"-prefixed "index" is never overwritten (_merge.py:45-63). Expected
// values verified against the reference venv's merge_dicts.
func TestMergeChunkDictsStringConcatAndSpecialKeys(t *testing.T) {
	base := AI("")
	base.AdditionalKwargs = map[string]any{
		"id":             "run-1",
		"output_version": "v1",
		"model_provider": "openai",
		"index":          "lc_0",
		"finish_reason":  "tool_",
	}
	delta := AI("")
	delta.AdditionalKwargs = map[string]any{
		"id":             "run-1", // equal → kept
		"output_version": "v1",    // equal → kept
		"model_provider": "openai",
		"index":          "0", // lc_-prefixed left is kept
		"finish_reason":  "calls",
	}
	merged := MergeChunk(base, delta)
	kwargs := merged.AdditionalKwargs
	if kwargs["id"] != "run-1" || kwargs["output_version"] != "v1" || kwargs["model_provider"] != "openai" {
		t.Fatalf("identification keys must not double: %#v", kwargs)
	}
	if kwargs["index"] != "lc_0" {
		t.Fatalf("lc_-prefixed index is kept: %#v", kwargs)
	}
	if kwargs["finish_reason"] != "tool_calls" {
		t.Fatalf("plain strings concatenate: %#v", kwargs)
	}

	// Differing non-identification strings concatenate (verified: "run-1" +
	// "run-2" → "run-1run-2").
	base2 := AI("")
	base2.AdditionalKwargs = map[string]any{"id": "run-1"}
	delta2 := AI("")
	delta2.AdditionalKwargs = map[string]any{"id": "run-2"}
	if got := MergeChunk(base2, delta2).AdditionalKwargs["id"]; got != "run-1run-2" {
		t.Fatalf("differing strings concatenate: %#v", got)
	}
}

// Nested dicts recurse; a nil right value is skipped (left preserved) and a
// nil left value adopts the right (_merge.py:33-38).
func TestMergeChunkDictsNestedAndNone(t *testing.T) {
	base := AI("")
	base.AdditionalKwargs = map[string]any{
		"function_call": map[string]any{"arguments": nil, "name": "f"},
		"kept":          "left",
	}
	delta := AI("")
	delta.AdditionalKwargs = map[string]any{
		"function_call": map[string]any{"arguments": "{\n"}, // nil left adopts right
		"kept":          nil,                                // nil right skipped
		"new":           "filled",
	}
	merged := MergeChunk(base, delta)
	fn := merged.AdditionalKwargs["function_call"].(map[string]any)
	if fn["arguments"] != "{\n" || fn["name"] != "f" {
		t.Fatalf("nested merge: %#v", fn)
	}
	if merged.AdditionalKwargs["kept"] != "left" {
		t.Fatalf("nil right must be skipped: %#v", merged.AdditionalKwargs)
	}
	if merged.AdditionalKwargs["new"] != "filled" {
		t.Fatalf("missing keys fill in: %#v", merged.AdditionalKwargs)
	}
}

// List-valued kwargs follow merge_dicts → merge_lists (_merge.py:67-68,
// 98-130): plain elements append, dicts carrying an "index" merge into the
// first element with the same index (string args concatenate, the wire's
// tool_call_chunks case). Expected values verified against the reference
// venv's merge_dicts.
func TestMergeChunkDictsListFields(t *testing.T) {
	base := AI("")
	base.AdditionalKwargs = map[string]any{"items": []any{"a", map[string]any{"index": 0, "args": "a"}}}
	delta := AI("")
	delta.AdditionalKwargs = map[string]any{"items": []any{"b", map[string]any{"index": 0, "args": "b"}, map[string]any{"index": 1, "args": "c"}}}
	merged := MergeChunk(base, delta)
	items := merged.AdditionalKwargs["items"].([]any)
	if len(items) != 4 {
		t.Fatalf("list merge: %#v", items)
	}
	if items[0] != "a" || items[2] != "b" {
		t.Fatalf("plain elements append in order: %#v", items)
	}
	first := items[1].(map[string]any)
	if first["index"] != 0 || first["args"] != "ab" {
		t.Fatalf("indexed dicts merge into the first same-index element: %#v", first)
	}
	second := items[3].(map[string]any)
	if second["index"] != 1 || second["args"] != "c" {
		t.Fatalf("a different index appends: %#v", second)
	}
}

// Int-valued kwargs: unequal values sum, equal values pass through, and the
// "created"/"timestamp" temporal keys are last-wins (_merge.py:69-88); where
// Python raises TypeError (bool mismatch, unequal floats) the streaming
// merge keeps the later value — the documented non-failing adaptation.
func TestMergeChunkDictsIntFields(t *testing.T) {
	base := AI("")
	base.AdditionalKwargs = map[string]any{"n": 3, "created": 100, "flag": true, "f": 1.5}
	delta := AI("")
	delta.AdditionalKwargs = map[string]any{"n": 4, "created": 200, "flag": false, "f": 2.5}
	merged := MergeChunk(base, delta)
	if merged.AdditionalKwargs["n"] != 7 {
		t.Fatalf("unequal ints sum: %#v", merged.AdditionalKwargs)
	}
	if merged.AdditionalKwargs["created"] != 200 {
		t.Fatalf("temporal keys are last-wins: %#v", merged.AdditionalKwargs)
	}
	if merged.AdditionalKwargs["flag"] != false {
		t.Fatalf("Python raises on bool mismatch; Go keeps the later value: %#v", merged.AdditionalKwargs)
	}
	if merged.AdditionalKwargs["f"] != 2.5 {
		t.Fatalf("Python raises on unequal floats; Go keeps the later value: %#v", merged.AdditionalKwargs)
	}

	equal := MergeChunk(
		func() Message { m := AI(""); m.AdditionalKwargs = map[string]any{"n": 3, "f": 1.5}; return m }(),
		func() Message { m := AI(""); m.AdditionalKwargs = map[string]any{"n": 3, "f": 1.5}; return m }(),
	)
	if equal.AdditionalKwargs["n"] != 3 || equal.AdditionalKwargs["f"] != 1.5 {
		t.Fatalf("equal values pass through: %#v", equal.AdditionalKwargs)
	}
}

// The usage gate (ai.py:692-697): with no usage on either side the merged
// chunk stays zero (Python's usage_metadata=None); details extras sum
// key-wise like _dict_int_op (usage.py:40-61) and a detail-only side is
// preserved without aliasing. Verified against the reference venv.
func TestMergeChunkUsageGateAndExtras(t *testing.T) {
	none := MergeChunk(AI("a"), AI("b"))
	if none.UsageMetadata != (UsageMetadata{}) {
		t.Fatalf("no usage anywhere must stay zero (Python None): %+v", none.UsageMetadata)
	}

	base := AI("")
	base.UsageMetadata = UsageMetadata{
		InputTokens: 5, OutputTokens: 0, TotalTokens: 5,
		InputTokenDetails: &InputTokenDetails{Extras: map[string]any{"custom_extra": 7}},
	}
	delta := AI("")
	delta.UsageMetadata = UsageMetadata{
		InputTokens: 0, OutputTokens: 10, TotalTokens: 10,
		InputTokenDetails:  &InputTokenDetails{CacheRead: 4},
		OutputTokenDetails: &OutputTokenDetails{Reasoning: 2},
	}
	merged := MergeChunk(base, delta)
	if merged.UsageMetadata.InputTokens != 5 || merged.UsageMetadata.OutputTokens != 10 ||
		merged.UsageMetadata.TotalTokens != 15 {
		t.Fatalf("usage sums: %+v", merged.UsageMetadata)
	}
	input := merged.UsageMetadata.InputTokenDetails
	if input.CacheRead != 4 || input.Extras["custom_extra"] != 7 {
		t.Fatalf("details merge with extras: %+v", input)
	}
	if merged.UsageMetadata.OutputTokenDetails.Reasoning != 2 {
		t.Fatalf("output details: %+v", merged.UsageMetadata.OutputTokenDetails)
	}
	// One-sided usage is preserved (Python returns the non-None side).
	single := AI("")
	single.UsageMetadata = UsageMetadata{InputTokens: 2, TotalTokens: 2}
	if got := MergeChunk(single, AI("x")).UsageMetadata; got != (UsageMetadata{InputTokens: 2, TotalTokens: 2}) {
		t.Fatalf("one-sided usage preserved: %+v", got)
	}
}

// Chunk-id ranking (ai.py:699-720): provider ids (no lc_ prefix) win
// outright; among generated ids "lc_run-" outranks plain "lc_"; the first of
// a rank wins. Verified against the reference venv.
func TestMergeChunkIDRanking(t *testing.T) {
	plain := AI("")
	plain.ID = "lc_plain"
	run := AI("")
	run.ID = "lc_run-abc"
	if got := MergeChunk(plain, run).ID; got != "lc_run-abc" {
		t.Fatalf("lc_run outranks plain lc_: %q", got)
	}
	if got := MergeChunk(run, plain).ID; got != "lc_run-abc" {
		t.Fatalf("lc_run outranks plain lc_ in both orders: %q", got)
	}
	first := AI("")
	first.ID = "prov-1"
	second := AI("")
	second.ID = "prov-2"
	if got := MergeChunk(first, second).ID; got != "prov-1" {
		t.Fatalf("first provider id wins: %q", got)
	}
	if got := MergeChunk(run, second).ID; got != "prov-2" {
		t.Fatalf("provider beats generated ids regardless of order: %q", got)
	}
	if got := MergeChunk(plain, AI("")).ID; got != "lc_plain" {
		t.Fatalf("empty ids are skipped: %q", got)
	}
}

// Invalid tool calls survive the merge by appending (Python re-derives them
// from the merged tool_call_chunks, ai.py:521-574; the Go model keeps parsed
// InvalidToolCalls — the structural mapping documented on MergeChunk).
func TestMergeChunkInvalidToolCallsAppend(t *testing.T) {
	base := Message{Role: RoleAI, InvalidToolCalls: []InvalidToolCall{{Name: "one", Args: "oops{"}}}
	delta := Message{Role: RoleAI, InvalidToolCalls: []InvalidToolCall{{Name: "two", Args: "nope["}}}
	merged := MergeChunk(base, delta)
	if len(merged.InvalidToolCalls) != 2 || merged.InvalidToolCalls[0].Name != "one" || merged.InvalidToolCalls[1].Name != "two" {
		t.Fatalf("invalid tool calls append: %#v", merged.InvalidToolCalls)
	}
}

// ToolArgsFilter is the key_name filter of the streamed function_calling
// structured-output faces (Python's JsonOutputKeyToolsParser.parse_result
// filter, openai_tools.py:305-312): the tool names itself on the opening
// chunk, later args slices carry only the wire index, and only the expected
// tool's slices project. sawToolCall counts ANY tool call — the
// no-tool-call stream-end admonition keys on tool calls generally.
func TestToolArgsFilterTracksWireIndexes(t *testing.T) {
	f := NewToolArgsFilter("AnswerSchema")

	open := AI("")
	open.ContentBlocks = []ContentBlock{
		ToolCallChunkBlock{ID: "w", Name: "Wrong", Index: 0},
		ToolCallChunkBlock{ID: "r", Name: "AnswerSchema", Index: 1},
	}
	delta, saw := f.Delta(open)
	if delta != "" || !saw {
		t.Fatalf("open = %q, saw=%v, want empty args (no matched slice yet) and saw=true", delta, saw)
	}

	slices := AI("")
	slices.ContentBlocks = []ContentBlock{
		ToolCallChunkBlock{Args: `{wrong`, Index: 0},
		ToolCallChunkBlock{Args: `{"an`, Index: 1},
	}
	delta, saw = f.Delta(slices)
	if delta != `{"an` || !saw {
		t.Fatalf("slices = %q, saw=%v, want only index 1's text", delta, saw)
	}

	assembled := AI("")
	assembled.ContentBlocks = []ContentBlock{ToolCallBlock{ID: "x", Name: "Wrong"}}
	delta, saw = f.Delta(assembled)
	if delta != "" || !saw {
		t.Fatalf("assembled = %q, saw=%v, want evidence without text", delta, saw)
	}

	// An empty toolName disables the filter (every slice projects).
	open0 := NewToolArgsFilter("")
	delta, _ = open0.Delta(slices)
	if delta != `{wrong{"an` {
		t.Fatalf("disabled filter = %q, want all slices", delta)
	}
}
