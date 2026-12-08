package messages

import (
	"encoding/json"
	"testing"
)

// TestTokenDetailsJSONRoundTrip locks the Extras codec: typed keys decode
// into fields, unknown keys collect into Extras, and marshaling folds Extras
// back next to the typed keys (Python's pydantic details accept arbitrary
// keys — the service-tier prefixed spellings, base.py:4731-4739/4744-4756).
func TestTokenDetailsJSONRoundTrip(t *testing.T) {
	raw := `{"cache_read":5,"cache_creation":2,"audio":1,"ephemeral_5m_input_tokens":3,"priority_cache_read":9,"custom":"x"}`
	var in InputTokenDetails
	if err := json.Unmarshal([]byte(raw), &in); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if in.CacheRead != 5 || in.CacheCreation != 2 || in.Audio != 1 || in.Ephemeral5mInputTokens != 3 {
		t.Fatalf("typed fields: %+v", in)
	}
	if in.Extras["priority_cache_read"] != float64(9) || in.Extras["custom"] != "x" {
		t.Fatalf("extras: %+v", in.Extras)
	}
	out, err := json.Marshal(in)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var back map[string]any
	if err := json.Unmarshal(out, &back); err != nil {
		t.Fatalf("re-decode: %v", err)
	}
	for _, key := range []string{"cache_read", "cache_creation", "audio", "ephemeral_5m_input_tokens", "priority_cache_read", "custom"} {
		if _, ok := back[key]; !ok {
			t.Fatalf("marshaled details missing %q: %v", key, back)
		}
	}

	var od OutputTokenDetails
	if err := json.Unmarshal([]byte(`{"reasoning":4,"audio":2,"priority_reasoning":7}`), &od); err != nil {
		t.Fatalf("unmarshal output: %v", err)
	}
	if od.Reasoning != 4 || od.Audio != 2 || od.Extras["priority_reasoning"] != float64(7) {
		t.Fatalf("output details: %+v", od)
	}
	encoded, err := json.Marshal(od)
	if err != nil {
		t.Fatalf("marshal output: %v", err)
	}
	var odBack map[string]any
	if err := json.Unmarshal(encoded, &odBack); err != nil {
		t.Fatalf("re-decode output: %v", err)
	}
	if _, ok := odBack["priority_reasoning"]; !ok {
		t.Fatalf("marshaled output details lost the extra: %v", odBack)
	}
}

// TestAddUsageSumsDetails ports Python's add_usage semantics
// (test_ai.py:130-147, add_ai_message_chunks_usage 175-205): counts and both
// detail structs sum; a nil side contributes nothing.
func TestAddUsageSumsDetails(t *testing.T) {
	a := UsageMetadata{
		InputTokens: 10, OutputTokens: 4, TotalTokens: 14,
		InputTokenDetails:  &InputTokenDetails{CacheRead: 3, Ephemeral5mInputTokens: 1},
		OutputTokenDetails: &OutputTokenDetails{Reasoning: 2},
	}
	b := UsageMetadata{
		InputTokens: 1, OutputTokens: 2, TotalTokens: 3,
		InputTokenDetails:  &InputTokenDetails{CacheCreation: 7},
		OutputTokenDetails: &OutputTokenDetails{Audio: 5},
	}
	sum := AddUsage(a, b)
	if sum.InputTokens != 11 || sum.OutputTokens != 6 || sum.TotalTokens != 17 {
		t.Fatalf("counts: %+v", sum)
	}
	if sum.InputTokenDetails.CacheRead != 3 || sum.InputTokenDetails.CacheCreation != 7 || sum.InputTokenDetails.Ephemeral5mInputTokens != 1 {
		t.Fatalf("input details: %+v", sum.InputTokenDetails)
	}
	if sum.OutputTokenDetails.Reasoning != 2 || sum.OutputTokenDetails.Audio != 5 {
		t.Fatalf("output details: %+v", sum.OutputTokenDetails)
	}
	oneSided := AddUsage(UsageMetadata{InputTokens: 5}, UsageMetadata{})
	if oneSided.InputTokens != 5 || oneSided.InputTokenDetails != nil || oneSided.OutputTokenDetails != nil {
		t.Fatalf("one-sided sum: %+v", oneSided)
	}
}

// TestMergeDictsSemantics ports Python's merge_dicts matrix (test_utils.py:
// 146-160): None fills, strings concatenate, nested maps recurse, and
// mismatched leaf types keep the later value where Python raises.
func TestMergeDictsSemantics(t *testing.T) {
	merged := MergeDicts(
		map[string]any{"name": "web_search", "arguments": nil, "nested": map[string]any{"a": "x"}},
		map[string]any{"name": "_v2", "arguments": "{}", "nested": map[string]any{"b": "y"}, "extra": 1},
	)
	if merged["name"] != "web_search_v2" {
		t.Fatalf("string concat: %v", merged["name"])
	}
	if merged["arguments"] != "{}" {
		t.Fatalf("nil fill: %v", merged["arguments"])
	}
	nested, _ := merged["nested"].(map[string]any)
	if nested["a"] != "x" || nested["b"] != "y" {
		t.Fatalf("nested recurse: %v", merged["nested"])
	}
	if merged["extra"] != 1 {
		t.Fatalf("missing key fill: %v", merged)
	}
	if got := MergeDicts(nil, map[string]any{"k": "v"}); got["k"] != "v" {
		t.Fatalf("nil left: %v", got)
	}
	// Type-mismatched leaves: Python raises TypeError; the streaming
	// aggregation keeps the later value (see DIVERGENCES.md).
	mismatch := MergeDicts(map[string]any{"k": "str"}, map[string]any{"k": 3})
	if mismatch["k"] != 3 {
		t.Fatalf("mismatch keeps later: %v", mismatch)
	}
	// A nil right value never overwrites an existing key.
	keepNil := MergeDicts(map[string]any{"k": "v"}, map[string]any{"k": nil})
	if keepNil["k"] != "v" {
		t.Fatalf("nil right must not overwrite: %v", keepNil)
	}
}

// TestPreferMessageChunkIDRanks ports Python's chunk-id precedence
// (test_messages.py:210-226): a provider-meaningful id beats generated lc_
// ids regardless of arrival; lc_run- outranks plain lc_; first within rank.
func TestPreferMessageChunkIDRanks(t *testing.T) {
	if got := PreferMessageChunkID("lc_run-abc", "provider_1"); got != "provider_1" {
		t.Fatalf("provider id must win: %q", got)
	}
	if got := PreferMessageChunkID("provider_1", "lc_def"); got != "provider_1" {
		t.Fatalf("provider id must stick: %q", got)
	}
	if got := PreferMessageChunkID("lc_plain", "lc_run-1"); got != "lc_run-1" {
		t.Fatalf("lc_run- outranks lc_: %q", got)
	}
	if got := PreferMessageChunkID("lc_run-1", "lc_run-2"); got != "lc_run-1" {
		t.Fatalf("first within rank wins: %q", got)
	}
	if got := PreferMessageChunkID("keep", ""); got != "keep" {
		t.Fatalf("empty candidate ignored: %q", got)
	}
	if got := PreferMessageChunkID("", "first"); got != "first" {
		t.Fatalf("empty current adopts candidate: %q", got)
	}
}

// TestParseTextBlockAnnotationsFromJSON locks the JSON-path fix: annotations
// decoded from JSON arrive as []any of dicts and used to be silently dropped
// by a []Annotation type assertion; they now parse into the Annotation union.
func TestParseTextBlockAnnotationsFromJSON(t *testing.T) {
	block := ParseContentBlock(map[string]any{
		"type": "text", "text": "see docs",
		"annotations": []any{
			map[string]any{
				"type": "citation", "cited_text": "doc", "url": "https://x",
				"start_index": float64(3), "end_index": float64(7),
			},
			map[string]any{"type": "custom", "k": 1},
			"bare string entry",
		},
	})
	text, ok := block.(TextBlock)
	if !ok {
		t.Fatalf("block = %#v", block)
	}
	if len(text.Annotations) != 3 {
		t.Fatalf("annotations = %#v", text.Annotations)
	}
	cit, ok := text.Annotations[0].(Citation)
	if !ok || cit.CitedText != "doc" || cit.URL != "https://x" {
		t.Fatalf("citation = %#v", text.Annotations[0])
	}
	if cit.StartIndex == nil || *cit.StartIndex != 3 || cit.EndIndex == nil || *cit.EndIndex != 7 {
		t.Fatalf("citation indexes = %v %v", cit.StartIndex, cit.EndIndex)
	}
	ns, ok := text.Annotations[1].(NonStandardAnnotation)
	if !ok || ns.Value["k"] != 1 {
		t.Fatalf("non-standard = %#v", text.Annotations[1])
	}
	// Non-dict entries wrap as non-standard annotations rather than
	// disappearing.
	bare, ok := text.Annotations[2].(NonStandardAnnotation)
	if !ok || bare.Value["value"] != "bare string entry" {
		t.Fatalf("bare entry = %#v", text.Annotations[2])
	}
}

// TestToolResultContentJSON covers the tool_result content rendering for the
// OpenAI conversion: empty strings become nil content, plain strings ride
// as-is, and block lists render as the marshaled block array.
func TestToolResultContentJSON(t *testing.T) {
	if got := toolResultContentJSON(""); got != nil {
		t.Fatalf("empty content = %v, want nil", got)
	}
	if got := toolResultContentJSON("done"); got != "done" {
		t.Fatalf("string content = %v", got)
	}
	blocks := []any{
		map[string]any{"type": "text", "text": "row 1"},
		map[string]any{"type": "text", "text": "row 2"},
	}
	got, ok := toolResultContentJSON(blocks).([]map[string]any)
	if !ok || len(got) != 2 || got[0]["text"] != "row 1" {
		t.Fatalf("block content = %#v", toolResultContentJSON(blocks))
	}
}
