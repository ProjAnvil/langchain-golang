package messages

// Edge-path tests for the merge helpers and content-block plumbing the
// streaming fixtures do not reach: every block type's discriminator, the
// list-payload fold branches (_merge.py:159-176), the usage-extras sum, the
// tool-call merge keys, and the unmarshalable-index key fallback.

import (
	"reflect"
	"testing"
)

// Every content block reports its wire discriminator and satisfies
// ContentBlock.
func TestContentBlockDiscriminators(t *testing.T) {
	blocks := []ContentBlock{
		TextBlock{}, ImageBlock{}, VideoBlock{}, AudioBlock{}, FileBlock{},
		PlainTextBlock{}, ReasoningBlock{}, RefusalBlock{},
		ToolCallBlock{Name: "x"}, ToolCallChunkBlock{}, InvalidToolCallBlock{},
		ServerToolCall{}, ServerToolCallChunk{}, ServerToolResult{},
		NonStandardContentBlock{Type: "vendor_block"},
	}
	want := []string{
		"text", "image", "video", "audio", "file", "text-plain", "reasoning",
		"refusal", "tool_call", "tool_call_chunk", "invalid_tool_call",
		"server_tool_call", "server_tool_call_chunk", "server_tool_result",
		"vendor_block",
	}
	for i, block := range blocks {
		if block.BlockType() != want[i] {
			t.Fatalf("block %d type = %q, want %q", i, block.BlockType(), want[i])
		}
	}
	// The annotation and content-block markers seal the sets.
	var _ interface{ isAnnotation() } = Citation{}
	var _ interface{ isAnnotation() } = NonStandardAnnotation{}
	for _, block := range blocks {
		if _, ok := block.(interface{ isContentBlock() }); !ok {
			t.Fatalf("block %T does not seal isContentBlock", block)
		}
	}
	// Message and RemoveMessage seal MessageUpdate.
	var _ MessageUpdate = Message{}
	var _ MessageUpdate = RemoveMessage{}
}

func TestMergeListPayloadBranches(t *testing.T) {
	// Standard existing + non_standard incoming folds the value into extras.
	out := mergeListPayload(
		map[string]any{"type": "text", "text": "a"},
		map[string]any{"type": "non_standard", "value": map[string]any{"k": "v", "type": "z"}},
	)
	if !reflect.DeepEqual(out, map[string]any{"extras": map[string]any{"k": "v"}}) {
		t.Fatalf("standard+non_standard = %#v", out)
	}
	// non_standard existing + non_standard incoming folds into value,
	// keeping the incoming index on the prepared payload.
	out = mergeListPayload(
		map[string]any{"type": "non_standard", "value": map[string]any{"k": "old"}},
		map[string]any{"type": "non_standard", "index": 3, "value": map[string]any{"k": "new", "type": "z"}},
	)
	if !reflect.DeepEqual(out, map[string]any{"value": map[string]any{"k": "new"}, "index": 3}) {
		t.Fatalf("non_standard+non_standard = %#v", out)
	}
	// A plain incoming type key is stripped so it never overwrites.
	out = mergeListPayload(
		map[string]any{"type": "text", "text": "a"},
		map[string]any{"type": "text", "text": "b", "extra": true},
	)
	if !reflect.DeepEqual(out, map[string]any{"text": "b", "extra": true}) {
		t.Fatalf("type-strip = %#v", out)
	}
	// No type key: incoming passes through verbatim.
	in := map[string]any{"k": "v"}
	if out = mergeListPayload(map[string]any{"type": "text"}, in); !reflect.DeepEqual(out, in) {
		t.Fatalf("passthrough = %#v", out)
	}
}

func TestSumExtrasBranches(t *testing.T) {
	if got := sumExtras(nil, nil); got != nil {
		t.Fatalf("empty+empty = %#v, want nil", got)
	}
	b := map[string]any{"k": 1}
	if got := sumExtras(nil, b); !reflect.DeepEqual(got, b) {
		t.Fatalf("empty a copies b: %#v", got)
	}
	got := sumExtras(
		map[string]any{
			"tokens":  1,
			"details": map[string]any{"cache": 2, "other": "x"},
			"mixed":   "left",
		},
		map[string]any{
			"tokens":  2,
			"details": map[string]any{"cache": 3, "added": 4},
			"mixed":   "right",
		},
	)
	want := map[string]any{
		"tokens":  3,
		"details": map[string]any{"cache": 5, "other": "x", "added": 4},
		"mixed":   "right", // unmergeable mismatch keeps the later value
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("sumExtras = %#v, want %#v", got, want)
	}
}

// Tool-call merge keys: distinct IDs never fold; an ID-less chunk folds into
// an ID-less same-name entry; names and IDs backfill from the later chunk.
func TestMergeChunkToolCallMergeKeys(t *testing.T) {
	base := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "a", Name: "t", Args: map[string]any{"k": 1}}}}
	otherID := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "b", Name: "t", Args: map[string]any{"j": 2}}}}
	merged := MergeChunk(base, otherID)
	if len(merged.ToolCalls) != 2 {
		t.Fatalf("distinct IDs append: %#v", merged.ToolCalls)
	}

	nameless := Message{Role: RoleAI, ToolCalls: []ToolCall{{Name: "t", Args: map[string]any{"more": true}}}}
	idless := Message{Role: RoleAI, ToolCalls: []ToolCall{{Name: "t", Args: map[string]any{"k": 1}}}}
	merged = MergeChunk(idless, nameless)
	if len(merged.ToolCalls) != 1 || !reflect.DeepEqual(merged.ToolCalls[0].Args, map[string]any{"k": 1, "more": true}) {
		t.Fatalf("ID-less same-name fold: %#v", merged.ToolCalls)
	}

	unnamed := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "c9"}}}
	named := Message{Role: RoleAI, ToolCalls: []ToolCall{{ID: "c9", Name: "late", Args: map[string]any{}}}}
	merged = MergeChunk(unnamed, named)
	if len(merged.ToolCalls) != 1 || merged.ToolCalls[0].Name != "late" {
		t.Fatalf("name backfill: %#v", merged.ToolCalls)
	}
}

// The unfiltered ToolArgsDelta treats an assembled call as evidence without
// text, and an unmarshalable block index falls back to the empty key.
func TestToolArgsDeltaAssembledAndIndexKeyFallback(t *testing.T) {
	chunk := AI("")
	chunk.ContentBlocks = []ContentBlock{
		ToolCallBlock{ID: "x", Name: "t", Args: map[string]any{"a": 1}},
		ToolCallChunkBlock{Args: `{"b":`},
	}
	delta, saw := ToolArgsDelta(chunk)
	if delta != `{"b":` || !saw {
		t.Fatalf("delta=%q saw=%v, want text from the slice only", delta, saw)
	}
	if got := blockIndexKey(func() {}); got != "" {
		t.Fatalf("unmarshalable index key = %q, want empty", got)
	}
}
