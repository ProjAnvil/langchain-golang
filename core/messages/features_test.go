package messages

import "testing"

func TestRemoveMessageSentinel(t *testing.T) {
	rm := RemoveMessage{ID: "msg_1"}
	if !rm.IsRemoveMessage() {
		t.Fatalf("RemoveMessage.IsRemoveMessage() = false, want true")
	}
	if rm.MessageID() != "msg_1" {
		t.Fatalf("RemoveMessage.MessageID() = %q, want %q", rm.MessageID(), "msg_1")
	}

	// Both Message and RemoveMessage satisfy the MessageUpdate union.
	var _ MessageUpdate = rm
	var _ MessageUpdate = Human("hi")
}

func TestFilterExcludeToolCalls(t *testing.T) {
	// Python semantics (utils.py:1009-1013): exclude_tool_calls=True drops
	// AIMessages that carry tool calls and every ToolMessage entirely.
	ai := AI("").WithContentBlocks([]ContentBlock{
		TextBlock{Text: "intro"},
		ToolCallBlock{ID: "call_1", Name: "search", Args: map[string]any{"q": "x"}},
	})
	ai.ToolCalls = []ToolCall{{ID: "call_1", Name: "search"}}

	got := Filter([]Message{ai, Tool("call_1", "ok")}, FilterOptions{ExcludeToolCalls: true})
	if len(got) != 0 {
		t.Fatalf("Filter() returned %d messages, want 0 (AI-with-calls and ToolMessages dropped)", len(got))
	}

	// The id-list mode (utils.py:1016-1045) removes only matching calls and
	// their blocks; an AI message emptied by the removal drops entirely, and
	// the ToolMessage answering a listed id drops too. Unlisted siblings
	// survive.
	mixed := AI("partial")
	mixed.ToolCalls = []ToolCall{
		{ID: "keep_1", Name: "keep"},
		{ID: "drop_1", Name: "drop"},
	}
	gotList := Filter([]Message{mixed, Tool("keep_1", "r1"), Tool("drop_1", "r2")},
		FilterOptions{ExcludeToolCalls: []string{"drop_1"}})
	if len(gotList) != 2 {
		t.Fatalf("Filter() id-list returned %d messages, want 2: %+v", len(gotList), gotList)
	}
	if len(gotList[0].ToolCalls) != 1 || gotList[0].ToolCalls[0].ID != "keep_1" {
		t.Fatalf("unlisted call must survive: %+v", gotList[0].ToolCalls)
	}
	if gotList[1].ToolCallID != "keep_1" {
		t.Fatalf("unlisted ToolMessage must survive: %+v", gotList[1])
	}

	allDropped := AI("")
	allDropped.ToolCalls = []ToolCall{{ID: "drop_2", Name: "drop"}}
	gotAll := Filter([]Message{allDropped}, FilterOptions{ExcludeToolCalls: []string{"drop_2"}})
	if len(gotAll) != 0 {
		t.Fatalf("AI message emptied by id-list removal must drop: %+v", gotAll)
	}

	// Without the flag nothing changes.
	gotNone := Filter([]Message{mixed}, FilterOptions{})
	if len(gotNone[0].ToolCalls) != 2 {
		t.Fatalf("no-flag Filter must keep all calls: %+v", gotNone[0].ToolCalls)
	}
}

func TestFilterExcludeToolCallsPrunesBlocks(t *testing.T) {
	// The id-list mode also prunes matching tool_call content blocks
	// (utils.py:1016-1045): an excluded id removes the block while sibling
	// blocks survive.
	ai := AI("partial").WithContentBlocks([]ContentBlock{
		TextBlock{Text: "intro"},
		ToolCallBlock{ID: "drop_1", Name: "drop", Args: map[string]any{}},
		ToolCallBlock{ID: "keep_1", Name: "keep", Args: map[string]any{}},
	})
	ai.ToolCalls = []ToolCall{
		{ID: "drop_1", Name: "drop"},
		{ID: "keep_1", Name: "keep"},
	}
	got := Filter([]Message{ai}, FilterOptions{ExcludeToolCalls: []string{"drop_1"}})
	if len(got) != 1 {
		t.Fatalf("Filter() = %d messages, want 1", len(got))
	}
	if len(got[0].ToolCalls) != 1 || got[0].ToolCalls[0].ID != "keep_1" {
		t.Fatalf("tool calls = %+v, want only keep_1", got[0].ToolCalls)
	}
	var blockIDs []string
	for _, block := range got[0].ContentBlocks {
		if tc, ok := block.(ToolCallBlock); ok {
			blockIDs = append(blockIDs, tc.ID)
		}
	}
	if len(blockIDs) != 1 || blockIDs[0] != "keep_1" {
		t.Fatalf("tool_call blocks = %v, want only keep_1", blockIDs)
	}
	if _, hasText := got[0].ContentBlocks[0].(TextBlock); !hasText {
		t.Fatalf("sibling text block must survive: %+v", got[0].ContentBlocks)
	}
}

func TestBufferStringXML(t *testing.T) {
	got := BufferStringXML([]Message{
		Human("Hi, how are you?"),
		AI("Good, how are you?"),
	})
	want := `<message type="human">Hi, how are you?</message>` +
		"\n" + `<message type="ai">Good, how are you?</message>`
	if got != want {
		t.Fatalf("BufferStringXML() = %q, want %q", got, want)
	}
}

func TestBufferStringXMLEscaping(t *testing.T) {
	got := BufferStringXML([]Message{Human(`Is 5 < 10 & 10 > 5?`)})
	want := `<message type="human">Is 5 &lt; 10 &amp; 10 &gt; 5?</message>`
	if got != want {
		t.Fatalf("BufferStringXML() = %q, want %q", got, want)
	}
}

func TestBufferStringXMLToolCalls(t *testing.T) {
	ai := AI("I'll search for that.")
	ai.ToolCalls = []ToolCall{
		{ID: "call_123", Name: "search", Args: map[string]any{"query": "weather"}},
	}
	got := BufferStringXML([]Message{ai})
	want := `<message type="ai">` + "\n" +
		`  <content>I'll search for that.</content>` + "\n" +
		`  <tool_call id="call_123" name="search">{"query":"weather"}</tool_call>` + "\n" +
		`</message>`
	if got != want {
		t.Fatalf("BufferStringXML() = %q, want %q", got, want)
	}
}

func TestBufferStringXMLContentBlocks(t *testing.T) {
	msg := AI("").WithContentBlocks([]ContentBlock{
		TextBlock{Text: "hello <world>"},
		ReasoningBlock{Reasoning: "thinking & stuff"},
	})
	got := BufferStringXML([]Message{msg})
	want := `<message type="ai">hello &lt;world&gt; <reasoning>thinking &amp; stuff</reasoning></message>`
	if got != want {
		t.Fatalf("BufferStringXML() = %q, want %q", got, want)
	}
}

func TestMessageUpdateSeal(t *testing.T) {
	// Both members of the MessageUpdate union implement the seal method.
	Message{}.isMessageUpdate()
	RemoveMessage{}.isMessageUpdate()
}
