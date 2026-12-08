package messages

import (
	"strings"
	"testing"
)

func TestCountTokensApproximately(t *testing.T) {
	msgs := []Message{Human("hello world")}
	got := CountTokensApproximately(msgs)
	// extra 3 + ceil((11 content + 4 role "user")/4)=4 → 7
	if got != 7 {
		t.Fatalf("CountTokensApproximately = %d, want 7", got)
	}
}

func TestTrimMessagesLastDropsOldest(t *testing.T) {
	msgs := []Message{
		Human(strings.Repeat("a", 40)),
		AI(strings.Repeat("b", 40)),
		Human("recent"),
	}
	out, err := TrimMessages(msgs, TrimMessagesOptions{MaxTokens: 10, Strategy: TrimStrategyLast})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 1 || out[0].Content != "recent" {
		t.Fatalf("trimmed = %#v, want only the recent message", out)
	}
}

func TestTrimMessagesFirstDropsNewest(t *testing.T) {
	msgs := []Message{
		Human("first"),
		AI(strings.Repeat("b", 40)),
		Human(strings.Repeat("c", 40)),
	}
	out, err := TrimMessages(msgs, TrimMessagesOptions{MaxTokens: 10, Strategy: TrimStrategyFirst})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 1 || out[0].Content != "first" {
		t.Fatalf("trimmed = %#v, want only the first message", out)
	}
}

func TestTrimMessagesIncludeSystem(t *testing.T) {
	// Python parity (utils.py:2181-2185, locked by test_trim_messages_
	// last_30_include_system): the system message's tokens come out of the
	// budget first, and the newest messages are kept within what is left.
	msgs := []Message{
		System("you are helpful"),
		Human(strings.Repeat("a", 40)),
		Human("recent"),
	}
	systemTokens := CountTokensApproximately([]Message{msgs[0]})
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens: systemTokens + CountTokensApproximately([]Message{msgs[2]}),
		Strategy:  TrimStrategyLast, IncludeSystem: true,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 2 || out[0].Role != RoleSystem || out[1].Content != "recent" {
		t.Fatalf("trimmed = %#v, want system + the recent message", out)
	}
	// A budget that cannot fit the system message plus anything keeps only
	// the system message.
	tight, err := TrimMessages(msgs, TrimMessagesOptions{MaxTokens: 10, Strategy: TrimStrategyLast, IncludeSystem: true})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(tight) != 1 || tight[0].Role != RoleSystem {
		t.Fatalf("tight budget trimmed = %#v, want only the system message", tight)
	}
}

func TestTrimMessagesInvalidStrategy(t *testing.T) {
	if _, err := TrimMessages([]Message{Human("x")}, TrimMessagesOptions{MaxTokens: 10, Strategy: "bogus"}); err == nil {
		t.Fatal("expected error for invalid strategy")
	}
}

func TestTrimMessagesNegativeMaxTokens(t *testing.T) {
	if _, err := TrimMessages([]Message{Human("x")}, TrimMessagesOptions{MaxTokens: -1}); err == nil {
		t.Fatal("expected error for negative max_tokens")
	}
}

func TestTrimMessagesStartOn(t *testing.T) {
	msgs := []Message{
		Human("old a"),
		AI("old b"),
		Human("keep from here"),
		AI("tail"),
	}
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens: 1000,
		Strategy:  TrimStrategyLast,
		StartOn:   []Role{RoleAI},
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 3 || out[0].Role != RoleAI || out[0].Content != "old b" {
		t.Fatalf("start_on trim = %#v, want to start at first AI (index 1)", out)
	}
}

func TestTrimMessagesEndOn(t *testing.T) {
	msgs := []Message{
		Human("a"),
		AI("b"),
		Human("c"),
	}
	out, err := TrimMessages(msgs, TrimMessagesOptions{MaxTokens: 1000, EndOn: []Role{RoleHuman}})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	// end_on=human → keep through the LAST human (index 2), so all 3 stay.
	if len(out) != 3 {
		t.Fatalf("end_on trim = %#v, want 3", out)
	}
}

func TestCountTokensApproximatelyToolCallsAndImages(t *testing.T) {
	ai := AI("")
	ai.ToolCalls = []ToolCall{{Name: "search", Args: map[string]any{"q": "x"}}}
	tool := Tool("call-1", "")
	withImage := Human("")
	withImage.ContentBlocks = []ContentBlock{ImageBlock{URL: "http://x/i.png"}}
	msgs := []Message{
		{Role: RoleHuman, Content: "hello world", Name: "alice"},
		ai,
		tool,
		withImage,
	}

	// Defaults (charsPerToken=4, extra=3, countName=true, tokensPerImage=85):
	//   human: 3 + ceil((11 content + 4 role + 5 name)/4)=5  = 8
	//   ai:    3 + ceil((36 tool calls JSON + 9 role)/4)=12  = 15
	//   tool:  3 + ceil((6 tool_call_id + 4 role)/4)=3       = 6
	//   image: 85 + 3 + ceil(4 role/4)=1                     = 89
	if got := CountTokensApproximately(msgs); got != 118 {
		t.Fatalf("CountTokensApproximately = %d, want 118", got)
	}

	// Custom options: charsPerToken=2, extra=10, countName=true.
	//   human: 10 + ceil(20/2)=10 = 20
	//   ai:    10 + ceil(45/2)=23 = 33
	//   tool:  10 + ceil(10/2)=5  = 15
	//   image: 85 + 10 + ceil(4/2)=2 = 97
	got := CountTokensApproximately(msgs,
		WithCharsPerToken(2),
		WithExtraTokensPerMessage(10),
		WithCountName(true),
	)
	if got != 165 {
		t.Fatalf("CountTokensApproximately with options = %d, want 165", got)
	}
}

// scalingTestMessages builds a three-message conversation whose unscaled
// estimate is 21 tokens (defaults: charsPerToken=4, extra=3, roles counted):
//
//	human "hello world":    3 + ceil((11+4)/4)=4  = 7
//	ai "hi":                3 + ceil((2+9)/4)=3   = 6  (running total 13)
//	human "more text here": 3 + ceil((14+4)/4)=5  = 8  (total 21)
//
// The AI message reports totalTokens and provider "anthropic".
func scalingTestMessages(totalTokens int) []Message {
	ai := AI("hi")
	ai.UsageMetadata = UsageMetadata{TotalTokens: totalTokens}
	ai.ResponseMetadata = map[string]any{"model_provider": "anthropic"}
	return []Message{
		Human("hello world"),
		ai,
		Human("more text here"),
	}
}

// TestCountTokensApproximatelyUsageMetadataScaling mirrors Python's
// count_tokens_approximately(use_usage_metadata_scaling=True): the estimate is
// scaled by last_ai_total_tokens / approx_at_last_ai, clamped to [1.0, 1.25],
// with a single final ceil.
func TestCountTokensApproximatelyUsageMetadataScaling(t *testing.T) {
	// Baseline: scaling disabled (default) → 21.
	if got := CountTokensApproximately(scalingTestMessages(20)); got != 21 {
		t.Fatalf("unscaled count = %d, want 21", got)
	}

	// Scaling on, factor = 20/13 ≈ 1.54 → clamped to 1.25 → ceil(21*1.25) = 27.
	if got := CountTokensApproximately(scalingTestMessages(20), WithUsageMetadataScaling(true)); got != 27 {
		t.Fatalf("scaled count (clamped up) = %d, want 27", got)
	}

	// In-range factor: 15/13 ≈ 1.15 → ceil(21*15/13) = ceil(24.23) = 25.
	if got := CountTokensApproximately(scalingTestMessages(15), WithUsageMetadataScaling(true)); got != 25 {
		t.Fatalf("scaled count (in range) = %d, want 25", got)
	}

	// Lower clamp: 5/13 ≈ 0.38 → clamped to 1.0 → unchanged 21.
	if got := CountTokensApproximately(scalingTestMessages(5), WithUsageMetadataScaling(true)); got != 21 {
		t.Fatalf("scaled count (clamped down) = %d, want 21", got)
	}
}

// TestCountTokensApproximatelyUsageMetadataScalingNotApplied covers the
// conditions under which Python skips scaling.
func TestCountTokensApproximatelyUsageMetadataScalingNotApplied(t *testing.T) {
	scaling := WithUsageMetadataScaling(true)

	// AI message without usage metadata → no scale.
	noUsage := scalingTestMessages(0)
	if got := CountTokensApproximately(noUsage, scaling); got != 21 {
		t.Fatalf("missing usage_metadata: got %d, want 21", got)
	}

	// Inconsistent model_provider across AI messages → no scale.
	mismatch := scalingTestMessages(20)
	other := AI("x")
	other.UsageMetadata = UsageMetadata{TotalTokens: 50}
	other.ResponseMetadata = map[string]any{"model_provider": "openai"}
	mismatch = append(mismatch, other)
	// unscaled: 21 + (3 + ceil((1+9)/4)=3) = 27
	if got := CountTokensApproximately(mismatch, scaling); got != 27 {
		t.Fatalf("provider mismatch: got %d, want 27 (unscaled)", got)
	}

	// No model_provider on any AI message → no scale.
	noProvider := scalingTestMessages(20)
	noProvider[1].ResponseMetadata = nil
	if got := CountTokensApproximately(noProvider, scaling); got != 21 {
		t.Fatalf("missing provider: got %d, want 21", got)
	}

	// Fewer than two messages → no scale (Python requires len(messages) > 1).
	single := scalingTestMessages(20)[1:2]
	if got := CountTokensApproximately(single, scaling); got != 6 {
		t.Fatalf("single message: got %d, want 6", got)
	}
}

// TestTrimMessagesAllowPartialBlocks ports Python's block-pruning stage
// (utils.py:2078-2093): when the boundary message would overflow, partial
// keeps a prefix of its content blocks that fits instead of dropping it
// whole.
func TestTrimMessagesAllowPartialBlocks(t *testing.T) {
	msgs := []Message{
		Human("short"),
		AI("").WithContentBlocks([]ContentBlock{
			TextBlock{Text: strings.Repeat("block one ", 30)},
			TextBlock{Text: strings.Repeat("block two ", 30)},
		}),
	}
	short := CountTokensApproximately([]Message{msgs[0]})
	full := CountTokensApproximately(msgs)
	oneBlock := Clone(msgs[1])
	oneBlock.ContentBlocks = oneBlock.ContentBlocks[:1]
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		// Budgeted to fit the first message plus exactly one block of the
		// boundary message (short=6, one block=81).
		MaxTokens:    short + CountTokensApproximately([]Message{oneBlock}),
		Strategy:     TrimStrategyFirst,
		AllowPartial: true,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 2 {
		t.Fatalf("partial keep = %d messages, want the boundary message kept partially: %+v", len(out), out)
	}
	if len(out[1].ContentBlocks) != 1 {
		t.Fatalf("boundary blocks = %d, want pruned to 1: %+v", len(out[1].ContentBlocks), out[1].ContentBlocks)
	}
	if CountTokensApproximately(out) > full {
		t.Fatalf("partial must not exceed the original")
	}
	// Without AllowPartial the boundary message drops whole.
	whole, _ := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens: short + CountTokensApproximately([]Message{msgs[1]})/2,
		Strategy:  TrimStrategyFirst,
	})
	if len(whole) != 1 {
		t.Fatalf("whole trim = %d messages, want boundary dropped: %+v", len(whole), whole)
	}
}

// TestTrimMessagesAllowPartialTextSplitter ports the splitter stage
// (utils.py:2096-2130): a boundary message with plain text splits by the
// supplied splitter and keeps the largest fitting prefix.
func TestTrimMessagesAllowPartialTextSplitter(t *testing.T) {
	long := strings.Repeat("sentence ", 40)
	msgs := []Message{Human(long)}
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens:    CountTokensApproximately([]Message{Human("sentence sentence sentence")}),
		Strategy:     TrimStrategyFirst,
		AllowPartial: true,
		TextSplitter: func(s string) []string {
			words := strings.Fields(s)
			splits := make([]string, 0, len(words))
			for _, w := range words {
				splits = append(splits, w+" ")
			}
			return splits
		},
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 1 {
		t.Fatalf("out = %d messages, want the split partial: %+v", len(out), out)
	}
	if out[0].Content == "" || out[0].Content == long {
		t.Fatalf("partial content = %q, want a proper split prefix", out[0].Content)
	}
	if CountTokensApproximately(out) > CountTokensApproximately(msgs) {
		t.Fatalf("split partial must not exceed the original")
	}
}

// TestTrimMessagesAllowPartialKeepLastBlocks ports the last-strategy arm of
// the block-pruning stage: the boundary message is the OLDEST kept one and
// partial keeps a SUFFIX of its blocks (utils.py:2078-2093 mirrored for
// strategy="last" — pruning drops leading blocks).
func TestTrimMessagesAllowPartialKeepLastBlocks(t *testing.T) {
	msgs := []Message{
		AI("").WithContentBlocks([]ContentBlock{
			TextBlock{Text: strings.Repeat("block one ", 30)},
			TextBlock{Text: strings.Repeat("block two ", 30)},
		}),
		Human("short"),
	}
	short := CountTokensApproximately([]Message{msgs[1]})
	lastBlockOnly := Clone(msgs[0])
	lastBlockOnly.ContentBlocks = lastBlockOnly.ContentBlocks[1:]
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		// Budgeted to fit the newest message plus exactly the trailing
		// block of the boundary message.
		MaxTokens:    short + CountTokensApproximately([]Message{lastBlockOnly}),
		Strategy:     TrimStrategyLast,
		AllowPartial: true,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 2 {
		t.Fatalf("partial keep-last = %d messages, want the boundary kept partially: %+v", len(out), out)
	}
	if len(out[0].ContentBlocks) != 1 {
		t.Fatalf("boundary blocks = %d, want pruned to the trailing block: %+v",
			len(out[0].ContentBlocks), out[0].ContentBlocks)
	}
	if text, _ := out[0].ContentBlocks[0].(TextBlock); !strings.HasPrefix(text.Text, "block two") {
		t.Fatalf("keep-last must prune leading blocks, kept %q", text.Text)
	}
}

// TestTrimMessagesAllowPartialKeepLastDropsEverything covers the no-fit
// arms: a budget below even the newest message alone leaves nothing, and a
// boundary with no fittable partial form drops whole.
func TestTrimMessagesAllowPartialKeepLastDropsEverything(t *testing.T) {
	msgs := []Message{
		AI("").WithContentBlocks([]ContentBlock{
			TextBlock{Text: strings.Repeat("block one ", 30)},
		}),
		Human(strings.Repeat("way too long ", 40)),
	}
	// Even the newest message alone overflows: nothing survives.
	empty, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens:    1,
		Strategy:     TrimStrategyLast,
		AllowPartial: true,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(empty) != 0 {
		t.Fatalf("budget below every message must trim to nothing: %+v", empty)
	}

	// The boundary's only block never fits and no splitter is supplied, so
	// no partial form exists and the boundary drops whole.
	short := CountTokensApproximately([]Message{msgs[1]})
	dropped, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens:    short,
		Strategy:     TrimStrategyLast,
		AllowPartial: true,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(dropped) != 1 || dropped[0].Role != RoleHuman {
		t.Fatalf("unfittable boundary must drop whole: %+v", dropped)
	}
}

// TestTrimMessagesAllowPartialSplitterFromBlocks covers the splitter's
// text-fallback: the boundary has no plain Content but carries TextBlocks,
// so the split source is the first non-empty block text. A block-only
// boundary with no text at all yields no partial form.
func TestTrimMessagesAllowPartialSplitterFromBlocks(t *testing.T) {
	splitter := func(s string) []string {
		words := strings.Fields(s)
		splits := make([]string, 0, len(words))
		for _, w := range words {
			splits = append(splits, w+" ")
		}
		return splits
	}
	msgs := []Message{
		Human("").WithContentBlocks([]ContentBlock{
			ImageBlock{Base64: "aGk="},
			TextBlock{Text: strings.Repeat("sentence ", 40)},
		}),
	}
	out, err := TrimMessages(msgs, TrimMessagesOptions{
		MaxTokens: CountTokensApproximately([]Message{Human("sentence sentence sentence")}),
		Strategy:  TrimStrategyFirst, AllowPartial: true, TextSplitter: splitter,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(out) != 1 {
		t.Fatalf("out = %d messages, want the split partial: %+v", len(out), out)
	}
	if out[0].Content == "" || !strings.HasPrefix(out[0].Content, "sentence") {
		t.Fatalf("partial content = %q, want a block-text split prefix", out[0].Content)
	}

	// Block-only boundary with no text anywhere: no partial form, dropped.
	imageOnly := []Message{Human("").WithContentBlocks([]ContentBlock{ImageBlock{Base64: "aGk="}})}
	none, err := TrimMessages(imageOnly, TrimMessagesOptions{
		MaxTokens: 1,
		Strategy:  TrimStrategyFirst, AllowPartial: true, TextSplitter: splitter,
	})
	if err != nil {
		t.Fatalf("TrimMessages: %v", err)
	}
	if len(none) != 0 {
		t.Fatalf("textless boundary must yield no partial: %+v", none)
	}
}
