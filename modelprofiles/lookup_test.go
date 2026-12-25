package modelprofiles

import (
	"slices"
	"testing"
)

// Expected mid_conversation coverage, mirrored from the upstream partner
// augmentation data that declares it (langchain-anthropic 1.7.6 and
// langchain-openai 1.7.1, Python #41180). The flags come solely from
// profile_augmentations.toml — models.dev does not carry them — so the carrier
// sets below must match the augmentation files exactly.
var (
	wantAnthropicSystemMessages = []string{
		"claude-fable-5",
		"claude-fable-5-1",
		"claude-fable-5-2",
		"claude-haiku-5-5",
		"claude-mythos-5",
		"claude-mythos-5-1",
		"claude-mythos-5-2",
		"claude-opus-4-8",
		"claude-opus-5",
		"claude-opus-5-5",
		"claude-opus-5-6",
		"claude-sonnet-5",
		"claude-sonnet-5-5",
		"claude-sonnet-5-6",
	}
	wantAnthropicToolsTrue = []string{
		"claude-fable-5",
		"claude-fable-5-1",
		"claude-fable-5-2",
		"claude-haiku-5-5",
		"claude-mythos-5",
		"claude-mythos-5-1",
		"claude-mythos-5-2",
		"claude-opus-4-8",
		"claude-opus-5",
		"claude-opus-5-5",
		"claude-opus-5-6",
		"claude-sonnet-5-5",
		"claude-sonnet-5-6",
	}
	wantOpenAIMidConversation = []string{
		"gpt-4.1",
		"gpt-4.1-mini",
		"gpt-5.1",
		"gpt-5.2",
		"gpt-5.2-pro",
		"gpt-5.3-codex",
		"gpt-5.4",
		"gpt-5.4-mini",
		"gpt-5.4-nano",
		"gpt-5.4-pro",
		"gpt-5.5",
		"gpt-5.5-pro",
		"gpt-5.6",
		"gpt-5.6-luna",
		"gpt-5.6-sol",
		"gpt-5.6-terra",
		"gpt-6-astra",
		"gpt-6-luna",
		"gpt-6-sol",
		"gpt-6.1-sol",
		"gpt-6.2-astra",
		"gpt-6.2-sol",
	}
)

// carriers returns the sorted model IDs in provider's registry whose profile
// carries key explicitly set to the given boolean value. Absent keys are not
// carriers, so value=false means "present and false".
func carriers(t *testing.T, provider, key string, value bool) []string {
	t.Helper()
	reg, ok := materialized()[provider]
	if !ok {
		t.Fatalf("provider %q missing from materialized profiles", provider)
	}
	var ids []string
	for modelID, profile := range reg {
		if raw, present := profile[key]; present {
			if b, isBool := raw.(bool); isBool && b == value {
				ids = append(ids, modelID)
			}
		}
	}
	slices.Sort(ids)
	return ids
}

// carries reports whether the profile of provider/model carries key at all.
func carries(t *testing.T, provider, model, key string) bool {
	t.Helper()
	profile, ok := Lookup(provider, model)
	if !ok {
		t.Fatalf("Lookup(%q, %q) missed", provider, model)
	}
	_, present := profile[key]
	return present
}

func TestLookupAnthropicMidConversationFlags(t *testing.T) {
	profile, ok := Lookup("anthropic", "claude-opus-4-8")
	if !ok {
		t.Fatal("Lookup(claude-opus-4-8) missed, want hit")
	}
	if !profile.Supports(FieldMidConversationSystemMessages) {
		t.Errorf("claude-opus-4-8: mid_conversation_system_messages = %v, want true",
			profile[FieldMidConversationSystemMessages])
	}
	if !profile.Supports(FieldMidConversationTools) {
		t.Errorf("claude-opus-4-8: mid_conversation_tools = %v, want true",
			profile[FieldMidConversationTools])
	}
}

func TestLookupOpenAIMidConversationFlags(t *testing.T) {
	// gpt-5 was retired from models.dev (#42467-era refreshes); gpt-6.2-astra
	// is the current carrier exercising the same flags.
	profile, ok := Lookup("openai", "gpt-6.2-astra")
	if !ok {
		t.Fatal("Lookup(gpt-6.2-astra) missed, want hit")
	}
	if !profile.Supports(FieldMidConversationSystemMessages) {
		t.Errorf("gpt-6.2-astra: mid_conversation_system_messages = %v, want true",
			profile[FieldMidConversationSystemMessages])
	}
	if !profile.Supports(FieldMidConversationTools) {
		t.Errorf("gpt-6.2-astra: mid_conversation_tools = %v, want true",
			profile[FieldMidConversationTools])
	}
}

func TestLookupMidConversationToolsFalseForClaudeSonnet5(t *testing.T) {
	// Upstream declares sonnet-5 as system-messages-capable but NOT
	// mid-conversation-tools-capable: the key must be present and false, not
	// absent.
	profile, ok := Lookup("anthropic", "claude-sonnet-5")
	if !ok {
		t.Fatal("Lookup(claude-sonnet-5) missed, want hit")
	}
	if !profile.Supports(FieldMidConversationSystemMessages) {
		t.Errorf("claude-sonnet-5: mid_conversation_system_messages = %v, want true",
			profile[FieldMidConversationSystemMessages])
	}
	if got, present := profile[FieldMidConversationTools]; !present {
		t.Error("claude-sonnet-5: mid_conversation_tools absent, want present-and-false")
	} else if got != false {
		t.Errorf("claude-sonnet-5: mid_conversation_tools = %v, want false", got)
	}
	if profile.Supports(FieldMidConversationTools) {
		t.Error("claude-sonnet-5: Supports(mid_conversation_tools) = true, want false")
	}
}

func TestLookupOlderModelsDoNotCarryMidConversationKeys(t *testing.T) {
	for _, tc := range []struct{ provider, model string }{
		{"anthropic", "claude-opus-4-5"},
		{"anthropic", "claude-opus-4-5"},
		{"openai", "gpt-4o"},
	} {
		if _, ok := Lookup(tc.provider, tc.model); !ok {
			t.Errorf("Lookup(%q, %q) missed, want hit", tc.provider, tc.model)
			continue
		}
		for _, key := range []string{FieldMidConversationSystemMessages, FieldMidConversationTools} {
			if carries(t, tc.provider, tc.model, key) {
				t.Errorf("%s/%s: %s present, want absent (upstream does not declare it)",
					tc.provider, tc.model, key)
			}
		}
	}
}

func TestLookupAnthropicCoverageMirrorsUpstream(t *testing.T) {
	if got := carriers(t, "anthropic", FieldMidConversationSystemMessages, true); !slices.Equal(got, wantAnthropicSystemMessages) {
		t.Errorf("anthropic mid_conversation_system_messages=true carriers = %v, want %v",
			got, wantAnthropicSystemMessages)
	}
	if got := carriers(t, "anthropic", FieldMidConversationTools, true); !slices.Equal(got, wantAnthropicToolsTrue) {
		t.Errorf("anthropic mid_conversation_tools=true carriers = %v, want %v",
			got, wantAnthropicToolsTrue)
	}
	if got := carriers(t, "anthropic", FieldMidConversationTools, false); !slices.Equal(got, []string{"claude-sonnet-5"}) {
		t.Errorf("anthropic mid_conversation_tools=false carriers = %v, want [claude-sonnet-5]", got)
	}
}

func TestLookupOpenAICoverageMirrorsUpstream(t *testing.T) {
	if got := carriers(t, "openai", FieldMidConversationSystemMessages, true); !slices.Equal(got, wantOpenAIMidConversation) {
		t.Errorf("openai mid_conversation_system_messages=true carriers = %v, want %v",
			got, wantOpenAIMidConversation)
	}
	if got := carriers(t, "openai", FieldMidConversationTools, true); !slices.Equal(got, wantOpenAIMidConversation) {
		t.Errorf("openai mid_conversation_tools=true carriers = %v, want %v",
			got, wantOpenAIMidConversation)
	}
}

func TestLookupMidConversationToolsImpliesSystemMessages(t *testing.T) {
	// Python documents mid_conversation_tools as implying
	// mid_conversation_system_messages; enforce it across every provider.
	for provider, reg := range materialized() {
		for modelID, profile := range reg {
			if profile.Supports(FieldMidConversationTools) && !profile.Supports(FieldMidConversationSystemMessages) {
				t.Errorf("%s/%s: mid_conversation_tools=true but mid_conversation_system_messages is not true",
					provider, modelID)
			}
		}
	}
}

func TestLookupMiss(t *testing.T) {
	if profile, ok := Lookup("anthropic", "claude-does-not-exist"); ok {
		t.Errorf("Lookup(unknown model) = (%v, true), want miss", profile)
	}
	if profile, ok := Lookup("not-a-provider", "gpt-5"); ok {
		t.Errorf("Lookup(unknown provider) = (%v, true), want miss", profile)
	}
	if profile, ok := Lookup("", ""); ok {
		t.Errorf("Lookup(empty args) = (%v, true), want miss", profile)
	}
}

// wantAnthropicReasoningEffort is the expected set of anthropic models whose
// profile declares reasoning-effort keys, mirrored from the upstream partner
// augmentation data (langchain-anthropic data/_profiles.py at Python 1.9.1,
// #42476-era bundle). Fifteen models: everything from Opus 4.5 up plus Sonnet
// 4.6+ and Haiku 5.5 (whose levels now come from models.dev without a
// documented default).
var wantAnthropicReasoningEffort = []string{
	"claude-fable-5",
	"claude-fable-5-1",
	"claude-fable-5-2",
	"claude-haiku-5-5",
	"claude-mythos-5-2",
	"claude-opus-4-5",
	"claude-opus-4-5-20251101",
	"claude-opus-4-6",
	"claude-opus-4-7",
	"claude-opus-4-8",
	"claude-opus-5",
	"claude-opus-5-5",
	"claude-opus-5-6",
	"claude-sonnet-4-6",
	"claude-sonnet-5",
	"claude-sonnet-5-5",
	"claude-sonnet-5-6",
}

func TestLookupAnthropicReasoningEffortCoverage(t *testing.T) {
	reg, ok := materialized()["anthropic"]
	if !ok {
		t.Fatal("anthropic provider missing from materialized profiles")
	}
	var carriers []string
	defaults := map[string]string{}
	for modelID, profile := range reg {
		if levels := profile.ReasoningEffortLevels(); levels != nil {
			carriers = append(carriers, modelID)
		}
		if def, ok := profile.ReasoningEffortDefault(); ok {
			defaults[modelID] = def
		}
	}
	slices.Sort(carriers)
	if !slices.Equal(carriers, wantAnthropicReasoningEffort) {
		t.Errorf("anthropic reasoning_effort_levels carriers = %v, want %v",
			carriers, wantAnthropicReasoningEffort)
	}
	// Every carrier except Haiku 5.5 documents a default; Opus 5.5, Opus 5.6
	// and Sonnet 5.6 are the models whose documented default is "medium"
	// rather than "high" (Opus 5.5 note in chat_models.py:1540-1544); the rest
	// default to "high". Haiku 5.5 gained levels from models.dev (#42476)
	// without a documented default.
	if len(defaults) != len(wantAnthropicReasoningEffort)-1 {
		t.Errorf("reasoning_effort_default carriers = %d, want %d",
			len(defaults), len(wantAnthropicReasoningEffort)-1)
	}
	if _, ok := defaults["claude-haiku-5-5"]; ok {
		t.Error("claude-haiku-5-5 reasoning_effort_default present, want absent")
	}
	mediumDefault := map[string]bool{
		"claude-opus-5-5":   true,
		"claude-opus-5-6":   true,
		"claude-sonnet-5-6": true,
	}
	for _, modelID := range wantAnthropicReasoningEffort {
		if modelID == "claude-haiku-5-5" {
			continue
		}
		want := "high"
		if mediumDefault[modelID] {
			want = "medium"
		}
		if defaults[modelID] != want {
			t.Errorf("%s reasoning_effort_default = %q, want %q", modelID, defaults[modelID], want)
		}
	}
}

func TestLookupAnthropicReasoningEffortLevels(t *testing.T) {
	profile, ok := Lookup("anthropic", "claude-opus-4-7")
	if !ok {
		t.Fatal("Lookup(claude-opus-4-7) missed, want hit")
	}
	want := []string{"low", "medium", "high", "xhigh", "max"}
	if got := profile.ReasoningEffortLevels(); !slices.Equal(got, want) {
		t.Errorf("claude-opus-4-7 reasoning_effort_levels = %v, want %v", got, want)
	}

	// Opus 4.5/4.6 advertise effort but not the xhigh level, so they must not
	// get the adaptive-thinking default (Python regression test
	// test_reasoning_effort_older_model_does_not_default_thinking).
	older, ok := Lookup("anthropic", "claude-opus-4-5-20251101")
	if !ok {
		t.Fatal("Lookup(claude-opus-4-5-20251101) missed, want hit")
	}
	if got := older.ReasoningEffortLevels(); slices.Contains(got, "xhigh") {
		t.Errorf("claude-opus-4-5-20251101 reasoning_effort_levels = %v, want no xhigh", got)
	}
}

func TestLookupOlderModelsDoNotCarryReasoningEffortKeys(t *testing.T) {
	// claude-haiku-5-5 gained levels from models.dev (#42476); the models
	// without any reasoning-effort surface are Haiku 4.5 and Mythos 5/5.1.
	for _, model := range []string{"claude-haiku-4-5", "claude-mythos-5", "claude-mythos-5-1"} {
		profile, ok := Lookup("anthropic", model)
		if !ok {
			t.Errorf("Lookup(%q) missed, want hit", model)
			continue
		}
		if got := profile.ReasoningEffortLevels(); got != nil {
			t.Errorf("%s: reasoning_effort_levels = %v, want nil", model, got)
		}
		if _, ok := profile.ReasoningEffortDefault(); ok {
			t.Errorf("%s: reasoning_effort_default present, want absent", model)
		}
	}
}
