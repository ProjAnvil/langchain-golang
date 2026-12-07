package openai

import (
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
)

// TestPassthroughResponsesPartRewrites covers the native-block rewrite table
// (Python's _convert_chat_completions_blocks_to_responses): text becomes
// input_text, image_url becomes input_image with the URL unwrapped, and any
// other provider block passes through untouched.
func TestPassthroughResponsesPartRewrites(t *testing.T) {
	text := passthroughResponsesPart(messages.NonStandardContentBlock{Type: "text", Value: map[string]any{"text": "hi"}})
	if part, ok := text.(inputContentPart); !ok || part.Type != "input_text" || part.Text != "hi" {
		t.Fatalf("text rewrite: %#v", text)
	}
	image := passthroughResponsesPart(messages.NonStandardContentBlock{Type: "image_url", Value: map[string]any{
		"image_url": map[string]any{"url": "https://x/a.png", "detail": "high"},
	}})
	if part, ok := image.(inputContentPart); !ok || part.Type != "input_image" || part.ImageURL != "https://x/a.png" || part.Detail != "high" {
		t.Fatalf("image rewrite: %#v", image)
	}
	other := passthroughResponsesPart(messages.NonStandardContentBlock{Type: "custom_thing", Value: map[string]any{"k": 1}})
	if m, ok := other.(map[string]any); !ok || m["type"] != "custom_thing" {
		t.Fatalf("passthrough: %#v", other)
	}
}
