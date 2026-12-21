package outputs

import (
	"maps"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
)

// Generation is a single text generation.
type Generation struct {
	Text           string         `json:"text"`
	GenerationInfo map[string]any `json:"generation_info,omitempty"`
	Type           string         `json:"type"`
}

// NewGeneration creates a Generation with the given text and generation info
// (cloned), setting Type to "Generation" as Python's serialization does.
func NewGeneration(text string, info map[string]any) Generation {
	return Generation{Text: text, GenerationInfo: cloneMap(info), Type: "Generation"}
}

// GenerationChunk can be concatenated with another chunk.
type GenerationChunk = Generation

// MergeGenerationChunks concatenates chunks into a single Generation: texts
// are joined in order and generation info maps are merged recursively,
// mirroring Python's GenerationChunk.__add__ over merge_dicts.
func MergeGenerationChunks(chunks ...Generation) Generation {
	out := NewGeneration("", nil)
	for _, chunk := range chunks {
		out.Text += chunk.Text
		out.GenerationInfo = MergeMaps(out.GenerationInfo, chunk.GenerationInfo)
	}
	out.Type = "Generation"
	return out
}

// ChatGeneration is a generation containing a chat message.
type ChatGeneration struct {
	Generation
	Message messages.Message `json:"message"`
	Type    string           `json:"type"`
}

// NewChatGeneration wraps message as a chat generation; the text projection
// is derived from the message content and Type is "ChatGeneration", matching
// Python's ChatGeneration.
func NewChatGeneration(message messages.Message, info map[string]any) ChatGeneration {
	return ChatGeneration{
		Generation: NewGeneration(messageText(message), info),
		Message:    message,
		Type:       "ChatGeneration",
	}
}

// LLMResult is the batched model output shape used by callbacks and tracers.
type LLMResult struct {
	Generations [][]Generation `json:"generations"`
	LLMOutput   map[string]any `json:"llm_output,omitempty"`
	Run         []RunInfo      `json:"run,omitempty"`
	ModelName   string         `json:"model_name,omitempty"`
}

// ChatResult is the chat-model output shape holding one ChatGeneration per
// input (Python's ChatResult).
type ChatResult struct {
	Generations []ChatGeneration `json:"generations"`
	LLMOutput   map[string]any   `json:"llm_output,omitempty"`
}

// RunInfo identifies the run that produced a result (Python's RunInfo,
// carrying the run_id).
type RunInfo struct {
	RunID string `json:"run_id"`
}

func messageText(message messages.Message) string {
	if message.Content != "" {
		return message.Content
	}
	var text strings.Builder
	for _, block := range message.ContentBlocks {
		switch b := block.(type) {
		case messages.TextBlock:
			text.WriteString(b.Text)
		case messages.NonStandardContentBlock:
			if b.Type == "" || b.Type == "text" {
				if value, ok := b.Value["text"].(string); ok {
					text.WriteString(value)
				}
			}
		}
	}
	return text.String()
}

// MergeMaps clones base and overlays the given maps in order; where both
// sides hold map[string]any values they are merged recursively (Python's
// merge_dicts). The result is nil when it would be empty.
func MergeMaps(base map[string]any, overlays ...map[string]any) map[string]any {
	out := cloneMap(base)
	for _, overlay := range overlays {
		for key, value := range overlay {
			if existing, ok := out[key].(map[string]any); ok {
				if next, ok := value.(map[string]any); ok {
					out[key] = MergeMaps(existing, next)
					continue
				}
			}
			out[key] = value
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func cloneMap(values map[string]any) map[string]any {
	if values == nil {
		return map[string]any{}
	}
	out := make(map[string]any, len(values))
	maps.Copy(out, values)
	return out
}
