package agents

import (
	"regexp"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
)

var fallbackModelsWithStructuredOutput = []*regexp.Regexp{
	regexp.MustCompile(`(^|[/:.])gpt-4\.1($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-4o($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.1($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.2(-\d{4}-\d{2}-\d{2})?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.2-(chat|codex)($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.3($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.4(-\d{4}-\d{2}-\d{2})?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.4-(mini|nano)($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-5\.5($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])gpt-6-(astra|luna|sol)($|[-/:])`),
	regexp.MustCompile(`(^|[/:.])claude-(fable|mythos)-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])claude-haiku-4-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])claude-opus-4-(5|6|7|8)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])claude-sonnet-4-(5|6)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])`),
	regexp.MustCompile(`(^|[/:.])grok-4($|[-.:/])`),
	regexp.MustCompile(`(^|[/:.])grok-build($|[-/:])`),
}

// ModelInfo carries the model identity/profile metadata CreateAgent needs to
// decide structured-output handling when the model itself is not a
// language.ChatModel (whose Capabilities already answer the question). Any of
// ModelName/Model/ModelID may hold the model name; Profile is the model
// profile map with the optional "structured_output" flag.
type ModelInfo struct {
	ModelName string
	Model     string
	ModelID   string
	Profile   map[string]any
}

// FetchLastAIAndToolMessages returns the last AI message in batch and the
// tool messages that follow it, mirroring Python's _fetch_last_ai_and_tool_messages
// (factory.py). It returns (nil, nil) when batch contains no AI message.
func FetchLastAIAndToolMessages(batch []messages.Message) (*messages.Message, []messages.Message) {
	for i, aiMessage := range slices.Backward(batch) {
		if aiMessage.Role != messages.RoleAI {
			continue
		}

		toolMessages := make([]messages.Message, 0)
		for _, message := range batch[i+1:] {
			if message.Role == messages.RoleTool {
				toolMessages = append(toolMessages, message)
			}
		}

		return &aiMessage, toolMessages
	}

	return nil, nil
}

// SupportsProviderStrategy reports whether model supports provider-native
// structured output, mirroring Python's _supports_provider_strategy
// (factory.py). model may be a model-name string or a ModelInfo/*ModelInfo:
// with a profile the decision uses the "structured_output" profile flag
// (disallowed for pre-3-series Gemini when tools are bound); with a bare
// string it falls back to a curated allowlist of known model families.
func SupportsProviderStrategy(model any, tools []any) bool {
	modelName := ""

	switch typed := model.(type) {
	case string:
		modelName = typed
	case ModelInfo:
		modelName = firstNonEmpty(typed.ModelName, typed.Model, typed.ModelID)
		if profileSupportsStructuredOutput(typed.Profile) && !blocksStructuredOutputWithTools(modelName, tools) {
			return true
		}
	case *ModelInfo:
		if typed == nil {
			return false
		}
		modelName = firstNonEmpty(typed.ModelName, typed.Model, typed.ModelID)
		if profileSupportsStructuredOutput(typed.Profile) && !blocksStructuredOutputWithTools(modelName, tools) {
			return true
		}
	}

	if modelName == "" {
		return false
	}

	modelLower := strings.ToLower(modelName)
	for _, pattern := range fallbackModelsWithStructuredOutput {
		if pattern.MatchString(modelLower) {
			return true
		}
	}
	return false
}

func profileSupportsStructuredOutput(profile map[string]any) bool {
	value, ok := profile["structured_output"]
	if !ok {
		return false
	}
	supported, ok := value.(bool)
	return ok && supported
}

func blocksStructuredOutputWithTools(modelName string, tools []any) bool {
	if len(tools) == 0 {
		return false
	}
	modelLower := strings.ToLower(modelName)
	return strings.Contains(modelLower, "gemini") && !strings.Contains(modelLower, "gemini-3")
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if value != "" {
			return value
		}
	}
	return ""
}
