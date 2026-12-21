package middleware

import (
	"context"
	"math"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
)

// DefaultToolPlaceholder replaces cleared tool-result content when
// ClearToolUsesEdit.Placeholder is unset (Python's "[cleared]" default,
// langchain/agents/middleware/context_editing.py).
const DefaultToolPlaceholder = "[cleared]"

// TokenCounter estimates the token count of a message list; swap in a
// provider-accurate counter via ContextEditingMiddleware.CountTokens.
type TokenCounter func([]messages.Message) int

// ContextEdit is one strategy for rewriting the message list before the model
// call. Implementations must be pure functions of their input (the
// middleware clones messages before applying edits) and mark everything they
// clear so later passes are idempotent
// (Python langchain/agents/middleware/context_editing.py, ContextEdit).
type ContextEdit interface {
	Apply(messages []messages.Message, countTokens TokenCounter) []messages.Message
}

// ClearToolUsesEdit clears the content of old tool results once the
// conversation exceeds a token trigger, keeping recent results intact
// (Python's ClearToolUsesEdit, context_editing.py). Cleared results get
// Placeholder content and a "context_editing" marker in ResponseMetadata.
// The zero value is not usable; construct via NewClearToolUsesEdit.
type ClearToolUsesEdit struct {
	Trigger         int
	ClearAtLeast    int
	Keep            int
	ClearToolInputs bool
	ExcludeTools    []string
	Placeholder     string
}

// NewClearToolUsesEdit builds the edit with Python's defaults: clear only
// past 100,000 tokens, always keep the 3 most recent tool results, and
// replace content with DefaultToolPlaceholder.
func NewClearToolUsesEdit() ClearToolUsesEdit {
	return ClearToolUsesEdit{
		Trigger:     100000,
		Keep:        3,
		Placeholder: DefaultToolPlaceholder,
	}
}

// Apply clears the placeholder-eligible tool results (all but the Keep most
// recent, minus ExcludeTools), optionally blanking their call arguments on
// the originating AI message when ClearToolInputs is set, and stops early
// once ClearAtLeast tokens have been freed.
func (e ClearToolUsesEdit) Apply(input []messages.Message, countTokens TokenCounter) []messages.Message {
	out := cloneMessages(input)
	if e.Placeholder == "" {
		e.Placeholder = DefaultToolPlaceholder
	}
	if countTokens(out) <= e.Trigger {
		return out
	}

	candidates := []int{}
	for i, msg := range out {
		if msg.Role == messages.RoleTool {
			candidates = append(candidates, i)
		}
	}
	if e.Keep >= len(candidates) {
		return out
	}
	if e.Keep > 0 {
		candidates = candidates[:len(candidates)-e.Keep]
	}

	excluded := map[string]bool{}
	for _, name := range e.ExcludeTools {
		excluded[name] = true
	}
	originalTokens := countTokens(out)

	for _, idx := range candidates {
		toolMessage := out[idx]
		if contextEditingCleared(toolMessage) {
			continue
		}
		aiIdx, call, ok := findOriginatingToolCall(out[:idx], toolMessage.ToolCallID)
		if !ok {
			continue
		}
		toolName := toolMessage.Name
		if toolName == "" {
			toolName = call.Name
		}
		if excluded[toolName] {
			continue
		}

		toolMessage.Content = e.Placeholder
		toolMessage.ResponseMetadata = cloneAnyMap(toolMessage.ResponseMetadata)
		toolMessage.ResponseMetadata["context_editing"] = map[string]any{
			"cleared":  true,
			"strategy": "clear_tool_uses",
		}
		out[idx] = toolMessage

		if e.ClearToolInputs {
			out[aiIdx] = clearToolInput(out[aiIdx], toolMessage.ToolCallID)
		}

		if e.ClearAtLeast > 0 && originalTokens-countTokens(out) >= e.ClearAtLeast {
			break
		}
	}
	return out
}

// ContextEditingMiddleware rewrites the request's message list through its
// ContextEdit strategies before each model call, mirroring Python's
// ContextEditingMiddleware (context_editing.py). Edits run in order; the
// agent state itself is never modified.
type ContextEditingMiddleware struct {
	Edits       []ContextEdit
	CountTokens TokenCounter
	TokenMethod string
}

// NewContextEditingMiddleware builds the middleware over edits, defaulting to
// a single NewClearToolUsesEdit when none are given, with the approximate
// word-based token counter ("approximate" TokenMethod) that Python uses
// without a model.
func NewContextEditingMiddleware(edits ...ContextEdit) *ContextEditingMiddleware {
	if len(edits) == 0 {
		defaultEdit := NewClearToolUsesEdit()
		edits = []ContextEdit{defaultEdit}
	}
	return &ContextEditingMiddleware{
		Edits:       edits,
		CountTokens: ApproximateTokenCount,
		TokenMethod: "approximate",
	}
}

// WrapModelCall applies the middleware's edits to a copy of the request's
// messages before delegating to the handler.
func (m *ContextEditingMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	if len(request.Messages) == 0 {
		return handler(ctx, request)
	}
	counter := m.CountTokens
	if counter == nil {
		counter = ApproximateTokenCount
	}
	edited := cloneMessages(request.Messages)
	for _, edit := range m.Edits {
		edited = edit.Apply(edited, counter)
	}
	next, err := request.Override(WithMessages(edited))
	if err != nil {
		return ModelResponse{}, err
	}
	return handler(ctx, next)
}

// ApproximateTokenCount estimates tokens as the number of whitespace-separated
// words across message text, content blocks, and tool calls, mirroring
// Python's count_tokens_approximately default (chars_per_token None ->
// word count). It is the default TokenCounter for context editing.
func ApproximateTokenCount(msgs []messages.Message) int {
	total := 0
	for _, msg := range msgs {
		total += approximateTextTokens(msg.Content)
		for _, block := range msg.ContentBlocks {
			for _, value := range messages.BlockToMap(block) {
				if text, ok := value.(string); ok {
					total += approximateTextTokens(text)
				}
			}
		}
		for _, call := range msg.ToolCalls {
			total += approximateTextTokens(call.Name)
			for _, value := range call.Args {
				if text, ok := value.(string); ok {
					total += approximateTextTokens(text)
				}
			}
		}
	}
	return total
}

func approximateTextTokens(text string) int {
	if text == "" {
		return 0
	}
	fields := strings.Fields(text)
	if len(fields) == 0 {
		return 1
	}
	return len(fields)
}

// ApproximateTokenCountCharsPerToken mirrors Python's
// `count_tokens_approximately(chars_per_token=...)` — it counts characters
// across message text / content blocks / tool calls and divides by
// charsPerToken (rounded up). Used by SummarizationMiddleware for anthropic
// (3.3 chars/token) per Python's _get_approximate_token_counter
// (summarization.py:208-216).
func ApproximateTokenCountCharsPerToken(msgs []messages.Message, charsPerToken float64) int {
	if charsPerToken <= 0 {
		charsPerToken = 4
	}
	total := 0
	for _, msg := range msgs {
		total += len(msg.Content)
		for _, block := range msg.ContentBlocks {
			for _, value := range messages.BlockToMap(block) {
				if text, ok := value.(string); ok {
					total += len(text)
				}
			}
		}
		for _, call := range msg.ToolCalls {
			total += len(call.Name)
			for _, value := range call.Args {
				if text, ok := value.(string); ok {
					total += len(text)
				}
			}
		}
	}
	if total == 0 {
		return 0
	}
	return int(math.Ceil(float64(total) / charsPerToken))
}

func contextEditingCleared(message messages.Message) bool {
	raw, ok := message.ResponseMetadata["context_editing"].(map[string]any)
	if !ok {
		return false
	}
	cleared, _ := raw["cleared"].(bool)
	return cleared
}

func findOriginatingToolCall(msgs []messages.Message, toolCallID string) (int, messages.ToolCall, bool) {
	for i, msg := range slices.Backward(msgs) {
		if msg.Role != messages.RoleAI {
			continue
		}
		for _, call := range msg.ToolCalls {
			if call.ID == toolCallID {
				return i, call, true
			}
		}
		return -1, messages.ToolCall{}, false
	}
	return -1, messages.ToolCall{}, false
}

func clearToolInput(message messages.Message, toolCallID string) messages.Message {
	message.ToolCalls = append([]messages.ToolCall(nil), message.ToolCalls...)
	cleared := false
	for i, call := range message.ToolCalls {
		if call.ID == toolCallID {
			message.ToolCalls[i].Args = map[string]any{}
			cleared = true
		}
	}
	if cleared {
		message.ResponseMetadata = cloneAnyMap(message.ResponseMetadata)
		entry, _ := message.ResponseMetadata["context_editing"].(map[string]any)
		entry = cloneAnyMap(entry)
		entry["cleared_tool_inputs"] = appendClearedID(entry["cleared_tool_inputs"], toolCallID)
		message.ResponseMetadata["context_editing"] = entry
	}
	return message
}

func appendClearedID(existing any, id string) []string {
	seen := map[string]bool{}
	out := []string{}
	if values, ok := existing.([]string); ok {
		for _, value := range values {
			if !seen[value] {
				seen[value] = true
				out = append(out, value)
			}
		}
	}
	if !seen[id] {
		out = append(out, id)
	}
	return out
}
