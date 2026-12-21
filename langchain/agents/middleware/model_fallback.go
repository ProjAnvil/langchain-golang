package middleware

import (
	"context"
	"errors"
	"reflect"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langchain/chatmodels"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// ModelFallbackMiddleware retries a failed model call on a sequence of
// fallback models, mirroring Python's `ModelFallbackMiddleware`.
type ModelFallbackMiddleware struct {
	Models []any
	// FallbackOn selects which errors trigger a fallback (Python's
	// fallback_on keyword, PR #42349): a FallbackOnErrorTypes list or a
	// FallbackOnPredicate. It applies to the primary AND every fallback
	// attempt. nil — the default — matches every error (Python's
	// (Exception,) default). Non-matching errors propagate unchanged from any
	// model; the graph's control-flow errors (Python's GraphBubbleUp family)
	// always propagate without consulting the filter.
	FallbackOn FallbackOn
}

// FallbackOn mirrors Python's `FallbackOn` union (PR #42349):
// `tuple[type[Exception], ...] | Callable[[Exception], bool]`. Values are the
// package-provided FallbackOnErrorTypes and FallbackOnPredicate
// implementations; the zero value (nil FallbackOn field) matches everything.
type FallbackOn interface {
	shouldFallback(err error) bool
}

// FallbackOnErrorTypes is the exception-tuple arm of Python's FallbackOn: a
// list of Go error types matched against the error chain with errors.As
// semantics (Go's analogue of isinstance(exc, tuple) over exception types —
// it follows wrapped errors the way isinstance follows subclassing). Build it
// with reflect.TypeFor, e.g.
// FallbackOnErrorTypes{reflect.TypeFor[*MyTimeoutError]()}.
type FallbackOnErrorTypes []reflect.Type

func (types FallbackOnErrorTypes) shouldFallback(err error) bool {
	for _, typ := range types {
		if errorTypeMatches(err, typ) {
			return true
		}
	}
	return false
}

// errorTypeMatches reports whether err's chain contains an error assignable
// to typ, via errors.As with a reflect-built target. A pointer-receiver
// error type (T whose Error method takes *T) needs an **T target because
// errors.As requires the pointed-to type itself to implement error or be an
// interface; shapes errors.As cannot represent simply never match instead of
// panicking.
func errorTypeMatches(err error, typ reflect.Type) bool {
	if typ == nil || err == nil {
		return false
	}
	errorInterface := reflect.TypeFor[error]()
	targetType := typ
	switch {
	case typ.Kind() == reflect.Interface:
		if !typ.Implements(errorInterface) {
			return false
		}
	case !typ.Implements(errorInterface) && reflect.PointerTo(typ).Implements(errorInterface):
		// Pointer-receiver error type: target the pointer.
		targetType = reflect.PointerTo(typ)
	case !typ.Implements(errorInterface):
		// Neither T nor *T implements error: cannot appear in an error chain.
		return false
	}
	return errors.As(err, reflect.New(targetType).Interface())
}

// FallbackOnPredicate is the callable arm of Python's FallbackOn:
// `Callable[[Exception], bool]` — return true to try the next model.
type FallbackOnPredicate func(error) bool

func (p FallbackOnPredicate) shouldFallback(err error) bool {
	return p(err)
}

// shouldFallbackOn consults the configured filter, matching Python's
// should_fallback_on (PR #42349): a nil/zero filter (Python's (Exception,)
// default) matches every error.
func shouldFallbackOn(err error, fallbackOn FallbackOn) bool {
	if fallbackOn == nil {
		return true
	}
	return fallbackOn.shouldFallback(err)
}

// isControlFlowError reports whether err is one of the graph's control-flow
// error types (Python's `GraphBubbleUp` family): GraphInterrupt and
// GraphDrainedError. These always propagate without consulting the filter,
// mirroring the bare `except GraphBubbleUp: raise` arms in Python's
// wrap_model_call / awrap_model_call.
func isControlFlowError(err error) bool {
	var interrupted *types.GraphInterrupt
	if errors.As(err, &interrupted) {
		return true
	}
	var drained *types.GraphDrainedError
	return errors.As(err, &drained)
}

// NewModelFallbackMiddleware builds the middleware with firstModel as the
// primary and additionalModels as the ordered fallbacks. Models may be
// ChatModel values or "provider:model" strings (resolved on first use via
// chatmodels.ParseModelString/Resolve, Python's init_chat_model). The
// FallbackOn filter defaults to matching every error.
func NewModelFallbackMiddleware(firstModel any, additionalModels ...any) *ModelFallbackMiddleware {
	models := make([]any, 0, 1+len(additionalModels))
	models = append(models, firstModel)
	models = append(models, additionalModels...)
	return &ModelFallbackMiddleware{Models: models}
}

// WrapModelCall tries the primary model, then each fallback in order when an
// error matches FallbackOn, sanitizing provider-specific cache settings the
// current model cannot accept; the last error is returned when every model
// fails.
func (m *ModelFallbackMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	// Try primary model first. Control-flow errors re-raise untouched;
	// non-matching errors (per FallbackOn, PR #42349) propagate unchanged.
	response, err := handler(ctx, request)
	if err == nil || isControlFlowError(err) || !shouldFallbackOn(err, m.FallbackOn) {
		return response, err
	}
	lastErr := err
	for _, fallbackModel := range m.Models {
		model := fallbackModel
		if spec, ok := fallbackModel.(string); ok {
			// Resolve `provider:model` string specs (Python's `init_chat_model`).
			// A string that is not in `provider:model` form is passed through
			// unchanged, preserving the pre-existing passthrough behavior for
			// opaque model markers.
			if parsed, parseErr := chatmodels.ParseModelString(spec); parseErr == nil {
				resolved, resolveErr := chatmodels.Resolve(parsed)
				if resolveErr != nil {
					return ModelResponse{}, resolveErr
				}
				model = resolved
			}
		}

		// Sanitize provider-specific cache settings only when the fallback
		// model cannot accept them (Python's `_sanitize_request_for_fallback`):
		// Anthropic cache_control markers strip unless the fallback speaks an
		// Anthropic-compatible API, and prompt_cache_key strips unless the
		// fallback accepts the shared parameter (PR #42349 carried the key;
		// #42415 introduced it).
		req := request
		if !supportsAnthropicCacheControl(model) {
			req = sanitizeRequestForFallback(req)
		}
		if !supportsPromptCacheKey(model) {
			req = withoutPromptCacheKey(req)
		}

		next, overrideErr := req.Override(WithModel(model))
		if overrideErr != nil {
			return ModelResponse{}, overrideErr
		}
		response, err = handler(ctx, next)
		if err == nil || isControlFlowError(err) || !shouldFallbackOn(err, m.FallbackOn) {
			return response, err
		}
		lastErr = err
	}
	// If all models fail with matching errors, the last error is returned.
	return ModelResponse{}, lastErr
}

// anthropicLLMTypes mirrors Python master's _ANTHROPIC_LLM_TYPES
// (model_fallback.py): the `_llm_type` values that indicate a model speaks an
// Anthropic-compatible API and therefore accepts `cache_control` markers.
// The Go kind mapping: "anthropic-chat" is partners/anthropic's ChatModel
// (its LLMType). "anthropic-bedrock-chat" (langchain-aws
// ChatAnthropicBedrock) and "anthropic-chat-vertexai" (langchain-google
// ChatAnthropicVertex) have no Go port yet but are listed so a Go model
// reporting those kinds — or the upstream spellings through a custom
// LLMTypeProvider — keeps its markers, matching Python master's set exactly
// (the previous prefix check admitted kinds like "anthropic-chat-*" that
// Python master would strip).
var anthropicLLMTypes = map[string]bool{
	"anthropic-chat":          true,
	"anthropic-bedrock-chat":  true,
	"anthropic-chat-vertexai": true,
}

// supportsAnthropicCacheControl reports whether model accepts Anthropic
// `cache_control` markers, decided by provider (`LLMType`) rather than model
// name, mirroring Python's `_supports_anthropic_cache_control` which checks
// `_llm_type` against the Anthropic set.
func supportsAnthropicCacheControl(model any) bool {
	if lt, ok := model.(LLMTypeProvider); ok {
		return anthropicLLMTypes[lt.LLMType()]
	}
	return false
}

// promptCacheKeyLLMTypes mirrors Python master's `_supports_prompt_cache_key`
// (model_fallback.py:332-338, #42415/#42349): the `_llm_type` values that
// accept the shared `prompt_cache_key` parameter. The Go kind mapping:
// "openai-chat" is partners/openai's ChatModel and "azure-openai-chat" is its
// AzureChatModel. "fireworks-chat" (langchain_fireworks.ChatFireworks) has no
// Go port yet but is listed to match Python master's set.
var promptCacheKeyLLMTypes = map[string]bool{
	"openai-chat":       true,
	"azure-openai-chat": true,
	"fireworks-chat":    true,
}

// supportsPromptCacheKey reports whether model accepts the shared
// `prompt_cache_key` parameter (Python's `_supports_prompt_cache_key`).
func supportsPromptCacheKey(model any) bool {
	if lt, ok := model.(LLMTypeProvider); ok {
		return promptCacheKeyLLMTypes[lt.LLMType()]
	}
	return false
}

// sanitizeRequestForFallback returns a copy of request with Anthropic
// `cache_control` markers removed from model settings and message content
// blocks, mirroring Python's `_sanitize_request_for_fallback`. The input is
// not mutated. (Python master also strips the Fireworks session-affinity
// header from model_settings extra_headers; the Go port has no Fireworks
// provider, so that arm has no analog here.)
func sanitizeRequestForFallback(request ModelRequest) ModelRequest {
	out := request
	out.ModelSettings = stripCacheControlFromSettings(request.ModelSettings)
	if request.SystemMessage != nil {
		sys := *request.SystemMessage
		sys.ContentBlocks = sanitizeContentBlocks(request.SystemMessage.ContentBlocks)
		out.SystemMessage = &sys
	}
	out.Messages = make([]messages.Message, len(request.Messages))
	for i, msg := range request.Messages {
		msg.ContentBlocks = sanitizeContentBlocks(msg.ContentBlocks)
		out.Messages[i] = msg
	}
	return out
}

// withoutPromptCacheKey returns a copy of request with `prompt_cache_key`
// removed from model settings when present (Python master's
// `_sanitize_request_for_fallback` prompt_cache_key arm, model_fallback.py:134-
// 137), so a default injected by OpenAIPromptCachingMiddleware (#42415) never
// leaks to a fallback model that cannot accept it. The input is not mutated;
// settings are returned unchanged (same reference) when nothing to strip.
func withoutPromptCacheKey(request ModelRequest) ModelRequest {
	if _, present := request.ModelSettings["prompt_cache_key"]; !present {
		return request
	}
	out := request
	settings := make(map[string]any, len(request.ModelSettings))
	for key, value := range request.ModelSettings {
		if key != "prompt_cache_key" {
			settings[key] = value
		}
	}
	out.ModelSettings = settings
	return out
}

func stripCacheControlFromSettings(settings map[string]any) map[string]any {
	if _, ok := settings["cache_control"]; !ok {
		return settings
	}
	out := make(map[string]any, len(settings))
	for k, v := range settings {
		if k != "cache_control" {
			out[k] = v
		}
	}
	return out
}

func sanitizeContentBlocks(blocks []messages.ContentBlock) []messages.ContentBlock {
	if len(blocks) == 0 {
		return blocks
	}
	out := make([]messages.ContentBlock, 0, len(blocks))
	for _, block := range blocks {
		out = append(out, sanitizeContentBlock(block))
	}
	return out
}

func sanitizeContentBlock(block messages.ContentBlock) messages.ContentBlock {
	m := messages.BlockToMap(block)
	if !stripCacheControl(m) {
		return block
	}
	return messages.ParseContentBlock(m)
}

// stripCacheControl removes a `cache_control` key from a content-block map,
// both at the top level and nested under `metadata`/`extras`, reporting
// whether anything changed.
func stripCacheControl(m map[string]any) bool {
	changed := false
	if _, ok := m["cache_control"]; ok {
		delete(m, "cache_control")
		changed = true
	}
	for _, key := range []string{"metadata", "extras"} {
		if nested, ok := m[key].(map[string]any); ok {
			if _, ok := nested["cache_control"]; ok {
				delete(nested, "cache_control")
				changed = true
			}
		}
	}
	return changed
}
