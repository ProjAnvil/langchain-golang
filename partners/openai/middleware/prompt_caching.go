package middleware

// Opportunistic cache affinity for OpenAI-format requests. Port of
// langchain_openai.middleware.prompt_caching (PR #42415,
// libs/partners/openai/langchain_openai/middleware/prompt_caching.py).

import (
	"context"
	"fmt"
	"strings"

	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/partners/openai"
)

// PromptCacheKeyFunc is the cache-key callback (Python's
// `Callable[[ModelRequest], str | None]`): return the stable, non-sensitive
// key for the selected request, or ok=false to leave the request unchanged.
type PromptCacheKeyFunc func(request middleware.ModelRequest) (string, bool)

// OpenAIPromptCachingMiddleware supplies a default prompt_cache_key to OpenAI
// and LangSmith Gateway model calls (PR #42415). OpenAI uses the key for
// cache routing; LangSmith Gateway uses its presence to opt Anthropic models
// in to automatic caching. Explicit request or model keys take precedence.
// Other OpenAI-compatible hosts are left unchanged.
//
// List this middleware after ModelFallbackMiddleware or other middleware that
// selects a model, so it checks the actual endpoint for each attempt.
type OpenAIPromptCachingMiddleware struct {
	promptCacheKey PromptCacheKeyFunc
}

// NewOpenAIPromptCachingMiddleware configures the middleware with an optional
// cache-key callback. promptCacheKey may be nil (no callback — the middleware
// then never injects) or a PromptCacheKeyFunc; any other value — a literal
// key string in particular — is rejected at construction, mirroring Python's
// TypeError for `OpenAIPromptCachingMiddleware(prompt_cache_key="shared-prefix")`
// (prompt_caching.py __init__, #42415).
func NewOpenAIPromptCachingMiddleware(promptCacheKey any) (*OpenAIPromptCachingMiddleware, error) {
	switch fn := promptCacheKey.(type) {
	case nil:
		return &OpenAIPromptCachingMiddleware{}, nil
	case PromptCacheKeyFunc:
		return &OpenAIPromptCachingMiddleware{promptCacheKey: fn}, nil
	case func(middleware.ModelRequest) (string, bool):
		// A bare func literal carries the unnamed signature type; normalize it.
		return &OpenAIPromptCachingMiddleware{promptCacheKey: PromptCacheKeyFunc(fn)}, nil
	default:
		return nil, fmt.Errorf("prompt_cache_key must be a callable or None, not a literal key.") //nolint:staticcheck // ST1005: Python-aligned message
	}
}

// TracePolicy excludes user messages from middleware traces (Python
// TracePolicy(process_inputs=omit_payload), prompt_caching.py), matching the
// ModelRouter precedent in this package.
func (m *OpenAIPromptCachingMiddleware) TracePolicy() middleware.TracePolicyConfig {
	return middleware.TracePolicyConfig{ProcessInputs: omitPayload}
}

// WrapModelCall supplies the cache key during a model call (Python
// wrap_model_call / awrap_model_call — the Go hook serves both the sync and
// async flows).
func (m *OpenAIPromptCachingMiddleware) WrapModelCall(
	ctx context.Context,
	request middleware.ModelRequest,
	handler middleware.ModelHandler,
) (middleware.ModelResponse, error) {
	next, err := m.withCacheKey(request)
	if err != nil {
		return middleware.ModelResponse{}, err
	}
	return handler(ctx, next)
}

// withCacheKey adds the callback's key as a bind setting without replacing an
// explicit key (Python _with_cache_key, prompt_caching.py). Injection happens
// only when: a callback is configured, the request's model is the OpenAI
// ChatModel, the resolved endpoint is on the prompt-cache host allowlist
// (api.openai.com or gateway.smith.langchain.com — see
// openai.ChatModel.SupportsPromptCacheKey), and no explicit prompt_cache_key
// is already present. A blank key from the callback is an error, mirroring
// Python's ValueError.
func (m *OpenAIPromptCachingMiddleware) withCacheKey(request middleware.ModelRequest) (middleware.ModelRequest, error) {
	if m.promptCacheKey == nil {
		return request, nil
	}
	// Python's isinstance(model, ChatOpenAI): the Go ChatModel value type.
	// AzureChatModel and CodexChatModel are distinct Go types, so they fail
	// the assertion here; Python's subclass instances pass isinstance but are
	// then rejected by the host allowlist, so the net behavior matches.
	model, ok := request.Model.(openai.ChatModel)
	if !ok || !model.SupportsPromptCacheKey() {
		return request, nil
	}
	// Explicit precedence: a model-level key (WithPromptCacheKey / the
	// modelconfig Extra passthrough) wins. Python also checks
	// model.model_kwargs["extra_body"]; Go has no extra_body carrier — the
	// config Extra passthrough above is its stand-in.
	if _, explicit := model.PromptCacheKey(); explicit {
		return request, nil
	}
	settings := request.ModelSettings
	if _, explicit := settings["prompt_cache_key"]; explicit {
		return request, nil
	}
	if extraBody, isMap := settings["extra_body"].(map[string]any); isMap {
		if _, explicit := extraBody["prompt_cache_key"]; explicit {
			return request, nil
		}
	}
	key, ok := m.promptCacheKey(request)
	if !ok {
		return request, nil
	}
	if strings.TrimSpace(key) == "" {
		return request, fmt.Errorf("prompt_cache_key must not be blank.") //nolint:staticcheck // ST1005: Python-aligned message
	}
	// The key rides bind model settings, the same channel Python's
	// request.override(model_settings={**settings, "prompt_cache_key": key})
	// uses; the model node's merged-bind plumbing delivers it to the model
	// (factory.py:1361 ↔ mergedBindSettings/BindModelSettings).
	nextSettings := make(map[string]any, len(settings)+1)
	for k, v := range settings {
		nextSettings[k] = v
	}
	nextSettings["prompt_cache_key"] = key
	next, err := request.Override(middleware.WithModelSettings(nextSettings))
	if err != nil {
		return request, err
	}
	return next, nil
}
