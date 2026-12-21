package middleware

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// ServerToolSearchTools maps the supported provider names to the server-side
// tool-search tool spec appended to the request's tools
// (Python's _SERVER_TOOL_SEARCH_TOOLS, provider_tool_search.py): Anthropic
// gets its BM25 search tool, OpenAI its native "tool_search" type.
var ServerToolSearchTools = map[string]map[string]any{
	"anthropic": {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
	"openai":    {"type": "tool_search"},
}

// DeferLoadingExtra is the tool `extras` key that marks a tool as searchable
// instead of bound up front (Python's DEFER_LOADING,
// tool_search.py:63-64 / provider_tool_search.py:214,229).
const DeferLoadingExtra = "defer_loading"

// DeferredTool wraps a tools.Tool carrying merged extras with the
// `defer_loading` flag, so it satisfies tools.Tool while signaling provider
// tool search that it should not be bound up front
// (Python langchain/agents/middleware/provider_tool_search.py). Build via
// NewDeferredTool.
type DeferredTool struct {
	Tool tools.Tool
	// ToolExtras is the merged passthrough extras (named ToolExtras because
	// Go forbids a field and the required Extras() method sharing a name).
	ToolExtras map[string]any
}

// NewDeferredTool wraps tool with `defer_loading` set, MERGING into any
// extras the tool already carries (Python's _defer_tool_if_needed,
// provider_tool_search.py:217-230: `extras = {**(tool.extras or {}),
// "defer_loading": True}` — a user's other passthrough keys must survive
// deferral, PR #42048's preserve-existing-extras behavior).
func NewDeferredTool(tool tools.Tool) DeferredTool {
	extras := map[string]any{}
	for key, value := range tools.ExtrasOf(tool) {
		extras[key] = value
	}
	extras[DeferLoadingExtra] = true
	return DeferredTool{Tool: tool, ToolExtras: extras}
}

// Extras exposes the passthrough extras, satisfying tools.ToolExtrer so
// core/tools.ExtrasOf (and hence model binding's extras forwarding) sees a
// deferred tool's merged extras.
func (t DeferredTool) Extras() map[string]any {
	return t.ToolExtras
}

// DeferToolIfNeeded returns entry with `defer_loading` merged in, or unchanged
// when it should not be deferred (Python's _defer_tool_if_needed,
// provider_tool_search.py:217-230). A tool already carrying the flag in its
// extras stays deferred even when names is empty; non-tool entries pass
// through untouched.
func DeferToolIfNeeded(entry any, names map[string]bool) any {
	if !IsDeferredTool(entry, names) {
		return entry
	}
	tool, ok := asTool(entry)
	if !ok {
		return entry
	}
	return NewDeferredTool(tool)
}

// IsDeferredTool reports whether entry should be deferred behind provider tool
// search: only tool values can be, via the `defer_loading` extras flag or by
// name membership in names (Python's _is_deferred_tool,
// provider_tool_search.py:205-214). Dict-form tool specs have no extras or
// name to match and are never deferred.
func IsDeferredTool(entry any, names map[string]bool) bool {
	if deferred, ok := entry.(DeferredTool); ok && deferred.DeferLoading() {
		return true
	}
	tool, ok := asTool(entry)
	if !ok {
		return false
	}
	if names[tool.Name()] {
		return true
	}
	flag, ok := tools.ExtrasOf(tool)[DeferLoadingExtra]
	return ok && flag == true
}

// WithoutDefer returns tool with the `defer_loading` key stripped from its
// extras, other keys preserved (Python's _without_defer, tool_search.py:1000-1005).
// A tool without the flag is returned unchanged.
func WithoutDefer(tool tools.Tool) tools.Tool {
	if tool == nil {
		return tool
	}
	extras := tools.ExtrasOf(tool)
	if _, has := extras[DeferLoadingExtra]; !has {
		return tool
	}
	rest := map[string]any{}
	for key, value := range extras {
		if key != DeferLoadingExtra {
			rest[key] = value
		}
	}
	return toolWithExtras(tool, rest)
}

// toolWithExtras returns tool carrying extras: typed tools.Func copies
// themselves via WithExtras (copy-on-configure convention), everything else is
// wrapped in a view that reports extras through tools.ToolExtrer while
// delegating execution to the original tool.
func toolWithExtras(tool tools.Tool, extras map[string]any) tools.Tool {
	switch typed := tool.(type) {
	case tools.Func:
		return typed.WithExtras(extras)
	case DeferredTool:
		return DeferredTool{Tool: typed.Tool, ToolExtras: extras}
	default:
		return extrasToolView{tool: tool, extras: extras}
	}
}

// extrasToolView is a read-only extras carrier for tools that do not implement
// tools.ToolExtrer (Python's BaseTool.model_copy(update={"extras": ...})).
type extrasToolView struct {
	tool   tools.Tool
	extras map[string]any
}

func (v extrasToolView) Name() string              { return v.tool.Name() }
func (v extrasToolView) Description() string       { return v.tool.Description() }
func (v extrasToolView) ArgsSchema() schema.Schema { return v.tool.ArgsSchema() }
func (v extrasToolView) Invoke(ctx context.Context, input map[string]any) (tools.Result, error) {
	return v.tool.Invoke(ctx, input)
}
func (v extrasToolView) Extras() map[string]any { return v.extras }

// Name delegates to the wrapped tool, satisfying tools.Tool.
func (t DeferredTool) Name() string {
	return t.Tool.Name()
}

// Description delegates to the wrapped tool, satisfying tools.Tool.
func (t DeferredTool) Description() string {
	return t.Tool.Description()
}

// ArgsSchema delegates to the wrapped tool, satisfying tools.Tool.
func (t DeferredTool) ArgsSchema() schema.Schema {
	return t.Tool.ArgsSchema()
}

// Invoke executes the wrapped tool directly, satisfying tools.Tool: deferral
// only affects model binding, not invocation.
func (t DeferredTool) Invoke(ctx context.Context, input map[string]any) (tools.Result, error) {
	return t.Tool.Invoke(ctx, input)
}

// DeferLoading reports whether the merged extras carry the `defer_loading`
// flag.
func (t DeferredTool) DeferLoading() bool {
	value, _ := t.ToolExtras["defer_loading"].(bool)
	return value
}

// ProviderToolSearchMiddleware defers the listed tools behind a provider's
// server-side tool search (Anthropic BM25 / OpenAI tool_search), mirroring
// Python's ProviderToolSearchMiddleware (provider_tool_search.py): the listed
// tools get `defer_loading` extras and the provider's search tool is appended
// to the request's tools.
type ProviderToolSearchMiddleware struct {
	SearchableToolNames map[string]bool
}

// NewProviderToolSearchMiddleware lists the tools to defer by name; every
// name must be bound to the model or the middleware errors at call time.
func NewProviderToolSearchMiddleware(searchableTools ...string) *ProviderToolSearchMiddleware {
	names := map[string]bool{}
	for _, name := range searchableTools {
		names[name] = true
	}
	return &ProviderToolSearchMiddleware{SearchableToolNames: names}
}

// WrapModelCall validates the searchable names against the bound tools,
// defers them, appends the provider's server-side search tool, and delegates;
// it errors when no deferred tool is present, the provider is undetectable,
// or the provider lacks server-side search support.
func (m *ProviderToolSearchMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	next, err := m.prepareRequest(request)
	if err != nil {
		return ModelResponse{}, err
	}
	return handler(ctx, next)
}

func (m *ProviderToolSearchMiddleware) prepareRequest(request ModelRequest) (ModelRequest, error) {
	if len(m.SearchableToolNames) > 0 {
		available := map[string]bool{}
		for _, entry := range request.Tools {
			if tool, ok := asTool(entry); ok {
				available[tool.Name()] = true
			}
		}
		unknown := []string{}
		for name := range m.SearchableToolNames {
			if !available[name] {
				unknown = append(unknown, name)
			}
		}
		if len(unknown) > 0 {
			slices.Sort(unknown)
			return ModelRequest{}, fmt.Errorf("ProviderToolSearchMiddleware: searchable_tools references tool(s) not bound to the model: %s", strings.Join(unknown, ", "))
		}
	}

	needsSearch := slices.ContainsFunc(request.Tools, m.isDeferredTool)
	if !needsSearch {
		return request, nil
	}

	provider := GetModelProvider(request.Model, request.Runtime)
	if provider == "" {
		return ModelRequest{}, fmt.Errorf("ProviderToolSearchMiddleware could not determine the provider for model %T; server-side tool search supports: anthropic, openai", request.Model)
	}
	spec, ok := ServerToolSearchTools[provider]
	if !ok {
		return ModelRequest{}, fmt.Errorf("ProviderToolSearchMiddleware requires a provider with server-side tool search, but got %q; supported providers: anthropic, openai", provider)
	}

	// Defer via DeferToolIfNeeded so existing extras merge (upstream
	// _defer_tool_if_needed) instead of being replaced.
	nextTools := make([]any, 0, len(request.Tools)+1)
	for _, entry := range request.Tools {
		nextTools = append(nextTools, DeferToolIfNeeded(entry, m.SearchableToolNames))
	}
	nextTools = append(nextTools, cloneAnyMap(spec))
	return request.Override(WithTools(nextTools))
}

func (m *ProviderToolSearchMiddleware) isDeferredTool(entry any) bool {
	return IsDeferredTool(entry, m.SearchableToolNames)
}

func asTool(entry any) (tools.Tool, bool) {
	switch typed := entry.(type) {
	case DeferredTool:
		return typed.Tool, true
	case tools.Tool:
		return typed, true
	default:
		return nil, false
	}
}

// GetModelProvider infers the normalized provider name for server-side tool
// search, porting upstream's _get_model_provider
// (provider_tool_search.py:233-267, extended in PR #42048) over Go's duck-typed
// model/runtime values. Detection order (first hit wins):
//
//  1. A string or config-map model (legacy Go fake-model forms): parsed as
//     "provider:model" / bare model name / param map.
//  2. `ModelParams(runtimeConfig)` merged over `DefaultConfig()` — Python's
//     `model._model_params(config)` over `model._default_config`, so a runtime
//     configurable override wins (provider_tool_search.py:239-256).
//  3. `DefaultConfig()` params alone (provider_tool_search.py:258-259).
//  4. `LSParams()["ls_provider"]` (Python's `_get_ls_params`, :261-265).
//  5. Class-name fallback (provider_tool_search.py:267, 290-296).
//
// It returns "" when no provider can be identified, so callers can distinguish
// a detection failure from a provider that is simply unsupported. The legacy
// InferProvider keeps its original, simpler chain for existing call sites.
func GetModelProvider(model any, runtime any) string {
	if model != nil {
		switch typed := model.(type) {
		case string:
			return providerFromModelName(typed)
		case map[string]any:
			if provider := providerFromParams(typed); provider != "" {
				return provider
			}
			if provider, ok := typed["ls_provider"].(string); ok {
				return normalizeProvider(provider)
			}
		}
	}

	var defaultConfig map[string]any
	if source, ok := model.(defaultConfigSource); ok {
		defaultConfig = source.DefaultConfig()
	}
	if source, ok := model.(modelParamsSource); ok {
		params := source.ModelParams(runtimeConfigOf(runtime))
		if params != nil {
			merged := params
			if len(defaultConfig) > 0 {
				// Python: `{**default_config, **model_params}` — the per-call
				// params (runtime configurable) win conflicts.
				merged = make(map[string]any, len(defaultConfig)+len(params))
				for key, value := range defaultConfig {
					merged[key] = value
				}
				for key, value := range params {
					merged[key] = value
				}
			}
			if provider := providerFromParams(merged); provider != "" {
				return provider
			}
		}
	}
	if provider := providerFromParams(defaultConfig); provider != "" {
		return provider
	}
	if source, ok := model.(lsParamsSource); ok {
		params := source.LSParams()
		if provider, ok := params["ls_provider"].(string); ok {
			return normalizeProvider(provider)
		}
	}
	if model != nil {
		return providerFromClassName(reflect.TypeOf(model).String())
	}
	return ""
}

// modelParamsSource is the Go duck-type of Python's `model._model_params(config)`
// (provider_tool_search.py:240-248): configurable models expose their per-call
// parameter map, which is merged over the default config before provider
// detection. config is the raw runtime config (or nil).
type modelParamsSource interface {
	ModelParams(config any) map[string]any
}

// defaultConfigSource is the Go duck-type of Python's `model._default_config`
// attribute (provider_tool_search.py:239).
type defaultConfigSource interface {
	DefaultConfig() map[string]any
}

// lsParamsSource is the Go duck-type of Python's `model._get_ls_params()`
// (provider_tool_search.py:261-265).
type lsParamsSource interface {
	LSParams() map[string]any
}

// runtimeConfigSource is the Go duck-type of Python's `runtime.config`
// (provider_tool_search.py:242): a run scope carrying the runnable config map.
type runtimeConfigSource interface {
	Config() any
}

// runtimeConfigOf extracts a mapping config from runtime, mirroring
// provider_tool_search.py:242-247: a missing config or a malformed
// non-mapping value is treated as absent (None) rather than raising.
func runtimeConfigOf(runtime any) any {
	source, ok := runtime.(runtimeConfigSource)
	if !ok {
		return nil
	}
	config := source.Config()
	if _, isMap := config.(map[string]any); isMap {
		return config
	}
	return nil
}

// providerFromParams infers the provider from model parameters, or "" if
// absent (Python's _provider_from_params, provider_tool_search.py:270-278).
func providerFromParams(params map[string]any) string {
	if len(params) == 0 {
		return ""
	}
	if provider, ok := params["model_provider"].(string); ok {
		return normalizeProvider(provider)
	}
	if model, ok := params["model"].(string); ok {
		return providerFromModelName(model)
	}
	return ""
}

// providerFromModelName infers the provider from a model name, or "" if
// unrecognized (Python's _provider_from_model_name,
// provider_tool_search.py:281-287): a "provider:model" string uses its prefix;
// a bare name goes through the name heuristics.
func providerFromModelName(modelName string) string {
	return providerFromString(modelName)
}

// InferProvider is the legacy provider detection kept for the existing
// ProviderToolSearchMiddleware call sites and tests: it parses a model string
// or config map, then falls back to the runtime value, then to the Go type
// name. Newer code should use GetModelProvider, which mirrors upstream's
// _get_model_provider detection order.
func InferProvider(model any, runtime any) string {
	if provider := providerFromValue(model); provider != "" {
		return provider
	}
	if provider := providerFromValue(runtime); provider != "" {
		return provider
	}
	return ""
}

func providerFromValue(value any) string {
	if value == nil {
		return ""
	}
	if text, ok := value.(string); ok {
		return providerFromString(text)
	}
	if config, ok := value.(map[string]any); ok {
		if provider, ok := config["model_provider"].(string); ok {
			return normalizeProvider(provider)
		}
		if model, ok := config["model"].(string); ok {
			return providerFromString(model)
		}
		if provider, ok := config["ls_provider"].(string); ok {
			return normalizeProvider(provider)
		}
	}
	typeName := reflect.TypeOf(value).String()
	return providerFromClassName(typeName)
}

func providerFromString(value string) string {
	if before, after, ok := strings.Cut(value, ":"); ok && after != "" {
		return normalizeProvider(before)
	}
	lower := strings.ToLower(value)
	switch {
	case strings.Contains(lower, "claude"), strings.Contains(lower, "anthropic"):
		return "anthropic"
	case strings.Contains(lower, "gpt"), strings.Contains(lower, "openai"):
		return "openai"
	case isOpenAIReasoningName(lower):
		// Bare OpenAI reasoning-model names ("o3", "o4-mini", ...) — Python's
		// _attempt_infer_model_provider maps the o-series to openai.
		return "openai"
	default:
		return ""
	}
}

// isOpenAIReasoningName reports whether name is one of OpenAI's bare
// reasoning-model identifiers ("o1", "o3", "o4" families).
func isOpenAIReasoningName(name string) bool {
	for _, family := range []string{"o1", "o3", "o4"} {
		if name == family || strings.HasPrefix(name, family+"-") {
			return true
		}
	}
	return false
}

func providerFromClassName(typeName string) string {
	switch {
	case strings.Contains(typeName, "Anthropic"):
		return "anthropic"
	case strings.Contains(typeName, "OpenAI"):
		return "openai"
	default:
		return ""
	}
}

func normalizeProvider(provider string) string {
	return strings.ToLower(strings.ReplaceAll(provider, "-", "_"))
}
