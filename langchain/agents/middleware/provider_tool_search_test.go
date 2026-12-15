package middleware

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
)

func TestProviderToolSearchMiddlewareDefersSearchableTools(t *testing.T) {
	search := mustTool(t, "search")
	calc := mustTool(t, "calc")
	middleware := NewProviderToolSearchMiddleware("search")
	request, err := NewModelRequest(ModelRequest{
		Model: "openai:gpt-5",
		Tools: []any{search, calc},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	_, err = middleware.WrapModelCall(t.Context(), request, func(ctx context.Context, request ModelRequest) (ModelResponse, error) {
		if len(request.Tools) != 3 {
			t.Fatalf("tool count mismatch: %#v", request.Tools)
		}
		deferred, ok := request.Tools[0].(DeferredTool)
		if !ok || deferred.Name() != "search" || !deferred.DeferLoading() {
			t.Fatalf("deferred tool mismatch: %#v", request.Tools[0])
		}
		if request.Tools[1].(interface{ Name() string }).Name() != "calc" {
			t.Fatalf("calc tool mismatch: %#v", request.Tools[1])
		}
		spec, ok := request.Tools[2].(map[string]any)
		if !ok || spec["type"] != "tool_search" {
			t.Fatalf("provider search spec mismatch: %#v", request.Tools[2])
		}
		return ModelResponse{}, nil
	})
	if err != nil {
		t.Fatalf("wrap model call: %v", err)
	}
}

func TestProviderToolSearchMiddlewarePassesThroughWhenNothingDeferred(t *testing.T) {
	search := mustTool(t, "search")
	middleware := NewProviderToolSearchMiddleware()
	request, err := NewModelRequest(ModelRequest{
		Model: "unsupported:model",
		Tools: []any{search},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	_, err = middleware.WrapModelCall(t.Context(), request, func(ctx context.Context, request ModelRequest) (ModelResponse, error) {
		if len(request.Tools) != 1 {
			t.Fatalf("tool count mismatch: %#v", request.Tools)
		}
		return ModelResponse{}, nil
	})
	if err != nil {
		t.Fatalf("wrap model call: %v", err)
	}
}

func TestProviderToolSearchMiddlewareRejectsUnknownSearchableTool(t *testing.T) {
	middleware := NewProviderToolSearchMiddleware("missing")
	request, err := NewModelRequest(ModelRequest{
		Model: "openai:gpt-5",
		Tools: []any{mustTool(t, "search")},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	_, err = middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
		return ModelResponse{}, nil
	})
	if err == nil || !strings.Contains(err.Error(), "not bound") {
		t.Fatalf("expected unknown tool error, got %v", err)
	}
}

func TestProviderToolSearchMiddlewareRejectsUnsupportedProvider(t *testing.T) {
	middleware := NewProviderToolSearchMiddleware("search")
	request, err := NewModelRequest(ModelRequest{
		Model: "ollama:llama3",
		Tools: []any{mustTool(t, "search")},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	_, err = middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
		return ModelResponse{}, nil
	})
	if err == nil || !strings.Contains(err.Error(), "requires a provider") {
		t.Fatalf("expected unsupported provider error, got %v", err)
	}
}

func TestProviderToolSearchMiddlewareAnthropicSpec(t *testing.T) {
	middleware := NewProviderToolSearchMiddleware("search")
	request, err := NewModelRequest(ModelRequest{
		Model: "anthropic:claude",
		Tools: []any{mustTool(t, "search")},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}

	_, err = middleware.WrapModelCall(t.Context(), request, func(ctx context.Context, request ModelRequest) (ModelResponse, error) {
		spec := request.Tools[1].(map[string]any)
		if spec["type"] != "tool_search_tool_bm25_20251119" || spec["name"] != "tool_search_tool_bm25" {
			t.Fatalf("anthropic spec mismatch: %#v", spec)
		}
		return ModelResponse{}, nil
	})
	if err != nil {
		t.Fatalf("wrap model call: %v", err)
	}
}

// ---- Parametrized provider|native suite ----
// Ports the mode-parametrized refactor of
// libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/
// test_provider_tool_search.py (langchain 1.6.0, PR #42048): every deferral,
// provider-detection and pass-through case runs against BOTH
// ProviderToolSearchMiddleware ("provider") and
// ToolSearchMiddleware(loading="native") ("native").

type tsMode string

const (
	modeProvider tsMode = "provider"
	modeNative   tsMode = "native"
)

var allModes = []tsMode{modeProvider, modeNative}

// tsModelMiddleware is the shared shape both modes expose for the suite.
type tsModelMiddleware interface {
	WrapModelCall(context.Context, ModelRequest, ModelHandler) (ModelResponse, error)
}

// tsMiddleware builds the mode's middleware with the given searchable entries
// (Python's _middleware fixture, test_provider_tool_search.py:113-118).
func tsMiddleware(t *testing.T, mode tsMode, searchable ...any) tsModelMiddleware {
	t.Helper()
	if mode == modeProvider {
		names := make([]string, 0, len(searchable))
		for _, entry := range searchable {
			if name, ok := entry.(string); ok {
				names = append(names, name)
				continue
			}
			if tool, ok := entry.(interface{ Name() string }); ok {
				names = append(names, tool.Name())
			}
		}
		return NewProviderToolSearchMiddleware(names...)
	}
	opts := []ToolSearchOption{WithToolSearchLoading(ToolSearchLoadingNative)}
	if len(searchable) > 0 {
		opts = append(opts, WithSearchableTools(searchable...))
	}
	middleware, err := NewToolSearchMiddleware(opts...)
	if err != nil {
		t.Fatalf("new native middleware: %v", err)
	}
	return middleware
}

// tsWeatherTool / tsEmailTool / tsLookupOrder / tsRefundWithCategory mirror the
// Python fixtures (test_provider_tool_search.py:35-56).
func tsWeatherTool(t *testing.T) coretools.Func {
	t.Helper()
	return mustSchemaTool(t, "get_weather", "Get the weather for a city.", "city")
}

func tsEmailTool(t *testing.T) coretools.Func {
	t.Helper()
	return mustSchemaTool(t, "send_email", "Send an email.", "to")
}

func tsLookupOrder(t *testing.T) coretools.Func {
	t.Helper()
	tool := mustSchemaTool(t, "lookup_order", "Look up an order.", "order_id")
	return tool.WithExtras(map[string]any{"defer_loading": true})
}

func tsRefundWithCategory(t *testing.T) coretools.Func {
	t.Helper()
	tool := mustSchemaTool(t, "refund_order", "Refund an order.", "order_id")
	return tool.WithExtras(map[string]any{"category": "billing"})
}

func mustSchemaTool(t *testing.T, name, description, arg string) coretools.Func {
	t.Helper()
	tool, err := coretools.NewFunc(name, description,
		schema.Object(map[string]schema.Schema{arg: schema.String("")}, arg),
		func(context.Context, map[string]any) (coretools.Result, error) {
			return coretools.Result{Content: "ok"}, nil
		})
	if err != nil {
		t.Fatalf("new %s: %v", name, err)
	}
	return tool
}

// tsSameTool compares two tool entries by name and description (tools.Func
// values are not comparable — they carry a map).
func tsSameTool(entry any, want coretools.Tool) bool {
	tool, ok := entry.(coretools.Tool)
	return ok && tool.Name() == want.Name() && tool.Description() == want.Description()
}

// tsInvoke runs the middleware once and returns the captured handler request
// (Python's _invoke helper, test_provider_tool_search.py:121-133).
func tsInvoke(t *testing.T, middleware any, request ModelRequest) ModelRequest {
	t.Helper()
	var captured *ModelRequest
	wrapped, ok := middleware.(interface {
		WrapModelCall(context.Context, ModelRequest, ModelHandler) (ModelResponse, error)
	})
	if !ok {
		t.Fatalf("middleware %T does not implement WrapModelCall", middleware)
	}
	_, err := wrapped.WrapModelCall(t.Context(), request, func(_ context.Context, request ModelRequest) (ModelResponse, error) {
		captured = &request
		return ModelResponse{Result: []messages.Message{messages.AI("ok")}}, nil
	})
	if err != nil {
		t.Fatalf("wrap model call: %v", err)
	}
	if captured == nil {
		t.Fatal("handler was not invoked")
	}
	return *captured
}

var (
	anthropicSearchTool = map[string]any{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
	openaiSearchTool    = map[string]any{"type": "tool_search"}
)

// tsContainsSpec reports whether the request carries the provider descriptor —
// as a raw map (provider mode) or a ServerToolSearchSpec (native mode, whose
// descriptor rides a typed tool value for the Go model node).
func tsContainsSpec(t *testing.T, request ModelRequest, want map[string]any) bool {
	t.Helper()
	for _, entry := range request.Tools {
		if spec, ok := entry.(map[string]any); ok && reflect.DeepEqual(spec, want) {
			return true
		}
		if spec, ok := entry.(ServerToolSearchSpec); ok && reflect.DeepEqual(spec.Spec, want) {
			return true
		}
	}
	return false
}

// TestParametrizedPassesThroughWhenNoToolsAreDeferred ports
// test_passes_through_when_no_tools_are_deferred (both modes).
func TestParametrizedPassesThroughWhenNoToolsAreDeferred(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather, email := tsWeatherTool(t), tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather, email},
			})
			middleware := tsMiddleware(t, mode)
			modified := tsInvoke(t, middleware, request)
			if len(modified.Tools) != 2 || !tsSameTool(modified.Tools[0], weather) || !tsSameTool(modified.Tools[1], email) {
				t.Fatalf("tools must pass through: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedDefersToolsNamedInSearchableTools ports
// test_defers_tools_named_in_searchable_tools (both modes).
func TestParametrizedDefersToolsNamedInSearchableTools(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather, email := tsWeatherTool(t), tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather, email},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)

			var emailExtras, weatherExtras map[string]any
			for _, entry := range modified.Tools {
				tool, ok := entry.(coretools.Tool)
				if !ok {
					continue
				}
				switch tool.Name() {
				case "send_email":
					emailExtras = coretools.ExtrasOf(tool)
				case "get_weather":
					weatherExtras = coretools.ExtrasOf(tool)
				}
			}
			if !reflect.DeepEqual(emailExtras, map[string]any{"defer_loading": true}) {
				t.Fatalf("send_email extras mismatch: %#v", emailExtras)
			}
			if len(weatherExtras) != 0 {
				t.Fatalf("get_weather must stay intact: %#v", weatherExtras)
			}
			if !tsContainsSpec(t, modified, anthropicSearchTool) {
				t.Fatalf("expected the anthropic search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedAcceptsToolInstancesInSearchableTools ports
// test_accepts_tool_instances_in_searchable_tools (both modes).
func TestParametrizedAcceptsToolInstancesInSearchableTools(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather, email := tsWeatherTool(t), tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "openai:gpt-5",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather, email},
			})
			middleware := tsMiddleware(t, mode, email)
			modified := tsInvoke(t, middleware, request)
			for _, entry := range modified.Tools {
				tool, ok := entry.(coretools.Tool)
				if !ok || tool.Name() != "send_email" {
					continue
				}
				if !reflect.DeepEqual(coretools.ExtrasOf(tool), map[string]any{"defer_loading": true}) {
					t.Fatalf("send_email extras mismatch: %#v", coretools.ExtrasOf(tool))
				}
			}
			if !tsContainsSpec(t, modified, openaiSearchTool) {
				t.Fatalf("expected the openai search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedHonorsToolsPreMarkedWithDeferLoading ports
// test_honors_tools_pre_marked_with_defer_loading (both modes).
func TestParametrizedHonorsToolsPreMarkedWithDeferLoading(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather, lookup := tsWeatherTool(t), tsLookupOrder(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather, lookup},
			})
			middleware := tsMiddleware(t, mode)
			modified := tsInvoke(t, middleware, request)
			for _, entry := range modified.Tools {
				tool, ok := entry.(coretools.Tool)
				if !ok || tool.Name() != "lookup_order" {
					continue
				}
				if !reflect.DeepEqual(coretools.ExtrasOf(tool), map[string]any{"defer_loading": true}) {
					t.Fatalf("lookup_order extras mismatch: %#v", coretools.ExtrasOf(tool))
				}
			}
			if !tsContainsSpec(t, modified, anthropicSearchTool) {
				t.Fatalf("expected the anthropic search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedPreservesExistingExtrasWhenDeferring ports
// test_preserves_existing_extras_when_deferring (both modes).
func TestParametrizedPreservesExistingExtrasWhenDeferring(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			refund := tsRefundWithCategory(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{refund},
			})
			middleware := tsMiddleware(t, mode, "refund_order")
			modified := tsInvoke(t, middleware, request)
			for _, entry := range modified.Tools {
				tool, ok := entry.(coretools.Tool)
				if !ok || tool.Name() != "refund_order" {
					continue
				}
				want := map[string]any{"category": "billing", "defer_loading": true}
				if !reflect.DeepEqual(coretools.ExtrasOf(tool), want) {
					t.Fatalf("extras must merge, got %#v", coretools.ExtrasOf(tool))
				}
			}
		})
	}
}

// TestParametrizedPassesDictToolsThroughUntouched ports
// test_passes_dict_tools_through_untouched (both modes).
func TestParametrizedPassesDictToolsThroughUntouched(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather := tsWeatherTool(t)
			webSearch := map[string]any{"type": "web_search"}
			request, _ := NewModelRequest(ModelRequest{
				Model:    "anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather, webSearch},
			})
			middleware := tsMiddleware(t, mode, "get_weather")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, webSearch) || !tsContainsSpec(t, modified, anthropicSearchTool) {
				t.Fatalf("dict tools must pass through: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedPassesThroughUnsupportedProviderWhenNothingDeferred ports
// test_passes_through_unsupported_provider_when_nothing_deferred (both modes).
func TestParametrizedPassesThroughUnsupportedProviderWhenNothingDeferred(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			weather := tsWeatherTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "mistralai:mistral",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{weather},
			})
			middleware := tsMiddleware(t, mode)
			modified := tsInvoke(t, middleware, request)
			if len(modified.Tools) != 1 || !tsSameTool(modified.Tools[0], weather) {
				t.Fatalf("unsupported provider must pass through: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedPassesThroughUnsupportedProviderWithEmptyTools ports
// test_passes_through_unsupported_provider_with_empty_tools (both modes).
func TestParametrizedPassesThroughUnsupportedProviderWithEmptyTools(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			request, _ := NewModelRequest(ModelRequest{
				Model:    "mistralai:mistral",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{},
			})
			middleware := tsMiddleware(t, mode)
			modified := tsInvoke(t, middleware, request)
			if len(modified.Tools) != 0 {
				t.Fatalf("empty tool list must stay empty: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedRaisesForUnsupportedProviderWhenToolDeferred ports
// test_raises_for_unsupported_provider_when_tool_deferred (both modes).
func TestParametrizedRaisesForUnsupportedProviderWhenToolDeferred(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "mistralai:mistral",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			_, err := middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
				return ModelResponse{}, nil
			})
			if err == nil || !strings.Contains(err.Error(), "server-side tool search") {
				t.Fatalf("expected unsupported-provider error, got %v", err)
			}
		})
	}
}

// TestParametrizedRaisesWhenProviderCannotBeDetermined ports
// test_raises_when_provider_cannot_be_determined (both modes).
func TestParametrizedRaisesWhenProviderCannotBeDetermined(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			lookup := tsLookupOrder(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    mysteryModel{},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{lookup},
			})
			middleware := tsMiddleware(t, mode)
			_, err := middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
				return ModelResponse{}, nil
			})
			if err == nil {
				t.Fatal("expected a provider detection error")
			}
			if mode == modeProvider && !strings.Contains(err.Error(), "could not determine the provider") {
				t.Fatalf("provider mode error mismatch: %v", err)
			}
			if mode == modeNative && !strings.Contains(err.Error(), "server-side tool search") {
				t.Fatalf("native mode error mismatch: %v", err)
			}
		})
	}
}

// mysteryModel exposes no provider signal at all (Python's MysteryModel).
type mysteryModel struct{}

// TestParametrizedDetectsProviderFromClassName ports
// test_detects_provider_from_class_name (both modes × anthropic/openai).
func TestParametrizedDetectsProviderFromClassName(t *testing.T) {
	for _, mode := range allModes {
		for _, tc := range []struct {
			name     string
			model    any
			expected map[string]any
		}{
			{"ChatAnthropic", fakeClassAnthropic{}, anthropicSearchTool},
			{"ChatOpenAI", fakeClassOpenAI{}, openaiSearchTool},
		} {
			t.Run(string(mode)+"/"+tc.name, func(t *testing.T) {
				email := tsEmailTool(t)
				request, _ := NewModelRequest(ModelRequest{
					Model:    tc.model,
					Messages: []messages.Message{messages.Human("hi")},
					Tools:    []any{email},
				})
				middleware := tsMiddleware(t, mode, "send_email")
				modified := tsInvoke(t, middleware, request)
				if !tsContainsSpec(t, modified, tc.expected) {
					t.Fatalf("expected %v, got %#v", tc.expected, modified.Tools)
				}
			})
		}
	}
}

// fakeClassAnthropic / fakeClassOpenAI are bare models whose type names are
// the only provider signal (Python's ChatAnthropic/ChatOpenAI fakes).
type fakeClassAnthropic struct{}
type fakeClassOpenAI struct{}

// TestParametrizedNormalizesProviderCasingAndHyphens ports
// test_normalizes_provider_casing_and_hyphens (both modes).
func TestParametrizedNormalizesProviderCasingAndHyphens(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    "Anthropic:claude",
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, anthropicSearchTool) {
				t.Fatalf("expected the anthropic search spec: %#v", modified.Tools)
			}
		})
	}
}

// fakeConfigurableModel exposes default config and per-call model params
// (Python's FakeConfigurableModel, test_provider_tool_search.py:67-77).
type fakeConfigurableModel struct {
	defaultConfig map[string]any
	modelParams   map[string]any
}

func (m fakeConfigurableModel) DefaultConfig() map[string]any { return m.defaultConfig }

func (m fakeConfigurableModel) ModelParams(config any) map[string]any {
	if config == nil {
		return m.modelParams
	}
	if cfg, ok := config.(map[string]any); ok {
		if configurable, ok := cfg["configurable"].(map[string]any); ok {
			return configurable
		}
	}
	return map[string]any{}
}

// fakeRuntimeConfig carries a config on the runtime (Python's FakeRuntime).
type fakeRuntimeConfig struct{ config any }

func (r fakeRuntimeConfig) Config() any { return r.config }

// TestParametrizedDetectsProviderFromBareModelName ports
// test_detects_provider_from_bare_model_name (both modes × four names).
func TestParametrizedDetectsProviderFromBareModelName(t *testing.T) {
	names := []struct {
		modelName string
		expected  map[string]any
	}{
		{"claude-sonnet-4-5", anthropicSearchTool},
		{"gpt-5.4", openaiSearchTool},
		{"o3", openaiSearchTool},
		{"gpt-5.5", openaiSearchTool},
	}
	for _, mode := range allModes {
		for _, tc := range names {
			t.Run(string(mode)+"/"+tc.modelName, func(t *testing.T) {
				email := tsEmailTool(t)
				request, _ := NewModelRequest(ModelRequest{
					Model:    fakeConfigurableModel{modelParams: map[string]any{"model": tc.modelName}},
					Messages: []messages.Message{messages.Human("hi")},
					Tools:    []any{email},
				})
				middleware := tsMiddleware(t, mode, "send_email")
				modified := tsInvoke(t, middleware, request)
				if !tsContainsSpec(t, modified, tc.expected) {
					t.Fatalf("expected %v, got %#v", tc.expected, modified.Tools)
				}
			})
		}
	}
}

// TestParametrizedRaisesForUnrecognizedBareModelName ports
// test_raises_for_unrecognized_bare_model_name (both modes).
func TestParametrizedRaisesForUnrecognizedBareModelName(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{modelParams: map[string]any{"model": "llama-3.1"}},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			_, err := middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
				return ModelResponse{}, nil
			})
			if err == nil {
				t.Fatal("expected a detection failure")
			}
			if mode == modeProvider && !strings.Contains(err.Error(), "could not determine the provider") {
				t.Fatalf("provider mode error mismatch: %v", err)
			}
			if mode == modeNative && !strings.Contains(err.Error(), "server-side tool search") {
				t.Fatalf("native mode error mismatch: %v", err)
			}
		})
	}
}

// TestParametrizedDetectsProviderFromConfigurableModel ports
// test_detects_provider_from_configurable_model (both modes).
func TestParametrizedDetectsProviderFromConfigurableModel(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{defaultConfig: map[string]any{"model": "openai:gpt-5.4"}},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, openaiSearchTool) {
				t.Fatalf("expected the openai search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedDetectsProviderFromRuntimeConfigurableModel ports
// test_detects_provider_from_runtime_configurable_model (both modes).
func TestParametrizedDetectsProviderFromRuntimeConfigurableModel(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
				Runtime:  fakeRuntimeConfig{config: map[string]any{"configurable": map[string]any{"model_provider": "openai"}}},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, openaiSearchTool) {
				t.Fatalf("expected the openai search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedRuntimeModelOverrideUsesDefaultConfigurableModelProvider
// ports test_runtime_model_override_uses_default_configurable_model_provider
// (both modes): the default config's model_provider wins over a runtime model
// of another provider.
func TestParametrizedRuntimeModelOverrideUsesDefaultConfigurableModelProvider(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{defaultConfig: map[string]any{"model_provider": "openai"}},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
				Runtime:  fakeRuntimeConfig{config: map[string]any{"configurable": map[string]any{"model": "claude-sonnet-4-5"}}},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, openaiSearchTool) {
				t.Fatalf("expected the openai search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedRuntimeProviderOverrideUsesRuntimeConfigurableModelProvider
// ports test_runtime_provider_override_uses_runtime_configurable_model_provider
// (both modes): the runtime model_provider wins over the default config's.
func TestParametrizedRuntimeProviderOverrideUsesRuntimeConfigurableModelProvider(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{defaultConfig: map[string]any{"model_provider": "openai"}},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
				Runtime:  fakeRuntimeConfig{config: map[string]any{"configurable": map[string]any{"model_provider": "anthropic"}}},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, anthropicSearchTool) {
				t.Fatalf("expected the anthropic search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestParametrizedIgnoresNonMappingRuntimeConfig ports
// test_ignores_non_mapping_runtime_config (both modes).
func TestParametrizedIgnoresNonMappingRuntimeConfig(t *testing.T) {
	for _, mode := range allModes {
		t.Run(string(mode), func(t *testing.T) {
			email := tsEmailTool(t)
			request, _ := NewModelRequest(ModelRequest{
				Model:    fakeConfigurableModel{modelParams: map[string]any{"model_provider": "openai"}},
				Messages: []messages.Message{messages.Human("hi")},
				Tools:    []any{email},
				Runtime:  fakeRuntimeConfig{config: "not-a-mapping"},
			})
			middleware := tsMiddleware(t, mode, "send_email")
			modified := tsInvoke(t, middleware, request)
			if !tsContainsSpec(t, modified, openaiSearchTool) {
				t.Fatalf("expected the openai search spec: %#v", modified.Tools)
			}
		})
	}
}

// TestNativeSearchOnlyDefersStaticNamesPresentInTheRequest ports
// test_native_search_only_defers_static_names_present_in_the_request
// (native only): static names absent from the request leave the request alone.
func TestNativeSearchOnlyDefersStaticNamesPresentInTheRequest(t *testing.T) {
	weather := tsWeatherTool(t)
	request, _ := NewModelRequest(ModelRequest{
		Model:    "anthropic:claude",
		Messages: []messages.Message{messages.Human("hi")},
		Tools:    []any{weather},
	})
	middleware := tsMiddleware(t, modeNative, "send_email")
	modified := tsInvoke(t, middleware, request)
	if len(modified.Tools) != 1 || !tsSameTool(modified.Tools[0], weather) {
		t.Fatalf("absent static names must leave the request alone: %#v", modified.Tools)
	}
}

// TestNativeSearchPassesThroughUnsupportedProviderForAbsentStaticNames ports
// test_native_search_passes_through_unsupported_provider_for_absent_static_names
// (native only): nothing to search on any provider when the names are absent.
func TestNativeSearchPassesThroughUnsupportedProviderForAbsentStaticNames(t *testing.T) {
	weather := tsWeatherTool(t)
	request, _ := NewModelRequest(ModelRequest{
		Model:    "mistralai:mistral",
		Messages: []messages.Message{messages.Human("hi")},
		Tools:    []any{weather},
	})
	middleware := tsMiddleware(t, modeNative, "send_email")
	modified := tsInvoke(t, middleware, request)
	if len(modified.Tools) != 1 || !tsSameTool(modified.Tools[0], weather) {
		t.Fatalf("absent static names must pass through: %#v", modified.Tools)
	}
}

// Descoped from test_provider_tool_search.py with reasons:
//   - test_provider_inference_preserves_concurrent_warnings: Python's
//     warnings-module thread-safety regression; Go has no warnings machinery.
//   - test_async_wrap_model_call_defers_tools: the Go port exposes a single
//     synchronous API; the sync WrapModelCall cases cover the shared logic.
