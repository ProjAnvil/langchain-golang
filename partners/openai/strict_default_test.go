package openai

// Tests for the Responses-API function-tool strict default (PR #42311).
// Port of the test_base.py additions in
// libs/partners/openai/tests/unit_tests/chat_models/test_base.py
// (test_responses_api_sends_unset_strict_as_false and friends): OpenAI's
// Responses API treats a function tool sent without `strict` as strict, and
// strict mode makes every parameter required — so the adapter sends
// `strict: false` on function tools whose strict is unset, and preserves an
// explicit strict verbatim. Chat Completions requests and built-in tools are
// unchanged.

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// listPods stands in for Python's _list_pods: a tool with an optional
// parameter that strict mode would force the model to fill in.
func listPods(t *testing.T) tools.Tool {
	t.Helper()
	tool, err := tools.NewFunc(
		"list_pods",
		"List pods, optionally filtered by a field selector.",
		schema.Object(map[string]schema.Schema{
			"namespace":      schema.String("namespace"),
			"field_selector": schema.String("field selector"),
		}, "namespace"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "pods"}, nil
		},
	)
	if err != nil {
		t.Fatalf("new tool: %v", err)
	}
	return tool
}

// responsesTools returns the function-typed entries of a Responses payload's
// tools array (Python's _function_tools helper).
func responsesTools(payload requestPayload) []toolSpec {
	var out []toolSpec
	for _, spec := range payload.Tools {
		if spec.Type == "function" {
			out = append(out, spec)
		}
	}
	return out
}

// testResponsesModel returns a model configured for direct buildRequest
// inspection (no server needed — buildRequest is pure payload assembly).
func testResponsesModel() ChatModel {
	return NewChatModel(modelconfig.WithModel("gpt-6-astra"))
}

// testResponsesTools mirrors Python's test payload:
// tools=[{"type":"function","name":...}, {"type":"web_search"}] bound via
// dict tools, the Go shape for raw Responses tool dicts (NewBuiltinTool).
func testResponsesTools(t *testing.T, specs ...map[string]any) []tools.Tool {
	t.Helper()
	out := make([]tools.Tool, 0, len(specs))
	for _, spec := range specs {
		tool, err := NewBuiltinTool(spec)
		if err != nil {
			t.Fatalf("NewBuiltinTool(%v): %v", spec, err)
		}
		out = append(out, tool)
	}
	return out
}

// TestResponsesAPISendsUnsetStrictAsFalse ports
// test_responses_api_sends_unset_strict_as_false: a bound function tool with
// no explicit strict serializes strict:false.
func TestResponsesAPISendsUnsetStrictAsFalse(t *testing.T) {
	model := testResponsesModel()
	bound, err := model.BindTools([]tools.Tool{listPods(t)})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	payload, err := bound.(ChatModel).buildRequest([]messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}

	functionTools := responsesTools(payload)
	if len(functionTools) != 1 {
		t.Fatalf("function tools = %d, want 1", len(functionTools))
	}
	if functionTools[0].Strict == nil || *functionTools[0].Strict {
		t.Fatalf("strict = %v, want false", functionTools[0].Strict)
	}
	// And the false reaches the wire bytes.
	encoded, err := json.Marshal(functionTools[0])
	if err != nil {
		t.Fatalf("marshal spec: %v", err)
	}
	var wire map[string]any
	if err := json.Unmarshal(encoded, &wire); err != nil {
		t.Fatalf("unmarshal spec: %v", err)
	}
	if wire["strict"] != false {
		t.Fatalf("wire strict = %v, want false", wire["strict"])
	}
}

// TestResponsesAPIKeepsExplicitStrictOnDictTools ports the
// test_responses_api_keeps_explicit_strict parametrization. Python binds
// bind_tools([tool], strict=...) — a kwarg Go's BindTools surface does not
// carry; the Go path for an explicit strict on Responses function tools is a
// dict tool carrying "strict" itself (both the Responses-native shape and the
// flattened Chat Completions shape). The explicit value stays verbatim on the
// wire (it rides the spec's Raw fold), including explicit false.
func TestResponsesAPIKeepsExplicitStrictOnDictTools(t *testing.T) {
	for _, strict := range []bool{true, false} {
		tool, err := NewBuiltinTool(map[string]any{
			"type":       "function",
			"name":       "a",
			"parameters": map[string]any{"type": "object"},
			"strict":     strict,
		})
		if err != nil {
			t.Fatal(err)
		}
		payload, err := testResponsesModel().BindToolsAndBuild(t, []tools.Tool{tool})
		if err != nil {
			t.Fatalf("buildRequest: %v", err)
		}
		got := responsesTools(payload)
		if len(got) != 1 {
			t.Fatalf("function tools = %d, want 1", len(got))
		}
		encoded, err := json.Marshal(got[0])
		if err != nil {
			t.Fatalf("marshal spec: %v", err)
		}
		var wire map[string]any
		if err := json.Unmarshal(encoded, &wire); err != nil {
			t.Fatalf("unmarshal spec: %v", err)
		}
		if wire["strict"] != strict {
			t.Fatalf("wire strict = %v, want %v (verbatim)", wire["strict"], strict)
		}
	}
}

// TestResponsesAPIDefaultsStrictOnDictShapes ports
// test_responses_api_defaults_strict_on_responses_format_tools: unset strict
// becomes false on both dict shapes, an explicit strict:true is untouched,
// and a built-in tool (web_search) passes through verbatim.
func TestResponsesAPIDefaultsStrictOnDictShapes(t *testing.T) {
	// The flattened Chat Completions shape: strict rides the nested function
	// dict (or the top level) and must flatten before the default applies.
	flattened := map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":       "a",
			"parameters": map[string]any{"type": "object"},
		},
	}
	explicit := map[string]any{
		"type":       "function",
		"name":       "b",
		"parameters": map[string]any{"type": "object"},
		"strict":     true,
	}
	webSearch := map[string]any{"type": "web_search"}

	payload, err := testResponsesModel().BindToolsAndBuild(t, testResponsesTools(t, flattened, explicit, webSearch))
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if len(payload.Tools) != 3 {
		t.Fatalf("tools = %d, want 3", len(payload.Tools))
	}

	if payload.Tools[0].Strict == nil || *payload.Tools[0].Strict {
		t.Fatalf("flattened unset strict = %v, want false", payload.Tools[0].Strict)
	}
	// The explicit strict:true rides the dict tool's Raw fold; assert it on
	// the wire.
	encodedExplicit, err := json.Marshal(payload.Tools[1])
	if err != nil {
		t.Fatalf("marshal spec: %v", err)
	}
	var explicitWire map[string]any
	if err := json.Unmarshal(encodedExplicit, &explicitWire); err != nil {
		t.Fatalf("unmarshal spec: %v", err)
	}
	if explicitWire["strict"] != true {
		t.Fatalf("explicit strict = %v, want true (verbatim)", explicitWire["strict"])
	}
	if payload.Tools[2].Type != "web_search" || payload.Tools[2].Strict != nil {
		t.Fatalf("web_search must be untouched, got %+v", payload.Tools[2])
	}
	encodedSearch, err := json.Marshal(payload.Tools[2])
	if err != nil {
		t.Fatalf("marshal spec: %v", err)
	}
	if string(encodedSearch) != `{"type":"web_search"}` {
		t.Fatalf("web_search wire = %s, want the verbatim spec", encodedSearch)
	}
}

// TestResponsesAPITreatsStrictNoneAsUnset ports
// test_responses_api_treats_strict_none_as_unset: a null "strict" on either
// dict shape counts as unset (Python's `tool.get("strict") is not None`) and
// becomes strict:false.
func TestResponsesAPITreatsStrictNoneAsUnset(t *testing.T) {
	flattened := map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":       "a",
			"parameters": map[string]any{"type": "object"},
		},
		"strict": nil,
	}
	native := map[string]any{
		"type":       "function",
		"name":       "b",
		"parameters": map[string]any{"type": "object"},
		"strict":     nil,
	}
	payload, err := testResponsesModel().BindToolsAndBuild(t, testResponsesTools(t, flattened, native))
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	got := responsesTools(payload)
	if len(got) != 2 {
		t.Fatalf("function tools = %d, want 2", len(got))
	}
	for i, spec := range got {
		if spec.Strict == nil || *spec.Strict {
			t.Fatalf("tools[%d] strict = %v, want false (null counts as unset)", i, spec.Strict)
		}
	}
}

// TestResponsesAPIStructuredOutputUsesTextFormat documents the divergence
// from test_responses_api_structured_output_leaves_unset_strict_out /
// test_responses_api_structured_output_keeps_explicit_strict: Python's
// with_structured_output(method="function_calling") binds the schema as a
// function tool and needs the _leave_strict_unset private kwarg so its tool
// keeps the Responses API's implicit strict mode. Go's structured output
// rides Responses text.format.json_schema (chatmodel.go WithStructuredOutput)
// — never a function tool — so the private kwarg has no analog: bound
// function tools still take the strict:false default while the format's own
// strict is the structured-output setting.
func TestResponsesAPIStructuredOutputUsesTextFormat(t *testing.T) {
	model := testResponsesModel().WithStructuredOutput("answer", schema.Object(map[string]schema.Schema{
		"answer": schema.String("the answer"),
	}, "answer"), true)
	bound, err := model.BindTools([]tools.Tool{listPods(t)})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	payload, err := bound.(ChatModel).buildRequest([]messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}

	if payload.Text == nil || payload.Text.Format.Type != "json_schema" {
		t.Fatalf("structured output must ride text.format.json_schema, got %+v", payload.Text)
	}
	if payload.Text.Format.Strict == nil || !*payload.Text.Format.Strict {
		t.Fatalf("format strict = %v, want true", payload.Text.Format.Strict)
	}
	// Bound function tools keep the strict:false default; the format's
	// strict does not leak onto them.
	got := responsesTools(payload)
	if len(got) != 1 {
		t.Fatalf("function tools = %d, want 1", len(got))
	}
	if got[0].Strict == nil || *got[0].Strict {
		t.Fatalf("tool strict = %v, want false", got[0].Strict)
	}
}

// TestChatCompletionsLeavesUnsetStrictOut ports
// test_chat_completions_leaves_unset_strict_out: the Chat Completions request
// is unchanged — no strict on a plain bound function tool.
func TestChatCompletionsLeavesUnsetStrictOut(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-4.1")).WithChatCompletions()
	bound, err := model.BindTools([]tools.Tool{listPods(t)})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	payload, err := bound.(ChatModel).buildChatCompletionsRequest([]messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("buildChatCompletionsRequest: %v", err)
	}
	if len(payload.Tools) != 1 {
		t.Fatalf("tools = %d, want 1", len(payload.Tools))
	}
	if payload.Tools[0].Function.Strict != nil {
		t.Fatalf("chat completions strict = %v, want nil (unchanged path)", payload.Tools[0].Function.Strict)
	}
}

// BindToolsAndBuild binds tools then assembles a Responses request payload —
// the test-side equivalent of Python's
// llm._get_request_payload(messages, **bound.kwargs).
func (m ChatModel) BindToolsAndBuild(t *testing.T, boundTools []tools.Tool) (requestPayload, error) {
	t.Helper()
	bound, err := m.BindTools(boundTools)
	if err != nil {
		return requestPayload{}, err
	}
	return bound.(ChatModel).buildRequest([]messages.Message{messages.Human("hi")})
}

// TestPromptCacheKeyModelSurface pins the model-level prompt_cache_key API
// (#42415): the WithPromptCacheKey field, the modelconfig Extra passthrough,
// the host allowlist, and the ModelSettings binder consuming the middleware
// injection.
func TestPromptCacheKeyModelSurface(t *testing.T) {
	m := NewChatModel()

	if _, ok := m.PromptCacheKey(); ok {
		t.Error("fresh model: PromptCacheKey() reported set, want unset")
	}
	if !m.SupportsPromptCacheKey() {
		t.Error("default base URL must support prompt_cache_key (api.openai.com)")
	}

	withKey := m.WithPromptCacheKey("user-123")
	key, ok := withKey.PromptCacheKey()
	if !ok || key != "user-123" {
		t.Errorf("WithPromptCacheKey: PromptCacheKey() = %q, %v; want user-123, true", key, ok)
	}

	withExtra := NewChatModel(modelconfig.WithExtra("prompt_cache_key", "extra-1"))
	key, ok = withExtra.PromptCacheKey()
	if !ok || key != "extra-1" {
		t.Errorf("Extra passthrough: PromptCacheKey() = %q, %v; want extra-1, true", key, ok)
	}
	if _, ok := m.PromptCacheKey(); ok {
		t.Error("WithPromptCacheKey must copy, not mutate the receiver")
	}

	bound, err := withKey.BindModelSettings(map[string]any{"prompt_cache_key": "injected"})
	if err != nil {
		t.Fatalf("BindModelSettings() error = %v", err)
	}
	if key, _ := bound.(ChatModel).PromptCacheKey(); key != "injected" {
		t.Errorf("BindModelSettings prompt_cache_key = %q, want injected (middleware injection wins per-call)", key)
	}
	if other, err := withKey.BindModelSettings(map[string]any{"unrelated": 1}); err != nil || other == nil {
		t.Errorf("BindModelSettings unrelated key: %v, %v; want silent degradation", other, err)
	}

	for _, tc := range []struct {
		name, baseURL string
		want          bool
	}{
		{"openai default", "", true},
		{"gateway", "https://gateway.smith.langchain.com", true},
		{"gateway trailing slash", "https://gateway.smith.langchain.com/", true},
		{"compatible host", "https://compatible.example.com", false},
		{"http scheme", "http://api.openai.com", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := NewChatModel(modelconfig.WithBaseURL(tc.baseURL))
			if got := m.SupportsPromptCacheKey(); got != tc.want {
				t.Errorf("SupportsPromptCacheKey(%q) = %v, want %v", tc.baseURL, got, tc.want)
			}
		})
	}
}
