package openai

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// TestNewBuiltinToolValidation locks the accepted spec surface: a "type" key
// naming a well-known OpenAI tool (or a dated web_search_preview_* spelling)
// passes; anything else is rejected the way Python's convert_to_openai_tool
// falls through to convert_to_openai_function and fails on uninterpretable
// dicts (function_calling.py:558-573). The spec is copied on construction.
func TestNewBuiltinToolValidation(t *testing.T) {
	if _, err := NewBuiltinTool(map[string]any{}); err == nil {
		t.Fatal("missing type must be rejected")
	}
	if _, err := NewBuiltinTool(map[string]any{"type": "bogus"}); err == nil {
		t.Fatal("unknown type must be rejected")
	}
	// Dated web_search_preview spellings pass (function_calling.py:561-563).
	dated, err := NewBuiltinTool(map[string]any{"type": "web_search_preview_2025_03_11"})
	if err != nil {
		t.Fatalf("dated web_search_preview: %v", err)
	}
	if dated.Type() != "web_search_preview_2025_03_11" {
		t.Fatalf("type = %q", dated.Type())
	}

	// The spec is shallow-copied: later mutation of the caller's map must
	// not reach the bound tool.
	original := map[string]any{"type": "web_search"}
	tool, err := NewBuiltinTool(original)
	if err != nil {
		t.Fatal(err)
	}
	original["type"] = "mutated"
	if tool.Type() != "web_search" {
		t.Fatalf("spec must be copied, got type %q", tool.Type())
	}
}

// TestBuiltinToolAccessorsAndInvoke covers the tools.Tool surface: name and
// description come from the spec's top level ("" when absent, matching
// Python's tool-name collection, base.py:2671-2678), ArgsSchema is nil, and
// Invoke always errors because builtin tools execute provider-side.
func TestBuiltinToolAccessorsAndInvoke(t *testing.T) {
	tool, err := NewBuiltinTool(map[string]any{"type": "web_search"})
	if err != nil {
		t.Fatal(err)
	}
	if tool.Name() != "" || tool.Description() != "" || tool.ArgsSchema() != nil {
		t.Fatalf("accessors: %q %q %v", tool.Name(), tool.Description(), tool.ArgsSchema())
	}
	named, err := NewBuiltinTool(map[string]any{
		"type": "namespace", "name": "crm", "description": "CRM tools.",
	})
	if err != nil {
		t.Fatal(err)
	}
	if named.Name() != "crm" || named.Description() != "CRM tools." {
		t.Fatalf("named accessors: %q %q", named.Name(), named.Description())
	}
	if _, err := tool.Invoke(t.Context(), nil); err == nil {
		t.Fatal("Invoke must error: builtin tools run provider-side")
	}
}

// TestBuiltinToolPassthroughResponsesAPI ports test_tool_search_passthrough,
// test_apply_patch_passthrough, and test_namespace_passthrough
// (test_base.py:5283-5367): builtin tool specs bind verbatim onto the
// Responses API tools array — nested namespace tools included — instead of
// being converted to function tools.
func TestBuiltinToolPassthroughResponsesAPI(t *testing.T) {
	namespace := map[string]any{
		"type":        "namespace",
		"name":        "crm",
		"description": "CRM tools.",
		"tools": []any{map[string]any{
			"type":          "function",
			"name":          "list_orders",
			"description":   "List orders.",
			"defer_loading": true,
			"parameters": map[string]any{
				"type":       "object",
				"properties": map[string]any{"customer_id": map[string]any{"type": "string"}},
				"required":   []any{"customer_id"},
			},
		}},
	}
	toolSearch, err := NewBuiltinTool(map[string]any{"type": "tool_search"})
	if err != nil {
		t.Fatal(err)
	}
	namespaceTool, err := NewBuiltinTool(namespace)
	if err != nil {
		t.Fatal(err)
	}
	applyPatch, err := NewBuiltinTool(map[string]any{"type": "apply_patch"})
	if err != nil {
		t.Fatal(err)
	}

	server, got := toolChoiceServer(t, toolChoiceResponsesBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.BindTools([]tools.Tool{applyPatch, toolSearch, namespaceTool})
	if err != nil {
		t.Fatalf("BindTools: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("test")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	if _, ok := (*got)["input"]; !ok {
		t.Fatal("Responses payload must carry input, not messages")
	}
	wantTools := []any{map[string]any{"type": "apply_patch"}, map[string]any{"type": "tool_search"}, namespace}
	if !reflect.DeepEqual((*got)["tools"], wantTools) {
		t.Fatalf("tools = %v\nwant %v", (*got)["tools"], wantTools)
	}
}

// TestBuiltinToolCCShapeFlattensOnResponses ports the function-tool arm of
// _construct_responses_api_payload (base.py:4887-4894) via
// test_defer_loading_in_responses_api_payload: a CC-shaped
// {"type":"function","function":{...}} spec flattens onto the top level with
// the spec's extra top-level keys merged in.
func TestBuiltinToolCCShapeFlattensOnResponses(t *testing.T) {
	rawTool := map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "get_weather",
			"description": "Get weather.",
			"parameters": map[string]any{
				"type":       "object",
				"properties": map[string]any{"location": map[string]any{"type": "string"}},
			},
		},
		"defer_loading": true,
	}
	tool, err := NewBuiltinTool(rawTool)
	if err != nil {
		t.Fatal(err)
	}
	server, got := toolChoiceServer(t, toolChoiceResponsesBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.BindTools([]tools.Tool{tool})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("test")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	toolsList, ok := (*got)["tools"].([]any)
	if !ok || len(toolsList) != 1 {
		t.Fatalf("tools = %v", (*got)["tools"])
	}
	flattened, ok := toolsList[0].(map[string]any)
	if !ok {
		t.Fatalf("tool = %#v", toolsList[0])
	}
	if flattened["type"] != "function" || flattened["name"] != "get_weather" {
		t.Fatalf("flattened = %v", flattened)
	}
	if flattened["defer_loading"] != true {
		t.Fatalf("top-level extras must merge: %v", flattened)
	}
	if _, nested := flattened["function"]; nested {
		t.Fatalf("CC nesting must flatten on Responses: %v", flattened)
	}
	params, _ := flattened["parameters"].(map[string]any)
	if params == nil || params["type"] != "object" {
		t.Fatalf("parameters = %v", flattened["parameters"])
	}
}

// TestBuiltinToolPassthroughChatCompletions locks the CC arm: Python's CC
// payload sends bound tool dicts as-is (no builtin transformation exists on
// that path), so a builtin spec bound alongside an explicit
// WithChatCompletions rides verbatim.
func TestBuiltinToolPassthroughChatCompletions(t *testing.T) {
	webSearch, err := NewBuiltinTool(map[string]any{"type": "web_search"})
	if err != nil {
		t.Fatal(err)
	}
	server, got := toolChoiceServer(t, toolChoiceChatBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.WithChatCompletions().BindTools([]tools.Tool{webSearch})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("test")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if !reflect.DeepEqual((*got)["tools"], []any{map[string]any{"type": "web_search"}}) {
		t.Fatalf("tools = %v", (*got)["tools"])
	}
}

// TestFuncExtrasPassthrough ports test_tool_search_with_defer_loading_extras
// (test_base.py:5308-5330): a Func's extras forward only defer_loading and
// async (_TOOL_EXTRAS_PASSTHROUGH, base.py:227) onto the wire tool
// definition — top-level next to the flat Responses function fields and
// next to the nested CC descriptor.
func TestFuncExtrasPassthrough(t *testing.T) {
	weather, err := tools.NewFunc(
		"get_weather", "Get weather for a location.",
		schema.Object(map[string]schema.Schema{"location": schema.String("")}),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "sunny"}, nil
		})
	if err != nil {
		t.Fatal(err)
	}
	weather = weather.WithExtras(map[string]any{
		"defer_loading": true,
		"async":         true,
		"ignored":       "not forwarded",
	})
	toolSearch, err := NewBuiltinTool(map[string]any{"type": "tool_search"})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name            string
		chatCompletions bool
		body            string
	}{{
		name: "responses api", body: toolChoiceResponsesBody,
	}, {
		name: "chat completions api", chatCompletions: true, body: toolChoiceChatBody,
	}} {
		t.Run(tc.name, func(t *testing.T) {
			server, got := toolChoiceServer(t, tc.body)
			model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
			if tc.chatCompletions {
				model = model.WithChatCompletions()
			}
			bound, err := model.BindTools([]tools.Tool{weather, toolSearch})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("test")}); err != nil {
				t.Fatalf("Invoke: %v", err)
			}

			toolsList, ok := (*got)["tools"].([]any)
			if !ok || len(toolsList) != 2 {
				t.Fatalf("tools = %v", (*got)["tools"])
			}
			var weatherTool map[string]any
			for _, entry := range toolsList {
				m, ok := entry.(map[string]any)
				if !ok {
					continue
				}
				// Responses flattens the name; CC nests it under function.
				if m["name"] == "get_weather" {
					weatherTool = m
				}
				if fn, ok := m["function"].(map[string]any); ok && fn["name"] == "get_weather" {
					weatherTool = m
				}
			}
			if weatherTool == nil {
				t.Fatalf("get_weather tool missing: %v", toolsList)
			}
			if weatherTool["defer_loading"] != true || weatherTool["async"] != true {
				t.Fatalf("extras must forward: %v", weatherTool)
			}
			if _, present := weatherTool["ignored"]; present {
				t.Fatalf("non-passthrough extras must not forward: %v", weatherTool)
			}
			if !reflect.DeepEqual(toolsList[1], map[string]any{"type": "tool_search"}) {
				t.Fatalf("tool_search = %v", toolsList[1])
			}
			if tc.chatCompletions {
				if fn, ok := weatherTool["function"].(map[string]any); !ok || fn["name"] != "get_weather" {
					t.Fatalf("CC descriptor must stay nested: %v", weatherTool)
				}
			}
		})
	}
}

// TestImageGenerationPartialImagesRules ports base.py:4896-4911: a
// user-supplied partial_images key is rejected outright in both modes, and
// streaming injects partial_images=1 when the key is absent (non-streaming
// leaves the spec untouched). The injection copies the spec so repeated
// requests against the same bound tool stay stable.
func TestImageGenerationPartialImagesRules(t *testing.T) {
	withPartial, err := NewBuiltinTool(map[string]any{
		"type": "image_generation", "partial_images": 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	server, got := toolChoiceServer(t, toolChoiceResponsesBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.BindTools([]tools.Tool{withPartial})
	if err != nil {
		t.Fatal(err)
	}
	_, err = bound.Invoke(t.Context(), []messages.Message{messages.Human("draw")})
	if err == nil || !strings.Contains(err.Error(), "partial_images") {
		t.Fatalf("partial_images must be rejected, got %v", err)
	}
	if _, requested := (*got)["tools"]; requested {
		t.Fatal("rejected request must not reach the wire")
	}

	bare, err := NewBuiltinTool(map[string]any{"type": "image_generation", "size": "1024x1024"})
	if err != nil {
		t.Fatal(err)
	}
	m := NewChatModel(modelconfig.WithModel("gpt-test"))
	m.boundTools = []tools.Tool{bare}
	payload, err := m.buildRequest(nil)
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	if _, present := payload.Tools[0].Raw["partial_images"]; present {
		t.Fatalf("non-streaming must not inject partial_images: %v", payload.Tools[0].Raw)
	}

	applyImageGenerationStreamDefaults(&payload)
	if payload.Tools[0].Raw["partial_images"] != 1 {
		t.Fatalf("streaming must inject partial_images=1: %v", payload.Tools[0].Raw)
	}
	if payload.Tools[0].Raw["size"] != "1024x1024" {
		t.Fatalf("injection must preserve the spec: %v", payload.Tools[0].Raw)
	}
	// The bound tool's spec itself must stay untouched (Python copies the
	// dict, base.py:4909) and a second pass must not stack another key set.
	if _, present := bare.spec["partial_images"]; present {
		t.Fatal("injection must copy, not mutate the bound spec")
	}
	applyImageGenerationStreamDefaults(&payload)
	if payload.Tools[0].Raw["partial_images"] != 1 {
		t.Fatalf("repeated application must be stable: %v", payload.Tools[0].Raw)
	}
}

// TestBuiltinToolChoiceMapping ports bind_tools' string tool_choice
// resolution (base.py:2679-2688): a well-known builtin type forces the
// builtin itself — {"type": name} on the wire — while a name matching a
// bound tool (a named namespace here) forces that tool as a function.
func TestBuiltinToolChoiceMapping(t *testing.T) {
	namespace, err := NewBuiltinTool(map[string]any{"type": "namespace", "name": "crm"})
	if err != nil {
		t.Fatal(err)
	}

	server, got := toolChoiceServer(t, toolChoiceResponsesBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.BindToolsWithOptions(
		[]tools.Tool{namespace},
		language.BindToolsOptions{ToolChoice: language.ToolChoice("web_search")},
	)
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if choice, ok := (*got)["tool_choice"].(map[string]any); !ok || choice["type"] != "web_search" {
		t.Fatalf("tool_choice = %v, want {type:web_search}", (*got)["tool_choice"])
	}

	server2, got2 := toolChoiceServer(t, toolChoiceResponsesBody)
	model2 := NewChatModel(modelconfig.WithBaseURL(server2.URL), modelconfig.WithModel("gpt-test"))
	bound2, err := model2.BindToolsWithOptions(
		[]tools.Tool{namespace},
		language.BindToolsOptions{ToolChoice: language.ToolChoice("crm")},
	)
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound2.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	choice, ok := (*got2)["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "function" || choice["name"] != "crm" {
		t.Fatalf("tool_choice = %v, want named function crm", (*got2)["tool_choice"])
	}
}

// TestCustomToolChatCompletionsFlat locks the CC arm of custom tools: Python
// serializes them as flat {"type":"custom",...} dicts on both APIs
// (function_calling.py:564-572), never nested under "function".
func TestCustomToolChatCompletionsFlat(t *testing.T) {
	custom, err := NewCustomTool("draft", "Draft prose.", func(_ context.Context, _ string) (string, error) {
		return "ok", nil
	}, WithCustomToolFormat(map[string]any{"type": "grammar"}))
	if err != nil {
		t.Fatal(err)
	}
	server, got := toolChoiceServer(t, toolChoiceChatBody)
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	bound, err := model.WithChatCompletions().BindTools([]tools.Tool{custom})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("write")}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	want := []any{map[string]any{
		"type":        "custom",
		"name":        "draft",
		"description": "Draft prose.",
		"format":      map[string]any{"type": "grammar"},
	}}
	if !reflect.DeepEqual((*got)["tools"], want) {
		gotJSON, _ := json.Marshal((*got)["tools"])
		wantJSON, _ := json.Marshal(want)
		t.Fatalf("tools = %s\nwant %s", gotJSON, wantJSON)
	}
}
