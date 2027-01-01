package anthropic

import (
	"context"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// bindWithToolChoice binds one tool via BindToolsWithOptions against a test
// server, returning the captured request body for assertions.
func bindWithToolChoice(t *testing.T, choice language.ToolChoice) map[string]any {
	t.Helper()
	var request map[string]any
	server := newTestServer(t, &request)
	defer server.Close()

	tool, err := tools.NewFunc(
		"get_weather",
		"gets weather",
		schema.Object(map[string]schema.Schema{
			"location": schema.String("location"),
		}, "location"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "sunny"}, nil
		},
	)
	if err != nil {
		t.Fatalf("new tool: %v", err)
	}
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("m"),
	)
	bound, err := model.BindToolsWithOptions([]tools.Tool{tool}, language.BindToolsOptions{ToolChoice: choice})
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	return request
}

// TestBindToolsWithOptionsAny mirrors Python's anthropic bind_tools
// tool_choice conversion: "any" → {"type":"any"} (agent ToolStrategy forcing).
func TestBindToolsWithOptionsAny(t *testing.T) {
	request := bindWithToolChoice(t, language.ToolChoiceAny)
	choice, ok := request["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "any" {
		t.Fatalf("tool_choice: %+v", request["tool_choice"])
	}
}

// TestBindToolsWithOptionsAuto: "auto" → {"type":"auto"}.
func TestBindToolsWithOptionsAuto(t *testing.T) {
	request := bindWithToolChoice(t, language.ToolChoiceAuto)
	choice, ok := request["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "auto" {
		t.Fatalf("tool_choice: %+v", request["tool_choice"])
	}
}

// TestBindToolsWithOptionsNamedTool: a named tool → {"type":"tool","name":X}.
func TestBindToolsWithOptionsNamedTool(t *testing.T) {
	request := bindWithToolChoice(t, language.ToolChoice("get_weather"))
	choice, ok := request["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "tool" || choice["name"] != "get_weather" {
		t.Fatalf("tool_choice: %+v", request["tool_choice"])
	}
}

// TestBindToolsWithOptionsZeroOmitsToolChoice: zero-value options keep the
// BindTools contract — no tool_choice key.
func TestBindToolsWithOptionsZeroOmitsToolChoice(t *testing.T) {
	request := bindWithToolChoice(t, "")
	if _, present := request["tool_choice"]; present {
		t.Fatalf("tool_choice must be omitted for zero-value options, got %v", request["tool_choice"])
	}
}

// TestBindToolsWithOptionsNoneUnsupported: the Messages API has no "none"
// tool_choice; the adapter must fail loudly instead of silently misrouting.
func TestBindToolsWithOptionsNoneUnsupported(t *testing.T) {
	model := NewChatModel()
	_, err := model.BindToolsWithOptions(nil, language.BindToolsOptions{ToolChoice: language.ToolChoiceNone})
	if err == nil {
		t.Fatal("expected unsupported tool_choice error for \"none\"")
	}
	if !strings.Contains(err.Error(), "none") {
		t.Fatalf("error should mention the unsupported mode: %v", err)
	}
}

// bindThinkingWithToolChoice binds one tool against a test server on a
// thinking-enabled model, returning the captured request body — the fixture
// shape of test_bind_tools_drops_forced_tool_choice_when_thinking_enabled
// (test_chat_models.py:6039-6094).
func bindThinkingWithToolChoice(
	t *testing.T,
	thinking map[string]any,
	choice language.ToolChoice,
) map[string]any {
	t.Helper()
	var request map[string]any
	server := newTestServer(t, &request)
	defer server.Close()

	tool, err := tools.NewFunc(
		"get_weather",
		"gets weather",
		schema.Object(map[string]schema.Schema{
			"location": schema.String("location"),
		}, "location"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "sunny"}, nil
		},
	)
	if err != nil {
		t.Fatalf("new tool: %v", err)
	}
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("m"),
	).WithThinking(thinking)
	bound, err := model.BindToolsWithOptions([]tools.Tool{tool}, language.BindToolsOptions{ToolChoice: choice})
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	return request
}

// pythonBindToolsThinkingDropWarning is Python's bind_tools dropping warning
// verbatim (chat_models.py:3235-3241), spelled out here so the test fails if
// the adapter's copy ever drifts from the Python wording (the Go slog
// emission adds the repo's "anthropic: " prefix; the wording after it must
// match exactly).
const pythonBindToolsThinkingDropWarning = "tool_choice is forced but thinking is enabled. The Anthropic " +
	"API does not support forced tool use with thinking. " +
	"Dropping tool_choice to avoid an API error. Tool calls are " +
	"not guaranteed. Consider disabling thinking or adjusting " +
	"your prompt to ensure the tool is called."

// TestBindToolsDropsForcedToolChoiceWhenThinkingEnabled ports
// test_bind_tools_drops_forced_tool_choice_when_thinking_enabled
// (test_chat_models.py:6039-6094, regression #35539): the Messages API
// rejects forced tool use with thinking ("Thinking may not be enabled when
// tool_choice forces tool use."), so "any" and a named tool are dropped
// with the warning while "auto" passes through silently. Python's dict
// forms ({"type":"any"} / {"type":"tool","name":...}) reach Go as the same
// core ToolChoice strings, so the three core spellings cover the matrix.
func TestBindToolsDropsForcedToolChoiceWhenThinkingEnabled(t *testing.T) {
	thinking := map[string]any{"type": "enabled", "budget_tokens": 5000}

	t.Run("any dropped with warning", func(t *testing.T) {
		logs := captureAnthropicWarnings(t)
		request := bindThinkingWithToolChoice(t, thinking, language.ToolChoiceAny)
		if _, has := request["tool_choice"]; has {
			t.Fatalf("tool_choice = %#v, want dropped", request["tool_choice"])
		}
		if !strings.Contains(logs.String(), pythonBindToolsThinkingDropWarning) {
			t.Fatalf("drop must warn the Python warning verbatim, got: %s", logs.String())
		}
	})

	t.Run("named tool dropped with warning", func(t *testing.T) {
		logs := captureAnthropicWarnings(t)
		request := bindThinkingWithToolChoice(t, thinking, language.ToolChoice("get_weather"))
		if _, has := request["tool_choice"]; has {
			t.Fatalf("tool_choice = %#v, want dropped", request["tool_choice"])
		}
		if !strings.Contains(logs.String(), pythonBindToolsThinkingDropWarning) {
			t.Fatalf("drop must warn the Python warning verbatim, got: %s", logs.String())
		}
	})

	t.Run("auto kept without warning", func(t *testing.T) {
		logs := captureAnthropicWarnings(t)
		request := bindThinkingWithToolChoice(t, thinking, language.ToolChoiceAuto)
		choice, ok := request["tool_choice"].(map[string]any)
		if !ok || choice["type"] != "auto" {
			t.Fatalf("tool_choice: %+v, want {type: auto} kept", request["tool_choice"])
		}
		if strings.Contains(logs.String(), "thinking is enabled") {
			t.Fatalf("auto must not warn, got: %s", logs.String())
		}
	})
}

// TestBindToolsKeepsForcedToolChoiceWhenThinkingDisabled ports
// test_bind_tools_keeps_forced_tool_choice_when_thinking_disabled
// (test_chat_models.py:6189-6196): without thinking, a forced choice passes
// through to the wire.
func TestBindToolsKeepsForcedToolChoiceWhenThinkingDisabled(t *testing.T) {
	logs := captureAnthropicWarnings(t)
	request := bindThinkingWithToolChoice(t,
		map[string]any{"type": "disabled"}, language.ToolChoiceAny)
	choice, ok := request["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "any" {
		t.Fatalf("tool_choice: %+v, want {type: any} kept", request["tool_choice"])
	}
	if strings.Contains(logs.String(), "thinking is enabled") {
		t.Fatalf("a disabled thinking must not warn, got: %s", logs.String())
	}
}
