package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
)

// TestInvokeStructured_FunctionCalling mirrors Python's default
// with_structured_output(method="function_calling") (chat_models.py:1938,2050):
// the model is forced to call a single tool whose input schema IS the requested
// schema, and InvokeStructured returns a message whose Content is the JSON of
// the tool_use input args.
func TestInvokeStructured_FunctionCalling(t *testing.T) {
	// The server captures the request and asserts tool_choice forces the
	// synthesized tool, then returns a tool_use content block.
	var gotToolChoice any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request body: %v", err)
		}
		gotToolChoice = body["tool_choice"]
		// Echo the model_provider tag so ResponseMetadata carries it.
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":    "msg_1",
			"type":  "message",
			"role":  "assistant",
			"model": "claude-sonnet-4-5",
			"content": []map[string]any{
				{
					"type":  "tool_use",
					"id":    "toolu_1",
					"name":  "weather_schema",
					"input": map[string]any{"condition": "sunny", "temperature": 72},
				},
			},
			"stop_reason": "tool_use",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
		})
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-sonnet-4-5"),
	)

	sch := schema.Object(map[string]schema.Schema{
		"temperature": schema.String("temp"),
		"condition":   schema.String("cond"),
	}, "temperature", "condition")
	sch["title"] = "weather_schema"

	resp, err := model.InvokeStructured(t.Context(), []messages.Message{messages.Human("weather?")}, sch)
	if err != nil {
		t.Fatalf("InvokeStructured: %v", err)
	}

	// tool_choice must force the synthesized tool by name.
	tc, ok := gotToolChoice.(map[string]any)
	if !ok || tc["type"] != "tool" || tc["name"] != "weather_schema" {
		t.Fatalf("tool_choice mismatch: %#v", gotToolChoice)
	}

	// Content is the JSON of the tool_use input.
	var parsed map[string]any
	if err := json.Unmarshal([]byte(resp.Content), &parsed); err != nil {
		t.Fatalf("Content not JSON: %v (content=%q)", err, resp.Content)
	}
	if parsed["condition"] != "sunny" || parsed["temperature"] != float64(72) {
		t.Fatalf("structured content mismatch: %#v", parsed)
	}
}

// --- #42592: Opus 5.6 / Sonnet 5.6 structured output ---

// TestHasAlwaysOnThinkingAndForcedToolChoice tables the two model-family
// helpers of #42592 (_has_always_on_thinking / _supports_forced_tool_choice).
func TestHasAlwaysOnThinkingAndForcedToolChoice(t *testing.T) {
	always := map[string]bool{
		"claude-fable-5":      true,
		"claude-fable-5-2":    true,
		"claude-mythos-5-2":   true,
		"claude-opus-5-6":     true,
		"claude-opus-5-6-123": true,
		"claude-sonnet-5-6":   true,
		"claude-opus-5-5":     false, // always-thinking rejects it; forced-choice does not
		"claude-sonnet-5-5":   false,
		"claude-opus-4-8":     false,
		"claude-sonnet-4-6":   false,
		"claude-haiku-4-5":    false,
		"claude-fable-5-nope": true, // prefix match, as Python's startswith
	}
	for model, want := range always {
		if got := hasAlwaysOnThinking(model); got != want {
			t.Errorf("hasAlwaysOnThinking(%q) = %v, want %v", model, got, want)
		}
	}
	forced := map[string]bool{
		"claude-fable-5-1":  false,
		"claude-fable-5-2":  false,
		"claude-mythos-5-2": false,
		"claude-opus-5-5":   false,
		"claude-opus-5-6":   false,
		"claude-sonnet-5-5": false,
		"claude-sonnet-5-6": false,
		"claude-fable-5":    true, // the family root still accepts forcing
		"claude-opus-5":     true,
		"claude-sonnet-5":   true,
		"claude-opus-4-8":   true,
	}
	for model, want := range forced {
		if got := supportsForcedToolChoice(model); got != want {
			t.Errorf("supportsForcedToolChoice(%q) = %v, want %v", model, got, want)
		}
	}
}

// TestClaude56RejectsUnsupportedParameters ports
// test_claude_5_6_rejects_unsupported_parameters and
// test_claude_5_6_rejects_disabled_thinking_at_all_effort_levels: Opus 5.6
// and Sonnet 5.6 reject non-default sampling and disabled thinking before
// the request is sent.
func TestClaude56RejectsUnsupportedParameters(t *testing.T) {
	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		cases := []struct {
			name string
			mdl  ChatModel
			want string
		}{
			{
				name: "top_k",
				mdl:  NewChatModel(modelconfig.WithModel(model), WithTopK(5)),
				want: "`top_k` is not supported for " + model,
			},
			{
				name: "top_p",
				mdl:  NewChatModel(modelconfig.WithModel(model), WithTopP(0.9)),
				want: "`top_p` is not supported for " + model + " at non-default values",
			},
			{
				name: "temperature",
				mdl:  NewChatModel(modelconfig.WithModel(model), modelconfig.WithTemperature(0.5)),
				want: "`temperature` is not supported for " + model + " at non-default values",
			},
			{
				name: "thinking_disabled",
				mdl:  NewChatModel(modelconfig.WithModel(model)).WithThinking(map[string]any{"type": "disabled"}),
				want: "`thinking={\"type\": \"disabled\"}` is not supported for " + model,
			},
		}
		for _, tc := range cases {
			t.Run(model+"/"+tc.name, func(t *testing.T) {
				_, err := tc.mdl.Invoke(context.Background(), nil)
				if err == nil {
					t.Fatal("Invoke succeeded, want a validation error")
				}
				if !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("error = %q, want it to contain %q", err.Error(), tc.want)
				}
			})
		}
	}
}

// TestClaude56StripsDefaultSamplingParams ports
// test_claude_5_6_strips_default_sampling_params: the assembled payload for
// Opus 5.6 / Sonnet 5.6 carries no temperature or top_p even at their
// defaults.
func TestClaude56StripsDefaultSamplingParams(t *testing.T) {
	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		var body map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode request body: %v", err)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "msg_1", "type": "message", "role": "assistant", "model": model,
				"content":     []map[string]any{{"type": "text", "text": "hi"}},
				"stop_reason": "end_turn",
				"usage":       map[string]any{"input_tokens": 1, "output_tokens": 1},
			})
		}))
		defer server.Close()

		m := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithAPIKey("test-key"),
			modelconfig.WithModel(model),
			modelconfig.WithTemperature(1), // the API default: still stripped
			WithTopP(1),
		)
		if _, err := m.Invoke(context.Background(), []messages.Message{messages.Human("hi")}); err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		for _, key := range []string{"temperature", "top_p", "top_k"} {
			if _, ok := body[key]; ok {
				t.Errorf("%s: payload carries %q, want it stripped", model, key)
			}
		}
	}
}

// TestInvokeStructuredSkipsForcedToolChoiceOnClaude56 ports the #42592 gate:
// on models that reject forced tool_choice the synthesized tool is bound
// without forcing, and a response without tool calls raises the thinking
// admonition instead of the generic no-tool-call error.
func TestInvokeStructuredSkipsForcedToolChoiceOnClaude56(t *testing.T) {
	var gotToolChoice any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request body: %v", err)
		}
		gotToolChoice = body["tool_choice"]
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
			"content": []map[string]any{
				{"type": "tool_use", "id": "toolu_1", "name": "weather_schema",
					"input": map[string]any{"condition": "sunny", "temperature": 72}},
			},
			"stop_reason": "tool_use",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
		})
	}))
	defer server.Close()

	m := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-opus-5-6"),
	)
	out, err := m.InvokeStructured(context.Background(),
		[]messages.Message{messages.Human("weather?")},
		schema.Object(map[string]schema.Schema{
			"temperature": schema.String("temp"),
			"condition":   schema.String("cond"),
		}, "temperature", "condition"))
	if err != nil {
		t.Fatalf("InvokeStructured: %v", err)
	}
	if gotToolChoice != nil {
		t.Fatalf("tool_choice = %v, want none (the model rejects forcing)", gotToolChoice)
	}
	var data map[string]any
	if err := json.Unmarshal([]byte(out.Content), &data); err != nil {
		t.Fatalf("decode structured output: %v", err)
	}
	if data["condition"] != "sunny" {
		t.Fatalf("condition = %v, want sunny", data["condition"])
	}
}

// TestInvokeStructuredRaisesOnSchemaEnforcementFailure ports
// test_with_structured_output_raises_on_schema_enforcement_failure (and the
// without-tool-call variant): a stop_reason of schema_enforcement_failed
// discards the response — whether or not its tool input still parses.
func TestInvokeStructuredRaisesOnSchemaEnforcementFailure(t *testing.T) {
	cases := []struct {
		name    string
		content []map[string]any
	}{
		{
			name: "with_tool_call",
			content: []map[string]any{
				{"type": "tool_use", "id": "toolu_1", "name": "weather_schema",
					"input": map[string]any{"condition": "sunny"}},
			},
		},
		{
			name:    "without_tool_call",
			content: []map[string]any{{"type": "text", "text": "nope"}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
					"content":     tc.content,
					"stop_reason": "schema_enforcement_failed",
					"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
				})
			}))
			defer server.Close()

			m := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithAPIKey("test-key"),
				modelconfig.WithModel("claude-sonnet-4-5"),
			)
			_, err := m.InvokeStructured(context.Background(),
				[]messages.Message{messages.Human("weather?")},
				schema.Object(map[string]schema.Schema{
					"condition": schema.String("cond"),
				}, "condition", "condition"))
			if err == nil {
				t.Fatal("InvokeStructured succeeded, want a schema enforcement error")
			}
			var parserErr *lcerrors.OutputParserException
			if !errors.As(err, &parserErr) {
				t.Fatalf("error = %T (%v), want *lcerrors.OutputParserException", err, err)
			}
			if !strings.Contains(err.Error(), "stop_reason='schema_enforcement_failed'") {
				t.Fatalf("error = %q, want it to name the stop reason", err.Error())
			}
		})
	}
}

// TestInvokeStructuredSkipsForceWhenThinkingEnabled covers the other half of
// the #42592 gate: a model that accepts forcing still binds the tool
// unforced when thinking is enabled or adaptive, because the API rejects
// forced tool calls then.
func TestInvokeStructuredSkipsForceWhenThinkingEnabled(t *testing.T) {
	for _, thinkingType := range []string{"enabled", "adaptive"} {
		t.Run(thinkingType, func(t *testing.T) {
			var gotToolChoice any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode request body: %v", err)
				}
				gotToolChoice = body["tool_choice"]
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5",
					"content": []map[string]any{
						{"type": "tool_use", "id": "toolu_1", "name": "weather_schema",
							"input": map[string]any{"condition": "sunny"}},
					},
					"stop_reason": "tool_use",
					"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
				})
			}))
			defer server.Close()

			m := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithAPIKey("test-key"),
				modelconfig.WithModel("claude-sonnet-4-5"),
			).WithThinking(map[string]any{"type": thinkingType})
			out, err := m.InvokeStructured(context.Background(),
				[]messages.Message{messages.Human("weather?")},
				schema.Object(map[string]schema.Schema{
					"condition": schema.String("cond"),
				}, "condition", "condition"))
			if err != nil {
				t.Fatalf("InvokeStructured: %v", err)
			}
			if gotToolChoice != nil {
				t.Fatalf("tool_choice = %v, want none (thinking is active)", gotToolChoice)
			}
			if !strings.Contains(out.Content, "sunny") {
				t.Fatalf("content = %q, want the tool input JSON", out.Content)
			}
		})
	}
}

// TestInvokeStructuredRefusalWinsOnTheUnforcedPath pins the ordering on the
// unforced path: a refusal surfaces as ModelRefusalError, not the thinking
// admonition (Python #41715's "refusal semantics win", carried into #42592's
// no-tool-call gate).
func TestInvokeStructuredRefusalWinsOnTheUnforcedPath(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
			"content": []map[string]any{
				{"type": "text", "text": "I can't help with that."},
			},
			"stop_reason": "refusal",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
		})
	}))
	defer server.Close()

	m := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-opus-5-6"),
	)
	_, err := m.InvokeStructured(context.Background(),
		[]messages.Message{messages.Human("weather?")},
		schema.Object(map[string]schema.Schema{
			"condition": schema.String("cond"),
		}, "condition", "condition"))
	if err == nil {
		t.Fatal("InvokeStructured succeeded, want a refusal error")
	}
	var refusal *lcerrors.ModelRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("error = %T (%v), want *lcerrors.ModelRefusalError", err, err)
	}
}

// TestInvokeStructuredAdmonitionWhenUnforcedModelReturnsNoToolCall pins the
// remaining unforced-path outcome: no tool calls and no refusal raises the
// thinking admonition as an OutputParserException.
func TestInvokeStructuredAdmonitionWhenUnforcedModelReturnsNoToolCall(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
			"content": []map[string]any{
				{"type": "text", "text": "just prose"},
			},
			"stop_reason": "end_turn",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
		})
	}))
	defer server.Close()

	m := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-opus-5-6"),
	)
	_, err := m.InvokeStructured(context.Background(),
		[]messages.Message{messages.Human("weather?")},
		schema.Object(map[string]schema.Schema{
			"condition": schema.String("cond"),
		}, "condition", "condition"))
	var parserErr *lcerrors.OutputParserException
	if !errors.As(err, &parserErr) {
		t.Fatalf("error = %T (%v), want *lcerrors.OutputParserException", err, err)
	}
	if !strings.Contains(err.Error(), "structured output via forced tool calling") {
		t.Fatalf("error = %q, want the thinking admonition", err.Error())
	}
}
