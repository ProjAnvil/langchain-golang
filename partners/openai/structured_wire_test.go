package openai

// Wire-level tests for the remaining work-item surfaces: the
// function_calling bind assertions (tool_choice=<tool name>,
// parallel_tool_calls=false, the strict tri-state, disabled_params
// filtering), the InvokeStructuredStrict agents-hint serialization on both
// API paths, the Responses parsed collection (invoke + stream + the
// structured-output priority), BindStructuredOutput's model-name fallback,
// and BindModelSettings' response_format consumption.

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
)

// ccToolCallBody is a Chat Completions completion answering through a tool
// call named name with the given arguments JSON.
func ccToolCallBody(name, args string) string {
	return fmt.Sprintf(`{"id":"c1","model":"gpt-x","choices":[{"message":{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":%q,"arguments":%q}}]},"finish_reason":"tool_calls"}],"usage":{}}`,
		name, args)
}

// ccToolCallSSE streams a tool-call answer over Chat Completions SSE.
func ccToolCallSSE(name, args string) string {
	return fmt.Sprintf(
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":%q,\"arguments\":%q}}]}}]}\n\n"+
			"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
			"data: [DONE]\n\n",
		name, args)
}

// TestFunctionCallingWire pins the function_calling assembly reaching the
// Chat Completions wire (base.py:2963-2979): tool_choice=<tool name>,
// parallel_tool_calls=false, and the strict tri-state on the schema tool
// (convert_to_openai_tool, function_calling.py:480-488).
func TestFunctionCallingWire(t *testing.T) {
	for _, tc := range []struct {
		name       string
		strict     *bool
		wantKey    bool
		wantStrict any
	}{
		{"strict None → omitted", nil, false, nil},
		{"strict true", ptr(true), true, true},
		{"strict false", ptr(false), true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, got := captureServer(t, ccToolCallBody("extract", `{"answer":"42"}`))
			model := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithModel("gpt-test"),
			).WithChatCompletions()
			runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
				model, structuredoutput.Options{
					Name:   "extract",
					Schema: refusalAnswerSchema(),
					Method: structuredoutput.MethodFunctionCalling,
					// strict tri-state via the same mapping strictOptions uses
					Strict: tc.strict != nil && *tc.strict,
					StrictOverride: func() *bool {
						if tc.strict != nil && !*tc.strict {
							return tc.strict
						}
						return nil
					}(),
				})
			if err != nil {
				t.Fatalf("BindOptions: %v", err)
			}
			parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
			if err != nil {
				t.Fatalf("Invoke: %v", err)
			}
			if parsed["answer"] != "42" {
				t.Fatalf("parsed = %v", parsed)
			}

			toolChoice, ok := (*got)["tool_choice"].(map[string]any)
			if !ok {
				t.Fatalf("tool_choice = %v, want the named function dict", (*got)["tool_choice"])
			}
			fn, _ := toolChoice["function"].(map[string]any)
			if toolChoice["type"] != "function" || fn["name"] != "extract" {
				t.Fatalf("tool_choice = %v, want {type:function function:{name:extract}}", toolChoice)
			}
			if (*got)["parallel_tool_calls"] != false {
				t.Fatalf("parallel_tool_calls = %v, want false", (*got)["parallel_tool_calls"])
			}
			tools, _ := (*got)["tools"].([]any)
			if len(tools) != 1 {
				t.Fatalf("tools = %v, want the single schema tool", (*got)["tools"])
			}
			function, _ := tools[0].(map[string]any)["function"].(map[string]any)
			if function["name"] != "extract" {
				t.Fatalf("schema tool name = %v", function)
			}
			value, present := function["strict"]
			if present != tc.wantKey || value != tc.wantStrict {
				t.Fatalf("schema tool strict = (%v, %v), want (%v, %v)", value, present, tc.wantStrict, tc.wantKey)
			}
		})
	}
}

// TestFunctionCallingDisabledParamsFiltered pins the disabled_params filter
// applied at the core assembly site (base.py:2964 + 3055-3068): a nil
// configuration drops the parameter entirely; a value-list configuration
// drops only the listed value.
func TestFunctionCallingDisabledParamsFiltered(t *testing.T) {
	cases := []struct {
		name         string
		disabled     map[string]any
		wantToolChce bool
		wantParallel bool
	}{
		{"tool_choice fully disabled", map[string]any{"tool_choice": nil}, false, true},
		{"parallel_tool_calls fully disabled", map[string]any{"parallel_tool_calls": nil}, true, false},
		{"both disabled", map[string]any{"tool_choice": nil, "parallel_tool_calls": nil}, false, false},
		{"parallel_tool_calls value-matched false", map[string]any{"parallel_tool_calls": []any{false}}, true, false},
		{"unrelated param disabled", map[string]any{"logprobs": nil}, true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server, got := captureServer(t, ccToolCallBody("extract", `{"answer":"42"}`))
			model := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithModel("gpt-test"),
			).WithChatCompletions().WithDisabledParams(tc.disabled)
			runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
				model, structuredoutput.Options{
					Name:   "extract",
					Schema: refusalAnswerSchema(),
					Method: structuredoutput.MethodFunctionCalling,
				})
			if err != nil {
				t.Fatalf("BindOptions: %v", err)
			}
			if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
				t.Fatalf("Invoke: %v", err)
			}
			_, toolChoicePresent := (*got)["tool_choice"]
			if toolChoicePresent != tc.wantToolChce {
				t.Fatalf("tool_choice present = %v, want %v (wire %v)", toolChoicePresent, tc.wantToolChce, (*got)["tool_choice"])
			}
			_, parallelPresent := (*got)["parallel_tool_calls"]
			if parallelPresent != tc.wantParallel {
				t.Fatalf("parallel_tool_calls present = %v, want %v", parallelPresent, tc.wantParallel)
			}
		})
	}
}

// TestFilterDisabledParams pins the interface directly (base.py:3055-3068
// semantics): nil disables the parameter, a list disables the listed values,
// and untouched parameters pass through.
func TestFilterDisabledParams(t *testing.T) {
	model := NewChatModel(modelconfig.WithModel("gpt-test"))
	noParallel := false
	yesParallel := true

	if got := model.FilterDisabledParams(language.BindToolsOptions{ToolChoice: "extract", ParallelToolCalls: &noParallel}); got.ToolChoice != "extract" || got.ParallelToolCalls != &noParallel {
		t.Fatalf("no disabled params: %+v", got)
	}

	all := model.WithDisabledParams(map[string]any{"tool_choice": nil, "parallel_tool_calls": nil})
	got := all.FilterDisabledParams(language.BindToolsOptions{ToolChoice: "extract", ParallelToolCalls: &noParallel})
	if got.ToolChoice != "" || got.ParallelToolCalls != nil {
		t.Fatalf("fully disabled: %+v", got)
	}

	values := model.WithDisabledParams(map[string]any{
		"tool_choice":         []any{"extract", "other"},
		"parallel_tool_calls": []any{false},
	})
	if got := values.FilterDisabledParams(language.BindToolsOptions{ToolChoice: "extract", ParallelToolCalls: &noParallel}); got.ToolChoice != "" || got.ParallelToolCalls != nil {
		t.Fatalf("value-matched: %+v", got)
	}
	if got := values.FilterDisabledParams(language.BindToolsOptions{ToolChoice: "unmatched", ParallelToolCalls: &noParallel}); got.ToolChoice != "unmatched" {
		t.Fatalf("unmatched tool_choice must survive: %+v", got)
	}
	if got := values.FilterDisabledParams(language.BindToolsOptions{ToolChoice: "extract", ParallelToolCalls: &yesParallel}); got.ParallelToolCalls != &yesParallel {
		t.Fatalf("unmatched parallel value must survive: %+v", got)
	}
}

// TestInvokeStructuredStrictAgentsHint pins the agents strict=True channel
// (factory.py:1470-1473) on both API paths: the hint lands verbatim on Chat
// Completions and is downgraded to an explicit false on the Responses API
// (Python's Responses OpenAI never receives the agents' strict=True; the
// json_schema default resolves None → False, base.py:4604-4611).
func TestInvokeStructuredStrictAgentsHint(t *testing.T) {
	t.Run("chat completions honors the hint", func(t *testing.T) {
		server, got := captureServer(t, ccAnswerBody())
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions()
		if _, err := model.InvokeStructuredStrict(t.Context(),
			[]messages.Message{messages.Human("hi")}, refusalAnswerSchema(), ptr(true)); err != nil {
			t.Fatalf("InvokeStructuredStrict: %v", err)
		}
		nested := wireJSONSchema(t, got)
		if nested["strict"] != true {
			t.Fatalf("CC strict = %v, want true (agents hint)", nested["strict"])
		}
	})
	t.Run("responses downgrades the hint to explicit false", func(t *testing.T) {
		server, got := captureServer(t, responsesParsedBody())
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		if _, err := model.InvokeStructuredStrict(t.Context(),
			[]messages.Message{messages.Human("hi")}, refusalAnswerSchema(), ptr(true)); err != nil {
			t.Fatalf("InvokeStructuredStrict: %v", err)
		}
		format := wireTextFormat(t, got)
		if format["strict"] != false {
			t.Fatalf("Responses strict = %v, want explicit false", format["strict"])
		}
	})
	t.Run("nil hint serializes explicit false on both paths", func(t *testing.T) {
		ccServer, ccGot := captureServer(t, ccAnswerBody())
		if _, err := NewChatModel(
			modelconfig.WithBaseURL(ccServer.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions().InvokeStructuredStrict(t.Context(),
			[]messages.Message{messages.Human("hi")}, refusalAnswerSchema(), nil); err != nil {
			t.Fatalf("InvokeStructuredStrict: %v", err)
		}
		if nested := wireJSONSchema(t, ccGot); nested["strict"] != false {
			t.Fatalf("CC strict = %v, want explicit false", nested["strict"])
		}

		respServer, respGot := captureServer(t, responsesParsedBody())
		if _, err := NewChatModel(
			modelconfig.WithBaseURL(respServer.URL),
			modelconfig.WithModel("gpt-test"),
		).InvokeStructuredStrict(t.Context(),
			[]messages.Message{messages.Human("hi")}, refusalAnswerSchema(), nil); err != nil {
			t.Fatalf("InvokeStructuredStrict: %v", err)
		}
		if format := wireTextFormat(t, respGot); format["strict"] != false {
			t.Fatalf("Responses strict = %v, want explicit false", format["strict"])
		}
	})
}

// wireJSONSchema extracts response_format.json_schema from a captured Chat
// Completions request.
func wireJSONSchema(t *testing.T, got *map[string]any) map[string]any {
	t.Helper()
	format, ok := (*got)["response_format"].(map[string]any)
	if !ok {
		t.Fatalf("response_format = %v", (*got)["response_format"])
	}
	nested, ok := format["json_schema"].(map[string]any)
	if !ok || format["type"] != "json_schema" {
		t.Fatalf("json_schema = %v", format)
	}
	return nested
}

// wireTextFormat extracts text.format from a captured Responses request.
func wireTextFormat(t *testing.T, got *map[string]any) map[string]any {
	t.Helper()
	text, ok := (*got)["text"].(map[string]any)
	if !ok {
		t.Fatalf("text = %v", (*got)["text"])
	}
	format, ok := text["format"].(map[string]any)
	if !ok {
		t.Fatalf("text.format = %v", text["format"])
	}
	return format
}

// --- parsed collection ---

// responsesParsedBody is a Responses payload whose output_text part carries
// a structured-output parsed object (the client.responses.parse endpoint
// shape, base.py:5558-5559).
func responsesParsedBody() string {
	return `{"id":"resp-1","model":"gpt-x","output":[{"type":"message","role":"assistant",` +
		`"content":[{"type":"output_text","text":"{\"answer\":\"from text\"}","parsed":{"answer":"42"}}]}],"usage":{}}`
}

func TestToMessageCollectsParsed(t *testing.T) {
	var payload responsePayload
	if err := json.Unmarshal([]byte(responsesParsedBody()), &payload); err != nil {
		t.Fatal(err)
	}
	msg := payload.toMessage()
	parsed, ok := msg.AdditionalKwargs["parsed"].(map[string]any)
	if !ok {
		t.Fatalf("additional_kwargs parsed = %v", msg.AdditionalKwargs)
	}
	if parsed["answer"] != "42" {
		t.Fatalf("parsed = %v", parsed)
	}
}

// TestStreamFinalChunkCarriesParsed pins the stream-side collection: the
// response.completed terminal chunk carries the assembled message's parsed
// object (base.py:6071-6072).
func TestStreamFinalChunkCarriesParsed(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			`data: {"type":"response.output_text.delta","delta":"{\"answer\":"}`+"\n\n"+
				`data: {"type":"response.output_text.delta","delta":"\"42\"}"}`+"\n\n"+
				`data: {"type":"response.completed","response":{"id":"resp-1","model":"gpt-x",`+
				`"output":[{"type":"message","role":"assistant","content":[{"type":"output_text",`+
				`"text":"{\"answer\":\"42\"}","parsed":{"answer":"42"}}]}],"usage":{}}}`+"\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	var last messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		last = chunk
	}
	parsed, ok := last.AdditionalKwargs["parsed"].(map[string]any)
	if !ok {
		t.Fatalf("final chunk parsed = %v", last.AdditionalKwargs)
	}
	if parsed["answer"] != "42" {
		t.Fatalf("parsed = %v", parsed)
	}
}

// TestStructuredOutputPrefersParsedOverText pins the core T-struct split
// reading this adapter's collection: AdditionalKwargs["parsed"] wins over the
// text (base.py:4629-4643 — the provider-validated object skips text
// parsing). The text here disagrees with the parsed object; the parsed value
// must win.
func TestStructuredOutputPrefersParsedOverText(t *testing.T) {
	server, _ := captureServer(t, responsesParsedBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	runnable, err := structuredoutput.BindOptions[ChatModel, refusalAnswer](
		model, structuredoutput.Options{
			Schema: refusalAnswerSchema(),
			Method: structuredoutput.MethodJSONSchema,
		})
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if parsed.Answer != "42" {
		t.Fatalf("parsed = %+v, want the parsed object (42), not the text (from text)", parsed)
	}
}

// --- BindStructuredOutput model-name fallback ---

// TestBindStructuredOutputModelNameFallback pins base.py:2935-2945: a model
// name predating the Structured Outputs API (gpt-3*, gpt-4-*, exactly gpt-4)
// warns and rewrites method=json_schema to function_calling; gpt-4o (which
// supports it) keeps json_schema.
func TestBindStructuredOutputModelNameFallback(t *testing.T) {
	for _, tc := range []struct {
		model    string
		fallback bool
	}{
		{"gpt-3.5-turbo", true},
		{"gpt-4", true},
		{"gpt-4-1106-preview", true},
		{"gpt-4o", false},
		{"gpt-4o-mini", false},
		{"gpt-4.1", false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			// The fallback path answers through a tool call; the json_schema
			// path answers through constrained text.
			body := ccAnswerBody()
			if tc.fallback {
				body = ccToolCallBody("RefusalSchema", `{"answer":"42"}`)
			}
			server, got := captureServer(t, body)
			model := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithModel(tc.model),
			).WithChatCompletions()
			runnable, err := BindStructuredOutput[ChatModel, map[string]any](model, structuredoutput.Options{
				Schema: refusalAnswerSchema(),
				Method: structuredoutput.MethodJSONSchema,
			})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
				t.Fatalf("Invoke: %v", err)
			}
			_, responseFormat := (*got)["response_format"]
			_, tools := (*got)["tools"].([]any)
			if tc.fallback {
				if responseFormat {
					t.Fatalf("model %s must fall back to function_calling (no response_format): %v", tc.model, (*got)["response_format"])
				}
				if !tools {
					t.Fatalf("model %s must bind the schema tool", tc.model)
				}
			} else if !responseFormat {
				t.Fatalf("model %s must keep json_schema response_format", tc.model)
			}
		})
	}
}

// TestIncompatibleStructuredModel unit-pins the name pattern.
func TestIncompatibleStructuredModel(t *testing.T) {
	for name, want := range map[string]bool{
		"gpt-3.5-turbo": true,
		"gpt-3":         true,
		"gpt-4":         true,
		"gpt-4-turbo":   true,
		"gpt-4o":        false,
		"gpt-4.1":       false,
		"o3":            false,
		"":              false,
	} {
		if got := incompatibleStructuredModel(name); got != want {
			t.Errorf("incompatibleStructuredModel(%q) = %v, want %v", name, got, want)
		}
	}
}

// --- BindModelSettings response_format ---

// TestBindModelSettingsResponseFormat pins the "response_format" consumption:
// the agents ProviderStrategy wrapper shape unwraps into the structured
// output binding (base.py:2766-2779) and a bare schema dict derives its name
// from the title, both serialized as text.format json_schema with the strict
// tri-state (base.py:4604-4611).
func TestBindModelSettingsResponseFormat(t *testing.T) {
	inner := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"answer": map[string]any{"type": "string"},
		},
		"required": []any{"answer"},
	}

	t.Run("agents wrapper shape", func(t *testing.T) {
		server, got := captureServer(t, responsesParsedBody())
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		bound, err := model.BindModelSettings(map[string]any{
			"response_format": map[string]any{
				"type": "json_schema",
				"json_schema": map[string]any{
					"name":   "Answer",
					"schema": inner,
					"strict": true,
				},
			},
		})
		if err != nil {
			t.Fatalf("BindModelSettings: %v", err)
		}
		if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		format := wireTextFormat(t, got)
		if format["name"] != "Answer" || format["strict"] != true {
			t.Fatalf("text.format = %v, want {name:Answer strict:true}", format)
		}
	})

	t.Run("bare schema derives name from title, strict false explicit", func(t *testing.T) {
		server, got := captureServer(t, responsesParsedBody())
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		bare := map[string]any{
			"title":  "Bare",
			"type":   "object",
			"strict": false,
		}
		bound, err := model.BindModelSettings(map[string]any{"response_format": bare})
		if err != nil {
			t.Fatalf("BindModelSettings: %v", err)
		}
		if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		format := wireTextFormat(t, got)
		if format["name"] != "Bare" {
			t.Fatalf("text.format name = %v, want Bare (schema title)", format)
		}
		if _, present := format["strict"]; !present {
			t.Fatalf("text.format strict must be explicit, got %v", format)
		}
	})

	t.Run("no strict anywhere resolves None → explicit false", func(t *testing.T) {
		server, got := captureServer(t, responsesParsedBody())
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		)
		bound, err := model.BindModelSettings(map[string]any{
			"response_format": map[string]any{
				"type": "json_schema",
				"json_schema": map[string]any{
					"name":   "Answer",
					"schema": inner,
				},
			},
		})
		if err != nil {
			t.Fatalf("BindModelSettings: %v", err)
		}
		if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
			t.Fatalf("Invoke: %v", err)
		}
		if format := wireTextFormat(t, got); format["strict"] != false {
			t.Fatalf("text.format strict = %v, want explicit false", format["strict"])
		}
	})
}
