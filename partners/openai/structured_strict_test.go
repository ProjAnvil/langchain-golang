package openai

// Ports of the structured-output strict / refusal / streaming tests from
// partners/openai/tests/unit_tests/chat_models/test_base.py:
//
//   - test_with_structured_output (:1202-1220, schema×method×include_raw×strict
//     parameter matrix — construction only),
//   - test_structured_output_strict (:1626-1643, strict True/None × method),
//     extended with the dual-flag wire serialization assertions
//     (CC None → explicit false, CC legacy false → omitted, Responses always
//     explicit),
//   - test_openai_refusal_error_is_model_refusal_error (:6304-6310),
//   - the refusal / content_filter / partial-JSON streaming block
//     (:6318-6472),
// plus the function_calling wire assertions, the tool-call-abort single
// zero-value chunk case, the InvokeStructuredStrict agents-hint cases, the
// parsed collection, BindStructuredOutput's model-name fallback, and
// BindModelSettings' response_format consumption.

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
)

// refusalAnswerSchema is _RefusalSchema.model_json_schema() (test_base.py:
// 6231-6233): {"title": ..., "type": "object", "properties": {"answer"...},
// "required": ["answer"], "strict": true} — the strict key omitted here
// because Go derives it from the explicit channel.
func refusalAnswerSchema() schema.Schema {
	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("The answer"),
	}, "answer")
	sch["title"] = "RefusalSchema"
	return sch
}

type refusalAnswer struct {
	Answer string `json:"answer"`
}

// strictOptions maps Python's strict tri-state onto structuredoutput.Options:
// nil = strict=None, non-nil = the explicit hint.
func strictOptions(method structuredoutput.Method, strict *bool) structuredoutput.Options {
	opts := structuredoutput.Options{
		Schema: refusalAnswerSchema(),
		Method: method,
	}
	if strict != nil {
		if *strict {
			opts.Strict = true
		} else {
			opts.StrictOverride = strict
		}
	}
	return opts
}

// bindStructuredOutputMatrix is the generic body of the ported
// test_with_structured_output / test_structured_output_strict matrices: the
// binding must construct for every (T, method, include_raw, strict)
// combination (Python's tests assert construction only; json_mode cells run
// with strict=None because Python's test rewrites it before calling,
// test_base.py:1214-1215).
func bindStructuredOutputMatrix[T any](t *testing.T, method structuredoutput.Method, includeRaw, strictNilMeansNone bool, strict *bool) {
	t.Helper()
	opts := strictOptions(method, strict)
	model := NewChatModel(modelconfig.WithModel("gpt-4.1"))
	if includeRaw {
		if _, err := structuredoutput.BindOptionsWithRaw[ChatModel, T](model, opts); err != nil {
			t.Fatalf("BindOptionsWithRaw(method=%s strict=%v): %v", method, strict, err)
		}
		return
	}
	if _, err := structuredoutput.BindOptions[ChatModel, T](model, opts); err != nil {
		t.Fatalf("BindOptions(method=%s strict=%v): %v", method, strict, err)
	}
}

// TestWithStructuredOutputMatrix ports test_base.py:1202-1220: the full
// schema-kind (typed vs dict) × method × include_raw × strict parameter
// matrix constructs without error. strict=False with json_mode is excluded
// (the Python test forces strict=None there).
func TestWithStructuredOutputMatrix(t *testing.T) {
	methods := []structuredoutput.Method{
		structuredoutput.MethodJSONSchema,
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONMode,
	}
	stricts := []*bool{nil, ptr(true), ptr(false)}
	for _, method := range methods {
		for _, includeRaw := range []bool{true, false} {
			for _, strict := range stricts {
				if method == structuredoutput.MethodJSONMode && strict != nil {
					continue // test_base.py:1214-1215
				}
				t.Run(fmt.Sprintf("%s/raw=%v/strict=%v", method, includeRaw, strict), func(t *testing.T) {
					bindStructuredOutputMatrix[refusalAnswer](t, method, includeRaw, true, strict)
					bindStructuredOutputMatrix[map[string]any](t, method, includeRaw, true, strict)
				})
			}
		}
	}
}

// TestStructuredOutputStrictMatrix ports test_base.py:1626-1643
// (test_structured_output_strict): strict=True/None over
// function_calling/json_schema with both a typed and a dict schema.
func TestStructuredOutputStrictMatrix(t *testing.T) {
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONSchema,
	} {
		for _, strict := range []*bool{ptr(true), nil} {
			t.Run(fmt.Sprintf("%s/strict=%v", method, strict), func(t *testing.T) {
				bindStructuredOutputMatrix[refusalAnswer](t, method, false, true, strict)
				bindStructuredOutputMatrix[refusalAnswer](t, method, true, true, strict)
				bindStructuredOutputMatrix[map[string]any](t, method, false, true, strict)
			})
		}
	}
}

// --- Dual-flag strict wire serialization (CC vs Responses) ---

// TestChatCompletionsStrictTriStateSerialization pins the Chat Completions
// json_schema strict shapes by channel (buildChatCompletionsRequest):
//
//   - tri-state channel (WithStructuredOutputStrict): every state explicit —
//     None → strict:false (base.py:4604-4611 resolves None → False),
//     true → true, false → false;
//   - legacy channel (WithStructuredOutput): unchanged — true written,
//     false omitted.
func TestChatCompletionsStrictTriStateSerialization(t *testing.T) {
	model := func(strict *bool) ChatModel {
		return NewChatModel(modelconfig.WithModel("gpt-4.1")).
			WithChatCompletions().
			WithStructuredOutputStrict("answer", refusalAnswerSchema(), strict)
	}
	for _, tc := range []struct {
		name      string
		strict    *bool
		wantKey   bool
		wantValue any
	}{
		{"tri-state None → explicit false", nil, true, false},
		{"tri-state true", ptr(true), true, true},
		{"tri-state false", ptr(false), true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			request, err := model(tc.strict).buildChatCompletionsRequest([]messages.Message{messages.Human("hi")})
			if err != nil {
				t.Fatalf("buildChatCompletionsRequest: %v", err)
			}
			nested, ok := request.ResponseFormat["json_schema"].(map[string]any)
			if !ok {
				t.Fatalf("response_format = %v, want json_schema", request.ResponseFormat)
			}
			value, present := nested["strict"]
			if present != tc.wantKey || value != tc.wantValue {
				t.Fatalf("strict = (%v, %v), want (%v, %v)", value, present, tc.wantValue, tc.wantKey)
			}
		})
	}
	// Legacy channel: true written, false omitted (unchanged shapes).
	legacy := func(strict bool) ChatModel {
		return NewChatModel(modelconfig.WithModel("gpt-4.1")).
			WithChatCompletions().
			WithStructuredOutput("answer", refusalAnswerSchema(), strict)
	}
	request, err := legacy(false).buildChatCompletionsRequest([]messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("legacy false: %v", err)
	}
	nested := request.ResponseFormat["json_schema"].(map[string]any)
	if _, present := nested["strict"]; present {
		t.Fatalf("legacy false must omit strict, got %v", nested)
	}
	request, err = legacy(true).buildChatCompletionsRequest([]messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("legacy true: %v", err)
	}
	nested = request.ResponseFormat["json_schema"].(map[string]any)
	if nested["strict"] != true {
		t.Fatalf("legacy true = %v, want true", nested["strict"])
	}
}

// TestResponsesStrictAlwaysExplicit pins the Responses text.format strict:
// always an explicit *bool — the legacy channel keeps ptr(bool) (false
// included) and the tri-state channel resolves None → explicit false
// (base.py:4604-4611).
func TestResponsesStrictAlwaysExplicit(t *testing.T) {
	triState := func(strict *bool) *bool {
		request, err := NewChatModel(modelconfig.WithModel("gpt-4.1")).
			WithStructuredOutputStrict("answer", refusalAnswerSchema(), strict).
			buildRequest([]messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("buildRequest: %v", err)
		}
		if request.Text == nil {
			t.Fatal("text config missing")
		}
		return request.Text.Format.Strict
	}
	for _, tc := range []struct {
		name   string
		strict *bool
		want   bool
	}{
		{"tri-state None → explicit false", nil, false},
		{"tri-state true", ptr(true), true},
		{"tri-state false", ptr(false), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := triState(tc.strict)
			if got == nil || *got != tc.want {
				t.Fatalf("strict = %v, want explicit %v", got, tc.want)
			}
		})
	}
	// Legacy channel: both bools explicit (恒显式).
	for _, want := range []bool{true, false} {
		request, err := NewChatModel(modelconfig.WithModel("gpt-4.1")).
			WithStructuredOutput("answer", refusalAnswerSchema(), want).
			buildRequest([]messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("legacy %v: %v", want, err)
		}
		got := request.Text.Format.Strict
		if got == nil || *got != want {
			t.Fatalf("legacy strict = %v, want explicit %v", got, want)
		}
	}
}

// --- OpenAIRefusalError ---

// TestOpenAIRefusalErrorIsModelRefusalError ports
// test_base.py:6304-6310: OpenAIRefusalError satisfies ModelRefusalError via
// errors.As, renders its text, and reports non-retryable.
func TestOpenAIRefusalErrorIsModelRefusalError(t *testing.T) {
	err := &OpenAIRefusalError{Refusal: &lcerrors.ModelRefusalError{Message: "I can't help with that."}}
	var base *lcerrors.ModelRefusalError
	if !errors.As(err, &base) {
		t.Fatal("OpenAIRefusalError must unwrap to *lcerrors.ModelRefusalError")
	}
	if !errors.Is(err, lcerrors.ErrModelRefusal) {
		t.Fatal("OpenAIRefusalError must match the ErrModelRefusal sentinel")
	}
	if err.Error() != "I can't help with that." {
		t.Fatalf("Error() = %q", err.Error())
	}
	if base.IsModelRetryable() {
		t.Fatal("ModelRefusalError must not be model-retryable")
	}
}

// captureServer returns a server echoing body and capturing the decoded
// request into got.
func captureServer(t *testing.T, body string) (*httptest.Server, *map[string]any) {
	t.Helper()
	got := map[string]any{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(server.Close)
	return server, &got
}

// ccRefusalBody is _chat_completions_result(content=None, finish_reason="stop",
// refusal="I can't help with that request.") (test_base.py:6233-6260).
func ccRefusalBody() string {
	return `{"id":"chatcmpl-1","model":"gpt-x","choices":[{"message":{"role":"assistant","content":"","refusal":"I can't help with that request."},"finish_reason":"stop"}],"usage":{}}`
}

// ccContentFilterBody is _chat_completions_result(content=None,
// finish_reason="content_filter").
func ccContentFilterBody() string {
	return `{"id":"chatcmpl-1","model":"gpt-x","choices":[{"message":{"role":"assistant","content":""},"finish_reason":"content_filter"}],"usage":{}}`
}

// ccAnswerBody is _chat_completions_result(content='{"answer": "42"}',
// finish_reason="stop") (test_base.py:6404+ / 6451+).
func ccAnswerBody() string {
	return `{"id":"chatcmpl-1","model":"gpt-x","choices":[{"message":{"role":"assistant","content":"{\"answer\": \"42\"}"},"finish_reason":"stop"}],"usage":{}}`
}

// responsesRefusalBody is _responses_result(output=_responses_refusal_output())
// (test_base.py:6263-6285).
func responsesRefusalBody() string {
	return `{"id":"resp-1","model":"gpt-x","output":[{"type":"message","role":"assistant","id":"msg_123","content":[{"type":"refusal","refusal":"I can't help with that request."}]}],"usage":{}}`
}

// responsesIncompleteContentFilterBody is _responses_result(output=[],
// incomplete_reason="content_filter").
func responsesIncompleteContentFilterBody() string {
	return `{"id":"resp-1","model":"gpt-x","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[],"usage":{}}`
}

// TestWithStructuredOutputRaisesOnChatCompletionsRefusal ports
// test_base.py:6318-6339. The provider check rides the resolved model's
// RaiseOnRefusal (structuredoutput.RefusalRaiser — the Go stand-in for
// _RefusalCheckedParser wrapping every method, base.py:4720-4745), so every
// method's core-runnable face raises the OpenAIRefusalError subclass here and
// satisfies the Python test's isinstance chain through ModelRefusalError.
func TestWithStructuredOutputRaisesOnChatCompletionsRefusal(t *testing.T) {
	// json_schema via InvokeStructured: the OpenAIRefusalError subclass with
	// the refusal text and the raw AI message.
	server, _ := captureServer(t, ccRefusalBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	_, err := model.InvokeStructured(t.Context(),
		[]messages.Message{messages.Human("Write a keylogger")}, refusalAnswerSchema())
	var refusal *OpenAIRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("want OpenAIRefusalError, got %v", err)
	}
	var base *lcerrors.ModelRefusalError
	if !errors.As(err, &base) {
		t.Fatal("OpenAIRefusalError must unwrap to ModelRefusalError")
	}
	if err.Error() != "I can't help with that request." {
		t.Fatalf("message = %q", err.Error())
	}
	if base.RawMessage == nil || base.RawMessage.Role != messages.RoleAI {
		t.Fatalf("raw message = %+v, want the AI message", base.RawMessage)
	}

	// function_calling via the core runnable: the same subclass — the core
	// parse path consults the resolved (tool-bound) model's RaiseOnRefusal.
	runnableServer, _ := captureServer(t, ccRefusalBody())
	runnable, bindErr := structuredoutput.BindOptions[ChatModel, refusalAnswer](
		NewChatModel(
			modelconfig.WithBaseURL(runnableServer.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions(),
		strictOptions(structuredoutput.MethodFunctionCalling, nil))
	if bindErr != nil {
		t.Fatalf("BindOptions: %v", bindErr)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("Write a keylogger")})
	if !errors.As(err, &refusal) {
		t.Fatalf("function_calling: want OpenAIRefusalError, got %v", err)
	}
	if !errors.As(err, &base) {
		t.Fatalf("function_calling: want ModelRefusalError base, got %v", err)
	}
}

// TestWithStructuredOutputRaisesOnContentFilter ports test_base.py:6341-6360:
// every method raises ModelRefusalError with "Model output was stopped by a
// content filter" on finish_reason=content_filter. The check runs at this
// adapter's structured-output surface (InvokeStructured / StreamStructured,
// porting _raise_on_refusal base.py:4655-4659) and through the core runnable's
// per-message RefusalRaiser consult (see the all-methods test below).
func TestWithStructuredOutputRaisesOnContentFilter(t *testing.T) {
	server, _ := captureServer(t, ccContentFilterBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	_, err := model.InvokeStructured(t.Context(),
		[]messages.Message{messages.Human("Something filtered")}, refusalAnswerSchema())
	var base *lcerrors.ModelRefusalError
	if !errors.As(err, &base) {
		t.Fatalf("want ModelRefusalError, got %v", err)
	}
	if err.Error() != "Model output was stopped by a content filter" {
		t.Fatalf("message = %q", err.Error())
	}
	var refusal *OpenAIRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("want the OpenAIRefusalError subclass, got %T", err)
	}
}

// TestWithStructuredOutputIncludeRawReportsResponsesRefusal ports
// test_base.py:6362-6378: include_raw returns the envelope with a zero
// Parsed and the refusal in ParsingError instead of raising. Divergence from
// the Python assertion: Go's core parser wrapper raises the provider-agnostic
// ModelRefusalError (not the OpenAI subclass — the partner cannot inject an
// error type into core's parse path); the subclass surface is pinned by the
// InvokeStructured tests above.
func TestWithStructuredOutputIncludeRawReportsResponsesRefusal(t *testing.T) {
	server, _ := captureServer(t, responsesRefusalBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	runnable, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptionsWithRaw: %v", err)
	}
	response, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("Write a keylogger")})
	if err != nil {
		t.Fatalf("include_raw must not raise: %v", err)
	}
	var base *lcerrors.ModelRefusalError
	if !errors.As(response.ParsingError, &base) {
		t.Fatalf("parsing_error = %v, want ModelRefusalError", response.ParsingError)
	}
	if response.Parsed != nil {
		t.Fatalf("parsed = %v, want nil", response.Parsed)
	}
}

// TestWithStructuredOutputRaisesOnResponsesContentFilter ports
// test_base.py:6381-6394: an incomplete Responses response with
// incomplete_details.reason=content_filter raises ModelRefusalError with the
// content-filter text.
func TestWithStructuredOutputRaisesOnResponsesContentFilter(t *testing.T) {
	server, _ := captureServer(t, responsesIncompleteContentFilterBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	_, err := model.InvokeStructured(t.Context(),
		[]messages.Message{messages.Human("Something filtered")}, refusalAnswerSchema())
	var base *lcerrors.ModelRefusalError
	if !errors.As(err, &base) {
		t.Fatalf("want ModelRefusalError, got %v", err)
	}
	if err.Error() != "Model output was stopped by a content filter" {
		t.Fatalf("message = %q", err.Error())
	}
}

// TestInvokeDoesNotRaiseOnRefusalOrContentFilter ports test_base.py:6412-6423:
// the plain model invoke surfaces the message, never the error.
func TestInvokeDoesNotRaiseOnRefusalOrContentFilter(t *testing.T) {
	for _, body := range []string{ccRefusalBody(), ccContentFilterBody()} {
		server, _ := captureServer(t, body)
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions()
		msg, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("plain Invoke must not raise: %v", err)
		}
		if msg.Role != messages.RoleAI {
			t.Fatalf("role = %q, want AI", msg.Role)
		}
	}
}

// TestWithStructuredOutputParsesWhenNotRefused ports test_base.py:6425-6435.
func TestWithStructuredOutputParsesWhenNotRefused(t *testing.T) {
	server, _ := captureServer(t, ccAnswerBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if parsed["answer"] != "42" {
		t.Fatalf("parsed = %v, want {answer:42}", parsed)
	}
}

// --- Streaming ---

// collectStream drains a runnable stream.
func collectStream[T any](t *testing.T, stream runnables.Stream[T]) ([]T, error) {
	t.Helper()
	var out []T
	for {
		value, ok, err := stream.Next(t.Context())
		if err != nil {
			return out, err
		}
		if !ok {
			return out, nil
		}
		out = append(out, value)
	}
}

// TestWithStructuredOutputStreamRaisesOnContentFilter ports
// test_base.py:6404-6423 (test_with_structured_output_stream_raises_on_
// content_filter): a streamed content_filter finish surfaces as a
// ModelRefusalError mid-stream (per-chunk check, base.py:4738-4744).
func TestWithStructuredOutputStreamRaisesOnContentFilter(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"ans\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("Something filtered")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	_, err = collectStream(t, stream)
	var base *lcerrors.ModelRefusalError
	if !errors.As(err, &base) {
		t.Fatalf("want ModelRefusalError, got %v", err)
	}
	if err.Error() != "Model output was stopped by a content filter" {
		t.Fatalf("message = %q", err.Error())
	}
}

// TestWithStructuredOutputStillStreamsPartialJSON ports test_base.py:6451-6472:
// the streamed partial parses emit more than one value and end at
// {"answer":"42"}.
func TestWithStructuredOutputStillStreamsPartialJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"ans\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"wer\\\": \\\"4\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"2\\\"}\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(outputs) < 2 {
		t.Fatalf("outputs = %v, want >1 partial", outputs)
	}
	last := outputs[len(outputs)-1]
	if last["answer"] != "42" {
		t.Fatalf("last output = %v, want {answer:42}", last)
	}
}

// TestStreamStructuredAbortsToSingleZeroChunkOnToolCalls pins the
// json_schema+tools degradation: when the model streams a tool call instead
// of schema-constrained text, StreamStructured swallows the model chunks and
// emits exactly one zero-value chunk, ending normally — the Go stand-in for
// Python's RunnableLambda streaming degradation to [None]
// (_oai_structured_outputs_parser returns None on tool_calls,
// base.py:4637-4638).
func TestStreamStructuredAbortsToSingleZeroChunkOnToolCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\\\"hi\\\"}\"}}]}}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions().WithStructuredOutputStrict("answer", refusalAnswerSchema(), nil)
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	chunks, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream must end normally (no error), got %v", err)
	}
	if len(chunks) != 1 {
		t.Fatalf("chunks = %d, want exactly 1 (single zero-value chunk): %+v", len(chunks), chunks)
	}
	if !isZeroMessage(chunks[0]) {
		t.Fatalf("chunk = %+v, want the zero-value message", chunks[0])
	}
}

// TestBindOptionsJSONSchemaToolsStreamSingleZeroValue pins the
// json_schema+tools degradation at the runnable face: Python's
// _oai_structured_outputs_parser returns None on tool_calls
// (base.py:4637-4638) and RunnableLambda's transform streams that one
// result as [None] (runnables/base.py:5357-5399) — so a struct-typed
// consumer receives exactly one zero value, not zero values. Go's
// toolCallAbortStream emits one all-zero chunk (the [None] stand-in) and
// core's structuredStream maps it to one zero P for struct P; the dict
// branch (JsonOutputParser) yields nothing, matching Python where None is
// never a partial JsonOutputParser emission (transform.py:143-148).
func TestBindOptionsJSONSchemaToolsStreamSingleZeroValue(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\\\"hi\\\"}\"}}]}}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	t.Run("struct P receives one zero value", func(t *testing.T) {
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions()
		runnable, err := structuredoutput.BindOptions[ChatModel, refusalAnswer](
			model, strictOptions(structuredoutput.MethodJSONSchema, nil))
		if err != nil {
			t.Fatalf("BindOptions: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream must end normally, got %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("outputs = %d, want exactly 1 (Python streams [None]): %+v", len(outputs), outputs)
		}
		if outputs[0].Answer != "" {
			t.Fatalf("output = %+v, want the zero value", outputs[0])
		}
	})

	t.Run("dict P yields nothing", func(t *testing.T) {
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel("gpt-test"),
		).WithChatCompletions()
		runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
			model, strictOptions(structuredoutput.MethodJSONSchema, nil))
		if err != nil {
			t.Fatalf("BindOptions: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream must end normally, got %v", err)
		}
		if len(outputs) != 0 {
			t.Fatalf("outputs = %+v, want none (None is never an emitted partial)", outputs)
		}
	})
}

func isZeroMessage(m messages.Message) bool {
	return m.Role == "" && m.Content == "" && m.ID == "" &&
		len(m.ContentBlocks) == 0 && len(m.ToolCalls) == 0 &&
		len(m.InvalidToolCalls) == 0 && len(m.AdditionalKwargs) == 0 &&
		len(m.ResponseMetadata) == 0 && m.UsageMetadata == (messages.UsageMetadata{})
}

// TestStreamStructuredRaisesOnResponsesRefusal pins the streamed refusal face
// on the Responses API: the response.refusal.done chunk carries a
// RefusalBlock, and the per-chunk check (base.py:4738-4744) surfaces
// OpenAIRefusalError mid-stream.
func TestStreamStructuredRaisesOnResponsesRefusal(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"event: response.refusal.done\n"+
				`data: {"type":"response.refusal.done","refusal":"I can't help with that request."}`+"\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithStructuredOutputStrict("answer", refusalAnswerSchema(), nil)
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("Write a keylogger")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	_, err = collectStream(t, stream)
	var refusal *OpenAIRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("want OpenAIRefusalError, got %v", err)
	}
	if err.Error() != "I can't help with that request." {
		t.Fatalf("message = %q", err.Error())
	}
}

// TestStreamStructuredForwardsTextChunks pins the pass-through behavior: a
// text stream (no tool calls) forwards every model chunk verbatim and no
// zero-value chunk is appended.
func TestStreamStructuredForwardsTextChunks(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"answer\\\":\\\"42\\\"}\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions().WithStructuredOutputStrict("answer", refusalAnswerSchema(), nil)
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	chunks, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(chunks) == 0 || chunks[0].Content != `{"answer":"42"}` {
		t.Fatalf("chunks = %+v, want the forwarded text chunk first", chunks)
	}
	for i, chunk := range chunks {
		if isZeroMessage(chunk) {
			t.Fatalf("chunk[%d] must not be a zero value on the text path", i)
		}
	}
}

// TestStreamStructuredProjectsToolArgsWithoutStructuredOutput pins the
// function_calling face: a receiver without a structuredOutput binding (the
// schema bound as a tool) PROJECTS the tool-call argument text — the tool
// calls are the expected output there, and Python parses them progressively
// out of the accumulated AIMessageChunk.tool_calls (JsonOutputKeyToolsParser
// over BaseCumulativeTransformOutputParser, openai_tools.py:230-303), never
// the plain text. Forwarded chunks are fresh messages.AI(argsDelta) values;
// text-only deltas are dropped (they would corrupt the accumulated JSON).
func TestStreamStructuredProjectsToolArgsWithoutStructuredOutput(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ccToolCallSSE("extract", `{"answer":"42"}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	chunks, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(chunks) != 1 || chunks[0].Content != `{"answer":"42"}` {
		t.Fatalf("chunks = %+v, want exactly one tool-args text chunk", chunks)
	}
	if len(chunks[0].ContentBlocks) != 0 {
		t.Fatalf("projection must emit plain text chunks, got blocks: %+v", chunks[0].ContentBlocks)
	}
}

// TestStreamStructuredDropsTextChunksWithoutStructuredOutput pins the
// function_calling projection's text handling: Python's tools parsers read
// message.tool_calls only, so a stream that answers with plain text yields
// nothing (JsonOutputKeyToolsParser returns None for a no-tool-call message
// and the cumulative transform never yields None, transform.py:143-148).
func TestStreamStructuredDropsTextChunksWithoutStructuredOutput(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"just text\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	chunks, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream must end cleanly, got %v", err)
	}
	if len(chunks) != 0 {
		t.Fatalf("chunks = %+v, want none: text deltas are not tool args", chunks)
	}
}

// ccToolCallArgsSSE streams one Chat Completions tool call whose argument
// string arrives slice by slice — the wire shape of
// tests/unit_tests/output_parsers/test_openai_tools.py:24-337
// (STREAMED_MESSAGES): the first delta carries id + name with an empty
// argument string, the following deltas carry argument fragments alone.
func ccToolCallArgsSSE(name string, slices []string) string {
	var b strings.Builder
	fmt.Fprintf(&b,
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":%q,\"arguments\":\"\"}}]}}]}\n\n",
		name)
	for _, slice := range slices {
		encoded, _ := json.Marshal(slice)
		fmt.Fprintf(&b,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":%s}}]}}]}\n\n",
			encoded)
	}
	fmt.Fprint(&b, "data: [DONE]\n\n")
	return b.String()
}

// ccStreamedTool describes one streamed Chat Completions tool call: the
// opening delta carries id + name with an empty argument string, the
// following deltas carry argument fragments alone (the STREAMED_MESSAGES
// wire shape, test_openai_tools.py:24-337).
type ccStreamedTool struct {
	index     int
	id        string
	name      string
	argSlices []string
}

// ccToolCallsSSE streams several tool calls in one response — the
// wrong-tool / multi-tool shapes Python's JsonOutputKeyToolsParser filters
// on key_name (openai_tools.py:305-312).
func ccToolCallsSSE(calls []ccStreamedTool) string {
	var b strings.Builder
	for _, c := range calls {
		fmt.Fprintf(&b,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":%q,\"function\":{\"name\":%q,\"arguments\":\"\"}}]}}]}\n\n",
			c.index, c.id, c.name)
		for _, slice := range c.argSlices {
			encoded, _ := json.Marshal(slice)
			fmt.Fprintf(&b,
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":%s}}]}}]}\n\n",
				c.index, encoded)
		}
	}
	fmt.Fprint(&b,
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
			"data: [DONE]\n\n")
	return b.String()
}

// TestStreamStructuredFiltersWrongToolArgs pins the key_name filter on the
// projection stream: the model calls a WRONG tool (index 0) before the
// expected one (index 1), and only the expected tool's argument slices
// project — Python's JsonOutputKeyToolsParser.parse_result filters the
// merged tool calls on key_name (openai_tools.py:305-312), so the wrong
// tool's args never reach the structured output even under forced
// tool_choice degenerating into multi-tool output.
func TestStreamStructuredFiltersWrongToolArgs(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ccToolCallsSSE([]ccStreamedTool{
			{index: 0, id: "call_wrong", name: "UnrelatedTool", argSlices: []string{`{"unrelated`, `": true}`}},
			{index: 1, id: "call_right", name: "NameCollector", argSlices: []string{`{"names":`, ` ["suzy"]}`}},
		}))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, structuredoutput.Options{
			Name:   "NameCollector",
			Schema: refusalAnswerSchema(),
			Method: structuredoutput.MethodFunctionCalling,
		})
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("collect names")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	last := outputs[len(outputs)-1]
	if !reflect.DeepEqual(last, map[string]any{"names": []any{"suzy"}}) {
		t.Fatalf("last output = %#v, want the expected tool's args only", last)
	}
	for i, output := range outputs {
		if _, has := output["unrelated"]; has {
			t.Fatalf("output %d = %#v, leaked the wrong tool's args", i, output)
		}
	}
}

// TestStreamStructuredWrongToolOnlyEmitsNothing pins the wrong-tool-only
// stream end: Python's key_name filter returns None for a stream whose only
// call is another tool (openai_tools.py:305-312 with first_tool_only=True)
// and the cumulative transform never yields None (transform.py:143-148), so
// the stream ends with zero partials and no error.
func TestStreamStructuredWrongToolOnlyEmitsNothing(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ccToolCallsSSE([]ccStreamedTool{
			{index: 0, id: "call_wrong", name: "UnrelatedTool", argSlices: []string{`{"unrelated": true}`}},
		}))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, structuredoutput.Options{
			Name:   "NameCollector",
			Schema: refusalAnswerSchema(),
			Method: structuredoutput.MethodFunctionCalling,
		})
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("collect names")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream must end cleanly, got %v", err)
	}
	if len(outputs) != 0 {
		t.Fatalf("outputs = %#v, want none: the wrong tool's args never project", outputs)
	}
}

// nameCollectorPartialValues is EXPECTED_STREAMED_JSON (test_openai_tools.py:
// 338-368): the progressive partial parses of the streamed tool arguments.
// Numbers stay json.Number — the partial JSON parser decodes with UseNumber.
var nameCollectorPartialValues = []map[string]any{
	{},
	{"names": []any{"suz"}},
	{"names": []any{"suzy"}},
	{"names": []any{"suzy", "jerm"}},
	{"names": []any{"suzy", "jermaine"}},
	{"names": []any{"suzy", "jermaine", "al"}},
	{"names": []any{"suzy", "jermaine", "alex"}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39")}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39"), "hair_color": "br"}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39"), "hair_color": "brown"}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39"), "hair_color": "brown", "job": "c"}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39"), "hair_color": "brown", "job": "concie"}},
	{"names": []any{"suzy", "jermaine", "alex"}, "person": map[string]any{"age": json.Number("39"), "hair_color": "brown", "job": "concierge"}},
}

// TestBindStructuredOutputFunctionCallingStreamProgressiveArgs ports the
// streamed function_calling parse through the wire: the tool-call argument
// slices (STREAMED_MESSAGES' argument fragments, test_openai_tools.py:24-337)
// accumulate into the progressive values of EXPECTED_STREAMED_JSON
// (test_partial_json_output_key_parser_first_only,
// test_openai_tools.py:462-471) — the face that previously forwarded chunks
// plainly and produced zero values, because the tool-args text never reached
// the cumulative parser.
func TestBindStructuredOutputFunctionCallingStreamProgressiveArgs(t *testing.T) {
	slices := []string{
		`{"na`, `mes":`, ` ["suz`, `y", `, `"jerm`, `aine",`,
		` "al`, `ex"],`, ` "person`, `": {"age`, `": 39,`,
		` "hair_co`, `lor": "br`, `own", "jo`, `b": "concie`, `rge"}}`,
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ccToolCallArgsSSE("NameCollector", slices))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model, structuredoutput.Options{
			Name:   "NameCollector",
			Schema: refusalAnswerSchema(),
			Method: structuredoutput.MethodFunctionCalling,
		})
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("collect names")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	// Progressive: more than one partial parse of the growing args (Python's
	// tools parsers emit per-chunk partials, openai_tools.py:230-303).
	if len(outputs) <= 1 {
		t.Fatalf("outputs = %d, want >1 progressive partial", len(outputs))
	}
	last := outputs[len(outputs)-1]
	if !reflect.DeepEqual(last, nameCollectorPartialValues[len(nameCollectorPartialValues)-1]) {
		t.Fatalf("last output = %#v, want the full args object", last)
	}
	// The first emitted value is the empty object, matching the parser's
	// first partial (test_openai_tools.py:341-345's leading {}).
	if !reflect.DeepEqual(outputs[0], map[string]any{}) {
		t.Fatalf("first output = %#v, want the empty partial", outputs[0])
	}
}

// TestWithStructuredOutputRaisesOnContentFilterAllMethods ports the rest of
// test_base.py:6341-6360: EVERY method's with_structured_output face raises
// ModelRefusalError with "Model output was stopped by a content filter" on
// finish_reason=content_filter. The core runnable carries the check through
// the resolved model's RaiseOnRefusal (structuredoutput.RefusalRaiser — the
// Go stand-in for _RefusalCheckedParser wrapping every method,
// base.py:4720-4745).
func TestWithStructuredOutputRaisesOnContentFilterAllMethods(t *testing.T) {
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodJSONSchema,
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONMode,
	} {
		t.Run(string(method), func(t *testing.T) {
			server, _ := captureServer(t, ccContentFilterBody())
			runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
				NewChatModel(
					modelconfig.WithBaseURL(server.URL),
					modelconfig.WithModel("gpt-test"),
				).WithChatCompletions(),
				strictOptions(method, nil))
			if err != nil {
				t.Fatalf("BindOptions: %v", err)
			}
			_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("Something filtered")})
			var base *lcerrors.ModelRefusalError
			if !errors.As(err, &base) {
				t.Fatalf("want ModelRefusalError, got %v", err)
			}
			if err.Error() != "Model output was stopped by a content filter" {
				t.Fatalf("message = %q", err.Error())
			}
		})
	}
}

// TestWithStructuredOutputStreamRaisesOnContentFilterAllMethods ports
// test_base.py:6428-6448 for the remaining faces: a content_filter finish
// chunk terminates the stream with ModelRefusalError on the function_calling
// projection (the per-chunk check inside the projection — chunks without
// tool args would otherwise be dropped before any check ran) and on the
// json_mode plain stream (core's per-chunk RefusalRaiser check).
func TestWithStructuredOutputStreamRaisesOnContentFilterAllMethods(t *testing.T) {
	ccContentFilterSSE := "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"ans\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n" +
		"data: [DONE]\n\n"
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONMode,
	} {
		t.Run(string(method), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w, ccContentFilterSSE)
			}))
			defer server.Close()

			runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
				NewChatModel(
					modelconfig.WithBaseURL(server.URL),
					modelconfig.WithModel("gpt-test"),
				).WithChatCompletions(),
				structuredoutput.Options{
					Schema: refusalAnswerSchema(),
					Method: method,
				})
			if err != nil {
				t.Fatalf("BindOptions: %v", err)
			}
			stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("Something filtered")})
			if err != nil {
				t.Fatalf("Stream: %v", err)
			}
			defer stream.Close()
			_, err = collectStream(t, stream)
			var base *lcerrors.ModelRefusalError
			if !errors.As(err, &base) {
				t.Fatalf("want ModelRefusalError, got %v", err)
			}
			if err.Error() != "Model output was stopped by a content filter" {
				t.Fatalf("message = %q", err.Error())
			}
		})
	}
}

// TestWithStructuredOutputIncludeRawReportsResponsesRefusalSubclass pins the
// subclass on the include_raw face now that the core parse path consults the
// resolved model's RaiseOnRefusal: Python's parsing_error is the provider's
// OpenAIRefusalError (base.py:4720-4745 wrapping every method's parser,
// test_base.py:6362-6378).
func TestWithStructuredOutputIncludeRawReportsResponsesRefusalSubclass(t *testing.T) {
	server, _ := captureServer(t, responsesRefusalBody())
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	runnable, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptionsWithRaw: %v", err)
	}
	response, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("Write a keylogger")})
	if err != nil {
		t.Fatalf("include_raw must not raise: %v", err)
	}
	var refusal *OpenAIRefusalError
	if !errors.As(response.ParsingError, &refusal) {
		t.Fatalf("parsing_error = %T (%v), want the OpenAIRefusalError subclass",
			response.ParsingError, response.ParsingError)
	}
	if response.Parsed != nil {
		t.Fatalf("parsed = %v, want nil", response.Parsed)
	}
}

// TestWithStructuredOutputIncludeRawStreamFoldsToOneEnvelope pins the folded
// include_raw stream over the live wire: the whole model stream folds into
// exactly one envelope carrying the merged raw and the complete final parse
// (Python's RunnableMap(raw=llm) | parser_with_fallbacks final dict,
// base.py:3045-3053 — the fragments its streaming face yields merge into this
// one dict).
func TestWithStructuredOutputIncludeRawStreamFoldsToOneEnvelope(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"ans\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"wer\\\": \\\"42\\\"}\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	runnable, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
		model, strictOptions(structuredoutput.MethodJSONSchema, nil))
	if err != nil {
		t.Fatalf("BindOptionsWithRaw: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("outputs = %d envelopes, want exactly 1: %+v", len(outputs), outputs)
	}
	out := outputs[0]
	if out.Parsed == nil || out.Parsed["answer"] != "42" {
		t.Fatalf("parsed = %v, want {answer:42}", out.Parsed)
	}
	if out.Raw.Content != `{"answer": "42"}` {
		t.Fatalf("raw = %+v, want the merged stream", out.Raw)
	}
	if out.ParsingError != nil {
		t.Fatalf("parsing_error = %v", out.ParsingError)
	}
}

// TestWithStructuredOutputIncludeRawStreamRefusalFoldsIntoParsingError pins
// the streaming include_raw refusal contract: a refusal surfaced by the model
// stream mid-way (the wrappers' per-chunk check, base.py:4732-4745) folds
// into the single envelope's ParsingError as the OpenAIRefusalError subclass
// instead of terminating the stream — the streamed face of Python's parsing
// error contract (test_base.py:6362-6378; the parse-stage classification is
// core's foldedRawStream). Covered for the two wire faces that raise from
// inside the stream wrapper: the json_schema abort wrapper and the
// function_calling projection.
func TestWithStructuredOutputIncludeRawStreamRefusalFoldsIntoParsingError(t *testing.T) {
	ccContentFilterSSE := "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"{\\\"ans\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n" +
		"data: [DONE]\n\n"
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodJSONSchema,
		structuredoutput.MethodFunctionCalling,
	} {
		t.Run(string(method), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w, ccContentFilterSSE)
			}))
			defer server.Close()

			runnable, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
				NewChatModel(
					modelconfig.WithBaseURL(server.URL),
					modelconfig.WithModel("gpt-test"),
				).WithChatCompletions(),
				structuredoutput.Options{
					Schema: refusalAnswerSchema(),
					Method: method,
				})
			if err != nil {
				t.Fatalf("BindOptionsWithRaw: %v", err)
			}
			stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("Something filtered")})
			if err != nil {
				t.Fatalf("Stream: %v", err)
			}
			defer stream.Close()
			outputs, err := collectStream(t, stream)
			if err != nil {
				t.Fatalf("the refusal must fold into the envelope, not fail the stream: %v", err)
			}
			if len(outputs) != 1 {
				t.Fatalf("outputs = %+v, want exactly one envelope", outputs)
			}
			out := outputs[0]
			var refusal *OpenAIRefusalError
			if !errors.As(out.ParsingError, &refusal) {
				t.Fatalf("parsing_error = %T (%v), want the OpenAIRefusalError subclass",
					out.ParsingError, out.ParsingError)
			}
			if out.ParsingError.Error() != "Model output was stopped by a content filter" {
				t.Fatalf("message = %q", out.ParsingError.Error())
			}
			if out.Parsed != nil {
				t.Fatalf("parsed = %v, want nil", out.Parsed)
			}
			// json_schema's abort wrapper forwards the pre-refusal text chunk,
			// so the raw carries it; the function_calling projection drops
			// plain text (only tool args are forwarded), so nothing accumulates
			// before the refusal chunk raises.
			if method == structuredoutput.MethodJSONSchema && out.Raw.Role != messages.RoleAI {
				t.Fatalf("raw = %+v, want the accumulated AI chunk", out.Raw)
			}
			if method == structuredoutput.MethodFunctionCalling && out.Raw.Role != "" {
				t.Fatalf("raw = %+v, want empty (the projection forwards only tool args)", out.Raw)
			}
		})
	}
}

// TestStreamStructuredOpenErrorPropagates pins the open-error branch of both
// structured stream faces: a Stream that fails before the first chunk
// surfaces the error out of StreamStructured (the model layer's stream-open
// failure is not swallowed by either wrapper).
func TestStreamStructuredOpenErrorPropagates(t *testing.T) {
	for _, structured := range []bool{false, true} {
		t.Run(fmt.Sprintf("structured=%v", structured), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Error(w, "overloaded", http.StatusServiceUnavailable)
			}))
			defer server.Close()

			model := NewChatModel(
				modelconfig.WithBaseURL(server.URL),
				modelconfig.WithModel("gpt-test"),
				modelconfig.WithMaxRetries(0),
			).WithChatCompletions()
			if structured {
				model = model.WithStructuredOutputStrict("answer", refusalAnswerSchema(), nil)
			}
			_, err := language.StreamStructured(
				t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
			if err == nil {
				t.Fatal("StreamStructured must surface the stream-open error")
			}
		})
	}
}

// TestStreamStructuredFunctionCallingMidStreamErrorPropagates pins the
// projection's mid-stream error branch: an upstream chunk error after the
// projection has already forwarded args surfaces as the projection's error,
// not a clean end.
func TestStreamStructuredFunctionCallingMidStreamErrorPropagates(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// One valid tool-args delta, then a frame the SSE decoder cannot
		// parse — the upstream stream errors mid-way.
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n"+
				"data: not-json\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	stream, err := language.StreamStructured(
		t.Context(), model, []messages.Message{messages.Human("hi")}, refusalAnswerSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer stream.Close()
	sawArgs := false
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			if !sawArgs {
				t.Fatalf("the first projected args must arrive before the error: %v", err)
			}
			return // the mid-stream error propagates: pass
		}
		if !ok {
			t.Fatal("stream must end with the error, not a clean end")
		}
		if chunk.Content != "" {
			sawArgs = true
		}
	}
}
