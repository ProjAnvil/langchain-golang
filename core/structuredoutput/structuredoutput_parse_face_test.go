package structuredoutput

// The invoke/stream parse-face branches the streaming fixtures do not reach:
// the provider refusal report (RefusalRaiser), the standard refusal block,
// the function-calling no-tool-call binder error and dict parse, the
// plain-BindTools resolver fallback, the [None] zero-value stand-in, the
// stream error/Close paths, and the resolver capability gates.

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// refusalRaiserModel adds the RefusalRaiser capability (openai's
// _raise_on_refusal, base.py:4646-4659) to the shared fake.
type refusalRaiserModel struct {
	streamStructuredModel
	raiseErr error
}

// jokeSchema matches the fake's {"setup","punchline"} payload (the invoke
// face schema-validates, unlike the decode-only stream face).
func jokeSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"setup":     schema.String("joke setup"),
		"punchline": schema.String("joke punchline"),
	}, "setup", "punchline")
}

func (m refusalRaiserModel) WithStructuredOutput(
	name string, outputSchema schema.Schema, strict bool,
) refusalRaiserModel {
	m.streamStructuredModel = m.streamStructuredModel.WithStructuredOutput(name, outputSchema, strict)
	return m
}

func (m refusalRaiserModel) RaiseOnRefusal(messages.Message) error { return m.raiseErr }

// The provider refusal report raises before the parser runs on the invoke
// face (parseError-wrapped, _RefusalCheckedParser, base.py:4720-4745).
func TestInvokeProviderRefusalReportRaises(t *testing.T) {
	raiseErr := errors.New("model output was stopped by a content filter")
	model := refusalRaiserModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true}),
		raiseErr:              raiseErr,
	}
	runnable, err := BindOptions[refusalRaiserModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if !errors.Is(err, raiseErr) {
		t.Fatalf("error = %v, want the provider refusal report through parseError", err)
	}
}

// A nil report falls through to the parser (the raiser runs, reports nothing,
// and the happy parse proceeds).
func TestInvokeProviderRefusalReportNilParses(t *testing.T) {
	model := refusalRaiserModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true}),
	}
	runnable, err := BindOptions[refusalRaiserModel, joke](model, Options{
		Name:   "joke",
		Schema: jokeSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if parsed.Setup != "s" || parsed.Punchline != "p" {
		t.Fatalf("parsed: %+v", parsed)
	}
}

// Models without RefusalRaiser keep the standard refusal-block check
// (langchain_core's raise_if_refused).
func TestInvokeStandardRefusalBlockRaises(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true})
	model.response = messages.AI("")
	model.response.ContentBlocks = []messages.ContentBlock{
		messages.RefusalBlock{Refusal: "I cannot help with that."},
	}
	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	var refusal *lcerrors.ModelRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("error = %v, want ModelRefusalError from the standard block", err)
	}
}

// The per-chunk refusal check (Python's _check_refusal on the transform face,
// base.py:4732-4745) terminates the non-raw stream as an error.
func TestStreamProviderRefusalReportTerminatesStream(t *testing.T) {
	raiseErr := errors.New("content filter")
	model := refusalRaiserModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		}),
		raiseErr: raiseErr,
	}
	model.chunks = jokeStreamChunks()
	runnable, err := BindOptions[refusalRaiserModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	_, _, err = stream.Next(t.Context())
	if !errors.Is(err, raiseErr) {
		t.Fatalf("error = %v, want the per-chunk refusal report", err)
	}
}

// foldedRawStream folds a refusal-classified MODEL-stage error into
// ParsingError (the openai adapters raise OpenAIRefusalError inside their
// StreamStructured wrappers) and every other model-stage error propagates as
// a stream error.
func TestIncludeRawStreamModelErrors(t *testing.T) {
	t.Run("refusal folds into parsing_error", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		model.streamErr = fmt.Errorf("wrapped: %w", lcerrors.ErrModelRefusal)
		runnable, err := BindOptionsWithRaw[streamStructuredModel, joke](model, Options{
			Name:   "joke",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		result, ok, err := stream.Next(t.Context())
		if err != nil || !ok {
			t.Fatalf("next = (%v, %v), want one envelope", err, ok)
		}
		if !errors.Is(result.ParsingError, lcerrors.ErrModelRefusal) {
			t.Fatalf("parsing_error = %v, want the refusal", result.ParsingError)
		}
		if _, ok, err := stream.Next(t.Context()); ok || err != nil {
			t.Fatalf("stream must be drained after the folded envelope")
		}
	})
	t.Run("non-refusal propagates", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		model.streamErr = errors.New("transport down")
		runnable, err := BindOptionsWithRaw[streamStructuredModel, joke](model, Options{
			Name:   "joke",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		if _, _, err = stream.Next(t.Context()); err == nil {
			t.Fatal("want the transport error to propagate")
		}
	})
}

// binderModel is the FunctionCallingBinder shape (anthropic's forced-choice
// gate): the bind decides forcing and the no-tool-call error is the binder's.
type binderModel struct {
	streamStructuredModel
	forced        bool
	bindErr       error
	noToolCallErr error
}

func (m binderModel) WithStructuredOutput(
	name string, outputSchema schema.Schema, strict bool,
) binderModel {
	m.streamStructuredModel = m.streamStructuredModel.WithStructuredOutput(name, outputSchema, strict)
	return m
}

func (m binderModel) BindStructuredTool(
	name string, sch schema.Schema, strict *bool,
) (language.ChatModel, bool, error) {
	return m, m.forced, m.bindErr
}

func (m binderModel) NoStructuredToolCallError() error {
	if m.noToolCallErr != nil {
		return m.noToolCallErr
	}
	return errors.New("no structured tool call was generated")
}

// An unforced bind whose response carries no tool call at all raises the
// binder's no-tool-call error (anthropic's thinking admonition via
// _raise_if_no_tool_calls, chat_models.py:3041-3050).
func TestInvokeFunctionCallingNoToolCallRaisesBinderError(t *testing.T) {
	model := binderModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{ToolCalling: true}),
		noToolCallErr:         errors.New("no structured tool call was generated"),
	}
	runnable, err := BindOptions[binderModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
		Method: MethodFunctionCalling,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if !errors.Is(err, model.noToolCallErr) {
		t.Fatalf("error = %v, want the binder's no-tool-call error", err)
	}
}

// A binder whose structured bind itself fails surfaces the failure from the
// per-call resolve.
func TestInvokeFunctionCallingBindErrorSurfaces(t *testing.T) {
	model := binderModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{ToolCalling: true}),
		bindErr:               errors.New("bind rejected"),
	}
	runnable, err := BindOptions[binderModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
		Method: MethodFunctionCalling,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err == nil || !strings.Contains(err.Error(), "bind rejected") {
		t.Fatalf("error = %v, want the bind failure", err)
	}
}

// The function_calling dict branch decodes the tool args without schema
// validation (JsonOutputParser's role in Python).
func TestInvokeFunctionCallingDictParse(t *testing.T) {
	model := binderModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{ToolCalling: true}),
		forced:                true,
	}
	model.response = messages.Message{
		Role: messages.RoleAI,
		ToolCalls: []messages.ToolCall{
			{ID: "c1", Name: "joke", Args: map[string]any{"setup": "s", "punchline": "p"}},
		},
	}
	runnable, err := BindOptions[binderModel, map[string]any](model, Options{
		Name:   "joke",
		Schema: personSchema(),
		Method: MethodFunctionCalling,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if parsed["setup"] != "s" || parsed["punchline"] != "p" {
		t.Fatalf("parsed: %#v", parsed)
	}
}

// plainBindModel is the minimal ChatModel: no ToolBinder, no
// DisabledParamsFilterer, no StructuredStreamer — the resolver's plain
// BindTools fallback (Python's bind_tools kwargs being unavailable to a model
// that only implements the base signature).
type plainBindModel struct {
	rec      *streamModelRecorder
	response messages.Message
}

func (m plainBindModel) Invoke(
	context.Context, []messages.Message, ...runnables.Option,
) (messages.Message, error) {
	return m.response, nil
}

func (m plainBindModel) Batch(
	ctx context.Context, inputs [][]messages.Message, opts ...runnables.Option,
) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i := range inputs {
		reply, err := m.Invoke(ctx, inputs[i], opts...)
		if err != nil {
			return nil, err
		}
		out[i] = reply
	}
	return out, nil
}

func (m plainBindModel) Stream(
	ctx context.Context, input []messages.Message, opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	reply, err := m.Invoke(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{reply}), nil
}

func (m plainBindModel) Close() error { return nil }

func (m plainBindModel) InputSchema() schema.Schema  { return schema.Schema{"type": "array"} }
func (m plainBindModel) OutputSchema() schema.Schema { return schema.Schema{"type": "object"} }
func (m plainBindModel) Capabilities() language.ChatModelCapabilities {
	return language.ChatModelCapabilities{ToolCalling: true, JSONMode: true}
}

func (m plainBindModel) BindTools(bound []tools.Tool) (language.ChatModel, error) {
	m.rec.bindToolCounts = append(m.rec.bindToolCounts, len(bound))
	return m, nil
}

func (m plainBindModel) WithStructuredOutput(string, schema.Schema, bool) plainBindModel {
	return m
}

// The generic function_calling assembly degrades to plain BindTools for a
// model without ToolBinder, and the parse still reads the tool call.
func TestInvokeFunctionCallingPlainBindToolsFallback(t *testing.T) {
	model := plainBindModel{rec: &streamModelRecorder{}}
	model.response = messages.Message{
		Role: messages.RoleAI,
		ToolCalls: []messages.ToolCall{
			{ID: "c1", Name: "joke", Args: map[string]any{"setup": "s", "punchline": "p"}},
		},
	}
	runnable, err := BindOptions[plainBindModel, joke](model, Options{
		Name:   "joke",
		Schema: jokeSchema(),
		Method: MethodFunctionCalling,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if parsed.Punchline != "p" {
		t.Fatalf("parsed: %+v", parsed)
	}
	if len(model.rec.bindToolCounts) != 1 || model.rec.bindToolCounts[0] != 1 {
		t.Fatalf("bind tool counts: %v, want one bind of one tool", model.rec.bindToolCounts)
	}
}

// Method resolution fails for a model claiming the JSONMode capability
// without the WithJSONMode method (validateMethod checks the flag; resolve
// needs the interface).
func TestStreamJSONModeResolveError(t *testing.T) {
	model := plainBindModel{rec: &streamModelRecorder{}}
	runnable, err := BindOptions[plainBindModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
		Method: MethodJSONMode,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	if _, err = runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")}); err == nil {
		t.Fatal("want the resolver error from Stream")
	}
}

// streamOpenFailModel fails the structured stream at open (a transport
// failure before any chunk).
type streamOpenFailModel struct {
	streamStructuredModel
}

func (m streamOpenFailModel) WithStructuredOutput(
	name string, outputSchema schema.Schema, strict bool,
) streamOpenFailModel {
	m.streamStructuredModel = m.streamStructuredModel.WithStructuredOutput(name, outputSchema, strict)
	return m
}

func (m streamOpenFailModel) StreamStructured(
	context.Context, []messages.Message, schema.Schema, ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	return nil, errors.New("stream open failed")
}

func TestStreamOpenErrorPropagates(t *testing.T) {
	model := streamOpenFailModel{
		streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		}),
	}
	runnable, err := BindOptions[streamOpenFailModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	if _, err = runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")}); err == nil {
		t.Fatal("want the open error from Stream")
	}
}

// Stream error/Close/second-Next paths of the non-raw partial face.
func TestStreamErrorCloseAndDrain(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	model.chunks = []messages.Message{messages.AI(`{"setup":`)}
	model.streamErr = errors.New("mid-stream failure")
	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	if _, _, err = stream.Next(t.Context()); err != nil {
		t.Fatalf("first partial: %v", err)
	}
	if _, _, err = stream.Next(t.Context()); err == nil {
		t.Fatal("want the mid-stream failure")
	}
	if _, _, err = stream.Next(t.Context()); err != nil {
		t.Fatalf("Next after done must stay clean: %v", err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
}

// The [None] stand-in (a provider's all-zero chunk when the model answered
// with tool calls under json_schema) emits exactly one zero value for struct
// T, then the stream continues normally.
func TestStreamStructZeroValueChunkEmitsOnce(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	model.chunks = []messages.Message{
		{}, // the toolCallAbortStream's [None] stand-in
		messages.AI(`{"setup":"s","punchline":"p"}`),
	}
	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	var outputs []joke
	for {
		value, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		outputs = append(outputs, value)
	}
	if len(outputs) != 2 {
		t.Fatalf("outputs = %d (%+v), want the zero stand-in plus the parse", len(outputs), outputs)
	}
	if !reflect.DeepEqual(outputs[0], joke{}) {
		t.Fatalf("first output = %+v, want the zero value ([None] stand-in)", outputs[0])
	}
	if outputs[1].Setup != "s" {
		t.Fatalf("second output = %+v, want the parsed value", outputs[1])
	}
}

// A partial that decodes to a non-object (a JSON array) cannot convert to a
// struct T — the conversion failure surfaces as a stream error
// (convertPartial, Python's pydantic branch refusing a list).
func TestStreamStructConversionErrorSurfaces(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	model.chunks = []messages.Message{messages.AI(`[1, 2`)}
	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	if _, _, err = stream.Next(t.Context()); err == nil {
		t.Fatal("want the struct conversion error")
	}
}

// validateMethod's empty-schema gates fire for json_schema and
// function_calling; json_mode is exempt (Python: "schema must be specified
// when method is not 'json_mode'" — the mode never wires the schema).
func TestValidateMethodEmptySchemaGates(t *testing.T) {
	caps := language.ChatModelCapabilities{
		StructuredOutput: true,
		ToolCalling:      true,
		JSONMode:         true,
	}
	for _, method := range []Method{MethodJSONSchema, MethodFunctionCalling} {
		model := newStreamStructuredModel(caps)
		if _, err := BindOptions[streamStructuredModel, joke](model, Options{
			Name:   "joke",
			Schema: nil,
			Method: method,
		}); err == nil {
			t.Fatalf("%s: want the empty-schema error", method)
		}
	}
	// json_mode binds cleanly without a schema and parses the plain text.
	model := newStreamStructuredModel(caps)
	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: nil,
		Method: MethodJSONMode,
	})
	if err != nil {
		t.Fatalf("json_mode bind: %v", err)
	}
	if _, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")}); err != nil {
		t.Fatalf("json_mode invoke: %v", err)
	}
}
