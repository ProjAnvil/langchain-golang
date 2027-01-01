package structuredoutput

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

// joke is the typed parse target for the streamed-token tests, mirroring the
// shape of Python's STREAMED_TOKENS fixture.
type joke struct {
	Setup     string   `json:"setup"`
	Punchline string   `json:"punchline"`
	Audience  []string `json:"audience"`
}

// streamModelRecorder is the shared recording state across a
// streamStructuredModel and its configured copies.
type streamModelRecorder struct {
	recordedStructuredCalls []recordedStructuredCall
	strictCalls             []recordedStrictCall
	jsonModeCalls           int
	bindOpts                []language.BindToolsOptions
	bindToolCounts          []int
	streamSchemas           []schema.Schema
	streamOnJSONMode        int
	streamOnConfigured      int
	invokeMetadata          []map[string]any
	parsedKwargs            bool
}

type recordedStructuredCall struct {
	name   string
	schema schema.Schema
	strict bool
}

type recordedStrictCall struct {
	name   string
	schema schema.Schema
	strict *bool
}

// streamStructuredModel is a test ChatModel exercising every optional
// structured-output interface: ToolBinder, JSONModeModel, StrictConfigurer,
// StructuredStreamer, and (via embedding variants) DisabledParamsFilterer.
type streamStructuredModel struct {
	rec          *streamModelRecorder
	capabilities language.ChatModelCapabilities
	chunks       []messages.Message
	response     messages.Message
	invokeErr    error
	jsonMode     bool
	// streamErr, when non-nil, is surfaced by the model's stream after its
	// chunks — the shape of an adapter that raises mid-stream (the openai
	// wrappers' per-chunk refusal check, base.py:4732-4745).
	streamErr error
}

func newStreamStructuredModel(capabilities language.ChatModelCapabilities) streamStructuredModel {
	return streamStructuredModel{
		rec:          &streamModelRecorder{},
		capabilities: capabilities,
	}
}

func (m streamStructuredModel) Invoke(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (messages.Message, error) {
	cfg := runnables.NewConfig(opts...)
	m.rec.invokeMetadata = append(m.rec.invokeMetadata, cfg.Metadata)
	if m.invokeErr != nil {
		return messages.Message{}, m.invokeErr
	}
	if m.response.Content != "" || m.response.Role != "" {
		return m.response, nil
	}
	return messages.AI(`{"setup":"s","punchline":"p"}`), nil
}

func (m streamStructuredModel) Batch(
	ctx context.Context,
	inputs [][]messages.Message,
	opts ...runnables.Option,
) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i, input := range inputs {
		reply, err := m.Invoke(ctx, input, opts...)
		if err != nil {
			return nil, err
		}
		out[i] = reply
	}
	return out, nil
}

func (m streamStructuredModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	m.rec.invokeMetadata = append(m.rec.invokeMetadata, cfg.Metadata)
	if m.jsonMode {
		m.rec.streamOnJSONMode++
	}
	if len(m.chunks) > 0 || m.streamErr != nil {
		return &chunkThenErrStream{chunks: m.chunks, err: m.streamErr}, nil
	}
	reply, err := m.Invoke(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{reply}), nil
}

// chunkThenErrStream yields its chunks and then fails with err (a clean nil
// err degrades to a plain end) — the mid-stream failure shape.
type chunkThenErrStream struct {
	chunks []messages.Message
	err    error
	i      int
}

func (s *chunkThenErrStream) Next(context.Context) (messages.Message, bool, error) {
	if s.i < len(s.chunks) {
		chunk := s.chunks[s.i]
		s.i++
		return chunk, true, nil
	}
	if s.err != nil {
		return messages.Message{}, false, s.err
	}
	return messages.Message{}, false, nil
}

func (s *chunkThenErrStream) Close() error { return nil }

func (m streamStructuredModel) InputSchema() schema.Schema  { return schema.Schema{"type": "array"} }
func (m streamStructuredModel) OutputSchema() schema.Schema { return schema.Schema{"type": "object"} }

func (m streamStructuredModel) Capabilities() language.ChatModelCapabilities {
	return m.capabilities
}

func (m streamStructuredModel) BindTools(boundTools []tools.Tool) (language.ChatModel, error) {
	return m.BindToolsWithOptions(boundTools, language.BindToolsOptions{})
}

func (m streamStructuredModel) BindToolsWithOptions(
	boundTools []tools.Tool,
	opts language.BindToolsOptions,
) (language.ChatModel, error) {
	m.rec.bindOpts = append(m.rec.bindOpts, opts)
	m.rec.bindToolCounts = append(m.rec.bindToolCounts, len(boundTools))
	return m, nil
}

func (m streamStructuredModel) WithStructuredOutput(
	name string,
	outputSchema schema.Schema,
	strict bool,
) streamStructuredModel {
	m.rec.recordedStructuredCalls = append(m.rec.recordedStructuredCalls, recordedStructuredCall{name: name, schema: outputSchema, strict: strict})
	return m
}

func (m streamStructuredModel) WithStructuredOutputStrict(
	name string,
	outputSchema schema.Schema,
	strict *bool,
) streamStructuredModel {
	m.rec.strictCalls = append(m.rec.strictCalls, recordedStrictCall{name: name, schema: outputSchema, strict: strict})
	return m
}

func (m streamStructuredModel) WithJSONMode() streamStructuredModel {
	m.rec.jsonModeCalls++
	next := m
	next.jsonMode = true
	return next
}

// StreamStructured implements language.StructuredStreamer: the native
// schema-constrained stream. Returns the model's response so callers can
// assert the route taken.
func (m streamStructuredModel) StreamStructured(
	_ context.Context,
	_ []messages.Message,
	sch schema.Schema,
	_ ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.rec.streamSchemas = append(m.rec.streamSchemas, sch)
	if len(m.chunks) > 0 || m.streamErr != nil {
		return &chunkThenErrStream{chunks: m.chunks, err: m.streamErr}, nil
	}
	return runnables.NewSliceStream([]messages.Message{messages.AI(`{"setup":"native","punchline":"p"}`)}), nil
}

// jokeStreamChunks streams the Python STREAMED_TOKENS fixture as message
// chunks (test_json.py:297-351), one token per AI chunk.
func jokeStreamChunks() []messages.Message {
	tokens := []string{
		"{", "\n", " ", "\"", "setup", "\":", " ", "\"", "Why", " did", " the",
		" bears", " start", " a", " band", " called", " Bears", " Bears",
		" Bears", " ?", "\"", ",", " ", "\"", "punchline", "\":", " ", "\"",
		"Because", " they", " wanted", " to", " play", " bear", " -y", " good",
		" music", " !", "\"", ",", " ", "\"", "audience", "\":", " ", "[",
		"\"", "Haha", "\"", ",", " ", "\"", "So", " funny", "\"", "]", "\n", "}",
	}
	chunks := make([]messages.Message, 0, len(tokens))
	for _, token := range tokens {
		chunks = append(chunks, messages.AI(token))
	}
	return chunks
}

// Streaming emits every changed partial parse and ends with the complete
// value (Python: llm | cumulative parser streams partials; test_json.py:538).
func TestBindOptionsStreamEmitsPartials(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	model.chunks = jokeStreamChunks()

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
	if len(outputs) <= 1 {
		t.Fatalf("streaming must emit more than one partial, got %d", len(outputs))
	}
	last := outputs[len(outputs)-1]
	if last.Setup != "Why did the bears start a band called Bears Bears Bears ?" ||
		last.Punchline != "Because they wanted to play bear -y good music !" ||
		!reflect.DeepEqual(last.Audience, []string{"Haha", "So funny"}) {
		t.Fatalf("final value incomplete: %+v", last)
	}
	if !reflect.DeepEqual(outputs[0], joke{}) {
		t.Fatalf("first partial should be the empty object: %+v", outputs[0])
	}
	// json_schema streams through StreamStructured on the configured model
	// (the native route for a StructuredStreamer).
	if len(model.rec.streamSchemas) != 1 {
		t.Fatalf("StreamStructured calls: %d", len(model.rec.streamSchemas))
	}
}

// include_raw streams the folded face: exactly one {"raw", "parsed",
// "parsing_error"} envelope at the stream end — the final merged state of
// Python's RunnableMap(raw=llm) | parser_with_fallbacks (base.py:3045-3053;
// its streaming face yields additive fragments that a merging consumer folds
// into this one dict). Parse-stage failures land in ParsingError instead of
// terminating the stream — the documented contract and the invoke face's
// behavior (see foldedRawStream's notes on the lossy Python stream artifact).
func TestBindOptionsWithRawStreamFoldsToOneEnvelope(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		model.chunks = []messages.Message{
			messages.AI(`{"name": "A`),
			messages.AI(`da", "age": 37}`),
		}

		runnable, err := BindOptionsWithRaw[streamStructuredModel, map[string]any](model, Options{
			Name:   "person",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("describe a person")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStructuredResults(t, stream)
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("include_raw streaming must fold to exactly one envelope, got %+v", outputs)
		}
		out := outputs[0]
		if out.Parsed == nil || out.Parsed["name"] != "Ada" ||
			fmt.Sprint(out.Parsed["age"]) != "37" {
			t.Fatalf("parsed: %+v, want the final full parse", out.Parsed)
		}
		// The raw is the merged stream: both text fragments.
		if out.Raw.Content != `{"name": "Ada", "age": 37}` {
			t.Fatalf("raw: %+v", out.Raw)
		}
		if out.ParsingError != nil {
			t.Fatalf("parsing_error: %v", out.ParsingError)
		}
	})

	t.Run("parse failure lands in parsing_error", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		// A trailing fragment that never completes the JSON: the folded
		// parse of the merged raw fails and surfaces in ParsingError with a
		// zero Parsed, never as a stream error (parser_none fallback,
		// base.py:3048-3053).
		model.chunks = []messages.Message{
			messages.AI(`{"name": "A`),
			messages.AI(`da", "age": 37`),
		}

		runnable, err := BindOptionsWithRaw[streamStructuredModel, map[string]any](model, Options{
			Name:   "person",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("describe a person")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStructuredResults(t, stream)
		if err != nil {
			t.Fatalf("stream must end cleanly with the error inside the envelope: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("outputs: %+v", outputs)
		}
		out := outputs[0]
		if out.Parsed != nil {
			t.Fatalf("parsed: %+v, want nil", out.Parsed)
		}
		if out.ParsingError == nil {
			t.Fatal("parsing_error must carry the parse failure")
		}
	})

	// A refusal raised by the model's stream mid-way is a parse-stage
	// failure, not a terminal one: the adapters run Python's per-chunk
	// _check_refusal (base.py:4732-4745) inside their stream wrappers, so it
	// surfaces from the model stream even though Python raises it from the
	// parser stage. It folds into the single envelope's ParsingError exactly
	// like the invoke face (test_base.py:6362-6378 puts the provider refusal
	// in parsing_error), and the partial raw accumulated so far rides along.
	t.Run("mid-stream refusal lands in parsing_error", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		model.chunks = []messages.Message{messages.AI(`{"name": "Ada"`)}
		model.streamErr = &lcerrors.ModelRefusalError{Message: "I can't help with that."}

		runnable, err := BindOptionsWithRaw[streamStructuredModel, map[string]any](model, Options{
			Name:   "person",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("describe a person")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStructuredResults(t, stream)
		if err != nil {
			t.Fatalf("the refusal must fold into the envelope, not fail the stream: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("outputs: %+v", outputs)
		}
		out := outputs[0]
		var refusal *lcerrors.ModelRefusalError
		if !errors.As(out.ParsingError, &refusal) {
			t.Fatalf("parsing_error = %v, want ModelRefusalError", out.ParsingError)
		}
		if out.Parsed != nil {
			t.Fatalf("parsed: %+v, want nil", out.Parsed)
		}
		if out.Raw.Content != `{"name": "Ada"` {
			t.Fatalf("raw: %+v, want the partial raw accumulated before the refusal", out.Raw)
		}
	})

	// A refusal riding a chunk (the standard refusal block) surfaces through
	// the folded face's final parse too: raise_if_refused on the accumulated
	// message lands in ParsingError instead of raising out of the stream.
	t.Run("refusal chunk folded through the final parse", func(t *testing.T) {
		model := newStreamStructuredModel(language.ChatModelCapabilities{
			StructuredOutput: true,
			Streaming:        true,
		})
		refused := messages.AI("")
		refused.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: "no"}}
		model.chunks = []messages.Message{messages.AI(`{"name": "Ada", "age": 37}`), refused}

		runnable, err := BindOptionsWithRaw[streamStructuredModel, map[string]any](model, Options{
			Name:   "person",
			Schema: personSchema(),
		})
		if err != nil {
			t.Fatalf("bind: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("describe a person")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		outputs, err := collectStructuredResults(t, stream)
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("outputs: %+v", outputs)
		}
		out := outputs[0]
		var refusal *lcerrors.ModelRefusalError
		if !errors.As(out.ParsingError, &refusal) {
			t.Fatalf("parsing_error = %v, want ModelRefusalError", out.ParsingError)
		}
		if out.Parsed != nil {
			t.Fatalf("parsed: %+v, want nil", out.Parsed)
		}
	})
}

// collectStructuredResults drains a StructuredResult stream.
func collectStructuredResults[P any](
	t *testing.T,
	stream runnables.Stream[StructuredResult[P]],
) ([]StructuredResult[P], error) {
	t.Helper()
	var out []StructuredResult[P]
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

// A trailing fragment that never completes parsing does not fail the stream:
// the partials already emitted stand and the stream ends when the input does
// (no finish signal, no strict final parse — transform.py:127-148).
func TestBindOptionsStreamBadTailEndsCleanly(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	model.chunks = []messages.Message{
		messages.AI(`{"setup": "Why"`),
		messages.AI(` and then the model rambles off the rails`),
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
	if len(outputs) != 1 || outputs[0].Setup != "Why" {
		t.Fatalf("outputs: %+v", outputs)
	}
}

// json_mode streaming wires through WithJSONMode, never StreamStructured and
// never WithStructuredOutput: the schema stays off the wire and the provider
// sees its JSON mode (format="json" / response_format json_object) — the
// streaming face of the same contract as structuredInvoke's json_mode branch
// (this is what keeps an ollama-shaped adapter from serializing an empty
// schema object on the wire).
func TestBindOptionsJSONModeStreamWire(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		JSONMode:  true,
		Streaming: true,
	})
	model.chunks = jokeStreamChunks()

	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Schema: personSchema(),
		Method: MethodJSONMode,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	count := 0
	var last joke
	for {
		value, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		count++
		last = value
	}
	if count <= 1 {
		t.Fatalf("json_mode streaming must emit partials, got %d", count)
	}
	if last.Setup == "" {
		t.Fatalf("final value: %+v", last)
	}
	if model.rec.jsonModeCalls != 1 {
		t.Fatalf("WithJSONMode calls: %d", model.rec.jsonModeCalls)
	}
	if model.rec.streamOnJSONMode == 0 {
		t.Fatal("Stream must run on the WithJSONMode-configured copy")
	}
	if len(model.rec.streamSchemas) != 0 {
		t.Fatalf("StreamStructured must not be used for json_mode, got %d calls", len(model.rec.streamSchemas))
	}
	if len(model.rec.recordedStructuredCalls) != 0 {
		t.Fatalf("schema must not reach WithStructuredOutput in json_mode: %+v", model.rec.recordedStructuredCalls)
	}
}

// A refusal chunk terminates the stream as an error (per-chunk refusal check,
// openai base.py:4732-4739).
func TestBindOptionsStreamRefusalError(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
		Streaming:        true,
	})
	refused := messages.AI("I can't help with that.")
	refused.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: "no"}}
	model.chunks = []messages.Message{messages.AI(`{"setup": "Why"`), refused}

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
	for {
		_, _, err := stream.Next(t.Context())
		if err != nil {
			var refusal *lcerrors.ModelRefusalError
			if !errors.As(err, &refusal) {
				t.Fatalf("expected ModelRefusalError, got %T: %v", err, err)
			}
			break
		}
	}
}

// Anthropic's schema_enforcement_failed stop reason discards the response as
// an OutputParserException (#42592); for adapters that never write the key
// (openai/gemini/ollama non-test code) the check is an equivalent no-op.
func TestBindOptionsSchemaEnforcementFailed(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{
		StructuredOutput: true,
	})
	model.response = messages.AI(`{"setup":"looks fine"}`)
	model.response.ResponseMetadata = map[string]any{"stop_reason": "schema_enforcement_failed"}

	runnable, err := BindOptions[streamStructuredModel, joke](model, Options{
		Name:   "joke",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("tell me a joke")})
	if err == nil {
		t.Fatal("expected schema-enforcement error")
	}
	var parserErr *lcerrors.OutputParserException
	if !errors.As(err, &parserErr) || !strings.Contains(err.Error(), "schema_enforcement_failed") {
		t.Fatalf("error: %v", err)
	}
}

// function_calling binds the schema tool with ToolChoice=<tool name>,
// ParallelToolCalls=false and the strict tri-state (base.py:2963-2979).
func TestBindOptionsFunctionCallingBindsWithOptions(t *testing.T) {
	cases := []struct {
		name string
		opts Options
		want *bool
	}{
		{"strict true", Options{Strict: true, Method: MethodFunctionCalling}, boolPtr(true)},
		{"strict unset", Options{Method: MethodFunctionCalling}, nil},
		{"strict override false", Options{Strict: true, StrictOverride: boolPtr(false), Method: MethodFunctionCalling}, boolPtr(false)},
		{"strict override true", Options{StrictOverride: boolPtr(true), Method: MethodFunctionCalling}, boolPtr(true)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := newStreamStructuredModel(language.ChatModelCapabilities{ToolCalling: true})
			model.response = messages.Message{
				Role: messages.RoleAI,
				ToolCalls: []messages.ToolCall{
					{ID: "c1", Name: "person", Args: map[string]any{"name": "Ada", "age": 37}},
				},
			}
			tc.opts.Name = "person"
			tc.opts.Schema = personSchema()
			runnable, err := BindOptions[streamStructuredModel, person](model, tc.opts)
			if err != nil {
				t.Fatalf("bind: %v", err)
			}
			if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if len(model.rec.bindOpts) != 1 {
				t.Fatalf("bind calls: %d", len(model.rec.bindOpts))
			}
			got := model.rec.bindOpts[0]
			if got.ToolChoice != language.ToolChoice("person") {
				t.Fatalf("tool choice: %q", got.ToolChoice)
			}
			if got.ParallelToolCalls == nil || *got.ParallelToolCalls {
				t.Fatalf("parallel tool calls: %v", got.ParallelToolCalls)
			}
			if !boolPtrEqual(got.Strict, tc.want) {
				t.Fatalf("strict: got %v want %v", got.Strict, tc.want)
			}
		})
	}
}

func boolPtr(v bool) *bool { return &v }

func boolPtrEqual(a, b *bool) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

// filterDisabledStreamModel drops ToolChoice and ParallelToolCalls the way
// OpenAI's _filter_disabled_params does for fully-disabled parameters
// (base.py:3055-3068).
type filterDisabledStreamModel struct {
	streamStructuredModel
}

func (m filterDisabledStreamModel) FilterDisabledParams(opts language.BindToolsOptions) language.BindToolsOptions {
	opts.ToolChoice = ""
	opts.ParallelToolCalls = nil
	return opts
}

func (m filterDisabledStreamModel) WithStructuredOutput(
	name string, outputSchema schema.Schema, strict bool,
) filterDisabledStreamModel {
	m.streamStructuredModel = m.streamStructuredModel.WithStructuredOutput(name, outputSchema, strict)
	return m
}

// The model's DisabledParamsFilterer runs on the assembled bind options
// before BindToolsWithOptions (the assembly-site filter, base.py:2964).
func TestBindOptionsAppliesDisabledParamsFilterer(t *testing.T) {
	model := filterDisabledStreamModel{streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{ToolCalling: true})}
	model.response = messages.Message{
		Role: messages.RoleAI,
		ToolCalls: []messages.ToolCall{
			{ID: "c1", Name: "person", Args: map[string]any{"name": "Ada", "age": 37}},
		},
	}
	runnable, err := BindOptions[filterDisabledStreamModel, person](model, Options{
		Name:   "person",
		Schema: personSchema(),
		Method: MethodFunctionCalling,
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(model.rec.bindOpts) != 1 {
		t.Fatalf("bind calls: %d", len(model.rec.bindOpts))
	}
	if model.rec.bindOpts[0].ToolChoice != "" || model.rec.bindOpts[0].ParallelToolCalls != nil {
		t.Fatalf("disabled params must be filtered: %+v", model.rec.bindOpts[0])
	}
}

// strictConfigurerModel routes WithStructuredOutputStrict only.
type strictConfigurerModel struct {
	streamStructuredModel
}

func (m strictConfigurerModel) WithStructuredOutputStrict(
	name string, outputSchema schema.Schema, strict *bool,
) strictConfigurerModel {
	m.streamStructuredModel.rec.strictCalls = append(m.streamStructuredModel.rec.strictCalls,
		recordedStrictCall{name: name, schema: outputSchema, strict: strict})
	return m
}

func (m strictConfigurerModel) WithStructuredOutput(
	name string, outputSchema schema.Schema, strict bool,
) strictConfigurerModel {
	m.streamStructuredModel.rec.recordedStructuredCalls = append(m.streamStructuredModel.rec.recordedStructuredCalls,
		recordedStructuredCall{name: name, schema: outputSchema, strict: strict})
	return m
}

// StrictConfigurer receives the resolved tri-state: Strict=false without an
// override is nil (Python strict=None); the override wins; Strict=true is
// explicit true. Models without the interface keep the bool path (covered by
// the other tests recording recordedStructuredCalls).
func TestBindOptionsStrictConfigurerThreeState(t *testing.T) {
	cases := []struct {
		name string
		opts Options
		want *bool
	}{
		{"none → Python None", Options{Name: "person", Schema: personSchema()}, nil},
		{"strict true", Options{Name: "person", Schema: personSchema(), Strict: true}, boolPtr(true)},
		{"override false", Options{Name: "person", Schema: personSchema(), Strict: true, StrictOverride: boolPtr(false)}, boolPtr(false)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			model := strictConfigurerModel{streamStructuredModel: newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true})}
			model.response = messages.AI(`{"name":"Ada","age":37}`)
			runnable, err := BindOptions[strictConfigurerModel, person](model, tc.opts)
			if err != nil {
				t.Fatalf("bind: %v", err)
			}
			if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if len(model.rec.strictCalls) != 1 {
				t.Fatalf("strict configurer calls: %d", len(model.rec.strictCalls))
			}
			if !boolPtrEqual(model.rec.strictCalls[0].strict, tc.want) {
				t.Fatalf("strict hint: got %v want %v", model.rec.strictCalls[0].strict, tc.want)
			}
			if len(model.rec.recordedStructuredCalls) != 0 {
				t.Fatalf("bool path must not run for a StrictConfigurer: %+v", model.rec.recordedStructuredCalls)
			}
		})
	}
}

// The provider-validated shortcut: additional_kwargs["parsed"] (a map) is
// parsed directly, skipping the text — Python's _oai_structured_outputs_parser
// preference (base.py:4629-4643). The text here is garbage to prove it is
// unused.
func TestBindOptionsParsedKwargsShortcut(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true})
	response := messages.AI("this text is not json")
	response.AdditionalKwargs = map[string]any{
		"parsed": map[string]any{"name": "Ada", "age": 37},
	}
	model.response = response

	runnable, err := BindOptions[streamStructuredModel, person](model, Options{
		Name:   "person",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	got, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if got.Name != "Ada" || got.Age != 37 {
		t.Fatalf("parsed: %+v", got)
	}
}

// Options.Tools bind on top of the json_schema configuration
// (with_structured_output(tools=...), base.py:3023-3026).
func TestBindOptionsToolsBoundWithJSONSchema(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true, ToolCalling: true})
	model.response = messages.AI(`{"name":"Ada","age":37}`)
	extra, err := tools.NewFunc("helper", "extra tool", schema.Object(map[string]schema.Schema{
		"q": schema.String("query"),
	}), func(context.Context, map[string]any) (tools.Result, error) {
		return tools.Result{}, nil
	})
	if err != nil {
		t.Fatalf("new tool: %v", err)
	}
	runnable, err := BindOptions[streamStructuredModel, person](model, Options{
		Name:   "person",
		Schema: personSchema(),
		Tools:  []tools.Tool{extra},
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	// The base model implements WithStructuredOutputStrict, so the json_schema
	// configuration routes through the tri-state channel.
	if len(model.rec.strictCalls) != 1 {
		t.Fatalf("structured calls: %d", len(model.rec.strictCalls))
	}
	if len(model.rec.bindToolCounts) != 1 || model.rec.bindToolCounts[0] != 1 {
		t.Fatalf("extra tools must bind once: %+v", model.rec.bindToolCounts)
	}
}

// The model invocation carries the ls_structured_output_format run metadata
// (base.py:2969-3019): kwargs carry method and strict (nil strict = Python
// None for json_schema without a hint), plus the schema.
func TestBindOptionsThreadsStructuredOutputMetadata(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true})
	model.response = messages.AI(`{"name":"Ada","age":37}`)
	runnable, err := BindOptions[streamStructuredModel, person](model, Options{
		Name:   "person",
		Schema: personSchema(),
	})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	if _, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(model.rec.invokeMetadata) == 0 {
		t.Fatal("model invoke did not record metadata")
	}
	format, ok := model.rec.invokeMetadata[len(model.rec.invokeMetadata)-1]["ls_structured_output_format"].(map[string]any)
	if !ok {
		t.Fatalf("metadata: %#v", model.rec.invokeMetadata[len(model.rec.invokeMetadata)-1])
	}
	kwargs := format["kwargs"].(map[string]any)
	if kwargs["method"] != "json_schema" {
		t.Fatalf("method kwarg: %v", kwargs["method"])
	}
	if strict, present := kwargs["strict"]; present && strict != nil {
		t.Fatalf("strict kwarg should be None (nil) here, got %v", strict)
	}
	if format["schema"] == nil {
		t.Fatal("schema must ride the metadata")
	}

	strictModel := newStreamStructuredModel(language.ChatModelCapabilities{StructuredOutput: true})
	strictModel.response = messages.AI(`{"name":"Ada","age":37}`)
	strictRunnable, err := BindOptions[streamStructuredModel, person](strictModel, Options{
		Name:   "person",
		Schema: personSchema(),
		Strict: true,
	})
	if err != nil {
		t.Fatalf("bind strict: %v", err)
	}
	if _, err := strictRunnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
		t.Fatalf("invoke strict: %v", err)
	}
	strictFormat := strictModel.rec.invokeMetadata[len(strictModel.rec.invokeMetadata)-1]["ls_structured_output_format"].(map[string]any)
	if got := strictFormat["kwargs"].(map[string]any)["strict"]; got != true {
		t.Fatalf("strict kwarg: %v", got)
	}

	jsonModeModel := newStreamStructuredModel(language.ChatModelCapabilities{JSONMode: true})
	jsonModeModel.response = messages.AI(`{"name":"Ada"}`)
	jsonModeRunnable, err := BindOptions[streamStructuredModel, person](jsonModeModel, Options{
		Method: MethodJSONMode,
	})
	if err != nil {
		t.Fatalf("bind json mode: %v", err)
	}
	if _, err := jsonModeRunnable.Invoke(t.Context(), []messages.Message{messages.Human("extract person")}); err != nil {
		t.Fatalf("invoke json mode: %v", err)
	}
	jsonModeFormat := jsonModeModel.rec.invokeMetadata[len(jsonModeModel.rec.invokeMetadata)-1]["ls_structured_output_format"].(map[string]any)
	jsonModeKwargs := jsonModeFormat["kwargs"].(map[string]any)
	if jsonModeKwargs["method"] != "json_mode" {
		t.Fatalf("json_mode method kwarg: %v", jsonModeKwargs)
	}
	if _, present := jsonModeKwargs["strict"]; present {
		t.Fatalf("json_mode kwargs carry no strict (base.py:2983-2987): %v", jsonModeKwargs)
	}
}

// NewJSONSchemaStrict sets the tri-state markers; the legacy constructor
// leaves them zero (single-bool channel unchanged).
func TestJSONSchemaDualStrictMarkers(t *testing.T) {
	legacy := NewJSONSchema("p", personSchema(), true)
	if legacy.StrictFromConfigurer || legacy.StrictExplicit != nil {
		t.Fatalf("legacy path must keep zero markers: %+v", legacy)
	}

	none := NewJSONSchemaStrict("p", personSchema(), nil)
	if !none.StrictFromConfigurer || none.StrictExplicit != nil || none.Strict {
		t.Fatalf("None form: %+v", none)
	}
	hint := NewJSONSchemaStrict("p", personSchema(), boolPtr(true))
	if !hint.StrictFromConfigurer || hint.StrictExplicit == nil || !*hint.StrictExplicit || !hint.Strict {
		t.Fatalf("explicit true form: %+v", hint)
	}
	off := NewJSONSchemaStrict("p", personSchema(), boolPtr(false))
	if !off.StrictFromConfigurer || off.StrictExplicit == nil || *off.StrictExplicit || off.Strict {
		t.Fatalf("explicit false form: %+v", off)
	}
}

// json_mode without a schema decodes top-level arrays (regression guard for
// the verified-working behavior; JsonOutputParser branch, base.py:3033).
func TestBindOptionsJSONModeTopLevelArrayNoSchema(t *testing.T) {
	model := newStreamStructuredModel(language.ChatModelCapabilities{JSONMode: true})
	model.response = messages.AI(`[1, 2, 3]`)

	runnable, err := BindOptions[streamStructuredModel, any](model, Options{Method: MethodJSONMode})
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	got, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("list")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	arr, ok := got.([]any)
	if !ok || len(arr) != 3 {
		t.Fatalf("top-level array: %#v", got)
	}
}

// A missing tool call surfaces as *lcerrors.OutputParserException (the None
// divergence documented on firstToolCallArgs).
func TestFirstToolCallArgsErrorType(t *testing.T) {
	_, err := firstToolCallArgs(messages.AI("no calls"), "person")
	if err == nil {
		t.Fatal("expected error")
	}
	var parserErr *lcerrors.OutputParserException
	if !errors.As(err, &parserErr) {
		t.Fatalf("error type: %T", err)
	}
}
