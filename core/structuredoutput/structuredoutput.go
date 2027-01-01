package structuredoutput

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"reflect"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// JSONSchema configures provider-native structured output using a JSON schema.
//
// The Strict family of fields carries Python's strict tri-state (True / False
// / None) without disturbing the legacy Strict bool:
//
//   - StrictFromConfigurer is set only by NewJSONSchemaStrict (i.e. by models
//     configured through WithStructuredOutputStrict); the legacy
//     NewJSONSchema / WithStructuredOutput(bool) path leaves it false.
//   - StrictExplicit holds the explicit hint: nil with StrictFromConfigurer
//     true is Python's strict=None; a non-nil value is that explicit hint.
//
// A single *bool cannot express this: nil would ambiguously mean both
// "None via the strict configurer" and "unset via the legacy path". Partners
// read the pair to decide wire serialization (see the openai adapter's notes);
// providers with no strict wire field ignore both.
type JSONSchema struct {
	Name   string
	Schema schema.Schema
	Strict bool
	// StrictExplicit is the explicit strict hint (nil = Python strict=None).
	// Meaningful only together with StrictFromConfigurer.
	StrictExplicit *bool
	// StrictFromConfigurer marks this config as built by
	// WithStructuredOutputStrict (tri-state channel). The legacy
	// WithStructuredOutput(bool) path leaves it false and behaves exactly as
	// before.
	StrictFromConfigurer bool
}

// NewJSONSchema creates a structured output schema binding (legacy bool
// channel — StrictExplicit/StrictFromConfigurer stay zero).
func NewJSONSchema(name string, outputSchema schema.Schema, strict bool) JSONSchema {
	if name == "" {
		name = "structured_output"
	}
	return JSONSchema{
		Name:   name,
		Schema: outputSchema,
		Strict: strict,
	}
}

// NewJSONSchemaStrict creates a structured output schema binding through the
// tri-state channel: strict nil is Python's strict=None, non-nil values are
// explicit hints. Partners serialize None per their wire contract (OpenAI's
// json_schema response_format maps None to an explicit false,
// base.py:4604-4611).
func NewJSONSchemaStrict(name string, outputSchema schema.Schema, strict *bool) JSONSchema {
	cfg := NewJSONSchema(name, outputSchema, strict != nil && *strict)
	cfg.StrictExplicit = strict
	cfg.StrictFromConfigurer = true
	return cfg
}

// JSONSchemaModel is a chat model that can enable provider-native JSON-schema
// structured output and return a configured copy of itself.
type JSONSchemaModel[M language.ChatModel] interface {
	language.ChatModel
	WithStructuredOutput(name string, outputSchema schema.Schema, strict bool) M
}

// StrictConfigurer is the optional tri-state configuration channel for models
// that distinguish Python's strict=None from an explicit True/False
// (with_structured_output(strict=...)). Models implementing it receive the
// resolved three-state hint; models that do not keep the existing
// WithStructuredOutput(bool) path unchanged (zero breakage).
type StrictConfigurer[M language.ChatModel] interface {
	language.ChatModel
	WithStructuredOutputStrict(name string, outputSchema schema.Schema, strict *bool) M
}

// FunctionCallingBinder is the optional capability interface for chat models
// whose function_calling structured-output assembly replaces the generic
// forced-choice bind. The generic assembly (Python openai base.py:2963-2979)
// binds the schema as the single tool with tool_choice=<name> and
// parallel_tool_calls=False; langchain-anthropic instead gates the forced
// choice — dropping it when the model rejects forced tool choices
// (_supports_forced_tool_choice, chat_models.py:1191-1203) or when thinking is
// enabled/adaptive, warning the thinking admonition, and raising that same
// admonition when an unforced response carries no tool call at all
// (chat_models.py:3017-3053, 3377-3396) — the API answers a forced choice
// there with a 400. Models implementing this interface take over the bind;
// forced reports whether tool_choice actually forced the tool on the wire,
// and NoStructuredToolCallError supplies the error the parse face raises for
// an unforced no-tool-call response. The refusal and
// schema_enforcement_failed exemptions of Python's _raise_if_no_tool_calls
// (chat_models.py:3041-3050) are structural in the Go port: those two checks
// run before the function_calling parse branch and report their own errors.
type FunctionCallingBinder interface {
	language.ChatModel
	BindStructuredTool(name string, sch schema.Schema, strict *bool) (language.ChatModel, bool, error)
	NoStructuredToolCallError() error
}

// RefusalRaiser is the optional capability interface for chat models whose
// provider reports structured-output refusals beyond the standard refusal
// block: OpenAI's finish_reason="content_filter" and Responses
// incomplete_details.reason="content_filter" (_raise_on_refusal,
// base.py:4646-4659). Python wraps every with_structured_output method in
// _RefusalCheckedParser (base.py:4720-4745), whose invoke runs the provider
// check before the parser and whose transform checks every streamed chunk;
// the Go structured-output core runs the same checks at the two consumption
// points (structuredInvoke / structuredStream) through this interface on the
// resolved model. A raised error is a parse-stage failure: it surfaces as
// the runnable's error (include_raw=False) or in StructuredResult.ParsingError
// (include_raw=True), Python's with_fallbacks behavior.
type RefusalRaiser interface {
	RaiseOnRefusal(message messages.Message) error
}

// BindJSON configures provider-native JSON-schema output and parses the model's
// final text into T. Streaming emits partial parses (see structuredRunnable).
func BindJSON[M JSONSchemaModel[M], T any](
	model M,
	name string,
	outputSchema schema.Schema,
	strict bool,
) (runnables.Runnable[[]messages.Message, T], error) {
	if !model.Capabilities().StructuredOutput {
		return nil, fmt.Errorf("structured output is not supported")
	}
	// Divergence from the pre-streaming BindJSON: an empty name now falls
	// back to the schema title then "structured_output" (Python's
	// convert_to_openai_tool name derivation) instead of reaching the
	// provider as "".
	return BindOptions[M, T](model, Options{
		Name:   name,
		Schema: outputSchema,
		Strict: strict,
		Method: MethodJSONSchema,
	})
}

// Method selects how the model is steered toward the schema, mirroring
// Python's with_structured_output(method=...).
type Method string

const (
	// MethodJSONSchema uses provider-native JSON-schema response formatting.
	MethodJSONSchema Method = "json_schema"
	// MethodFunctionCalling binds the schema as a tool and parses the first
	// matching tool call's arguments (Python chat_models.py:2512-2527).
	MethodFunctionCalling Method = "function_calling"
	// MethodJSONMode constrains the model to emit valid JSON through the
	// provider's JSON mode (Python openai chat_models/base.py:2989: binds
	// response_format={"type": "json_object"}). The schema is never sent on
	// the wire — it is carried only for output parsing — and Python requires
	// the prompt to contain formatting instructions. Python supports this
	// method on the OpenAI chat models only: langchain-anthropic warns and
	// falls back to method="json_schema" (chat_models.py:3366-3368), and the
	// Google partner has no JSON mode. Go mirrors the anthropic behavior for
	// models declaring StructuredOutput without JSONMode (see validateMethod)
	// and still rejects the method for models that support neither.
	MethodJSONMode Method = "json_mode"
)

// JSONModeModel is a chat model that can constrain output to valid JSON via
// the provider's JSON mode and return a configured copy of itself.
type JSONModeModel[M language.ChatModel] interface {
	language.ChatModel
	WithJSONMode() M
}

// StructuredResult is the include_raw envelope, mirroring Python's
// {"raw", "parsed", "parsing_error"} dict: Raw is the model's message, Parsed
// is the structured value (zero value of T when ParsingError is non-nil),
// and ParsingError carries an output-parsing failure instead of raising.
type StructuredResult[T any] struct {
	Raw          messages.Message
	Parsed       T
	ParsingError error
}

// Options configures BindOptions/BindOptionsWithRaw. An empty Method is
// MethodJSONSchema. An empty Name falls back to the schema's "title", then
// "structured_output" (unused by MethodJSONMode, which sends no schema).
//
// For MethodJSONMode the schema is optional: when provided the model output is
// parsed and validated against it (Python's PydanticOutputParser branch),
// otherwise the output is only decoded as JSON (Python's JsonOutputParser
// branch). Python rejects an explicit `strict` argument outright for
// json_mode; Go cannot distinguish an unset bool from false, so only
// Strict=true is rejected.
type Options struct {
	Name   string
	Schema schema.Schema
	Strict bool
	Method Method
	// StrictOverride, when non-nil, is the explicit strict hint overriding
	// Strict: Python's with_structured_output(strict=...) over the model's
	// configured default. nil follows Strict (false without effect unless
	// Strict is true). Resolution: StrictOverride != nil wins; else Strict
	// true is &true; else the hint is nil (Python strict=None).
	StrictOverride *bool
	// Tools are additional tools bound alongside a MethodJSONSchema
	// configuration (Python with_structured_output(tools=...),
	// base.py:3023-3026 — the bound model keeps its response_format while
	// also exposing the tools).
	Tools []tools.Tool
	// TextSelector routes the streaming parser's text projection (see
	// outputparser.CumulativeParser.TextSelector). nil uses messages.Text.
	TextSelector func(messages.Message) string
}

// strictHint resolves the three-state strict value: StrictOverride wins when
// set, Strict=true maps to an explicit true, and otherwise the hint is nil —
// Python's strict=None.
func strictHint(opts Options) *bool {
	if opts.StrictOverride != nil {
		return opts.StrictOverride
	}
	if opts.Strict {
		hint := true
		return &hint
	}
	return nil
}

// parseError marks output-parsing failures so BindOptionsWithRaw can capture
// them in StructuredResult.ParsingError while model/invocation errors
// propagate (mirroring Python's parser_with_fallback scoping).
type parseError struct{ err error }

func (e parseError) Error() string { return e.err.Error() }
func (e parseError) Unwrap() error { return e.err }

// structuredName resolves the schema tool/response_format name: Options.Name,
// then the schema "title", then "structured_output".
func structuredName(opts Options) string {
	if opts.Name != "" {
		return opts.Name
	}
	if title, ok := opts.Schema["title"].(string); ok && title != "" {
		return title
	}
	return "structured_output"
}

// structuredRunnable replaces the bare runnables.NewFunc closures: it embeds
// Func so the Runnable surface (Invoke/Batch/InputSchema/OutputSchema and the
// invoke-side run events) is unchanged, and overrides Stream to emit partial
// parses instead of a single folded value. P is the parsed type; O is the
// runnable output (P itself, or StructuredResult[P] for include_raw).
type structuredRunnable[P any, O any] struct {
	runnables.Func[[]messages.Message, O]
	opts Options
	// resolve produces the method-configured model per call, plus the
	// function_calling bind's forced-choice flag: MethodJSONMode applies
	// WithJSONMode, MethodFunctionCalling binds the schema tool — through the
	// model's FunctionCallingBinder when it implements one, otherwise with
	// the generic tool_choice/parallel_tool_calls/strict bind — and
	// json_schema applies WithStructuredOutput(Strict) plus the optional
	// extra tools. Python configures once at with_structured_output time; Go
	// resolves per call so invoke-time bind failures keep surfacing at invoke
	// time.
	resolve func() (language.ChatModel, bool, error)
	// wrap converts an emitted partial into the runnable output
	// (identityPartial; the include_raw face folds through foldedRawStream
	// instead and never wraps).
	wrap func(partial P, acc messages.Message) O
	// includeRaw selects the folded streaming face of include_raw=True (see
	// Stream).
	includeRaw bool
}

func identityPartial[P any](partial P, _ messages.Message) P { return partial }

// Stream runs the configured model as a stream and emits the partial parses
// of the accumulated chunks (emit-on-change, 流尽即止 — the stream ends when
// the model's does, with no final strict parse; transform.py:127-148).
//
// Method routing:
//
//   - MethodJSONMode never goes through language.StreamStructured: the model
//     is configured with WithJSONMode and streamed plainly, so the wire shape
//     is the provider's JSON mode (format="json" / response_format
//     json_object) and the schema never reaches the wire — identical to the
//     invoke-side structuredInvoke json_mode branch, which keeps both faces
//     of the same Options on one wire contract. (Without this branch an
//     adapter whose StreamStructured sends `format: {}` for an empty schema
//     would split the two faces.)
//   - Every other method goes through language.StreamStructured over the
//     method-configured model (the schema is already applied by the model
//     configuration; StructuredStreamer implementations additionally receive
//     it natively).
//
// include_raw=False: refusals and parse failures terminate the stream as
// errors. include_raw=True streams the folded face instead — see
// foldedRawStream — so both faces of one Options share Python's contract.
func (r structuredRunnable[P, O]) Stream(
	ctx context.Context,
	input []messages.Message,
	runOpts ...runnables.Option,
) (runnables.Stream[O], error) {
	model, forced, err := r.resolve()
	if err != nil {
		return nil, err
	}
	metaOpts := append(append([]runnables.Option(nil), runOpts...), structuredOutputMetadata(r.opts))
	var upstream runnables.Stream[messages.Message]
	if r.opts.Method == MethodJSONMode {
		upstream, err = model.Stream(ctx, input, metaOpts...)
	} else {
		upstream, err = language.StreamStructured(ctx, model, input, r.opts.Schema, metaOpts...)
	}
	if err != nil {
		return nil, err
	}
	if r.includeRaw {
		// O is StructuredResult[P] by construction — BindOptionsWithRaw
		// builds structuredRunnable[T, StructuredResult[T]] — and the
		// dynamic assertion is the Go spelling of that constraint (the type
		// parameter cannot express "O == StructuredResult[P]" directly).
		folded, ok := any(&foldedRawStream[P]{
			upstream: upstream,
			opts:     r.opts,
			model:    model,
			forced:   forced,
		}).(runnables.Stream[O])
		if !ok {
			return nil, fmt.Errorf("structured output: include_raw stream type mismatch")
		}
		return folded, nil
	}
	parser := &outputparser.CumulativeParser[P]{TextSelector: r.opts.TextSelector}
	var refusalCheck func(messages.Message) error
	if raiser, ok := model.(RefusalRaiser); ok {
		refusalCheck = raiser.RaiseOnRefusal
	}
	return &structuredStream[P, O]{
		upstream:     upstream,
		parser:       parser,
		wrap:         r.wrap,
		refusalCheck: refusalCheck,
	}, nil
}

// foldedRawStream is the include_raw=True streaming face: it accumulates the
// whole model stream into one raw message, parses it once with the invoke
// face's parser, and emits exactly one StructuredResult — the final merged
// state of Python's RunnableMap(raw=llm) | parser_with_fallbacks
// (base.py:3045-3053). Python's stream face yields additive fragments
// (RunnablePassthrough.assign streams the passthrough and per-mapper-key
// chunks) that a merging consumer folds into one
// {"raw", "parsed", "parsing_error"} dict; the folded single envelope is that
// final merged state, computed in one step.
//
// Parse-stage failures — refusal, provider refusal report, schema enforcement
// stop, JSON/tool-args parse failure — land in ParsingError with a zero
// Parsed instead of terminating the stream. That is the documented Python
// contract ('parsing_error': BaseException | None, and the invoke face where
// the provider's OpenAIRefusalError lands in parsing_error, test_base.py:
// 6362-6378). Measured against this langchain checkout, Python's *streaming*
// face does not honor it: the happy path emits three additive fragments
// ({raw}/{parsed}/{parsing_error: None} — no progressive partials), and a
// parse error is never swallowed — one {raw} fragment goes out first, then
// the exception propagates straight to the caller and interrupts the stream.
// RunnableParallel._transform catches only StopIteration
// (runnables/base.py:4320-4321), but RunnablePassthrough.assign pulls the
// mapper's first chunk via first_map_chunk_future.result() only AFTER its
// passthrough branch has yielded the {raw} fragments (runnables/
// passthrough.py:543-588), so the exception escapes, and the fallbacks stream
// guard wraps only the first-chunk fetch (runnables/fallbacks.py:464-519)
// while the error fires on a later pull. parsing_error therefore stays None
// on the stream face; only the invoke face catches it into parsing_error.
// Go extends the invoke-face contract to the stream face — errors land in
// ParsingError here too — a registered divergence (DIVERGENCES.md,
// include_raw stream-face contract).
//
// Model-stage errors (transport failures and the like) still propagate as
// stream errors: Python's llm.stream raises out of RunnableMap before any
// parser runs. The one exception is a refusal-classified error (matching
// lcerrors.ErrModelRefusal) raised by the upstream stream itself — the openai
// adapters run Python's per-chunk _check_refusal inside their
// StreamStructured wrappers (raiseOnRefusal, base.py:4732-4745), so it
// surfaces from the model stream even though Python raises it from the parser
// stage. It folds into ParsingError like every parse-stage failure.
type foldedRawStream[P any] struct {
	upstream runnables.Stream[messages.Message]
	opts     Options
	model    language.ChatModel
	forced   bool
	done     bool
}

func (s *foldedRawStream[P]) Next(ctx context.Context) (StructuredResult[P], bool, error) {
	if s.done {
		return StructuredResult[P]{}, false, nil
	}
	acc := messages.Message{}
	started := false
	for {
		chunk, ok, err := s.upstream.Next(ctx)
		if err != nil {
			s.done = true
			if errors.Is(err, lcerrors.ErrModelRefusal) {
				return StructuredResult[P]{Raw: acc, ParsingError: err}, true, nil
			}
			return StructuredResult[P]{}, false, err
		}
		if !ok {
			break
		}
		if !started {
			acc = messages.Clone(chunk)
			started = true
		} else {
			acc = messages.MergeChunk(acc, chunk)
		}
	}
	s.done = true
	parsed, err := parseStructuredMessage[P](ctx, s.opts, acc, s.model, s.forced)
	if err != nil {
		return StructuredResult[P]{Raw: acc, ParsingError: err}, true, nil
	}
	return StructuredResult[P]{Raw: acc, Parsed: parsed}, true, nil
}

func (s *foldedRawStream[P]) Close() error {
	return s.upstream.Close()
}

// structuredStream adapts a message-chunk stream into the partial-parse
// stream. It is pull-based like every runnables.Stream (no channels).
type structuredStream[P any, O any] struct {
	upstream runnables.Stream[messages.Message]
	parser   *outputparser.CumulativeParser[P]
	wrap     func(partial P, acc messages.Message) O
	// refusalCheck is the resolved model's provider refusal report
	// (RefusalRaiser), checked on every chunk before the parser sees it —
	// Python's _check_refusal per streamed chunk (base.py:4666-4671, applied
	// at base.py:4732-4745). nil when the model reports refusals only through
	// the standard block the parser already checks.
	refusalCheck func(messages.Message) error
	done         bool
}

func (s *structuredStream[P, O]) Next(ctx context.Context) (O, bool, error) {
	var zero O
	for {
		if s.done {
			return zero, false, nil
		}
		chunk, ok, err := s.upstream.Next(ctx)
		if err != nil {
			s.done = true
			return zero, false, err
		}
		if !ok {
			// 流尽即止: no finish signal, no strict final parse
			// (transform.py:127-148).
			s.done = true
			return zero, false, nil
		}
		if s.refusalCheck != nil {
			if err := s.refusalCheck(chunk); err != nil {
				s.done = true
				return zero, false, err
			}
		}
		if err := s.parser.AddChunk(chunk); err != nil {
			s.done = true
			return zero, false, err
		}
		partial, emitted, err := s.parser.Next()
		if err != nil {
			s.done = true
			return zero, false, err
		}
		if !emitted {
			// The all-zero message chunk is a provider's [None] stand-in for
			// the pydantic json_schema face when the model answered with tool
			// calls instead (openai's toolCallAbortStream;
			// _oai_structured_outputs_parser returns None on tool_calls,
			// base.py:4637-4638, and RunnableLambda's transform streams the
			// one result as [None], runnables/base.py:5357-5399). Emit the
			// zero value for struct P — Python's pydantic branch — while the
			// dict branch (JsonOutputParser, cumulative) yields nothing for
			// an all-tool-call stream: the partial parse of empty text is
			// None, and None is never yielded (transform.py:143-148).
			if isStructType[P]() && isZeroValueChunk(chunk) {
				return s.wrap(partial, s.parser.Accumulated()), true, nil
			}
			continue
		}
		return s.wrap(partial, s.parser.Accumulated()), true, nil
	}
}

func (s *structuredStream[P, O]) Close() error {
	return s.upstream.Close()
}

// structuredOutputMetadata threads the ls_structured_output_format run
// metadata into the model invocation, the same dict Python attaches in all
// three with_structured_output methods (base.py:2969-3019): kwargs carry the
// method and strict (json_schema/function_calling; json_schema omits
// "strict"... see below), plus the schema. json_mode kwargs carry only the
// method (base.py:2983-2987).
func structuredOutputMetadata(opts Options) runnables.Option {
	method := opts.Method
	if method == "" {
		method = MethodJSONSchema // Python logs the resolved default method
	}
	kwargs := map[string]any{"method": string(method)}
	if method != MethodJSONMode {
		var strict any
		if hint := strictHint(opts); hint != nil {
			strict = *hint
		}
		kwargs["strict"] = strict // nil renders as JSON null = Python None
	}
	return runnables.WithMetadata("ls_structured_output_format", map[string]any{
		"kwargs": kwargs,
		"schema": opts.Schema,
	})
}

// BindOptions steers the model toward opts.Schema using opts.Method and
// parses the result into T. Parsing failures are returned as errors,
// mirroring Python with_structured_output(include_raw=False). Streaming emits
// partial parses (see structuredRunnable.Stream).
func BindOptions[M JSONSchemaModel[M], T any](
	model M,
	opts Options,
) (runnables.Runnable[[]messages.Message, T], error) {
	opts, err := validateMethod(model, opts)
	if err != nil {
		return nil, err
	}
	resolve := structuredResolve(model, opts)
	return structuredRunnable[T, T]{
		Func: runnables.NewFunc(
			func(ctx context.Context, input []messages.Message, runOpts ...runnables.Option) (T, error) {
				_, parsed, err := structuredInvoke[M, T](model, opts, ctx, input, runOpts)
				return parsed, err
			},
			model.InputSchema(),
			opts.Schema,
		),
		opts:    opts,
		resolve: resolve,
		wrap:    identityPartial[T],
	}, nil
}

// BindOptionsWithRaw mirrors Python with_structured_output(include_raw=True):
// the runnable returns a StructuredResult carrying the raw model message, the
// parsed value (zero on failure), and the parsing error instead of raising.
// Model invocation errors still propagate as errors.
func BindOptionsWithRaw[M JSONSchemaModel[M], T any](
	model M,
	opts Options,
) (runnables.Runnable[[]messages.Message, StructuredResult[T]], error) {
	opts, err := validateMethod(model, opts)
	if err != nil {
		return nil, err
	}
	resolve := structuredResolve(model, opts)
	return structuredRunnable[T, StructuredResult[T]]{
		Func: runnables.NewFunc(
			func(ctx context.Context, input []messages.Message, runOpts ...runnables.Option) (StructuredResult[T], error) {
				raw, parsed, err := structuredInvoke[M, T](model, opts, ctx, input, runOpts)
				if err == nil {
					return StructuredResult[T]{Raw: raw, Parsed: parsed}, nil
				}
				if pErr, ok := errors.AsType[parseError](err); ok {
					return StructuredResult[T]{Raw: raw, ParsingError: pErr.err}, nil
				}
				return StructuredResult[T]{}, err
			},
			model.InputSchema(),
			opts.Schema,
		),
		opts:       opts,
		resolve:    resolve,
		includeRaw: true,
	}, nil
}

// validateMethod recognizes and then validates the method. Recognition first:
// a json_mode request on a model that declares StructuredOutput but not
// JSONMode is anthropic's situation, which Python handles by warning and
// falling back to json_schema (chat_models.py:3366-3368) — Go rewrites
// opts.Method the same way. The unified validation then runs on the possibly
// rewritten method: json_schema and function_calling require a schema with
// Python's wording (ollama chat_models.py:1740-1745 — anthropic's schemaless
// json_schema reaches transform_schema(None) and raises TypeError upstream;
// both reject, so Go rejects with the shared message).
func validateMethod[M JSONSchemaModel[M]](model M, opts Options) (Options, error) {
	if opts.Method == MethodJSONMode &&
		!model.Capabilities().JSONMode &&
		model.Capabilities().StructuredOutput {
		slog.Warn("Unrecognized structured output method 'json_mode'. Defaulting to 'json_schema' method.")
		opts.Method = MethodJSONSchema
	}
	switch opts.Method {
	case "", MethodJSONSchema:
		if len(opts.Schema) == 0 {
			return opts, fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
				"schema must be specified when method is not 'json_mode'. Received None.")
		}
		if !model.Capabilities().StructuredOutput {
			return opts, fmt.Errorf("structured output is not supported")
		}
	case MethodFunctionCalling:
		if len(opts.Schema) == 0 {
			return opts, fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
				"schema must be specified when method is not 'json_mode'. Received None.")
		}
		if !model.Capabilities().ToolCalling {
			return opts, fmt.Errorf(
				"function calling structured output requires a model with tool calling support")
		}
	case MethodJSONMode:
		// Python raises before any other work: strict cannot be combined with
		// json_mode because the wire shape carries no schema to enforce.
		if opts.Strict {
			return opts, fmt.Errorf(`argument "strict" is not supported with method "json_mode"`)
		}
		if !model.Capabilities().JSONMode {
			return opts, fmt.Errorf(
				"json mode structured output requires a model with JSON mode support")
		}
	default:
		return opts, fmt.Errorf("unsupported structured output method %q", opts.Method)
	}
	return opts, nil
}

// structuredResolve builds the per-call model resolver for the method:
// MethodJSONMode applies WithJSONMode (schema never on the wire),
// MethodFunctionCalling binds the schema tool — through the model's
// FunctionCallingBinder when it implements one (anthropic's forced-choice
// gate), otherwise with the generic tool_choice / parallel_tool_calls=false /
// strict bind — and json_schema applies WithStructuredOutput(Strict) (or the
// tri-state WithStructuredOutputStrict when the model implements it) plus the
// optional extra tools.
//
// The second return value reports whether the function_calling bind actually
// forced the tool choice on the wire (always true for the generic bind,
// which sets tool_choice by name; a FunctionCallingBinder decides). The parse
// face needs it: only an unforced bind raises the provider's no-tool-call
// error (anthropic's thinking admonition, chat_models.py:3041-3050). Every
// other method reports false — the flag is meaningless there.
func structuredResolve[M JSONSchemaModel[M]](model M, opts Options) func() (language.ChatModel, bool, error) {
	return func() (language.ChatModel, bool, error) {
		switch opts.Method {
		case MethodJSONMode:
			modeModel, ok := any(model).(JSONModeModel[M])
			if !ok {
				return nil, false, fmt.Errorf(
					"json mode structured output requires a model with a WithJSONMode method",
				)
			}
			return modeModel.WithJSONMode(), false, nil
		case MethodFunctionCalling:
			if binder, ok := any(model).(FunctionCallingBinder); ok {
				return binder.BindStructuredTool(
					structuredName(opts), opts.Schema, strictHint(opts))
			}
			bound, err := bindStructuredSchemaTool(model, opts)
			return bound, true, err
		default:
			configured, err := configureStructuredSchema[M](model, opts)
			return configured, false, err
		}
	}
}

// bindStructuredSchemaTool binds the schema as the single forced tool, the Go
// form of Python's function_calling assembly (base.py:2963-2979):
// tool_choice=<tool name>, parallel_tool_calls=False and the strict
// tri-state. The model's DisabledParamsFilterer (Python
// _filter_disabled_params applied while assembling bind kwargs, base.py:2964
// and 3056-3068) runs before binding; BindToolsWithOptions itself never
// filters, matching Python's bind_tools. Models without ToolBinder degrade to
// plain BindTools — Python's bind_tools(tools, tool_choice=...) kwargs are
// likewise unavailable to a model that only implements the base signature.
func bindStructuredSchemaTool[M JSONSchemaModel[M]](model M, opts Options) (language.ChatModel, error) {
	name := structuredName(opts)
	tool, err := tools.NewFunc(
		name,
		"Structured output conforming to the requested schema",
		opts.Schema,
		func(context.Context, map[string]any) (tools.Result, error) {
			return tools.Result{}, fmt.Errorf("structured output schema tool %q is not invocable", name)
		},
	)
	if err != nil {
		return nil, err
	}
	noParallel := false
	bindOpts := language.BindToolsOptions{
		ToolChoice:        language.ToolChoice(name),
		ParallelToolCalls: &noParallel,
		Strict:            strictHint(opts),
	}
	if filterer, ok := any(model).(language.DisabledParamsFilterer); ok {
		bindOpts = filterer.FilterDisabledParams(bindOpts)
	}
	if binder, ok := any(model).(language.ToolBinder); ok {
		return binder.BindToolsWithOptions([]tools.Tool{tool}, bindOpts)
	}
	return model.BindTools([]tools.Tool{tool})
}

// configureStructuredSchema configures provider-native json_schema output.
// Models implementing StrictConfigurer receive the tri-state hint
// (Strict=false without an override is nil, i.e. Python strict=None);
// everything else keeps WithStructuredOutput(bool). Extra tools bind on top
// (base.py:3023-3026).
func configureStructuredSchema[M JSONSchemaModel[M]](model M, opts Options) (language.ChatModel, error) {
	name := structuredName(opts)
	var configured language.ChatModel
	if strictConfigurer, ok := any(model).(StrictConfigurer[M]); ok {
		configured = strictConfigurer.WithStructuredOutputStrict(name, opts.Schema, strictHint(opts))
	} else {
		configured = model.WithStructuredOutput(name, opts.Schema, opts.Strict)
	}
	if len(opts.Tools) == 0 {
		return configured, nil
	}
	return configured.BindTools(opts.Tools)
}

// structuredInvoke runs one structured-output call. Parse-stage failures are
// wrapped in parseError; everything else is returned as a plain error.
func structuredInvoke[M JSONSchemaModel[M], T any](
	model M,
	opts Options,
	ctx context.Context,
	input []messages.Message,
	runOpts []runnables.Option,
) (messages.Message, T, error) {
	var zero T
	resolved, forced, err := structuredResolve(model, opts)()
	if err != nil {
		return messages.Message{}, zero, err
	}
	message, err := resolved.Invoke(ctx, input, append(append([]runnables.Option(nil), runOpts...), structuredOutputMetadata(opts))...)
	if err != nil {
		return messages.Message{}, zero, err
	}
	parsed, err := parseStructuredMessage[T](ctx, opts, message, resolved, forced)
	if err != nil {
		return message, zero, parseError{err}
	}
	return message, parsed, nil
}

// parseStructuredMessage parses the model's final message for opts. Every
// branch checks refusal first — the standard refusal block plus, when the
// resolved model implements RefusalRaiser, the provider's own refusal report
// (OpenAI's content_filter stops, the Go stand-in for _RefusalCheckedParser
// wrapping every method, base.py:4720-4745) — and Anthropic's schema-enforcement
// stop reason (langchain-anthropic's _SchemaEnforcementCheck,
// output_parsers.py:104-123, #42592). The stop_reason key is currently written
// only by the anthropic adapter; for openai/gemini/ollama the check is an
// equivalent no-op (their non-test code never sets "stop_reason").
//
// resolved and forced come from the resolver: forced is the function_calling
// bind's forced-choice flag, and an unforced bind whose response carries no
// tool call at all raises the provider's no-tool-call error
// (FunctionCallingBinder.NoStructuredToolCallError — anthropic's thinking
// admonition via _raise_if_no_tool_calls, chat_models.py:3041-3050). The two
// exempt stop reasons Python checks there (refusal,
// schema_enforcement_failed) were already reported above, so reaching the
// function_calling branch means neither fired.
func parseStructuredMessage[T any](
	ctx context.Context,
	opts Options,
	message messages.Message,
	resolved language.ChatModel,
	forced bool,
) (T, error) {
	var zero T
	// The provider check runs first when the model reports its own refusals
	// (openai's _raise_on_refusal, base.py:4646-4659): its refusal-block
	// branch produces the OpenAIRefusalError subclass, and Python's
	// _RefusalCheckedParser raises that before any parser's own
	// raise_if_refused (base.py:4720-4745). Models without the interface
	// keep the standard block check (langchain_core's raise_if_refused).
	if raiser, ok := resolved.(RefusalRaiser); ok {
		if err := raiser.RaiseOnRefusal(message); err != nil {
			return zero, err
		}
	} else if err := outputparser.RaiseIfRefused(message); err != nil {
		return zero, err
	}
	if reason, _ := message.ResponseMetadata["stop_reason"].(string); reason == "schema_enforcement_failed" {
		return zero, &lcerrors.OutputParserException{
			Message: "The model's output did not match the requested schema " +
				"(`stop_reason='schema_enforcement_failed'`). Discard this response; " +
				"retrying the request can succeed.",
			LLMOutput: messages.Text(message),
		}
	}
	name := structuredName(opts)
	switch opts.Method {
	case MethodJSONMode:
		return parseJSONModeOutput[T](ctx, opts, messages.Text(message))
	case MethodFunctionCalling:
		if !forced && len(message.ToolCalls) == 0 {
			if binder, ok := resolved.(FunctionCallingBinder); ok {
				return zero, binder.NoStructuredToolCallError()
			}
		}
		args, err := firstToolCallArgs(message, name)
		if err != nil {
			return zero, err
		}
		data, err := json.Marshal(args)
		if err != nil {
			return zero, err
		}
		if isStructType[T]() {
			return outputparser.NewPydanticParser[T](opts.Schema).Parse(ctx, string(data))
		}
		return outputparser.NewJSONParser[T]("").Parse(ctx, string(data))
	default: // json_schema (and the empty default)
		// Invoke-face text projection: Python's parser mixins hook
		// parse_result — invoke and stream alike (langchain-anthropic's
		// _LastTextBlock, partners output_parsers.py:152-165) — so an
		// injected TextSelector (anthropic's last-text-block) governs the
		// final parse too, not just the streaming projection. nil keeps
		// messages.Text.
		text := messages.Text(message)
		if opts.TextSelector != nil {
			text = opts.TextSelector(message)
		}
		if isStructType[T]() {
			// Provider-validated shortcut: Python's
			// _oai_structured_outputs_parser prefers additional_kwargs
			// ["parsed"] over the text (base.py:4629-4643) — the provider's
			// already-validated object skips text parsing. The kwarg is
			// collected by the openai adapter on both invoke and stream;
			// core reads it generically.
			if parsed, ok := message.AdditionalKwargs["parsed"].(map[string]any); ok {
				data, err := json.Marshal(parsed)
				if err != nil {
					return zero, err
				}
				return outputparser.NewPydanticParser[T](opts.Schema).Parse(ctx, string(data))
			}
			return outputparser.NewPydanticParser[T](opts.Schema).Parse(ctx, text)
		}
		// dict branch: JsonOutputParser only decodes, no schema validation
		// (base.py:3033).
		return outputparser.NewJSONParser[T]("").Parse(ctx, text)
	}
}

// isStructType reports whether T is a struct — the Go stand-in for Python's
// is_pydantic_schema (a pydantic class vs a plain dict schema), which selects
// the validating parser from the decode-only one.
func isStructType[T any]() bool {
	return reflect.TypeFor[T]().Kind() == reflect.Struct
}

// isZeroValueChunk reports whether a streamed message chunk is the all-zero
// sentinel a provider emits as its [None] stand-in (openai's
// toolCallAbortStream). Real adapter chunks always carry a role
// (messages.AI and friends), so the sentinel is unambiguous on the wire.
func isZeroValueChunk(chunk messages.Message) bool {
	return chunk.Role == "" &&
		chunk.Content == "" &&
		len(chunk.ContentBlocks) == 0 &&
		len(chunk.ToolCalls) == 0 &&
		len(chunk.InvalidToolCalls) == 0 &&
		len(chunk.AdditionalKwargs) == 0 &&
		len(chunk.ResponseMetadata) == 0 &&
		chunk.UsageMetadata == (messages.UsageMetadata{})
}

// parseJSONModeOutput mirrors the Python json_mode parsing contract
// (chat_models/base.py:2999): a provided schema validates the decoded output
// (PydanticOutputParser), while a nil schema only decodes JSON
// (JsonOutputParser) without schema validation. Top-level arrays decode in
// both branches (verified: [1, 2, 3] parses for T=[]any and T=any with
// json.Number elements).
func parseJSONModeOutput[T any](ctx context.Context, opts Options, text string) (T, error) {
	if len(opts.Schema) == 0 {
		return outputparser.NewJSONParser[T]("").Parse(ctx, text)
	}
	return outputparser.NewPydanticParser[T](opts.Schema).Parse(ctx, text)
}

// firstToolCallArgs returns the args of the first tool call matching name.
// Divergence from Python: JsonOutputKeyToolsParser returns None when no tool
// call matches (parsed=None without an error); Go surfaces it as a parse
// error so a silent zero value is never mistaken for a valid parse.
func firstToolCallArgs(message messages.Message, name string) (map[string]any, error) {
	for _, call := range message.ToolCalls {
		if call.Name == name {
			if call.Args == nil {
				return map[string]any{}, nil
			}
			return call.Args, nil
		}
	}
	return nil, &lcerrors.OutputParserException{
		Message:   fmt.Sprintf("model did not return a tool call named %q", name),
		LLMOutput: messages.Text(message),
	}
}
