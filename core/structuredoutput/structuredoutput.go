package structuredoutput

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// JSONSchema configures provider-native structured output using a JSON schema.
type JSONSchema struct {
	Name   string
	Schema schema.Schema
	Strict bool
}

// NewJSONSchema creates a structured output schema binding.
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

// JSONSchemaModel is a chat model that can enable provider-native JSON-schema
// structured output and return a configured copy of itself.
type JSONSchemaModel[M language.ChatModel] interface {
	language.ChatModel
	WithStructuredOutput(name string, outputSchema schema.Schema, strict bool) M
}

// BindJSON configures provider-native JSON-schema output and parses the model's
// final text into T.
func BindJSON[M JSONSchemaModel[M], T any](
	model M,
	name string,
	outputSchema schema.Schema,
	strict bool,
) (runnables.Runnable[[]messages.Message, T], error) {
	if !model.Capabilities().StructuredOutput {
		return nil, fmt.Errorf("structured output is not supported")
	}

	configured := model.WithStructuredOutput(name, outputSchema, strict)
	parser := outputparser.NewPydanticParser[T](outputSchema)
	return runnables.NewFunc(
		func(ctx context.Context, input []messages.Message, opts ...runnables.Option) (T, error) {
			message, err := configured.Invoke(ctx, input, opts...)
			if err != nil {
				var zero T
				return zero, err
			}
			return parser.Parse(ctx, message.Content)
		},
		configured.InputSchema(),
		outputSchema,
	), nil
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
	// falls back to method="json_schema", and the Google partner has no JSON
	// mode; in Go those models do not declare the JSONMode capability and the
	// method is rejected for them instead of silently switching semantics.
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
}

// parseError marks output-parsing failures so BindOptionsWithRaw can capture
// them in StructuredResult.ParsingError while model/invocation errors
// propagate (mirroring Python's parser_with_fallback scoping).
type parseError struct{ err error }

func (e parseError) Error() string { return e.err.Error() }
func (e parseError) Unwrap() error { return e.err }

// BindOptions steers the model toward opts.Schema using opts.Method and
// parses the result into T. Parsing failures are returned as errors,
// mirroring Python with_structured_output(include_raw=False).
func BindOptions[M JSONSchemaModel[M], T any](
	model M,
	opts Options,
) (runnables.Runnable[[]messages.Message, T], error) {
	if err := validateMethod(model, opts); err != nil {
		return nil, err
	}
	return runnables.NewFunc(
		func(ctx context.Context, input []messages.Message, runOpts ...runnables.Option) (T, error) {
			_, parsed, err := structuredInvoke[M, T](model, opts, ctx, input, runOpts)
			return parsed, err
		},
		model.InputSchema(),
		opts.Schema,
	), nil
}

// BindOptionsWithRaw mirrors Python with_structured_output(include_raw=True):
// the runnable returns a StructuredResult carrying the raw model message, the
// parsed value (zero on failure), and the parsing error instead of raising.
// Model invocation errors still propagate as errors.
func BindOptionsWithRaw[M JSONSchemaModel[M], T any](
	model M,
	opts Options,
) (runnables.Runnable[[]messages.Message, StructuredResult[T]], error) {
	if err := validateMethod(model, opts); err != nil {
		return nil, err
	}
	return runnables.NewFunc(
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
	), nil
}

func validateMethod[M JSONSchemaModel[M]](model M, opts Options) error {
	switch opts.Method {
	case "", MethodJSONSchema:
		if !model.Capabilities().StructuredOutput {
			return fmt.Errorf("structured output is not supported")
		}
	case MethodFunctionCalling:
		if !model.Capabilities().ToolCalling {
			return fmt.Errorf("function calling structured output requires a model with tool calling support")
		}
	case MethodJSONMode:
		// Python raises before any other work: strict cannot be combined with
		// json_mode because the wire shape carries no schema to enforce.
		if opts.Strict {
			return fmt.Errorf(`argument "strict" is not supported with method "json_mode"`)
		}
		if !model.Capabilities().JSONMode {
			return fmt.Errorf("json mode structured output requires a model with JSON mode support")
		}
	default:
		return fmt.Errorf("unsupported structured output method %q", opts.Method)
	}
	return nil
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
	name := opts.Name
	if name == "" {
		if title, ok := opts.Schema["title"].(string); ok && title != "" {
			name = title
		} else {
			name = "structured_output"
		}
	}
	parser := outputparser.NewPydanticParser[T](opts.Schema)

	if opts.Method == MethodJSONMode {
		modeModel, ok := any(model).(JSONModeModel[M])
		if !ok {
			return messages.Message{}, zero, fmt.Errorf(
				"json mode structured output requires a model with a WithJSONMode method",
			)
		}
		configured := modeModel.WithJSONMode()
		message, err := configured.Invoke(ctx, input, runOpts...)
		if err != nil {
			return messages.Message{}, zero, err
		}
		parsed, err := parseJSONModeOutput[T](ctx, opts, message.Content)
		if err != nil {
			return message, zero, parseError{err}
		}
		return message, parsed, nil
	}

	if opts.Method == MethodFunctionCalling {
		tool, err := tools.NewFunc(
			name,
			"Structured output conforming to the requested schema",
			opts.Schema,
			func(context.Context, map[string]any) (tools.Result, error) {
				return tools.Result{}, fmt.Errorf("structured output schema tool %q is not invocable", name)
			},
		)
		if err != nil {
			return messages.Message{}, zero, err
		}
		bound, err := model.BindTools([]tools.Tool{tool})
		if err != nil {
			return messages.Message{}, zero, err
		}
		message, err := bound.Invoke(ctx, input, runOpts...)
		if err != nil {
			return messages.Message{}, zero, err
		}
		args, err := firstToolCallArgs(message, name)
		if err != nil {
			return message, zero, parseError{err}
		}
		data, err := json.Marshal(args)
		if err != nil {
			return message, zero, parseError{err}
		}
		parsed, err := parser.Parse(ctx, string(data))
		if err != nil {
			return message, zero, parseError{err}
		}
		return message, parsed, nil
	}

	configured := model.WithStructuredOutput(name, opts.Schema, opts.Strict)
	message, err := configured.Invoke(ctx, input, runOpts...)
	if err != nil {
		return messages.Message{}, zero, err
	}
	parsed, err := parser.Parse(ctx, message.Content)
	if err != nil {
		return message, zero, parseError{err}
	}
	return message, parsed, nil
}

// parseJSONModeOutput mirrors the Python json_mode parsing contract
// (chat_models/base.py:2999): a provided schema validates the decoded output
// (PydanticOutputParser), while a nil schema only decodes JSON
// (JsonOutputParser) without schema validation.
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
	return nil, fmt.Errorf("model did not return a tool call named %q", name)
}
