package agents

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// SchemaKind classifies how a structured-output schema is enforced. The Go
// port only produces JSON-schema specs, so SchemaKindJSONSchema is the sole
// value (Python langchain/agents/structured_output.py also has pydantic,
// dataclass, and typeddict kinds).
type SchemaKind string

const (
	// SchemaKindJSONSchema marks a SchemaSpec backed by a raw JSON schema.
	// Tool-call arguments are returned as-is without validation against it.
	SchemaKindJSONSchema SchemaKind = "json_schema"
)

// MultipleStructuredOutputsError is raised when the model returns multiple
// structured-output tool calls when only one is expected
// (Python langchain/agents/structured_output.py, MultipleStructuredOutputsError).
type MultipleStructuredOutputsError struct {
	ToolNames []string
	AIMessage messages.Message
}

// NewMultipleStructuredOutputsError builds the error for the structured-output
// tool calls the model emitted in aiMessage. ToolNames is copied.
func NewMultipleStructuredOutputsError(toolNames []string, aiMessage messages.Message) *MultipleStructuredOutputsError {
	return &MultipleStructuredOutputsError{
		ToolNames: append([]string(nil), toolNames...),
		AIMessage: aiMessage,
	}
}

// Error implements the error interface with Python's message text.
func (e *MultipleStructuredOutputsError) Error() string {
	return fmt.Sprintf(
		"Model incorrectly returned multiple structured responses (%s) when only one is expected.",
		strings.Join(e.ToolNames, ", "),
	)
}

// StructuredOutputValidationError is raised when structured-output tool call
// arguments fail to parse against the schema
// (Python langchain/agents/structured_output.py, StructuredOutputValidationError).
type StructuredOutputValidationError struct {
	ToolName  string
	Source    error
	AIMessage messages.Message
}

// NewStructuredOutputValidationError wraps the parse failure source for the
// failed tool, keeping the AI message so callers can inspect what the model
// produced.
func NewStructuredOutputValidationError(toolName string, source error, aiMessage messages.Message) *StructuredOutputValidationError {
	return &StructuredOutputValidationError{
		ToolName:  toolName,
		Source:    source,
		AIMessage: aiMessage,
	}
}

// Error implements the error interface with Python's message text.
func (e *StructuredOutputValidationError) Error() string {
	return fmt.Sprintf("Failed to parse structured output for tool '%s': %s.", e.ToolName, e.Source)
}

// Unwrap exposes the underlying parse error for errors.Is/errors.As.
func (e *StructuredOutputValidationError) Unwrap() error {
	return e.Source
}

// RefusalMessage returns the AI message the validation error was built from.
// It exists for the middleware package (which agents imports, so middleware
// cannot import agents back): ModelRefusalMiddleware matches it through a
// local interface with errors.As.
func (e *StructuredOutputValidationError) RefusalMessage() messages.Message {
	return e.AIMessage
}

// SchemaSpec describes one structured-output schema: the JSON schema plus the
// name, description, and strictness used when binding it (as a tool for
// ToolStrategy or as response_format for ProviderStrategy). The zero value is
// not usable; construct via NewSchemaSpec
// (Python langchain/agents/structured_output.py, _SchemaSpec).
type SchemaSpec struct {
	Schema      schema.Schema
	Name        string
	Description string
	SchemaKind  SchemaKind
	JSONSchema  schema.Schema
	Strict      *bool
}

// NewSchemaSpec builds a spec for jsonSchema with defaults matching Python:
// Name falls back to the schema's "title" (or a response_format_<uuid4[:4]>
// name when absent, structured_output.py:160-167), Description to the
// schema's "description", and SchemaKind/JSONSchema mirror the input.
func NewSchemaSpec(jsonSchema schema.Schema, opts ...SchemaSpecOption) SchemaSpec {
	spec := SchemaSpec{
		Schema:     jsonSchema,
		Name:       schemaName(jsonSchema),
		SchemaKind: SchemaKindJSONSchema,
		JSONSchema: jsonSchema,
	}
	if description, ok := jsonSchema["description"].(string); ok {
		spec.Description = description
	}
	for _, opt := range opts {
		opt(&spec)
	}
	return spec
}

// SchemaSpecOption customizes a SchemaSpec built by NewSchemaSpec.
type SchemaSpecOption func(*SchemaSpec)

// WithSchemaName overrides the spec name used for tool calling.
func WithSchemaName(name string) SchemaSpecOption {
	return func(spec *SchemaSpec) {
		spec.Name = name
	}
}

// WithSchemaDescription overrides the spec description shown to the model.
func WithSchemaDescription(description string) SchemaSpecOption {
	return func(spec *SchemaSpec) {
		spec.Description = description
	}
}

// ToolStrategy implements structured output via tool calling: the schema is
// bound as an artificial tool, and the model "calls" it to emit the response
// (Python langchain/agents/structured_output.py, ToolStrategy). When the
// schema declares "oneOf" variants, each becomes its own spec so any one
// variant may be called; multiple simultaneous calls raise
// MultipleStructuredOutputsError.
type ToolStrategy struct {
	Schema             schema.Schema
	SchemaSpecs        []SchemaSpec
	ToolMessageContent string
	HandleErrors       any
}

// ToolStrategyOption customizes a ToolStrategy built by NewToolStrategy.
type ToolStrategyOption func(*ToolStrategy)

// structuredOutputErrorTemplate mirrors Python's STRUCTURED_OUTPUT_ERROR_TEMPLATE
// (factory.py:113): the retry ToolMessage content shown to the model when a
// ToolStrategy error is retried via HandleErrors.
const structuredOutputErrorTemplate = "Error: %s\n Please fix your mistakes."

// handleStructuredOutputError mirrors Python's `_handle_structured_output_error`
// (factory.py:596-624): it decides whether a structured-output failure is
// retried by injecting an error ToolMessage back into the loop (shouldRetry
// true, with the message the model sees) or raised to the caller. Only a
// ToolStrategy participates (a nil strategy means no retry, matching Python's
// early return for non-ToolStrategy response formats).
//
// HandleErrors forms and their meaning:
//   - nil, true: retry every error with the default template. nil is treated
//     as true to match NewToolStrategy's default (Python's constructor
//     default is handle_errors=True).
//   - false: never retry; the error propagates.
//   - string: retry every error with this custom message.
//   - func(error) string: retry with the message the function returns.
//   - []string: retry only when the error's Unwrap chain contains an error
//     whose Go type name (base name, after the final dot) is listed — the Go
//     stand-in for Python's type[Exception] / tuple-of-types matching.
//   - any other type: no retry (Python cannot reach this case; an invalid Go
//     value raises rather than guessing).
func handleStructuredOutputError(strategy *ToolStrategy, exc error) (shouldRetry bool, message string) {
	if strategy == nil {
		return false, ""
	}
	switch handle := strategy.HandleErrors.(type) {
	case nil:
		return true, fmt.Sprintf(structuredOutputErrorTemplate, exc.Error())
	case bool:
		if !handle {
			return false, ""
		}
		return true, fmt.Sprintf(structuredOutputErrorTemplate, exc.Error())
	case string:
		return true, handle
	case func(error) string:
		return true, handle(exc)
	case []string:
		for _, typeName := range handle {
			if errorChainHasTypeName(exc, typeName) {
				return true, fmt.Sprintf(structuredOutputErrorTemplate, exc.Error())
			}
		}
		return false, ""
	default:
		return false, ""
	}
}

// errorChainHasTypeName reports whether exc or any error in its Unwrap chain
// has a Go type whose base name (after the final package dot) equals typeName.
func errorChainHasTypeName(exc error, typeName string) bool {
	for e := exc; e != nil; e = errors.Unwrap(e) {
		t := fmt.Sprintf("%T", e)
		if idx := strings.LastIndexByte(t, '.'); idx >= 0 {
			t = t[idx+1:]
		}
		if t == typeName {
			return true
		}
	}
	return false
}

// WithToolMessageContent sets the content of the ToolMessage returned when the
// model calls the structured-output tool (Python's tool_message_content).
func WithToolMessageContent(content string) ToolStrategyOption {
	return func(strategy *ToolStrategy) {
		strategy.ToolMessageContent = content
	}
}

// WithHandleErrors sets the retry strategy for structured-output parse
// failures; accepted forms are documented on handleStructuredOutputError
// (Python's handle_errors).
func WithHandleErrors(handleErrors any) ToolStrategyOption {
	return func(strategy *ToolStrategy) {
		strategy.HandleErrors = handleErrors
	}
}

// NewToolStrategy builds a strategy for jsonSchema with HandleErrors enabled
// (Python's default handle_errors=True); the schema's "oneOf" variants, if
// any, each get their own SchemaSpec.
func NewToolStrategy(jsonSchema schema.Schema, opts ...ToolStrategyOption) ToolStrategy {
	strategy := ToolStrategy{
		Schema:       jsonSchema,
		SchemaSpecs:  schemaSpecsFromSchema(jsonSchema),
		HandleErrors: true,
	}
	for _, opt := range opts {
		opt(&strategy)
	}
	return strategy
}

// ProviderStrategy implements structured output via the model provider's
// native response_format (Python langchain/agents/structured_output.py,
// ProviderStrategy); ToModelKwargs renders it as OpenAI-style json_schema
// kwargs.
type ProviderStrategy struct {
	Schema     schema.Schema
	SchemaSpec SchemaSpec
}

// ProviderStrategyOption customizes a ProviderStrategy built by
// NewProviderStrategy.
type ProviderStrategyOption func(*ProviderStrategy)

// WithStrict requests strict provider-side schema enforcement.
func WithStrict(strict bool) ProviderStrategyOption {
	return func(strategy *ProviderStrategy) {
		strategy.SchemaSpec.Strict = &strict
	}
}

// NewProviderStrategy builds a native structured-output strategy for
// jsonSchema; strict defaults to unset (nil).
func NewProviderStrategy(jsonSchema schema.Schema, opts ...ProviderStrategyOption) ProviderStrategy {
	strategy := ProviderStrategy{
		Schema:     jsonSchema,
		SchemaSpec: NewSchemaSpec(jsonSchema),
	}
	for _, opt := range opts {
		opt(&strategy)
	}
	return strategy
}

// ToModelKwargs renders the strategy as model kwargs that bind the schema as
// a native "json_schema" response_format (mirroring Python's to_model_kwargs).
func (s ProviderStrategy) ToModelKwargs() map[string]any {
	jsonSchema := map[string]any{
		"name":   s.SchemaSpec.Name,
		"schema": s.SchemaSpec.JSONSchema,
	}
	if s.SchemaSpec.Strict != nil && *s.SchemaSpec.Strict {
		jsonSchema["strict"] = true
	}
	return map[string]any{
		"response_format": map[string]any{
			"type":        "json_schema",
			"json_schema": jsonSchema,
		},
	}
}

// OutputToolBinding tracks the artificial structured-output tool of a
// ToolStrategy: the original schema, its kind, and the placeholder tool bound
// to the model (Python langchain/agents/structured_output.py,
// OutputToolBinding).
type OutputToolBinding struct {
	Schema     schema.Schema
	SchemaKind SchemaKind
	Tool       tools.Func
}

// OutputToolBindingFromSchemaSpec builds the binding's no-op tool from spec's
// name, description, and JSON schema.
func OutputToolBindingFromSchemaSpec(spec SchemaSpec) (OutputToolBinding, error) {
	tool, err := tools.NewFunc(
		spec.Name,
		spec.Description,
		spec.JSONSchema,
		func(context.Context, map[string]any) (tools.Result, error) {
			return tools.Result{}, nil
		},
	)
	if err != nil {
		return OutputToolBinding{}, err
	}
	return OutputToolBinding{
		Schema:     spec.Schema,
		SchemaKind: spec.SchemaKind,
		Tool:       tool,
	}, nil
}

// Parse validates the tool-call arguments against the raw JSON schema
// (best-effort) and returns them as the structured output.
//
// Divergence from Python: Python's raw-dict schemas are NOT validated — the
// ToolStrategy docstring warns that with a dict schema "the model's tool-call
// arguments are returned as-is without validation" and handle_errors is
// "effectively inert for dict schemas" (structured_output.py:225-232; its
// json_schema path in _parse_with_schema just returns data,
// structured_output.py:79-81). The Go port validates anyway, so a
// schema-violating single call actually reaches the HandleErrors retry/raise
// path (factory.py:1350-1367: StructuredOutputValidationError ->
// corrective ToolMessage or raise) — with only dict schemas expressible in
// Go, skipping validation would leave that whole path dead. Validation is
// best-effort: it reuses core's outputparser schema validation (the same
// validateSchema the PydanticParser runs) and returns its
// *lcerrors.OutputParserException verbatim; the ORIGINAL args map (not the
// parser's re-decoded copy) is what surfaces as structured_response.
func (b OutputToolBinding) Parse(toolArgs map[string]any) (map[string]any, error) {
	if len(b.Schema) > 0 {
		if data, err := json.Marshal(toolArgs); err == nil {
			parser := outputparser.NewPydanticParser[map[string]any](b.Schema)
			if _, perr := parser.Parse(context.Background(), string(data)); perr != nil {
				return nil, perr
			}
		}
		// A marshal failure leaves the args unvalidated: validation is
		// best-effort and must not invent a failure Python would not have.
	}
	return toolArgs, nil
}

// ProviderStrategyBinding tracks a native (ProviderStrategy) structured output
// binding so the agent can recognize and parse the model's JSON response
// without a tool call (Python langchain/agents/structured_output.py,
// ProviderStrategyBinding).
type ProviderStrategyBinding struct {
	Schema     schema.Schema
	SchemaKind SchemaKind
	Name       string
}

// ProviderStrategyBindingFromSchemaSpec copies the binding identity from spec.
func ProviderStrategyBindingFromSchemaSpec(spec SchemaSpec) ProviderStrategyBinding {
	return ProviderStrategyBinding{
		Schema:     spec.Schema,
		SchemaKind: spec.SchemaKind,
		Name:       spec.Name,
	}
}

// Parse decodes the response's text content as JSON into the structured
// output, failing when the model produced invalid JSON. When the joined text
// is not valid JSON, it retries once with the last non-empty text block
// (Python #42593): some models (e.g. Claude Opus 5.6 and Sonnet 5.6 with
// server tools) write text or stale JSON in text blocks before the tool
// call, and the structured output is the last text block on its own —
// joining the blocks, as extractTextContent does, would parse the wrong
// object or fail.
func (b ProviderStrategyBinding) Parse(response messages.Message) (map[string]any, error) {
	rawText := extractTextContent(response)
	var data map[string]any
	if err := json.Unmarshal([]byte(rawText), &data); err != nil {
		lastText := extractLastTextBlock(response)
		if lastText == nil || *lastText == rawText {
			return nil, b.jsonError(err)
		}
		if retryErr := json.Unmarshal([]byte(*lastText), &data); retryErr != nil {
			// The fallback must not hide a response with no valid JSON: the
			// error reported is the original one either way (Python raises
			// `_json_error(e) from e` in both branches).
			return nil, b.jsonError(err)
		}
	}
	return data, nil
}

// jsonError wraps a JSON parse failure of the structured output, mirroring
// Python's ProviderStrategyBinding._json_error.
func (b ProviderStrategyBinding) jsonError(err error) error {
	return fmt.Errorf(
		"native structured output expected valid JSON for %s, but parsing failed: %w",
		b.Name, err)
}

// extractLastTextBlock returns the text of the last non-empty text content
// block, or nil when there is none (Python
// ProviderStrategyBinding._extract_last_text_block, #42593). A plain-string
// content has no blocks to pick from.
func extractLastTextBlock(message messages.Message) *string {
	if message.Content != "" {
		return nil
	}
	for i := len(message.ContentBlocks) - 1; i >= 0; i-- {
		m := messages.BlockToMap(message.ContentBlocks[i])
		if m["type"] != "text" {
			continue
		}
		if text, ok := m["text"].(string); ok && strings.TrimSpace(text) != "" {
			t := text
			return &t
		}
	}
	return nil
}

// AutoStrategy lets the agent pick a structured-output strategy from the
// model's declared capabilities; see Resolve
// (Python langchain/agents/structured_output.py, AutoStrategy).
type AutoStrategy struct {
	Schema schema.Schema
}

// NewAutoStrategy builds an auto strategy for jsonSchema.
func NewAutoStrategy(jsonSchema schema.Schema) AutoStrategy {
	return AutoStrategy{Schema: jsonSchema}
}

// Resolve selects a concrete structured-output strategy provider-first,
// mirroring Python's auto-mode selection in `_get_bound_model`
// (factory.py:1430-1434): ProviderStrategy when the model supports the
// provider-native path, else ToolStrategy — never an error, since Python's
// ToolStrategy fallback is unconditional (a model without tool support only
// fails later, at bind_tools time).
//
// The returned value is a non-nil ToolStrategy or ProviderStrategy value of
// the same shape WithAgentResponseFormat accepts. Resolution is deterministic
// and side-effect-free. Note that Resolve cannot see the call's tools, so the
// Gemini<3-with-tools exception inside modelSupportsProviderStrategy cannot
// apply here; CreateAgent therefore does NOT resolve an AutoStrategy through
// this method — it only prepares the setup ToolStrategy tools at build time
// (factory.py:1097-1103) and defers the real, tools-aware decision to every
// model call (see resolveEffectiveResponseFormat). Resolve remains the
// standalone, tools-less mirror of that per-call decision.
func (s AutoStrategy) Resolve(model language.ChatModel) (any, error) {
	if modelSupportsProviderStrategy(model, nil) {
		return NewProviderStrategy(s.Schema), nil
	}
	return NewToolStrategy(s.Schema), nil
}

// schemaSpecsFromSchema expands jsonSchema into one SchemaSpec per leaf
// variant, recursing through nested oneOf the way Python's `_iter_variants`
// does (structured_output.py:255-267: a dict carrying "oneOf" yields its
// sub-variants' leaves, never itself; Python additionally recurses through
// typing.Union origins, which have no runtime Go representation). Non-map
// variants are skipped, matching the previous behavior.
func schemaSpecsFromSchema(jsonSchema schema.Schema) []SchemaSpec {
	var specs []SchemaSpec
	var add func(s schema.Schema)
	add = func(s schema.Schema) {
		if variants, ok := s["oneOf"].([]any); ok {
			for _, variant := range variants {
				switch v := variant.(type) {
				case schema.Schema:
					add(v)
				case map[string]any:
					add(schema.Schema(v))
				}
			}
			return
		}
		specs = append(specs, NewSchemaSpec(s))
	}
	add(jsonSchema)
	return specs
}

// schemaName returns the schema's "title" or, when absent/empty, a
// response_format_<uuid4[:4]> fallback (Python structured_output.py:160-167:
// `str(schema.get("title", f"response_format_{str(uuid.uuid4())[:4]}"))`).
// The per-call random suffix prevents two untitled schemas from colliding on
// the same "response_format" tool name.
func schemaName(jsonSchema schema.Schema) string {
	if title, ok := jsonSchema["title"].(string); ok && title != "" {
		return title
	}
	return "response_format_" + uuid.NewString()[:4]
}

func extractTextContent(message messages.Message) string {
	if message.Content != "" {
		return message.Content
	}
	var parts []string
	for _, block := range message.ContentBlocks {
		m := messages.BlockToMap(block)
		if text, ok := m["text"].(string); ok && m["type"] == "text" {
			parts = append(parts, text)
			continue
		}
		if content, ok := m["content"].(string); ok {
			parts = append(parts, content)
		}
	}
	return strings.Join(parts, "")
}
