package tools

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"sort"
	"strings"

	"github.com/projanvil/langchain-golang/core/documents"
	"github.com/projanvil/langchain-golang/core/retrievers"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/utils"
)

// Result is returned by a tool invocation.
type Result struct {
	Content  string         `json:"content,omitempty"`
	Artifact any            `json:"artifact,omitempty"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Tool is the shared executable tool contract.
type Tool interface {
	Name() string
	Description() string
	ArgsSchema() schema.Schema
	Invoke(ctx context.Context, input map[string]any) (Result, error)
}

// ReturnDirecter is an optional Tool extension marking a tool as
// return-direct, mirroring Python's `BaseTool.return_direct`: when every
// client-side tool call in the model's response targets return-direct tools,
// the agent loop ends after those tools execute instead of returning control
// to the model (Python's `_make_tools_to_model_edge` exit condition). Tool
// implementations opt in by implementing this interface; Func callers use
// Func.WithReturnDirect instead.
type ReturnDirecter interface {
	ReturnDirect() bool
}

// IsReturnDirect reports whether t declares itself return-direct via the
// optional ReturnDirecter interface. A tool that does not implement the
// interface (or a nil tool) is never return-direct.
func IsReturnDirect(t Tool) bool {
	if t == nil {
		return false
	}
	rd, ok := t.(ReturnDirecter)
	return ok && rd.ReturnDirect()
}

// ToolExtrer is an optional Tool extension exposing provider passthrough
// extras, mirroring Python's BaseTool.extras field: the map rides the tool
// into model binding, where integrations forward selected keys onto the
// provider tool definition (langchain_openai forwards defer_loading and
// async, chat_models/base.py:227). Func opts in via Func.WithExtras.
type ToolExtrer interface {
	Extras() map[string]any
}

// ExtrasOf reports the passthrough extras t declares via the optional
// ToolExtrer interface, or nil when t does not declare any.
func ExtrasOf(t Tool) map[string]any {
	if t == nil {
		return nil
	}
	if e, ok := t.(ToolExtrer); ok {
		return e.Extras()
	}
	return nil
}

// Simple is a single-input tool matching Python's Tool behavior. It accepts
// exactly one string input and exposes the backwards-compatible tool_input
// argument schema.
type Simple struct {
	name         string
	description  string
	fn           func(context.Context, string) (Result, error)
	returnDirect bool
}

// Func is a tool backed by a Go function and an explicit schema.
type Func struct {
	name         string
	description  string
	argsSchema   schema.Schema
	fn           func(context.Context, map[string]any) (Result, error)
	returnDirect bool
	// extras mirrors Python's BaseTool.extras: provider passthrough keys
	// binding integrations may forward onto the wire tool definition.
	extras map[string]any
}

// NewSimple creates a single-input tool.
func NewSimple(
	name string,
	description string,
	fn func(context.Context, string) (Result, error),
) (Simple, error) {
	if name == "" {
		return Simple{}, fmt.Errorf("tool name is required")
	}
	if fn == nil {
		return Simple{}, fmt.Errorf("tool function is required")
	}
	return Simple{name: name, description: description, fn: fn}, nil
}

// NewFunc creates a tool from an explicit schema and function.
func NewFunc(
	name string,
	description string,
	argsSchema schema.Schema,
	fn func(context.Context, map[string]any) (Result, error),
) (Func, error) {
	if name == "" {
		return Func{}, fmt.Errorf("tool name is required")
	}
	if fn == nil {
		return Func{}, fmt.Errorf("tool function is required")
	}
	if err := ValidateArgsSchema(argsSchema); err != nil {
		return Func{}, err
	}

	return Func{
		name:        name,
		description: description,
		argsSchema:  argsSchema,
		fn:          fn,
	}, nil
}

// NewStructuredFunc creates a multi-input structured tool. It is equivalent to
// NewFunc and exists to mirror Python's StructuredTool.from_function boundary.
func NewStructuredFunc(
	name string,
	description string,
	argsSchema schema.Schema,
	fn func(context.Context, map[string]any) (Result, error),
) (Func, error) {
	return NewFunc(name, description, argsSchema, fn)
}

// Name returns the tool name.
func (t Simple) Name() string {
	return t.name
}

// Description returns the tool description.
func (t Simple) Description() string {
	return t.description
}

// ArgsSchema returns the single-input tool schema.
func (t Simple) ArgsSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"tool_input": schema.String("tool input"),
	}, "tool_input")
}

// InvokeString executes the tool with a direct string input.
func (t Simple) InvokeString(ctx context.Context, input string) (Result, error) {
	if t.fn == nil {
		return Result{}, fmt.Errorf("tool function is required")
	}
	return t.fn(ctx, input)
}

// WithReturnDirect returns a copy of the Simple tool flagged return-direct,
// the single-input sibling of Func.WithReturnDirect (see ReturnDirecter).
func (t Simple) WithReturnDirect() Simple {
	t.returnDirect = true
	return t
}

// ReturnDirect reports whether the Simple tool is flagged return-direct,
// satisfying the optional ReturnDirecter interface (see IsReturnDirect).
func (t Simple) ReturnDirect() bool {
	return t.returnDirect
}

// Invoke executes the single-input tool from a map. The map must contain
// exactly one string value. Prefer key "tool_input"; a single alternate key is
// accepted for compatibility with structured dispatchers.
func (t Simple) Invoke(ctx context.Context, input map[string]any) (Result, error) {
	if len(input) != 1 {
		values := make([]any, 0, len(input))
		for _, value := range input {
			values = append(values, value)
		}
		return Result{}, fmt.Errorf("too many arguments to single-input tool %s: %v", t.name, values)
	}
	value, ok := input["tool_input"]
	if !ok {
		for _, candidate := range input {
			value = candidate
		}
	}
	text, ok := value.(string)
	if !ok {
		return Result{}, fmt.Errorf("single-input tool %s expects a string input", t.name)
	}
	return t.InvokeString(ctx, text)
}

// Name returns the tool name.
func (t Func) Name() string {
	return t.name
}

// Description returns the tool description.
func (t Func) Description() string {
	return t.description
}

// ArgsSchema returns the tool argument schema.
func (t Func) ArgsSchema() schema.Schema {
	return t.argsSchema
}

// Invoke executes the tool.
func (t Func) Invoke(ctx context.Context, input map[string]any) (Result, error) {
	if t.fn == nil {
		return Result{}, fmt.Errorf("tool function is required")
	}
	if err := ValidateCallArgs(t.argsSchema, input); err != nil {
		return Result{}, err
	}
	return t.fn(ctx, input)
}

// ValidateCallArgs checks a model-supplied argument map against the tool's
// schema the way Python's pydantic validation does before the function runs
// (base.py:779-907, extra="forbid" at 254-261): unknown keys and missing
// required keys are errors, so a malformed call surfaces as an error
// ToolMessage that guides the model to retry, instead of silently executing
// the tool with wrong or absent data. An empty schema (no object shape)
// validates nothing.
func ValidateCallArgs(argsSchema schema.Schema, input map[string]any) error {
	if argsSchema == nil || argsSchema["type"] != "object" {
		return nil
	}
	properties, _ := argsSchema["properties"].(map[string]any)
	if properties == nil {
		return nil
	}
	var problems []string
	// A schema declaring additionalProperties: true hands unknown-key
	// checking to the tool itself (Python's extra="allow" tools run their own
	// model_validator — e.g. deepagents' task tool with its UP per-key
	// message).
	if allow, _ := argsSchema["additionalProperties"].(bool); !allow {
		for name := range input {
			if _, known := properties[name]; !known {
				problems = append(problems, fmt.Sprintf("unexpected field %q", name))
			}
		}
	}
	if required, ok := argsSchema["required"].([]string); ok {
		for _, name := range required {
			if _, present := input[name]; !present {
				problems = append(problems, fmt.Sprintf("missing required field %q", name))
			}
		}
	}
	if len(problems) > 0 {
		sort.Strings(problems)
		return fmt.Errorf("invalid tool arguments: %s", strings.Join(problems, "; "))
	}
	return nil
}

// WithReturnDirect returns a copy of the Func flagged return-direct,
// mirroring Python's `tool.return_direct = True` on a BaseTool: when every
// client-side tool call in a model response targets return-direct tools, an
// agent built on this tool ends its loop after execution instead of handing
// the result back to the model. The original Func is left unchanged (Func is
// a value type), matching the codebase's copy-on-configure convention:
//
//	weather, _ := tools.NewFunc(...)
//	weather = weather.WithReturnDirect()
func (t Func) WithReturnDirect() Func {
	t.returnDirect = true
	return t
}

// ReturnDirect reports whether the Func is flagged return-direct,
// satisfying the optional ReturnDirecter interface (see IsReturnDirect).
func (t Func) ReturnDirect() bool {
	return t.returnDirect
}

// WithExtras returns a copy of the Func carrying provider passthrough extras,
// mirroring Python's @tool(extras={...}) / BaseTool.extras: the map rides the
// tool into model binding, where integrations forward selected keys onto the
// provider tool definition (langchain_openai's defer_loading and async,
// chat_models/base.py:227). The original Func is unchanged.
func (t Func) WithExtras(extras map[string]any) Func {
	t.extras = maps.Clone(extras)
	return t
}

// Extras returns the passthrough extras set by WithExtras, satisfying the
// optional ToolExtrer interface (see ExtrasOf).
func (t Func) Extras() map[string]any { return t.extras }

// ValidateArgsSchema checks the minimum JSON-schema shape expected by tool
// calling providers.
func ValidateArgsSchema(argsSchema schema.Schema) error {
	if argsSchema == nil {
		return nil
	}
	if typ, ok := argsSchema["type"].(string); ok && typ != "object" {
		return fmt.Errorf("tool args schema must be an object")
	}
	if props, ok := argsSchema["properties"]; ok {
		if _, ok := props.(map[string]any); !ok {
			return fmt.Errorf("tool args schema properties must be an object")
		}
	}
	return nil
}

// RenderTextDescription renders tool names and descriptions as plain text.
func RenderTextDescription(tools []Tool) string {
	lines := make([]string, 0, len(tools))
	for _, tool := range tools {
		lines = append(lines, fmt.Sprintf("%s - %s", tool.Name(), tool.Description()))
	}
	return strings.Join(lines, "\n")
}

// RenderTextDescriptionAndArgs renders tool names, descriptions, and JSON args.
func RenderTextDescriptionAndArgs(tools []Tool) string {
	lines := make([]string, 0, len(tools))
	for _, tool := range tools {
		args, err := json.Marshal(tool.ArgsSchema())
		if err != nil {
			args = []byte("{}")
		}
		lines = append(lines, fmt.Sprintf("%s - %s, args: %s", tool.Name(), tool.Description(), args))
	}
	return strings.Join(lines, "\n")
}

// ToFunctionSpec converts a Tool to a provider-neutral function-calling spec.
func ToFunctionSpec(tool Tool) (utils.FunctionSpec, error) {
	if tool == nil {
		return utils.FunctionSpec{}, fmt.Errorf("tool is required")
	}
	return utils.NewFunctionSpec(tool.Name(), tool.Description(), tool.ArgsSchema())
}

// ToOpenAIToolSpec converts a Tool to an OpenAI-style function tool object.
func ToOpenAIToolSpec(tool Tool) (utils.ToolSpec, error) {
	spec, err := ToFunctionSpec(tool)
	if err != nil {
		return utils.ToolSpec{}, err
	}
	return utils.ConvertToOpenAITool(spec), nil
}

// RetrieverToolOptions configures CreateRetrieverTool.
type RetrieverToolOptions struct {
	DocumentSeparator string
	IncludeArtifact   bool
	FormatDocument    func(documents.Document) string
}

// CreateRetrieverTool adapts a retriever into a structured query tool.
func CreateRetrieverTool(
	retriever retrievers.Retriever,
	name string,
	description string,
	opts RetrieverToolOptions,
) (Func, error) {
	if retriever == nil {
		return Func{}, fmt.Errorf("retriever is required")
	}
	separator := cmp.Or(opts.DocumentSeparator, "\n\n")
	formatDocument := opts.FormatDocument
	if formatDocument == nil {
		formatDocument = func(doc documents.Document) string { return doc.PageContent }
	}
	return NewFunc(
		name,
		description,
		schema.Object(map[string]schema.Schema{
			"query": schema.String("query to look up in retriever"),
		}, "query"),
		func(ctx context.Context, input map[string]any) (Result, error) {
			query, ok := input["query"].(string)
			if !ok || query == "" {
				return Result{}, fmt.Errorf("query must be a non-empty string")
			}
			// Route through retrievers.Invoke so the retrieval emits its
			// retriever_start/end/error run nested under the tool run, the
			// analog of Python's create_retriever_tool passing the tool
			// run's child run_manager into _get_relevant_documents
			// (tools/retriever.py).
			docs, err := retrievers.Invoke(ctx, retriever, query)
			if err != nil {
				return Result{}, err
			}
			parts := make([]string, len(docs))
			for i, doc := range docs {
				parts[i] = formatDocument(doc)
			}
			result := Result{Content: strings.Join(parts, separator)}
			if opts.IncludeArtifact {
				result.Artifact = docs
			}
			return result, nil
		},
	)
}
