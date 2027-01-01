package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
	"github.com/projanvil/langchain-golang/core/tools"
)

// Compile-time guard: ChatModel satisfies structuredoutput.JSONSchemaModel so
// core's structuredoutput.BindOptions/BindOptionsWithRaw accept it (Python
// with_structured_output on ChatAnthropic, both methods).
var _ structuredoutput.JSONSchemaModel[ChatModel] = ChatModel{}

// Compile-time guard: ChatModel satisfies the optional
// language.StructuredStreamer capability — the json_schema text path and the
// function_calling tool-args projection below — along the ToolBinder /
// FinishSignalChecker optional-interface convention.
var _ language.StructuredStreamer = ChatModel{}

// Compile-time guard: ChatModel satisfies structuredoutput.FunctionCallingBinder
// so core's function_calling resolver (structuredoutput.structuredResolve)
// delegates the with_structured_output bind to bindStructuredModel's
// forced-choice gate instead of the generic tool_choice=<name> bind
// (chat_models.py:3380-3396).
var _ structuredoutput.FunctionCallingBinder = ChatModel{}

// WithStructuredOutput returns a copy of the model configured for Anthropic's
// native JSON-schema structured output — Python's
// with_structured_output(method="json_schema"): self.bind(output_config=
// {"format": _convert_to_anthropic_output_config_format(schema)},
// chat_models.py:3404-3410). The format payload carries only {"type":
// "json_schema", "schema": ...}: the API's output_config.format has no name or
// strict field (anthropic-sdk-python types/beta/beta_json_output_format_param.py),
// so name and strict are accepted for the structuredoutput.JSONSchemaModel
// signature and ignored here (strictness rides tool definitions only, via
// BindToolsStrict / BindToolsOptions.Strict).
//
// Like Python, the schema is transformed once at configuration time
// (transformSchema); a schema the transform rejects is recorded and surfaces
// at request-build time, because a Go copy method cannot fail (the same
// deferral WithEffort uses for its pydantic Literal validation).
func (m ChatModel) WithStructuredOutput(
	name string,
	outputSchema schema.Schema,
	strict bool,
) ChatModel {
	_ = name
	_ = strict
	next := m
	transformed, err := transformSchema(outputSchema)
	if err != nil {
		next.structuredErr = fmt.Errorf(
			"anthropic %s: transform structured output schema: %w",
			m.config.Model, err)
		return next
	}
	// Python merges the bind-kwarg output_config over the constructor dict
	// (chat_models.py:2314-2326: constructor first, the request kwarg updates
	// on top), so a constructor task_budget/effort survives while "format"
	// wins.
	merged := cloneAnyMap(m.outputConfig)
	if merged == nil {
		merged = map[string]any{}
	}
	merged["format"] = map[string]any{"type": "json_schema", "schema": transformed}
	next.outputConfig = merged
	return next
}

// --- transform_schema (anthropic-sdk-python lib/_parse/_transform.py:130-268) ---

// supportedStringFormats mirrors the SDK's SupportedStringFormats
// (lib/_parse/_transform.py:83-95): the only string formats the API
// understands natively; any other format degrades into the description.
var supportedStringFormats = map[string]bool{
	"date-time": true,
	"time":      true,
	"date":      true,
	"duration":  true,
	"email":     true,
	"hostname":  true,
	"uri":       true,
	"ipv4":      true,
	"ipv6":      true,
	"uuid":      true,
}

// transformSchema is the Go port of the anthropic SDK's transform_schema
// (lib/_parse/_transform.py:130-268; the vendored copy under
// Corpit/evaljudge/.venv site-packages is the single reference), which
// normalizes a JSON schema into the strict subset the Messages API accepts:
//
//   - $defs recurses first, before the $ref early-return, so a root
//     {"$ref": "#/$defs/X", "$defs": {...}} keeps its definitions
//     (:165-171);
//   - a $ref early-returns, keeping only itself and a sibling description
//     (:173-179);
//   - enum/const survive only when all values are primitives (null, string,
//     number, bool), and their presence drops the type (:186-195);
//   - anyOf/oneOf normalize to anyOf, allOf is kept, each variant recursing
//     (:197-202); with no combinator and no literal, a type is required or
//     the transform fails (:203-208);
//   - object forces recursively transformed properties,
//     additionalProperties:false, and passes required through (:220-229);
//   - string keeps only whitelisted formats; anything else degrades into the
//     description (:231-237);
//   - array recurses items and keeps minItems only at 0/1 (:243-248);
//   - leftover keys append "{key: value, ...}" to the description
//     (:255-264).
//
// Language divergences, both noted here only: Python receives pydantic model
// classes as well as dicts (its inspect.isclass branch, :158-159) — Go
// callers pass an already-built schema.Schema; and the leftover-keys join
// iterates sorted keys because a Go map has no insertion order.
func transformSchema(jsonSchema schema.Schema) (schema.Schema, error) {
	strictSchema := schema.Schema{}
	// Python copies the input ({**json_schema}, :162) so its pops never touch
	// the caller's dict; equally shallow here — nested values are only read,
	// never mutated.
	js := maps.Clone(jsonSchema)
	if js == nil {
		js = schema.Schema{}
	}

	if defs, ok := js["$defs"]; ok {
		delete(js, "$defs")
		defsMap, ok := asSchemaMap(defs)
		if !ok {
			return nil, fmt.Errorf("$defs must be an object, got %T", defs)
		}
		strictDefs := map[string]any{}
		strictSchema["$defs"] = strictDefs
		for name, sub := range defsMap {
			transformed, err := transformSchemaValue(sub)
			if err != nil {
				return nil, err
			}
			strictDefs[name] = transformed
		}
	}

	if ref, ok := js["$ref"]; ok {
		delete(js, "$ref")
		strictSchema["$ref"] = ref
		if description, ok := js["description"]; ok && description != nil {
			delete(js, "description")
			strictSchema["description"] = description
		}
		return strictSchema, nil
	}

	var typeValue any
	if t, ok := js["type"]; ok {
		delete(js, "type")
		typeValue = t
	}
	// popValue removes and returns a key (nil when absent) — Python's
	// pop(key, None), where absent and explicit null both skip the is_list
	// branch below.
	popValue := func(key string) any {
		value, ok := js[key]
		if !ok {
			return nil
		}
		delete(js, key)
		return value
	}
	anyOf := popValue("anyOf")
	oneOf := popValue("oneOf")
	allOf := popValue("allOf")

	if enum, ok := js["enum"]; ok {
		if values, isList := anyList(enum); isList && len(values) > 0 && allPrimitive(values) {
			strictSchema["enum"] = append([]any(nil), values...)
			delete(js, "enum")
		}
	}
	if constant, ok := js["const"]; ok && isPrimitive(constant) {
		strictSchema["const"] = constant
		delete(js, "const")
	}
	_, hasEnum := strictSchema["enum"]
	_, hasConst := strictSchema["const"]
	hasLiterals := hasEnum || hasConst
	if hasLiterals {
		typeValue = nil
	}
	typeString, typeIsString := typeValue.(string)

	if variants, ok := anyList(anyOf); ok {
		transformed, err := transformVariantList(variants)
		if err != nil {
			return nil, err
		}
		strictSchema["anyOf"] = transformed
	} else if variants, ok := anyList(oneOf); ok {
		transformed, err := transformVariantList(variants)
		if err != nil {
			return nil, err
		}
		strictSchema["anyOf"] = transformed
	} else if variants, ok := anyList(allOf); ok {
		transformed, err := transformVariantList(variants)
		if err != nil {
			return nil, err
		}
		strictSchema["allOf"] = transformed
	} else if !hasLiterals {
		if typeValue == nil {
			return nil, fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
				"Schema must have a 'type', 'anyOf', 'oneOf', or 'allOf' field, " +
					"or a 'const' or non-empty 'enum' of strings, numbers, " +
					"booleans, or null.")
		}
		strictSchema["type"] = typeValue
	}

	if description, ok := js["description"]; ok && description != nil {
		delete(js, "description")
		strictSchema["description"] = description
	}
	if title, ok := js["title"]; ok && title != nil {
		delete(js, "title")
		strictSchema["title"] = title
	}

	switch {
	case typeIsString && typeString == "object":
		properties, present := js["properties"]
		if present {
			delete(js, "properties")
		}
		propertiesMap, ok := asSchemaMap(properties)
		if present && !ok {
			return nil, fmt.Errorf("properties must be an object, got %T", properties)
		}
		strictProperties := map[string]any{}
		for key, sub := range propertiesMap {
			transformed, err := transformSchemaValue(sub)
			if err != nil {
				return nil, err
			}
			strictProperties[key] = transformed
		}
		strictSchema["properties"] = strictProperties
		delete(js, "additionalProperties")
		strictSchema["additionalProperties"] = false
		if required, ok := js["required"]; ok {
			delete(js, "required")
			if list, isList := anyList(required); isList {
				strictSchema["required"] = append([]any(nil), list...)
			} else {
				strictSchema["required"] = required
			}
		}
	case typeIsString && typeString == "string":
		if format, ok := js["format"]; ok {
			delete(js, "format")
			if pythonTruthy(format) {
				if formatString, isString := format.(string); isString && supportedStringFormats[formatString] {
					strictSchema["format"] = format
				} else {
					// Add it back so it is treated as an extra property and
					// appended to the description (:235-237).
					js["format"] = format
				}
			}
		}
	case typeIsString && typeString == "array":
		if items, ok := js["items"]; ok {
			delete(js, "items")
			transformed, err := transformSchemaValue(items)
			if err != nil {
				return nil, err
			}
			strictSchema["items"] = transformed
		}
		if minItems, ok := js["minItems"]; ok {
			delete(js, "minItems")
			if minItems != nil {
				if isZeroOrOne(minItems) {
					strictSchema["minItems"] = minItems
				} else {
					// Add it back so it is treated as an extra property and
					// appended to the description (:246-248).
					js["minItems"] = minItems
				}
			}
		}
	case !typeIsString && typeValue == nil:
		// A type dropped by literals or satisfied by a combinator passes
		// (:250-251's `type_ is None`).
	case typeIsString && slices.Contains([]string{"boolean", "integer", "number", "null"}, typeString):
		// The remaining supported scalar types pass through (:250-251).
	default:
		// Python's assert_never (:252): a type value outside the supported
		// set (e.g. a union list) fails the transform.
		return nil, fmt.Errorf("unsupported schema type %v", typeValue)
	}

	if len(js) > 0 {
		parts := make([]string, 0, len(js))
		for _, key := range slices.Sorted(maps.Keys(js)) {
			parts = append(parts, key+": "+pythonStr(js[key]))
		}
		base := ""
		if description, ok := strictSchema["description"]; ok && description != nil {
			base = pythonStr(description) + "\n\n"
		}
		strictSchema["description"] = base + "{" + strings.Join(parts, ", ") + "}"
	}
	return strictSchema, nil
}

// transformVariantList recurses into an anyOf/oneOf/allOf variant list
// (_transform.py:197-202).
func transformVariantList(variants []any) ([]any, error) {
	out := make([]any, len(variants))
	for i, variant := range variants {
		transformed, err := transformSchemaValue(variant)
		if err != nil {
			return nil, err
		}
		out[i] = transformed
	}
	return out, nil
}

// transformSchemaValue recurses into one nested schema value, failing the way
// Python's transform_schema does when handed a non-mapping.
func transformSchemaValue(value any) (map[string]any, error) {
	m, ok := asSchemaMap(value)
	if !ok {
		return nil, fmt.Errorf("schema must be an object, got %T", value)
	}
	return transformSchema(m)
}

// asSchemaMap normalizes a nested schema value: Go-built schemas carry
// schema.Schema (a named map type), decoded ones map[string]any.
func asSchemaMap(value any) (map[string]any, bool) {
	switch v := value.(type) {
	case map[string]any:
		return v, true
	case schema.Schema:
		return v, true
	}
	return nil, false
}

// anyList normalizes a decoded JSON array ([]any) or a Go-built schema slice
// ([]schema.Schema) to []any — the two shapes a schema value can carry where
// Python always sees list.
func anyList(value any) ([]any, bool) {
	switch v := value.(type) {
	case []any:
		return v, true
	case []schema.Schema:
		out := make([]any, len(v))
		for i, s := range v {
			out[i] = s
		}
		return out, true
	}
	return nil, false
}

// isPrimitive mirrors the SDK's is_primitive (_transform.py:270-271): null,
// strings, numbers, and booleans. json.Number covers schemas decoded with
// UseNumber.
func isPrimitive(value any) bool {
	switch value.(type) {
	case nil, string, bool, int, int64, float64, json.Number:
		return true
	}
	return false
}

func allPrimitive(values []any) bool {
	for _, value := range values {
		if !isPrimitive(value) {
			return false
		}
	}
	return true
}

// isZeroOrOne compares a numeric schema value with 0 and 1 the way Python's
// `min_items == 0 or min_items == 1` does (:244).
func isZeroOrOne(value any) bool {
	switch v := value.(type) {
	case int:
		return v == 0 || v == 1
	case int64:
		return v == 0 || v == 1
	case float64:
		return v == 0 || v == 1
	case json.Number:
		f, err := v.Float64()
		return err == nil && (f == 0 || f == 1)
	}
	return false
}

// pythonTruthy mirrors Python truthiness for the decoded-JSON values a schema
// carries: nil, false, 0, and "" are falsy; everything else is truthy.
func pythonTruthy(value any) bool {
	switch v := value.(type) {
	case nil:
		return false
	case bool:
		return v
	case string:
		return v != ""
	case int:
		return v != 0
	case int64:
		return v != 0
	case float64:
		return v != 0
	case json.Number:
		f, err := v.Float64()
		return err == nil && f != 0
	}
	return true
}

// pythonStr renders a decoded schema value the way Python's f-string does for
// the leftover-keys appendix (_transform.py:262: f"{key}: {value}"): strings
// bare, bools/None with their Python spellings, numbers in decimal form.
// Composite values render in Go's fmt form — Python's dict/list reprs differ
// textually, which only affects the cosmetic description appendix, never the
// schema semantics.
func pythonStr(value any) string {
	switch v := value.(type) {
	case nil:
		return "None"
	case bool:
		if v {
			return "True"
		}
		return "False"
	case string:
		return v
	}
	return fmt.Sprint(value)
}

// --- streaming structured output (language.StructuredStreamer) ---

// StreamStructured implements language.StructuredStreamer, dispatching on how
// the model was configured — the streaming counterpart of Python's two
// with_structured_output methods:
//
//   - json_schema (outputConfig carries a "format" key, set by
//     WithStructuredOutput): chunks are text deltas, so they are forwarded
//     verbatim; progressiveness comes from core's CumulativeParser plus this
//     package's TextSelector (BindStructuredOutput injects LastTextBlockText).
//   - otherwise the function_calling path: the schema is bound as the single
//     tool (bindStructuredModel — the same gate InvokeStructured applies) and
//     the wrapper projects the underlying chunks to tool-args text only.
//
// Both paths end with the stream-end validation below (the stop reason
// arrives on the last chunk's message_delta, stream.go:302-321).
func (m ChatModel) StreamStructured(
	ctx context.Context,
	input []messages.Message,
	sch schema.Schema,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	if _, isJSONSchemaFormat := m.outputConfig["format"]; isJSONSchemaFormat {
		upstream, err := m.Stream(ctx, input, opts...)
		if err != nil {
			return nil, err
		}
		// The passthrough path forwards chunks as-is: a disabled (empty-name)
		// filter keeps Next's single projection line nil-safe.
		return &structuredProjectionStream{upstream: upstream, filter: messages.NewToolArgsFilter("")}, nil
	}
	bound, forced, err := m.bindStructuredModel(structuredOutputToolName(sch), sch)
	if err != nil {
		return nil, err
	}
	upstream, err := bound.Stream(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return &structuredProjectionStream{
		upstream: upstream,
		project:  true,
		forced:   forced,
		model:    m.config.Model,
		// The key_name filter (openai_tools.py:305-312) on the wire: only
		// the bound structured tool's argument slices project — a call for
		// any other tool name stays out of the accumulated JSON.
		filter: messages.NewToolArgsFilter(structuredOutputToolName(sch)),
	}, nil
}

// structuredProjectionStream adapts a structured-output model stream for
// core's cumulative parser. In the projection (function_calling) mode it
// consumes the underlying chunks and forwards ONLY the structured tool's
// tool-args text — the partial_json slices (ToolCallChunkBlock.Args,
// stream.go:647-651) and a content_block_start(tool_use) whose start block
// already carries the complete input (stream.go:446-452 marshals it into
// Args; an empty {} start seeds nothing) — through the key_name filter
// (messages.ToolArgsFilter; Python's JsonOutputKeyToolsParser.parse_result
// filter, openai_tools.py:305-312), so a call for any other tool name never
// reaches the accumulated JSON. Text and thinking delta chunks are not
// forwarded: they would pollute the accumulated JSON (Text(acc) must stay
// exactly the partial tool-input JSON). Emitted chunks are fresh
// messages.AI(argsDelta) values. In the passthrough (json_schema) mode
// chunks are forwarded as-is.
//
// The stream-end checks mirror Python's structured-output parsers: the stop
// reason arrives on the last chunk, after every partial output has been
// yielded ("yield partial before raising", output_parsers.py:97-102).
type structuredProjectionStream struct {
	upstream runnables.Stream[messages.Message]
	// project selects the function_calling tool-args projection.
	project bool
	// forced records whether bindStructuredModel forced tool_choice; only an
	// unforced stream raises the thinking admonition when no tool call
	// arrived (Python's _raise_if_no_tool_calls, chat_models.py:3041-3051).
	forced bool
	model  string

	acc          messages.Message
	hasAcc       bool
	stopReason   string
	stopDetails  map[string]any
	toolCallSeen bool
	done         bool
	// filter is the projection mode's key_name filter (the bound structured
	// tool; disabled — empty name — on the passthrough path, which forwards
	// chunks as-is).
	filter *messages.ToolArgsFilter
}

func (s *structuredProjectionStream) Next(
	ctx context.Context,
) (messages.Message, bool, error) {
	for {
		if s.done {
			return messages.Message{}, false, nil
		}
		chunk, ok, err := s.upstream.Next(ctx)
		if err != nil {
			s.done = true
			return messages.Message{}, false, err
		}
		if !ok {
			s.done = true
			if err := s.finishChecks(); err != nil {
				return messages.Message{}, false, err
			}
			return messages.Message{}, false, nil
		}
		// Refusal blocks arriving mid-stream raise immediately — the analog
		// of core's per-chunk RaiseIfRefused, applied here because the
		// projection mode consumes chunks core never sees.
		if err := outputparser.RaiseIfRefused(chunk); err != nil {
			s.done = true
			return messages.Message{}, false, err
		}
		if reason, _ := chunk.ResponseMetadata["stop_reason"].(string); reason != "" {
			s.stopReason = reason
			if details, ok := chunk.ResponseMetadata["stop_details"].(map[string]any); ok {
				s.stopDetails = details
			}
		}
		if s.project {
			delta, sawToolCall := s.filter.Delta(chunk)
			if sawToolCall {
				s.toolCallSeen = true
			}
			if delta == "" {
				continue
			}
			out := messages.AI(delta)
			s.fold(out)
			return out, true, nil
		}
		s.fold(chunk)
		return chunk, true, nil
	}
}

func (s *structuredProjectionStream) Close() error {
	return s.upstream.Close()
}

// fold accumulates one forwarded chunk so stream-end errors can report the
// accumulated text as the parser's llm_output.
func (s *structuredProjectionStream) fold(chunk messages.Message) {
	if !s.hasAcc {
		s.acc = messages.Clone(chunk)
		s.hasAcc = true
		return
	}
	s.acc = messages.MergeChunk(s.acc, chunk)
}

// finishChecks runs the stream-end validation in Python's order:
// schema_enforcement_failed discards the response (an OutputParserException
// with the accumulated text as llm_output, output_parsers.py:117-123); a
// refusal stop reason is the final-chunk backstop for refusals that never
// appear as a content block on the stream (stream.go derives no RefusalBlock
// from message_delta — invoke-side toMessage does, so RaiseIfRefused covers
// that face); and an unforced function_calling stream that never saw a tool
// call raises the thinking admonition (chat_models.py:3041-3051, which
// exempts exactly the two stop reasons above).
func (s *structuredProjectionStream) finishChecks() error {
	switch s.stopReason {
	case "schema_enforcement_failed":
		return schemaEnforcementError(messages.Text(s.acc))
	case "refusal":
		return lcerrors.ModelRefusalFromBlock(
			refusalBlockFromStopDetails(s.stopDetails), s.acc)
	}
	if s.project && !s.forced && !s.toolCallSeen {
		return lcerrors.NewOutputParserException(thinkingAdmonition(s.model))
	}
	return nil
}

// refusalBlockFromStopDetails mirrors the refusal block the invoke path
// derives from stop_reason="refusal" + stop_details (toMessage,
// chatmodel.go; Python block_translators/anthropic.py:520-523
// _refusal_from_stop_details): the explanation as text, the category as an
// extra.
func refusalBlockFromStopDetails(details map[string]any) messages.RefusalBlock {
	block := messages.RefusalBlock{}
	if details == nil {
		return block
	}
	block.Refusal, _ = details["explanation"].(string)
	if category, _ := details["category"].(string); category != "" {
		block.Extras = map[string]any{"category": category}
	}
	return block
}

// bindStructuredModel binds sch as the single structured-output tool with
// Python's forced-choice gate (chat_models.py:3377-3396, #42592): tool_choice
// forces the tool unless thinking is enabled/adaptive or the model is in
// _supports_forced_tool_choice's rejection list — the API rejects forced tool
// calls there — in which case the tool is bound unforced and the thinking
// admonition is warned. Shared by InvokeStructured and the function_calling
// streaming path.
func (m ChatModel) bindStructuredModel(
	name string,
	sch schema.Schema,
) (ChatModel, bool, error) {
	desc, _ := sch["description"].(string)
	tool := structuredTool{name: name, desc: desc, inputs: sch}
	boundAny, err := m.BindTools([]tools.Tool{tool})
	if err != nil {
		return ChatModel{}, false, fmt.Errorf("anthropic structured output: bind tool: %w", err)
	}
	bound, ok := boundAny.(ChatModel)
	if !ok {
		return ChatModel{}, false, fmt.Errorf(
			"anthropic structured output: bound model is %T, not ChatModel", boundAny)
	}
	thinkingType := ""
	if m.thinking != nil {
		thinkingType, _ = m.thinking["type"].(string)
	}
	thinkingActive := thinkingType == "enabled" || thinkingType == "adaptive"
	forceToolChoice := supportsForcedToolChoice(m.config.Model) && !thinkingActive
	if forceToolChoice {
		bound = bound.WithToolChoice(map[string]any{"type": "tool", "name": name})
	} else {
		// The unforced bind must carry no forced choice at all (Python binds
		// without tool_choice here). Clearing matters when the caller arrives
		// through core's function_calling resolver, whose generic bind already
		// forced the tool by name — a surviving choice would send the forced
		// form the API rejects on these models.
		bound = bound.WithToolChoice(nil)
		// Python warns the admonition once, at with_structured_output time
		// (chat_models.py:3022-3030). Go resolves per call, and one STREAM
		// call binds twice — FunctionCallingBinder.BindStructuredTool, then
		// StreamStructured's re-bind of the resolved model — so the flag
		// keeps a single warning per call.
		if !m.admonitionWarned {
			slog.Warn("anthropic: "+thinkingAdmonition(m.config.Model),
				slog.String("model", m.config.Model))
			bound.admonitionWarned = true
		}
	}
	return bound, forceToolChoice, nil
}

// BindStructuredTool implements structuredoutput.FunctionCallingBinder, the
// provider hook core's function_calling resolver delegates to: the
// with_structured_output face (BindStructuredOutput → core BindOptions) runs
// the same forced-choice gate as InvokeStructured and StreamStructured
// (chat_models.py:3377-3396), instead of the generic tool_choice=<name> bind
// that a rejecting model answers with a 400.
//
// strict is accepted and dropped: Python's anthropic function_calling
// assembly calls bind_tools([schema], tool_choice=..., ...) and never passes
// strict (chat_models.py:3388-3394; the kwarg exists only on OpenAI's
// assembly, base.py:2963-2979), so the tool definition carries no strict
// flag — matching the native InvokeStructured face, which also goes through
// bindStructuredModel.
func (m ChatModel) BindStructuredTool(
	name string,
	sch schema.Schema,
	strict *bool,
) (language.ChatModel, bool, error) {
	_ = strict
	bound, forced, err := m.bindStructuredModel(name, sch)
	if err != nil {
		return nil, false, err
	}
	return bound, forced, nil
}

// NoStructuredToolCallError implements
// structuredoutput.FunctionCallingBinder: the error an unforced
// function_calling response without any tool call raises — Python's
// _raise_if_no_tool_calls OutputParserException carrying the thinking
// admonition (chat_models.py:3041-3050), which the core parse face raises
// after its refusal and schema_enforcement_failed checks (the two exempt
// stop reasons) have not fired.
func (m ChatModel) NoStructuredToolCallError() error {
	return lcerrors.NewOutputParserException(thinkingAdmonition(m.config.Model))
}

// structuredOutputToolName derives the function_calling tool name from the
// schema — Python's convert_to_anthropic_tool name (the pydantic title, with
// a stable fallback).
func structuredOutputToolName(sch schema.Schema) string {
	if title, ok := sch["title"].(string); ok && title != "" {
		return title
	}
	return "response_format"
}

// LastTextBlockText selects the text a structured-output parse should read:
// the last non-empty text block of a multi-block message, falling back to the
// plain content when there is no non-empty text block. It is the Go projection
// of langchain-anthropic's _last_text_block_only (output_parsers.py:134-156):
// with server tools Claude can write text or stale JSON in text blocks before
// the tool call, and the structured output is the last text block on its own
// — joining the blocks, as messages.Text does, would parse the wrong object
// or fail.
//
// Equivalence with Python, branch by branch (output_parsers.py:143-156):
//
//   - content not a list (:143-145 returns the generation unchanged): the
//     parse reads the string itself. Go: no ContentBlocks → msg.Content.
//   - content a list with fewer than two non-empty text blocks (:154-155,
//     `len(texts) < 2` returns the generation unchanged): the parse reads
//     message.text, the "".join of every text block (langchain_core/messages/
//     base.py:313-329 — empty text blocks contribute nothing, non-text blocks
//     are skipped).
//     Go returns the single non-empty block's text, or msg.Content when there
//     is none. The two readings coincide because the adapter's toMessage
//     (chatmodel.go) derives Content as exactly that join of the non-empty
//     text block texts — so below two non-empty text blocks, msg.Content ==
//     the one non-empty block's text (or "").
//   - two or more non-empty text blocks (:156 returns Generation(texts[-1])):
//     Go walks ContentBlocks backwards and returns the first TextBlock whose
//     text is non-empty after TrimSpace — the same block Python's
//     `block["text"].strip()` filter selects, returned unstripped like
//     Python's texts[-1].
//
// The discriminator handles the Go-only dual representation correctly: an
// anthropic message carries BOTH the joined Content and the ContentBlocks, so
// blocks are examined FIRST and joined Content can never preempt the list
// branch. A message with no text blocks at all (tool-call-only, or Invoke
// structured output whose Content is the tool-args JSON) falls through to
// Content — the string reading.
func LastTextBlockText(msg messages.Message) string {
	for i := len(msg.ContentBlocks) - 1; i >= 0; i-- {
		block, ok := msg.ContentBlocks[i].(messages.TextBlock)
		if !ok {
			continue
		}
		if strings.TrimSpace(block.Text) != "" {
			return block.Text
		}
	}
	return msg.Content
}

// BindStructuredOutput is the anthropic face of Python's
// with_structured_output: it fills the schema, defaults the method to
// function_calling (Python's default, chat_models.py:3361), and injects
// LastTextBlockText as the text projection before delegating to
// structuredoutput.BindOptions — one entry point for json_schema,
// function_calling, and streaming, with the last-text-block semantics in
// force on the invoke parse and on every streaming re-selection.
func BindStructuredOutput[M structuredoutput.JSONSchemaModel[M], T any](
	model M,
	outputSchema schema.Schema,
	opts structuredoutput.Options,
) (runnables.Runnable[[]messages.Message, T], error) {
	opts.Schema = outputSchema
	if opts.TextSelector == nil {
		opts.TextSelector = LastTextBlockText
	}
	if opts.Method == "" {
		opts.Method = structuredoutput.MethodFunctionCalling
	}
	return structuredoutput.BindOptions[M, T](model, opts)
}

// --- root-combinator tool filtering (chat_models.py:3541-3581, 3136-3204) ---

// topLevelSchemaCompositionKeys mirrors _TOP_LEVEL_SCHEMA_COMPOSITION_KEYS
// (chat_models.py:3541): root oneOf/anyOf in a tool's input_schema fail the
// entire request at API validation.
var topLevelSchemaCompositionKeys = []string{"oneOf", "anyOf"}

// dropUnsupportedRootCompositionTools filters bound tools whose root input
// schema carries oneOf/anyOf, warning per drop (Python
// _drop_unsupported_root_composition_tools, chat_models.py:3544-3581, with
// the UserWarning surfaced as slog.Warn). Returns the kept tools and the
// names of the dropped ones.
func dropUnsupportedRootCompositionTools(
	model string,
	boundTools []tools.Tool,
) ([]tools.Tool, []string) {
	kept := make([]tools.Tool, 0, len(boundTools))
	var dropped []string
	for _, tool := range boundTools {
		inputSchema := tool.ArgsSchema()
		var offending []string
		for _, key := range topLevelSchemaCompositionKeys {
			if _, present := inputSchema[key]; present {
				offending = append(offending, key)
			}
		}
		if len(offending) == 0 {
			kept = append(kept, tool)
			continue
		}
		if name := tool.Name(); name != "" {
			dropped = append(dropped, name)
		}
		slog.Warn(
			fmt.Sprintf(
				"anthropic: Dropping tool %q: its input_schema has a top-level %s, "+
					"which the Anthropic API does not support. The tool will not be "+
					"available to the model.",
				tool.Name(), strings.Join(offending, "/")),
			slog.String("model", model))
	}
	return kept, dropped
}

// allToolsDroppedError mirrors the all-dropped ValueError (chat_models.py:
// 3145-3158): dropping salvages a request only when usable tools remain.
func allToolsDroppedError(total int, dropped []string) error {
	sorted := slices.Clone(dropped)
	slices.Sort(sorted)
	return fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
		"All %d bound tool(s) use a top-level %s in their input_schema, "+
			"which the Anthropic API rejects: %v. No tool is left for the model "+
			"to call. If you control the schema, move the combinator under "+
			"`properties`; for structured output, "+
			"`with_structured_output(..., method='json_schema')` accepts these "+
			"schemas directly. Otherwise these tools cannot be used with "+
			"Anthropic -- bind a subset that excludes them, or raise it with "+
			"the tool's author.",
		total, strings.Join(topLevelSchemaCompositionKeys, "/"), sorted)
}

// reconcileDroppedToolChoice mirrors bind_tools' tool_choice reconciliation
// (chat_models.py:3165-3204): forcing a dropped tool, or forcing tool use at
// all when the set the caller depends on has shrunk, still produces a 400 or
// a stuck loop, so it fails loudly. Thinking discards forced choices before
// the request is sent, so those need not refer to a surviving tool.
func reconcileDroppedToolChoice(
	choice language.ToolChoice,
	dropped []string,
	thinking map[string]any,
) error {
	if len(dropped) == 0 || choice == "" {
		return nil
	}
	choiceType, choiceName := "", ""
	switch choice {
	case language.ToolChoiceAuto, language.ToolChoiceAny:
		choiceType = string(choice)
	default:
		// Any other string names the specific tool to force (Python's
		// tool_choice str branch, chat_models.py:3189-3191).
		choiceType, choiceName = "tool", string(choice)
	}
	thinkingType := ""
	if thinking != nil {
		thinkingType, _ = thinking["type"].(string)
	}
	thinkingDiscardsForcedChoice :=
		(thinkingType == "enabled" || thinkingType == "adaptive") &&
			(choiceType == "any" || choiceType == "tool")
	if thinkingDiscardsForcedChoice {
		return nil
	}
	if choiceType == "tool" && slices.Contains(dropped, choiceName) {
		return fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
			"tool_choice forces %q, but that tool was dropped because its "+
				"input_schema uses a top-level %s, which the Anthropic API "+
				"rejects. Stop forcing it, or -- if you control the schema -- "+
				"move the combinator under `properties`. For structured output, "+
				"`with_structured_output(..., method='json_schema')` accepts "+
				"these schemas directly.",
			choiceName, strings.Join(topLevelSchemaCompositionKeys, "/"))
	}
	if choiceType == "any" {
		sorted := slices.Clone(dropped)
		slices.Sort(sorted)
		return fmt.Errorf( //nolint:staticcheck // ST1005: message text mirrors the Python SDK verbatim
			"tool_choice='any' forces the model to call a tool, but %v were "+
				"dropped because their input_schema uses a top-level %s, which "+
				"the Anthropic API rejects, so the model can no longer call "+
				"them. Use tool_choice='auto' to proceed with the remaining "+
				"tools, or -- if you control the schema -- move the combinator "+
				"under `properties`.",
			sorted, strings.Join(topLevelSchemaCompositionKeys, "/"))
	}
	return nil
}
