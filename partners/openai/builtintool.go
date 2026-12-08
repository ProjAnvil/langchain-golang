package openai

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"strings"

	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// wellKnownOpenAIToolTypes mirrors Python's _WellKnownOpenAITools
// (langchain_core/utils/function_calling.py:499-512): the tool "type" values
// convert_to_openai_tool passes through verbatim instead of converting to a
// function tool. They execute provider-side on the Responses API and are not
// expected to be supported by other OpenAI-compatible providers.
var wellKnownOpenAIToolTypes = map[string]bool{
	"function":             true,
	"file_search":          true,
	"computer":             true,
	"computer_use_preview": true,
	"code_interpreter":     true,
	"mcp":                  true,
	"image_generation":     true,
	"web_search_preview":   true,
	"web_search":           true,
	"tool_search":          true,
	"apply_patch":          true,
	"namespace":            true,
}

// errPartialImagesUnsupported mirrors Python's NotImplementedError for a
// user-supplied partial_images key (base.py:4896-4905): partial image events
// are not surfaced by this client, so the knob is rejected outright.
var errPartialImagesUnsupported = errors.New(
	"partial image generation is not yet supported via this client; " +
		"drop the 'partial_images' key from the image_generation tool",
)

// BuiltinTool is a provider-executed Responses API tool — web_search,
// file_search, code_interpreter, image_generation, mcp, apply_patch,
// tool_search, namespace, computer_use_preview — carried as its raw wire
// spec and sent to the API unchanged, mirroring Python's dict pass-through
// in convert_to_openai_tool (function_calling.py:558-563): a dict whose
// "type" is a well-known OpenAI tool (or a dated web_search_preview_*
// spelling) binds verbatim instead of becoming a function tool. The spec
// rides this type because Go's typed tool surface needs a tools.Tool to
// enter BindTools; the language-level shape differs, the wire bytes do not.
//
// A {"type":"function","function":{...}} spec is accepted too: the request
// builders flatten it for the Responses API the way Python's payload
// constructor does (chat_models/base.py:4887-4894) and send it as-is on Chat
// Completions.
type BuiltinTool struct {
	spec map[string]any
}

// Compile-time guard: BuiltinTool satisfies the shared tool contract.
var _ tools.Tool = BuiltinTool{}

// NewBuiltinTool wraps a provider-native tool spec for verbatim binding. The
// spec must carry a "type" key naming a well-known OpenAI tool (or a dated
// web_search_preview_* spelling); anything else is rejected the way Python's
// convert_to_openai_function rejects dict tools it cannot interpret.
func NewBuiltinTool(spec map[string]any) (BuiltinTool, error) {
	typ, _ := spec["type"].(string)
	if typ == "" {
		return BuiltinTool{}, fmt.Errorf("builtin tool spec requires a \"type\" key")
	}
	if !wellKnownOpenAIToolTypes[typ] && !strings.HasPrefix(typ, "web_search_preview") {
		return BuiltinTool{}, fmt.Errorf("unsupported builtin tool type %q", typ)
	}
	return BuiltinTool{spec: maps.Clone(spec)}, nil
}

// Type returns the spec's "type" value (e.g. "web_search").
func (t BuiltinTool) Type() string {
	typ, _ := t.spec["type"].(string)
	return typ
}

// Name returns the spec's top-level "name" when present (namespace and
// custom tools carry one), mirroring Python's tool-name collection for
// tool_choice ("elif 'name' in tool", base.py:2675-2676); nameless builtin
// tools report "".
func (t BuiltinTool) Name() string {
	name, _ := t.spec["name"].(string)
	return name
}

// Description returns the spec's top-level "description" when present.
func (t BuiltinTool) Description() string {
	description, _ := t.spec["description"].(string)
	return description
}

// ArgsSchema reports nil: builtin tools carry their parameters (if any)
// inside the raw spec and take no client-side JSON schema.
func (t BuiltinTool) ArgsSchema() schema.Schema { return nil }

// Invoke always errors: builtin tools execute provider-side and never
// produce a client-side tool call to dispatch.
func (t BuiltinTool) Invoke(context.Context, map[string]any) (tools.Result, error) {
	return tools.Result{}, fmt.Errorf(
		"builtin tool %q executes provider-side and cannot be invoked by the client",
		t.Type(),
	)
}

// builtinResponsesSpec converts a BuiltinTool into its Responses API wire
// form: CC-shaped function specs flatten onto the top level with the spec's
// extra top-level keys merged in (base.py:4887-4894); every other type passes
// through unchanged (base.py:4913).
func (t BuiltinTool) builtinResponsesSpec() (toolSpec, error) {
	if t.Type() == "function" {
		if fn, ok := t.spec["function"].(map[string]any); ok {
			flat := map[string]any{"type": "function"}
			maps.Copy(flat, fn)
			for key, value := range t.spec {
				if key != "type" && key != "function" {
					flat[key] = value
				}
			}
			return toolSpec{Type: "function", Raw: flat}, nil
		}
	}
	if t.Type() == "image_generation" {
		// base.py:4896-4905: partial image events are not surfaced, so the
		// knob is rejected in both streaming and non-streaming modes.
		if _, ok := t.spec["partial_images"]; ok {
			return toolSpec{}, errPartialImagesUnsupported
		}
	}
	return toolSpec{Type: t.Type(), Raw: t.spec}, nil
}

// wellKnownToolChoiceTypes mirrors Python's WellKnownTools
// (chat_models/base.py:215-225): a tool_choice string naming one of these
// forces the provider-built-in tool itself — {"type": name} — rather than a
// named function (base.py:2687-2688). Unlike the pass-through set it omits
// "function", "computer", and "namespace": those never appear as standalone
// tool_choice types in Python's mapping.
var wellKnownToolChoiceTypes = map[string]bool{
	"file_search":          true,
	"web_search_preview":   true,
	"web_search":           true,
	"computer_use_preview": true,
	"code_interpreter":     true,
	"mcp":                  true,
	"image_generation":     true,
	"tool_search":          true,
	"apply_patch":          true,
}

// toolExtrasPassthrough mirrors _TOOL_EXTRAS_PASSTHROUGH
// (chat_models/base.py:227): the only tool extras keys bind_tools forwards
// onto the provider tool definition.
var toolExtrasPassthrough = []string{"defer_loading", "async"}

// passthroughExtras filters a tool's extras down to the forwarded keys,
// returning nil when nothing applies (bind_tools' extras loop,
// base.py:2662-2670). The result rides a tool spec's Raw and lands next to
// the typed fields on both APIs.
func passthroughExtras(tool tools.Tool) map[string]any {
	extras := tools.ExtrasOf(tool)
	if len(extras) == 0 {
		return nil
	}
	var out map[string]any
	for _, key := range toolExtrasPassthrough {
		if value, ok := extras[key]; ok {
			if out == nil {
				out = map[string]any{}
			}
			out[key] = value
		}
	}
	return out
}

// applyImageGenerationStreamDefaults mirrors base.py:4906-4909: OpenAI
// requires partial_images on streaming image_generation calls; the client
// injects 1 (the partial-image events themselves are not surfaced).
func applyImageGenerationStreamDefaults(payload *requestPayload) {
	for i, spec := range payload.Tools {
		if spec.Type != "image_generation" || len(spec.Raw) == 0 {
			continue
		}
		if _, ok := spec.Raw["partial_images"]; ok {
			continue
		}
		spec.Raw = maps.Clone(spec.Raw)
		spec.Raw["partial_images"] = 1
		payload.Tools[i] = spec
	}
}
