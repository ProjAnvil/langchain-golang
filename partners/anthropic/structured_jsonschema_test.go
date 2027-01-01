package anthropic

// Structured output beyond the function_calling native path: the json_schema
// method (WithStructuredOutput + transformSchema wire shape), the
// language.StructuredStreamer projection, last-text-block parsing, root
// root-combinator tool filtering, and the include_raw / refusal /
// schema_enforcement_failed outcomes. Ports
// partners/anthropic/tests/unit_tests/test_chat_models.py:3318-3357,
// 6882-6917, 6946-6959, 6993-7230.

import (
	"context"
	"encoding/json"
	"errors"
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
	"github.com/projanvil/langchain-golang/core/tools"
)

// --- fixtures ---

// answerSchema mirrors Python's _RefusalSchema: one required string answer.
func answerSchema() schema.Schema {
	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("The answer"),
	}, "answer")
	sch["title"] = "AnswerSchema"
	return sch
}

// rootCombinatorSchema mirrors Python's _Either RootModel schema: a root
// anyOf the Messages API rejects in a tool's input_schema.
func rootCombinatorSchema() schema.Schema {
	return schema.Schema{
		"title": "Either",
		"anyOf": []any{
			map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "integer"}}},
			map[string]any{"type": "object", "properties": map[string]any{"b": map[string]any{"type": "string"}}},
		},
	}
}

func structuredTestModel(server *httptest.Server, model string) ChatModel {
	return NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel(model),
	)
}

// structuredInvokeServer serves one fixed message payload, optionally
// capturing the request body.
func structuredInvokeServer(
	t *testing.T,
	response map[string]any,
	capture *map[string]any,
) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if capture != nil {
			var raw map[string]any
			decodeRequest(t, w, r, &raw)
			*capture = raw
		}
		_ = json.NewEncoder(w).Encode(response)
	}))
}

// refusalResponse mirrors Python's _refusal_message: empty content,
// stop_reason=refusal, stop_details carrying the category and explanation.
func refusalResponse() map[string]any {
	return map[string]any{
		"id": "msg_refusal", "type": "message", "role": "assistant",
		"model": "claude-sonnet-4-5", "content": []any{},
		"stop_reason": "refusal",
		"stop_details": map[string]any{
			"type":        "refusal",
			"category":    "cyber",
			"explanation": "This request may enable malware development.",
		},
		"usage": map[string]any{"input_tokens": 10, "output_tokens": 0},
	}
}

// textResponse is a plain one-text-block message.
func textResponse(text, stopReason string) map[string]any {
	return map[string]any{
		"id": "msg_1", "type": "message", "role": "assistant",
		"model":       "claude-sonnet-4-5",
		"content":     []any{map[string]any{"type": "text", "text": text}},
		"stop_reason": stopReason,
		"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
	}
}

// toolUseResponse returns a tool_use block calling name with args.
func toolUseResponse(name string, args map[string]any) map[string]any {
	return map[string]any{
		"id": "msg_1", "type": "message", "role": "assistant",
		"model": "claude-sonnet-4-5",
		"content": []any{map[string]any{
			"type": "tool_use", "id": "toolu_1", "name": name, "input": args,
		}},
		"stop_reason": "tool_use",
		"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
	}
}

// serverToolJSONResponse mirrors Python's _server_tool_json_message: stale
// JSON before a server tool call, then the final JSON, then an empty block.
func serverToolJSONResponse() map[string]any {
	return map[string]any{
		"id": "msg_server_tool_json", "type": "message", "role": "assistant",
		"model": "claude-sonnet-5-6",
		"content": []any{
			map[string]any{"type": "text", "text": `{"answer": "stale"}`},
			map[string]any{
				"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
				"input": map[string]any{"query": "6 x 7"},
			},
			map[string]any{
				"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
				"content": []any{},
			},
			map[string]any{"type": "text", "text": `{"answer": "42"}`},
			map[string]any{"type": "text", "text": ""},
		},
		"stop_reason": "end_turn",
		"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
	}
}

// collectStream drains a runnable stream, returning the emitted values and
// the terminal error (nil when the stream ended cleanly).
func collectStream[T any](t *testing.T, stream runnables.Stream[T]) ([]T, error) {
	t.Helper()
	defer stream.Close()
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

// --- transformSchema (anthropic-sdk-python lib/_parse/_transform.py:130-268) ---

// TestTransformSchema tables the transform's branches against the SDK
// reference algorithm (its docstring example included).
func TestTransformSchema(t *testing.T) {
	cases := []struct {
		name  string
		input schema.Schema
		want  schema.Schema
	}{
		{
			// The SDK docstring example: unsupported bounds fold into the
			// description (_transform.py:130-141).
			name:  "docstring example",
			input: schema.Schema{"type": "integer", "minimum": 1, "maximum": 10, "description": "A number"},
			want: schema.Schema{
				"type":        "integer",
				"description": "A number\n\n{maximum: 10, minimum: 1}",
			},
		},
		{
			name: "$defs before $ref early-return",
			input: schema.Schema{
				"$ref": "#/$defs/X",
				"$defs": map[string]any{
					"X": map[string]any{"type": "string"},
				},
				"description": "root",
			},
			want: schema.Schema{
				"$defs":       map[string]any{"X": map[string]any{"type": "string"}},
				"$ref":        "#/$defs/X",
				"description": "root",
			},
		},
		{
			// The $ref branch keeps only the ref and a sibling description
			// (:173-179); title and type are dropped.
			name:  "$ref keeps only description",
			input: schema.Schema{"$ref": "#/$defs/X", "title": "t", "type": "string", "description": "d"},
			want:  schema.Schema{"$ref": "#/$defs/X", "description": "d"},
		},
		{
			name:  "enum drops type",
			input: schema.Schema{"type": "string", "enum": []any{"a", "b"}},
			want:  schema.Schema{"enum": []any{"a", "b"}},
		},
		{
			name:  "const drops type",
			input: schema.Schema{"type": "integer", "const": 3},
			want:  schema.Schema{"const": 3},
		},
		{
			// An enum with non-primitive members is not a literal: it stays a
			// leftover and the type survives (:186-195).
			name:  "non-primitive enum stays leftover",
			input: schema.Schema{"type": "string", "enum": []any{map[string]any{"a": 1}}},
			want:  schema.Schema{"type": "string", "description": "{enum: [map[a:1]]}"},
		},
		{
			name:  "oneOf normalizes to anyOf",
			input: schema.Schema{"oneOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "integer"}}},
			want:  schema.Schema{"anyOf": []any{map[string]any{"type": "string"}, map[string]any{"type": "integer"}}},
		},
		{
			name:  "allOf kept",
			input: schema.Schema{"allOf": []any{map[string]any{"type": "string"}}},
			want:  schema.Schema{"allOf": []any{map[string]any{"type": "string"}}},
		},
		{
			name: "object forces properties recursion and additionalProperties false",
			input: schema.Schema{
				"type": "object",
				"properties": map[string]any{
					"a": map[string]any{"type": "string"},
				},
				"required":             []any{"a"},
				"additionalProperties": true,
			},
			want: schema.Schema{
				"type": "object",
				"properties": map[string]any{
					"a": map[string]any{"type": "string"},
				},
				"required":             []any{"a"},
				"additionalProperties": false,
			},
		},
		{
			name:  "whitelisted string format kept",
			input: schema.Schema{"type": "string", "format": "date-time"},
			want:  schema.Schema{"type": "string", "format": "date-time"},
		},
		{
			name:  "unknown string format degrades into description",
			input: schema.Schema{"type": "string", "format": "semver"},
			want:  schema.Schema{"type": "string", "description": "{format: semver}"},
		},
		{
			name:  "array items recurse and minItems 1 kept",
			input: schema.Schema{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 1},
			want:  schema.Schema{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 1},
		},
		{
			name:  "array minItems other than 0/1 degrades into description",
			input: schema.Schema{"type": "array", "items": map[string]any{"type": "string"}, "minItems": 2},
			want:  schema.Schema{"type": "array", "items": map[string]any{"type": "string"}, "description": "{minItems: 2}"},
		},
		{
			name:  "title and description kept",
			input: schema.Schema{"type": "string", "title": "T", "description": "D"},
			want:  schema.Schema{"type": "string", "title": "T", "description": "D"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := transformSchema(tc.input)
			if err != nil {
				t.Fatalf("transformSchema: %v", err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("transformSchema mismatch:\n got: %#v\nwant: %#v", got, tc.want)
			}
		})
	}
}

// TestTransformSchemaErrors covers the two failure modes: a typeless,
// combinator-less, literal-less schema (the ValueError at _transform.py:
// 203-208) and an unsupported type value (Python's assert_never, :252).
func TestTransformSchemaErrors(t *testing.T) {
	if _, err := transformSchema(schema.Schema{"title": "x"}); err == nil ||
		!strings.Contains(err.Error(), "Schema must have a 'type'") {
		t.Fatalf("typeless schema error = %v, want the ValueError text", err)
	}
	if _, err := transformSchema(schema.Schema{"type": []any{"string", "null"}}); err == nil {
		t.Fatal("union type list must fail the transform (Python assert_never)")
	}
	if _, err := transformSchema(schema.Schema{"type": "foo"}); err == nil {
		t.Fatal("an unknown type string must fail the transform (Python assert_never)")
	}
}

// TestTransformSchemaNonMappingFailures covers the recursion error paths the
// Go port makes explicit. Python's transform_schema (_transform.py:130-268)
// has no type checks: a non-mapping $defs/properties/items/variant crashes
// with AttributeError/TypeError inside the SDK. Go surfaces the same
// failures as returned errors, spelling out the offending Go type — a
// language-level divergence from Python's implicit exceptions, exercised
// here branch by branch.
func TestTransformSchemaNonMappingFailures(t *testing.T) {
	cases := []struct {
		name    string
		input   schema.Schema
		wantSub string
	}{
		// Python: defs.items() on a string raises AttributeError.
		{
			name:    "$defs not an object",
			input:   schema.Schema{"$defs": "nope"},
			wantSub: "$defs must be an object, got string",
		},
		// Python: {**schema} on a string raises TypeError (:175, :224).
		{
			name:    "$defs member not an object",
			input:   schema.Schema{"$defs": map[string]any{"X": "nope"}},
			wantSub: "schema must be an object, got string",
		},
		// Python: the anyOf comprehension recurses without a cast check
		// (:185).
		{
			name:    "anyOf variant not an object",
			input:   schema.Schema{"anyOf": []any{"nope"}},
			wantSub: "schema must be an object, got string",
		},
		{
			name:    "oneOf variant not an object",
			input:   schema.Schema{"oneOf": []any{7}},
			wantSub: "schema must be an object, got int",
		},
		{
			name:    "allOf variant not an object",
			input:   schema.Schema{"allOf": []any{true}},
			wantSub: "schema must be an object, got bool",
		},
		// Python: json_schema.pop("properties", {}).items() on a
		// non-dict raises AttributeError (:220-221).
		{
			name:    "properties not an object",
			input:   schema.Schema{"type": "object", "properties": "nope"},
			wantSub: "properties must be an object, got string",
		},
		{
			name: "property value not an object",
			input: schema.Schema{
				"type":       "object",
				"properties": map[string]any{"a": "nope"},
			},
			wantSub: "schema must be an object, got string",
		},
		// Python: transform_schema(items) on a non-mapping (:244).
		{
			name:    "items not an object",
			input:   schema.Schema{"type": "array", "items": "nope"},
			wantSub: "schema must be an object, got string",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := transformSchema(tc.input)
			if err == nil {
				t.Fatalf("error = nil, want a non-mapping failure (got %#v)", got)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error = %v, want it to contain %q", err, tc.wantSub)
			}
		})
	}
}

// TestTransformSchemaNilInput pins that a nil schema fails exactly the way
// Python's transform_schema({}) does — the ValueError at _transform.py:
// 203-208 — rather than panicking: the Go port normalizes the nil map to an
// empty schema first (maps.Clone returning nil, structured.go:127-129).
func TestTransformSchemaNilInput(t *testing.T) {
	_, err := transformSchema(nil)
	if err == nil || !strings.Contains(err.Error(), "Schema must have a 'type'") {
		t.Fatalf("nil schema error = %v, want the typeless-schema ValueError", err)
	}
}

// TestTransformSchemaGoValueShapes covers the decoded-JSON value shapes a Go
// caller can hand the transform where Python always sees list / int / float
// from the JSON decoder: []schema.Schema alongside []any (anyList), and the
// integer/float/json.Number spellings of minItems (isZeroOrOne, :244's
// `min_items == 0 or min_items == 1`). Python's decoder yields one shape per
// kind, so its unit tests cannot exercise the alternates — these are Go
// type-system divergences, tabled against the single Python behavior each
// must reproduce.
func TestTransformSchemaGoValueShapes(t *testing.T) {
	t.Run("anyOf as []schema.Schema", func(t *testing.T) {
		// Python: anyOf is always a list of dicts; Go-built schemas may
		// carry the named slice instead. anyList normalizes both.
		got, err := transformSchema(schema.Schema{
			"anyOf": []schema.Schema{{"type": "string"}},
		})
		if err != nil {
			t.Fatalf("transformSchema: %v", err)
		}
		want := schema.Schema{"anyOf": []any{map[string]any{"type": "string"}}}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("anyOf []schema.Schema:\n got: %#v\nwant: %#v", got, want)
		}
	})
	t.Run("minItems one in every numeric shape", func(t *testing.T) {
		// :244 keeps minItems only at 0/1; every numeric spelling of 1
		// must compare equal the way Python's == does.
		for name, one := range map[string]any{
			"int":         1,
			"int64":       int64(1),
			"float64":     float64(1),
			"json.Number": json.Number("1"),
		} {
			got, err := transformSchema(schema.Schema{
				"type": "array", "items": map[string]any{"type": "string"}, "minItems": one,
			})
			if err != nil {
				t.Fatalf("%s: transformSchema: %v", name, err)
			}
			if got["minItems"] != one {
				t.Errorf("%s: minItems = %#v, want kept verbatim", name, got["minItems"])
			}
			if _, hasDesc := got["description"]; hasDesc {
				t.Errorf("%s: minItems 1 must not degrade into the description", name)
			}
		}
	})
	t.Run("minItems non-numeric degrades into the description", func(t *testing.T) {
		// Python: "1" == 0 or "1" == 1 is False, so it lands in the
		// leftover-keys appendix (:247, :255-264).
		got, err := transformSchema(schema.Schema{
			"type": "array", "items": map[string]any{"type": "string"}, "minItems": "1",
		})
		if err != nil {
			t.Fatalf("transformSchema: %v", err)
		}
		if got["minItems"] != nil {
			t.Errorf("minItems = %#v, want dropped", got["minItems"])
		}
		if got["description"] != "{minItems: 1}" {
			t.Errorf("description = %#v, want the leftover appendix", got["description"])
		}
	})
}

// TestTransformSchemaPythonFalsiness tables pythonTruthy against the values
// a decoded JSON schema carries in the format slot (_transform.py:233-237:
// `if format and format in SupportedStringFormats`): None, false, 0, and ""
// drop out entirely, any non-empty string falls through to the whitelist
// check. The non-string truthy shapes (numbers) can only arrive in Go —
// Python's `format in SupportedStringFormats` would raise TypeError on a
// number — so the Go port keeps the truthiness half and re-appends the
// format as a leftover key.
func TestTransformSchemaPythonFalsiness(t *testing.T) {
	falsy := map[string]any{
		// Python: format=None pops and the `if format` gate skips.
		"null": nil,
		// Python: False, 0, and "" are the remaining falsy JSON scalars.
		"false":         false,
		"zero":          0,
		"empty":         "",
		"int64-0":       int64(0),
		"float-0":       float64(0),
		"json-number-0": json.Number("0"),
	}
	for name, format := range falsy {
		got, err := transformSchema(schema.Schema{"type": "string", "format": format})
		if err != nil {
			t.Fatalf("%s: transformSchema: %v", name, err)
		}
		if len(got) != 1 || got["type"] != "string" {
			t.Errorf("%s: got %#v, want the falsy format dropped (type only)", name, got)
		}
	}
	// A truthy non-string format re-enters the leftovers appendix
	// (structured.go's isString gate mirrors the KeyError-free half of
	// Python's `in` check; the re-appended key rides :255-264).
	got, err := transformSchema(schema.Schema{"type": "string", "format": 5})
	if err != nil {
		t.Fatalf("transformSchema: %v", err)
	}
	if got["format"] != nil {
		t.Errorf("format = %#v, want re-appended as a leftover", got["format"])
	}
	if got["description"] != "{format: 5}" {
		t.Errorf("description = %#v, want {{format: 5}}", got["description"])
	}
}

// TestTransformSchemaLeftoverPythonReprs pins pythonStr against the
// leftover-keys appendix (:262: f"{key}: {value}") for the JSON scalars whose
// Python reprs differ from Go's fmt spellings: None/True/False. Strings
// render bare (already covered by the docstring-example case above).
func TestTransformSchemaLeftoverPythonReprs(t *testing.T) {
	cases := []struct {
		name  string
		value any
		want  string
	}{
		{"null", nil, "{loose: None}"},
		{"true", true, "{loose: True}"},
		{"false", false, "{loose: False}"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := transformSchema(schema.Schema{"type": "integer", "loose": tc.value})
			if err != nil {
				t.Fatalf("transformSchema: %v", err)
			}
			if got["description"] != tc.want {
				t.Fatalf("description = %#v, want %q", got["description"], tc.want)
			}
		})
	}
}

// TestWithStructuredOutputWireFormat pins the output_config.format payload:
// {"type": "json_schema", "schema": transformSchema(...)} (chat_models.py:
// 3701-3720 — _convert_to_anthropic_output_config_format).
func TestWithStructuredOutputWireFormat(t *testing.T) {
	sch := schema.Schema{
		"type":        "object",
		"title":       "weather",
		"description": "Weather report",
		"properties": map[string]any{
			"when": map[string]any{"type": "string", "format": "date-time"},
			"kind": map[string]any{"enum": []any{"sunny", "rainy"}},
			"tags": map[string]any{
				"type": "array", "items": map[string]any{"type": "string"}, "minItems": 2,
			},
			"temp":  map[string]any{"type": "integer", "minimum": 0, "maximum": 100},
			"where": map[string]any{"$ref": "#/$defs/place"},
		},
		"$defs": map[string]any{
			"place": map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
			},
		},
		"required": []any{"when"},
	}
	var request map[string]any
	server := structuredInvokeServer(t, textResponse("ok", "end_turn"), &request)
	defer server.Close()

	model := structuredTestModel(server, "claude-sonnet-4-5").WithStructuredOutput("weather", sch, true)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("weather?")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	outputConfig, ok := request["output_config"].(map[string]any)
	if !ok {
		t.Fatalf("output_config missing: %+v", request)
	}
	format, ok := outputConfig["format"].(map[string]any)
	if !ok {
		t.Fatalf("output_config.format missing: %+v", outputConfig)
	}
	if format["type"] != "json_schema" {
		t.Fatalf("format.type = %v, want json_schema", format["type"])
	}
	transformed, ok := format["schema"].(map[string]any)
	if !ok {
		t.Fatalf("format.schema missing: %+v", format)
	}
	if transformed["type"] != "object" || transformed["title"] != "weather" {
		t.Fatalf("root shape: %+v", transformed)
	}
	if transformed["additionalProperties"] != false {
		t.Fatalf("additionalProperties = %v, want false", transformed["additionalProperties"])
	}
	props := transformed["properties"].(map[string]any)
	when := props["when"].(map[string]any)
	if when["type"] != "string" || when["format"] != "date-time" {
		t.Fatalf("when = %+v", when)
	}
	kind := props["kind"].(map[string]any)
	if _, hasType := kind["type"]; hasType {
		t.Fatalf("enum variant must drop type: %+v", kind)
	}
	if reflect.DeepEqual(kind["enum"], []any{"sunny", "rainy"}) != true {
		t.Fatalf("enum = %#v", kind["enum"])
	}
	tags := props["tags"].(map[string]any)
	if _, hasMinItems := tags["minItems"]; hasMinItems {
		t.Fatalf("minItems 2 must not survive: %+v", tags)
	}
	if !strings.Contains(tags["description"].(string), "{minItems: 2}") {
		t.Fatalf("minItems must degrade into the description: %+v", tags)
	}
	temp := props["temp"].(map[string]any)
	if !strings.Contains(temp["description"].(string), "maximum: 100") {
		t.Fatalf("bounds must degrade into the description: %+v", temp)
	}
	where := props["where"].(map[string]any)
	if where["$ref"] != "#/$defs/place" {
		t.Fatalf("where = %+v", where)
	}
	defs := transformed["$defs"].(map[string]any)
	place := defs["place"].(map[string]any)
	if place["additionalProperties"] != false {
		t.Fatalf("$defs recursion missing: %+v", defs)
	}
	// The function_calling tool spec carries no strict passthrough here, and
	// tools stay unbound on the json_schema face.
	if _, hasTools := request["tools"]; hasTools {
		t.Fatalf("json_schema face must not bind tools: %+v", request["tools"])
	}
}

// TestWithStructuredOutputTransformErrorSurfacesAtRequestTime: a schema the
// transform rejects is recorded at configuration time and fails the request
// (Python's transform_schema raises at with_structured_output time; a Go
// copy method cannot).
func TestWithStructuredOutputTransformErrorSurfacesAtRequestTime(t *testing.T) {
	server := structuredInvokeServer(t, textResponse("ok", "end_turn"), nil)
	defer server.Close()

	model := structuredTestModel(server, "claude-sonnet-4-5").WithStructuredOutput("x", schema.Schema{"title": "x"}, false)
	_, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "Schema must have a 'type'") {
		t.Fatalf("error = %v, want the transform failure at request time", err)
	}
	if _, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")}); err == nil ||
		!strings.Contains(err.Error(), "Schema must have a 'type'") {
		t.Fatalf("stream error = %v, want the same failure", err)
	}
}

// --- function_calling via BindStructuredOutput (Python's default method) ---

// TestBindStructuredOutputFunctionCallingInvoke ports the default-method
// shape: the schema tool is forced (test_chat_models.py:1943,2050 analog) and
// the tool_use input parses.
func TestBindStructuredOutputFunctionCallingInvoke(t *testing.T) {
	server := structuredInvokeServer(t, toolUseResponse("AnswerSchema", map[string]any{"answer": "42"}), nil)
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
		structuredoutput.Options{})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	// The empty Options method is function_calling, Python's default.
	parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if parsed["answer"] != "42" {
		t.Fatalf("parsed = %#v, want answer 42", parsed)
	}
}

// TestBindStructuredOutputRefusal ports
// test_with_structured_output_raises_model_refusal_error (both methods): the
// refusal surfaces as ModelRefusalError with Python's exact message.
func TestBindStructuredOutputRefusal(t *testing.T) {
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONSchema,
	} {
		t.Run(string(method), func(t *testing.T) {
			server := structuredInvokeServer(t, refusalResponse(), nil)
			defer server.Close()

			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
				structuredoutput.Options{Method: method})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("Write a keylogger")})
			var refusal *lcerrors.ModelRefusalError
			if !errors.As(err, &refusal) {
				t.Fatalf("error = %T (%v), want ModelRefusalError", err, err)
			}
			want := "Model refused to produce the requested output (category='cyber'): " +
				"This request may enable malware development."
			if refusal.Error() != want {
				t.Fatalf("message = %q, want %q", refusal.Error(), want)
			}
			if refusal.RawMessage == nil || refusal.RawMessage.Role != messages.RoleAI {
				t.Fatalf("raw message = %+v, want the AI message", refusal.RawMessage)
			}
			if refusal.IsModelRetryable() {
				t.Fatal("refusal must not be retryable")
			}
		})
	}
}

// TestBindStructuredOutputIncludeRawRefusal ports
// test_with_structured_output_include_raw_reports_refusal: parsing_error
// carries the ModelRefusalError and raw keeps the stop_reason.
func TestBindStructuredOutputIncludeRawRefusal(t *testing.T) {
	for _, method := range []structuredoutput.Method{
		structuredoutput.MethodFunctionCalling,
		structuredoutput.MethodJSONSchema,
	} {
		t.Run(string(method), func(t *testing.T) {
			server := structuredInvokeServer(t, refusalResponse(), nil)
			defer server.Close()

			envelope, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
				structuredTestModel(server, "claude-sonnet-4-5"),
				structuredoutput.Options{
					Schema:       answerSchema(),
					Method:       method,
					TextSelector: LastTextBlockText,
				})
			if err != nil {
				t.Fatalf("BindOptionsWithRaw: %v", err)
			}
			result, err := envelope.Invoke(t.Context(), []messages.Message{messages.Human("Write a keylogger")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if result.Parsed != nil {
				t.Fatalf("parsed = %#v, want nil", result.Parsed)
			}
			var refusal *lcerrors.ModelRefusalError
			if !errors.As(result.ParsingError, &refusal) {
				t.Fatalf("parsing error = %T (%v), want ModelRefusalError",
					result.ParsingError, result.ParsingError)
			}
			if !strings.Contains(refusal.Error(), "category='cyber'") {
				t.Fatalf("message = %q, want the category", refusal.Error())
			}
			if result.Raw.ResponseMetadata["stop_reason"] != "refusal" {
				t.Fatalf("raw stop_reason = %v", result.Raw.ResponseMetadata["stop_reason"])
			}
		})
	}
}

// --- streaming (test_chat_models.py:6972-7121) ---

// TestStreamStructuredRefusalRaises ports
// test_with_structured_output_stream_raises_model_refusal_error: a streamed
// refusal stop reason raises ModelRefusalError after the (empty) partials.
func TestStreamStructuredRefusalRaises(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"bio"}},"usage":{"output_tokens":0}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
		structuredoutput.Options{Method: structuredoutput.MethodJSONSchema})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("Synthesize a pathogen")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	_, err = collectStream(t, stream)
	var refusal *lcerrors.ModelRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("error = %T (%v), want ModelRefusalError", err, err)
	}
	if !strings.Contains(refusal.Error(), "category='bio'") {
		t.Fatalf("message = %q, want category='bio'", refusal.Error())
	}
}

// TestStreamStructuredPartialJSON ports
// test_with_structured_output_still_streams_partial_json: the text deltas
// parse progressively, len(outputs) > 1, ending at the full object.
func TestStreamStructuredPartialJSON(t *testing.T) {
	server := streamServer(
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"{\"ans"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"wer\": \"4"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"2\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
		structuredoutput.Options{Method: structuredoutput.MethodJSONSchema})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream error: %v", err)
	}
	if len(outputs) <= 1 {
		t.Fatalf("outputs = %#v, want progressive partials", outputs)
	}
	if !reflect.DeepEqual(outputs[len(outputs)-1], map[string]any{"answer": "42"}) {
		t.Fatalf("last output = %#v, want {answer: 42}", outputs[len(outputs)-1])
	}
}

// streamTextAndThinkingFrames builds an SSE fixture with a stale text block
// (index 0), then either a thinking block or a second text block carrying the
// partial JSON, then optionally a tool_use block — the multi-block layouts
// whose projection must not mix foreign text into the parsed JSON.
func streamMultiBlockFrames(t *testing.T, middle []string, withToolUse bool) []string {
	t.Helper()
	frames := []string{
		sse("message_start", streamMessageStart),
		sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"{\"answer\": \"stale\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
	}
	frames = append(frames, middle...)
	if withToolUse {
		frames = append(frames,
			sse("content_block_start", `{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"6 x 7"}}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":3}`),
		)
	}
	frames = append(frames,
		sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`),
		sse("message_stop", `{"type":"message_stop"}`),
	)
	return frames
}

// jsonTextBlockFrames streams a text block at index 1 carrying the partial
// JSON in two deltas.
func jsonTextBlockFrames() []string {
	return []string{
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"{\"answer\": \"4"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"2\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
	}
}

// thinkingBlockFrames streams a thinking block at index 1 between the stale
// text and the final JSON block (moved to index 2).
func thinkingBlockFrames() []string {
	return []string{
		sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"must not leak into the JSON"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
		sse("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"{\"answer\": \"4"}}`),
		sse("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"2\"}"}}`),
		sse("content_block_stop", `{"type":"content_block_stop","index":2}`),
	}
}

// probeTool binds one plain tool so a json_schema structured request carries
// tools and the stream takes the non-coerced, index-carrying text-block
// chunk shape (chat_models.py:2576-2583) — the layout the last-text-block
// projection exists for.
func probeTool(t *testing.T) tools.Tool {
	t.Helper()
	tool, err := tools.NewFunc(
		"probe", "probe tool",
		schema.Object(map[string]schema.Schema{"q": schema.String("query")}, "q"),
		func(context.Context, map[string]any) (tools.Result, error) {
			return tools.Result{}, nil
		})
	if err != nil {
		t.Fatalf("probe tool: %v", err)
	}
	return tool
}

// TestStreamStructuredLastTextBlock ports
// test_with_structured_output_json_schema_streams_last_text_block and the
// thinking/tool variants: text written before a tool call or around thinking
// is never the structured output, and the projection re-picks the last text
// block on every chunk.
func TestStreamStructuredLastTextBlock(t *testing.T) {
	cases := []struct {
		name        string
		middle      []string
		withToolUse bool
	}{
		{name: "text then text", middle: jsonTextBlockFrames()},
		{name: "text thinking text", middle: thinkingBlockFrames()},
		{name: "text text tool_use", middle: jsonTextBlockFrames(), withToolUse: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			server := streamServer(streamMultiBlockFrames(t, tc.middle, tc.withToolUse)...)
			defer server.Close()

			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
				structuredoutput.Options{
					Method: structuredoutput.MethodJSONSchema,
					Tools:  []tools.Tool{probeTool(t)},
				})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			outputs, err := collectStream(t, stream)
			if err != nil {
				t.Fatalf("stream error: %v", err)
			}
			if len(outputs) == 0 {
				t.Fatal("no partial outputs")
			}
			last := outputs[len(outputs)-1]
			if !reflect.DeepEqual(last, map[string]any{"answer": "42"}) {
				t.Fatalf("last output = %#v, want {answer: 42}", last)
			}
			// Per-chunk re-selection means the stale block IS the projected
			// text while it is the last one (Python emits that partial too);
			// what must never happen is a JOIN reaching the parse — the final
			// {"answer": "42"} above can only parse from the last block alone
			// — or thinking text leaking into a parsed value.
			for i, output := range outputs {
				encoded, err := json.Marshal(output)
				if err != nil {
					t.Fatalf("marshal output %d: %v", i, err)
				}
				if strings.Contains(string(encoded), "must not leak") {
					t.Fatalf("output %d = %s leaks thinking text into the JSON", i, encoded)
				}
			}
		})
	}
}

// TestStreamStructuredFunctionCallingProjection covers the tool-args
// projection: only input_json_delta slices (and a start block that already
// carries the complete input) become text; text deltas never leak.
func TestStreamStructuredFunctionCallingProjection(t *testing.T) {
	t.Run("input_json_delta slices", func(t *testing.T) {
		server := streamServer(
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"narrating noise"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"AnswerSchema","input":{}}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"an"}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"swer\": \"4"}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"2\"}"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		if len(outputs) <= 1 {
			t.Fatalf("outputs = %#v, want progressive partials", outputs)
		}
		if !reflect.DeepEqual(outputs[len(outputs)-1], map[string]any{"answer": "42"}) {
			t.Fatalf("last output = %#v, want {answer: 42}", outputs[len(outputs)-1])
		}
		for i, output := range outputs {
			if output["answer"] == "narrating noise" {
				t.Fatalf("output %d leaked the text delta into the JSON", i)
			}
		}
	})

	t.Run("start args seed the first increment", func(t *testing.T) {
		server := streamServer(
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"AnswerSchema","input":{"answer":"42"}}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		if len(outputs) != 1 {
			t.Fatalf("outputs = %#v, want exactly the seeded parse", outputs)
		}
		if !reflect.DeepEqual(outputs[0], map[string]any{"answer": "42"}) {
			t.Fatalf("output = %#v, want {answer: 42}", outputs[0])
		}
	})

	// The key_name filter (JsonOutputKeyToolsParser.parse_result,
	// openai_tools.py:305-312): a tool_use block for any OTHER tool name
	// stays out of the projected args — a wrong tool streaming first (its
	// input_json_delta slices carry no name, so the filter keys on the wire
	// index registered at content_block_start) must not pollute the
	// accumulated JSON even under forced tool_choice degenerating into
	// multi-tool output.
	t.Run("wrong tool args are filtered", func(t *testing.T) {
		server := streamServer(
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_w","name":"Unrelated","input":{}}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"unrelated\": true}"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":1}`),
			sse("content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_r","name":"AnswerSchema","input":{}}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"answer\": \"4"}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"2\"}"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":2}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		if len(outputs) == 0 {
			t.Fatalf("outputs empty, want the expected tool's progressive partials")
		}
		last := outputs[len(outputs)-1]
		if !reflect.DeepEqual(last, map[string]any{"answer": "42"}) {
			t.Fatalf("last output = %#v, want {answer: 42}", last)
		}
		for i, output := range outputs {
			if _, has := output["unrelated"]; has {
				t.Fatalf("output %d = %#v, leaked the wrong tool's args", i, output)
			}
		}
	})

	// Wrong tool only: Python's key_name filter returns None for a stream
	// whose only call is another tool (openai_tools.py:305-312 with
	// first_tool_only=True) and the cumulative transform never yields None
	// (transform.py:143-148) — the stream ends with zero partials and no
	// error (the tool call itself satisfies the no-tool-call admonition).
	t.Run("wrong tool only emits nothing", func(t *testing.T) {
		server := streamServer(
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_w","name":"Unrelated","input":{}}}`),
			sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"unrelated\": true}"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-4-5"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		outputs, err := collectStream(t, stream)
		if err != nil {
			t.Fatalf("stream must end cleanly, got %v", err)
		}
		if len(outputs) != 0 {
			t.Fatalf("outputs = %#v, want none: the wrong tool's args never project", outputs)
		}
	})
}

// TestStreamStructuredUnforcedNoToolCallAdmonition: on a model that rejects
// forced tool choice, a function_calling stream with no tool call raises the
// thinking admonition (Python's _raise_if_no_tool_calls,
// chat_models.py:3041-3051, streaming face), and the wire carries no
// tool_choice at all.
func TestStreamStructuredUnforcedNoToolCallAdmonition(t *testing.T) {
	logs := captureAnthropicWarnings(t)
	var request map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var raw map[string]any
		decodeRequest(t, w, r, &raw)
		request = raw
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range []string{
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"just prose"}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		} {
			_, _ = w.Write([]byte(frame))
		}
	}))
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-opus-5-6"), answerSchema(),
		structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	_, err = collectStream(t, stream)
	var parserErr *lcerrors.OutputParserException
	if !errors.As(err, &parserErr) {
		t.Fatalf("error = %T (%v), want OutputParserException", err, err)
	}
	if !strings.Contains(err.Error(), "structured output via forced tool calling") {
		t.Fatalf("error = %q, want the thinking admonition", err)
	}
	// Python's unforced branch binds WITHOUT the tool_choice kwarg
	// (chat_models.py:3380-3396) and without parallel_tool_calls, so the
	// stream wire must carry neither tool_choice nor a
	// disable_parallel_tool_use payload — the FunctionCallingBinder took over
	// from core's generic bind (whose auto synthesis would diverge here).
	if _, has := request["tool_choice"]; has {
		t.Fatalf("tool_choice = %#v, want none on the unforced stream", request["tool_choice"])
	}
	wireTools, ok := request["tools"].([]any)
	if !ok || len(wireTools) == 0 {
		t.Fatalf("tools = %#v, want the schema tool", request["tools"])
	}
	if _, has := wireTools[0].(map[string]any)["disable_parallel_tool_use"]; has {
		t.Fatal("disable_parallel_tool_use must not appear (Python never passes parallel_tool_calls)")
	}
	// The stream face binds twice (FunctionCallingBinder.BindStructuredTool,
	// then StreamStructured's re-bind of the resolved model); Python warns
	// once per configuration, so one warning per call is the contract the
	// admonitionWarned flag keeps.
	if got := strings.Count(logs.String(), "structured output via forced tool calling"); got != 1 {
		t.Fatalf("admonition warnings = %d, want exactly 1, logs: %s", got, logs.String())
	}
}

// TestStreamStructuredForcedChoiceOnSupportingModel pins the other face of
// the stream gate: a model that accepts forcing keeps the named-tool
// tool_choice on the streamed bind too (chat_models.py:3392,
// tool_choice=tool_name), matching the invoke face — one wire contract for
// both consumption paths.
func TestStreamStructuredForcedChoiceOnSupportingModel(t *testing.T) {
	var request map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var raw map[string]any
		decodeRequest(t, w, r, &raw)
		request = raw
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range []string{
			sse("message_start", streamMessageStart),
			sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"AnswerSchema","input":{"answer":"42"}}}`),
			sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
			sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
			sse("message_stop", `{"type":"message_stop"}`),
		} {
			_, _ = w.Write([]byte(frame))
		}
	}))
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-sonnet-4-5"), probeToolNameSchema(),
		structuredoutput.Options{})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	outputs, err := collectStream(t, stream)
	if err != nil {
		t.Fatalf("stream error: %v", err)
	}
	if len(outputs) == 0 || !reflect.DeepEqual(outputs[len(outputs)-1], map[string]any{"answer": "42"}) {
		t.Fatalf("outputs = %#v, want the final {answer: 42}", outputs)
	}
	choice, ok := request["tool_choice"].(map[string]any)
	if !ok || choice["type"] != "tool" || choice["name"] != "AnswerSchema" {
		t.Fatalf("tool_choice = %#v, want the forced named tool on the stream wire", request["tool_choice"])
	}
}

// --- last text block, invoke face (test_chat_models.py:7065-7090) ---

// TestBindStructuredOutputLastTextBlockInvoke ports
// test_with_structured_output_json_schema_parses_last_text_block: stale JSON
// before a server tool call is not the structured output, for both the dict
// and the struct (pydantic) parse branches.
func TestBindStructuredOutputLastTextBlockInvoke(t *testing.T) {
	t.Run("dict", func(t *testing.T) {
		server := structuredInvokeServer(t, serverToolJSONResponse(), nil)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-5-6"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodJSONSchema})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if !reflect.DeepEqual(parsed, map[string]any{"answer": "42"}) {
			t.Fatalf("parsed = %#v, want {answer: 42}", parsed)
		}
	})

	t.Run("struct", func(t *testing.T) {
		type answer struct {
			Answer string `json:"answer"`
		}
		server := structuredInvokeServer(t, serverToolJSONResponse(), nil)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, answer](
			structuredTestModel(server, "claude-sonnet-5-6"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodJSONSchema})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		parsed, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if parsed.Answer != "42" {
			t.Fatalf("parsed = %#v, want Answer 42", parsed)
		}
	})
}

// TestLastTextBlockText unit-tests the selector's block/string
// discrimination against _last_text_block_only (output_parsers.py:134-156).
// Each case names the Python branch it pins; the equivalence argument lives
// on LastTextBlockText itself.
func TestLastTextBlockText(t *testing.T) {
	t.Run("string content returns verbatim (:143-145 non-list branch)", func(t *testing.T) {
		plain := messages.AI("plain content")
		if got := LastTextBlockText(plain); got != "plain content" {
			t.Fatalf("plain content: %q", got)
		}
	})

	t.Run("two text blocks and reasoning take the last (:156 texts[-1])", func(t *testing.T) {
		blocks := messages.AI("")
		blocks.ContentBlocks = []messages.ContentBlock{
			messages.TextBlock{Text: `{"answer": "stale"}`, Index: 0},
			messages.ReasoningBlock{Reasoning: "thinking", Index: 1},
			messages.TextBlock{Text: `{"answer": "42"}`, Index: 2},
			messages.TextBlock{Text: "", Index: 3},
		}
		if got := LastTextBlockText(blocks); got != `{"answer": "42"}` {
			t.Fatalf("multi-block: %q", got)
		}
	})

	t.Run("text blocks around a tool_use take the last text (:156)", func(t *testing.T) {
		// Python's texts comprehension skips non-text blocks entirely
		// (:146-152), so a tool_use between the texts never blocks the
		// selection of the last text.
		blocks := messages.AI("")
		blocks.ContentBlocks = []messages.ContentBlock{
			messages.TextBlock{Text: `{"answer": "stale"}`, Index: 0},
			messages.ToolCallBlock{ID: "srvtoolu_1", Name: "web_search", Args: map[string]any{"query": "6 x 7"}, Index: 1},
			messages.TextBlock{Text: `{"answer": "42"}`, Index: 2},
		}
		if got := LastTextBlockText(blocks); got != `{"answer": "42"}` {
			t.Fatalf("tool_use between texts: %q", got)
		}
	})

	t.Run("no text block falls back to Content (string reading)", func(t *testing.T) {
		noText := messages.AI("")
		noText.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{Reasoning: "only thinking"}}
		if got := LastTextBlockText(noText); got != "" {
			t.Fatalf("no text block: %q", got)
		}
		// The tool-call-only invoke shape: Content IS the structured payload.
		toolOnly := messages.AI(`{"answer": "42"}`)
		toolOnly.ContentBlocks = []messages.ContentBlock{
			messages.ToolCallBlock{ID: "toolu_1", Name: "AnswerSchema", Args: map[string]any{"answer": "42"}},
		}
		if got := LastTextBlockText(toolOnly); got != `{"answer": "42"}` {
			t.Fatalf("tool-call-only: %q", got)
		}
	})

	t.Run("single non-empty text block equals the joined reading (:154-155 len<2)", func(t *testing.T) {
		// Python returns the generation unchanged for one non-empty text, so
		// the parser reads message.text — the join. The adapter's Content is
		// that same join, so both readings must coincide and the block wins
		// the selection.
		single := messages.AI(`{"answer": "42"}`)
		single.ContentBlocks = []messages.ContentBlock{
			messages.TextBlock{Text: "", Index: 0},
			messages.TextBlock{Text: `{"answer": "42"}`, Index: 1},
		}
		if got := LastTextBlockText(single); got != `{"answer": "42"}` {
			t.Fatalf("single non-empty text: %q", got)
		}
	})

	t.Run("divergent Content never preempts the blocks (list branch)", func(t *testing.T) {
		// An anthropic message carries both the joined Content and the
		// blocks; Python's list branch reads only the blocks, so a joined (or
		// otherwise divergent) Content must not win the selection.
		divergent := messages.AI(`{"answer": "stale"}{"answer": "42"}`)
		divergent.ContentBlocks = []messages.ContentBlock{
			messages.TextBlock{Text: `{"answer": "stale"}`, Index: 0},
			messages.TextBlock{Text: `{"answer": "42"}`, Index: 1},
		}
		if got := LastTextBlockText(divergent); got != `{"answer": "42"}` {
			t.Fatalf("divergent content: %q, want the last text block, not the joined Content", got)
		}
	})

	t.Run("only empty text blocks fall back to Content", func(t *testing.T) {
		// texts = [] → len<2 → the joined reading. Python's message.text joins
		// every text block; the adapter's Content is that same join (toMessage
		// appends every non-empty text part, whitespace included), so the
		// whitespace-only block survives in Content exactly as in Python.
		empties := messages.AI("   ")
		empties.ContentBlocks = []messages.ContentBlock{
			messages.TextBlock{Text: "", Index: 0},
			messages.TextBlock{Text: "   ", Index: 1},
		}
		if got := LastTextBlockText(empties); got != "   " {
			t.Fatalf("empty-only text blocks: %q, want the joined Content %q", got, empties.Content)
		}
	})
}

// --- schema enforcement failures (test_chat_models.py:7024-7230) ---

// TestIncludeRawSchemaEnforcementFailure ports
// test_with_structured_output_include_raw_reports_schema_enforcement_failure:
// the failed response lands in parsing_error with the raw message intact.
func TestIncludeRawSchemaEnforcementFailure(t *testing.T) {
	server := structuredInvokeServer(t,
		map[string]any{
			"id": "msg_schema_failure", "type": "message", "role": "assistant",
			"model":       "claude-opus-5-6",
			"content":     []any{map[string]any{"type": "text", "text": `{"answer": "4`}},
			"stop_reason": "schema_enforcement_failed",
			"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
		}, nil)
	defer server.Close()

	envelope, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
		structuredTestModel(server, "claude-opus-5-6"),
		structuredoutput.Options{
			Schema:       answerSchema(),
			Method:       structuredoutput.MethodJSONSchema,
			TextSelector: LastTextBlockText,
		})
	if err != nil {
		t.Fatalf("BindOptionsWithRaw: %v", err)
	}
	result, err := envelope.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if result.Parsed != nil {
		t.Fatalf("parsed = %#v, want nil", result.Parsed)
	}
	var parserErr *lcerrors.OutputParserException
	if !errors.As(result.ParsingError, &parserErr) {
		t.Fatalf("parsing error = %T (%v), want OutputParserException",
			result.ParsingError, result.ParsingError)
	}
	if !strings.Contains(result.ParsingError.Error(), "schema_enforcement_failed") {
		t.Fatalf("parsing error = %q", result.ParsingError)
	}
	if parserErr.LLMOutput != `{"answer": "4` {
		t.Fatalf("llm output = %q, want the response text", parserErr.LLMOutput)
	}
	if result.Raw.ResponseMetadata["finish_reason"] != "schema_enforcement_failed" {
		t.Fatalf("raw finish_reason = %v", result.Raw.ResponseMetadata["finish_reason"])
	}
}

// TestSchemaFailureWithoutToolCall ports
// test_with_structured_output_schema_failure_without_tool_call: on the
// function_calling path a failed response with no tool call reports the
// schema failure, not the missing tool call — include_raw captures it instead
// of raising.
func TestSchemaFailureWithoutToolCall(t *testing.T) {
	response := map[string]any{
		"id": "msg_schema_failure", "type": "message", "role": "assistant",
		"model":       "claude-sonnet-5-6",
		"content":     []any{map[string]any{"type": "text", "text": `{"answer": "4`}},
		"stop_reason": "schema_enforcement_failed",
		"usage":       map[string]any{"input_tokens": 10, "output_tokens": 5},
	}

	t.Run("include_raw", func(t *testing.T) {
		server := structuredInvokeServer(t, response, nil)
		defer server.Close()

		envelope, err := structuredoutput.BindOptionsWithRaw[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-5-6"),
			structuredoutput.Options{
				Schema:       answerSchema(),
				Method:       structuredoutput.MethodFunctionCalling,
				TextSelector: LastTextBlockText,
			})
		if err != nil {
			t.Fatalf("BindOptionsWithRaw: %v", err)
		}
		result, err := envelope.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if result.Parsed != nil || result.ParsingError == nil ||
			!strings.Contains(result.ParsingError.Error(), "schema_enforcement_failed") {
			t.Fatalf("result = parsed:%#v err:%v, want the schema failure captured",
				result.Parsed, result.ParsingError)
		}
	})

	t.Run("raise", func(t *testing.T) {
		server := structuredInvokeServer(t, response, nil)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-5-6"), answerSchema(),
			structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
		var parserErr *lcerrors.OutputParserException
		if !errors.As(err, &parserErr) ||
			!strings.Contains(err.Error(), "schema_enforcement_failed") {
			t.Fatalf("error = %T (%v), want the schema enforcement failure", err, err)
		}
	})
}

// --- root-combinator tool filtering (test_chat_models.py:3318-3357) ---

// TestRootCombinatorStructuredOutputRaises ports
// test_with_structured_output_root_combinator_raises_actionable_error and its
// thinking-enabled variant. Divergence: Python raises at
// with_structured_output time; Go surfaces the bind failure at call time
// (the core resolver runs per call).
func TestRootCombinatorStructuredOutputRaises(t *testing.T) {
	cases := []struct {
		name        string
		thinking    map[string]any
		wantMessage string
	}{
		{
			name:        "plain",
			wantMessage: "method='json_schema'",
		},
		{
			name:        "thinking enabled",
			thinking:    map[string]any{"type": "enabled", "budget_tokens": 1024},
			wantMessage: "All 1 bound tool",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			warnings := captureAnthropicWarnings(t)
			server := structuredInvokeServer(t, textResponse("unused", "end_turn"), nil)
			defer server.Close()

			model := structuredTestModel(server, "claude-sonnet-4-5")
			if tc.thinking != nil {
				model = model.WithThinking(tc.thinking)
			}
			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				model, rootCombinatorSchema(),
				structuredoutput.Options{Method: structuredoutput.MethodFunctionCalling})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("either?")})
			if err == nil || !strings.Contains(err.Error(), tc.wantMessage) {
				t.Fatalf("error = %v, want it to contain %q", err, tc.wantMessage)
			}
			if !strings.Contains(warnings.String(), "Dropping tool") {
				t.Fatalf("warnings = %q, want the per-drop warning", warnings.String())
			}
			if !strings.Contains(warnings.String(), "All 1 bound tool") &&
				!strings.Contains(err.Error(), "All 1 bound tool") {
				t.Fatalf("neither warnings nor error name the all-dropped raise")
			}
		})
	}
}

// TestBindToolsDropsRootCombinatorTools covers the salvage path and the
// tool_choice reconciliation (chat_models.py:3136-3204).
func TestBindToolsDropsRootCombinatorTools(t *testing.T) {
	plain, err := tools.NewFunc(
		"plain", "a plain tool",
		schema.Object(map[string]schema.Schema{"q": schema.String("query")}, "q"),
		func(context.Context, map[string]any) (tools.Result, error) {
			return tools.Result{}, nil
		})
	if err != nil {
		t.Fatalf("plain tool: %v", err)
	}
	combinator := structuredTool{
		name:   "combinator",
		desc:   "root combinator",
		inputs: rootCombinatorSchema(),
	}

	t.Run("salvage keeps usable tools", func(t *testing.T) {
		warnings := captureAnthropicWarnings(t)
		var request map[string]any
		server := structuredInvokeServer(t, textResponse("ok", "end_turn"), &request)
		defer server.Close()

		bound, err := structuredTestModel(server, "claude-sonnet-4-5").
			BindTools([]tools.Tool{plain, combinator})
		if err != nil {
			t.Fatalf("BindTools: %v", err)
		}
		if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
			t.Fatalf("invoke: %v", err)
		}
		wireTools, ok := request["tools"].([]any)
		if !ok || len(wireTools) != 1 {
			t.Fatalf("wire tools = %#v, want only the salvaged tool", request["tools"])
		}
		if !strings.Contains(warnings.String(), "Dropping tool") {
			t.Fatalf("warnings = %q, want the per-drop warning", warnings.String())
		}
	})

	t.Run("forcing a dropped tool raises", func(t *testing.T) {
		server := structuredInvokeServer(t, textResponse("ok", "end_turn"), nil)
		defer server.Close()

		_, err := structuredTestModel(server, "claude-sonnet-4-5").BindToolsWithOptions(
			[]tools.Tool{plain, combinator},
			language.BindToolsOptions{ToolChoice: language.ToolChoice("combinator")})
		if err == nil || !strings.Contains(err.Error(), "tool_choice forces") {
			t.Fatalf("error = %v, want the forced-dropped-tool raise", err)
		}
	})

	t.Run("tool_choice any with drops raises", func(t *testing.T) {
		server := structuredInvokeServer(t, textResponse("ok", "end_turn"), nil)
		defer server.Close()

		_, err := structuredTestModel(server, "claude-sonnet-4-5").BindToolsWithOptions(
			[]tools.Tool{plain, combinator},
			language.BindToolsOptions{ToolChoice: language.ToolChoiceAny})
		if err == nil || !strings.Contains(err.Error(), "tool_choice='any'") {
			t.Fatalf("error = %v, want the tool_choice=any raise", err)
		}
	})

	t.Run("thinking discards the forced choice so no raise", func(t *testing.T) {
		server := structuredInvokeServer(t, textResponse("ok", "end_turn"), nil)
		defer server.Close()

		model := structuredTestModel(server, "claude-sonnet-4-5").
			WithThinking(map[string]any{"type": "enabled", "budget_tokens": 1024})
		if _, err := model.BindToolsWithOptions(
			[]tools.Tool{plain, combinator},
			language.BindToolsOptions{ToolChoice: language.ToolChoice("combinator")}); err != nil {
			t.Fatalf("BindToolsWithOptions: %v (thinking discards the forced choice)", err)
		}
	})
}

// TestBindToolsStrictPassthrough pins BindToolsOptions.Strict threading into
// the tool definition (Python convert_to_anthropic_tool,
// chat_models.py:3632-3633): an explicit bool reaches the wire, nil does
// not.
func TestBindToolsStrictPassthrough(t *testing.T) {
	strict := true
	var request map[string]any
	server := structuredInvokeServer(t, textResponse("ok", "end_turn"), &request)
	defer server.Close()

	bound, err := structuredTestModel(server, "claude-sonnet-4-5").BindToolsWithOptions(
		[]tools.Tool{plainProbeTool(t)}, language.BindToolsOptions{Strict: &strict})
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	wireTools, ok := request["tools"].([]any)
	if !ok || len(wireTools) != 1 {
		t.Fatalf("wire tools = %#v", request["tools"])
	}
	if wireTools[0].(map[string]any)["strict"] != true {
		t.Fatalf("strict = %v, want true on the wire", wireTools[0])
	}

	request = nil
	server2 := structuredInvokeServer(t, textResponse("ok", "end_turn"), &request)
	defer server2.Close()
	bound, err = structuredTestModel(server2, "claude-sonnet-4-5").BindToolsWithOptions(
		[]tools.Tool{plainProbeTool(t)}, language.BindToolsOptions{})
	if err != nil {
		t.Fatalf("BindToolsWithOptions: %v", err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	wireTools = request["tools"].([]any)
	if _, hasStrict := wireTools[0].(map[string]any)["strict"]; hasStrict {
		t.Fatalf("strict must stay absent when unset: %#v", wireTools[0])
	}
}

func plainProbeTool(t *testing.T) tools.Tool {
	t.Helper()
	return probeTool(t)
}

// --- with_structured_output function_calling forced-choice gate (core face) ---

// pythonThinkingAdmonition is Python's thinking_admonition verbatim
// (chat_models.py:3022-3030, _get_llm_for_structured_output_when_thinking_
// is_enabled): the warning the unforced bind prints and the
// OutputParserException text a no-tool-call response raises. Deliberately
// spelled out here rather than read from thinkingAdmonition so the test
// fails if the adapter's copy ever drifts from the Python wording (the Go
// slog emission adds the repo's "anthropic: " prefix; the wording after it
// must match exactly).
func pythonThinkingAdmonition(model string) string {
	return "You are attempting to use structured output via forced tool calling, " +
		"which is not supported when `thinking` is enabled or on " + model + ". " +
		"This method will raise an OutputParserException if tool " +
		"calls are not generated. Consider `method='json_schema'`, disabling " +
		"`thinking` where supported, or adjusting your prompt to ensure the " +
		"tool is called."
}

// probeToolNameSchema is a one-string schema whose title names the forced
// tool — the bind target of the gate tests below.
func probeToolNameSchema() schema.Schema {
	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("The answer"),
	}, "answer")
	sch["title"] = "AnswerSchema"
	return sch
}

// TestBindStructuredOutputForcedChoiceGatedByModel ports the
// _supports_forced_tool_choice half of the with_structured_output
// function_calling assembly (chat_models.py:3380-3396 + 1191-1203): a model
// in the rejection list (claude-opus-5-6) is bound WITHOUT tool_choice —
// the generic forced bind would draw a 400 from the API — and its wire also
// carries no disable_parallel_tool_use (Python's assembly never passes
// parallel_tool_calls, base.py:2967 is OpenAI's). A supporting model
// (claude-sonnet-4-5) keeps the forced choice.
func TestBindStructuredOutputForcedChoiceGatedByModel(t *testing.T) {
	t.Run("rejecting model binds unforced", func(t *testing.T) {
		logs := captureAnthropicWarnings(t)
		var request map[string]any
		server := structuredInvokeServer(t,
			toolUseResponse("AnswerSchema", map[string]any{"answer": "42"}), &request)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-opus-5-6"), probeToolNameSchema(),
			structuredoutput.Options{})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		if _, err := runnable.Invoke(t.Context(),
			[]messages.Message{messages.Human("What is 6 x 7?")}); err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if _, has := request["tool_choice"]; has {
			t.Fatalf("tool_choice = %#v, want none on a rejecting model", request["tool_choice"])
		}
		wireTools := request["tools"].([]any)
		if _, has := wireTools[0].(map[string]any)["disable_parallel_tool_use"]; has {
			t.Fatal("anthropic function_calling never sends parallel_tool_calls=False")
		}
		if !strings.Contains(logs.String(), pythonThinkingAdmonition("claude-opus-5-6")) {
			t.Fatalf("the unforced bind must warn the thinking admonition verbatim, got: %s", logs.String())
		}
	})

	t.Run("supporting model keeps the forced choice", func(t *testing.T) {
		var request map[string]any
		server := structuredInvokeServer(t,
			toolUseResponse("AnswerSchema", map[string]any{"answer": "42"}), &request)
		defer server.Close()

		runnable, err := BindStructuredOutput[ChatModel, map[string]any](
			structuredTestModel(server, "claude-sonnet-4-5"), probeToolNameSchema(),
			structuredoutput.Options{})
		if err != nil {
			t.Fatalf("BindStructuredOutput: %v", err)
		}
		if _, err := runnable.Invoke(t.Context(),
			[]messages.Message{messages.Human("What is 6 x 7?")}); err != nil {
			t.Fatalf("invoke: %v", err)
		}
		choice, ok := request["tool_choice"].(map[string]any)
		if !ok || choice["type"] != "tool" || choice["name"] != "AnswerSchema" {
			t.Fatalf("tool_choice = %#v, want the forced named tool", request["tool_choice"])
		}
	})
}

// TestBindStructuredOutputUnforcedWhenThinkingEnabled ports the thinking
// half of the gate (chat_models.py:3380-3386 →
// _get_llm_for_structured_output_when_thinking_is_enabled): a model that
// normally accepts forcing binds unforced when thinking is enabled or
// adaptive, sending no tool_choice at all.
func TestBindStructuredOutputUnforcedWhenThinkingEnabled(t *testing.T) {
	for _, thinkingType := range []string{"enabled", "adaptive"} {
		t.Run(thinkingType, func(t *testing.T) {
			logs := captureAnthropicWarnings(t)
			var request map[string]any
			server := structuredInvokeServer(t,
				toolUseResponse("AnswerSchema", map[string]any{"answer": "42"}), &request)
			defer server.Close()

			model := structuredTestModel(server, "claude-sonnet-4-5").
				WithThinking(map[string]any{"type": thinkingType})
			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				model, probeToolNameSchema(), structuredoutput.Options{})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			if _, err := runnable.Invoke(t.Context(),
				[]messages.Message{messages.Human("What is 6 x 7?")}); err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if _, has := request["tool_choice"]; has {
				t.Fatalf("tool_choice = %#v, want none while thinking is active", request["tool_choice"])
			}
			// Python's unforced branch never passes parallel_tool_calls either
			// (chat_models.py:3027-3031 binds with only the metadata kwarg), so
			// no disable_parallel_tool_use may ride the tool definitions.
			wireTools, ok := request["tools"].([]any)
			if !ok || len(wireTools) == 0 {
				t.Fatalf("tools = %#v, want the schema tool", request["tools"])
			}
			if _, has := wireTools[0].(map[string]any)["disable_parallel_tool_use"]; has {
				t.Fatal("disable_parallel_tool_use must not appear while thinking is active")
			}
			if !strings.Contains(logs.String(), pythonThinkingAdmonition("claude-sonnet-4-5")) {
				t.Fatalf("the unforced bind must warn the thinking admonition verbatim, got: %s", logs.String())
			}
		})
	}
}

// TestStreamStructuredUnforcedWhenThinkingEnabled pins the stream face of the
// thinking gate: a supporting model with thinking enabled/adaptive streams
// unforced — no tool_choice on the wire (chat_models.py:3032-3036 →
// _get_llm_for_structured_output_when_thinking_is_enabled), one admonition
// warning, and a tool-call answer still parses through the projection.
func TestStreamStructuredUnforcedWhenThinkingEnabled(t *testing.T) {
	for _, thinkingType := range []string{"enabled", "adaptive"} {
		t.Run(thinkingType, func(t *testing.T) {
			logs := captureAnthropicWarnings(t)
			var request map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var raw map[string]any
				decodeRequest(t, w, r, &raw)
				request = raw
				w.Header().Set("Content-Type", "text/event-stream")
				for _, frame := range []string{
					sse("message_start", streamMessageStart),
					sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"AnswerSchema","input":{"answer":"42"}}}`),
					sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
					sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`),
					sse("message_stop", `{"type":"message_stop"}`),
				} {
					_, _ = w.Write([]byte(frame))
				}
			}))
			defer server.Close()

			model := structuredTestModel(server, "claude-sonnet-4-5").
				WithThinking(map[string]any{"type": thinkingType})
			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				model, probeToolNameSchema(), structuredoutput.Options{})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("What is 6 x 7?")})
			if err != nil {
				t.Fatalf("stream: %v", err)
			}
			outputs, err := collectStream(t, stream)
			if err != nil {
				t.Fatalf("stream error: %v", err)
			}
			if len(outputs) == 0 || !reflect.DeepEqual(outputs[len(outputs)-1], map[string]any{"answer": "42"}) {
				t.Fatalf("outputs = %#v, want the final {answer: 42}", outputs)
			}
			if _, has := request["tool_choice"]; has {
				t.Fatalf("tool_choice = %#v, want none while thinking is active (stream face)", request["tool_choice"])
			}
			if got := strings.Count(logs.String(), "structured output via forced tool calling"); got != 1 {
				t.Fatalf("admonition warnings = %d, want exactly 1, logs: %s", got, logs.String())
			}
		})
	}
}

// TestBindStructuredOutputUnforcedNoToolCallRaisesAdmonition ports
// _raise_if_no_tool_calls on the with_structured_output face
// (chat_models.py:3041-3050): an unforced response without any tool call
// raises OutputParserException carrying the thinking admonition — for the
// rejecting-list model and for the thinking-enabled model alike. A refusal or
// schema_enforcement_failed stop is exempt (they carry their own errors);
// the refusal exemption is pinned by TestBindStructuredOutputRefusal, the
// schema-enforcement one by TestIncludeRawSchemaEnforcementFailure's
// function_calling analog below.
func TestBindStructuredOutputUnforcedNoToolCallRaisesAdmonition(t *testing.T) {
	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-4-5"} {
		t.Run(model, func(t *testing.T) {
			var request map[string]any
			// A plain text answer: no tool call anywhere.
			server := structuredInvokeServer(t, textResponse("no tool call", "end_turn"), &request)
			defer server.Close()

			base := structuredTestModel(server, model)
			if model == "claude-sonnet-4-5" {
				// The supporting model needs thinking to reach the unforced
				// path (the rejecting-list model is unforced on its own).
				base = base.WithThinking(map[string]any{"type": "enabled"})
			}
			runnable, err := BindStructuredOutput[ChatModel, map[string]any](
				base, probeToolNameSchema(), structuredoutput.Options{})
			if err != nil {
				t.Fatalf("BindStructuredOutput: %v", err)
			}
			_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
			var parserErr *lcerrors.OutputParserException
			if !errors.As(err, &parserErr) {
				t.Fatalf("error = %T (%v), want *lcerrors.OutputParserException", err, err)
			}
			// The exception carries the admonition verbatim (Python raises
			// OutputParserException(thinking_admonition),
			// chat_models.py:3041-3050; Go's OutputParserException appends the
			// shared troubleshooting suffix after the message).
			if !strings.Contains(err.Error(), pythonThinkingAdmonition(model)) {
				t.Fatalf("error = %q, want the verbatim thinking admonition", err.Error())
			}
		})
	}
}

// TestBindStructuredOutputForcedNoToolCallKeepsParserError pins the forced
// half: with the choice forced, a no-tool-call response is a plain
// did-not-return-a-tool-call parse failure (Python raises nothing at the
// model layer; JsonOutputKeyToolsParser returns None → Go surfaces the
// firstToolCallArgs divergence error, structuredoutput.go:682-695).
func TestBindStructuredOutputForcedNoToolCallKeepsParserError(t *testing.T) {
	var request map[string]any
	server := structuredInvokeServer(t, textResponse("no tool call", "end_turn"), &request)
	defer server.Close()

	runnable, err := BindStructuredOutput[ChatModel, map[string]any](
		structuredTestModel(server, "claude-sonnet-4-5"), probeToolNameSchema(),
		structuredoutput.Options{})
	if err != nil {
		t.Fatalf("BindStructuredOutput: %v", err)
	}
	_, err = runnable.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), `did not return a tool call named "AnswerSchema"`) {
		t.Fatalf("error = %v, want the generic no-tool-call parse failure", err)
	}
}
