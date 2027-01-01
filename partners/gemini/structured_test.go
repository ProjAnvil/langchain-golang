package gemini

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
)

// jokeSchema mirrors the standardtests Joke fixture.
func jokeSchema() schema.Schema {
	sch := schema.Object(map[string]schema.Schema{
		"setup":     schema.String("question to set up a joke"),
		"punchline": schema.String("answer to resolve a joke"),
	}, "setup", "punchline")
	sch["title"] = "Joke"
	sch["description"] = "Joke to tell user."
	return sch
}

// TestInvokeStructuredResponseJsonSchema covers
// with_structured_output(method="json_schema") behavior: the request carries
// generationConfig.responseMimeType "application/json" plus
// responseJsonSchema with the standard JSON schema passed through, and the
// returned message text is the model's JSON. 【上游源缺失声明】
// langchain-google-genai is not present in the local Python clone, so the
// upstream wire shape cannot be verified against Python source here; the
// assertion follows Go-internal consistency and the anthropic/openai
// convention.
func TestInvokeStructuredResponseJsonSchema(t *testing.T) {
	var generation map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		generation, _ = body["generationConfig"].(map[string]any)
		_, _ = w.Write([]byte(`{
			"candidates":[{"content":{"role":"model","parts":[
				{"text":"{\"setup\":\"Why go?\",\"punchline\":\"No NULLs.\"}"}
			]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":6,"candidatesTokenCount":9,"totalTokenCount":15}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	)
	response, err := model.InvokeStructured(t.Context(), []messages.Message{
		messages.Human("Tell me a joke."),
	}, jokeSchema())
	if err != nil {
		t.Fatalf("InvokeStructured: %v", err)
	}

	if generation == nil {
		t.Fatalf("generationConfig missing")
	}
	if generation["responseMimeType"] != "application/json" {
		t.Errorf("responseMimeType: %v", generation["responseMimeType"])
	}
	jsonSchema, ok := generation["responseJsonSchema"].(map[string]any)
	if !ok {
		t.Fatalf("responseJsonSchema: %v", generation["responseJsonSchema"])
	}
	// The standard JSON schema passes through untouched (lowercase types,
	// required list, title) — Python's response_json_schema behavior.
	if jsonSchema["type"] != "object" {
		t.Errorf("responseJsonSchema type: %v", jsonSchema["type"])
	}
	if required, _ := jsonSchema["required"].([]any); len(required) != 2 {
		t.Errorf("responseJsonSchema required: %v", jsonSchema["required"])
	}

	var parsed map[string]any
	if err := json.Unmarshal([]byte(response.Content), &parsed); err != nil {
		t.Fatalf("structured content not JSON: %v (%q)", err, response.Content)
	}
	if parsed["setup"] != "Why go?" || parsed["punchline"] != "No NULLs." {
		t.Errorf("structured content: %v", parsed)
	}
	if response.UsageMetadata.TotalTokens != 15 {
		t.Errorf("usage passthrough: %+v", response.UsageMetadata)
	}
}

// TestStructuredOutputBindingComposable verifies the model satisfies the
// structuredoutput.BindJSON generic (JSONSchemaModel), the typed counterpart
// of Python's with_structured_output.
func TestStructuredOutputBindingComposable(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[
			{"text":"{\"setup\":\"a\",\"punchline\":\"b\"}"}
		]}}]}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	)
	runnable, err := structuredoutput.BindJSON[ChatModel, modelT](
		model,
		"Joke",
		jokeSchema(),
		true,
	)
	if err != nil {
		t.Fatalf("BindJSON: %v", err)
	}
	result, err := runnable.Invoke(t.Context(), []messages.Message{messages.Human("joke")})
	if err != nil {
		t.Fatalf("BindJSON invoke: %v", err)
	}
	if result.Setup != "a" || result.Punchline != "b" {
		t.Errorf("parsed result: %+v", result)
	}
	if !strings.HasPrefix(model.LLMType(), "chat-google") {
		t.Errorf("llm type: %q", model.LLMType())
	}
}

type modelT struct {
	Setup     string `json:"setup"`
	Punchline string `json:"punchline"`
}

// newStructuredStreamServer serves an SSE streamGenerateContent endpoint that
// captures the request's generationConfig and replays fragments as one text
// part per frame (the terminal frame adds finishReason and usage).
func newStructuredStreamServer(t *testing.T, fragments []string) (*httptest.Server, *map[string]any) {
	t.Helper()
	var generation map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "streamGenerateContent") {
			t.Errorf("stream path: %q", r.URL.Path)
			http.Error(w, "unexpected path", http.StatusNotFound)
			return
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		generation, _ = body["generationConfig"].(map[string]any)
		w.Header().Set("Content-Type", "text/event-stream")
		for i, fragment := range fragments {
			frame := fmt.Sprintf(`{"candidates":[{"content":{"parts":[{"text":%s}]}}]}`, mustJSON(fragment))
			if i == len(fragments)-1 {
				frame = fmt.Sprintf(
					`{"candidates":[{"content":{"parts":[{"text":%s}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":6,"candidatesTokenCount":9,"totalTokenCount":15}}`,
					mustJSON(fragment))
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", frame)
		}
	}))
	t.Cleanup(server.Close)
	return server, &generation
}

// TestStreamStructuredResponseJsonSchema asserts the wire shape of
// StreamStructured: the streamGenerateContent request carries
// generationConfig.responseMimeType "application/json" plus
// responseJsonSchema (invoke and stream share buildGenerateContentConfig), and
// the yielded chunks are the JSON text deltas. 【上游源缺失声明】
// langchain-google-genai is not present in the local Python clone, so the
// upstream streaming wire shape cannot be verified against Python source
// here; the assertion follows Go-internal consistency (one request builder
// for both faces) and the anthropic/openai convention.
func TestStreamStructuredResponseJsonSchema(t *testing.T) {
	fragments := []string{`{"setup":"Why go?","`, `punchline":"No NULLs."}`}
	server, generationPtr := newStructuredStreamServer(t, fragments)

	// The json_schema face: the model carries a structuredOutput binding
	// (core's configureStructuredSchema binds it before StreamStructured),
	// so the stream forwards the JSON text deltas over the native
	// responseMimeType+responseJsonSchema request.
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	).WithStructuredOutput("Joke", jokeSchema(), true)
	stream, err := model.StreamStructured(t.Context(), []messages.Message{
		messages.Human("Tell me a joke."),
	}, jokeSchema())
	if err != nil {
		t.Fatalf("StreamStructured: %v", err)
	}
	defer func() { _ = stream.Close() }()

	var joined strings.Builder
	chunks := 0
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("stream next: %v", err)
		}
		if !ok {
			break
		}
		chunks++
		joined.WriteString(chunk.Content)
	}
	if want := `{"setup":"Why go?","punchline":"No NULLs."}`; joined.String() != want {
		t.Errorf("streamed text: got %q want %q", joined.String(), want)
	}
	if chunks != len(fragments) {
		t.Errorf("chunk count: got %d want %d (one text delta per SSE frame)", chunks, len(fragments))
	}

	generation := *generationPtr
	if generation == nil {
		t.Fatalf("generationConfig missing")
	}
	if generation["responseMimeType"] != "application/json" {
		t.Errorf("responseMimeType: %v", generation["responseMimeType"])
	}
	jsonSchema, ok := generation["responseJsonSchema"].(map[string]any)
	if !ok {
		t.Fatalf("responseJsonSchema: %v", generation["responseJsonSchema"])
	}
	if jsonSchema["type"] != "object" {
		t.Errorf("responseJsonSchema type: %v", jsonSchema["type"])
	}
	if required, _ := jsonSchema["required"].([]any); len(required) != 2 {
		t.Errorf("responseJsonSchema required: %v", jsonSchema["required"])
	}
}

// TestStreamStructuredPartialJSONProgressive mirrors Python
// test_with_structured_output_still_streams_partial_json
// (test_base.py:6451-6472): a model streaming its JSON as '{"ans',
// 'wer": "4', '2"}' must make the structured runnable's stream emit more than
// one partial parse ending in the complete value (the assertion form is
// Python's — len(outputs) > 1 and outputs[-1] == the full dict).
func TestStreamStructuredPartialJSONProgressive(t *testing.T) {
	server, _ := newStructuredStreamServer(t, []string{`{"ans`, `wer": "4`, `2"}`})

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	)
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model,
		structuredoutput.Options{
			Schema: schema.Object(map[string]schema.Schema{
				"answer": schema.String("the answer"),
			}, "answer"),
			Method: structuredoutput.MethodJSONSchema,
		},
	)
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{
		messages.Human("What is 6 x 7?"),
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	var outputs []map[string]any
	for {
		partial, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("stream next: %v", err)
		}
		if !ok {
			break
		}
		outputs = append(outputs, partial)
	}
	if len(outputs) <= 1 {
		t.Fatalf("structured stream must emit more than one partial, got %d (%v)",
			len(outputs), outputs)
	}
	final := outputs[len(outputs)-1]
	if final["answer"] != "42" {
		t.Errorf("final partial: got %v want {answer:42}", final)
	}
	// Progressive growth: every earlier partial's answer (when the key has
	// materialized) is a string prefix of the final value — the parse only
	// ever accumulates, never contradicts.
	for i, partial := range outputs[:len(outputs)-1] {
		if value, ok := partial["answer"].(string); ok && !strings.HasPrefix("42", value) {
			t.Errorf("partial %d answer %q is not a prefix of the final value", i, value)
		}
	}
}

// TestJSONModeDowngradesToJSONSchema covers the json_mode 通约: the adapter
// declares StructuredOutput without JSONMode, so a json_mode request hits
// core's anthropic-style downgrade (validateMethod warning + rewrite to
// json_schema, the Go counterpart of chat_models.py:3366-3368) instead of
// being rejected — the downgraded request carries responseJsonSchema on the
// wire and parses normally. 【上游源缺失声明】langchain-google-genai is not
// present in the local Python clone, so the upstream json_mode handling
// cannot be verified against Python source here; this is the Go 通约 choice
// shared with anthropic.
func TestJSONModeDowngradesToJSONSchema(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
		}
		generation, _ := body["generationConfig"].(map[string]any)
		if generation["responseJsonSchema"] == nil {
			t.Errorf("downgraded json_mode request must carry responseJsonSchema: %v", generation)
		}
		_, _ = w.Write([]byte(`{
			"candidates":[{"content":{"role":"model","parts":[
				{"text":"{\"setup\":\"Why go?\",\"punchline\":\"No NULLs.\"}"}
			]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":6,"candidatesTokenCount":9,"totalTokenCount":15}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	)

	var logs bytes.Buffer
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model,
		structuredoutput.Options{
			Schema: jokeSchema(),
			Method: structuredoutput.MethodJSONMode,
		},
	)
	slog.SetDefault(previous)
	if err != nil {
		t.Fatalf("BindOptions(json_mode): %v", err)
	}
	if !strings.Contains(logs.String(),
		"Unrecognized structured output method 'json_mode'. Defaulting to 'json_schema' method.") {
		t.Errorf("downgrade warning missing, logs: %q", logs.String())
	}

	result, err := runnable.Invoke(t.Context(), []messages.Message{
		messages.Human("Tell me a joke."),
	})
	if err != nil {
		t.Fatalf("downgraded invoke: %v", err)
	}
	if result["setup"] != "Why go?" || result["punchline"] != "No NULLs." {
		t.Errorf("downgraded result: %v", result)
	}
}

// mustAnyJSON encodes any fixture value (the args map of a functionCall
// part), failing the test on an encode error.
func mustAnyJSON(t *testing.T, v any) []byte {
	t.Helper()
	encoded, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("encode fixture: %v", err)
	}
	return encoded
}

// newFunctionCallStreamServer serves a streamGenerateContent endpoint that
// captures the request body and streams one functionCall part (the terminal
// frame adds finishReason).
func newFunctionCallStreamServer(
	t *testing.T,
	name string,
	args map[string]any,
) (*httptest.Server, *map[string]any) {
	t.Helper()
	var request map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		frames := []string{
			fmt.Sprintf(`{"candidates":[{"content":{"parts":[{"functionCall":{"name":%s,"args":%s}}]}}]}`,
				mustJSON(name), mustAnyJSON(t, args)),
			`{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}`,
		}
		for _, frame := range frames {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", frame)
		}
	}))
	t.Cleanup(server.Close)
	return server, &request
}

// TestBindOptionsFunctionCallingStreamMatchesInvokeWire pins the two faces of
// one function_calling Options sharing one wire contract: the streamed
// request carries the bound schema tool and the forced toolConfig — exactly
// what the invoke face sends — and NO responseJsonSchema (the native
// json_schema shape belongs to the structuredOutput face alone). The stream
// projects the complete functionCall args to one JSON text chunk, so the
// cumulative parser emits the value. 【上游源缺失声明】langchain-google-genai
// is not present in the local Python clone; the assertion follows
// Go-internal consistency (invoke/stream one wire shape) and the
// anthropic/openai streamed-function_calling convention.
func TestBindOptionsFunctionCallingStreamMatchesInvokeWire(t *testing.T) {
	server, requestPtr := newFunctionCallStreamServer(t, "Joke",
		map[string]any{"setup": "Why go?", "punchline": "No NULLs."})

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
	)
	runnable, err := structuredoutput.BindOptions[ChatModel, map[string]any](
		model,
		structuredoutput.Options{
			Name:   "Joke",
			Schema: jokeSchema(),
			Method: structuredoutput.MethodFunctionCalling,
		},
	)
	if err != nil {
		t.Fatalf("BindOptions: %v", err)
	}
	stream, err := runnable.Stream(t.Context(), []messages.Message{messages.Human("joke")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer func() { _ = stream.Close() }()
	outputs, err := drainStructuredStream(t, stream)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(outputs) != 1 {
		t.Fatalf("outputs = %+v, want exactly one projected tool-args value", outputs)
	}
	if outputs[0]["setup"] != "Why go?" || outputs[0]["punchline"] != "No NULLs." {
		t.Fatalf("output = %+v, want the function call's args", outputs[0])
	}

	request := *requestPtr
	if _, has := request["responseJsonSchema"]; has {
		t.Errorf("function_calling must not send responseJsonSchema: %v", request["generationConfig"])
	}
	if _, has := request["tools"]; !has {
		t.Error("function_calling stream must carry the bound schema tool")
	}
	if _, has := request["toolConfig"]; !has {
		t.Error("function_calling stream must carry the forced toolConfig, like the invoke face")
	}
}

// drainStructuredStream collects a structured runnable's streamed values.
func drainStructuredStream(
	t *testing.T,
	stream interface {
		Next(context.Context) (map[string]any, bool, error)
		Close() error
	},
) ([]map[string]any, error) {
	t.Helper()
	var out []map[string]any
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
