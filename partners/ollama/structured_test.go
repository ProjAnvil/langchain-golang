package ollama

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
)

// TestInvokeStructured_JsonSchema mirrors Python's default
// with_structured_output(method="json_schema") (chat_models.py:1448): the
// request carries the JSON schema in the format field, and the model returns
// JSON text conforming to it.
func TestInvokeStructured_JsonSchema(t *testing.T) {
	var gotFormat any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		gotFormat = body["format"]
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model":   "llama3",
			"done":    true,
			"message": map[string]any{"role": "assistant", "content": `{"answer":"ok"}`},
		})
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("llama3"),
	)

	sch := schema.Object(map[string]schema.Schema{"answer": schema.String("answer")}, "answer")
	resp, err := model.InvokeStructured(t.Context(), []messages.Message{messages.Human("hi")}, sch)
	if err != nil {
		t.Fatalf("InvokeStructured: %v", err)
	}

	// format field must carry the JSON schema (a map, not the string "json").
	if _, ok := gotFormat.(map[string]any); !ok {
		t.Fatalf("format should be the JSON schema map, got %#v", gotFormat)
	}

	var parsed map[string]any
	if err := json.Unmarshal([]byte(resp.Content), &parsed); err != nil {
		t.Fatalf("Content not JSON: %v (content=%q)", err, resp.Content)
	}
	if parsed["answer"] != "ok" {
		t.Fatalf("structured content mismatch: %#v", parsed)
	}
}

// The native StructuredCaller path is wrapped by language.InvokeStructured,
// which appends a decode + required-key check to the provider response
// (core/language/structured.go InvokeStructured): a schema-violating or
// malformed-JSON response must surface as an error instead of silently
// succeeding (Python's dict branch only decodes, base.py:3033; the Go
// hardening closes the native-path gap).

// TestInvokeStructured_NativePathSchemaViolation: the model answers with JSON
// missing a key the schema marks required.
func TestInvokeStructured_NativePathSchemaViolation(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"model":"llama3","message":{"role":"assistant","content":"{\"answer\":42}"},"done":true,"done_reason":"stop"}`))
	}))
	defer server.Close()

	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("the answer"),
		"units":  schema.String("answer units"),
	}, "answer", "units")

	model := NewChatModel(modelconfig.WithBaseURL(server.URL))
	_, err := language.InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("hi")},
		sch,
	)
	if err == nil {
		t.Fatal("expected missing-required-key error from the native path")
	}
}

// TestInvokeStructured_NativePathMalformedJSON: the model answers with text
// that is not JSON at all.
func TestInvokeStructured_NativePathMalformedJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"model":"llama3","message":{"role":"assistant","content":"no json here, just prose"},"done":true,"done_reason":"stop"}`))
	}))
	defer server.Close()

	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("the answer"),
	}, "answer")

	model := NewChatModel(modelconfig.WithBaseURL(server.URL))
	_, err := language.InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("hi")},
		sch,
	)
	if err == nil {
		t.Fatal("expected malformed-JSON error from the native path")
	}
}

// TestStreamStructured_EmptySchemaFallsBackToJSONMode covers the defensive
// empty-schema branch of ChatModel.StreamStructured: a direct
// language.StreamStructured caller with no schema gets Ollama JSON mode —
// format="json" on the wire, schema absent (chat_models.py:1726-1728).
func TestStreamStructured_EmptySchemaFallsBackToJSONMode(t *testing.T) {
	var got chatRequest
	server := newStructuredStreamServer(t, &got, []string{`{"free":`, ` "form"}`})
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL))
	stream, err := language.StreamStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("hi")},
		schema.Schema{},
	)
	if err != nil {
		t.Fatalf("stream structured: %v", err)
	}
	defer stream.Close()

	var content string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		content += chunk.Content
	}
	if got.Format != "json" {
		t.Fatalf("empty-schema stream format: got %#v want \"json\"", got.Format)
	}
	if content != `{"free": "form"}` {
		t.Fatalf("accumulated content: got %q", content)
	}
}
