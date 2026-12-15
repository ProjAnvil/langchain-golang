package openai

// Tests for the require_finish_signal default in ChatOpenAI. Port of
// libs/partners/openai/tests/unit_tests/chat_models/test_finish_signal.py
// (langchain-openai, #42351): the check defaults on only for OpenAI's own API
// — no custom base URL or HTTP client — and off for Azure.

import (
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// truth table for test_default_is_on_only_for_openai_api: explicit
// require_finish_signal wins; the default resolves through usesOpenAIAPI.
func TestRequireFinishSignalDefaultIsOnOnlyForOpenAIAPI(t *testing.T) {
	tests := []struct {
		name  string
		build func() ChatModel
		want  bool
	}{
		{
			name:  "default base URL and client",
			build: func() ChatModel { return NewChatModel(modelconfig.WithModel("gpt-5.4")) },
			want:  true,
		},
		{
			name: "custom base URL",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("gpt-5.4"),
					modelconfig.WithBaseURL("http://localhost:8000/v1"),
				)
			},
			want: false,
		},
		{
			name: "custom HTTP client",
			build: func() ChatModel {
				// Python's openai_proxy clause (test case
				// {"openai_proxy": ...}) has no Go counterpart — the port has
				// no proxy field; a custom client covers the same
				// not-own-API shape.
				return NewChatModel(
					modelconfig.WithModel("gpt-5.4"),
					modelconfig.WithHTTPClient(&http.Client{}),
				)
			},
			want: false,
		},
		{
			name: "explicit false",
			build: func() ChatModel {
				return NewChatModel(modelconfig.WithModel("gpt-5.4")).WithRequireFinishSignal(false)
			},
			want: false,
		},
		{
			name: "explicit true with custom base URL",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("gpt-5.4"),
					modelconfig.WithBaseURL("http://localhost:8000/v1"),
				).WithRequireFinishSignal(true)
			},
			want: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.build().RequiresFinishSignal(); got != tt.want {
				t.Fatalf("RequiresFinishSignal() = %v, want %v", got, tt.want)
			}
		})
	}
}

// Python's test_default_is_off_with_base_url_env has no Go counterpart: the
// Go adapter does not read OPENAI_BASE_URL / OPENAI_API_BASE from the
// environment (base URL is config-only), so an env-set URL cannot exist.

func TestRequireFinishSignalDefaultIsOffForAzure(t *testing.T) {
	// Python test_default_is_off_for_azure: AzureChatOpenAI always sets
	// openai_api_base, so the own-API default resolves false.
	model := NewAzureChatModel(
		"https://example.openai.azure.com",
		"gpt-5.4",
		"2024-10-21",
		"test-key",
		modelconfig.WithAPIKey("test-key"),
	)
	if model.RequiresFinishSignal() {
		t.Fatal("Azure must default the finish-signal check off")
	}
	// An explicit pin still wins through the Azure wrapper.
	if !model.WithRequireFinishSignal(true).RequiresFinishSignal() {
		t.Fatal("explicit true must win on Azure")
	}
}

// fixtureTransport routes requests for the SDK-default base URL to the test
// server, keeping the model's own-API resolution intact. It stands in for
// Python's `with patch.object(llm, "client", mock)` harness
// (test_finish_signal.py:_stream_chat), which patches the client onto a
// model whose constructor state still says own-API.
type fixtureTransport struct {
	target *url.URL
	base   http.RoundTripper
}

func (t fixtureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	rewritten := req.Clone(req.Context())
	rewritten.URL.Scheme = t.target.Scheme
	rewritten.URL.Host = t.target.Host
	return t.base.RoundTrip(rewritten)
}

// withOwnAPIFixtureServer points http.DefaultClient — the client used when
// none is configured, and the condition own-API keys on — at the fixture
// server for the duration of the test. Tests in this package run
// sequentially, so the swap is safe with the deferred restore.
func withOwnAPIFixtureServer(t *testing.T, server *httptest.Server) {
	t.Helper()
	previous := http.DefaultClient
	http.DefaultClient = &http.Client{Transport: fixtureTransport{
		target: mustParseURL(t, server.URL),
		base:   server.Client().Transport,
	}}
	t.Cleanup(func() { http.DefaultClient = previous })
}

func mustParseURL(t *testing.T, raw string) *url.URL {
	t.Helper()
	parsed, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse %q: %v", raw, err)
	}
	return parsed
}

// chatCompletionsSSE renders one Chat Completions SSE data frame.
func chatCompletionsSSE(content string, finishReason string) string {
	return "data: " + fmt.Sprintf(
		`{"id":"chatcmpl-test","object":"chat.completion.chunk","created":0,"model":"gpt-5.4",`+
			`"choices":[{"index":0,"delta":{"role":"assistant","content":%q},"logprobs":null,`+
			`"finish_reason":%q}],"usage":null}`,
		content, finishReason,
	) + "\n\n"
}

// TestChatCompletionsStreamWithoutFinishReasonRaises ports
// test_chat_completions_stream_without_finish_reason_raises: the truncated
// stream raises after the delivered chunks and the error keeps the partial
// text ("Hello").
func TestChatCompletionsStreamWithoutFinishReasonRaises(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, chatCompletionsSSE("Hel", ""))
		_, _ = fmt.Fprint(w, chatCompletionsSSE("lo", ""))
		// The body ends without [DONE] and without a finish_reason chunk.
	}))
	defer server.Close()
	withOwnAPIFixtureServer(t, server)

	model := NewChatModel(modelconfig.WithModel("gpt-5.4")).WithChatCompletions()
	if !model.RequiresFinishSignal() {
		t.Fatal("own-API default must be on")
	}
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}

	var text string
	var streamErr error
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			streamErr = err
			break
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if streamErr == nil {
		t.Fatal("expected IncompleteStreamError, got nil")
	}
	var incomplete *lcerrors.IncompleteStreamError
	if !errors.As(streamErr, &incomplete) {
		t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", streamErr)
	}
	if !strings.Contains(streamErr.Error(), "ChatOpenAI stream ended without a finish signal") {
		t.Fatalf("error text: %q", streamErr.Error())
	}
	if text != "Hello" {
		t.Fatalf("consumed text before the error = %q, want Hello", text)
	}
	if incomplete.RawMessage == nil || incomplete.RawMessage.Content != "Hello" {
		t.Fatalf("RawMessage = %+v, want partial content Hello", incomplete.RawMessage)
	}
}

// TestChatCompletionsStreamWithFinishReasonPasses ports
// test_chat_completions_stream_with_finish_reason_passes.
func TestChatCompletionsStreamWithFinishReasonPasses(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, chatCompletionsSSE("Hel", ""))
		_, _ = fmt.Fprint(w, chatCompletionsSSE("lo", ""))
		_, _ = fmt.Fprint(w, chatCompletionsSSE("", "stop"))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()
	withOwnAPIFixtureServer(t, server)

	model := NewChatModel(modelconfig.WithModel("gpt-5.4")).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}

	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// TestCustomBaseURLStreamWithoutFinishReasonPasses ports
// test_custom_base_url_stream_without_finish_reason_passes: an
// OpenAI-compatible server behind a custom base_url keeps the check off.
func TestCustomBaseURLStreamWithoutFinishReasonPasses(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, chatCompletionsSSE("Hel", ""))
		_, _ = fmt.Fprint(w, chatCompletionsSSE("lo", ""))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-5.4"),
	).WithChatCompletions()
	if model.RequiresFinishSignal() {
		t.Fatal("custom base URL must default the check off")
	}
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}

	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("truncated stream must pass: %v", err)
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// responsesSSE renders one named Responses API SSE frame.
func responsesSSE(event string, data string) string {
	return "event: " + event + "\ndata: " + data + "\n\n"
}

// TestResponsesStreamWithoutCompletedEventRaises ports
// test_responses_stream_without_completed_event_raises: a Responses stream
// that stops before response.completed has no finish fields and raises.
func TestResponsesStreamWithoutCompletedEventRaises(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, responsesSSE("response.created",
			`{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.4","output":[],"usage":{}}}`))
		_, _ = fmt.Fprint(w, responsesSSE("response.output_text.delta",
			`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Hel"}`))
		_, _ = fmt.Fprint(w, responsesSSE("response.output_text.delta",
			`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"lo"}`))
		// The body ends without response.completed.
	}))
	defer server.Close()
	withOwnAPIFixtureServer(t, server)

	model := NewChatModel(modelconfig.WithModel("gpt-5.4"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}

	var streamErr error
	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			streamErr = err
			break
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if streamErr == nil {
		t.Fatal("expected IncompleteStreamError, got nil")
	}
	var incomplete *lcerrors.IncompleteStreamError
	if !errors.As(streamErr, &incomplete) {
		t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", streamErr)
	}
	if incomplete.RawMessage == nil || incomplete.RawMessage.Content != "Hello" {
		t.Fatalf("RawMessage = %+v, want partial content Hello", incomplete.RawMessage)
	}
}

// TestResponsesStreamWithCompletedEventPasses ports
// test_responses_stream_with_completed_event_passes.
func TestResponsesStreamWithCompletedEventPasses(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, responsesSSE("response.created",
			`{"type":"response.created","response":{"id":"resp_1","model":"gpt-5.4","output":[],"usage":{}}}`))
		_, _ = fmt.Fprint(w, responsesSSE("response.output_text.delta",
			`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Hel"}`))
		_, _ = fmt.Fprint(w, responsesSSE("response.output_text.delta",
			`{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"lo"}`))
		_, _ = fmt.Fprint(w, responsesSSE("response.completed",
			`{"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.4",`+
				`"status":"completed","output":[{"type":"message","role":"assistant",`+
				`"content":[{"type":"output_text","text":"Hello"}]}],"usage":{}}}`))
	}))
	defer server.Close()
	withOwnAPIFixtureServer(t, server)

	model := NewChatModel(modelconfig.WithModel("gpt-5.4"))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}

	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}
