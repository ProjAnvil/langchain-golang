package anthropic

// Tests for the require_finish_signal default in ChatAnthropic. Port of
// libs/partners/anthropic/tests/unit_tests/test_finish_signal.py
// (langchain-anthropic, #42365): the check defaults on only for Anthropic's
// own API and off for custom base URLs and clients. Go has no separate async
// surface, so Python's astream/ainvoke parametrizations collapse into the
// sync cases, and the LangSmith-gateway/env tests have no Go counterpart
// (the port has no gateway concept and does not read ANTHROPIC_API_URL /
// ANTHROPIC_BASE_URL from the environment).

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

// finishSignalSSE renders one Messages API SSE frame (test_finish_signal.py's
// _sse helper).
func finishSignalSSE(data string) string {
	return "event: " + dataEventType(data) + "\ndata: " + data + "\n\n"
}

// dataEventType extracts the frame's type field for the event: line.
func dataEventType(data string) string {
	const key = `"type":"`
	start := strings.Index(data, key)
	if start < 0 {
		return ""
	}
	start += len(key)
	if end := strings.Index(data[start:], `"`); end >= 0 {
		return data[start : start+end]
	}
	return ""
}

// The fixture bodies mirror test_finish_signal.py: a message that streams
// "Hello", closed at different points before message_delta.
const finishSignalMessageStart = `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}`

var (
	finishSignalBody = []string{
		finishSignalSSE(finishSignalMessageStart),
		finishSignalSSE(`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
		finishSignalSSE(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}`),
		finishSignalSSE(`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}`),
	}
	finishSignalTextStop = finishSignalSSE(`{"type":"content_block_stop","index":0}`)

	messageDeltaFor = func(stopReason string) string {
		return finishSignalSSE(fmt.Sprintf(
			`{"type":"message_delta","delta":{"stop_reason":%q,"stop_sequence":null},"usage":{"output_tokens":2}}`,
			stopReason))
	}
	finishSignalMessageStop = finishSignalSSE(`{"type":"message_stop"}`)

	// truncatedBodies mirrors _TRUNCATED: each stream closes cleanly at a
	// different point before message_delta.
	truncatedBodies = map[string][]string{
		"mid_text_block":   finishSignalBody,
		"after_text_block": append(append([]string{}, finishSignalBody...), finishSignalTextStop),
	}
)

// finishSignalServer serves pre-rendered SSE frames.
func finishSignalServer(frames []string) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range frames {
			_, _ = fmt.Fprint(w, frame)
		}
	}))
}

// withOwnAPIFixtureServer points http.DefaultClient — the client used when
// none is configured, and the condition own-API keys on — at the fixture
// server while keeping the model's resolution on Anthropic's own API. It
// stands in for Python's httpx.MockTransport harness (_model), which passes
// http_client (an SDK-managed transport that keeps self.client None, so
// own-API holds). Tests in this package run sequentially; the swap is
// restored via t.Cleanup.
func withOwnAPIFixtureServer(t *testing.T, server *httptest.Server) {
	t.Helper()
	parsed, err := url.Parse(server.URL)
	if err != nil {
		t.Fatalf("parse %q: %v", server.URL, err)
	}
	previous := http.DefaultClient
	http.DefaultClient = &http.Client{Transport: &finishSignalTransport{target: parsed, base: server.Client().Transport}}
	t.Cleanup(func() { http.DefaultClient = previous })
}

type finishSignalTransport struct {
	target *url.URL
	base   http.RoundTripper
}

func (t *finishSignalTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	rewritten := req.Clone(req.Context())
	rewritten.URL.Scheme = t.target.Scheme
	rewritten.URL.Host = t.target.Host
	return t.base.RoundTrip(rewritten)
}

// drainFinishSignalStream consumes the stream, returning the concatenated
// text and the terminal error (nil when the stream ended cleanly).
func drainFinishSignalStream(t *testing.T, model ChatModel) (string, error) {
	t.Helper()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer func() { _ = stream.Close() }()
	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			return text, err
		}
		if !ok {
			return text, nil
		}
		text += chunk.Content
	}
}

// TestTruncatedStreamRaises ports test_truncated_stream_raises: a stream
// whose body ends without a message_delta stop_reason raises
// IncompleteStreamError, with the partial reply kept on the error.
func TestTruncatedStreamRaises(t *testing.T) {
	for name, frames := range truncatedBodies {
		t.Run(name, func(t *testing.T) {
			server := finishSignalServer(frames)
			defer server.Close()
			withOwnAPIFixtureServer(t, server)

			model := NewChatModel(modelconfig.WithModel("claude-sonnet-4-5"))
			if !model.RequiresFinishSignal() {
				t.Fatal("own-API default must be on")
			}
			text, err := drainFinishSignalStream(t, model)
			if err == nil {
				t.Fatal("expected IncompleteStreamError, got nil")
			}
			var incomplete *lcerrors.IncompleteStreamError
			if !errors.As(err, &incomplete) {
				t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", err)
			}
			if !strings.Contains(err.Error(), "ChatAnthropic stream ended without a finish signal") {
				t.Fatalf("error text: %q", err.Error())
			}
			if text != "Hello" {
				t.Fatalf("consumed text before the error = %q, want Hello", text)
			}
			if incomplete.RawMessage == nil || incomplete.RawMessage.Content != "Hello" {
				t.Fatalf("RawMessage = %+v, want partial content Hello", incomplete.RawMessage)
			}
		})
	}
}

// TestCompleteStreamPasses ports test_complete_stream_passes.
func TestCompleteStreamPasses(t *testing.T) {
	server := finishSignalServer([]string{
		finishSignalBody[0], finishSignalBody[1], finishSignalBody[2], finishSignalBody[3],
		finishSignalTextStop,
		messageDeltaFor("end_turn"),
		finishSignalMessageStop,
	})
	defer server.Close()
	withOwnAPIFixtureServer(t, server)

	model := NewChatModel(modelconfig.WithModel("claude-sonnet-4-5"))
	text, err := drainFinishSignalStream(t, model)
	if err != nil {
		t.Fatalf("complete stream must pass: %v", err)
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// TestFinishedStreamVariantsPasses ports test_finished_stream_passes:
//   - a lost message_stop AFTER message_delta loses nothing (message_delta is
//     the finish signal);
//   - stream_usage=false drops usage, not the stop reason;
//   - a paused turn still ends with a stop reason (pause_turn →
//     finish_state=suspended counts as a signal).
func TestFinishedStreamVariantsPasses(t *testing.T) {
	tests := []struct {
		name   string
		frames []string
	}{
		{
			name: "no_message_stop",
			frames: []string{
				finishSignalBody[0], finishSignalBody[1], finishSignalBody[2], finishSignalBody[3],
				finishSignalTextStop,
				messageDeltaFor("end_turn"),
			},
		},
		{
			name: "stream_usage_off",
			frames: []string{
				finishSignalBody[0], finishSignalBody[1], finishSignalBody[2], finishSignalBody[3],
				finishSignalTextStop,
				messageDeltaFor("end_turn"),
				finishSignalMessageStop,
			},
		},
		{
			name: "pause_turn",
			frames: []string{
				finishSignalBody[0], finishSignalBody[1], finishSignalBody[2], finishSignalBody[3],
				finishSignalTextStop,
				messageDeltaFor("pause_turn"),
				finishSignalMessageStop,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := finishSignalServer(tt.frames)
			defer server.Close()
			withOwnAPIFixtureServer(t, server)

			model := NewChatModel(modelconfig.WithModel("claude-sonnet-4-5"), WithStreamUsage(false))
			text, err := drainFinishSignalStream(t, model)
			if err != nil {
				t.Fatalf("%s must pass: %v", tt.name, err)
			}
			if text != "Hello" {
				t.Fatalf("%s: text = %q, want Hello", tt.name, text)
			}
		})
	}
}

// TestOptOutReturnsPartialReply ports test_opt_out_returns_partial_reply.
func TestOptOutReturnsPartialReply(t *testing.T) {
	server := finishSignalServer(truncatedBodies["mid_text_block"])
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("claude-sonnet-4-5"),
		WithRequireFinishSignal(false),
	)
	text, err := drainFinishSignalStream(t, model)
	if err != nil {
		t.Fatalf("explicit false must return the partial reply, got %v", err)
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// TestCustomBaseURLReturnsPartialReply ports
// test_custom_base_url_returns_partial_reply.
func TestCustomBaseURLReturnsPartialReply(t *testing.T) {
	server := finishSignalServer(truncatedBodies["mid_text_block"])
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("claude-sonnet-4-5"),
	)
	if model.RequiresFinishSignal() {
		t.Fatal("custom base URL must default the check off")
	}
	text, err := drainFinishSignalStream(t, model)
	if err != nil {
		t.Fatalf("custom base URL must return the partial reply, got %v", err)
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// TestRequireFinishSignalDefaultIsOnOnlyForAnthropicAPI ports
// test_default_is_on_only_for_anthropic_api: an explicit require_finish_signal
// wins; the default resolves through usesAnthropicAPI.
func TestRequireFinishSignalDefaultIsOnOnlyForAnthropicAPI(t *testing.T) {
	tests := []struct {
		name  string
		build func() ChatModel
		want  bool
	}{
		{
			name:  "default base URL",
			build: func() ChatModel { return NewChatModel(modelconfig.WithModel("claude-sonnet-4-5")) },
			want:  true,
		},
		{
			name: "bare API origin with trailing slash",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("claude-sonnet-4-5"),
					modelconfig.WithBaseURL("https://api.anthropic.com/"),
				)
			},
			want: true,
		},
		{
			name: "default URL with /v1 suffix",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("claude-sonnet-4-5"),
					modelconfig.WithBaseURL("https://api.anthropic.com/v1"),
				)
			},
			want: true,
		},
		{
			name: "custom base URL",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("claude-sonnet-4-5"),
					modelconfig.WithBaseURL("http://localhost:8000"),
				)
			},
			want: false,
		},
		{
			name: "explicit false",
			build: func() ChatModel {
				return NewChatModel(modelconfig.WithModel("claude-sonnet-4-5"), WithRequireFinishSignal(false))
			},
			want: false,
		},
		{
			name: "explicit true with custom base URL",
			build: func() ChatModel {
				return NewChatModel(
					modelconfig.WithModel("claude-sonnet-4-5"),
					modelconfig.WithBaseURL("http://localhost:8000"),
					WithRequireFinishSignal(true),
				)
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

// TestRequireFinishSignalDefaultIsOffWithCustomHTTPClient ports
// test_default_is_off_with_custom_sdk_client (the client/async_client cases;
// Go's single config.HTTPClient knob is the custom-client surface, mirroring
// Python's rule that a prebuilt SDK client bypasses the default base_url).
func TestRequireFinishSignalDefaultIsOffWithCustomHTTPClient(t *testing.T) {
	model := NewChatModel(
		modelconfig.WithModel("claude-sonnet-4-5"),
		modelconfig.WithHTTPClient(&http.Client{}),
	)
	if model.RequiresFinishSignal() {
		t.Fatal("custom HTTP client must default the check off")
	}
}

// Python's test_default_is_off_with_base_url_env, test_default_is_off_for_
// subclass_with_own_client, test_default_is_on_through_langsmith_gateway and
// test_default_is_on_with_gateway_env have no Go counterparts: the adapter
// does not read ANTHROPIC_API_URL / ANTHROPIC_BASE_URL from the environment,
// has no client-owning subclass hooks, and the port has no LangSmith gateway
// concept.
