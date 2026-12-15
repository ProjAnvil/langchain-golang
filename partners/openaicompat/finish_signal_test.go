package openaicompat

// Tests for the require_finish_signal default in the fireworks provider.
// Port of libs/partners/fireworks/tests/unit_tests/test_finish_signal.py
// (langchain-fireworks, commit 044f21ae56 / #42352): ChatFireworks'
// _requires_finish_signal returns `self.require_finish_signal is not False` —
// the check is ON by default, custom base URL included, and only an explicit
// false opts out. The Go factory pins WithRequireFinishSignal(true) on the
// built model (partners/openai's own-API default would resolve OFF behind
// fireworks' custom base URL); the opt-out is a later
// WithRequireFinishSignal(false) on the returned model, which overwrites the
// pin (last write wins — the ordering the factory documents).

import (
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langchain/chatmodels"
	openaipartner "github.com/projanvil/langchain-golang/partners/openai"
)

// fireworksSSE renders one Chat Completions SSE data frame shaped like
// Python's _chunk fixture (model accounts/fireworks/models/kimi-k3p1-pro).
func fireworksSSE(content string, finishReason string) string {
	return "data: " + fmt.Sprintf(
		`{"id":"chatcmpl-test","object":"chat.completion.chunk","created":0,`+
			`"model":"accounts/fireworks/models/kimi-k3p1-pro",`+
			`"choices":[{"index":0,"delta":{"role":"assistant","content":%q},`+
			`"finish_reason":%q}],"usage":null}`,
		content, finishReason,
	) + "\n\n"
}

// resolveFireworks resolves the registry model against baseURLEnvValue
// ("" keeps the SDK default base) and returns it as both the generic chat
// model and the concrete partners/openai ChatModel.
func resolveFireworks(t *testing.T, baseURLEnvValue string) (language.ChatModel, openaipartner.ChatModel) {
	t.Helper()
	t.Setenv("FIREWORKS_API_KEY", "fw-test-key")
	t.Setenv("FIREWORKS_API_BASE", baseURLEnvValue)
	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{
		Provider: "fireworks",
		Model:    "accounts/fireworks/models/kimi-k3p1-pro",
	})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	concrete, ok := model.(openaipartner.ChatModel)
	if !ok {
		t.Fatalf("Resolve returned %T, want openai.ChatModel", model)
	}
	return model, concrete
}

// TestFireworksFinishSignalDefaultIsOn ports test_default_is_on (the
// parametrize cases ({} , True) and ({"base_url": ...}, True)): the check is
// on for the default base URL AND a custom one — the divergence from
// partners/openai's own-API default, which resolves off behind a custom URL.
func TestFireworksFinishSignalDefaultIsOn(t *testing.T) {
	t.Run("default base URL", func(t *testing.T) {
		model, _ := resolveFireworks(t, "")
		checker, ok := model.(language.FinishSignalChecker)
		if !ok {
			t.Fatalf("model %T lacks language.FinishSignalChecker", model)
		}
		if !checker.RequiresFinishSignal() {
			t.Fatal("fireworks default must require a finish signal")
		}
	})

	t.Run("custom base URL", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {}))
		defer server.Close()
		model, _ := resolveFireworks(t, server.URL)
		checker, ok := model.(language.FinishSignalChecker)
		if !ok {
			t.Fatalf("model %T lacks language.FinishSignalChecker", model)
		}
		if !checker.RequiresFinishSignal() {
			t.Fatal("fireworks must require a finish signal even with a custom base URL")
		}
	})
}

// TestFireworksFinishSignalExplicitFalseOptsOut ports test_default_is_on's
// ({"require_finish_signal": False}, False) case. Python sees the
// constructor arg inside the class; the Go factory only receives (model,
// opts map), so the documented opt-out is calling
// WithRequireFinishSignal(false) on the returned model — the option
// overwrites the factory's pin (last write wins).
func TestFireworksFinishSignalExplicitFalseOptsOut(t *testing.T) {
	_, concrete := resolveFireworks(t, "")
	if !concrete.RequiresFinishSignal() {
		t.Fatal("precondition: factory pin must resolve on")
	}
	if concrete.WithRequireFinishSignal(false).RequiresFinishSignal() {
		t.Fatal("explicit WithRequireFinishSignal(false) must overwrite the factory pin")
	}
	// An explicit true stays a no-op-level re-pin.
	if !concrete.WithRequireFinishSignal(true).RequiresFinishSignal() {
		t.Fatal("explicit true must keep the check on")
	}
}

// drainFireworksStream consumes the whole stream, returning the concatenated
// text and the terminal error (nil when the stream ended cleanly).
func drainFireworksStream(t *testing.T, model language.ChatModel, input []messages.Message) (string, error) {
	t.Helper()
	stream, err := model.Stream(t.Context(), input)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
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

// TestFireworksStreamWithoutFinishReasonRaises ports
// test_stream_without_finish_reason_raises: the truncated stream raises
// IncompleteStreamError after the delivered chunks and the error keeps the
// partial text ("Hello").
func TestFireworksStreamWithoutFinishReasonRaises(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, fireworksSSE("Hel", ""))
		_, _ = fmt.Fprint(w, fireworksSSE("lo", ""))
		// The body ends without [DONE] and without a finish_reason chunk.
	}))
	defer server.Close()

	model, _ := resolveFireworks(t, server.URL)
	text, streamErr := drainFireworksStream(t, model, []messages.Message{messages.Human("hi")})
	if streamErr == nil {
		t.Fatal("expected IncompleteStreamError, got nil")
	}
	var incomplete *lcerrors.IncompleteStreamError
	if !errors.As(streamErr, &incomplete) {
		t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", streamErr)
	}
	if text != "Hello" {
		t.Fatalf("consumed text before the error = %q, want Hello", text)
	}
	if incomplete.RawMessage == nil || incomplete.RawMessage.Content != "Hello" {
		t.Fatalf("RawMessage = %+v, want partial content Hello", incomplete.RawMessage)
	}
	if !strings.Contains(streamErr.Error(), "stream ended without a finish signal") {
		t.Fatalf("error text: %q", streamErr.Error())
	}
}

// TestFireworksStreamWithFinishReasonPasses ports
// test_stream_with_finish_reason_passes: a stream ending on a
// finish_reason-bearing chunk completes with the full text.
func TestFireworksStreamWithFinishReasonPasses(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, fireworksSSE("Hel", ""))
		_, _ = fmt.Fprint(w, fireworksSSE("lo", ""))
		_, _ = fmt.Fprint(w, fireworksSSE("", "stop"))
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	model, _ := resolveFireworks(t, server.URL)
	text, streamErr := drainFireworksStream(t, model, []messages.Message{messages.Human("hi")})
	if streamErr != nil {
		t.Fatalf("finished stream must pass: %v", streamErr)
	}
	if text != "Hello" {
		t.Fatalf("text = %q, want Hello", text)
	}
}

// TestFireworksOptOutReturnsPartialStream ports test_opt_out_returns_partial_stream:
// the explicit opt-out returns the truncated reply as a complete stream.
func TestFireworksOptOutReturnsPartialStream(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, fireworksSSE("Hel", ""))
		_, _ = fmt.Fprint(w, fireworksSSE("lo", ""))
	}))
	defer server.Close()

	_, concrete := resolveFireworks(t, server.URL)
	if !concrete.RequiresFinishSignal() {
		t.Fatal("precondition: the factory pin must keep the check on behind a custom base URL")
	}
	optedOut := concrete.WithRequireFinishSignal(false)
	if optedOut.RequiresFinishSignal() {
		t.Fatal("opt-out must turn the check off")
	}
	stream, err := optedOut.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("truncated stream must pass after opt-out: %v", err)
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
