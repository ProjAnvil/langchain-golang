package openai

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/ratelimiters"
)

// eventLimiter is a test limiter that records every acquire attempt into a
// shared event log and admits immediately, so tests can pin the
// acquire-before-request ordering deterministically (Python's
// rate_limiter.acquire(blocking=True) call sites, chat_models.py:918-919 and
// 2153-2157).
type eventLimiter struct {
	mu     sync.Mutex
	events *[]string
}

func (l *eventLimiter) Acquire(_ context.Context, _ bool) (bool, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	*l.events = append(*l.events, "acquire")
	return true, nil
}

func record(events *[]string, mu *sync.Mutex, event string) {
	mu.Lock()
	defer mu.Unlock()
	*events = append(*events, event)
}

// responsesBody is a minimal non-streaming Responses API reply.
const ratelimitResponsesBody = `{"id":"resp_1","model":"gpt-test","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}`

// ratelimitResponsesStreamBody is a minimal Responses API SSE reply.
const ratelimitResponsesStreamBody = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" +
	"data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-test\",\"output\":[],\"usage\":{}}}\n\n"

// TestRateLimiterAcquireBeforeInvoke ports the acquire-before-request
// placement of Python _generate_with_cache (chat_models.py:2156-2157): the
// limiter is acquired after the cache check and before the HTTP request.
func TestRateLimiterAcquireBeforeInvoke(t *testing.T) {
	var mu sync.Mutex
	var events []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		record(&events, &mu, "request:"+r.URL.Path)
		_, _ = w.Write([]byte(ratelimitResponsesBody))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/responses" {
		t.Fatalf("events = %v, want [acquire request:/responses]", events)
	}
}

// TestChatCompletionsRateLimiterAcquireBeforeInvoke pins the same acquire
// placement on the Chat Completions API (the shared Invoke path covers both
// APIs, mirroring Python where the limiter lives on BaseChatModel.invoke).
func TestChatCompletionsRateLimiterAcquireBeforeInvoke(t *testing.T) {
	var mu sync.Mutex
	var events []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		record(&events, &mu, "request:"+r.URL.Path)
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","model":"gpt-test","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	).WithChatCompletions()
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/chat/completions" {
		t.Fatalf("events = %v, want [acquire request:/chat/completions]", events)
	}
}

// TestRateLimiterInvokeWaitsForToken ports test_rate_limit_invoke
// (test_rate_limiting.py:18-41): with a 20 requests/second token bucket that
// starts empty and polls every 100ms, the first invoke waits for the first
// token and the second goes through immediately on the token banked during
// the wait.
func TestRateLimiterInvokeWaitsForToken(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(ratelimitResponsesBody))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		// At 20 requests per second a token refreshes every 50ms.
		modelconfig.WithRateLimiter(ratelimiters.NewInMemory(20, 100*time.Millisecond, 10)),
	)

	tic := time.Now()
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	first := time.Since(tic)
	// Larger than the poll interval: the bucket starts with 0 tokens.
	if first < 95*time.Millisecond {
		t.Fatalf("first invoke returned in %v, want >= ~100ms token wait", first)
	}
	if first > 5*time.Second {
		t.Fatalf("first invoke took %v, unreasonably long", first)
	}

	tic = time.Now()
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	second := time.Since(tic)
	// The wait banked one extra token, so the second acquire proceeds at once.
	if second >= 95*time.Millisecond {
		t.Fatalf("second invoke returned in %v, want < ~100ms (banked token)", second)
	}
}

// TestRateLimiterSerializesConcurrentInvokes ports the batch semantics of
// test_rate_limit_batch (test_rate_limiting.py:78-92): concurrent calls drain
// the same bucket, so N requests serialize behind the token supply.
func TestRateLimiterSerializesConcurrentInvokes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(ratelimitResponsesBody))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(ratelimiters.NewInMemory(20, 100*time.Millisecond, 10)),
	)

	tic := time.Now()
	var wg sync.WaitGroup
	errs := make([]error, 2)
	for i := range errs {
		wg.Add(1)
		go func(slot int) {
			defer wg.Done()
			_, errs[slot] = model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
		}(i)
	}
	wg.Wait()
	elapsed := time.Since(tic)
	for i, err := range errs {
		if err != nil {
			t.Fatalf("invoke %d: %v", i, err)
		}
	}
	// Both requests share an empty bucket: the second token only refreshes
	// after the poll window.
	if elapsed < 95*time.Millisecond {
		t.Fatalf("2 concurrent invokes finished in %v, want serialized token waits", elapsed)
	}
}

// TestRateLimiterInvokeAbortsOnCtxCancel adapts Python's blocking acquire to
// Go semantics: a cancelled context aborts the token wait instead of blocking
// forever (Python's acquire has no interruption path; the port maps ctx
// cancellation to an error). The request must never reach the provider.
func TestRateLimiterInvokeAbortsOnCtxCancel(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		_, _ = w.Write([]byte(ratelimitResponsesBody))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		// A slow bucket that never admits within the test's lifetime.
		modelconfig.WithRateLimiter(ratelimiters.NewInMemory(1, 50*time.Millisecond, 1)),
	)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	tic := time.Now()
	_, err := model.Invoke(ctx, []messages.Message{messages.Human("hi")})
	elapsed := time.Since(tic)
	if err == nil {
		t.Fatal("expected acquire error on cancelled context")
	}
	if !errors.Is(err, context.Canceled) || !strings.Contains(err.Error(), "rate limiter acquire") {
		t.Fatalf("error = %v, want wrapped context.Canceled from the acquire", err)
	}
	if elapsed > time.Second {
		t.Fatalf("cancelled acquire took %v, want prompt abort", elapsed)
	}
	if got := calls.Load(); got != 0 {
		t.Fatalf("server calls = %d, want 0 (request must not fire)", got)
	}
}

// TestRateLimiterAcquireBeforeStreamOpen pins the stream placement (Python
// stream(), chat_models.py:918-919): the limiter is acquired right after
// chat_model_start, before the stream request is opened.
func TestRateLimiterAcquireBeforeStreamOpen(t *testing.T) {
	var mu sync.Mutex
	var events []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		record(&events, &mu, "request:"+r.URL.Path)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ratelimitResponsesStreamBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/responses" {
		t.Fatalf("events = %v, want [acquire request:/responses] before first chunk", events)
	}
}

// TestChatCompletionsRateLimiterAcquireBeforeStreamOpen pins the same stream
// placement on the Chat Completions API.
func TestChatCompletionsRateLimiterAcquireBeforeStreamOpen(t *testing.T) {
	var mu sync.Mutex
	var events []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		record(&events, &mu, "request:"+r.URL.Path)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"+
				"data: [DONE]\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/chat/completions" {
		t.Fatalf("events = %v, want [acquire request:/chat/completions] before first chunk", events)
	}
}

// TestRateLimiterStreamWaitsForToken ports test_rate_limit_stream
// (test_rate_limiting.py:112-144): a stream call waits for the token before
// the request opens, and the second call rides the banked token.
func TestRateLimiterStreamWaitsForToken(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, ratelimitResponsesStreamBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithRateLimiter(ratelimiters.NewInMemory(20, 100*time.Millisecond, 10)),
	)

	runStream := func() error {
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			return err
		}
		defer stream.Close()
		for {
			_, ok, err := stream.Next(t.Context())
			if err != nil {
				return err
			}
			if !ok {
				return nil
			}
		}
	}

	tic := time.Now()
	if err := runStream(); err != nil {
		t.Fatalf("first stream: %v", err)
	}
	first := time.Since(tic)
	if first < 95*time.Millisecond {
		t.Fatalf("first stream opened in %v, want >= ~100ms token wait", first)
	}

	tic = time.Now()
	if err := runStream(); err != nil {
		t.Fatalf("second stream: %v", err)
	}
	second := time.Since(tic)
	if second >= 95*time.Millisecond {
		t.Fatalf("second stream took %v, want < ~100ms (banked token)", second)
	}
}
