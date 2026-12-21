package anthropic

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

func recordEvent(events *[]string, mu *sync.Mutex, event string) {
	mu.Lock()
	defer mu.Unlock()
	*events = append(*events, event)
}

// messagesBody is a minimal non-streaming Messages API reply.
const ratelimitMessagesBody = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":2,"output_tokens":1}}`

// ratelimitMessagesStreamFrames is a minimal Messages API SSE reply.
var ratelimitMessagesStreamFrames = []string{
	sse("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-test","content":[],"usage":{"input_tokens":2,"output_tokens":0}}}`),
	sse("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`),
	sse("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`),
	sse("content_block_stop", `{"type":"content_block_stop","index":0}`),
	sse("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`),
	sse("message_stop", `{"type":"message_stop"}`),
}

// TestRateLimiterAcquireBeforeInvoke ports the acquire-before-request
// placement of Python _generate_with_cache (chat_models.py:2156-2157): the
// limiter is acquired after the cache check and before the HTTP request.
func TestRateLimiterAcquireBeforeInvoke(t *testing.T) {
	var mu sync.Mutex
	var events []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		recordEvent(&events, &mu, "request:"+r.URL.Path)
		_, _ = fmt.Fprint(w, ratelimitMessagesBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/messages" {
		t.Fatalf("events = %v, want [acquire request:/messages]", events)
	}
}

// TestRateLimiterInvokeWaitsForToken ports test_rate_limit_invoke
// (test_rate_limiting.py:18-41): with a 20 requests/second token bucket that
// starts empty and polls every 100ms, the first invoke waits for the first
// token and the second goes through immediately on the token banked during
// the wait.
func TestRateLimiterInvokeWaitsForToken(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = fmt.Fprint(w, ratelimitMessagesBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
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
		_, _ = fmt.Fprint(w, ratelimitMessagesBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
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
		_, _ = fmt.Fprint(w, ratelimitMessagesBody)
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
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
		recordEvent(&events, &mu, "request:"+r.URL.Path)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range ratelimitMessagesStreamFrames {
			_, _ = fmt.Fprint(w, frame)
		}
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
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
	if len(events) != 2 || events[0] != "acquire" || events[1] != "request:/messages" {
		t.Fatalf("events = %v, want [acquire request:/messages] before first chunk", events)
	}
}

// TestRateLimiterStreamWaitsForToken ports test_rate_limit_stream
// (test_rate_limiting.py:112-144): a stream call waits for the token before
// the request opens, and the second call rides the banked token.
func TestRateLimiterStreamWaitsForToken(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range ratelimitMessagesStreamFrames {
			_, _ = fmt.Fprint(w, frame)
		}
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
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
