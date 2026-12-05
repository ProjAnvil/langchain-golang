package openai

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/projanvil/langchain-golang/core/lcerrors"
)

// defaultStreamChunkTimeout mirrors Python's 120s fallback
// (chat_models/base.py:921).
const defaultStreamChunkTimeout = 120 * time.Second

// streamChunkTimeoutEnvVar overrides the default per-chunk stream timeout
// (seconds, float).
const streamChunkTimeoutEnvVar = "LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S"

// StreamChunkTimeoutError is returned when no streaming chunk arrives within
// the configured stream_chunk_timeout, mirroring Python's
// langchain_openai.chat_models._client_utils.StreamChunkTimeoutError. It
// matches context.DeadlineExceeded / os.ErrDeadlineExceeded via errors.Is and
// satisfies the Timeout() bool convention (net.Error style), so existing
// timeout handlers keep catching it — the Go analog of Python subclassing
// TimeoutError. The structured fields mirror the WARNING log's attributes so
// diagnostic code doesn't need to parse the message.
type StreamChunkTimeoutError struct {
	TimeoutS       float64 // seconds (Python: timeout_s)
	Model          string
	ChunksReceived int
}

// Error returns the self-describing message naming the knob and the env var.
func (e *StreamChunkTimeoutError) Error() string {
	context := ""
	if e.Model != "" {
		context = fmt.Sprintf("model=%s, ", e.Model)
	}
	return fmt.Sprintf(
		"No streaming chunk received for %.1fs (%schunks_received=%d). The "+
			"connection may be alive at the TCP layer but is not producing "+
			"content. Tune or disable via the stream_chunk_timeout option "+
			"(WithStreamChunkTimeout; set to 0 to disable) or the %s env var.",
		e.TimeoutS, context, e.ChunksReceived, streamChunkTimeoutEnvVar)
}

// Timeout reports the error as a timeout (net.Error-style convention).
func (e *StreamChunkTimeoutError) Timeout() bool { return true }

// Is matches the deadline-exceeded sentinels so generic timeout handlers
// catch it (Python subclasses TimeoutError).
func (e *StreamChunkTimeoutError) Is(target error) bool {
	return target == context.DeadlineExceeded || target == os.ErrDeadlineExceeded
}

// resolveStreamChunkTimeout mirrors Python's _float_env + the
// stream_chunk_timeout field validator: garbage or negative env values fall
// back to the 120s default with a WARNING; "0" disables.
func resolveStreamChunkTimeout() time.Duration {
	raw, ok := os.LookupEnv(streamChunkTimeoutEnvVar)
	if !ok || raw == "" {
		return defaultStreamChunkTimeout
	}
	seconds, err := strconv.ParseFloat(raw, 64)
	if err != nil {
		slog.Warn("openai: invalid "+streamChunkTimeoutEnvVar+" value; falling back to default",
			slog.String("value", raw),
			slog.String("default", defaultStreamChunkTimeout.String()))
		return defaultStreamChunkTimeout
	}
	if seconds < 0 {
		slog.Warn("openai: negative "+streamChunkTimeoutEnvVar+" value; falling back to default (pass 0 to disable)",
			slog.Float64("value_s", seconds),
			slog.String("default", defaultStreamChunkTimeout.String()))
		return defaultStreamChunkTimeout
	}
	return time.Duration(seconds * float64(time.Second))
}

// chunkTimeoutGuard implements the per-chunk deadline, mirroring Python's
// _astream_with_chunk_timeout (_client_utils.py:617-683): arm starts a timer
// that, on expiry, records the fire and cancels the stream's request context
// — unblocking the body read and releasing the HTTP connection promptly, the
// analog of Python's aclose()-on-early-exit. Only atomics cross goroutines
// (context.CancelFunc is concurrency-safe), so the stream structs stay
// single-goroutine.
type chunkTimeoutGuard struct {
	fired atomic.Bool
}

// arm starts the per-chunk timer; it returns nil (no bound) when timeout <= 0
// (0 disables, mirroring Python's None/0 off switch). The caller stops the
// returned timer when the chunk wait ends.
func (g *chunkTimeoutGuard) arm(timeout time.Duration, cancel context.CancelFunc) *time.Timer {
	if timeout <= 0 {
		return nil
	}
	// Consume any previous fire so an already-done stream reports (false, nil)
	// instead of re-raising on subsequent Next calls.
	g.fired.Store(false)
	// Race note: if the timer fires concurrently with an on-time chunk,
	// cancel() has already killed the request context, so the next Next
	// returns a raw transport error (context canceled) instead of
	// StreamChunkTimeoutError. Semantically defensible — the chunk did arrive
	// late from the caller's wall-clock perspective; Python's
	// asyncio.wait_for has the same edge.
	return time.AfterFunc(timeout, func() {
		g.fired.Store(true)
		cancel()
	})
}

// timeoutError builds and logs the StreamChunkTimeoutError after a fire,
// emitting the structured WARNING (source=stream_chunk_timeout) that Python
// logs from _astream_with_chunk_timeout.
func (g *chunkTimeoutGuard) timeoutError(timeout time.Duration, model string, chunksReceived int) *StreamChunkTimeoutError {
	slog.Warn("openai stream_chunk_timeout fired",
		slog.String("source", "stream_chunk_timeout"),
		slog.Float64("timeout_s", timeout.Seconds()),
		slog.String("model_name", model),
		slog.Int("chunks_received", chunksReceived))
	return &StreamChunkTimeoutError{
		TimeoutS:       timeout.Seconds(),
		Model:          model,
		ChunksReceived: chunksReceived,
	}
}

// doStreamOpen bounds the wait for response headers with stream_chunk_timeout,
// mirroring Python's _await_stream_open / _aenter_stream_with_open_timeout
// (#42252). A stream that stalls during SDK retries or before its first byte
// now fails with StreamChunkTimeoutError(chunks_received=0) instead of an
// arbitrary transport error. The request context itself is left untouched so
// the response body keeps the longer request deadline after headers arrive.
//
// When the timeout fires the request context is canceled. A late response is
// closed by the waiter goroutine, so no connection is leaked.
func doStreamOpen(
	client *http.Client,
	req *http.Request,
	cancel context.CancelFunc,
	timeout time.Duration,
	model string,
) (*http.Response, error) {
	if timeout <= 0 {
		return client.Do(req)
	}

	type openResult struct {
		resp *http.Response
		err  error
	}
	done := make(chan openResult, 1)
	go func() {
		resp, err := client.Do(req)
		done <- openResult{resp: resp, err: err}
	}()

	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case result := <-done:
		return result.resp, result.err
	case <-timer.C:
		cancel()
		go func() {
			result := <-done
			if result.resp != nil {
				_ = result.resp.Body.Close()
			}
		}()
		var guard chunkTimeoutGuard
		return nil, guard.timeoutError(timeout, model, 0)
	}
}

// wrapStreamOpenError keeps the structured StreamChunkTimeoutError on the wire
// while still exposing the shared ErrTimeout sentinel. Generic transport
// wrapping renders it as a string, which hides the model and chunk count.
func wrapStreamOpenError(err error) error {
	if _, ok := errors.AsType[*StreamChunkTimeoutError](err); ok {
		return fmt.Errorf("%w: %w", lcerrors.ErrTimeout, err)
	}
	return lcerrors.WrapTransport(err)
}
