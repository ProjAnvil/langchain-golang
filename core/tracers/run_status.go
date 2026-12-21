package tracers

import (
	"context"
	"errors"
)

// ExpectedCancellation marks a cancellation that was requested on purpose.
// Pass it as the cancellation cause so the run ends with status "cancelled"
// instead of a plain error, mirroring Python's ExpectedCancellation (#41785).
type ExpectedCancellation struct {
	Reason string
}

// Error returns "expected cancellation", suffixed with ": <reason>" when a
// reason is set.
func (e *ExpectedCancellation) Error() string {
	if e.Reason == "" {
		return "expected cancellation"
	}
	return "expected cancellation: " + e.Reason
}

// RunStatusCarrier is implemented by errors that request an explicit run
// status. Only "cancelled" and "interrupted" are honored.
type RunStatusCarrier interface {
	RunStatus() string
}

// RunStatusFromError returns the explicit status carried by err, or "" when
// the run should keep its derived status.
//
// Cancellations classify as "cancelled" (#42294/#42312): an error carrying an
// ExpectedCancellation anywhere in its chain is an intentional stop, and so is
// the plain context cancellation a cancelled invoke/batch/stream surfaces —
// when an outside cancellation cuts a chat-model run, the run ends with an
// error event carrying the cancellation itself (Python's fix ends every
// cancelled run with on_llm_error carrying the CancelledError so tracers can
// tell the run ended because someone stopped it, not because the provider
// failed). Go has no separate cancel-message channel, so the bare
// context.Canceled plays both roles Python splits between a bare
// CancelledError and one carrying an ExpectedCancellation (#42294
// refinement).
//
// context.DeadlineExceeded does NOT classify as cancelled (refining #42294):
// a deadline is Python's TimeoutError — the shape a caller's ctx.WithTimeout
// (a per-request model timeout) and a mid-stream read timeout surface — and
// Python's split traces a TimeoutError, like an httpx.ReadTimeout, as a
// plain error; only the hard-cancel spelling maps to the recorded
// divergence. Deadline-shaped custom errors whose errors.Is matches
// context.DeadlineExceeded by design (e.g. the OpenAI partner's
// StreamChunkTimeoutError) stay errors too.
func RunStatusFromError(err error) string {
	if err == nil {
		return ""
	}
	var carrier RunStatusCarrier
	if errors.As(err, &carrier) {
		if status := carrier.RunStatus(); status == "cancelled" || status == "interrupted" {
			return status
		}
	}
	var expected *ExpectedCancellation
	if errors.As(err, &expected) {
		return "cancelled"
	}
	if errors.Is(err, context.Canceled) {
		return "cancelled"
	}
	return ""
}

// RunStatus returns the explicit status carried by err. It lets any error
// type opt into a run status without importing this package.
func (e *ExpectedCancellation) RunStatus() string { return "cancelled" }
