package tracers

import "errors"

// ExpectedCancellation marks a cancellation that was requested on purpose.
// Pass it as the cancellation cause so the run ends with status "cancelled"
// instead of a plain error, mirroring Python's ExpectedCancellation (#41785).
type ExpectedCancellation struct {
	Reason string
}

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
// the run should keep its derived status. A bare cancellation with no marker
// stays an error.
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
	return ""
}

// RunStatus returns the explicit status carried by err. It lets any error
// type opt into a run status without importing this package.
func (e *ExpectedCancellation) RunStatus() string { return "cancelled" }
