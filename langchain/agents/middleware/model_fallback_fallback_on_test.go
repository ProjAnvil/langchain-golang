package middleware

// Tests for the ModelFallbackMiddleware fallback_on filter. Port of the
// test_model_fallback.py additions in PR #42349
// (test_fallback_on_filters_each_attempt) plus the GraphBubbleUp propagation
// guarantee the filter must respect.

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// fakeTimeoutError and fakeValueError stand in for Python's TimeoutError and
// ValueError: two unrelated error types so the filter can accept one and
// reject the other.
type fakeTimeoutError struct{ message string }

func (e *fakeTimeoutError) Error() string { return e.message }

type fakeValueError struct{ message string }

func (e *fakeValueError) Error() string { return e.message }

// timeoutPredicate is the Go reading of Python's
// `isinstance(exc, TimeoutError)`: errors.As follows wrapped errors the way
// isinstance follows subclassing.
func timeoutPredicate(err error) bool {
	var timeout *fakeTimeoutError
	return errors.As(err, &timeout)
}

// TestFallbackOnFiltersEachAttempt ports test_fallback_on_filters_each_attempt
// (the is_async parametrization collapses: Go's WrapModelCall serves both
// flows): matching failures advance to the next model, non-matching failures
// propagate unchanged from any attempt, and all-matching failures end on the
// last fallback model's response.
func TestFallbackOnFiltersEachAttempt(t *testing.T) {
	tests := []struct {
		name string
		// errors raises from the first len(errors) attempts in order.
		errors []error
		// wantPropagate is true when the last error must surface unchanged
		// (non-matching — identity preserved); false when the final attempt
		// succeeds.
		wantPropagate bool
		// wantAttempts is the expected model attempt sequence.
		wantAttempts []any
	}{
		{
			name:          "all matching ends on backup",
			errors:        []error{&fakeTimeoutError{"primary"}},
			wantPropagate: false,
			wantAttempts:  []any{"primary", "backup"},
		},
		{
			name:          "non-matching propagates by identity",
			errors:        []error{&fakeValueError{"primary"}},
			wantPropagate: true,
			wantAttempts:  []any{"primary"},
		},
		{
			name:          "matching advances then non-matching propagates",
			errors:        []error{&fakeTimeoutError{"primary"}, &fakeValueError{"backup"}},
			wantPropagate: true,
			wantAttempts:  []any{"primary", "backup"},
		},
	}
	for _, usePredicate := range []bool{false, true} {
		for _, tt := range tests {
			name := tt.name
			if usePredicate {
				name += "/predicate"
			} else {
				name += "/error-types"
			}
			t.Run(name, func(t *testing.T) {
				mw := NewModelFallbackMiddleware("backup", "final-backup")
				if usePredicate {
					mw.FallbackOn = FallbackOnPredicate(timeoutPredicate)
				} else {
					mw.FallbackOn = FallbackOnErrorTypes{reflect.TypeFor[fakeTimeoutError]()}
				}

				request, err := NewModelRequest(ModelRequest{Model: "primary"})
				if err != nil {
					t.Fatalf("new model request: %v", err)
				}

				var attempts []any
				response, callErr := mw.WrapModelCall(t.Context(), request, func(_ context.Context, req ModelRequest) (ModelResponse, error) {
					attempts = append(attempts, req.Model)
					if len(attempts) <= len(tt.errors) {
						return ModelResponse{}, tt.errors[len(attempts)-1]
					}
					return ModelResponse{Result: []messages.Message{messages.AI("backup response")}}, nil
				})

				if !reflect.DeepEqual(attempts, tt.wantAttempts) {
					t.Fatalf("attempts = %v, want %v", attempts, tt.wantAttempts)
				}
				if tt.wantPropagate {
					// Identity preserved: the exact error value from the
					// handler surfaces (Python's `captured.value is errors[-1]`).
					if callErr != tt.errors[len(tt.errors)-1] {
						t.Fatalf("propagated error = %v (%T), want the original %v instance",
							callErr, callErr, tt.errors[len(tt.errors)-1])
					}
					return
				}
				if callErr != nil {
					t.Fatalf("wrap model call: %v", callErr)
				}
				if len(response.Result) != 1 || response.Result[0].Content != "backup response" {
					t.Fatalf("response = %#v, want the backup response", response.Result)
				}
			})
		}
	}
}

// TestFallbackOnPropagatesControlFlowErrorsWithoutConsultingFilter pins the
// GraphBubbleUp guarantee: the graph's interrupt/drain errors re-raise even
// when the filter would have declined them (Python's bare
// `except GraphBubbleUp: raise` arms).
func TestFallbackOnPropagatesControlFlowErrorsWithoutConsultingFilter(t *testing.T) {
	interrupt := &types.GraphInterrupt{Interrupt: types.Interrupt{Value: "need input"}}
	drained := &types.GraphDrainedError{Reason: "shutdown"}
	tests := []struct {
		name   string
		err    error
		filter FallbackOn
	}{
		{
			name:   "interrupt with nil filter",
			err:    interrupt,
			filter: nil,
		},
		{
			name:   "interrupt declined by predicate",
			err:    interrupt,
			filter: FallbackOnPredicate(func(error) bool { return false }),
		},
		{
			name:   "drain declined by predicate",
			err:    drained,
			filter: FallbackOnPredicate(func(error) bool { return false }),
		},
		{
			name:   "interrupt declined by type list",
			err:    interrupt,
			filter: FallbackOnErrorTypes{reflect.TypeFor[fakeTimeoutError]()},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mw := NewModelFallbackMiddleware("backup")
			mw.FallbackOn = tt.filter
			request, err := NewModelRequest(ModelRequest{Model: "primary"})
			if err != nil {
				t.Fatalf("new model request: %v", err)
			}

			attempts := 0
			_, callErr := mw.WrapModelCall(t.Context(), request, func(_ context.Context, _ ModelRequest) (ModelResponse, error) {
				attempts++
				return ModelResponse{}, tt.err
			})
			if callErr != tt.err {
				t.Fatalf("propagated error = %v, want the original control-flow error %v", callErr, tt.err)
			}
			if attempts != 1 {
				t.Fatalf("attempts = %d, want 1 (no fallback on control-flow errors)", attempts)
			}
		})
	}
}

// TestFallbackOnErrorTypesMatchWrappedErrors pins the errors.As semantics of
// the tuple arm: a matching error wrapped by intermediate layers still
// triggers fallback (Python's isinstance sees through subclassing; Go sees
// through wrapping).
func TestFallbackOnErrorTypesMatchWrappedErrors(t *testing.T) {
	mw := NewModelFallbackMiddleware("backup")
	mw.FallbackOn = FallbackOnErrorTypes{reflect.TypeFor[fakeTimeoutError]()}
	request, err := NewModelRequest(ModelRequest{Model: "primary"})
	if err != nil {
		t.Fatalf("new model request: %v", err)
	}

	attempts := 0
	_, err = mw.WrapModelCall(t.Context(), request, func(_ context.Context, req ModelRequest) (ModelResponse, error) {
		attempts++
		if req.Model == "primary" {
			// A wrapping transport-style error around the matching cause.
			return ModelResponse{}, errors.Join(errors.New("call failed"), &fakeTimeoutError{"timed out"})
		}
		return ModelResponse{Result: []messages.Message{messages.AI("ok")}}, nil
	})
	if err != nil {
		t.Fatalf("wrap model call: %v", err)
	}
	if attempts != 2 {
		t.Fatalf("attempts = %d, want 2 (wrapped timeout matched)", attempts)
	}
}
