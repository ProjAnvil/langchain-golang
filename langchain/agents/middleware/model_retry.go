package middleware

import (
	"context"
	"fmt"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
)

// ModelHandler invokes the next wrap_model_call layer (ultimately the model)
// for request and returns its response; wrap_model_call middleware call it to
// delegate down the chain.
type ModelHandler func(context.Context, ModelRequest) (ModelResponse, error)

// ModelRetryMiddleware retries failed model calls with exponential backoff,
// mirroring Python's ModelRetryMiddleware (langchain/agents/middleware/model_retry.py).
// Errors RetryOn rejects propagate immediately (never masked by OnFailure);
// exhausted retries either raise or surface as an AI failure message. The
// zero value is not usable; construct via NewModelRetryMiddleware.
type ModelRetryMiddleware struct {
	MaxRetries    int
	RetryOn       RetryPredicate
	OnFailure     string
	Formatter     FailureFormatter
	BackoffFactor float64
	InitialDelay  time.Duration
	MaxDelay      time.Duration
	Jitter        bool
	Sleep         func(time.Duration)
}

// ModelRetryOption customizes the middleware built by NewModelRetryMiddleware.
type ModelRetryOption func(*ModelRetryMiddleware)

// NewModelRetryMiddleware builds the middleware with Python's defaults: 2
// retries, DefaultRetryOn classification, on_failure "continue", 1s initial
// delay doubling to a 60s cap with jitter. on_failure must be "continue"
// (failure becomes an AI message, rendered by Formatter when set) or "error"
// (the error propagates).
func NewModelRetryMiddleware(opts ...ModelRetryOption) (*ModelRetryMiddleware, error) {
	m := &ModelRetryMiddleware{
		MaxRetries:    2,
		RetryOn:       DefaultRetryOn,
		OnFailure:     "continue",
		BackoffFactor: 2,
		InitialDelay:  time.Second,
		MaxDelay:      60 * time.Second,
		Jitter:        true,
		Sleep:         time.Sleep,
	}
	for _, opt := range opts {
		opt(m)
	}
	if m.RetryOn == nil {
		m.RetryOn = DefaultRetryOn
	}
	if m.Sleep == nil {
		m.Sleep = time.Sleep
	}
	if m.OnFailure == "" {
		m.OnFailure = "continue"
	}
	if m.OnFailure != "continue" && m.OnFailure != "error" {
		return nil, fmt.Errorf("invalid on_failure: %s. Must be 'continue' or 'error'", m.OnFailure)
	}
	if err := validateRetryParams(m.MaxRetries, m.InitialDelay, m.MaxDelay, m.BackoffFactor); err != nil {
		return nil, err
	}
	return m, nil
}

// WithModelRetryMaxRetries sets how many times a failed call is retried after
// the initial attempt (0 disables retries).
func WithModelRetryMaxRetries(maxRetries int) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.MaxRetries = maxRetries
	}
}

// WithModelRetryOn replaces the error classifier; nil restores DefaultRetryOn.
func WithModelRetryOn(predicate RetryPredicate) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.RetryOn = predicate
	}
}

// WithModelRetryOnFailure sets what happens when retries are exhausted:
// "continue" returns an AI message describing the failure, "error" returns
// the error to the caller.
func WithModelRetryOnFailure(onFailure string) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.OnFailure = onFailure
	}
}

// WithModelRetryFailureFormatter overrides the failure message text used by
// the "continue" on_failure mode.
func WithModelRetryFailureFormatter(formatter FailureFormatter) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.Formatter = formatter
	}
}

// WithModelRetryBackoff tunes the exponential backoff: the first wait, its
// ceiling, the growth factor (0 keeps every wait at initialDelay), and
// whether a +/-25% jitter is applied.
func WithModelRetryBackoff(initialDelay, maxDelay time.Duration, backoffFactor float64, jitter bool) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.InitialDelay = initialDelay
		m.MaxDelay = maxDelay
		m.BackoffFactor = backoffFactor
		m.Jitter = jitter
	}
}

// WithModelRetrySleep replaces the delay function, mainly for tests.
func WithModelRetrySleep(sleep func(time.Duration)) ModelRetryOption {
	return func(m *ModelRetryMiddleware) {
		m.Sleep = sleep
	}
}

// WrapModelCall invokes the handler, retrying per the middleware's policy
// until success, a rejected error, or exhausted attempts.
func (m *ModelRetryMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	for attempt := 0; attempt <= m.MaxRetries; attempt++ {
		response, err := handler(ctx, request)
		if err == nil {
			return response, nil
		}
		attemptsMade := attempt + 1
		// Python parity (model_retry.py: `if not should_retry_exception(...):
		// raise`): an error RetryOn rejects propagates IMMEDIATELY, bypassing
		// on_failure — otherwise a refusal would surface as a "continue"
		// failure message instead of the ModelRefusalError upstream pins
		// (test_retry_middleware_does_not_retry_refusal, #41582).
		if !m.RetryOn(err) {
			return ModelResponse{}, err
		}
		if attempt == m.MaxRetries {
			return m.handleFailure(err, attemptsMade)
		}
		delay := calculateRetryDelay(attempt, m.BackoffFactor, m.InitialDelay, m.MaxDelay, m.Jitter)
		if delay > 0 {
			m.Sleep(delay)
		}
	}
	return ModelResponse{}, fmt.Errorf("retry loop completed without result")
}

func (m *ModelRetryMiddleware) handleFailure(err error, attemptsMade int) (ModelResponse, error) {
	if m.OnFailure == "error" {
		return ModelResponse{}, err
	}
	content := ""
	if m.Formatter != nil {
		content = m.Formatter(err)
	} else {
		word := "attempt"
		if attemptsMade != 1 {
			word = "attempts"
		}
		content = fmt.Sprintf("Model call failed after %d %s with %T: %v", attemptsMade, word, err, err)
	}
	return ModelResponse{Result: []messages.Message{messages.AI(content)}}, nil
}
