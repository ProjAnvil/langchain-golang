package middleware

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/tools"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// ToolHandler invokes the next WrapToolCall layer (ultimately the tool) for
// request and returns the ToolMessage result; tool middleware call it to
// delegate down the chain.
type ToolHandler func(context.Context, ToolCallRequest) (messages.Message, error)

// ToolRetryMiddleware retries failed tool calls with exponential backoff,
// mirroring Python's ToolRetryMiddleware (langchain/agents/middleware/tool_retry.py).
// Errors RetryOn rejects propagate immediately (never masked by OnFailure);
// exhausted retries either raise or surface as an error ToolMessage. The zero
// value is not usable; construct via NewToolRetryMiddleware.
type ToolRetryMiddleware struct {
	MaxRetries    int
	ToolFilter    map[string]bool
	RetryOn       RetryPredicate
	OnFailure     string
	Formatter     FailureFormatter
	BackoffFactor float64
	InitialDelay  time.Duration
	MaxDelay      time.Duration
	Jitter        bool
	Sleep         func(time.Duration)
}

// ToolRetryOption customizes the middleware built by NewToolRetryMiddleware.
type ToolRetryOption func(*ToolRetryMiddleware)

// NewToolRetryMiddleware builds the middleware with Python's defaults: 2
// retries on all tools, DefaultRetryOn classification, on_failure
// "return_message", 1s initial delay doubling to a 60s cap with jitter.
// on_failure accepts "return_message"/"continue" (failure becomes an error
// ToolMessage, rendered by Formatter when set) or "raise"/"error" (the error
// propagates).
func NewToolRetryMiddleware(opts ...ToolRetryOption) (*ToolRetryMiddleware, error) {
	m := &ToolRetryMiddleware{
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
	switch m.OnFailure {
	case "":
		m.OnFailure = "continue"
	case "return_message":
		m.OnFailure = "continue"
	case "raise":
		m.OnFailure = "error"
	}
	if m.OnFailure != "continue" && m.OnFailure != "error" {
		return nil, fmt.Errorf("invalid on_failure: %s. Must be 'continue' or 'error'", m.OnFailure)
	}
	if err := validateRetryParams(m.MaxRetries, m.InitialDelay, m.MaxDelay, m.BackoffFactor); err != nil {
		return nil, err
	}
	return m, nil
}

// WithToolRetryMaxRetries sets how many times a failed tool call is retried
// after the initial attempt (0 disables retries).
func WithToolRetryMaxRetries(maxRetries int) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.MaxRetries = maxRetries
	}
}

// WithToolRetryTools restricts retries to the named tools; without it every
// tool is retryable (Python's tools=None).
func WithToolRetryTools(names ...string) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		if m.ToolFilter == nil {
			m.ToolFilter = map[string]bool{}
		}
		for _, name := range names {
			m.ToolFilter[name] = true
		}
	}
}

// WithToolRetryToolInstances restricts retries to the given tools, matched by
// name. This mirrors Python's `tools: list[BaseTool | str] | None`, which
// accepts BaseTool instances in addition to plain name strings.
func WithToolRetryToolInstances(instances ...tools.Tool) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		if m.ToolFilter == nil {
			m.ToolFilter = map[string]bool{}
		}
		for _, t := range instances {
			if t != nil {
				m.ToolFilter[t.Name()] = true
			}
		}
	}
}

// WithToolRetryOn replaces the error classifier; nil restores DefaultRetryOn.
func WithToolRetryOn(predicate RetryPredicate) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.RetryOn = predicate
	}
}

// WithToolRetryOnFailure sets what happens when retries are exhausted:
// "return_message"/"continue" returns an error ToolMessage describing the
// failure, "raise"/"error" returns the error to the caller.
func WithToolRetryOnFailure(onFailure string) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.OnFailure = onFailure
	}
}

// WithToolRetryFailureFormatter overrides the failure message text used by
// the "continue" on_failure mode.
func WithToolRetryFailureFormatter(formatter FailureFormatter) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.Formatter = formatter
	}
}

// WithToolRetryBackoff tunes the exponential backoff: the first wait, its
// ceiling, the growth factor (0 keeps every wait at initialDelay), and
// whether a +/-25% jitter is applied.
func WithToolRetryBackoff(initialDelay, maxDelay time.Duration, backoffFactor float64, jitter bool) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.InitialDelay = initialDelay
		m.MaxDelay = maxDelay
		m.BackoffFactor = backoffFactor
		m.Jitter = jitter
	}
}

// WithToolRetrySleep replaces the delay function, mainly for tests.
func WithToolRetrySleep(sleep func(time.Duration)) ToolRetryOption {
	return func(m *ToolRetryMiddleware) {
		m.Sleep = sleep
	}
}

// WrapToolCall invokes the handler for tools the middleware covers, retrying
// per the middleware's policy until success, a rejected error, or exhausted
// attempts.
func (m *ToolRetryMiddleware) WrapToolCall(ctx context.Context, request ToolCallRequest, handler ToolHandler) (messages.Message, error) {
	toolName := request.ToolCall.Name
	if request.Tool != nil {
		toolName = request.Tool.Name()
	}
	if !m.shouldRetryTool(toolName) {
		return handler(ctx, request)
	}

	for attempt := 0; attempt <= m.MaxRetries; attempt++ {
		response, err := handler(ctx, request)
		if err == nil {
			return response, nil
		}
		attemptsMade := attempt + 1
		// A decline sentinel propagates like a control-flow signal (Python's
		// `except GraphBubbleUp: raise` clause): the wrap layer that raised it
		// refused conversion so the error can fail the run — retrying would
		// defeat that refusal, and on_failure must never convert it (Python's
		// wrap_tool_call contract: exceptions not matched by retry_on are
		// re-raised immediately, without on_failure).
		var declined *agenttools.UnhandledToolError
		if errors.As(err, &declined) {
			return messages.Message{}, err
		}
		// Python parity (tool_retry.py: `if not should_retry_exception(...):
		// raise`): an error RetryOn rejects propagates IMMEDIATELY, bypassing
		// on_failure — e.g. a blocked PIIDetectionError (langchain PR #41580,
		// is_retryable = False) re-raises instead of becoming a "continue"
		// failure message (mirrors ModelRetryMiddleware's refusal handling).
		if !m.RetryOn(err) {
			return messages.Message{}, err
		}
		if attempt == m.MaxRetries {
			return m.handleFailure(toolName, request.ToolCall.ID, err, attemptsMade)
		}
		delay := calculateRetryDelay(attempt, m.BackoffFactor, m.InitialDelay, m.MaxDelay, m.Jitter)
		if delay > 0 {
			m.Sleep(delay)
		}
	}
	return messages.Message{}, fmt.Errorf("retry loop completed without result")
}

func (m *ToolRetryMiddleware) shouldRetryTool(toolName string) bool {
	if m.ToolFilter == nil {
		return true
	}
	return m.ToolFilter[toolName]
}

func (m *ToolRetryMiddleware) handleFailure(toolName, toolCallID string, err error, attemptsMade int) (messages.Message, error) {
	if m.OnFailure == "error" {
		return messages.Message{}, err
	}
	content := ""
	if m.Formatter != nil {
		content = m.Formatter(err)
	} else {
		word := "attempt"
		if attemptsMade != 1 {
			word = "attempts"
		}
		content = fmt.Sprintf("Tool '%s' failed after %d %s with %T: %v. Please try again.", toolName, attemptsMade, word, err, err)
	}
	return errorToolMessage(toolCallID, toolName, content), nil
}

func errorToolMessage(toolCallID, toolName, content string) messages.Message {
	message := messages.Tool(toolCallID, content)
	message.Name = toolName
	message.ResponseMetadata = map[string]any{"status": "error"}
	return message
}
