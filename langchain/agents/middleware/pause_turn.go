package middleware

import (
	"context"
	"fmt"

	"github.com/projanvil/langchain-golang/core/messages"
)

// PauseTurnLimitExceededError is returned when an Anthropic turn is still
// paused after the configured number of continuations. It carries every
// response of the turn so the caller keeps the partial work, mirroring
// Python's PauseTurnLimitExceededError (langchain-anthropic 1.8.0, #41639).
type PauseTurnLimitExceededError struct {
	MaxContinuations int
	Messages         []messages.Message
}

// Error reports the bound that was reached.
func (e *PauseTurnLimitExceededError) Error() string {
	return fmt.Sprintf("middleware: model turn still paused after %d continuations", e.MaxContinuations)
}

// AnthropicPauseTurnMiddleware continues a model turn paused by Anthropic's
// `stop_reason: pause_turn`. A paused response is sent back unchanged, with
// the same tools and no added user message, until the turn finishes. Every
// response, paused or final, stays in the conversation in order.
//
// The middleware is provider-agnostic: any model that puts
// `ResponseMetadata["stop_reason"] == "pause_turn"` on its last AI message
// triggers a continuation. Other responses pass through unchanged.
type AnthropicPauseTurnMiddleware struct {
	maxContinuations int
}

// NewAnthropicPauseTurnMiddleware creates the middleware. maxContinuations
// must be at least 1; Python rejects a smaller value in __init__.
func NewAnthropicPauseTurnMiddleware(maxContinuations int) (*AnthropicPauseTurnMiddleware, error) {
	if maxContinuations < 1 {
		return nil, fmt.Errorf("middleware: max_continuations must be at least 1, got %d", maxContinuations)
	}
	return &AnthropicPauseTurnMiddleware{maxContinuations: maxContinuations}, nil
}

// NewDefaultAnthropicPauseTurnMiddleware uses Python's default bound of 5.
func NewDefaultAnthropicPauseTurnMiddleware() *AnthropicPauseTurnMiddleware {
	return &AnthropicPauseTurnMiddleware{maxContinuations: 5}
}

// WrapModelCall continues paused turns up to maxContinuations times.
func (m *AnthropicPauseTurnMiddleware) WrapModelCall(
	ctx context.Context,
	request ModelRequest,
	handler ModelHandler,
) (ModelResponse, error) {
	response, err := handler(ctx, request)
	if err != nil {
		return ModelResponse{}, err
	}
	all := append([]messages.Message(nil), response.Result...)
	for range m.maxContinuations {
		if !isPausedTurn(all) {
			break
		}
		// Python's _continuation sends the original request messages followed
		// by every response of the turn so far (#41639).
		continued := make([]messages.Message, 0, len(request.Messages)+len(all))
		continued = append(continued, request.Messages...)
		continued = append(continued, all...)
		continuation, err := request.Override(WithMessages(continued))
		if err != nil {
			return ModelResponse{}, err
		}
		response, err = handler(ctx, continuation)
		if err != nil {
			return ModelResponse{}, err
		}
		all = append(all, response.Result...)
	}
	if isPausedTurn(all) {
		return ModelResponse{}, &PauseTurnLimitExceededError{
			MaxContinuations: m.maxContinuations,
			Messages:         all,
		}
	}
	response.Result = all
	return response, nil
}

// isPausedTurn reports whether the last AI message of a turn was paused.
func isPausedTurn(result []messages.Message) bool {
	if len(result) == 0 {
		return false
	}
	last := result[len(result)-1]
	if last.Role != messages.RoleAI {
		return false
	}
	stopReason, ok := last.ResponseMetadata["stop_reason"].(string)
	return ok && stopReason == "pause_turn"
}
