package middleware

import (
	"context"
	"errors"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
)

func pausedMessage(text string) messages.Message {
	return messages.Message{
		Role:             messages.RoleAI,
		Content:          text,
		ResponseMetadata: map[string]any{"stop_reason": "pause_turn"},
	}
}

func TestPauseTurnMiddlewareContinuesUntilFinished(t *testing.T) {
	middleware, err := NewAnthropicPauseTurnMiddleware(3)
	if err != nil {
		t.Fatalf("constructor error = %v", err)
	}
	calls := 0
	handler := func(_ context.Context, request ModelRequest) (ModelResponse, error) {
		calls++
		switch calls {
		case 1:
			return ModelResponse{Result: []messages.Message{pausedMessage("partial")}}, nil
		case 2:
			return ModelResponse{Result: []messages.Message{pausedMessage("more")}}, nil
		default:
			return ModelResponse{
				Result:             []messages.Message{messages.AI("done")},
				StructuredResponse: "final",
			}, nil
		}
	}
	response, err := middleware.WrapModelCall(t.Context(), ModelRequest{}, handler)
	if err != nil {
		t.Fatalf("WrapModelCall() error = %v", err)
	}
	if calls != 3 {
		t.Fatalf("handler calls = %d, want 3", calls)
	}
	if len(response.Result) != 3 || response.Result[0].Content != "partial" || response.Result[2].Content != "done" {
		t.Fatalf("result = %+v, want all three responses in order", response.Result)
	}
	if response.StructuredResponse != "final" {
		t.Fatalf("structured response = %v, want final", response.StructuredResponse)
	}
}

func TestPauseTurnMiddlewarePassesThroughNonPausedTurn(t *testing.T) {
	middleware, err := NewAnthropicPauseTurnMiddleware(2)
	if err != nil {
		t.Fatalf("constructor error = %v", err)
	}
	calls := 0
	handler := func(context.Context, ModelRequest) (ModelResponse, error) {
		calls++
		return ModelResponse{Result: []messages.Message{messages.AI("done")}}, nil
	}
	response, err := middleware.WrapModelCall(t.Context(), ModelRequest{}, handler)
	if err != nil || calls != 1 || len(response.Result) != 1 {
		t.Fatalf("result = %+v, err = %v, calls = %d", response, err, calls)
	}
}

func TestPauseTurnMiddlewareLimitErrorCarriesResponses(t *testing.T) {
	middleware, err := NewAnthropicPauseTurnMiddleware(2)
	if err != nil {
		t.Fatalf("constructor error = %v", err)
	}
	handler := func(context.Context, ModelRequest) (ModelResponse, error) {
		return ModelResponse{Result: []messages.Message{pausedMessage("still paused")}}, nil
	}
	_, err = middleware.WrapModelCall(t.Context(), ModelRequest{}, handler)
	var limitErr *PauseTurnLimitExceededError
	if !errors.As(err, &limitErr) {
		t.Fatalf("error = %T %v, want *PauseTurnLimitExceededError", err, err)
	}
	if len(limitErr.Messages) != 3 || limitErr.MaxContinuations != 2 {
		t.Fatalf("limit error = %+v, want 3 messages and bound 2", limitErr)
	}
}

func TestNewAnthropicPauseTurnMiddlewareRejectsZero(t *testing.T) {
	if _, err := NewAnthropicPauseTurnMiddleware(0); err == nil {
		t.Fatal("constructor accepted max_continuations=0")
	}
}

// Mirrors libs/partners/anthropic/tests/unit_tests/middleware/test_pause_turn.py.
func TestPauseTurnContinuationKeepsRequestFields(t *testing.T) {
	middleware := NewDefaultAnthropicPauseTurnMiddleware()
	question := messages.Human("question")
	paused := pausedMessage("partial")
	final := messages.AI("done")
	tools := []any{"web_search"}
	settings := map[string]any{"max_tokens": 1024}
	request := ModelRequest{
		Messages:      []messages.Message{question},
		Tools:         tools,
		ModelSettings: settings,
	}
	calls := 0
	var continuation ModelRequest
	handler := func(_ context.Context, req ModelRequest) (ModelResponse, error) {
		calls++
		if calls == 2 {
			continuation = req
		}
		if calls == 1 {
			return ModelResponse{Result: []messages.Message{paused}}, nil
		}
		return ModelResponse{Result: []messages.Message{final}}, nil
	}
	response, err := middleware.WrapModelCall(t.Context(), request, handler)
	if err != nil {
		t.Fatalf("WrapModelCall() error = %v", err)
	}
	if len(continuation.Messages) != 2 ||
		continuation.Messages[0].Content != "question" ||
		continuation.Messages[1].ID != paused.ID {
		t.Fatalf("continuation messages = %+v, want question then paused", continuation.Messages)
	}
	if len(continuation.Tools) != 1 || continuation.Tools[0] != "web_search" {
		t.Fatalf("continuation tools = %+v", continuation.Tools)
	}
	if continuation.ModelSettings["max_tokens"] != 1024 {
		t.Fatalf("continuation settings = %+v", continuation.ModelSettings)
	}
	if len(response.Result) != 2 || response.Result[1].Content != final.Content {
		t.Fatalf("result = %+v, want paused then final", response.Result)
	}
}

func TestPauseTurnOnlyPausedStopReasonContinues(t *testing.T) {
	for _, stop := range []string{"end_turn", "compaction", "tool_use", ""} {
		t.Run(stop, func(t *testing.T) {
			middleware := NewDefaultAnthropicPauseTurnMiddleware()
			calls := 0
			handler := func(context.Context, ModelRequest) (ModelResponse, error) {
				calls++
				return ModelResponse{Result: []messages.Message{{
					Role:             messages.RoleAI,
					ResponseMetadata: map[string]any{"stop_reason": stop},
				}}}, nil
			}
			if _, err := middleware.WrapModelCall(t.Context(), ModelRequest{}, handler); err != nil {
				t.Fatalf("WrapModelCall() error = %v", err)
			}
			if calls != 1 {
				t.Fatalf("handler calls = %d, want 1", calls)
			}
		})
	}
}

func TestPauseTurnFinishesOnLastAllowedContinuation(t *testing.T) {
	middleware, err := NewAnthropicPauseTurnMiddleware(1)
	if err != nil {
		t.Fatalf("constructor error = %v", err)
	}
	calls := 0
	handler := func(context.Context, ModelRequest) (ModelResponse, error) {
		calls++
		if calls == 1 {
			return ModelResponse{Result: []messages.Message{pausedMessage("partial")}}, nil
		}
		return ModelResponse{Result: []messages.Message{messages.AI("done")}}, nil
	}
	if _, err := middleware.WrapModelCall(t.Context(), ModelRequest{}, handler); err != nil {
		t.Fatalf("WrapModelCall() error = %v", err)
	}
	if calls != 2 {
		t.Fatalf("handler calls = %d, want 2", calls)
	}
}

func TestNewAnthropicPauseTurnMiddlewareRejectsNegative(t *testing.T) {
	if _, err := NewAnthropicPauseTurnMiddleware(-1); err == nil {
		t.Fatal("constructor accepted max_continuations=-1")
	}
}
