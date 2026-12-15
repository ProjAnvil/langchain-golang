package middleware

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// Unit tests for PIIMiddleware's WrapModelCall / WrapToolCall hooks (langchain
// PR #41580): output redaction happens before the model/tools node writes
// anything, and a block raise carries the non-retryable classification.

func piiWrapTestMiddleware(t *testing.T, opts ...PIIOption) *PIIMiddleware {
	t.Helper()
	m, err := NewPIIMiddleware("email", opts...)
	if err != nil {
		t.Fatalf("NewPIIMiddleware: %v", err)
	}
	return m
}

// TestPIIWrapModelCallRedactsResponse mirrors test_apply_to_output_only: AI
// messages in the response are redacted before the model node sees them.
func TestPIIWrapModelCallRedactsResponse(t *testing.T) {
	m := piiWrapTestMiddleware(t, WithPIIApplyToOutput(true))
	handler := func(_ context.Context, _ ModelRequest) (ModelResponse, error) {
		return ModelResponse{Result: []messages.Message{
			messages.Human("Reach me at alice@example.com today."),
			messages.AI("Reply to alice@example.com soon."),
		}}, nil
	}
	resp, err := m.WrapModelCall(context.Background(), ModelRequest{}, handler)
	if err != nil {
		t.Fatalf("WrapModelCall: %v", err)
	}
	ai := resp.Result[1]
	if ai.Content != "Reply to [REDACTED_EMAIL] soon." {
		t.Fatalf("AI reply not redacted: %q", ai.Content)
	}
}

// TestPIIWrapModelCallBlockRaise mirrors the block half of
// test_block_strategy_raises_before_any_pii_streams at unit level: the raise
// surfaces from the wrap and the handler's result is discarded.
func TestPIIWrapModelCallBlockRaise(t *testing.T) {
	m := piiWrapTestMiddleware(t, WithPIIStrategy(RedactionBlock), WithPIIApplyToOutput(true))
	handler := func(_ context.Context, _ ModelRequest) (ModelResponse, error) {
		return ModelResponse{Result: []messages.Message{messages.AI("mail alice@example.com")}}, nil
	}
	_, err := m.WrapModelCall(context.Background(), ModelRequest{}, handler)
	var piiErr PIIDetectionError
	if !errors.As(err, &piiErr) {
		t.Fatalf("expected PIIDetectionError, got %v", err)
	}
}

// TestPIIWrapModelCallPassThroughWithoutApplyToOutput mirrors
// test_no_transformer_when_neither_output_nor_tool_results_apply: an
// input-only middleware must not hide or redact the model call.
func TestPIIWrapModelCallPassThroughWithoutApplyToOutput(t *testing.T) {
	m := piiWrapTestMiddleware(t, WithPIIApplyToInput(true))
	handler := func(_ context.Context, _ ModelRequest) (ModelResponse, error) {
		return ModelResponse{Result: []messages.Message{messages.AI("mail alice@example.com")}}, nil
	}
	resp, err := m.WrapModelCall(context.Background(), ModelRequest{}, handler)
	if err != nil {
		t.Fatalf("WrapModelCall: %v", err)
	}
	if resp.Result[0].Content != "mail alice@example.com" {
		t.Fatalf("pass-through response must stay raw: %q", resp.Result[0].Content)
	}
}

// TestPIIWrapToolCallRedactsResult mirrors test_apply_to_tool_results: the
// result message is redacted before the tools node writes it.
func TestPIIWrapToolCallRedactsResult(t *testing.T) {
	m := piiWrapTestMiddleware(t, WithPIIApplyToToolResults(true))
	handler := func(_ context.Context, _ ToolCallRequest) (messages.Message, error) {
		return messages.Tool("c1", "User u1: alice@example.com"), nil
	}
	msg, err := m.WrapToolCall(context.Background(), ToolCallRequest{}, handler)
	if err != nil {
		t.Fatalf("WrapToolCall: %v", err)
	}
	if msg.Content != "User u1: [REDACTED_EMAIL]" {
		t.Fatalf("tool result not redacted: %q", msg.Content)
	}
}

// TestPIIWrapToolCallBlockRaiseDeclinesConversion locks the decline shape: a
// block raise propagates wrapped in agenttools.UnhandledToolError so the
// ToolNode's runOne-level conversion re-raises it unconverted and the run
// fails (Python's default handle_tool_errors re-raise).
func TestPIIWrapToolCallBlockRaiseDeclinesConversion(t *testing.T) {
	m := piiWrapTestMiddleware(t, WithPIIStrategy(RedactionBlock), WithPIIApplyToToolResults(true))
	handler := func(_ context.Context, _ ToolCallRequest) (messages.Message, error) {
		return messages.Tool("c1", "User u1: alice@example.com"), nil
	}
	_, err := m.WrapToolCall(context.Background(), ToolCallRequest{}, handler)
	var declined *agenttools.UnhandledToolError
	if !errors.As(err, &declined) {
		t.Fatalf("expected UnhandledToolError decline, got %v", err)
	}
	var piiErr PIIDetectionError
	if !errors.As(declined.Err, &piiErr) {
		t.Fatalf("decline must wrap PIIDetectionError, got %v", declined.Err)
	}
	if !strings.Contains(piiErr.Error(), "email") {
		t.Fatalf("unexpected block error text: %q", piiErr.Error())
	}
}

// TestPIIDetectionErrorIsNotModelRetryable locks the retry classification
// (langchain PR #41580): DefaultRetryOn must reject a PIIDetectionError, so
// ModelRetryMiddleware/ToolRetryMiddleware never retry a PII block.
func TestPIIDetectionErrorIsNotModelRetryable(t *testing.T) {
	err := error(PIIDetectionError{PIIType: "email", Matches: []PIIMatch{{Type: "email"}}})
	if DefaultRetryOn(err) {
		t.Fatal("DefaultRetryOn must not retry a PIIDetectionError")
	}
	// The pointer form (e.g. after wrapping) classifies identically.
	if DefaultRetryOn(&PIIDetectionError{PIIType: "email"}) {
		t.Fatal("DefaultRetryOn must not retry a *PIIDetectionError")
	}
}
