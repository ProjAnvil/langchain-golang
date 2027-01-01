package agents

// Port of Python tests/unit_tests/agents/middleware/implementations/
// test_structured_output_retry.py: a wrap_model_call middleware catches a
// structured-output parse failure raised INSIDE the chain (Python parses in
// _execute_model_sync via _handle_model_output, factory.py:1531-1539) and
// retries the model call with corrective feedback. Both strategies raise from
// inside the chain in the port: ToolStrategy via structuredModelOutput's tool
// branch, ProviderStrategy via its provider branch.

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
)

// structuredOutputRetryMiddleware is the Go port of the Python test's
// StructuredOutputRetryMiddleware (test_structured_output_retry.py:21-64): it
// catches a StructuredOutputError (the base class of both
// StructuredOutputValidationError and MultipleStructuredOutputsError — see
// asStructuredOutputAIMessage below for the Go stand-in for the shared base),
// appends a corrective human message embedding the offending AI content, and
// re-invokes the handler; past maxRetries the error re-raises.
type structuredOutputRetryMiddleware struct {
	maxRetries int
}

func (m *structuredOutputRetryMiddleware) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	for attempt := 0; ; attempt++ {
		resp, err := handler(ctx, request)
		if err == nil {
			return resp, nil
		}
		aiMessage, ok := asStructuredOutputAIMessage(err)
		if !ok {
			return middleware.ModelResponse{}, err
		}
		if attempt == m.maxRetries {
			return middleware.ModelResponse{}, err
		}
		// Include both the AI message and error in a single human message to
		// maintain valid chat history alternation (Python
		// test_structured_output_retry.py:54-61). Python appends to
		// request.messages in place; the Go request is a value, so the port
		// replaces the messages through Override (the established form in
		// TestProviderStrategyParseErrorRetriedByMiddleware).
		msgs := append([]messages.Message(nil), request.Messages...)
		msgs = append(msgs, messages.Human(fmt.Sprintf(
			"Your previous response was:\n%s\n\nError: %s. Please try again with a valid response.",
			messages.Text(aiMessage), err.Error())))
		overridden, oerr := request.Override(middleware.WithMessages(msgs))
		if oerr != nil {
			return middleware.ModelResponse{}, oerr
		}
		request = overridden
	}
}

// asStructuredOutputAIMessage reports whether err is a StructuredOutputError
// (Python structured_output.py:37-40 base class) and returns the AI message
// the error was built from. The Go port has no shared base type, so the two
// concrete errors are matched individually.
func asStructuredOutputAIMessage(err error) (messages.Message, bool) {
	if validation, ok := errors.AsType[*StructuredOutputValidationError](err); ok {
		return validation.AIMessage, true
	}
	if multiple, ok := errors.AsType[*MultipleStructuredOutputsError](err); ok {
		return multiple.AIMessage, true
	}
	return messages.Message{}, false
}

// weatherCall builds an AI message calling the structured-output tool named
// by the weather schema (its "title", test_structured_output_retry.py's
// WeatherReport equivalent).
func weatherCall(id string, args map[string]any) messages.Message {
	return messages.Message{
		Role: messages.RoleAI,
		ToolCalls: []messages.ToolCall{
			{ID: id, Name: "weather_schema", Args: args},
		},
	}
}

// TestStructuredOutputRetryFirstAttemptInvalid ports
// test_structured_output_retry.py:87-136: the first two attempts return
// schema-violating tool-call arguments, the third is valid; the middleware
// retries twice and the run commits the corrected structured response.
func TestStructuredOutputRetryFirstAttemptInvalid(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		// First attempt - invalid: wrong type for temperature.
		weatherCall("1", map[string]any{"temperature": "not-a-float", "condition": "sunny"}),
		// Second attempt - invalid: missing required condition.
		weatherCall("2", map[string]any{"temperature": 72.5}),
		// Third attempt - valid.
		weatherCall("3", map[string]any{"temperature": 72.5, "condition": "sunny"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 2}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather in Tokyo?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["temperature"] != 72.5 || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response temperature=72.5 condition=sunny, got %#v", state["structured_response"])
	}
	// The model was called 3 times (initial + 2 retries).
	if len(model.invocations) != 3 {
		t.Fatalf("expected 3 model invocations, got %d", len(model.invocations))
	}
}

// TestStructuredOutputRetryExceedsMaxRetries ports
// test_structured_output_retry.py:139-184: every attempt is invalid, so the
// middleware exhausts its retries and the final StructuredOutputValidationError
// propagates out of the run.
func TestStructuredOutputRetryExceedsMaxRetries(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		weatherCall("1", map[string]any{"temperature": "invalid", "condition": "sunny"}),
		weatherCall("2", map[string]any{"temperature": "also-invalid", "condition": "cloudy"}),
		weatherCall("3", map[string]any{"temperature": "still-invalid", "condition": "rainy"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 2}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	_, err = agent.Invoke(t.Context(), []messages.Message{messages.Human("What's the weather in Tokyo?")})
	if _, ok := errors.AsType[*StructuredOutputValidationError](err); !ok {
		t.Fatalf("expected StructuredOutputValidationError after exhausting retries, got %T (%v)", err, err)
	}
	if len(model.invocations) != 3 {
		t.Fatalf("expected 3 model invocations (initial + 2 retries), got %d", len(model.invocations))
	}
}

// TestStructuredOutputRetrySucceedsFirstAttempt ports
// test_structured_output_retry.py:187-224: the first attempt is valid, so the
// middleware never retries and the model is invoked exactly once.
func TestStructuredOutputRetrySucceedsFirstAttempt(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		weatherCall("1", map[string]any{"temperature": 68.0, "condition": "cloudy"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 2}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather in Paris?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["temperature"] != 68.0 || structured["condition"] != "cloudy" {
		t.Fatalf("expected structured_response temperature=68 condition=cloudy, got %#v", state["structured_response"])
	}
	if len(model.invocations) != 1 {
		t.Fatalf("expected a single model invocation, got %d", len(model.invocations))
	}
}

// TestStructuredOutputRetryValidationError ports
// test_structured_output_retry.py:227-272: wrong type then missing field then
// valid — the schema-validation failures retry through the middleware.
func TestStructuredOutputRetryValidationError(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		weatherCall("1", map[string]any{"temperature": "seventy-two", "condition": "sunny"}),
		weatherCall("2", map[string]any{"temperature": 72.5}),
		weatherCall("3", map[string]any{"temperature": 72.5, "condition": "partly cloudy"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 2}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather in London?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["temperature"] != 72.5 || structured["condition"] != "partly cloudy" {
		t.Fatalf("expected structured_response temperature=72.5 condition=partly cloudy, got %#v", state["structured_response"])
	}
	if len(model.invocations) != 3 {
		t.Fatalf("expected 3 model invocations, got %d", len(model.invocations))
	}
}

// TestStructuredOutputRetryZeroRetries ports
// test_structured_output_retry.py:275-314: maxRetries=0 fails immediately on
// the first invalid attempt — the second (valid) scripted response is never
// reached.
func TestStructuredOutputRetryZeroRetries(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		weatherCall("1", map[string]any{"temperature": "invalid", "condition": "sunny"}),
		weatherCall("2", map[string]any{"temperature": 72.5, "condition": "sunny"}), // Would succeed if retried.
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 0}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	_, err = agent.Invoke(t.Context(), []messages.Message{messages.Human("What's the weather in Berlin?")})
	if _, ok := errors.AsType[*StructuredOutputValidationError](err); !ok {
		t.Fatalf("expected StructuredOutputValidationError with max_retries=0, got %T (%v)", err, err)
	}
	if len(model.invocations) != 1 {
		t.Fatalf("expected a single model invocation (no retries), got %d", len(model.invocations))
	}
}

// TestStructuredOutputRetryPreservesMessages ports
// test_structured_output_retry.py:317-369: the retry feedback the middleware
// injects is observed by the retried model call, and the run still commits the
// corrected structured response.
//
// Divergence (language-level): Python's middleware appends the feedback to
// request.messages in place, and factory.py's model node forwards that same
// list object as _build_commands' repaired_messages
// (factory.py:1563-1570), so the feedback message REPLACES history in the
// committed state (test_structured_output_retry.py:360-369 asserts it there).
// Go slices do not alias across the Override boundary and the Go model node
// commits only the model output messages (see repairInvalidToolCalls,
// create_agent.go:4000-4008, for the documented counterpart divergence), so
// the port asserts the feedback where the mechanism actually delivers it: the
// retried invocation's transcript.
func TestStructuredOutputRetryPreservesMessages(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		weatherCall("1", map[string]any{"temperature": "invalid", "condition": "rainy"}),
		weatherCall("2", map[string]any{"temperature": 75.0, "condition": "rainy"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 1}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather in Seattle?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["temperature"] != 75.0 || structured["condition"] != "rainy" {
		t.Fatalf("expected structured_response temperature=75 condition=rainy, got %#v", state["structured_response"])
	}

	// The retried model call must have seen the corrective feedback.
	if len(model.invocations) != 2 {
		t.Fatalf("expected 2 model invocations (initial + retry), got %d", len(model.invocations))
	}
	retryCall := model.invocations[1]
	var feedback *messages.Message
	for i := range retryCall {
		if retryCall[i].Role == messages.RoleHuman {
			feedback = &retryCall[i]
		}
	}
	if feedback == nil {
		t.Fatalf("expected the retry feedback human message in the retried call, got %#v", retryCall)
	}
	if !strings.Contains(feedback.Content, "Error:") || !strings.Contains(feedback.Content, "Please try again") {
		t.Fatalf("expected the feedback to carry the error text, got %q", feedback.Content)
	}
}

// TestStructuredOutputRetryMultipleOutputsRetriedByMiddleware covers the
// multiple-structured-outputs variant of the middleware catch: Python's
// MultipleStructuredOutputsError (structured_output.py:43-59) is also a
// StructuredOutputError, so with handle_errors=False it raises from inside
// the chain (factory.py:1307-1315) and the same middleware retries it; the
// corrected single call commits.
func TestStructuredOutputRetryMultipleOutputsRetriedByMiddleware(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		{
			Role: messages.RoleAI,
			ToolCalls: []messages.ToolCall{
				{ID: "call_1", Name: "weather_schema", Args: map[string]any{"condition": "sunny"}},
				{ID: "call_2", Name: "weather_schema", Args: map[string]any{"condition": "rainy"}},
			},
		},
		weatherCall("call_3", map[string]any{"temperature": 72.5, "condition": "sunny"}),
	}}

	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))),
		WithAgentMiddleware(&structuredOutputRetryMiddleware{maxRetries: 1}),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("weather?")})
	if err != nil {
		t.Fatalf("expected the middleware retry to absorb the multiple-outputs error, got %v", err)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response condition=sunny, got %#v", state["structured_response"])
	}
	if len(model.invocations) != 2 {
		t.Fatalf("expected 2 model invocations (initial + retry), got %d", len(model.invocations))
	}
}
