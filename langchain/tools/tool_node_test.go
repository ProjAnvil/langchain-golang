package tools

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/langgraph/store"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// stubTool is a minimal Tool implementation for exercising validation paths
// that NewFunc refuses to construct (e.g. an empty name).
type stubTool struct{ name string }

func (s stubTool) Name() string        { return s.name }
func (s stubTool) Description() string { return "" }
func (s stubTool) ArgsSchema() schema.Schema {
	return schema.Object(nil)
}
func (s stubTool) Invoke(context.Context, map[string]any) (Result, error) {
	return Result{}, nil
}

func echoTool(t *testing.T, name string, fn func(context.Context, map[string]any) (Result, error)) Tool {
	t.Helper()
	// The test double declares the "x" field its callers pass; under Python's
	// pydantic validation (extra="forbid"), passing an undeclared field is an
	// error ToolMessage, so the schema must declare what these tests send.
	tool, err := NewFunc(name, "", schema.Object(map[string]schema.Schema{
		"x":    schema.String(""),
		"i":    schema.Integer(""),
		"note": schema.String(""),
	}), fn)
	if err != nil {
		t.Fatalf("NewFunc(%q) error = %v", name, err)
	}
	return tool
}

func aiMessageWithCalls(calls ...messages.ToolCall) messages.Message {
	msg := messages.AI("")
	msg.ToolCalls = calls
	return msg
}

func TestNewToolNodeValidation(t *testing.T) {
	if _, err := NewToolNode(nil); err == nil {
		t.Fatal("expected error for empty tool list")
	}
	if _, err := NewToolNode([]Tool{nil}); err == nil {
		t.Fatal("expected error for nil tool")
	}
	if _, err := NewToolNode([]Tool{stubTool{name: ""}}); err == nil {
		t.Fatal("expected error for empty tool name")
	}

	dup := echoTool(t, "same", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	if _, err := NewToolNode([]Tool{dup, dup}); err == nil {
		t.Fatal("expected error for duplicate tool name")
	}
}

// TestToolNodeToolNames pins ToolNames' contract: registration order is
// preserved (Python's tools_by_name is an insertion-ordered dict, and
// draw_graph lists it with list()), the result is a copy, and a mutation of
// the returned slice never feeds back into the node.
func TestToolNodeToolNames(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	upper := echoTool(t, "upper", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	node, err := NewToolNode([]Tool{upper, echo})
	if err != nil {
		t.Fatalf("NewToolNode: %v", err)
	}
	names := node.ToolNames()
	if len(names) != 2 || names[0] != "upper" || names[1] != "echo" {
		t.Fatalf("ToolNames() = %v, want [upper echo] (registration order)", names)
	}
	names[0] = "mutated"
	if got := node.ToolNames(); got[0] != "upper" {
		t.Fatalf("ToolNames() returned the backing slice: mutating the copy changed it to %v", got)
	}
}

func TestPendingToolCallsAndHasPendingToolCalls(t *testing.T) {
	if HasPendingToolCalls(nil) {
		t.Fatal("expected no pending tool calls for empty message list")
	}

	msgs := []messages.Message{
		messages.Human("hi"),
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "echo", Args: map[string]any{"x": "a"}}),
	}
	if !HasPendingToolCalls(msgs) {
		t.Fatal("expected pending tool calls")
	}
	calls := PendingToolCalls(msgs)
	if len(calls) != 1 || calls[0].Name != "echo" {
		t.Fatalf("PendingToolCalls() = %+v", calls)
	}

	// A later human message after the AI message shouldn't affect lookup
	// since we search from the end for the most recent AI message.
	msgs = append(msgs, messages.Tool("1", "result"), messages.AI("no calls here"))
	if HasPendingToolCalls(msgs) {
		t.Fatal("expected no pending tool calls once a later AI message has none")
	}
}

func TestToolNodeInvokeSuccess(t *testing.T) {
	echo := echoTool(t, "echo", func(_ context.Context, input map[string]any) (Result, error) {
		return Result{Content: fmt.Sprintf("got %v", input["x"])}, nil
	})
	node, err := NewToolNode([]Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "echo", Args: map[string]any{"x": "hello"}}),
	}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(results))
	}
	if results[0].Role != messages.RoleTool || results[0].ToolCallID != "1" || results[0].Name != "echo" {
		t.Fatalf("unexpected result message: %+v", results[0])
	}
	if results[0].Content != "got hello" {
		t.Fatalf("Content = %q", results[0].Content)
	}
	if results[0].ResponseMetadata["status"] == "error" {
		t.Fatalf("expected no error status, got %+v", results[0].ResponseMetadata)
	}
}

func TestToolNodeInvokeNoPendingCalls(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	node, err := NewToolNode([]Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	results, err := node.Invoke(t.Context(), []messages.Message{messages.Human("hi")}, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 0 {
		t.Fatalf("expected no results, got %+v", results)
	}
}

func TestToolNodeInvokeUnknownTool(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	node, err := NewToolNode([]Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "does-not-exist", Args: nil}),
	}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(results))
	}
	if results[0].ResponseMetadata["status"] != "error" {
		t.Fatalf("expected error status, got %+v", results[0].ResponseMetadata)
	}
	if results[0].Content == "" {
		t.Fatal("expected non-empty error content")
	}
}

func TestToolNodeInvokeErrorHandledByDefault(t *testing.T) {
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, errors.New("kaboom")
	})
	node, err := NewToolNode([]Tool{boom})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"}),
	}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v, want nil (error should be converted to a ToolMessage)", err)
	}
	if len(results) != 1 || results[0].ResponseMetadata["status"] != "error" {
		t.Fatalf("unexpected results: %+v", results)
	}
}

func TestToolNodeInvokeErrorPropagatesWhenUnhandled(t *testing.T) {
	sentinel := errors.New("kaboom")
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, sentinel
	})
	node, err := NewToolNode([]Tool{boom}, WithHandleToolErrors(func(error) (string, bool) {
		return "", false
	}))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"}),
	}
	_, err = node.Invoke(t.Context(), msgs, nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error to propagate, got %v", err)
	}
}

func TestToolNodeInvokeParallelPreservesOrder(t *testing.T) {
	var concurrent atomic.Int32
	var maxConcurrent atomic.Int32
	slow := echoTool(t, "slow", func(_ context.Context, input map[string]any) (Result, error) {
		n := concurrent.Add(1)
		for {
			old := maxConcurrent.Load()
			if n <= old || maxConcurrent.CompareAndSwap(old, n) {
				break
			}
		}
		defer concurrent.Add(-1)
		// Hold the slot briefly so concurrently dispatched calls actually
		// overlap; without this the assertion depends on scheduler luck.
		time.Sleep(10 * time.Millisecond)
		return Result{Content: fmt.Sprintf("%v", input["i"])}, nil
	})
	node, err := NewToolNode([]Tool{slow})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	var calls []messages.ToolCall
	for i := range 5 {
		calls = append(calls, messages.ToolCall{ID: fmt.Sprintf("%d", i), Name: "slow", Args: map[string]any{"i": i}})
	}
	msgs := []messages.Message{aiMessageWithCalls(calls...)}

	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 5 {
		t.Fatalf("expected 5 results, got %d", len(results))
	}
	for i, result := range results {
		if result.ToolCallID != fmt.Sprintf("%d", i) {
			t.Fatalf("result[%d].ToolCallID = %q, want in-order match", i, result.ToolCallID)
		}
		if result.Content != fmt.Sprintf("%d", i) {
			t.Fatalf("result[%d].Content = %q, want %q", i, result.Content, fmt.Sprintf("%d", i))
		}
	}
	if maxConcurrent.Load() < 2 {
		t.Fatalf("expected tool calls to run concurrently, max concurrent = %d", maxConcurrent.Load())
	}
}

// TestToolNodeErrorConvertedOutsideWrapChain pins the _run_one layering of
// error conversion (mirroring Python langgraph's `_run_one`, prebuilt/
// tool_node.py:1031): handleToolErrors is applied OUTSIDE the wrap chain, so
// a ToolCallWrapper observes the RAW tool error, and the node still converts
// it into an error ToolMessage afterwards. Today's behavior without a
// wrapper is unchanged (see TestToolNodeInvokeErrorHandledByDefault).
func TestToolNodeErrorConvertedOutsideWrapChain(t *testing.T) {
	sentinel := errors.New("kaboom")
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, sentinel
	})

	var sawRawError atomic.Bool
	node, err := NewToolNode([]Tool{boom}, WithToolCallWrapper(
		func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
			msg, err := next(ctx, req)
			if errors.Is(err, sentinel) {
				sawRawError.Store(true)
			}
			return msg, err
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"})}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v, want nil (raw error must still be converted at the runOne level)", err)
	}
	if !sawRawError.Load() {
		t.Fatal("expected the wrapper to observe the raw tool error before conversion")
	}
	if len(results) != 1 || results[0].ResponseMetadata["status"] != "error" {
		t.Fatalf("unexpected results: %+v, want one error-status ToolMessage", results)
	}
}

// TestToolNodeUnhandledToolErrorPropagatesUnconverted pins the
// UnhandledToolError contract: a ToolCallWrapper that explicitly declines to
// convert an error (mirroring Python's on_error returning None, tool_error.py)
// wraps it in *UnhandledToolError; the runOne-level conversion recognizes the
// sentinel and re-raises the ORIGINAL error without conversion, bypassing
// even the catch-all DefaultHandleToolErrors.
func TestToolNodeUnhandledToolErrorPropagatesUnconverted(t *testing.T) {
	sentinel := errors.New("declined")
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, sentinel
	})
	node, err := NewToolNode([]Tool{boom}, WithToolCallWrapper(
		func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
			msg, err := next(ctx, req)
			if err != nil {
				return messages.Message{}, &UnhandledToolError{Err: err}
			}
			return msg, nil
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"})}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected the ORIGINAL error to propagate unconverted, got err=%v results=%+v", err, results)
	}
	var unhandled *UnhandledToolError
	if errors.As(err, &unhandled) {
		t.Fatalf("the sentinel itself must not leak to the caller, got %T", err)
	}
}

// TestToolNodeUnhandledToolErrorStripsNestedSentinels covers two wrappers
// both declining (two error middlewares composed): the sentinels nest
// (&UnhandledToolError{&UnhandledToolError{...}}), and runOne must strip
// them fully so the ORIGINAL error — and never a sentinel — reaches the
// caller, mirroring Python's bare `raise` of the original exception.
func TestToolNodeUnhandledToolErrorStripsNestedSentinels(t *testing.T) {
	sentinel := errors.New("declined twice")
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, sentinel
	})
	node, err := NewToolNode([]Tool{boom}, WithToolCallWrapper(
		// An outer wrapper declining an error an inner wrapper already
		// declined: the outer sentinel wraps the inner sentinel.
		func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
			msg, err := next(ctx, req)
			if err != nil {
				return messages.Message{}, &UnhandledToolError{Err: &UnhandledToolError{Err: err}}
			}
			return msg, nil
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"})}
	_, err = node.Invoke(t.Context(), msgs, nil)
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected the ORIGINAL error after stripping nested sentinels, got %v", err)
	}
	var unhandled *UnhandledToolError
	if errors.As(err, &unhandled) {
		t.Fatalf("no sentinel may leak past runOne, got %T: %v", err, err)
	}
}

func TestToolNodeWithToolCallWrapper(t *testing.T) {
	echo := echoTool(t, "echo", func(_ context.Context, input map[string]any) (Result, error) {
		return Result{Content: fmt.Sprintf("%v", input["x"])}, nil
	})

	var wrapperCalls atomic.Int32
	node, err := NewToolNode([]Tool{echo}, WithToolCallWrapper(
		func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
			wrapperCalls.Add(1)
			modified := req.ToolCall
			modified.Args = map[string]any{"x": "wrapped"}
			return next(ctx, ToolCallRequest{ToolCall: modified, Tool: req.Tool, State: req.State})
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "echo", Args: map[string]any{"x": "original"}}),
	}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 1 || results[0].Content != "wrapped" {
		t.Fatalf("expected wrapper to modify args, got %+v", results)
	}
	if wrapperCalls.Load() != 1 {
		t.Fatalf("expected wrapper to be called once, got %d", wrapperCalls.Load())
	}
}

func TestToolNodeWithToolCallWrapperShortCircuit(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		t.Fatal("tool should not be invoked when wrapper short-circuits")
		return Result{}, nil
	})
	node, err := NewToolNode([]Tool{echo}, WithToolCallWrapper(
		func(_ context.Context, req ToolCallRequest, _ ToolHandler) (messages.Message, error) {
			msg := messages.Tool(req.ToolCall.ID, "cached")
			msg.Name = req.ToolCall.Name
			return msg, nil
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "echo"})}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if len(results) != 1 || results[0].Content != "cached" {
		t.Fatalf("expected cached short-circuit result, got %+v", results)
	}
}

func TestToolNodeAppendToolResults(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{Content: "ok"}, nil
	})
	node, err := NewToolNode([]Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		messages.Human("hi"),
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "echo"}),
	}
	out, err := node.AppendToolResults(t.Context(), msgs)
	if err != nil {
		t.Fatalf("AppendToolResults() error = %v", err)
	}
	if len(out) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(out))
	}
	if out[2].Role != messages.RoleTool || out[2].Content != "ok" {
		t.Fatalf("unexpected appended message: %+v", out[2])
	}

	// No pending calls: input returned unchanged.
	noCalls := []messages.Message{messages.Human("hi"), messages.AI("done")}
	out2, err := node.AppendToolResults(t.Context(), noCalls)
	if err != nil {
		t.Fatalf("AppendToolResults() error = %v", err)
	}
	if len(out2) != 2 {
		t.Fatalf("expected unchanged 2 messages, got %d", len(out2))
	}
}

func TestToolNodeToolsByName(t *testing.T) {
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	node, err := NewToolNode([]Tool{echo})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	byName := node.ToolsByName()
	if len(byName) != 1 || byName["echo"] == nil {
		t.Fatalf("ToolsByName() = %+v", byName)
	}
	// Mutating the returned map must not affect the node.
	delete(byName, "echo")
	if _, ok := node.ToolsByName()["echo"]; !ok {
		t.Fatal("expected ToolsByName() to return a defensive copy")
	}
}

func TestInvokeToolCallsFullSurfacesCommandArtifact(t *testing.T) {
	cmd := &types.Command{Update: map[string]any{"routed": true}, Goto: []any{"done"}}
	navigator := echoTool(t, "navigate", func(context.Context, map[string]any) (Result, error) {
		return Result{Content: "navigated", Artifact: cmd}, nil
	})
	plain := echoTool(t, "plain", func(context.Context, map[string]any) (Result, error) {
		// A non-Command artifact is ignored, matching InvokeToolCalls.
		return Result{Content: "plain", Artifact: 42}, nil
	})
	node, err := NewToolNode([]Tool{navigator, plain})
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	calls := []messages.ToolCall{
		{ID: "1", Name: "navigate", Args: map[string]any{}},
		{ID: "2", Name: "plain", Args: map[string]any{}},
	}
	outcomes, err := node.InvokeToolCallsFull(t.Context(), calls, nil)
	if err != nil {
		t.Fatalf("InvokeToolCallsFull() error = %v", err)
	}
	if len(outcomes) != 2 {
		t.Fatalf("expected 2 outcomes, got %d", len(outcomes))
	}
	if outcomes[0].Message.Content != "navigated" || outcomes[0].Command != cmd {
		t.Fatalf("outcomes[0] = %+v, want the navigated message with its command", outcomes[0])
	}
	if outcomes[1].Message.Content != "plain" || outcomes[1].Command != nil {
		t.Fatalf("outcomes[1] = %+v, want the plain message with no command", outcomes[1])
	}

	// InvokeToolCalls discards commands but returns the same messages.
	msgs, err := node.InvokeToolCalls(t.Context(), calls, nil)
	if err != nil {
		t.Fatalf("InvokeToolCalls() error = %v", err)
	}
	if len(msgs) != 2 || msgs[0].Content != "navigated" || msgs[1].Content != "plain" {
		t.Fatalf("InvokeToolCalls() = %+v", msgs)
	}
}

func TestInvokeToolCallsFullWithWrapper(t *testing.T) {
	cmd := &types.Command{Goto: []any{"done"}}
	navigator := echoTool(t, "navigate", func(context.Context, map[string]any) (Result, error) {
		return Result{Content: "navigated", Artifact: cmd}, nil
	})

	// A wrapper that delegates to next still surfaces the tool's command.
	node, err := NewToolNode([]Tool{navigator}, WithToolCallWrapper(
		func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
			return next(ctx, req)
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	calls := []messages.ToolCall{{ID: "1", Name: "navigate", Args: map[string]any{}}}
	outcomes, err := node.InvokeToolCallsFull(t.Context(), calls, nil)
	if err != nil {
		t.Fatalf("InvokeToolCallsFull() error = %v", err)
	}
	if outcomes[0].Command != cmd {
		t.Fatalf("outcomes[0].Command = %v, want the command captured through the wrapper", outcomes[0].Command)
	}

	// A wrapper that short-circuits without calling next yields no command.
	node, err = NewToolNode([]Tool{navigator}, WithToolCallWrapper(
		func(_ context.Context, req ToolCallRequest, _ ToolHandler) (messages.Message, error) {
			return messages.Tool(req.ToolCall.ID, "short-circuited"), nil
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	outcomes, err = node.InvokeToolCallsFull(t.Context(), calls, nil)
	if err != nil {
		t.Fatalf("InvokeToolCallsFull() error = %v", err)
	}
	if outcomes[0].Message.Content != "short-circuited" || outcomes[0].Command != nil {
		t.Fatalf("outcomes[0] = %+v, want the short-circuit message with no command", outcomes[0])
	}
}

func TestNewToolNodeNilErrorHandlerFallsBackToDefault(t *testing.T) {
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, errors.New("kaboom")
	})
	// A nil handler must be replaced with DefaultHandleToolErrors, so tool
	// errors are converted into error ToolMessages instead of propagating.
	node, err := NewToolNode([]Tool{boom}, WithHandleToolErrors(nil))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"})}
	results, err := node.Invoke(t.Context(), msgs, nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v, want nil (nil handler should fall back to the default)", err)
	}
	want, _ := DefaultHandleToolErrors(errors.New("kaboom"))
	if len(results) != 1 || results[0].Content != want || results[0].ResponseMetadata["status"] != "error" {
		t.Fatalf("unexpected results: %+v, want default-handled error message %q", results, want)
	}
}

func TestToolNodeAppendToolResultsErrorPropagates(t *testing.T) {
	sentinel := errors.New("kaboom")
	boom := echoTool(t, "boom", func(context.Context, map[string]any) (Result, error) {
		return Result{}, sentinel
	})
	node, err := NewToolNode([]Tool{boom}, WithHandleToolErrors(func(error) (string, bool) {
		return "", false
	}))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}

	msgs := []messages.Message{
		messages.Human("hi"),
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "boom"}),
	}
	out, err := node.AppendToolResults(t.Context(), msgs)
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error to propagate, got %v", err)
	}
	if out != nil {
		t.Fatalf("expected nil output on error, got %+v", out)
	}
}

func TestToolNodeWithToolNodeStore(t *testing.T) {
	s := store.NewInMemoryStore()
	echo := echoTool(t, "echo", func(context.Context, map[string]any) (Result, error) {
		return Result{Content: "ok"}, nil
	})

	// Capture the Store seen by the wrapper on each request.
	var sawStore, sawNilStore atomic.Int32
	capture := func(ctx context.Context, req ToolCallRequest, next ToolHandler) (messages.Message, error) {
		if req.Store != nil {
			sawStore.Add(1)
		} else {
			sawNilStore.Add(1)
		}
		return next(ctx, req)
	}

	node, err := NewToolNode([]Tool{echo}, WithToolNodeStore(s), WithToolCallWrapper(capture))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	calls := []messages.ToolCall{{ID: "1", Name: "echo"}}
	outcomes, err := node.InvokeToolCallsFull(t.Context(), calls, nil)
	if err != nil {
		t.Fatalf("InvokeToolCallsFull() error = %v", err)
	}
	if outcomes[0].Message.Content != "ok" {
		t.Fatalf("outcomes[0].Message.Content = %q, want %q", outcomes[0].Message.Content, "ok")
	}
	if sawStore.Load() != 1 || sawNilStore.Load() != 0 {
		t.Fatalf("expected store on the request, sawStore=%d sawNilStore=%d", sawStore.Load(), sawNilStore.Load())
	}

	// Without WithToolNodeStore the request's Store stays nil.
	node, err = NewToolNode([]Tool{echo}, WithToolCallWrapper(capture))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	if _, err := node.InvokeToolCalls(t.Context(), calls, nil); err != nil {
		t.Fatalf("InvokeToolCalls() error = %v", err)
	}
	if sawStore.Load() != 1 || sawNilStore.Load() != 1 {
		t.Fatalf("expected nil store without WithToolNodeStore, sawStore=%d sawNilStore=%d", sawStore.Load(), sawNilStore.Load())
	}
}

// customToolOutput is a ToolOutput-marked artifact that is not a
// *types.Command: it must be ignored, not mistaken for a command.
type customToolOutput struct{ marker string }

func (customToolOutput) IsToolOutput() bool { return true }

// Mirrors the recognition half of Python's ToolOutputMixin contract: only
// marked artifacts are considered direct tool outputs, and only *types.Command
// is surfaced as a command (test_tool_node.py::test_tool_node_command
// exercises the Python equivalent end to end).
func TestCommandFromArtifactToolOutputGate(t *testing.T) {
	cmd := &types.Command{Update: map[string]any{"k": "v"}}
	if got := commandFromArtifact(cmd); got != cmd {
		t.Errorf("commandFromArtifact(*Command) = %v, want the command itself", got)
	}
	if got := commandFromArtifact(customToolOutput{marker: "x"}); got != nil {
		t.Errorf("commandFromArtifact(customToolOutput) = %v, want nil (marked but not a Command)", got)
	}
	if got := commandFromArtifact("plain"); got != nil {
		t.Errorf("commandFromArtifact(string) = %v, want nil (unmarked)", got)
	}
	if got := commandFromArtifact(nil); got != nil {
		t.Errorf("commandFromArtifact(nil) = %v, want nil", got)
	}
}

// Mirrors libs/prebuilt/tests/test_on_tool_call.py's override cases (#9730):
// a wrapper builds a new request; the original stays unchanged and the
// overridden state reaches the tool through the wrapper.
func TestToolCallRequestOverrideCopiesRequest(t *testing.T) {
	original := ToolCallRequest{
		ToolCall: messages.ToolCall{ID: "call_1", Name: "add", Args: map[string]any{"a": 1}},
		State:    map[string]any{"note": "old"},
	}
	updated := original.Override(
		WithToolCall(messages.ToolCall{ID: "call_2", Name: "multiply", Args: map[string]any{"a": 2}}),
		WithState(map[string]any{"note": "new"}),
	)
	if updated.ToolCall.ID != "call_2" || updated.ToolCall.Name != "multiply" {
		t.Fatalf("overridden call = %+v", updated.ToolCall)
	}
	if updated.State["note"] != "new" {
		t.Fatalf("overridden state = %v", updated.State)
	}
	if original.ToolCall.ID != "call_1" || original.State["note"] != "old" {
		t.Fatalf("original mutated: %+v", original)
	}
	updated.ToolCall.Args["a"] = 99
	updated.State["note"] = "changed"
	if original.ToolCall.Args["a"] != 1 || original.State["note"] != "old" {
		t.Fatal("override shares maps with the original")
	}
}

func TestToolCallRequestOverrideClonesMapsByDefault(t *testing.T) {
	original := ToolCallRequest{
		ToolCall: messages.ToolCall{ID: "call_1", Name: "add", Args: map[string]any{"a": 1}},
		State:    map[string]any{"note": "old"},
	}
	updated := original.Override()
	updated.ToolCall.Args["a"] = 2
	updated.State["note"] = "new"
	if original.ToolCall.Args["a"] != 1 || original.State["note"] != "old" {
		t.Fatalf("override shares nested maps with original: %+v", original)
	}
}

func TestWrapperStateOverrideReachesTool(t *testing.T) {
	readNote := echoTool(t, "read_note", func(_ context.Context, args map[string]any) (Result, error) {
		return Result{Content: fmt.Sprint(args["note"])}, nil
	})
	node, err := NewToolNode([]Tool{readNote}, WithToolCallWrapper(
		func(_ context.Context, request ToolCallRequest, next ToolHandler) (messages.Message, error) {
			note := request.State["note"]
			modified := request.Override(WithState(map[string]any{"note": "new"}))
			modified.ToolCall.Args = map[string]any{"note": note}
			return next(context.Background(), modified)
		},
	))
	if err != nil {
		t.Fatalf("NewToolNode() error = %v", err)
	}
	state := map[string]any{"note": "old"}
	out, err := node.InvokeToolCalls(t.Context(),
		[]messages.ToolCall{{ID: "call_1", Name: "read_note", Args: map[string]any{}}}, state)
	if err != nil {
		t.Fatalf("InvokeToolCalls() error = %v", err)
	}
	if len(out) != 1 || out[0].Content != "old" {
		t.Fatalf("tool output = %+v, want old state value", out)
	}
}

// TestToolNodeCarriesDataArtifact locks the artifact channel (Python
// ToolMessage.artifact, base.py:1421-1427, test_tools.py:1789): a tool
// returning a non-Command artifact keeps it on the ToolMessage, while a
// *types.Command artifact still routes to control flow and leaves the
// message artifact-free.
func TestToolNodeCarriesDataArtifact(t *testing.T) {
	payload := map[string]any{"rows": 3}
	dataTool := echoTool(t, "data", func(_ context.Context, _ map[string]any) (Result, error) {
		return Result{Content: "done", Artifact: payload}, nil
	})
	node, err := NewToolNode([]Tool{dataTool})
	if err != nil {
		t.Fatalf("NewToolNode: %v", err)
	}
	out, err := node.Invoke(t.Context(), []messages.Message{
		aiMessageWithCalls(messages.ToolCall{ID: "1", Name: "data", Args: map[string]any{"x": "a"}}),
	}, nil)
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if len(out) != 1 || out[0].Artifact == nil {
		t.Fatalf("artifact must ride the ToolMessage: %+v", out)
	}
	if got, _ := out[0].Artifact.(map[string]any); got["rows"] != 3 {
		t.Fatalf("artifact = %#v", out[0].Artifact)
	}
}
