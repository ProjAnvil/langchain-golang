// Package tools re-exports langchain_core's tool types for v1 (see tools.go)
// and implements a Go-idiomatic equivalent of Python's
// `langchain.tools.ToolNode` (backed by langgraph's `ToolNode` under the
// hood) in this file.
//
// Scope note: Python's `ToolNode` is a `langgraph` graph node that operates
// on arbitrary graph state, supports `Command`-based control flow returned by
// tools, `Send`-based distributed dispatch, and reflection-based
// `InjectedState`/`InjectedStore`/`ToolRuntime` argument injection. langgraph
// is not vendored in this Go port (see migration_plan/core-v1-migration-todo.md),
// so this ToolNode instead operates directly on a `[]messages.Message` slice:
// it finds the tool calls attached to the most recent AI message, executes
// them (concurrently, matching Python's default parallel execution), and
// returns the resulting tool messages. It does not support Send-based
// dispatch or reflection-based state/store injection; tools that need
// read-only access to conversation state can receive it explicitly via
// ToolCallRequest.State. Command-based control flow is surfaced (but not
// acted on) via InvokeToolCallsFull: a tool places a *types.Command in its
// Result.Artifact and the caller — e.g. langgraph/prebuilt.ToolNode — applies
// it to graph state.
package tools

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/langgraph/store"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// ToolCallRequest is passed to a ToolCallWrapper, mirroring Python's
// `ToolCallRequest` dataclass (minus the `runtime` field, since this port has
// no langgraph runtime to attach).
type ToolCallRequest struct {
	// ToolCall is the tool call requested by the model.
	ToolCall messages.ToolCall
	// Tool is the registered Tool instance, or nil if ToolCall.Name is not
	// registered with the ToolNode. Wrappers may inspect this to
	// short-circuit unregistered calls before validation occurs.
	Tool Tool
	// State is optional read-only context (e.g. conversation state) threaded
	// through from the caller of InvokeToolCalls/AppendToolResults.
	State map[string]any
	// Store is the agent's cross-thread semantic store (Python's
	// `InjectedStore` / langgraph BaseStore), populated when the ToolNode was
	// built via WithToolNodeStore (i.e. the agent was configured with
	// WithAgentStore). nil when no store is configured. Go has no
	// annotation-based InjectedStore, so tools read it explicitly.
	Store store.Store
}

// ToolCallRequestOption changes one field of a ToolCallRequest copy.
type ToolCallRequestOption func(*ToolCallRequest)

// WithToolCall replaces the tool call in a ToolCallRequest override.
func WithToolCall(call messages.ToolCall) ToolCallRequestOption {
	return func(r *ToolCallRequest) { r.ToolCall = call }
}

// WithState replaces the state in a ToolCallRequest override. The copy handed
// to tools carries this state, matching Python's override(state=...) which
// updates both request.state and runtime.state (#9730).
func WithState(state map[string]any) ToolCallRequestOption {
	return func(r *ToolCallRequest) { r.State = state }
}

// Override returns a copy of the request with the given fields replaced.
// The receiver never changes. Python's immutable dataclasses.replace pattern.
func (r ToolCallRequest) Override(opts ...ToolCallRequestOption) ToolCallRequest {
	out := r
	out.State = maps.Clone(r.State)
	out.ToolCall.Args = maps.Clone(r.ToolCall.Args)
	for _, opt := range opts {
		opt(&out)
	}
	return out
}

// ToolHandler executes a single tool call and returns the resulting message.
type ToolHandler func(context.Context, ToolCallRequest) (messages.Message, error)

// ToolCallWrapper lets middleware intercept execution of a single tool call,
// mirroring Python's `wrap_tool_call`. It receives the request and a `next`
// callable that performs (or continues) execution; `next` may be invoked
// zero, one, or multiple times (e.g. for retries), matching the documented
// Python contract.
type ToolCallWrapper func(context.Context, ToolCallRequest, ToolHandler) (messages.Message, error)

// HandleToolErrors converts a tool execution error into ToolMessage content.
// It returns (content, true) if the error should be converted into an error
// ToolMessage, or ("", false) if the error should instead propagate out of
// Invoke/InvokeToolCalls. The conversion is applied by runOne, OUTSIDE the
// ToolCallWrapper chain (mirroring Python's ToolNode._run_one), so wrappers
// observe raw tool errors.
type HandleToolErrors func(error) (string, bool)

// DefaultHandleToolErrors mirrors Python's `handle_tool_errors=True` mode: it
// catches every error and formats it with a generic template. Python's actual
// default additionally distinguishes tool *invocation* errors (invalid
// arguments) from tool *execution* errors (re-raised); Go's core/tools does
// not expose that distinction uniformly, so this simpler catch-all default is
// used instead (see DIVERGENCES.md, "Default tool-error handling stays
// catch-all"). Callers that need the stricter behavior can supply their own
// HandleToolErrors via WithHandleToolErrors, or opt in per-error through
// agents/middleware.ToolErrorMiddleware.
func DefaultHandleToolErrors(err error) (string, bool) {
	return fmt.Sprintf("Error: %v\n Please fix your mistakes.", err), true
}

// UnhandledToolError marks a tool error that a ToolCallWrapper explicitly
// declined to convert into an error ToolMessage — the Go analog of Python's
// ToolErrorMiddleware.on_error returning None (langchain/agents/middleware/
// tool_error.py), where the exception propagates and the run fails. The
// ToolNode's runOne-level error conversion recognizes the sentinel and
// re-raises the wrapped Err WITHOUT conversion, bypassing even the catch-all
// DefaultHandleToolErrors. Wrap middleware that decline an error return it
// wrapped in this type. Detection at the conversion point is deep
// (errors.As), but only DIRECT UnhandledToolError layers are stripped: a
// sentinel further wrapped in %w context by another middleware survives in
// the error chain past runOne (deep errors.Is/As still find it), and a
// degenerate sentinel with a nil Err propagates as itself.
type UnhandledToolError struct {
	// Err is the original tool error the wrapper declined to convert.
	Err error
}

// Error renders the sentinel, including the wrapped error when present.
func (e *UnhandledToolError) Error() string {
	if e.Err == nil {
		return "tools: unhandled tool error"
	}
	return fmt.Sprintf("tools: unhandled tool error: %v", e.Err)
}

// Unwrap exposes the original error so errors.Is/As chain through the
// sentinel while it travels through the remainder of the wrap chain.
func (e *UnhandledToolError) Unwrap() error { return e.Err }

// ToolCallOutcome is the full result of executing a single tool call: the
// resulting message plus, when the tool signaled graph control flow by
// placing a *types.Command in its Result.Artifact, that command. It is
// returned by InvokeToolCallsFull; InvokeToolCalls discards the Command half.
type ToolCallOutcome struct {
	// Message is the ToolMessage produced for the call (including handled
	// error messages).
	Message messages.Message
	// Command is the graph command the tool returned via Result.Artifact, or
	// nil if the tool returned no command.
	Command *types.Command
}

// ToolNode executes tool calls requested by a model, mirroring the core
// execution behavior of Python's `langchain.tools.ToolNode`. See the package
// doc comment for what is intentionally out of scope.
type ToolNode struct {
	byName map[string]Tool
	// names is the registered tool names in toolList order — the Go analog
	// of Python's insertion-ordered tools_by_name dict, listed by ToolNames
	// (graph export shows it as `__tools` node metadata, #9449).
	names            []string
	handleToolErrors HandleToolErrors
	wrap             ToolCallWrapper
	store            store.Store
}

// ToolNodeOption configures a ToolNode constructed by NewToolNode.
type ToolNodeOption func(*ToolNode)

// WithHandleToolErrors overrides the default tool error handling strategy.
func WithHandleToolErrors(handler HandleToolErrors) ToolNodeOption {
	return func(n *ToolNode) { n.handleToolErrors = handler }
}

// WithToolCallWrapper installs a ToolCallWrapper invoked around every tool
// call, mirroring Python's `wrap_tool_call` constructor argument.
func WithToolCallWrapper(wrap ToolCallWrapper) ToolNodeOption {
	return func(n *ToolNode) { n.wrap = wrap }
}

// WithToolNodeStore installs the agent's cross-thread semantic store
// (langgraph BaseStore), mirroring Python's `InjectedStore` plumbing (Go has
// no annotation-based injection, so the store is surfaced explicitly on each
// ToolCallRequest.Store). When non-nil, the ToolNode populates Store on every
// request it builds.
func WithToolNodeStore(s store.Store) ToolNodeOption {
	return func(n *ToolNode) { n.store = s }
}

// NewToolNode builds a ToolNode over toolList. Tool names must be unique and
// non-empty, and toolList must not be empty, mirroring the expectation that a
// ToolNode always has at least one tool to dispatch to.
func NewToolNode(toolList []Tool, opts ...ToolNodeOption) (*ToolNode, error) {
	if len(toolList) == 0 {
		return nil, fmt.Errorf("tool_node: at least one tool is required")
	}
	byName := make(map[string]Tool, len(toolList))
	names := make([]string, 0, len(toolList))
	for _, t := range toolList {
		if t == nil {
			return nil, fmt.Errorf("tool_node: tool must not be nil")
		}
		name := t.Name()
		if name == "" {
			return nil, fmt.Errorf("tool_node: tool name must not be empty")
		}
		if _, exists := byName[name]; exists {
			return nil, fmt.Errorf("tool_node: duplicate tool name %q", name)
		}
		byName[name] = t
		names = append(names, name)
	}

	n := &ToolNode{byName: byName, names: names, handleToolErrors: DefaultHandleToolErrors}
	for _, opt := range opts {
		opt(n)
	}
	if n.handleToolErrors == nil {
		n.handleToolErrors = DefaultHandleToolErrors
	}
	return n, nil
}

// ToolsByName returns a copy of the registered tools keyed by name.
func (n *ToolNode) ToolsByName() map[string]Tool {
	out := make(map[string]Tool, len(n.byName))
	maps.Copy(out, n.byName)
	return out
}

// ToolNames returns the registered tool names in registration order, the Go
// analog of Python's `list(tools_by_name)`. Graph export lists these as a
// node's `__tools` metadata (langgraph #9449), so deep agents show which
// tools their tools node runs. The result is a copy.
func (n *ToolNode) ToolNames() []string {
	return slices.Clone(n.names)
}

// PendingToolCalls returns the tool calls attached to the most recent AI
// message in msgs (searching from the end), or nil if no AI message with
// tool calls is found. This mirrors the state inspection performed by
// Python's `tools_condition` routing helper.
func PendingToolCalls(msgs []messages.Message) []messages.ToolCall {
	for _, msg := range slices.Backward(msgs) {
		if msg.Role == messages.RoleAI {
			return msg.ToolCalls
		}
	}
	return nil
}

// HasPendingToolCalls reports whether the most recent AI message in msgs has
// tool calls to execute. It is the Go equivalent of Python's
// `tools_condition`, which routes to `"tools"` or `"__end__"`.
func HasPendingToolCalls(msgs []messages.Message) bool {
	return len(PendingToolCalls(msgs)) > 0
}

// Invoke executes the tool calls attached to the most recent AI message in
// msgs and returns the resulting tool messages, in call order. It returns an
// empty, non-nil slice if there are no pending tool calls. state is optional
// and is threaded through to every ToolCallRequest.State.
func (n *ToolNode) Invoke(ctx context.Context, msgs []messages.Message, state map[string]any) ([]messages.Message, error) {
	return n.InvokeToolCalls(ctx, PendingToolCalls(msgs), state)
}

// AppendToolResults executes the tool calls attached to the most recent AI
// message in msgs and returns msgs with the resulting tool messages appended,
// mirroring the typical `{"messages": [...]}` graph-state update Python's
// ToolNode produces for dict-shaped state. It returns msgs unchanged (same
// backing data, not copied) if there are no pending tool calls.
func (n *ToolNode) AppendToolResults(ctx context.Context, msgs []messages.Message) ([]messages.Message, error) {
	calls := PendingToolCalls(msgs)
	if len(calls) == 0 {
		return msgs, nil
	}
	results, err := n.InvokeToolCalls(ctx, calls, nil)
	if err != nil {
		return nil, err
	}
	out := make([]messages.Message, 0, len(msgs)+len(results))
	out = append(out, msgs...)
	out = append(out, results...)
	return out, nil
}

// InvokeToolCalls executes calls concurrently, matching Python ToolNode's
// default parallel execution, and returns one ToolMessage per call in the
// same order as calls. state is passed through to every ToolCallRequest.State
// and may be nil.
//
// If any call's HandleToolErrors declines to handle its error (returns
// handled=false), InvokeToolCalls returns that error; results for other,
// still-running calls are discarded, matching the "let it propagate" contract
// Python uses when `handle_tool_errors` does not cover the raised exception.
//
// Commands a tool signals via Result.Artifact (see InvokeToolCallsFull) are
// discarded here; use InvokeToolCallsFull to observe them.
func (n *ToolNode) InvokeToolCalls(ctx context.Context, calls []messages.ToolCall, state map[string]any) ([]messages.Message, error) {
	outcomes, err := n.InvokeToolCallsFull(ctx, calls, state)
	if err != nil {
		return nil, err
	}
	results := make([]messages.Message, len(outcomes))
	for i, outcome := range outcomes {
		results[i] = outcome.Message
	}
	return results, nil
}

// InvokeToolCallsFull is InvokeToolCalls with the full per-call outcome: in
// addition to the result message, it surfaces the *types.Command a tool
// placed in its Result.Artifact (the Go port's convention for a tool
// signaling graph control flow, used by langgraph/prebuilt.ToolNode). An
// Artifact of any other type is ignored, matching InvokeToolCalls.
//
// Execution, error handling, wrappers, and store plumbing are exactly those
// of InvokeToolCalls. Two wrapper interactions are worth noting: a
// ToolCallWrapper that short-circuits a call without invoking `next` yields
// no Command (the tool never ran), and a wrapper that invokes `next` more
// than once (e.g. retries) keeps the Command of the last invocation.
func (n *ToolNode) InvokeToolCallsFull(ctx context.Context, calls []messages.ToolCall, state map[string]any) ([]ToolCallOutcome, error) {
	// Bounded fan-out via the shared batch engine; tool calls in one AI
	// message are provider calls too, so they get the same default
	// concurrency ceiling as model batches (runnables.ParallelMap).
	outcomes, err := runnables.ParallelMap(ctx, runnables.Config{}, calls, func(ctx context.Context, call messages.ToolCall) (ToolCallOutcome, error) {
		return n.runOne(withToolCallIDTags(ctx, call.ID), call, state)
	})
	if err != nil {
		// A graph interrupt raised inside a worker goroutine (a
		// wrap_tool_call middleware pausing per call, an MCP elicitation
		// inside a tool) cannot unwind through ParallelMap into the graph
		// executor's recover, which lives on the node's goroutine.
		// runOne forwards it as an interruptEscape error; re-panic the
		// original GraphInterrupt here, inside the recovered stack, so the
		// run pauses exactly as a node-body interrupt does.
		var escape *interruptEscape
		if errors.As(err, &escape) {
			panic(escape.interrupt)
		}
		return nil, err
	}
	return outcomes, nil
}

// interruptEscape carries a GraphInterrupt out of a ParallelMap worker as
// an error, so InvokeToolCallsFull can re-panic it on the node's own
// goroutine where the graph executor recovers it.
type interruptEscape struct {
	interrupt *types.GraphInterrupt
}

func (e *interruptEscape) Error() string {
	return "graph interrupt escaped a tool-call goroutine"
}

// lcToolCallIDMetadataKey names the tool call in the metadata of every run
// the call traces (langchain PR #10192, Python's `_configs_for_tool_calls`
// config metadata): the runs a tool traces show which call produced them, and
// a graph the tool runs inherits the metadata. A call without an ID carries
// the empty-string value (Python's None), which metadata readers treat as
// absent.
const lcToolCallIDMetadataKey = "lc_tool_call_id"

// withToolCallIDTags stamps the call's id into the context's callbacks
// manager metadata, so the tool's own lifecycle events and every run it
// invokes carry `lc_tool_call_id` (langchain PR #10192: ToolNode names the
// tool call in the config it runs each tool with — each call gets its own
// config whose metadata names it).
//
// The Go port rides the context-bound manager rather than a per-call
// RunnableConfig because langchain/tools fans the calls out through
// runnables.ParallelMap, which gives workers no per-item config; the manager
// is the context carrier every traced surface already reads (the tool events
// below, and a graph the tool invokes inherits the manager through the node
// task context). A context without a live manager is returned unchanged —
// there is no surface to name the call on. Divergence: Python's checkpointers
// copy config metadata into each checkpoint, so a subgraph's checkpoints name
// the call too; Go's checkpoint.Metadata has no run-metadata field
// (checkpoint.go:67-88), so only the tracing surface carries the key here.
func withToolCallIDTags(ctx context.Context, callID string) context.Context {
	manager, ok := callbacks.ManagerFromContext(ctx)
	if !ok || manager.Empty() {
		return ctx
	}
	return callbacks.ContextWithManager(ctx, manager.WithMetadata(map[string]any{lcToolCallIDMetadataKey: callID}))
}

func (n *ToolNode) runOne(ctx context.Context, call messages.ToolCall, state map[string]any) (ToolCallOutcome, error) {
	request := ToolCallRequest{ToolCall: call, Tool: n.byName[call.Name], State: state}
	if n.store != nil {
		request.Store = n.store
	}
	emitToolEvent(ctx, callbacks.EventToolStart, request, nil, nil)
	if n.wrap != nil {
		// The wrapper contract is message-only, so the Command is captured
		// from the innermost execute call(s) the wrapper delegates to.
		var cmd *types.Command
		next := func(ctx context.Context, req ToolCallRequest) (messages.Message, error) {
			// A WrapToolCall hook may have replaced the call (HITL edit
			// substitution, Python #40463): re-resolve the tool when the
			// edited name binds a different one than the model produced. An
			// edited name that binds nothing fails loudly — mirroring
			// Python's ValueError in _apply_edit — rather than degrading to
			// the generic invalid-tool ToolMessage.
			if req.ToolCall.Name != call.Name {
				req.Tool = n.byName[req.ToolCall.Name]
				if req.Tool == nil {
					return messages.Message{}, fmt.Errorf(
						"reviewer edited tool call %q to %q, which is not an available tool. Available tools: %v",
						call.ID, req.ToolCall.Name, n.toolNames())
				}
			}
			outcome, err := n.execute(ctx, req)
			if err == nil {
				cmd = outcome.Command
			}
			return outcome.Message, err
		}
		msg, err := func() (msg messages.Message, err error) {
			// A graph interrupt raised inside the wrap chain (per-call HITL
			// pausing, an MCP elicitation) cannot unwind through the
			// ParallelMap worker goroutine into the graph executor's
			// recover; forward it as an interruptEscape error so
			// InvokeToolCallsFull re-panics it on the node's goroutine.
			defer func() {
				if r := recover(); r != nil {
					if gi, ok := r.(*types.GraphInterrupt); ok {
						err = &interruptEscape{interrupt: gi}
						return
					}
					panic(r)
				}
			}()
			return n.wrap(ctx, request, next)
		}()
		if err != nil {
			// A forwarded interrupt is control flow, not a tool failure:
			// it must pass through untouched so InvokeToolCallsFull can
			// re-panic it on the node's goroutine.
			var escape *interruptEscape
			if errors.As(err, &escape) {
				return ToolCallOutcome{}, err
			}
			// Error handling mirrors the except block of Python's _run_one
			// (langgraph/prebuilt/tool_node.py:1031+): the wrap chain saw the
			// raw error, and conversion happens here — outside it.
			emitToolEvent(ctx, callbacks.EventToolError, request, err, nil)
			return n.convertToolError(call, err)
		}
		outcome := ToolCallOutcome{Message: msg, Command: cmd}
		emitToolEvent(ctx, callbacks.EventToolEnd, request, nil, outcome.Message)
		return outcome, nil
	}
	outcome, err := n.execute(ctx, request)
	if err != nil {
		emitToolEvent(ctx, callbacks.EventToolError, request, err, nil)
		return n.convertToolError(call, err)
	}
	emitToolEvent(ctx, callbacks.EventToolEnd, request, nil, outcome.Message)
	return outcome, nil
}

// convertToolError applies the node's HandleToolErrors strategy to an error
// escaping the tool dispatch (the raw execute error, or any error the wrap
// chain let propagate), mirroring the error handling of Python's
// ToolNode._run_one: control-flow panics never reach here (Go interrupts are
// panics recovered by the graph executor), an *UnhandledToolError — a wrapper
// that explicitly declined conversion, Python's on_error returning None —
// re-raises the ORIGINAL error without conversion so the run fails, and
// everything else is converted (or propagated) per the configured handler.
func (n *ToolNode) convertToolError(call messages.ToolCall, err error) (ToolCallOutcome, error) {
	var unhandled *UnhandledToolError
	if errors.As(err, &unhandled) {
		// A wrapper declined this error (a later wrapper may have declined a
		// declined error again, nesting sentinels). Strip the sentinel
		// layers fully — Python's bare `raise` re-raises the original
		// exception — so the sentinel never leaks past runOne. Context a
		// middleware wrapped around a declined error (fmt.Errorf %w) is
		// preserved, and errors.Is/As still chain to the original.
		for {
			sentinel, ok := err.(*UnhandledToolError)
			if !ok || sentinel.Err == nil {
				break
			}
			err = sentinel.Err
		}
		return ToolCallOutcome{}, err
	}
	content, handled := n.handleToolErrors(err)
	if !handled {
		return ToolCallOutcome{}, err
	}
	return ToolCallOutcome{Message: errorToolMessage(call.ID, call.Name, content)}, nil
}

func (n *ToolNode) execute(ctx context.Context, req ToolCallRequest) (ToolCallOutcome, error) {
	call := req.ToolCall
	if req.Tool == nil {
		return ToolCallOutcome{Message: n.invalidToolMessage(call)}, nil
	}

	result, err := req.Tool.Invoke(ctx, call.Args)
	if err != nil {
		// Raw error: conversion is deferred to runOne (outside the wrap
		// chain) so ToolCallWrappers observe the error as raised.
		return ToolCallOutcome{}, err
	}

	msg := messages.Tool(call.ID, result.Content)
	msg.Name = call.Name
	// A *types.Command artifact is the control-flow channel; every other
	// artifact value rides on the ToolMessage itself (Python ToolMessage.
	// artifact, langchain_core/messages/tool.py:76-81) instead of being
	// dropped.
	if _, isCommand := result.Artifact.(*types.Command); !isCommand {
		msg.Artifact = result.Artifact
	}
	return ToolCallOutcome{Message: msg, Command: commandFromArtifact(result.Artifact)}, nil
}

// commandFromArtifact extracts the *types.Command a tool placed in its
// Result.Artifact to signal graph control flow, or nil if the artifact is
// absent or of any other type. Recognition goes through the
// messages.ToolOutput marker interface (Python's ToolOutputMixin,
// langchain_core/messages/tool.py:16): only ToolOutput-marked artifacts are
// considered direct tool outputs at all, and only *types.Command among them
// carries graph control flow in this port.
func commandFromArtifact(artifact any) *types.Command {
	out, ok := artifact.(messages.ToolOutput)
	if !ok {
		return nil
	}
	cmd, _ := out.(*types.Command)
	return cmd
}

// toolNames returns the sorted registered tool names.
func (n *ToolNode) toolNames() []string {
	available := make([]string, 0, len(n.byName))
	for name := range n.byName {
		available = append(available, name)
	}
	slices.Sort(available)
	return available
}

func (n *ToolNode) invalidToolMessage(call messages.ToolCall) messages.Message {
	available := n.toolNames()
	content := fmt.Sprintf("Error: %s is not a valid tool, try one of [%s].", call.Name, strings.Join(available, ", "))
	return errorToolMessage(call.ID, call.Name, content)
}

func errorToolMessage(toolCallID, toolName, content string) messages.Message {
	msg := messages.Tool(toolCallID, content)
	msg.Name = toolName
	msg.ResponseMetadata = map[string]any{"status": "error"}
	return msg
}
