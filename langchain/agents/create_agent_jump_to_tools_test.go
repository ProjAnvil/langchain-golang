package agents

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
)

// Routing tests for middleware that returns jump_to="tools", ported from
// tests/unit_tests/agents/test_jump_to_tools_routing.py (langchain PR #41023).
//
// A jump to "tools" must dispatch exactly what the default model-to-tools edge
// dispatches: the tool calls on the last AIMessage that have no ToolMessage
// yet, and nothing at all when every call is answered, in which case the
// position's default routing applies. Before this was enforced, the jump
// entered the tools node unconditionally, and with nothing pending the tools
// node passed straight through to the model, looping model<->tools until the
// recursion limit on runs that should simply end.
//
// Divergence note (no Go analog for Python's per-pending-call Send tasks):
// Python dispatches one task per pending tool call so interrupt() raised
// inside a tool gets its own interrupt ID; Go executes the unanswered calls in
// the tools node task (interrupt-per-call is delegated to the HITL machinery),
// so the "runs each pending call as its own task" scenarios assert pending-only
// execution instead of per-call interrupts.

// lastAIHasToolCalls reports whether the last AIMessage in state has at least
// one tool call (Python's _last_ai_has_tool_calls helper).
func lastAIHasToolCalls(state map[string]any) bool {
	msgs, _ := state["messages"].([]messages.Message)
	lastAI, _ := fetchLastAIAndToolMessages(msgs)
	return lastAI != nil && len(lastAI.ToolCalls) > 0
}

// jumpToToolsMiddleware mirrors Python's JumpToToolsMiddleware: it jumps
// straight to the tools node whenever the model asked for tools.
type jumpToToolsMiddleware struct{}

func (jumpToToolsMiddleware) AfterModel(_ context.Context, state map[string]any) (map[string]any, error) {
	if lastAIHasToolCalls(state) {
		return map[string]any{"jump_to": "tools"}, nil
	}
	return nil, nil
}

func (jumpToToolsMiddleware) CanJumpTo(hookName string) []string {
	if hookName == "after_model" {
		return []string{"tools"}
	}
	return nil
}

// alwaysJumpToToolsMiddleware mirrors Python's AlwaysJumpToToolsMiddleware: it
// jumps unconditionally, even after a final answer with no tool calls.
type alwaysJumpToToolsMiddleware struct{}

func (alwaysJumpToToolsMiddleware) AfterModel(_ context.Context, _ map[string]any) (map[string]any, error) {
	return map[string]any{"jump_to": "tools"}, nil
}

func (alwaysJumpToToolsMiddleware) CanJumpTo(hookName string) []string {
	if hookName == "after_model" {
		return []string{"tools"}
	}
	return nil
}

// withJumper places jumper so its jump leaves from the loop exit edge or from
// a middleware chain edge (Python's _with_jumper): a noop after_model hook
// preceding the jumper exercises both hook orders. Go resolves after_model
// jumps inside the model node for every hook, so both orders must behave the
// same.
func withJumper(jumper any, chained bool) []any {
	if chained {
		noop := FuncAfterModel(func(_ context.Context, _ map[string]any) (map[string]any, error) {
			return nil, nil
		})
		return []any{noop, jumper}
	}
	return []any{jumper}
}

// toolRunLog records the names of executed counting tools. The tools node
// dispatches the pending calls of one AI message CONCURRENTLY (one goroutine
// per call, core/runnables parallel execution feeding langchain/tools
// tool_node), so a log shared by several tools must be mutex-guarded: two
// unsynchronized appends race, and the lost-update variant (both read the same
// length, one append is clobbered) would flake the exactly-once assertions —
// observed as a data race by go test -race in TestJumpToToolsRunsOnlyPendingCalls.
type toolRunLog struct {
	mu  sync.Mutex
	ran []string
}

func (l *toolRunLog) record(name string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.ran = append(l.ran, name)
}

func (l *toolRunLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.ran...)
}

func newCountingTool(t *testing.T, name string, log *toolRunLog) coretools.Tool {
	t.Helper()
	tool, err := coretools.NewFunc(name, name, schema.Schema{
		"type":       "object",
		"properties": map[string]any{},
	}, func(_ context.Context, _ map[string]any) (coretools.Result, error) {
		log.record(name)
		return coretools.Result{Content: name}, nil
	})
	if err != nil {
		t.Fatalf("tool %s: %v", name, err)
	}
	return tool
}

func aiToolCalls(calls ...messages.ToolCall) messages.Message {
	return messages.Message{Role: messages.RoleAI, ToolCalls: calls}
}

// TestJumpToToolsRunsOnlyPendingCalls ports
// test_jump_to_tools_runs_each_pending_call_as_its_own_task: with two pending
// tool calls the jump dispatches both, and both execute exactly once (the
// per-call interrupt assertion of the Python test has no Go analog — see the
// file's divergence note).
func TestJumpToToolsRunsOnlyPendingCalls(t *testing.T) {
	for _, chained := range []bool{false, true} {
		t.Run(fmt.Sprintf("chained=%v", chained), func(t *testing.T) {
			var ran toolRunLog
			askA := newCountingTool(t, "ask_a", &ran)
			askB := newCountingTool(t, "ask_b", &ran)
			model := &sequenceModel{responses: []messages.Message{
				aiToolCalls(
					messages.ToolCall{ID: "a", Name: "ask_a", Args: map[string]any{}},
					messages.ToolCall{ID: "b", Name: "ask_b", Args: map[string]any{}},
				),
				messages.AI("done"),
			}}
			agent, err := CreateAgent(model, []coretools.Tool{askA, askB},
				WithAgentMiddleware(withJumper(jumpToToolsMiddleware{}, chained)...))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}

			out, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("go")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			ranNames := ran.snapshot()
			if len(ranNames) != 2 {
				t.Fatalf("both pending calls must run exactly once, ran=%v out=%#v", ranNames, out)
			}
			var toolMsgs []messages.Message
			for _, m := range out {
				if m.Role == messages.RoleTool {
					toolMsgs = append(toolMsgs, m)
				}
			}
			if len(toolMsgs) != 2 {
				t.Fatalf("expected two tool messages, got %#v", out)
			}
			if toolMsgs[0].ToolCallID != "a" || toolMsgs[1].ToolCallID != "b" {
				t.Fatalf("tool call order mismatch: %#v", toolMsgs)
			}
		})
	}
}

// TestJumpToToolsSkipsAnsweredCalls ports
// test_jump_to_tools_skips_calls_that_already_have_a_tool_message: a call
// answered by the very hook update that carries the jump must not run again.
func TestJumpToToolsSkipsAnsweredCalls(t *testing.T) {
	for _, chained := range []bool{false, true} {
		t.Run(fmt.Sprintf("chained=%v", chained), func(t *testing.T) {
			var ran toolRunLog
			toolA := newCountingTool(t, "tool_a", &ran)
			toolB := newCountingTool(t, "tool_b", &ran)
			answerA := FuncAfterModelWithConfig(func(_ context.Context, state map[string]any) (map[string]any, error) {
				if !lastAIHasToolCalls(state) {
					return nil, nil
				}
				answer := messages.Tool("a", "answered by middleware")
				answer.Name = "tool_a"
				return map[string]any{"messages": []messages.Message{answer}, "jump_to": "tools"}, nil
			}, HookConfig{CanJumpTo: []string{"tools"}})
			model := &sequenceModel{responses: []messages.Message{
				aiToolCalls(
					messages.ToolCall{ID: "a", Name: "tool_a", Args: map[string]any{}},
					messages.ToolCall{ID: "b", Name: "tool_b", Args: map[string]any{}},
				),
				messages.AI("done"),
			}}
			agent, err := CreateAgent(model, []coretools.Tool{toolA, toolB},
				WithAgentMiddleware(withJumper(answerA, chained)...))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}

			out, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("go")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			ranNames := ran.snapshot()
			if len(ranNames) != 1 || ranNames[0] != "tool_b" {
				t.Fatalf("only the pending call must run, ran=%v", ranNames)
			}
			var toolMsgs []messages.Message
			for _, m := range out {
				if m.Role == messages.RoleTool {
					toolMsgs = append(toolMsgs, m)
				}
			}
			if len(toolMsgs) != 2 || toolMsgs[0].ToolCallID != "a" || toolMsgs[1].ToolCallID != "b" {
				t.Fatalf("tool messages mismatch: %#v", toolMsgs)
			}
			if toolMsgs[0].Content != "answered by middleware" {
				t.Fatalf("expected the middleware answer first, got %#v", toolMsgs)
			}
		})
	}
}

// TestJumpToToolsNothingPendingContinuesToModel ports
// test_jump_to_tools_with_nothing_pending_continues_to_the_model: with every
// call answered, the jump is a no-op and the loop continues to the model.
func TestJumpToToolsNothingPendingContinuesToModel(t *testing.T) {
	for _, chained := range []bool{false, true} {
		t.Run(fmt.Sprintf("chained=%v", chained), func(t *testing.T) {
			var ran toolRunLog
			toolA := newCountingTool(t, "tool_a", &ran)
			answerAll := FuncAfterModelWithConfig(func(_ context.Context, state map[string]any) (map[string]any, error) {
				if !lastAIHasToolCalls(state) {
					return nil, nil
				}
				answer := messages.Tool("a", "answered by middleware")
				answer.Name = "tool_a"
				return map[string]any{"messages": []messages.Message{answer}, "jump_to": "tools"}, nil
			}, HookConfig{CanJumpTo: []string{"tools"}})
			model := &sequenceModel{responses: []messages.Message{
				aiToolCalls(messages.ToolCall{ID: "a", Name: "tool_a", Args: map[string]any{}}),
				messages.AI("final answer"),
			}}
			agent, err := CreateAgent(model, []coretools.Tool{toolA},
				WithAgentMiddleware(withJumper(answerAll, chained)...))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}

			out, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("go")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if ranNames := ran.snapshot(); len(ranNames) != 0 {
				t.Fatalf("no tool may run, ran=%v", ranNames)
			}
			var aiMsgs []messages.Message
			for _, m := range out {
				if m.Role == messages.RoleAI {
					aiMsgs = append(aiMsgs, m)
				}
			}
			if len(aiMsgs) != 2 || len(aiMsgs[1].ToolCalls) != 0 {
				t.Fatalf("expected two AI messages ending with a final answer, out=%#v", out)
			}
		})
	}
}

// TestJumpToToolsExitsOnceStructuredResponseExists ports
// test_jump_to_tools_exits_once_a_structured_response_exists: a structured
// output tool call is never dispatched, and the loop exits with the response.
func TestJumpToToolsExitsOnceStructuredResponseExists(t *testing.T) {
	for _, chained := range []bool{false, true} {
		t.Run(fmt.Sprintf("chained=%v", chained), func(t *testing.T) {
			weather := newCountingTool(t, "get_weather", &toolRunLog{})
			model := &sequenceModel{responses: []messages.Message{
				aiToolCalls(messages.ToolCall{
					ID:   "s",
					Name: "weather_schema",
					Args: map[string]any{"temperature": 72.0, "condition": "sunny"},
				}),
			}}
			agent, err := CreateAgent(model, []coretools.Tool{weather},
				WithAgentMiddleware(withJumper(jumpToToolsMiddleware{}, chained)...),
				WithAgentResponseFormat(NewToolStrategy(weatherSchema())))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}

			// A regression that loops back to the model would otherwise hit the
			// model node repeatedly until the recursion limit; 10 keeps the
			// failure fast.
			state, _, err := agent.InvokeWithStateOptions(t.Context(),
				[]messages.Message{messages.Human("weather?")},
				graphpkg.Options{RecursionLimit: 10})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			structured, ok := state["structured_response"].(map[string]any)
			if !ok || structured["condition"] != "sunny" || structured["temperature"] != 72.0 {
				t.Fatalf("structured_response mismatch: %#v", state["structured_response"])
			}
			msgs, _ := state["messages"].([]messages.Message)
			aiCount := 0
			var toolMsgs []messages.Message
			for _, m := range msgs {
				if m.Role == messages.RoleAI {
					aiCount++
				}
				if m.Role == messages.RoleTool {
					toolMsgs = append(toolMsgs, m)
				}
			}
			if aiCount != 1 {
				t.Fatalf("expected exactly one AI message, msgs=%#v", msgs)
			}
			if len(toolMsgs) != 1 || toolMsgs[0].ToolCallID != "s" {
				t.Fatalf("expected the structured call answered once, toolMsgs=%#v", toolMsgs)
			}
			// Python asserts status != "error"; the Go message shape carries no
			// status field, so assert the success content instead (the error
			// path would carry the strategy's error text).
			if strings.Contains(toolMsgs[0].Content, "error") || strings.Contains(toolMsgs[0].Content, "Error") {
				t.Fatalf("structured call must not be answered with an error, got %#v", toolMsgs[0])
			}
		})
	}
}

// TestJumpToToolsWithoutToolsNodeExitsWithStructuredResponse ports
// test_jump_to_tools_without_a_tools_node_exits_with_the_structured_response:
// with no tools node, a jump is a no-op and the structured response ends the
// run (before the fix the undeclared "tools" destination errored).
func TestJumpToToolsWithoutToolsNodeExitsWithStructuredResponse(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		aiToolCalls(messages.ToolCall{
			ID:   "s",
			Name: "weather_schema",
			Args: map[string]any{"temperature": 72.0, "condition": "sunny"},
		}),
	}}
	agent, err := CreateAgent(model, nil,
		WithAgentMiddleware(jumpToToolsMiddleware{}),
		WithAgentResponseFormat(NewToolStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	state, _, err := agent.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("weather?")},
		graphpkg.Options{RecursionLimit: 10})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("structured_response mismatch: %#v", state["structured_response"])
	}
	msgs, _ := state["messages"].([]messages.Message)
	aiCount := 0
	for _, m := range msgs {
		if m.Role == messages.RoleAI {
			aiCount++
		}
	}
	if aiCount != 1 {
		t.Fatalf("expected exactly one AI message, msgs=%#v", msgs)
	}
}

// TestJumpToToolsFromBeforeModelWithNothingPendingRunsModel ports
// test_jump_to_tools_from_before_model_with_nothing_pending_runs_the_model: a
// jump before any AIMessage exists has nothing to dispatch and the model runs.
func TestJumpToToolsFromBeforeModelWithNothingPendingRunsModel(t *testing.T) {
	var ran toolRunLog
	toolA := newCountingTool(t, "tool_a", &ran)
	hookRuns := 0
	jumpOnce := FuncBeforeModelWithConfig(func(_ context.Context, _ map[string]any) (map[string]any, error) {
		hookRuns++
		if hookRuns == 1 {
			return map[string]any{"jump_to": "tools"}, nil
		}
		return nil, nil
	}, HookConfig{CanJumpTo: []string{"tools"}})
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	agent, err := CreateAgent(model, []coretools.Tool{toolA}, WithAgentMiddleware(jumpOnce))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	out, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if hookRuns != 1 {
		t.Fatalf("before_model hook must run exactly once, runs=%d", hookRuns)
	}
	if ranNames := ran.snapshot(); len(ranNames) != 0 {
		t.Fatalf("no tool may run, ran=%v", ranNames)
	}
	if len(out) != 2 || out[0].Role != messages.RoleHuman || out[1].Role != messages.RoleAI {
		t.Fatalf("expected [Human AI], got %#v", out)
	}
}

// TestJumpToToolsFromBeforeModelLaterTurnStillAnswers ports
// test_jump_to_tools_from_before_model_on_a_later_turn_still_answers_the_new_message:
// a no-op jump on a follow-up turn must not end the run on the previous turn's
// stale structured_response.
func TestJumpToToolsFromBeforeModelLaterTurnStillAnswers(t *testing.T) {
	weather := newCountingTool(t, "get_weather", &toolRunLog{})
	jumpEachTurn := FuncBeforeModelWithConfig(func(_ context.Context, state map[string]any) (map[string]any, error) {
		msgs, _ := state["messages"].([]messages.Message)
		if len(msgs) > 0 && msgs[len(msgs)-1].Role == messages.RoleHuman {
			return map[string]any{"jump_to": "tools"}, nil
		}
		return nil, nil
	}, HookConfig{CanJumpTo: []string{"tools"}})
	model := &sequenceModel{responses: []messages.Message{
		aiToolCalls(messages.ToolCall{
			ID:   "s1",
			Name: "weather_schema",
			Args: map[string]any{"temperature": 1.0, "condition": "turn 1"},
		}),
		aiToolCalls(messages.ToolCall{
			ID:   "s2",
			Name: "weather_schema",
			Args: map[string]any{"temperature": 2.0, "condition": "turn 2"},
		}),
	}}
	agent, err := CreateAgent(model, []coretools.Tool{weather},
		WithAgentMiddleware(jumpEachTurn),
		WithAgentResponseFormat(NewToolStrategy(weatherSchema())),
		WithAgentCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	first, _, err := agent.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("turn 1")}, graphpkg.Options{ThreadID: "later-turn"})
	if err != nil {
		t.Fatalf("turn 1: %v", err)
	}
	firstStructured, _ := first["structured_response"].(map[string]any)
	if firstStructured["condition"] != "turn 1" {
		t.Fatalf("turn 1 structured_response mismatch: %#v", first["structured_response"])
	}

	second, _, err := agent.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("turn 2")}, graphpkg.Options{ThreadID: "later-turn"})
	if err != nil {
		t.Fatalf("turn 2: %v", err)
	}
	secondStructured, _ := second["structured_response"].(map[string]any)
	if secondStructured["condition"] != "turn 2" || secondStructured["temperature"] != 2.0 {
		t.Fatalf("turn 2 structured_response must answer the new message: %#v", second["structured_response"])
	}
	msgs, _ := second["messages"].([]messages.Message)
	aiCount := 0
	for _, m := range msgs {
		if m.Role == messages.RoleAI {
			aiCount++
		}
	}
	if aiCount != 2 {
		t.Fatalf("expected two AI messages on the second turn, msgs=%#v", msgs)
	}
}

// TestJumpToToolsAfterFinalAnswerEndsRun ports
// test_jump_to_tools_after_a_final_answer_ends_the_run: a jump when the model
// called no tools is a no-op, so the run ends instead of looping to the
// recursion limit.
func TestJumpToToolsAfterFinalAnswerEndsRun(t *testing.T) {
	for _, chained := range []bool{false, true} {
		t.Run(fmt.Sprintf("chained=%v", chained), func(t *testing.T) {
			var ran toolRunLog
			toolA := newCountingTool(t, "tool_a", &ran)
			model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
			agent, err := CreateAgent(model, []coretools.Tool{toolA},
				WithAgentMiddleware(withJumper(alwaysJumpToToolsMiddleware{}, chained)...))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}

			state, _, err := agent.InvokeWithStateOptions(t.Context(),
				[]messages.Message{messages.Human("go")},
				graphpkg.Options{RecursionLimit: 10})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if ranNames := ran.snapshot(); len(ranNames) != 0 {
				t.Fatalf("no tool may run, ran=%v", ranNames)
			}
			out, _ := state["messages"].([]messages.Message)
			if len(out) != 2 || out[0].Role != messages.RoleHuman || out[1].Role != messages.RoleAI {
				t.Fatalf("expected [Human AI], got %#v", out)
			}
			if out[1].Content != "done" {
				t.Fatalf("expected the model reply, got %#v", out)
			}
		})
	}
}

// TestResolveJumpStateTargetToolsPendingPredicate locks the state-aware jump
// resolution added for langchain PR #41023: "tools" resolves to the tools node
// only when the last AIMessage has an unanswered, non-structured-output tool
// call; with nothing pending it is a no-op ("") and the caller falls through
// to its position's default routing, while "model"/"end"/custom targets
// resolve as before.
func TestResolveJumpStateTargetToolsPendingPredicate(t *testing.T) {
	structured := map[string]OutputToolBinding{
		"weather_schema": {Schema: weatherSchema()},
	}

	msgs := func(list ...messages.Message) map[string]any {
		return map[string]any{"messages": list}
	}
	aiWithCalls := func(calls ...messages.ToolCall) messages.Message {
		return aiToolCalls(calls...)
	}
	toolMsg := func(id string) messages.Message {
		return messages.Tool(id, "ok")
	}

	answeredAI := aiWithCalls(messages.ToolCall{ID: "a", Name: "tool_a"})
	pendingAI := aiWithCalls(
		messages.ToolCall{ID: "a", Name: "tool_a"},
		messages.ToolCall{ID: "b", Name: "tool_b"},
	)
	structuredAI := aiWithCalls(messages.ToolCall{ID: "s", Name: "weather_schema"})

	cases := []struct {
		name     string
		jumpTo   string
		state    map[string]any
		bindings map[string]OutputToolBinding
		want     string
		wantNoOp bool
	}{
		{name: "pending_call", jumpTo: "tools", state: msgs(pendingAI), bindings: structured, want: ToolsNodeName},
		{name: "answered_call", jumpTo: "tools", state: msgs(answeredAI, toolMsg("a")), bindings: structured, wantNoOp: true},
		{name: "structured_call_excluded", jumpTo: "tools", state: msgs(structuredAI), bindings: structured, wantNoOp: true},
		{name: "no_ai_message", jumpTo: "tools", state: msgs(messages.Human("hi")), bindings: structured, wantNoOp: true},
		// A graph without structured-output bindings never excludes calls:
		// every unanswered call is pending.
		{name: "no_bindings_unanswered_is_pending", jumpTo: "tools", state: msgs(answeredAI), bindings: nil, want: ToolsNodeName},
		{name: "model_jump", jumpTo: "model", state: msgs(), bindings: structured, want: ModelNodeName},
		{name: "end_jump", jumpTo: "end", state: msgs(), bindings: structured, want: "final"},
		{name: "custom_jump", jumpTo: "sideways", state: msgs(), bindings: structured, want: "sideways"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := resolveJumpStateTarget(tc.jumpTo, tc.state, tc.bindings, "final")
			if tc.wantNoOp {
				if got != "" {
					t.Fatalf("expected a no-op jump, got %q", got)
				}
				return
			}
			if got != tc.want {
				t.Fatalf("resolveJumpStateTarget(%q) = %q, want %q", tc.jumpTo, got, tc.want)
			}
		})
	}
}

// TestAfterAgentJumpToToolsNothingPendingEndsRun covers the after_agent jump
// position: with nothing pending the jump is a no-op and the node's default
// after_agent -> END edge completes the run (Python's after_agent jump_edge
// default destination, #41023).
// afterAgentJumpToTools is an AfterAgentUpdateHook returning jump_to "tools"
// (no functional adapter exists for the update-returning after_agent hook).
type afterAgentJumpToTools struct{}

func (afterAgentJumpToTools) AfterAgent(_ context.Context, _ map[string]any) (map[string]any, error) {
	return map[string]any{"jump_to": "tools"}, nil
}

func (afterAgentJumpToTools) CanJumpTo(hookName string) []string {
	if hookName == "after_agent" {
		return []string{"tools"}
	}
	return nil
}

func TestAfterAgentJumpToToolsNothingPendingEndsRun(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	agent, err := CreateAgent(model, nil, WithAgentMiddleware(afterAgentJumpToTools{}))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	msgs, _ := state["messages"].([]messages.Message)
	if len(msgs) != 2 || msgs[1].Content != "done" {
		t.Fatalf("expected the run to complete through END, got %#v", msgs)
	}
}

// TestBeforeModelCommandToolsJumpNothingPendingRunsModel covers the
// BeforeModelCommandHook jump position: a Command whose Goto is "tools" with
// nothing pending applies its update and lets the model call run (the
// before_model edge's default destination, #41023).
func TestBeforeModelCommandToolsJumpNothingPendingRunsModel(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	agent, err := CreateAgent(model, nil, WithAgentMiddleware(
		FuncBeforeModelCommand(func(_ context.Context, _ map[string]any) (*middleware.Command, error) {
			return &middleware.Command{Update: map[string]any{"marker": "set"}, Goto: "tools"}, nil
		}),
	))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if state["marker"] != "set" {
		t.Fatalf("expected the command update applied, got %#v", state)
	}
	if len(model.invocations) != 1 {
		t.Fatalf("model must run after a no-op tools command, invocations=%d", len(model.invocations))
	}
	msgs, _ := state["messages"].([]messages.Message)
	if len(msgs) != 2 || msgs[1].Content != "done" {
		t.Fatalf("expected [Human AI(done)], got %#v", msgs)
	}
}

// TestJumpToToolsPendingSetDerivesFromReducedList pins the add_messages
// reduction of jump resolution (langchain PR #41023): an after_model hook that
// replaces an EARLIER AI message (same ID, different tool calls) together with
// jump_to="tools" must resolve against the REDUCED list — the replacement
// lands in place, so the pending-call predicate keeps reading the model's
// fresh output (no tool calls) as the last AI message and the jump is the
// documented no-op that ends the run. Plain concatenation would append the
// replacement copy, promote it to the last AI message, and dispatch the tools
// node on its (never-committed) unanswered call — burning an extra model call.
func TestJumpToToolsPendingSetDerivesFromReducedList(t *testing.T) {
	var ran toolRunLog
	toolA := newCountingTool(t, "tool_a", &ran)

	early := messages.AI("early answer")
	early.ID = "ai_early"

	replaceEarly := FuncAfterModelWithConfig(func(_ context.Context, state map[string]any) (map[string]any, error) {
		msgs, _ := state["messages"].([]messages.Message)
		for _, m := range msgs {
			if m.ID == "ai_early" {
				// Replace the EARLIER AI message in place: same ID, different
				// (unanswered) tool calls.
				replacement := messages.AI("")
				replacement.ID = "ai_early"
				replacement.ToolCalls = []messages.ToolCall{
					{ID: "call_z", Name: "tool_a", Args: map[string]any{}},
				}
				return map[string]any{"messages": []messages.Message{replacement}, "jump_to": "tools"}, nil
			}
		}
		return nil, nil
	}, HookConfig{CanJumpTo: []string{"tools"}})

	model := &sequenceModel{responses: []messages.Message{
		// The fresh output of THIS turn: a final answer with no tool calls.
		messages.AI("fresh final"),
		messages.AI("should not be reached"),
	}}
	agent, err := CreateAgent(model, []coretools.Tool{toolA},
		WithAgentMiddleware(replaceEarly))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	// The earlier AI message enters as committed history.
	state, err := agent.InvokeWithState(t.Context(),
		[]messages.Message{messages.Human("go"), early})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(model.invocations) != 1 {
		t.Fatalf("the jump must be a no-op against the reduced list (one model call), got %d invocations", len(model.invocations))
	}
	if ranNames := ran.snapshot(); len(ranNames) != 0 {
		t.Fatalf("the replacement's in-place call must not dispatch tools, ran=%v", ranNames)
	}
	msgs, _ := state["messages"].([]messages.Message)
	// The replacement commits IN PLACE (ID match), the fresh answer appends.
	if len(msgs) != 3 {
		t.Fatalf("expected [Human, replacement, fresh final], got %#v", msgs)
	}
	if msgs[1].ID != "ai_early" || len(msgs[1].ToolCalls) != 1 {
		t.Fatalf("expected the replacement to commit in place at index 1, got %#v", msgs[1])
	}
	if msgs[2].Content != "fresh final" || len(msgs[2].ToolCalls) != 0 {
		t.Fatalf("expected the fresh answer last, got %#v", msgs[2])
	}
}
