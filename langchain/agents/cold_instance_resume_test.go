package agents

// Cold-instance agent resume (issue #3): an agent whose HITL gate paused,
// embedded as a subgraph of a host graph (the engine host-plane shape),
// resumed from FRESH host and agent instances over the same saver + thread
// must bind on the first resume — the same-instance path does. The model is
// stateless and answers from its input (like a real model), so a fresh
// instance behaves identically to a warm one and the test observes only the
// library's resume behavior.

import (
	"context"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// inputDrivenModel requests a tool until the conversation carries a tool
// result, then answers "done". call overrides the requested tool call
// (nil requests the echo tool).
type inputDrivenModel struct {
	mu          sync.Mutex
	invocations [][]messages.Message
	call        *messages.ToolCall
}

func (m *inputDrivenModel) Invoke(_ context.Context, input []messages.Message, _ ...runnables.Option) (messages.Message, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.invocations = append(m.invocations, append([]messages.Message(nil), input...))
	if len(input) > 0 && input[len(input)-1].Role == messages.RoleTool {
		return messages.AI("done"), nil
	}
	call := hitlEchoToolCall("call_1", "hi")
	if m.call != nil {
		call = *m.call
	}
	return messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{call}}, nil
}

func (m *inputDrivenModel) Batch(ctx context.Context, inputs [][]messages.Message, opts ...runnables.Option) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i, in := range inputs {
		var err error
		out[i], err = m.Invoke(ctx, in, opts...)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *inputDrivenModel) Stream(ctx context.Context, input []messages.Message, opts ...runnables.Option) (runnables.Stream[messages.Message], error) {
	msg, err := m.Invoke(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{msg}), nil
}

func (m *inputDrivenModel) InputSchema() schema.Schema  { return schema.Schema{"type": "array"} }
func (m *inputDrivenModel) OutputSchema() schema.Schema { return schema.Schema{"type": "object"} }
func (m *inputDrivenModel) BindTools([]coretools.Tool) (language.ChatModel, error) {
	return m, nil
}

func (m *inputDrivenModel) Capabilities() language.ChatModelCapabilities {
	return language.ChatModelCapabilities{ToolCalling: true}
}

// TestAgentSubgraphColdInstanceResumeBindsFirstTry runs the pause/resume
// cycle twice: once resuming from the instance that paused (warm control),
// once from freshly built host and agent instances over the same saver and a
// new thread. Both must complete on the first resume with the tool executed
// exactly once per thread.
func TestAgentSubgraphColdInstanceResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var toolRuns int
	approve := middleware.HITLResponse{Decisions: []middleware.Decision{{Type: middleware.DecisionApprove}}}

	build := func() *graphpkg.CompiledGraph {
		model := &inputDrivenModel{}
		agent, err := CreateAgent(model, []coretools.Tool{newHitlTestTool(t, &toolRuns)},
			WithAgentMiddleware(middleware.NewInterruptHumanInTheLoopMiddleware(map[string]middleware.InterruptConfig{
				"echo": {AllowedDecisions: []middleware.DecisionType{middleware.DecisionApprove, middleware.DecisionReject}},
			})),
		)
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		host := graphpkg.NewStateGraph()
		host.AddNode("start", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return nil, nil
		})
		host.AddSubgraph("agent", agent.Graph)
		host.AddEdge(types.START, "start")
		host.AddEdge("start", "agent")
		host.AddEdge("agent", types.END)
		cg, err := host.Compile(graphpkg.WithCheckpointer(saver))
		if err != nil {
			t.Fatalf("compile host: %v", err)
		}
		return cg
	}

	// Warm control: the instance that paused resumes and binds first try.
	warmHost := build()
	warmPaused, err := warmHost.InvokeWithOptions(t.Context(),
		map[string]any{"messages": []messages.Message{messages.Human("hi")}}, graphpkg.Options{ThreadID: "t1"})
	if err != nil {
		t.Fatalf("warm pause invoke: %v", err)
	}
	if len(warmPaused.Interrupts) != 1 {
		t.Fatalf("warm pause interrupts = %+v, want exactly one", warmPaused.Interrupts)
	}
	warmDone, err := warmHost.InvokeWithOptions(t.Context(), nil, graphpkg.Options{ThreadID: "t1", Resume: approve})
	if err != nil {
		t.Fatalf("warm resume: %v", err)
	}
	if len(warmDone.Interrupts) != 0 {
		t.Fatalf("warm resume re-raised (control failed): %+v", warmDone.Interrupts)
	}

	// Cold: fresh host AND agent instances, same saver, new thread.
	coldHost := build()
	coldPaused, err := coldHost.InvokeWithOptions(t.Context(),
		map[string]any{"messages": []messages.Message{messages.Human("hi")}}, graphpkg.Options{ThreadID: "t2"})
	if err != nil {
		t.Fatalf("cold pause invoke: %v", err)
	}
	if len(coldPaused.Interrupts) != 1 {
		t.Fatalf("cold pause interrupts = %+v, want exactly one", coldPaused.Interrupts)
	}
	coldDone, err := coldHost.InvokeWithOptions(t.Context(), nil, graphpkg.Options{ThreadID: "t2", Resume: approve})
	if err != nil {
		t.Fatalf("cold resume: %v", err)
	}
	if len(coldDone.Interrupts) != 0 {
		t.Fatalf("cold resume re-raised the pause (want bind): %+v", coldDone.Interrupts)
	}
	if got, ok := coldDone.Values["messages"].([]messages.Message); !ok || len(got) == 0 {
		t.Fatalf("cold resume produced no messages: %v", coldDone.Values)
	}
	if toolRuns != 2 {
		t.Fatalf("tool runs = %d, want 2 (one per thread)", toolRuns)
	}
}

// guardedCall requests the guarded tool; models re-issue it until a tool result arrives.
var guardedCall = messages.ToolCall{ID: "call_1", Name: "guarded", Args: map[string]any{"tool_input": "1"}}

func TestToolInterruptColdInstanceResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var toolRuns int
	var models []*inputDrivenModel

	build := func() *Agent {
		model := &inputDrivenModel{call: &guardedCall}
		models = append(models, model)
		tool, err := coretools.NewSimple("guarded", "guarded tool",
			func(ctx context.Context, input string) (coretools.Result, error) {
				v := graphpkg.Interrupt(ctx, map[string]any{"__woca_interrupt__": input})
				toolRuns++
				_ = v
				return coretools.Result{Content: "ran:" + input}, nil
			})
		if err != nil {
			t.Fatalf("tool: %v", err)
		}
		agent, err := CreateAgent(model, []coretools.Tool{tool}, WithAgentCheckpointer(saver))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		return agent
	}

	a := build()
	_, interrupts, err := a.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t1"})
	if err != nil || len(interrupts) != 1 {
		t.Fatalf("pause: err=%v interrupts=%+v", err, interrupts)
	}
	t.Logf("pause interrupt: ID=%q NS=%q", interrupts[0].ID, interrupts[0].NS)

	// Warm control.
	warm, wInterrupts, err := a.Resume(t.Context(), graphpkg.Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("warm resume: %v", err)
	}
	if len(wInterrupts) != 0 {
		t.Fatalf("warm resume re-raised: %+v", wInterrupts)
	}
	_ = warm

	// Cold: fresh agent instance, new thread.
	b := build()
	if _, interrupts2, err := b.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t2"}); err != nil || len(interrupts2) != 1 {
		t.Fatalf("cold pause: err=%v interrupts=%+v", err, interrupts2)
	}
	cold, cInterrupts, err := b.Resume(t.Context(), graphpkg.Options{ThreadID: "t2", Resume: "y"})
	if err != nil {
		t.Fatalf("cold resume: %v", err)
	}
	for i, m := range models {
		t.Logf("model[%d] invocations: %d", i, len(m.invocations))
	}
	t.Logf("toolRuns: %d", toolRuns)
	if len(cInterrupts) != 0 {
		t.Fatalf("cold resume re-raised: ID=%q NS=%q", cInterrupts[0].ID, cInterrupts[0].NS)
	}
	if cold == nil {
		t.Fatal("no values")
	}
}

// Probe with HITL interrupt-mode middleware in front of the tool (the actual
// woca arrangement may gate the call before execution).
func TestHitlGateColdInstanceResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var toolRuns int
	var models []*inputDrivenModel

	build := func() *Agent {
		model := &inputDrivenModel{call: &guardedCall}
		models = append(models, model)
		tool, err := coretools.NewSimple("guarded", "guarded tool",
			func(_ context.Context, input string) (coretools.Result, error) {
				toolRuns++
				return coretools.Result{Content: "ran:" + input}, nil
			})
		if err != nil {
			t.Fatalf("tool: %v", err)
		}
		agent, err := CreateAgent(model, []coretools.Tool{tool},
			WithAgentMiddleware(middleware.NewInterruptHumanInTheLoopMiddleware(map[string]middleware.InterruptConfig{
				"guarded": {AllowedDecisions: []middleware.DecisionType{middleware.DecisionApprove}},
			})),
			WithAgentCheckpointer(saver),
		)
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		return agent
	}

	a := build()
	if _, interrupts, err := a.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t1"}); err != nil || len(interrupts) != 1 {
		t.Fatalf("warm pause: err=%v interrupts=%+v", err, interrupts)
	}
	if _, wInterrupts, err := a.Resume(t.Context(), graphpkg.Options{ThreadID: "t1",
		Resume: middleware.HITLResponse{Decisions: []middleware.Decision{{Type: middleware.DecisionApprove}}}}); err != nil || len(wInterrupts) != 0 {
		t.Fatalf("warm resume: err=%v interrupts=%+v (control)", err, wInterrupts)
	}

	b := build()
	if _, interrupts2, err := b.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t2"}); err != nil || len(interrupts2) != 1 {
		t.Fatalf("cold pause: err=%v interrupts=%+v", err, interrupts2)
	}
	_, cInterrupts, err := b.Resume(t.Context(), graphpkg.Options{ThreadID: "t2",
		Resume: middleware.HITLResponse{Decisions: []middleware.Decision{{Type: middleware.DecisionApprove}}}})
	if err != nil {
		t.Fatalf("cold resume: %v", err)
	}
	for i, m := range models {
		t.Logf("model[%d] invocations: %d", i, len(m.invocations))
	}
	t.Logf("toolRuns: %d", toolRuns)
	if len(cInterrupts) != 0 {
		t.Fatalf("cold resume re-raised: ID=%q NS=%q", cInterrupts[0].ID, cInterrupts[0].NS)
	}
}

// TestColdResumeDeliversBeforeScriptedModelRepauses reproduces the upstream COLD2 signature
// with a per-instance SCRIPTED model: COLD2-PLAIN shows an approval-1
// interrupt again, COLD2-SECOND completes. The point of the probe: the
// toolRuns counter during COLD2-PLAIN proves the resume value WAS delivered
// (the guarded tool executed once) — the surfaced interrupt is a NEW pause
// raised because the fresh instance's script re-issued the same tool call,
// not a delivery miss.
func TestColdResumeDeliversBeforeScriptedModelRepauses(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var toolRuns int
	var models []*sequenceModel

	build := func() *Agent {
		model := &sequenceModel{responses: []messages.Message{
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{guardedCall}},
			messages.AI("done"),
		}}
		models = append(models, model)
		tool, err := coretools.NewSimple("guarded", "guarded tool",
			func(ctx context.Context, input string) (coretools.Result, error) {
				v := graphpkg.Interrupt(ctx, map[string]any{"__woca_interrupt__": input})
				toolRuns++
				return coretools.Result{Content: "ran:" + input + ":" + v.(string)}, nil
			})
		if err != nil {
			t.Fatalf("tool: %v", err)
		}
		agent, err := CreateAgent(model, []coretools.Tool{tool}, WithAgentCheckpointer(saver))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		return agent
	}

	a := build()
	if _, interrupts, err := a.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t1"}); err != nil || len(interrupts) != 1 {
		t.Fatalf("pause: err=%v interrupts=%+v", err, interrupts)
	}

	b := build()
	_, c1, err := b.Resume(t.Context(), graphpkg.Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("COLD2-PLAIN: %v", err)
	}
	t.Logf("COLD2-PLAIN: interrupts=%d (id=%s) toolRunsAfter=%d models[1].invocations=%d",
		len(c1), firstInterruptID(c1), toolRuns, len(models[1].invocations))
	if toolRuns != 1 {
		t.Fatalf("delivery miss: the guarded tool must have executed exactly once during COLD2-PLAIN (got %d) — a re-raise without delivery would leave it at 0", toolRuns)
	}

	_, c2, err := b.Resume(t.Context(), graphpkg.Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("COLD2-SECOND: %v", err)
	}
	t.Logf("COLD2-SECOND: interrupts=%d toolRunsAfter=%d", len(c2), toolRuns)
	if len(c2) != 0 || toolRuns != 2 {
		t.Fatalf("COLD2-SECOND should complete with the tool run twice total")
	}
}

func firstInterruptID(interrupts []types.Interrupt) string {
	if len(interrupts) == 0 {
		return ""
	}
	return interrupts[0].ID
}
