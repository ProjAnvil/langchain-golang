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

// inputDrivenModel requests the echo tool until the conversation carries a
// tool result, then answers "done".
type inputDrivenModel struct {
	mu          sync.Mutex
	invocations [][]messages.Message
}

func (m *inputDrivenModel) Invoke(_ context.Context, input []messages.Message, _ ...runnables.Option) (messages.Message, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.invocations = append(m.invocations, append([]messages.Message(nil), input...))
	if len(input) > 0 && input[len(input)-1].Role == messages.RoleTool {
		return messages.AI("done"), nil
	}
	return messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{hitlEchoToolCall("call_1", "hi")}}, nil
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
