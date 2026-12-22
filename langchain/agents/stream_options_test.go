package agents

import (
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
)

// TestAgentStreamEventsWithOptionsHITLResume (design §6.4 streaming
// counterpart): a ThreadID-bearing streaming run checkpoints, so a HITL
// interrupt pauses the stream with a terminal StreamEnd carrying the state,
// and Agent.Resume on the same ThreadID completes the run. Mirrors Python's
// `agent.astream(input, config={"configurable": {"thread_id": ...}})` +
// `Command(resume=...)` pairing. Regression: StreamEvents used to hardcode
// graph.Options{}, so no options (and no thread) could reach the streaming
// run at the agent layer.
func TestAgentStreamEventsWithOptionsHITLResume(t *testing.T) {
	var toolRuns int
	// FakeChatModel drives the streaming path (its Stream consumes the same
	// shared cursor as Invoke, so the scripted tool-call turn then the final
	// answer turn play back in order).
	model := language.NewFakeChatModel(
		language.WithCapabilities(language.ChatModelCapabilities{
			ToolCalling: true, Streaming: true,
		}),
		language.WithResponses(
			messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{hitlEchoToolCall("call_1", "hi")}},
			messages.AI("done"),
		),
	)
	saver := checkpoint.NewMemorySaver()

	agent, err := CreateAgent(model, []tools.Tool{newHitlTestTool(t, &toolRuns)},
		WithAgentMiddleware(middleware.NewInterruptHumanInTheLoopMiddleware(map[string]middleware.InterruptConfig{
			"echo": {AllowedDecisions: []middleware.DecisionType{middleware.DecisionApprove}},
		})),
		WithAgentCheckpointer(saver),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	stream, err := agent.StreamEventsWithOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "t1"})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	var terminal *StreamEvent
	for {
		ev, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		if ev.Type == StreamEnd {
			e := ev
			terminal = &e
		}
	}
	if terminal == nil {
		t.Fatal("expected a terminal StreamEnd event")
	}
	if terminal.Err == nil {
		t.Fatal("expected the interrupt pause to surface as the StreamEnd error")
	}
	if !strings.Contains(terminal.Err.Error(), "resume with Agent.Resume on ThreadID \"t1\"") {
		t.Fatalf("interrupt error = %v, want a resumable-ThreadID hint", terminal.Err)
	}
	pausedMsgs, _ := terminal.State["messages"].([]messages.Message)
	if len(pausedMsgs) != 2 || len(pausedMsgs[1].ToolCalls) != 1 {
		t.Fatalf("expected human+AI(tool_call) committed at pause, got %#v", pausedMsgs)
	}
	if toolRuns != 0 {
		t.Fatalf("tool must not run before approval, ran %d times", toolRuns)
	}

	// Resume the SAME thread the streaming run checkpointed.
	values, interrupts, err := agent.Resume(t.Context(), graphpkg.Options{
		ThreadID: "t1",
		Resume: middleware.HITLResponse{Decisions: []middleware.Decision{
			{Type: middleware.DecisionApprove},
		}},
	})
	if err != nil {
		t.Fatalf("resume: %v", err)
	}
	if len(interrupts) != 0 {
		t.Fatalf("expected no pending interrupts after approve, got %+v", interrupts)
	}
	finalMsgs, _ := values["messages"].([]messages.Message)
	if len(finalMsgs) != 4 || finalMsgs[3].Content != "done" {
		t.Fatalf("expected full history after resume, got %#v", finalMsgs)
	}
	if toolRuns != 1 {
		t.Fatalf("expected the tool to run once after approval, ran %d times", toolRuns)
	}
}

// TestAgentStreamEventsInterruptErrorHintsThreadID: without a ThreadID the
// interrupt error must say the run is not resumable and point at
// StreamEventsWithOptions (so callers learn the fix from the error itself).
func TestAgentStreamEventsInterruptErrorHintsThreadID(t *testing.T) {
	var toolRuns int
	model := language.NewFakeChatModel(
		language.WithCapabilities(language.ChatModelCapabilities{
			ToolCalling: true, Streaming: true,
		}),
		language.WithResponses(
			messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{hitlEchoToolCall("call_1", "hi")}},
			messages.AI("done"),
		),
	)

	agent, err := CreateAgent(model, []tools.Tool{newHitlTestTool(t, &toolRuns)},
		WithAgentMiddleware(middleware.NewInterruptHumanInTheLoopMiddleware(map[string]middleware.InterruptConfig{
			"echo": {AllowedDecisions: []middleware.DecisionType{middleware.DecisionApprove}},
		})),
		// No checkpointer and no ThreadID: the pause is terminal.
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	for {
		ev, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		if ev.Type == StreamEnd {
			if ev.Err == nil || !strings.Contains(ev.Err.Error(), "StreamEventsWithOptions") {
				t.Fatalf("interrupt error = %v, want a StreamEventsWithOptions hint", ev.Err)
			}
			return
		}
	}
	t.Fatal("expected a terminal StreamEnd event")
}
