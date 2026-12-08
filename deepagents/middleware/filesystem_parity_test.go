package middleware

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/deepagents/backends"
	agentsmw "github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// toolByName finds a provided tool by name.
func toolByName(t *testing.T, list []coretools.Tool, name string) coretools.Tool {
	t.Helper()
	for _, tool := range list {
		if tool.Name() == name {
			return tool
		}
	}
	t.Fatalf("tool %q not found among provided tools", name)
	return nil
}

// interruptGlobBackend is a custom backend whose Glob surfaces a graph
// interrupt as an error, the shape #7820 guards: the pause signal must
// reach LangGraph, not become an "Error: glob failed" tool answer.
type interruptGlobBackend struct {
	*backends.StateBackend
	gi *types.GraphInterrupt
}

func (b interruptGlobBackend) Glob(context.Context, string, string) (backends.GlobResult, error) {
	return backends.GlobResult{}, b.gi
}

// TestGlobReRaisesGraphInterrupt ports #7820: interrupts and parent
// commands are control flow, not failed searches — the glob tool re-raises
// the interrupt (Go's bubble-up channel out of a tool body is a
// *types.GraphInterrupt panic the tool node recovers).
func TestGlobReRaisesGraphInterrupt(t *testing.T) {
	gi := &types.GraphInterrupt{Interrupt: types.Interrupt{ID: "i1", Value: "approve?"}}
	m, err := NewFilesystemMiddleware(interruptGlobBackend{StateBackend: backends.NewStateBackend(), gi: gi})
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}
	tool := toolByName(t, m.ProvidedTools(), "glob")

	panicked := true
	func() {
		defer func() {
			r := recover()
			panicked = r != nil
			raised, ok := r.(*types.GraphInterrupt)
			if !ok || raised != gi {
				t.Fatalf("recover() = %#v, want the original GraphInterrupt", r)
			}
		}()
		_, _ = tool.Invoke(t.Context(), map[string]any{"pattern": "*.pdf"})
	}()
	if !panicked {
		t.Fatal("glob must re-raise the interrupt instead of returning an error result")
	}
}

// rejectedMediaMessages builds a conversation with media before and after
// the last AI message, plus a text-only tool result: only the current-turn
// media is recoverable (#6515/#8115).
func rejectedMediaMessages() []messages.Message {
	mediaTool := func(id string) messages.Message {
		return messages.Message{
			Role: messages.RoleTool, ToolCallID: id, ID: id,
			ContentBlocks: []messages.ContentBlock{
				messages.ImageBlock{Base64: "aGk="},
				messages.TextBlock{Text: "row 1"},
			},
		}
	}
	return []messages.Message{
		mediaTool("earlier"), // accepted by an earlier turn: never rewritten
		messages.AI("answer"),
		mediaTool("current"),
		{Role: messages.RoleTool, ToolCallID: "t2", ID: "t2", Content: "plain"},
	}
}

// TestWrapModelCallRecoversRejectedMedia ports #6515/#8115: an
// invalid-request failure from the provider swaps the current turn's media
// tool results for a text notice, retries once, and persists the swap via
// the returned Command; earlier-turn media and text-only results stay.
func TestWrapModelCallRecoversRejectedMedia(t *testing.T) {
	m, err := NewFilesystemMiddleware(backends.NewStateBackend())
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}

	var calls int
	var secondMessages []messages.Message
	handler := func(_ context.Context, request agentsmw.ModelRequest) (agentsmw.ModelResponse, error) {
		calls++
		if calls == 1 {
			return agentsmw.ModelResponse{}, fmt.Errorf("provider 400: %w", lcerrors.ErrModelInvalidRequest)
		}
		secondMessages = request.Messages
		return agentsmw.ModelResponse{Result: []messages.Message{messages.AI("recovered")}}, nil
	}

	result, err := m.WrapModelCallResult(t.Context(), agentsmw.ModelRequest{Messages: rejectedMediaMessages()}, handler)
	if err != nil {
		t.Fatalf("WrapModelCallResult: %v", err)
	}
	if calls != 2 {
		t.Fatalf("handler calls = %d, want a single retry", calls)
	}
	extended, ok := result.(agentsmw.ExtendedModelResponse)
	if !ok {
		t.Fatalf("result = %#v, want ExtendedModelResponse", result)
	}
	if extended.Command == nil || len(extended.Command.Update) != 1 {
		t.Fatalf("command = %+v, want a messages-only update", extended.Command)
	}

	// The retried request rewrites only the current-turn media message:
	// non-media blocks stay in order with the notice appended
	// (Python's [*kept, notice]).
	if text, _ := secondMessages[2].ContentBlocks[0].(messages.TextBlock); text.Text != "row 1" {
		t.Fatalf("non-media block must be kept first: %#v", secondMessages[2].ContentBlocks)
	}
	if notice, _ := secondMessages[2].ContentBlocks[1].(messages.TextBlock); notice.Text != rejectedMediaNotice {
		t.Fatalf("notice must be appended: %#v", secondMessages[2].ContentBlocks[1])
	}
	if _, isImage := secondMessages[0].ContentBlocks[0].(messages.ImageBlock); !isImage {
		t.Fatalf("earlier-turn media must stay: %#v", secondMessages[0].ContentBlocks)
	}
	if secondMessages[3].Content != "plain" {
		t.Fatalf("text-only result must stay: %#v", secondMessages[3])
	}

	// The Command update carries exactly the rewritten message.
	updates, ok := extended.Command.Update["messages"].([]messages.Message)
	if !ok || len(updates) != 1 || updates[0].ID != "current" {
		t.Fatalf("update messages = %#v, want the single rewritten message", extended.Command.Update["messages"])
	}
	if _, isImage := updates[0].ContentBlocks[0].(messages.ImageBlock); isImage {
		t.Fatalf("rewritten message must carry no media: %#v", updates[0].ContentBlocks)
	}
}

// TestWrapModelCallMediaOnlyNotice covers the empty-kept arm: a tool result
// that is nothing but media collapses to the plain notice text.
func TestWrapModelCallMediaOnlyNotice(t *testing.T) {
	m, err := NewFilesystemMiddleware(backends.NewStateBackend())
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}
	msgs := []messages.Message{
		messages.AI("answer"),
		{Role: messages.RoleTool, ToolCallID: "c", ID: "c", ContentBlocks: []messages.ContentBlock{
			messages.FileBlock{Base64: "aGk=", MimeType: "application/pdf"},
		}},
	}
	calls := 0
	var secondMessages []messages.Message
	handler := func(_ context.Context, request agentsmw.ModelRequest) (agentsmw.ModelResponse, error) {
		calls++
		if calls == 1 {
			return agentsmw.ModelResponse{}, errors.Join(lcerrors.ErrModelInvalidRequest)
		}
		secondMessages = request.Messages
		return agentsmw.ModelResponse{}, nil
	}
	if _, err := m.WrapModelCallResult(t.Context(), agentsmw.ModelRequest{Messages: msgs}, handler); err != nil {
		t.Fatalf("WrapModelCallResult: %v", err)
	}
	if secondMessages[1].Content != rejectedMediaNotice || len(secondMessages[1].ContentBlocks) != 0 {
		t.Fatalf("media-only result = %q / %d blocks, want the bare notice", secondMessages[1].Content, len(secondMessages[1].ContentBlocks))
	}
}

// TestWrapModelCallNoMediaPropagatesError: with nothing recoverable the
// original invalid-request error reaches the caller untouched.
func TestWrapModelCallNoMediaPropagatesError(t *testing.T) {
	m, err := NewFilesystemMiddleware(backends.NewStateBackend())
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}
	wantErr := fmt.Errorf("provider 400: %w", lcerrors.ErrModelInvalidRequest)
	calls := 0
	handler := func(_ context.Context, request agentsmw.ModelRequest) (agentsmw.ModelResponse, error) {
		calls++
		return agentsmw.ModelResponse{}, wantErr
	}
	_, err = m.WrapModelCallResult(t.Context(), agentsmw.ModelRequest{
		Messages: []messages.Message{messages.AI("answer"), {Role: messages.RoleTool, ToolCallID: "c", Content: "plain"}},
	}, handler)
	if !errors.Is(err, lcerrors.ErrModelInvalidRequest) {
		t.Fatalf("err = %v, want the original invalid-request error", err)
	}
	if calls != 1 {
		t.Fatalf("calls = %d, want no retry without recoverable media", calls)
	}
}

// TestWrapModelCallRetryFailurePropagates: a retry that fails again
// surfaces the second error rather than a partial result.
func TestWrapModelCallRetryFailurePropagates(t *testing.T) {
	m, err := NewFilesystemMiddleware(backends.NewStateBackend())
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}
	calls := 0
	secondErr := errors.New("still rejected")
	handler := func(_ context.Context, request agentsmw.ModelRequest) (agentsmw.ModelResponse, error) {
		calls++
		if calls == 1 {
			return agentsmw.ModelResponse{}, fmt.Errorf("provider 400: %w", lcerrors.ErrModelInvalidRequest)
		}
		return agentsmw.ModelResponse{}, secondErr
	}
	_, err = m.WrapModelCallResult(t.Context(), agentsmw.ModelRequest{Messages: rejectedMediaMessages()}, handler)
	if !errors.Is(err, secondErr) {
		t.Fatalf("err = %v, want the retry error", err)
	}
}
