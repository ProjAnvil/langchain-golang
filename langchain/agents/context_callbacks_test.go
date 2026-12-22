package agents

import (
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
)

// A callback manager attached to the invoke context must reach the chat
// model's emit points inside an agent run — the Go equivalent of Python's
// `agent.invoke(input, config={"callbacks": [...]})` RunnableConfig
// propagation. Regression: the manager used to be silently ignored because
// the model node invoked the model without options and nothing consumed
// callbacks.ContextWithManager.
func TestAgentInvokeEmitsCallbacksFromContext(t *testing.T) {
	model := language.NewFakeChatModel(language.WithResponses(messages.AI("ok")))
	agent, err := CreateAgent(model, nil)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	rec := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(rec))
	if _, err := agent.Invoke(ctx, []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	kinds := make([]callbacks.EventKind, 0, len(rec.Events()))
	for _, ev := range rec.Events() {
		kinds = append(kinds, ev.Kind)
	}
	want := []callbacks.EventKind{
		callbacks.EventChatModelStart,
		callbacks.EventChatModelEnd,
	}
	if !reflect.DeepEqual(kinds, want) {
		t.Fatalf("context callback events = %v, want %v", kinds, want)
	}
}
