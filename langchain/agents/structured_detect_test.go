package agents

// Direct tests of the structured-output model-node decision and retry
// machinery (detectStructuredOutput + handleStructuredOutputError), the
// functional middleware adapters' identity, the stream bridge's wire-index
// bucketing, and the Debug logging path of InvokeWithStateOptions.

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
)

func personToolSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"name": schema.String("person name"),
		"age":  schema.Integer("person age"),
	}, "name", "age")
}

func personBinding(t *testing.T) OutputToolBinding {
	t.Helper()
	binding, err := OutputToolBindingFromSchemaSpec(NewSchemaSpec(personToolSchema(), WithSchemaName("person")))
	if err != nil {
		t.Fatalf("binding: %v", err)
	}
	return binding
}

func aiCallingStructured(name string, args map[string]any) messages.Message {
	msg := messages.AI("")
	msg.ToolCalls = []messages.ToolCall{{ID: "call_" + name, Name: name, Args: args}}
	return msg
}

// Every HandleErrors form's retry/raise decision and message.
func TestHandleStructuredOutputErrorForms(t *testing.T) {
	exc := errors.New("boom")
	cases := []struct {
		name     string
		strategy *ToolStrategy
		want     bool
		contains string
	}{
		{"nil strategy", nil, false, ""},
		{"nil handle retries with the template", &ToolStrategy{}, true, "Error: boom\n Please fix your mistakes."},
		{"false never retries", &ToolStrategy{HandleErrors: false}, false, ""},
		{"true retries with the template", &ToolStrategy{HandleErrors: true}, true, "Error: boom"},
		{"string is the custom message", &ToolStrategy{HandleErrors: "try again nicely"}, true, "try again nicely"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			retry, message := handleStructuredOutputError(tc.strategy, exc)
			if retry != tc.want {
				t.Fatalf("retry = %v, want %v", retry, tc.want)
			}
			if tc.contains != "" && !strings.Contains(message, tc.contains) {
				t.Fatalf("message = %q, want it to contain %q", message, tc.contains)
			}
			if tc.contains == "" && message != "" {
				t.Fatalf("message = %q, want empty", message)
			}
		})
	}

	t.Run("func renders the message", func(t *testing.T) {
		retry, message := handleStructuredOutputError(
			&ToolStrategy{HandleErrors: func(err error) string { return "custom: " + err.Error() }}, exc)
		if !retry || message != "custom: boom" {
			t.Fatalf("retry=%v message=%q", retry, message)
		}
	})

	t.Run("type list matches the error chain", func(t *testing.T) {
		strategy := &ToolStrategy{HandleErrors: []string{"OutputParserException"}}
		wrapped := &lcerrors.OutputParserException{Message: "bad json"}
		if retry, _ := handleStructuredOutputError(strategy, wrapped); !retry {
			t.Fatal("matched type must retry")
		}
		if retry, _ := handleStructuredOutputError(strategy, errors.New("other")); retry {
			t.Fatal("unmatched type must raise")
		}
	})

	t.Run("unsupported form never retries", func(t *testing.T) {
		if retry, _ := handleStructuredOutputError(&ToolStrategy{HandleErrors: 42}, exc); retry {
			t.Fatal("an unsupported HandleErrors form must raise")
		}
	})
}

// detectStructuredOutput's decisions over the ToolStrategy and
// ProviderStrategy paths (the model-node structured-output exit).
func TestDetectStructuredOutputDecisions(t *testing.T) {
	toolSchema := personToolSchema()
	strategy := NewToolStrategy(toolSchema)
	bindings := map[string]OutputToolBinding{"person": personBinding(t)}
	finalNode := "agent"

	t.Run("empty and non-AI tails pass through", func(t *testing.T) {
		decision, cmd, retry, err := detectStructuredOutput(nil, bindings, &strategy, nil, finalNode)
		if decision != structuredPass || cmd != nil || retry != nil || err != nil {
			t.Fatalf("empty: %v %v %v %v", decision, cmd, retry, err)
		}
		decision, cmd, retry, err = detectStructuredOutput(
			[]messages.Message{messages.Human("hi")}, bindings, &strategy, nil, finalNode)
		if decision != structuredPass || cmd != nil || retry != nil || err != nil {
			t.Fatalf("human tail: %v %v %v %v", decision, cmd, retry, err)
		}
	})

	t.Run("single match returns the terminal command", func(t *testing.T) {
		ai := aiCallingStructured("person", map[string]any{"name": "Ada", "age": 37})
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{messages.Human("hi"), ai}, bindings, &strategy, nil, finalNode)
		if err != nil || retry != nil {
			t.Fatalf("err=%v retry=%v", err, retry)
		}
		if decision != structuredDone || cmd == nil {
			t.Fatalf("decision=%v cmd=%v", decision, cmd)
		}
		parsed, ok := cmd.Update["structured_response"].(map[string]any)
		if !ok || parsed["name"] != "Ada" {
			t.Fatalf("structured_response = %#v", cmd.Update["structured_response"])
		}
		updated, ok := cmd.Update["messages"].([]messages.Message)
		if !ok || len(updated) != 3 || updated[2].ToolCallID != "call_person" {
			t.Fatalf("messages update = %#v", cmd.Update["messages"])
		}
		if !strings.Contains(updated[2].Content, "Returning structured response") {
			t.Fatalf("tool message content = %q, want the default template", updated[2].Content)
		}
	})

	t.Run("custom tool message content wins", func(t *testing.T) {
		custom := NewToolStrategy(toolSchema, WithToolMessageContent("person captured"))
		ai := aiCallingStructured("person", map[string]any{"name": "Ada", "age": 37})
		_, cmd, _, err := detectStructuredOutput(
			[]messages.Message{ai}, bindings, &custom, nil, finalNode)
		if err != nil || cmd == nil {
			t.Fatalf("err=%v cmd=%v", err, cmd)
		}
		updated := cmd.Update["messages"].([]messages.Message)
		if updated[1].Content != "person captured" {
			t.Fatalf("content = %q", updated[1].Content)
		}
	})

	t.Run("validation failure retries with the template", func(t *testing.T) {
		ai := aiCallingStructured("person", map[string]any{"name": "Ada"})
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, bindings, &strategy, nil, finalNode)
		if err != nil || cmd != nil {
			t.Fatalf("err=%v cmd=%v", err, cmd)
		}
		if decision != structuredRetry || len(retry) != 1 {
			t.Fatalf("decision=%v retry=%v", decision, retry)
		}
		if !strings.Contains(retry[0].Content, "Please fix your mistakes") {
			t.Fatalf("retry content = %q", retry[0].Content)
		}
		if retry[0].Name != "person" {
			t.Fatalf("retry tool name = %q", retry[0].Name)
		}
	})

	t.Run("validation failure raises when retries are off", func(t *testing.T) {
		noRetry := NewToolStrategy(toolSchema, WithHandleErrors(false))
		ai := aiCallingStructured("person", map[string]any{"name": "Ada"})
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, bindings, &noRetry, nil, finalNode)
		if cmd != nil || retry != nil {
			t.Fatalf("cmd=%v retry=%v", cmd, retry)
		}
		if decision != structuredPass {
			t.Fatalf("decision=%v", decision)
		}
		var validationErr *StructuredOutputValidationError
		if !errors.As(err, &validationErr) || validationErr.ToolName != "person" {
			t.Fatalf("err = %v, want StructuredOutputValidationError(person)", err)
		}
	})

	t.Run("multiple matching calls retry then raise", func(t *testing.T) {
		ai := messages.AI("")
		ai.ToolCalls = []messages.ToolCall{
			{ID: "c1", Name: "person", Args: map[string]any{"name": "Ada", "age": 37}},
			{ID: "c2", Name: "person", Args: map[string]any{"name": "Bob", "age": 40}},
		}
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, bindings, &strategy, nil, finalNode)
		if err != nil || cmd != nil {
			t.Fatalf("err=%v cmd=%v", err, cmd)
		}
		if decision != structuredRetry || len(retry) != 2 {
			t.Fatalf("decision=%v retry=%d", decision, len(retry))
		}

		noRetry := NewToolStrategy(toolSchema, WithHandleErrors(false))
		decision, cmd, retry, err = detectStructuredOutput(
			[]messages.Message{ai}, bindings, &noRetry, nil, finalNode)
		if cmd != nil || retry != nil || decision != structuredPass {
			t.Fatalf("decision=%v cmd=%v retry=%v", decision, cmd, retry)
		}
		var multiErr *MultipleStructuredOutputsError
		if !errors.As(err, &multiErr) || !reflect.DeepEqual(multiErr.ToolNames, []string{"person", "person"}) {
			t.Fatalf("err = %v, want MultipleStructuredOutputsError", err)
		}
	})

	t.Run("unmatched tool calls pass through", func(t *testing.T) {
		ai := aiCallingStructured("other_tool", map[string]any{"x": 1})
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, bindings, &strategy, nil, finalNode)
		if decision != structuredPass || cmd != nil || retry != nil || err != nil {
			t.Fatalf("decision=%v cmd=%v retry=%v err=%v", decision, cmd, retry, err)
		}
	})

	provider := NewProviderStrategy(personToolSchema())
	t.Run("provider strategy parses a text response", func(t *testing.T) {
		ai := messages.AI(`{"name": "Ada", "age": 37}`)
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, nil, nil, &provider, finalNode)
		if err != nil || retry != nil {
			t.Fatalf("err=%v retry=%v", err, retry)
		}
		if decision != structuredDone || cmd == nil {
			t.Fatalf("decision=%v cmd=%v", decision, cmd)
		}
		parsed := cmd.Update["structured_response"].(map[string]any)
		if parsed["name"] != "Ada" {
			t.Fatalf("structured_response = %#v", parsed)
		}
		if len(cmd.Goto) != 1 || cmd.Goto[0] != finalNode {
			t.Fatalf("goto = %+v, want the final node", cmd.Goto)
		}
	})

	t.Run("provider strategy invalid text raises", func(t *testing.T) {
		ai := messages.AI("{not json")
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, nil, nil, &provider, finalNode)
		if cmd != nil || retry != nil || decision != structuredPass {
			t.Fatalf("decision=%v cmd=%v retry=%v", decision, cmd, retry)
		}
		var validationErr *StructuredOutputValidationError
		if !errors.As(err, &validationErr) || validationErr.ToolName != "response_format" {
			t.Fatalf("err = %v, want the response_format validation error", err)
		}
	})

	t.Run("provider strategy with tool calls passes", func(t *testing.T) {
		ai := aiCallingStructured("echo", map[string]any{"x": 1})
		decision, cmd, retry, err := detectStructuredOutput(
			[]messages.Message{ai}, nil, nil, &provider, finalNode)
		if decision != structuredPass || cmd != nil || retry != nil || err != nil {
			t.Fatalf("decision=%v cmd=%v retry=%v err=%v", decision, cmd, retry, err)
		}
	})
}

// The functional middleware adapters identify themselves with the wrapped
// function's address (Python derives per-function middleware classes): the
// same function lifted twice collides, two functions do not.
func TestFunctionalAdapterIdentityAndErrors(t *testing.T) {
	fn := WrapToolCallFunc(func(ctx context.Context, request middleware.ToolCallRequest, handler middleware.ToolHandler) (messages.Message, error) {
		return handler(ctx, request)
	})
	other := WrapToolCallFunc(func(ctx context.Context, request middleware.ToolCallRequest, handler middleware.ToolHandler) (messages.Message, error) {
		return handler(ctx, request)
	})
	first, ok := FuncWrapToolCall(fn).(MiddlewareNamer)
	if !ok {
		t.Fatalf("adapter = %T, want a MiddlewareNamer", first)
	}
	second, ok := FuncWrapToolCall(other).(MiddlewareNamer)
	if !ok {
		t.Fatalf("adapter = %T, want a MiddlewareNamer", second)
	}
	if first.Name() != FuncWrapToolCall(fn).(MiddlewareNamer).Name() {
		t.Fatal("the same function must produce a stable identity")
	}
	if first.Name() == second.Name() {
		t.Fatal("different functions must not collide")
	}
	dynamic, ok := DynamicPrompt(func(ctx context.Context, request middleware.ModelRequest) (any, error) {
		return nil, nil
	}).(MiddlewareNamer)
	if !ok || dynamic.Name() == "" {
		t.Fatal("dynamic prompt adapters must carry a name")
	}

	// A DynamicPromptFunc that fails propagates its error through the
	// WrapModelCall hook.
	failing := DynamicPrompt(func(ctx context.Context, request middleware.ModelRequest) (any, error) {
		return nil, errors.New("prompt exploded")
	})
	hook, ok := failing.(WrapModelCallHook)
	if !ok {
		t.Fatalf("adapter = %T, want a WrapModelCallHook", failing)
	}
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	agent, err := CreateAgent(model, nil, WithAgentMiddleware(hook))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err = agent.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err == nil || !strings.Contains(err.Error(), "prompt exploded") {
		t.Fatalf("err = %v, want the prompt failure", err)
	}
}

// The stream bridge buckets name-less tool-call indexes by wire string and
// position, never colliding with allocated source indexes.
func TestToolWireIndexBuckets(t *testing.T) {
	bridge := &streamChunkBridge{wireIndices: map[string]int{}, takenWires: map[int]bool{}}
	idx, allocated := bridge.toolWireIndex(map[string]any{"index": 3}, 0)
	if !allocated || idx != 3 {
		t.Fatalf("source int index: idx=%d allocated=%v", idx, allocated)
	}
	idx, allocated = bridge.toolWireIndex(map[string]any{"index": 3.0}, 0)
	if allocated || idx != 3 {
		t.Fatalf("same float index must reuse: idx=%d allocated=%v", idx, allocated)
	}
	strIdx, allocated := bridge.toolWireIndex(map[string]any{"index": "w1"}, 0)
	if !allocated {
		t.Fatal("string keys allocate a fresh index")
	}
	again, allocated := bridge.toolWireIndex(map[string]any{"index": "w1"}, 0)
	if allocated || again != strIdx {
		t.Fatalf("string keys stay stable: %d vs %d", again, strIdx)
	}
	posIdx, allocated := bridge.toolWireIndex(map[string]any{}, 7)
	if !allocated || posIdx == strIdx {
		t.Fatalf("position buckets allocate distinct indexes: pos=%d str=%d", posIdx, strIdx)
	}
}

// Debug-enabled agents log at invoke start/end without changing results.
func TestInvokeWithStateOptionsDebugPath(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)}, WithAgentDebug(true))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, interrupts, err := agent.InvokeWithStateOptions(
		t.Context(), []messages.Message{messages.Human("hi")}, graphpkg.Options{})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if interrupts != nil {
		t.Fatalf("interrupts = %v", interrupts)
	}
	msgs, ok := state["messages"].([]messages.Message)
	if !ok || len(msgs) != 2 || msgs[1].Content != "done" {
		t.Fatalf("state messages = %#v", state["messages"])
	}
}

// sameStrategyInstance keys on pointer identity across the three strategy
// types; mismatched types and non-pointer values never match.
func TestSameStrategyInstance(t *testing.T) {
	tool := &ToolStrategy{}
	provider := &ProviderStrategy{}
	auto := &AutoStrategy{}
	if !sameStrategyInstance(tool, tool) || !sameStrategyInstance(provider, provider) || !sameStrategyInstance(auto, auto) {
		t.Fatal("identical pointers must match")
	}
	if sameStrategyInstance(tool, &ToolStrategy{}) {
		t.Fatal("distinct pointers must not match")
	}
	if sameStrategyInstance(tool, provider) || sameStrategyInstance(provider, auto) {
		t.Fatal("mismatched types must not match")
	}
	if sameStrategyInstance(nil, nil) || sameStrategyInstance(tool, nil) || sameStrategyInstance("x", "x") {
		t.Fatal("nils and unhandled types must not match")
	}
}

// toolChoiceKey renders the bind kwargs key for every accepted choice shape.
func TestToolChoiceKey(t *testing.T) {
	if got := toolChoiceKey(nil); got != "" {
		t.Fatalf("nil = %q", got)
	}
	if got := toolChoiceKey("auto"); got != "auto" {
		t.Fatalf("string = %q", got)
	}
	if got := toolChoiceKey(language.ToolChoice("any")); got != "any" {
		t.Fatalf("ToolChoice = %q", got)
	}
	if got := toolChoiceKey(42); got != "42" {
		t.Fatalf("default = %q", got)
	}
}

// hitlInterruptStub is an interrupt-mode HITL middleware double: the
// interrupter gate on, plus the dedicated AfterModelNodeHook.
type hitlInterruptStub struct {
	enabled bool
}

func (m hitlInterruptStub) HitlInterruptEnabled() bool { return m.enabled }

func (m hitlInterruptStub) AfterModelNode(ctx context.Context, state map[string]any) (map[string]any, error) {
	return state, nil
}

// hitlDisabledStub is a distinct type (CreateAgent rejects duplicate
// middleware instances by name) that carries the interrupt gate OFF.
type hitlDisabledStub struct{}

func (hitlDisabledStub) HitlInterruptEnabled() bool { return false }

func (hitlDisabledStub) AfterModelNode(ctx context.Context, state map[string]any) (map[string]any, error) {
	return state, nil
}

// At most one interrupt-mode HITL middleware is supported: two enabled ones
// fail the build (validateSingleInterruptHITL via buildHITLNode).
func TestCreateAgentRejectsMultipleInterruptMiddleware(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{messages.AI("done")}}
	_, err := CreateAgent(model, nil,
		WithAgentMiddleware(hitlInterruptStub{enabled: true}, hitlInterruptStub{enabled: true}))
	if err == nil || !strings.Contains(err.Error(), HITLNodeName) {
		t.Fatalf("err = %v, want the single-HITL-middleware error", err)
	}
	// A disabled interrupter does not count toward the limit.
	if _, err = CreateAgent(model, nil,
		WithAgentMiddleware(hitlDisabledStub{}, hitlInterruptStub{enabled: true})); err != nil {
		t.Fatalf("disabled interrupter must not count: %v", err)
	}
}

// tracePolicyStub exposes a payload policy through the middleware chain.
type tracePolicyStub struct {
	cfg middleware.TracePolicyConfig
}

func (m tracePolicyStub) TracePolicy() middleware.TracePolicyConfig { return m.cfg }

func (m tracePolicyStub) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	return handler(ctx, request)
}

// applyMiddlewareTracePolicy installs a payload-policy manager over the
// context's manager when the middleware declares transforms, and leaves the
// context untouched when it does not (or there is no manager to protect).
func TestApplyMiddlewareTracePolicy(t *testing.T) {
	ctx := t.Context()

	// No manager in the context: a transform-carrying policy returns the
	// context unchanged (and the manager signal stays absent).
	withPolicy := applyMiddlewareTracePolicy(ctx,
		tracePolicyStub{cfg: middleware.TracePolicyConfig{
			ProcessInputs: func(value any) any { return value },
		}})
	if _, has := callbacks.ManagerFromContext(withPolicy); has {
		t.Fatal("no manager in, no manager out")
	}

	// A manager present: the policy manager is installed over it.
	manager := callbacks.NewManager(callbacks.NewRecorder())
	base := callbacks.ContextWithManager(ctx, manager)
	wrapped := applyMiddlewareTracePolicy(base,
		tracePolicyStub{cfg: middleware.TracePolicyConfig{
			ProcessInputs: func(value any) any { return value },
		}})
	if wrapped == base {
		t.Fatal("a policy over a live manager must install a new manager")
	}
	if got, has := callbacks.ManagerFromContext(wrapped); !has || got.Empty() {
		t.Fatal("wrapped context must carry a non-empty manager")
	}

	// Both transforms nil: no install even over a live manager.
	untouched := applyMiddlewareTracePolicy(base, tracePolicyStub{})
	if untouched != base {
		t.Fatal("a nil-policy middleware must leave the context unchanged")
	}
	// A non-provider middleware leaves the context unchanged.
	untouched = applyMiddlewareTracePolicy(base, hitlInterruptStub{})
	if untouched != base {
		t.Fatal("a non-provider middleware must leave the context unchanged")
	}
}
