package agents

// Ports of the Python structured-output strategy tests plus the new
// coverage this item adds:
//
//   - test_response_format.py: the structured_response assertion matrix
//     (raw schema / ToolStrategy / oneOf union / ProviderStrategy) and the
//     anonymous-schema auto-detection guard;
//   - middleware/implementations/test_model_refusal.py:139-154
//     (test_refusal_with_provider_strategy): guarded -> ModelRefusalError,
//     unguarded -> StructuredOutputValidationError;
//   - middleware/implementations/test_structured_output_retry.py: the
//     HandleErrors validation-retry reachability (the HandleErrors
//     retry/raise split) plus, since the ToolStrategy parse moved inside the
//     wrap_model_call chain (structuredModelOutput), the middleware retry
//     variants — ported in structured_output_retry_test.go for the Tool
//     strategy and here for the Provider strategy;
//   - (a) middleware-provided ModelResponse.StructuredResponse commits to
//     state (factory.py:271-274);
//   - (b) ModelSettingsBinder + ProviderStrategy: the settings bind no
//     longer suppresses the native structured path, so the schema must
//     reach the model;
//   - (c) streaming + ProviderStrategy: StructuredStreamer gets the schema
//     on the wire, non-implementers fall back to plain Stream, and the
//     failure path raises *StructuredOutputValidationError;
//   - (d) strict hint: a StrictStructuredCaller model receives &true, a
//     StructuredCaller-only model takes InvokeStructured with no hint.

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
)

// --- test models ---------------------------------------------------------

// strictStructuredSequenceModel implements language.StrictStructuredCaller
// (and StructuredCaller) over *sequenceModel, recording whether the strict
// entry point was used, the hint it received, and the schema.
type strictStructuredSequenceModel struct {
	*sequenceModel
	strictCalled    bool
	strictHint      *bool
	plainStructured bool
	nativeSchema    schema.Schema
}

func (m *strictStructuredSequenceModel) InvokeStructuredStrict(
	_ context.Context, _ []messages.Message, sch schema.Schema, strict *bool,
) (messages.Message, error) {
	m.strictCalled = true
	if strict != nil {
		v := *strict
		m.strictHint = &v
	}
	return m.structuredCall(sch)
}

// InvokeStructured records the hint-less fallback entry point. When the
// agent picked the strict interface this stays uncalled.
func (m *strictStructuredSequenceModel) InvokeStructured(
	_ context.Context, _ []messages.Message, sch schema.Schema,
) (messages.Message, error) {
	m.plainStructured = true
	return m.structuredCall(sch)
}

func (m *strictStructuredSequenceModel) structuredCall(sch schema.Schema) (messages.Message, error) {
	m.nativeSchema = sch
	m.sequenceModel.mu.Lock()
	defer m.sequenceModel.mu.Unlock()
	if m.sequenceModel.idx >= len(m.sequenceModel.responses) {
		return messages.Message{}, fmt.Errorf("strictStructuredSequenceModel: no more responses (call %d)", m.sequenceModel.idx+1)
	}
	resp := m.sequenceModel.responses[m.sequenceModel.idx]
	m.sequenceModel.idx++
	return resp, nil
}

func (m *strictStructuredSequenceModel) BindTools(boundTools []coretools.Tool) (language.ChatModel, error) {
	if _, err := m.sequenceModel.BindTools(boundTools); err != nil {
		return nil, err
	}
	return m, nil
}

// structuredStreamerModel implements language.StructuredStreamer: the schema
// is recorded and the scripted response is streamed as one chunk. Plain
// Stream is also counted so tests can prove which path the agent took.
type structuredStreamerModel struct {
	*sequenceModel
	streamStructuredCalls int
	plainStreamCalls      int
	streamedSchema        schema.Schema
}

// takeResponse dequeues the next scripted response (sequenceModel's queue is
// shared with its own Invoke/Stream).
func (m *structuredStreamerModel) takeResponse() (messages.Message, error) {
	m.sequenceModel.mu.Lock()
	defer m.sequenceModel.mu.Unlock()
	if m.sequenceModel.idx >= len(m.sequenceModel.responses) {
		return messages.Message{}, fmt.Errorf("structuredStreamerModel: no more responses (call %d)", m.sequenceModel.idx+1)
	}
	resp := m.sequenceModel.responses[m.sequenceModel.idx]
	m.sequenceModel.idx++
	return resp, nil
}

func (m *structuredStreamerModel) StreamStructured(
	_ context.Context, _ []messages.Message, sch schema.Schema, _ ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.streamStructuredCalls++
	m.streamedSchema = sch
	resp, err := m.takeResponse()
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{resp}), nil
}

// Stream records the plain fallback path so tests can assert it stayed
// uncalled for a StructuredStreamer model.
func (m *structuredStreamerModel) Stream(_ context.Context, _ []messages.Message, _ ...runnables.Option) (runnables.Stream[messages.Message], error) {
	m.plainStreamCalls++
	resp, err := m.takeResponse()
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{resp}), nil
}

func (m *structuredStreamerModel) BindTools(boundTools []coretools.Tool) (language.ChatModel, error) {
	if _, err := m.sequenceModel.BindTools(boundTools); err != nil {
		return nil, err
	}
	return m, nil
}

// settingsBoundStructuredModel implements BOTH ModelSettingsBinder and
// language.StructuredCaller: the old settingsBound suppression used to skip
// the native structured path for exactly this combination.
type settingsBoundStructuredModel struct {
	*sequenceModel
	settings      []map[string]any
	structuredAt  []schema.Schema
	structuredHit bool
}

func (m *settingsBoundStructuredModel) BindModelSettings(settings map[string]any) (language.ChatModel, error) {
	m.settings = append(m.settings, settings)
	return m, nil
}

func (m *settingsBoundStructuredModel) InvokeStructured(
	_ context.Context, _ []messages.Message, sch schema.Schema,
) (messages.Message, error) {
	m.structuredHit = true
	m.structuredAt = append(m.structuredAt, sch)
	m.sequenceModel.mu.Lock()
	defer m.sequenceModel.mu.Unlock()
	if m.sequenceModel.idx >= len(m.sequenceModel.responses) {
		return messages.Message{}, fmt.Errorf("settingsBoundStructuredModel: no more responses (call %d)", m.sequenceModel.idx+1)
	}
	resp := m.sequenceModel.responses[m.sequenceModel.idx]
	m.sequenceModel.idx++
	return resp, nil
}

func (m *settingsBoundStructuredModel) BindTools(boundTools []coretools.Tool) (language.ChatModel, error) {
	if _, err := m.sequenceModel.BindTools(boundTools); err != nil {
		return nil, err
	}
	return m, nil
}

// refusalMessage builds the Go form of Python's ANTHROPIC_REFUSAL fixture
// (test_model_refusal.py:127-130): an AI message whose only content is the
// standardized refusal block.
func refusalMessage(text string) messages.Message {
	msg := messages.AI("")
	msg.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: text}}
	return msg
}

// --- (a) middleware-provided StructuredResponse ---------------------------

// TestMiddlewareStructuredResponseCommitsToState ports the _build_commands
// behavior (factory.py:271-274: `if model_response.structured_response is not
// None: state["structured_response"] = ...`): a wrap_model_call middleware
// that answers the model call itself with a ModelResponse carrying
// StructuredResponse commits that value to state and ends the run — the
// inner handler (the real model) is never invoked.
func TestMiddlewareStructuredResponseCommitsToState(t *testing.T) {
	model := &sequenceModel{} // no responses: any handler call would fail
	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewProviderStrategy(answerSchema())),
		WithAgentMiddleware(FuncWrapModelCall(func(_ context.Context, _ middleware.ModelRequest, _ middleware.ModelHandler) (middleware.ModelResponse, error) {
			return middleware.ModelResponse{
				Result:             []messages.Message{messages.AI(`{"text": "answered"}`)},
				StructuredResponse: map[string]any{"text": "from-middleware"},
			}, nil
		})),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["text"] != "from-middleware" {
		t.Fatalf("expected middleware-provided structured_response, got %#v", state["structured_response"])
	}
	if len(model.invocations) != 0 {
		t.Fatalf("expected the model handler to stay uncalled, got %d invocations", len(model.invocations))
	}
	msgs, _ := state["messages"].([]messages.Message)
	if len(msgs) != 2 || msgs[1].Content != `{"text": "answered"}` {
		t.Fatalf("expected [human, middleware AI message], got %#v", msgs)
	}
}

// --- provider parse errors inside the wrap_model_call chain ---------------

// TestRefusalWithProviderStrategy ports test_model_refusal.py:139-154
// (test_refusal_with_provider_strategy): a refusing model under a
// ProviderStrategy raises StructuredOutputValidationError when unguarded,
// and ModelRefusalError when ModelRefusalMiddleware guards the call (it
// inspects the validation error's AI message before re-raising).
func TestRefusalWithProviderStrategy(t *testing.T) {
	newModel := func() *sequenceModel {
		return &sequenceModel{responses: []messages.Message{refusalMessage("Cannot answer.")}}
	}

	unguarded, err := CreateAgent(newModel(), nil, WithAgentResponseFormat(NewProviderStrategy(answerSchema())))
	if err != nil {
		t.Fatalf("create unguarded agent: %v", err)
	}
	_, err = unguarded.Invoke(t.Context(), []messages.Message{messages.Human("request")})
	if err == nil {
		t.Fatal("unguarded: expected StructuredOutputValidationError, got nil")
	}
	validation, ok := errors.AsType[*StructuredOutputValidationError](err)
	if !ok {
		t.Fatalf("unguarded: expected *StructuredOutputValidationError, got %T (%v)", err, err)
	}
	if validation.ToolName != "response_format" {
		t.Fatalf("unguarded: expected the dict-schema name fallback \"response_format\" (factory.py:1283-1290), got %q", validation.ToolName)
	}

	guarded, err := CreateAgent(newModel(), nil,
		WithAgentResponseFormat(NewProviderStrategy(answerSchema())),
		WithAgentMiddleware(middleware.NewModelRefusalMiddleware()),
	)
	if err != nil {
		t.Fatalf("create guarded agent: %v", err)
	}
	_, err = guarded.Invoke(t.Context(), []messages.Message{messages.Human("request")})
	if err == nil {
		t.Fatal("guarded: expected ModelRefusalError, got nil")
	}
	var refusal *lcerrors.ModelRefusalError
	if !errors.As(err, &refusal) {
		t.Fatalf("guarded: expected *lcerrors.ModelRefusalError, got %T (%v)", err, err)
	}
}

// TestProviderStrategyParseErrorRetriedByMiddleware ports the retry shape of
// test_structured_output_retry.py to the ProviderStrategy path — the one
// place a Go middleware can observe a structured-output parse failure,
// because the provider parse runs inside the wrap_model_call chain (Python
// parses in _execute_model_sync, factory.py:1532 + 1283-1290). The retry
// middleware catches StructuredOutputValidationError, appends a corrective
// human message, and re-invokes; the second (valid) response commits.
func TestProviderStrategyParseErrorRetriedByMiddleware(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		messages.AI("this is not json"),
		messages.AI(`{"text": "fixed"}`),
	}}
	agent, err := CreateAgent(model, nil,
		WithAgentResponseFormat(NewProviderStrategy(answerSchema())),
		WithAgentMiddleware(FuncWrapModelCall(func(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
			resp, err := handler(ctx, request)
			for attempt := 0; err != nil && attempt < 2; attempt++ {
				validation, ok := errors.AsType[*StructuredOutputValidationError](err)
				if !ok {
					return middleware.ModelResponse{}, err
				}
				msgs := append([]messages.Message(nil), request.Messages...)
				msgs = append(msgs, validation.AIMessage, messages.Human(
					fmt.Sprintf("Your previous response was:\n%s\n\nError: %s. Please try again with a valid response.",
						messages.Text(validation.AIMessage), validation.Error())))
				overridden, oerr := request.Override(middleware.WithMessages(msgs))
				if oerr != nil {
					return middleware.ModelResponse{}, oerr
				}
				request = overridden
				resp, err = handler(ctx, request)
			}
			return resp, err
		})),
	)
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("what is the answer?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["text"] != "fixed" {
		t.Fatalf("expected retried structured_response with text=fixed, got %#v", state["structured_response"])
	}
	if len(model.invocations) != 2 {
		t.Fatalf("expected exactly 2 model invocations (initial + retry), got %d", len(model.invocations))
	}
	// The retried call must have seen the corrective feedback.
	retried := model.invocations[1]
	hasFeedback := false
	for _, m := range retried {
		if m.Role == messages.RoleHuman && strings.Contains(m.Content, "Please try again") {
			hasFeedback = true
		}
	}
	if !hasFeedback {
		t.Fatalf("expected the retry to carry the corrective human message, got %#v", retried)
	}
}

// --- HandleErrors validation retry (test_structured_output_retry.py) ------

// TestToolStrategyHandleErrorsValidationRetry ports the validation-retry
// reachability of test_structured_output_retry.py to Go's raw-schema world:
// OutputToolBinding.Parse best-effort validates tool-call args against the
// schema (a deliberate divergence from Python's raw-dict no-validation
// warning, structured_output.py:225-232), so a schema-violating call reaches
// HandleErrors. handle_errors=false raises StructuredOutputValidationError
// immediately (Python's handle_errors=False + StructuredOutputError); the
// default true injects a corrective ToolMessage and the corrected second
// call commits.
func TestToolStrategyHandleErrorsValidationRetry(t *testing.T) {
	toolName := NewToolStrategy(weatherSchema()).SchemaSpecs[0].Name

	t.Run("handle_errors_false_raises_validation_error", func(t *testing.T) {
		model := &sequenceModel{responses: []messages.Message{{
			Role: messages.RoleAI,
			// temperature is required by weatherSchema but typed wrong here —
			// and missing entirely on the raise path.
			ToolCalls: []messages.ToolCall{{ID: "1", Name: toolName, Args: map[string]any{"condition": "sunny"}}},
		}}}
		agent, err := CreateAgent(model, nil,
			WithAgentResponseFormat(NewToolStrategy(weatherSchema(), WithHandleErrors(false))))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		_, err = agent.Invoke(t.Context(), []messages.Message{messages.Human("weather?")})
		if _, ok := errors.AsType[*StructuredOutputValidationError](err); !ok {
			t.Fatalf("expected StructuredOutputValidationError, got %T (%v)", err, err)
		}
		if len(model.invocations) != 1 {
			t.Fatalf("expected a single model call with handle_errors=false, got %d", len(model.invocations))
		}
	})

	t.Run("default_retries_with_corrective_tool_message", func(t *testing.T) {
		model := &sequenceModel{responses: []messages.Message{
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
				// Wrong type for temperature: "not-a-number" vs schema number.
				{ID: "1", Name: toolName, Args: map[string]any{"temperature": "not-a-number", "condition": "sunny"}},
			}},
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
				{ID: "2", Name: toolName, Args: map[string]any{"temperature": 72.5, "condition": "sunny"}},
			}},
		}}
		agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewToolStrategy(weatherSchema())))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		structured, ok := state["structured_response"].(map[string]any)
		if !ok || structured["condition"] != "sunny" {
			t.Fatalf("expected retried structured_response, got %#v", state["structured_response"])
		}
		if len(model.invocations) != 2 {
			t.Fatalf("expected 2 model calls (invalid + corrected), got %d", len(model.invocations))
		}
		msgs, _ := state["messages"].([]messages.Message)
		var corrective *messages.Message
		for i := range msgs {
			if msgs[i].Role == messages.RoleTool && msgs[i].ToolCallID == "1" && strings.HasPrefix(msgs[i].Content, "Error:") {
				corrective = &msgs[i]
			}
		}
		if corrective == nil {
			t.Fatalf("expected a corrective error ToolMessage answering call 1, got %#v", msgs)
		}
	})
}

// TestOutputToolBindingParseValidation pins OutputToolBinding.Parse's
// best-effort validation directly: valid args pass through as the ORIGINAL
// map, schema violations fail with the core parser's error, and a schema-less
// binding does not validate at all.
func TestOutputToolBindingParseValidation(t *testing.T) {
	binding, err := OutputToolBindingFromSchemaSpec(NewSchemaSpec(weatherSchema()))
	if err != nil {
		t.Fatalf("binding: %v", err)
	}

	args := map[string]any{"temperature": float64(75), "condition": "sunny"}
	parsed, err := binding.Parse(args)
	if err != nil {
		t.Fatalf("valid args: %v", err)
	}
	if !reflect.DeepEqual(parsed, args) {
		t.Fatalf("expected the original args map back, got %#v", parsed)
	}

	if _, err := binding.Parse(map[string]any{"condition": "sunny"}); err == nil {
		t.Fatal("expected missing-required failure, got nil")
	} else if _, ok := errors.AsType[*lcerrors.OutputParserException](err); !ok {
		t.Fatalf("expected *lcerrors.OutputParserException, got %T (%v)", err, err)
	}

	if _, err := binding.Parse(map[string]any{"temperature": "hot", "condition": "sunny"}); err == nil {
		t.Fatal("expected wrong-type failure, got nil")
	}

	// A schema-less binding never validates (len(schema)==0 is a no-op in
	// core's validator).
	bare := OutputToolBinding{}
	if parsed, err := bare.Parse(map[string]any{"anything": 1}); err != nil || parsed["anything"] != 1 {
		t.Fatalf("schema-less binding must pass through, got (%#v, %v)", parsed, err)
	}
}

// TestSchemaSpecsFromSchemaNestedOneOf pins the recursive variant expansion
// (Python _iter_variants, structured_output.py:255-267): a oneOf nested
// inside another oneOf's variant yields the LEAF variants, never the
// intermediate carrier.
func TestSchemaSpecsFromSchemaNestedOneOf(t *testing.T) {
	raw := schema.Schema{
		"oneOf": []any{
			map[string]any{
				"oneOf": []any{
					map[string]any{"type": "object", "title": "leaf_a"},
					schema.Schema{"type": "object", "title": "leaf_b"},
				},
			},
			map[string]any{"type": "object", "title": "leaf_c"},
		},
	}
	specs := schemaSpecsFromSchema(raw)
	names := make([]string, 0, len(specs))
	for _, spec := range specs {
		names = append(names, spec.Name)
	}
	if !reflect.DeepEqual(names, []string{"leaf_a", "leaf_b", "leaf_c"}) {
		t.Fatalf("expected nested oneOf to flatten to leaf specs, got %v", names)
	}
}

// --- test_response_format.py: structured_response assertion matrix --------

// TestResponseFormatStructuredResponseMatrix ports the structured_response
// assertions of test_response_format.py across the response-format
// permutations (TestResponseFormatAsModel.test_json_schema,
// TestResponseFormatAsToolStrategy.test_json_schema /
// test_union_of_json_schemas, TestResponseFormatAsProviderStrategy.
// test_json_schema): each permutation ends with the same structured_response
// and the documented message count (5 with a real tool call first on the
// tool path, 4 on the provider path).
func TestResponseFormatStructuredResponseMatrix(t *testing.T) {
	weatherData := map[string]any{"temperature": float64(75), "condition": "sunny"}
	locationData := map[string]any{"city": "New York", "country": "USA"}

	weatherCall := func(id string, args map[string]any) messages.Message {
		return messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
			{ID: id, Name: "weather_schema", Args: args},
		}}
	}
	weatherToolFirst := []messages.Message{
		{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{{ID: "1", Name: "get_weather", Args: map[string]any{}}}},
		weatherCall("2", weatherData),
	}

	assertWeather := func(t *testing.T, state map[string]any, wantMsgs int) {
		t.Helper()
		structured, ok := state["structured_response"].(map[string]any)
		if !ok || !reflect.DeepEqual(structured, weatherData) {
			t.Fatalf("structured_response mismatch: got %#v", state["structured_response"])
		}
		msgs, _ := state["messages"].([]messages.Message)
		if len(msgs) != wantMsgs {
			t.Fatalf("expected %d messages, got %d: %#v", wantMsgs, len(msgs), msgs)
		}
	}

	t.Run("raw_schema_auto_detects_tool_strategy", func(t *testing.T) {
		model := &sequenceModel{responses: weatherToolFirst}
		agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)},
			WithAgentResponseFormat(weatherSchema()))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		assertWeather(t, state, 5)
	})

	t.Run("tool_strategy_json_schema", func(t *testing.T) {
		model := &sequenceModel{responses: weatherToolFirst}
		agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)},
			WithAgentResponseFormat(NewToolStrategy(weatherSchema())))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		assertWeather(t, state, 5)
	})

	t.Run("tool_strategy_union_of_json_schemas", func(t *testing.T) {
		union := schema.Schema{"oneOf": []any{weatherSchema(), locationSchema()}}

		model := &sequenceModel{responses: weatherToolFirst}
		agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)}, WithAgentResponseFormat(NewToolStrategy(union)))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		assertWeather(t, state, 5)

		modelLocation := &sequenceModel{responses: []messages.Message{
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{{ID: "1", Name: "get_weather", Args: map[string]any{}}}},
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
				{ID: "2", Name: "location_schema", Args: locationData},
			}},
		}}
		agentLocation, err := CreateAgent(modelLocation, []coretools.Tool{newEchoTool(t)}, WithAgentResponseFormat(NewToolStrategy(union)))
		if err != nil {
			t.Fatalf("create location agent: %v", err)
		}
		stateLocation, err := agentLocation.InvokeWithState(t.Context(), []messages.Message{messages.Human("Where am I?")})
		if err != nil {
			t.Fatalf("invoke location: %v", err)
		}
		structured, ok := stateLocation["structured_response"].(map[string]any)
		if !ok || structured["city"] != "New York" {
			t.Fatalf("location structured_response mismatch: got %#v", stateLocation["structured_response"])
		}
		if msgs, _ := stateLocation["messages"].([]messages.Message); len(msgs) != 5 {
			t.Fatalf("expected 5 messages, got %d", len(msgs))
		}
	})

	t.Run("provider_strategy_json_schema", func(t *testing.T) {
		model := &sequenceModel{responses: []messages.Message{
			{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{{ID: "1", Name: "get_weather", Args: map[string]any{}}}},
			messages.AI(`{"temperature": 75, "condition": "sunny"}`),
		}}
		agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)},
			WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("What's the weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		assertWeather(t, state, 4)
	})
}

// TestAutoStrategyAnonymousSchemaNoNameMismatch ports
// TestResponseFormatAsModel.test_autostrategy_with_anonymous_json_schema:
// an untitled raw schema under AutoStrategy gets a random response_format_
// fallback name at build time, and the per-call ToolStrategy reuses the setup
// strategy — so the run never fails with the "which wasn't declared" error.
func TestAutoStrategyAnonymousSchemaNoNameMismatch(t *testing.T) {
	anonymous := schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"result": map[string]any{"type": "string"},
		},
		"required": []string{"result"},
	}
	// Tool-calling-only model: provider detection fails, so the effective
	// strategy is the setup ToolStrategy. The model never calls the
	// randomly-named structured tool, so the model<->model loop exhausts the
	// scripted responses — like Python's recursion_limit=1 run, any error
	// other than the "which wasn't declared" mismatch means the binding
	// phase passed.
	model := &sequenceModel{responses: []messages.Message{messages.AI("no tool call")}}
	agent, err := CreateAgent(model, nil, WithAgentResponseFormat(anonymous))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		if strings.Contains(err.Error(), "which wasn't declared") {
			t.Fatalf("tool name mismatch occurred: %v", err)
		}
		// Any other failure is past the binding phase (Python:
		// `except Exception: pass`).
	}
}

// --- (d) strict hint ------------------------------------------------------

// TestStrictStructuredCallerReceivesTrueHint covers factory.py:1470-1473's
// Go channel: under a ProviderStrategy, a model implementing
// language.StrictStructuredCaller is invoked through InvokeStructuredStrict
// with strict=&true (Python binds strict=True for OpenAI-compatible CC
// models); a StructuredCaller-only model keeps the hint-less InvokeStructured
// (Python never sends strict to non-OpenAI models).
func TestStrictStructuredCallerReceivesTrueHint(t *testing.T) {
	t.Run("strict_model_receives_true_hint", func(t *testing.T) {
		model := &strictStructuredSequenceModel{sequenceModel: &sequenceModel{responses: []messages.Message{
			messages.AI(`{"temperature":72,"condition":"sunny"}`),
		}}}
		agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("weather?")})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if !model.strictCalled {
			t.Fatal("expected InvokeStructuredStrict to be called")
		}
		if model.strictHint == nil || *model.strictHint != true {
			t.Fatalf("expected strict hint &true, got %#v", model.strictHint)
		}
		if model.plainStructured {
			t.Fatal("expected the hint-less InvokeStructured to stay uncalled when the strict interface is implemented")
		}
		if !reflect.DeepEqual(model.nativeSchema, weatherSchema()) {
			t.Fatalf("native schema mismatch: got %#v", model.nativeSchema)
		}
		structured, ok := state["structured_response"].(map[string]any)
		if !ok || structured["condition"] != "sunny" {
			t.Fatalf("expected structured_response, got %#v", state["structured_response"])
		}
	})

	t.Run("structured_caller_only_model_gets_no_hint", func(t *testing.T) {
		model := &nativeStructuredSequenceModel{sequenceModel: &sequenceModel{responses: []messages.Message{
			messages.AI(`{"temperature":72,"condition":"sunny"}`),
		}}}
		agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		if _, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("weather?")}); err != nil {
			t.Fatalf("invoke: %v", err)
		}
		if !model.nativeCalled {
			t.Fatal("expected the StructuredCaller fallback (InvokeStructured) to be used")
		}
		if !reflect.DeepEqual(model.nativeSchema, weatherSchema()) {
			t.Fatalf("native schema mismatch: got %#v", model.nativeSchema)
		}
		if len(model.sequenceModel.invocations) != 0 {
			t.Fatalf("expected zero plain Invoke calls, got %d", len(model.sequenceModel.invocations))
		}
	})
}

// --- (b) ModelSettingsBinder + ProviderStrategy ----------------------------

// TestModelSettingsBinderDoesNotSuppressNativeStructuredPath pins the
// settingsBound-suppression removal: a model implementing BOTH
// ModelSettingsBinder and language.StructuredCaller under a ProviderStrategy
// receives the response_format kwargs at the settings bind AND is routed
// through the native InvokeStructured — the schema must reach the model on
// both channels (Python threads the kwargs through bind_tools and the schema
// is on the wire either way).
func TestModelSettingsBinderDoesNotSuppressNativeStructuredPath(t *testing.T) {
	model := &settingsBoundStructuredModel{sequenceModel: &sequenceModel{responses: []messages.Message{
		messages.AI(`{"temperature":72,"condition":"sunny"}`),
	}}}
	agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("weather?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if len(model.settings) != 1 {
		t.Fatalf("expected one BindModelSettings call, got %#v", model.settings)
	}
	if rf, ok := model.settings[0]["response_format"].(map[string]any); !ok || rf["type"] != "json_schema" {
		t.Fatalf("expected response_format json_schema kwargs at the settings bind, got %#v", model.settings[0])
	}
	if !model.structuredHit {
		t.Fatal("expected the native InvokeStructured path to run despite the settings bind")
	}
	if len(model.structuredAt) != 1 || !reflect.DeepEqual(model.structuredAt[0], weatherSchema()) {
		t.Fatalf("native structured schema mismatch: got %#v", model.structuredAt)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response, got %#v", state["structured_response"])
	}
}

// --- (c) streaming + ProviderStrategy --------------------------------------

// TestStreamingProviderStrategyUsesStructuredStreamer proves the streaming
// schema delivery: a StructuredStreamer model is streamed through
// language.StreamStructured with the ProviderStrategy's schema (the schema
// reaches the wire), and the assembled output surfaces as
// structured_response in the terminal StreamEnd state.
func TestStreamingProviderStrategyUsesStructuredStreamer(t *testing.T) {
	model := &structuredStreamerModel{sequenceModel: &sequenceModel{responses: []messages.Message{
		messages.AI(`{"temperature":72,"condition":"sunny"}`),
	}}}
	agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("weather in Tokyo?")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	defer stream.Close()
	events := drainStream(t, stream)

	var end *StreamEvent
	for i := range events {
		if events[i].Type == StreamEnd {
			end = &events[i]
		}
	}
	if end == nil {
		t.Fatalf("expected a terminal StreamEnd event, got %v", eventTypes(events))
	}
	if end.Err != nil {
		t.Fatalf("stream errored: %v", end.Err)
	}

	if model.streamStructuredCalls != 1 {
		t.Fatalf("expected exactly one StreamStructured call, got %d", model.streamStructuredCalls)
	}
	if !reflect.DeepEqual(model.streamedSchema, weatherSchema()) {
		t.Fatalf("streamed schema mismatch: got %#v", model.streamedSchema)
	}
	if model.plainStreamCalls != 0 {
		t.Fatalf("expected zero plain Stream calls for a StructuredStreamer model, got %d", model.plainStreamCalls)
	}
	structured, ok := end.State["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response in the terminal state, got %#v", end.State["structured_response"])
	}
}

// TestStreamingProviderStrategyFallbackPlainStream proves the degrade: a
// model WITHOUT StructuredStreamer streams through plain m.Stream (schema
// not on the wire — the streaming symmetric of the non-StructuredCaller
// invoke fallback) and the assembled JSON still surfaces as
// structured_response via the in-chain parse.
func TestStreamingProviderStrategyFallbackPlainStream(t *testing.T) {
	model := newBindRecordingModel(
		language.ChatModelCapabilities{Streaming: true},
		messages.AI(`{"temperature":72,"condition":"sunny"}`),
	)
	agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("weather in Tokyo?")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	defer stream.Close()
	events := drainStream(t, stream)

	var end *StreamEvent
	for i := range events {
		if events[i].Type == StreamEnd {
			end = &events[i]
		}
	}
	if end == nil || end.Err != nil {
		t.Fatalf("expected a clean StreamEnd, got %+v", end)
	}
	if model.streamCount() != 1 {
		t.Fatalf("expected exactly one plain Stream call (fallback), got %d", model.streamCount())
	}
	structured, ok := end.State["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response via the fallback stream + parse, got %#v", end.State["structured_response"])
	}
}

// TestStreamingProviderStrategyInvalidJSONRaises proves the streaming
// failure path: streamed output that does not parse raises
// *StructuredOutputValidationError from inside the wrap_model_call chain
// (surfaced on the terminal StreamEnd event), where Retry/Fallback/
// ModelRefusal middleware can intercept it.
func TestStreamingProviderStrategyInvalidJSONRaises(t *testing.T) {
	model := &structuredStreamerModel{sequenceModel: &sequenceModel{responses: []messages.Message{
		messages.AI("this is not json"),
	}}}
	agent, err := CreateAgent(model, nil, WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("weather?")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	defer stream.Close()
	events := drainStream(t, stream)

	var end *StreamEvent
	for i := range events {
		if events[i].Type == StreamEnd {
			end = &events[i]
		}
	}
	if end == nil {
		t.Fatalf("expected a terminal StreamEnd event, got %v", eventTypes(events))
	}
	if end.Err == nil {
		t.Fatal("expected the streamed non-JSON output to fail the run")
	}
	validation, ok := errors.AsType[*StructuredOutputValidationError](end.Err)
	if !ok {
		t.Fatalf("expected *StructuredOutputValidationError on StreamEnd, got %T (%v)", end.Err, end.Err)
	}
	if validation.AIMessage.Content != "this is not json" {
		t.Fatalf("expected the error to carry the streamed AI message, got %#v", validation.AIMessage)
	}
}

// TestProviderStrategyToolCallOutputSkipsParse pins Python's provider
// branch shape (factory.py:1283: `if not output.tool_calls`): a provider
// call whose output carries tool calls is NOT parsed as structured output —
// it routes on to the tools node normally.
func TestProviderStrategyToolCallOutputSkipsParse(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
			{ID: "1", Name: "echo", Args: map[string]any{"tool_input": "x"}},
		}},
		messages.AI(`{"temperature":72,"condition":"sunny"}`),
	}}
	agent, err := CreateAgent(model, []coretools.Tool{newEchoTool(t)},
		WithAgentResponseFormat(NewProviderStrategy(weatherSchema())))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("weather?")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	structured, ok := state["structured_response"].(map[string]any)
	if !ok || structured["condition"] != "sunny" {
		t.Fatalf("expected structured_response from the second (tool-free) response, got %#v", state["structured_response"])
	}
}
