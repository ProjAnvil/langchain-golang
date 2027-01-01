package language

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// personSchema is a small object schema reused across the structured-output
// tests. The "name" field is required; "age" is optional.
func personSchema() schema.Schema {
	return schema.Object(
		map[string]schema.Schema{
			"name": schema.String("full name"),
			"age":  schema.Integer("age in years"),
		},
		"name",
	)
}

func TestInvokeStructuredValidJSON(t *testing.T) {
	model := NewFakeChatModel(WithResponses(
		messages.AI(`{"name":"Ada","age":36}`),
	))

	msg, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if err != nil {
		t.Fatalf("invoke structured: %v", err)
	}

	if want := `{"name":"Ada","age":36}`; msg.Content != want {
		t.Fatalf("content: got %q want %q", msg.Content, want)
	}
	if msg.Role != messages.RoleAI {
		t.Fatalf("role: got %q want %q", msg.Role, messages.RoleAI)
	}
}

func TestInvokeStructuredInvalidJSON(t *testing.T) {
	model := NewFakeChatModel(WithResponses(
		messages.AI("not json at all"),
	))

	_, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("error: got %v, want ErrSchemaViolation", err)
	}
}

func TestInvokeStructuredMissingRequiredKey(t *testing.T) {
	// "name" is required by personSchema but absent in the response.
	model := NewFakeChatModel(WithResponses(
		messages.AI(`{"age":36}`),
	))

	_, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("error: got %v, want ErrSchemaViolation", err)
	}
}

func TestInvokeStructuredOptionalMissingKeySucceeds(t *testing.T) {
	// Only "name" is required; omitting "age" must not fail validation.
	model := NewFakeChatModel(WithResponses(
		messages.AI(`{"name":"Ada"}`),
	))

	msg, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if err != nil {
		t.Fatalf("invoke structured: %v", err)
	}
	if want := `{"name":"Ada"}`; msg.Content != want {
		t.Fatalf("content: got %q want %q", msg.Content, want)
	}
}

// nativeStructuredChatModel embeds *FakeChatModel to satisfy ChatModel while
// also implementing StructuredCaller. It records which call path was used so
// the test can assert the native path is preferred.
type nativeStructuredChatModel struct {
	*FakeChatModel
	nativeCalled bool
	invokeCalled bool
}

func (m *nativeStructuredChatModel) InvokeStructured(
	ctx context.Context,
	input []messages.Message,
	sch schema.Schema,
) (messages.Message, error) {
	m.nativeCalled = true
	return messages.AI(`{"name":"native"}`), nil
}

// Override Invoke to detect the fallback path. We deliberately do NOT call the
// embedded FakeChatModel.Invoke so the test fails loudly if the fallback runs.
func (m *nativeStructuredChatModel) Invoke(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (messages.Message, error) {
	m.invokeCalled = true
	return messages.AI(`{"name":"fallback"}`), nil
}

func TestInvokeStructuredPrefersNativePath(t *testing.T) {
	// Embed a FakeChatModel so the value satisfies ChatModel. The wrapper
	// shadows Invoke and adds InvokeStructured, so the native path should win.
	wrapped := &nativeStructuredChatModel{FakeChatModel: NewFakeChatModel()}

	msg, err := InvokeStructured(
		t.Context(),
		wrapped,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if err != nil {
		t.Fatalf("invoke structured: %v", err)
	}

	if !wrapped.nativeCalled {
		t.Fatal("native InvokeStructured was not called")
	}
	if wrapped.invokeCalled {
		t.Fatal("fallback Invoke was called; native path must be preferred")
	}
	if want := `{"name":"native"}`; msg.Content != want {
		t.Fatalf("content: got %q want %q", msg.Content, want)
	}
}

func TestInvokeStructuredModelError(t *testing.T) {
	wantErr := errors.New("model unavailable")
	model := NewFakeChatModel(WithRateLimiter(&recordingLimiter{err: wantErr}))

	_, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("error: got %v, want wrapped %v", err, wantErr)
	}
	if errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("error: got %v, must not be ErrSchemaViolation", err)
	}
}

// The native path validates too: a StructuredCaller whose text violates the
// schema fails instead of silently succeeding (core hardening; stricter than
// Python's dict branch which only decodes, base.py:3033, and looser than the
// pydantic branch's full validation — an intentional middle ground).
func TestInvokeStructuredNativePathValidatesOutput(t *testing.T) {
	// personSchema requires "name"; the native reply lacks it.
	model := &fixedNativeStructuredModel{reply: `{"age":36}`}
	if _, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	); !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("expected ErrSchemaViolation from native path validation, got %v", err)
	}

	badJSON := &fixedNativeStructuredModel{reply: "not json"}
	if _, err := InvokeStructured(
		t.Context(),
		badJSON,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	); !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("expected ErrSchemaViolation for unparseable native text, got %v", err)
	}
}

// fixedNativeStructuredModel is a StructuredCaller replying with a fixed
// message regardless of the schema.
type fixedNativeStructuredModel struct {
	reply string
}

func (m *fixedNativeStructuredModel) Invoke(
	_ context.Context,
	_ []messages.Message,
	_ ...runnables.Option,
) (messages.Message, error) {
	return messages.AI(m.reply), nil
}

func (m *fixedNativeStructuredModel) Batch(
	ctx context.Context,
	inputs [][]messages.Message,
	opts ...runnables.Option,
) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i, input := range inputs {
		reply, err := m.Invoke(ctx, input, opts...)
		if err != nil {
			return nil, err
		}
		out[i] = reply
	}
	return out, nil
}

func (m *fixedNativeStructuredModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	reply, err := m.Invoke(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{reply}), nil
}

func (m *fixedNativeStructuredModel) InputSchema() schema.Schema {
	return schema.Schema{"type": "array"}
}
func (m *fixedNativeStructuredModel) OutputSchema() schema.Schema {
	return schema.Schema{"type": "object"}
}
func (m *fixedNativeStructuredModel) BindTools(_ []tools.Tool) (ChatModel, error) {
	return m, nil
}
func (m *fixedNativeStructuredModel) Capabilities() ChatModelCapabilities {
	return ChatModelCapabilities{StructuredOutput: true, Streaming: true}
}

func (m *fixedNativeStructuredModel) InvokeStructured(
	_ context.Context,
	_ []messages.Message,
	_ schema.Schema,
) (messages.Message, error) {
	return messages.AI(m.reply), nil
}

// A "required" entry stored as []any (the JSON-decoded schema form) must be
// honored — the former []string-only reading silently skipped it.
func TestInvokeStructuredRequiredAnyForm(t *testing.T) {
	sch := personSchema()
	sch["required"] = []any{"name"}
	model := NewFakeChatModel(WithResponses(messages.AI(`{"age":36}`)))
	if _, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		sch,
	); !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("expected ErrSchemaViolation for []any required form, got %v", err)
	}
}

// Top-level arrays decode and dispatch on the schema's declared "type": an
// array-typed schema accepts one, an object-typed schema rejects it.
func TestInvokeStructuredTopLevelArray(t *testing.T) {
	arraySchema := schema.Schema{
		"type": "array",
		"items": map[string]any{
			"type": "string",
		},
	}
	model := NewFakeChatModel(WithResponses(messages.AI(`["a","b"]`)))
	if _, err := InvokeStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("list names")},
		arraySchema,
	); err != nil {
		t.Fatalf("array-typed schema must accept a top-level array: %v", err)
	}

	objectModel := NewFakeChatModel(WithResponses(messages.AI(`["a","b"]`)))
	if _, err := InvokeStructured(
		t.Context(),
		objectModel,
		[]messages.Message{messages.Human("list names")},
		personSchema(),
	); !errors.Is(err, ErrSchemaViolation) {
		t.Fatalf("object-typed schema must reject a top-level array, got %v", err)
	}
}

// nativeStreamChatModel implements StructuredStreamer so StreamStructured
// takes the native route; the transparent-fallback case uses the bare
// FakeChatModel.
type nativeStreamChatModel struct {
	*FakeChatModel
	streamStructuredCalled bool
	streamCalled           bool
}

func (m *nativeStreamChatModel) StreamStructured(
	_ context.Context,
	_ []messages.Message,
	_ schema.Schema,
	_ ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.streamStructuredCalled = true
	return runnables.NewSliceStream([]messages.Message{messages.AI(`{"name":"Ada"}`)}), nil
}

func TestStreamStructuredPrefersNativeStreamer(t *testing.T) {
	model := &nativeStreamChatModel{FakeChatModel: NewFakeChatModel()}
	stream, err := StreamStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if err != nil {
		t.Fatalf("stream structured: %v", err)
	}
	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("next: ok=%v err=%v", ok, err)
	}
	if chunk.Content != `{"name":"Ada"}` {
		t.Fatalf("chunk: %q", chunk.Content)
	}
	if !model.streamStructuredCalled {
		t.Fatal("native StreamStructured was not called")
	}
}

// Without StructuredStreamer the model's own Stream runs, verbatim, with the
// schema never reaching the wire (the streaming symmetric of InvokeStructured's
// non-native fallback; Python's base class has no such path — chat_models.py:
// 2793-2820 streams only through the bound tool parser).
func TestStreamStructuredFallbackPassesThrough(t *testing.T) {
	model := NewFakeChatModel(WithStreamChunks(
		messages.AI(`{"name":`),
		messages.AI(`"Ada"}`),
	))
	stream, err := StreamStructured(
		t.Context(),
		model,
		[]messages.Message{messages.Human("describe Ada")},
		personSchema(),
	)
	if err != nil {
		t.Fatalf("stream structured: %v", err)
	}
	var acc strings.Builder
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		acc.WriteString(chunk.Content)
	}
	if acc.String() != `{"name":"Ada"}` {
		t.Fatalf("transparent passthrough must replay the model chunks, got %q", acc.String())
	}
}

// optionRecordingStreamChatModel records the runnables.Config its Stream
// receives, so tests can pin that StreamStructured's variadic options reach
// the underlying model call. It embeds *FakeChatModel for the rest of the
// ChatModel surface and deliberately does NOT implement StructuredStreamer —
// the fallback dispatch target.
type optionRecordingStreamChatModel struct {
	*FakeChatModel
	mu  sync.Mutex
	cfg runnables.Config
	saw bool
}

func (m *optionRecordingStreamChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.mu.Lock()
	m.cfg = runnables.NewConfig(opts...)
	m.saw = true
	m.mu.Unlock()
	return m.FakeChatModel.Stream(ctx, input, opts...)
}

func (m *optionRecordingStreamChatModel) recorded() (runnables.Config, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cfg, m.saw
}

// nativeOptionRecordingStreamChatModel adds a StructuredStreamer
// implementation on top of the recording model — the native dispatch target.
type nativeOptionRecordingStreamChatModel struct {
	optionRecordingStreamChatModel
	native bool
}

func (m *nativeOptionRecordingStreamChatModel) StreamStructured(
	ctx context.Context,
	input []messages.Message,
	_ schema.Schema,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.mu.Lock()
	m.native = true
	m.mu.Unlock()
	// The native path is the dispatch target; delegating to Stream keeps the
	// recorded Config the single assertion point.
	return m.Stream(ctx, input, opts...)
}

func (m *nativeOptionRecordingStreamChatModel) nativeSeen() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.native
}

// recordingHandler captures emitted events so the test can verify callbacks
// threaded through StreamStructured fire inside the underlying model call.
type recordingHandler struct {
	mu     sync.Mutex
	events []callbacks.Event
}

func (h *recordingHandler) HandleEvent(_ context.Context, event callbacks.Event) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.events = append(h.events, event)
	return nil
}

func (h *recordingHandler) kinds() []callbacks.EventKind {
	h.mu.Lock()
	defer h.mu.Unlock()
	out := make([]callbacks.EventKind, 0, len(h.events))
	for _, event := range h.events {
		out = append(out, event.Kind)
	}
	return out
}

// TestStreamStructuredForwardsRunOptions pins the variadic-option contract:
// Python's with_structured_output runnable threads its stream config —
// callbacks, tags, metadata — through every RunnableSequence step into the
// model's stream call (the Go Option list is that carrier; see
// StreamStructured's doc comment). The options must survive BOTH dispatch
// branches: the transparent m.Stream fallback and the native
// StructuredStreamer path.
func TestStreamStructuredForwardsRunOptions(t *testing.T) {
	handler := &recordingHandler{}
	manager := callbacks.NewManager(handler)
	opts := []runnables.Option{
		runnables.WithCallbacks(manager),
		runnables.WithTags("structured", "trace"),
		runnables.WithMetadata("request_id", "req-7"),
	}

	t.Run("fallback m.Stream keeps the options", func(t *testing.T) {
		model := &optionRecordingStreamChatModel{
			FakeChatModel: NewFakeChatModel(WithStreamChunks(messages.AI(`{"name":"Ada"}`))),
		}
		stream, err := StreamStructured(
			t.Context(),
			model,
			[]messages.Message{messages.Human("describe Ada")},
			personSchema(),
			opts...,
		)
		if err != nil {
			t.Fatalf("stream structured: %v", err)
		}
		for {
			if _, ok, err := stream.Next(t.Context()); err != nil || !ok {
				if err != nil {
					t.Fatalf("next: %v", err)
				}
				break
			}
		}
		cfg, saw := model.recorded()
		if !saw {
			t.Fatal("fallback must call the model's Stream")
		}
		if !reflect.DeepEqual(cfg.Tags, []string{"structured", "trace"}) {
			t.Fatalf("tags = %#v, want the streamed tags forwarded", cfg.Tags)
		}
		if cfg.Metadata["request_id"] != "req-7" {
			t.Fatalf("metadata = %#v, want request_id forwarded", cfg.Metadata)
		}
		if !reflect.DeepEqual(cfg.Callbacks, manager) {
			t.Fatalf("callbacks = %#v, want the caller's manager forwarded", cfg.Callbacks)
		}
		// The callbacks did not just arrive — they fired inside the model
		// call (the chunk events carry the forwarded metadata), the runtime
		// effect Python's config threading has.
		foundStream := false
		for _, kind := range handler.kinds() {
			if kind == callbacks.EventChatModelStream {
				foundStream = true
			}
		}
		if !foundStream {
			t.Fatalf("events = %v, want chat_model_stream events from the model call", handler.kinds())
		}
	})

	t.Run("native StructuredStreamer keeps the options", func(t *testing.T) {
		model := &nativeOptionRecordingStreamChatModel{
			optionRecordingStreamChatModel: optionRecordingStreamChatModel{
				FakeChatModel: NewFakeChatModel(WithStreamChunks(messages.AI(`{"name":"Ada"}`))),
			},
		}
		stream, err := StreamStructured(
			t.Context(),
			model,
			[]messages.Message{messages.Human("describe Ada")},
			personSchema(),
			opts...,
		)
		if err != nil {
			t.Fatalf("stream structured: %v", err)
		}
		if _, err := collectAll(t, stream); err != nil {
			t.Fatalf("drain: %v", err)
		}
		if !model.nativeSeen() {
			t.Fatal("native StreamStructured was not dispatched")
		}
		cfg, _ := model.recorded()
		if !reflect.DeepEqual(cfg.Tags, []string{"structured", "trace"}) ||
			cfg.Metadata["request_id"] != "req-7" ||
			!reflect.DeepEqual(cfg.Callbacks, manager) {
			t.Fatalf("config = %+v, want tags/metadata/callbacks forwarded to the native path", cfg)
		}
	})
}

// collectAll drains a message stream, returning the accumulated text.
func collectAll(t *testing.T, stream runnables.Stream[messages.Message]) (string, error) {
	t.Helper()
	defer stream.Close()
	var acc strings.Builder
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			return acc.String(), err
		}
		if !ok {
			return acc.String(), nil
		}
		acc.WriteString(chunk.Content)
	}
}
