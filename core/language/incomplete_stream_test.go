package language

// Tests for raising IncompleteStreamError on streams without a finish signal.
// Port of libs/core/tests/unit_tests/language_models/test_incomplete_stream.py
// (langchain-core 1.9.3, #42321), adapted to the Go architecture: Python's
// checks live on BaseChatModel, so the Go port consults the optional
// FinishSignalChecker capability inside StreamEvents and default stays off
// (Python bool(None)).

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/streamevents"
	"github.com/projanvil/langchain-golang/core/tools"
)

// finishSignalFake streams "Hello" in two chunks, then an optional finish
// chunk carrying the configured metadata — Python's _StreamModel. The fake
// opts into the FinishSignalChecker capability with the given tri-state.
// integrationDefault switches the resolution to Python's
// _FinishByDefaultModel override (`require_finish_signal is not False`):
// unset means on unless the user explicitly disabled it.
type finishSignalFake struct {
	*FakeChatModel
	requireFinishSignal *bool
	integrationDefault  bool
}

// RequiresFinishSignal implements FinishSignalChecker, mirroring Python's
// _requires_finish_signal: the base default is bool(self.require_finish_signal)
// and the integration override is `require_finish_signal is not False`.
func (m *finishSignalFake) RequiresFinishSignal() bool {
	if m.integrationDefault {
		return m.requireFinishSignal == nil || *m.requireFinishSignal
	}
	return m.requireFinishSignal != nil && *m.requireFinishSignal
}

// finishedChunk is the terminal chunk Python's finish generation_info rides.
func finishedChunk(metadata map[string]any) messages.Message {
	chunk := messages.AI("")
	chunk.ResponseMetadata = metadata
	return chunk
}

func newFinishSignalFake(require *bool, finish map[string]any) *finishSignalFake {
	chunks := []messages.Message{messages.AI("Hel"), messages.AI("lo")}
	if finish != nil {
		chunks = append(chunks, finishedChunk(finish))
	}
	return &finishSignalFake{
		FakeChatModel:       NewFakeChatModel(WithStreamChunks(chunks...)),
		requireFinishSignal: require,
	}
}

// streamEvents runs the projection, mirroring Python's
// _stream_events_v3/_consume_stream/_consume_astream helpers: the Go
// StreamEvents call covers all of them at once (the error is returned after
// the content deltas were dispatched, so consumers see content then the
// error, Python chat_models.py:948-950).
func streamEvents(t *testing.T, model ChatModel) (*streamevents.ChatModelStream, error) {
	t.Helper()
	return StreamEvents(t.Context(), model, []messages.Message{messages.Human("hi")})
}

// requirePtr builds an explicit tri-state value.
func requirePtr(enabled bool) *bool { return &enabled }

func TestIncompleteStreamRaisesWithoutFinishSignal(t *testing.T) {
	model := newFinishSignalFake(requirePtr(true), nil)

	stream, err := streamEvents(t, model)
	if err == nil {
		t.Fatal("expected IncompleteStreamError, got nil")
	}
	var incomplete *lcerrors.IncompleteStreamError
	if !errors.As(err, &incomplete) {
		t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", err)
	}
	// Python matches "_StreamModel stream ended" — the per-model text opens
	// with the model's class name (_incomplete_stream_error).
	if !strings.Contains(err.Error(), "finishSignalFake stream ended") {
		t.Fatalf("error text: %q", err.Error())
	}
	if !strings.Contains(err.Error(), "set `require_finish_signal=False`") {
		t.Fatalf("error text: %q", err.Error())
	}
	// Consumers already saw the content: Python's raise lands after the
	// chunks were yielded (chat_models.py:948-950).
	if got := stream.Text(); got != "Hello" {
		t.Fatalf("partial text = %q, want Hello", got)
	}
}

func TestIncompleteStreamPassesWithFinishSignal(t *testing.T) {
	model := newFinishSignalFake(requirePtr(true), map[string]any{"finish_reason": "stop"})

	stream, err := streamEvents(t, model)
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	if got := stream.Text(); got != "Hello" {
		t.Fatalf("text = %q, want Hello", got)
	}
}

// TestIncompleteStreamAnyFinishFieldCounts ports test_any_finish_field_counts:
// all three finish keys count as a signal (_FINISH_KEYS, _finish_reason.py).
func TestIncompleteStreamAnyFinishFieldCounts(t *testing.T) {
	for _, finish := range []map[string]any{
		{"normalized_finish_reason": "stop"},
		{"finish_state": "complete"},
	} {
		model := newFinishSignalFake(requirePtr(true), finish)
		if _, err := streamEvents(t, model); err != nil {
			t.Fatalf("finish %v: unexpected error %v", finish, err)
		}
	}
}

// TestIncompleteStreamOffByDefault ports test_off_by_default: core's default
// stays off (Python bool(None)); a model without the checker is never checked.
func TestIncompleteStreamOffByDefault(t *testing.T) {
	model := NewFakeChatModel(
		WithStreamChunks(messages.AI("Hel"), messages.AI("lo")),
	)
	if _, err := streamEvents(t, model); err != nil {
		t.Fatalf("unexpected error without checker: %v", err)
	}
}

// TestIncompleteStreamIntegrationDefaultAndOptOut ports
// test_integration_default_and_opt_out: an integration whose API always sends
// a finish signal reports true unless the user explicitly disables it
// (Python `require_finish_signal is not False`).
func TestIncompleteStreamIntegrationDefaultAndOptOut(t *testing.T) {
	raising := &finishSignalFake{
		FakeChatModel:      NewFakeChatModel(WithStreamChunks(messages.AI("Hel"), messages.AI("lo"))),
		integrationDefault: true,
	}
	if _, err := streamEvents(t, raising); !errors.As(err, new(*lcerrors.IncompleteStreamError)) {
		t.Fatalf("expected IncompleteStreamError from integration default, got %v", err)
	}

	model := &finishSignalFake{
		FakeChatModel:       NewFakeChatModel(WithStreamChunks(messages.AI("Hel"), messages.AI("lo"))),
		requireFinishSignal: requirePtr(false),
		integrationDefault:  true,
	}
	if _, err := streamEvents(t, model); err != nil {
		t.Fatalf("explicit false must opt out, got %v", err)
	}
}

// TestIncompleteStreamErrorIsRetryableAndKeepsPartialMessage ports
// test_error_is_retryable_and_keeps_partial_message.
func TestIncompleteStreamErrorIsRetryableAndKeepsPartialMessage(t *testing.T) {
	model := newFinishSignalFake(requirePtr(true), nil)

	_, err := streamEvents(t, model)
	if err == nil {
		t.Fatal("expected IncompleteStreamError, got nil")
	}
	var incomplete *lcerrors.IncompleteStreamError
	if !errors.As(err, &incomplete) {
		t.Fatalf("error is %T, want *lcerrors.IncompleteStreamError", err)
	}
	if !incomplete.IsModelRetryable() {
		t.Fatal("IncompleteStreamError must be retryable (Python is_retryable = True)")
	}
	if incomplete.RawMessage == nil {
		t.Fatal("RawMessage must carry the merged partial message")
	}
	if incomplete.RawMessage.Content != "Hello" {
		t.Fatalf("RawMessage.Content = %q, want Hello", incomplete.RawMessage.Content)
	}
	// errors.Is reaches the sentinel like Python's exception class.
	if !errors.Is(err, lcerrors.ErrIncompleteStream) {
		t.Fatal("errors.Is must match ErrIncompleteStream")
	}
}

// TestIncompleteStreamNotCached has no Go counterpart: Python asserts the
// failed stream skips InMemoryCache, but Go's chat model path has no cache
// integration to short-circuit (the caches package is wired only through
// agent middleware), so the cache-write ordering Python guards
// (chat_models.py raise-before-cache-write) does not exist here.

// nativeEventsFake is a native event producer (Python's _NativeEventsModel):
// its Stream emits v3 protocol events through the callback manager instead of
// legacy chunks. When emitFinish is false it stops without the terminal
// message-finish event; when finishMetadata is empty the terminal event
// carries no finish fields.
type nativeEventsFake struct {
	requireFinishSignal bool
	emitFinish          bool
	finishMetadata      map[string]any
}

func (m *nativeEventsFake) Invoke(
	_ context.Context, _ []messages.Message, _ ...runnables.Option,
) (messages.Message, error) {
	return messages.AI("Hello"), nil
}

func (m *nativeEventsFake) Batch(
	ctx context.Context, inputs [][]messages.Message, opts ...runnables.Option,
) ([]messages.Message, error) {
	out := make([]messages.Message, 0, len(inputs))
	for range inputs {
		msg, err := m.Invoke(ctx, nil)
		if err != nil {
			return nil, err
		}
		out = append(out, msg)
	}
	return out, nil
}

// Stream emits the protocol events Python's _stream_chat_model_events yields
// (chunks_to_events minus the message-finish event when emitFinish is false).
func (m *nativeEventsFake) Stream(
	ctx context.Context, _ []messages.Message, opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	emit := func(event streamevents.Event) {
		if cfg.Callbacks.Empty() {
			return
		}
		_ = cfg.Callbacks.Emit(ctx, callbacks.Event{
			Kind:     callbacks.EventChatModelProtocol,
			Name:     cfg.Name,
			RunID:    cfg.RunID,
			ParentID: cfg.ParentID,
			Tags:     append([]string(nil), cfg.Tags...),
			Metadata: cloneTestMetadata(cfg.Metadata),
			Chunk:    event,
		})
	}
	emit(streamevents.Event{Event: streamevents.EventMessageStart})
	for _, text := range []string{"Hel", "lo"} {
		emit(streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: 0,
			Delta: messages.NonStandardContentBlock{
				Type:  "text-delta",
				Value: map[string]any{"text": text},
			},
		})
	}
	if m.emitFinish {
		output := messages.AI("")
		output.ResponseMetadata = m.finishMetadata
		emit(streamevents.Event{Event: streamevents.EventMessageFinish, Output: output})
	}
	return runnables.NewSliceStream([]messages.Message{}), nil
}

func (m *nativeEventsFake) InputSchema() schema.Schema {
	return schema.Schema{"type": "array", "description": "chat messages"}
}

func (m *nativeEventsFake) OutputSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"role":    schema.String("message role"),
		"content": schema.String("message content"),
	})
}

func (m *nativeEventsFake) BindTools(_ []tools.Tool) (ChatModel, error) { return m, nil }

func (m *nativeEventsFake) Capabilities() ChatModelCapabilities {
	return ChatModelCapabilities{Streaming: true}
}

// RequiresFinishSignal implements FinishSignalChecker.
func (m *nativeEventsFake) RequiresFinishSignal() bool { return m.requireFinishSignal }

// TestIncompleteStreamNativeProducerWithoutMessageFinishRaises ports
// test_native_producer_without_message_finish_raises: a native producer that
// stops without a message-finish event fails the run when a finish signal is
// required; without the requirement Python's StopIteration fallback
// (chat_models.py:1235-1249) dispatches a synthetic message-finish so the
// lifecycle closes and on_llm_end observes the assembled message — the Go
// projection ends done with the assembled output, and the synthetic event
// carries no finish fields.
func TestIncompleteStreamNativeProducerWithoutMessageFinishRaises(t *testing.T) {
	raising := &nativeEventsFake{requireFinishSignal: true}
	_, err := streamEvents(t, raising)
	if !errors.As(err, new(*lcerrors.IncompleteStreamError)) {
		t.Fatalf("expected IncompleteStreamError, got %v", err)
	}

	relaxed := &nativeEventsFake{}
	stream, err := streamEvents(t, relaxed)
	if err != nil {
		t.Fatalf("unexpected error without the requirement: %v", err)
	}
	if got := stream.Text(); got != "Hello" {
		t.Fatalf("text = %q, want Hello", got)
	}
	// The synthetic message-finish closes the projection: Output assembles
	// the events seen so far (Python's on_llm_end observes output_message).
	if !stream.Done() {
		t.Fatal("projection not done after a quiet native producer stopped")
	}
	out, err := stream.Output()
	if err != nil {
		t.Fatalf("Output: %v", err)
	}
	if out.Content != "Hello" {
		t.Fatalf("output content = %q, want Hello", out.Content)
	}
	// The synthetic event carries no finish fields — Python dispatches a
	// bare MessageFinishData(event="message-finish").
	if len(out.ResponseMetadata) != 0 {
		t.Fatalf("output response metadata = %v, want none (no finish fields)", out.ResponseMetadata)
	}
	// The synthetic message-finish joined the replayable event log, like
	// Python's dispatch.
	last := stream.Events()[len(stream.Events())-1]
	if last.Event != streamevents.EventMessageFinish {
		t.Fatalf("last event = %q, want message-finish", last.Event)
	}
}

// TestIncompleteStreamFinishEventWithoutFieldsRaises covers Python's
// _raise_if_finish_event_incomplete (chat_models.py:818-820): a
// message-finish protocol event without finish fields raises when required
// and passes when the event carries one.
func TestIncompleteStreamFinishEventWithoutFieldsRaises(t *testing.T) {
	raising := &nativeEventsFake{requireFinishSignal: true, emitFinish: true}
	_, err := streamEvents(t, raising)
	if !errors.As(err, new(*lcerrors.IncompleteStreamError)) {
		t.Fatalf("expected IncompleteStreamError, got %v", err)
	}

	finished := &nativeEventsFake{
		requireFinishSignal: true,
		emitFinish:          true,
		finishMetadata:      map[string]any{"finish_reason": "stop"},
	}
	if _, err := streamEvents(t, finished); err != nil {
		t.Fatalf("finished event must pass, got %v", err)
	}
}

// cloneTestMetadata shallow-copies config metadata so emitted events never
// alias the caller's map.
func cloneTestMetadata(metadata map[string]any) map[string]any {
	if metadata == nil {
		return nil
	}
	out := make(map[string]any, len(metadata))
	for key, value := range metadata {
		out[key] = value
	}
	return out
}
