// Tests ported from libs/core/tests/unit_tests/language_models/chat_models/
// test_cancellation.py (#42294/#42312): cancelling a chat-model call must
// still end every started run exactly once with an error event carrying the
// cancellation itself, so tracers classify it as cancelled (not error, and
// never stuck pending) — while a deadline (Python's TimeoutError) ends the
// run with an error event that stays a plain error (the #42294 refinement).
// Verified against the classification the LangSmith tracer applies
// (tracers.RunStatusFromError, core/tracers/langsmith.go).
package language

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/core/tracers"
)

// slowChatModel mirrors Python's _SlowChatModel: a chat model whose invoke
// hangs until its context is cancelled (HTTP-less — the block is a plain
// select, no transport involved). The prompt "fail" makes the call fail with
// a provider error, and "fast" completes immediately.
type slowChatModel struct {
	mu      sync.Mutex
	entered int
	// enteredNotify fires once per entered call so tests can wait until every
	// in-flight call passed its start event (Python's wait_until_entered keeps
	// the timeout from racing the start callbacks).
	enteredNotify chan struct{}
}

func newSlowChatModel() *slowChatModel {
	return &slowChatModel{enteredNotify: make(chan struct{}, 16)}
}

func (m *slowChatModel) signalEntered() {
	m.mu.Lock()
	m.entered++
	m.mu.Unlock()
	m.enteredNotify <- struct{}{}
}

// waitEntered waits until count calls are in flight.
func (m *slowChatModel) waitEntered(t *testing.T, count int) {
	t.Helper()
	for range count {
		select {
		case <-m.enteredNotify:
		case <-time.After(5 * time.Second):
			t.Fatalf("timed out waiting for %d entered calls", count)
		}
	}
}

// blockUntilDone blocks until ctx is done, then reports the cancellation the
// way production surfaces it: an intentional stop (a cancel cause, the Go
// stand-in for Python's task.cancel(msg=ExpectedCancellation(...))) carries
// the cause, while a plain cancellation arrives wrapped in a transport-style
// error — both shapes must classify as cancelled at the tracer.
func (m *slowChatModel) blockUntilDone(ctx context.Context) (messages.Message, error) {
	select {
	case <-ctx.Done():
		var expected *tracers.ExpectedCancellation
		if cause := context.Cause(ctx); errors.As(cause, &expected) {
			return messages.Message{}, cause
		}
		return messages.Message{}, fmt.Errorf("post to provider: %w", ctx.Err())
	case <-time.After(30 * time.Second):
		return messages.AI("done"), nil
	}
}

func (m *slowChatModel) Invoke(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (messages.Message, error) {
	cfg := runnables.NewConfig(opts...)
	m.signalEntered()
	if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return messages.Message{}, err
	}
	switch messageContent(input) {
	case "fail":
		err := errors.New("provider failure")
		_ = emitChatEvent(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return messages.Message{}, err
	case "fast":
		response := messages.AI("done")
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelEnd, nil, response, nil); err != nil {
			return messages.Message{}, err
		}
		return response, nil
	default:
		response, err := m.blockUntilDone(ctx)
		if err != nil {
			_ = emitChatEvent(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
			return messages.Message{}, err
		}
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelEnd, nil, response, nil); err != nil {
			return messages.Message{}, err
		}
		return response, nil
	}
}

// Batch fans out through ParallelMap like every production Batch: on ctx
// cancellation unstarted inputs are skipped (no events) while in-flight ones
// run to their own outcome. Each element gets a fresh run ID the way
// Func.Batch and the partner adapters mint them, so the events pair per input.
func (m *slowChatModel) Batch(
	ctx context.Context,
	inputs [][]messages.Message,
	opts ...runnables.Option,
) ([]messages.Message, error) {
	cfg := runnables.NewConfig(opts...)
	return runnables.ParallelMap(ctx, cfg, inputs, func(ctx context.Context, input []messages.Message) (messages.Message, error) {
		return m.Invoke(ctx, input, append(append([]runnables.Option(nil), opts...), runnables.WithRunID(runnables.NewRunID()))...)
	})
}

// Stream emits the start event and returns the central callbackStream wrapped
// around a stream that blocks until ctx is done — exercising the production
// error path (callbackStream emits chat_model_error with the input) rather
// than a hand-rolled one.
func (m *slowChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return nil, err
	}
	return newCallbackStream(ctx, cfg, input, &blockingStream{model: m}), nil
}

func (m *slowChatModel) InputSchema() schema.Schema {
	return schema.Schema{"type": "array", "description": "chat messages"}
}

func (m *slowChatModel) OutputSchema() schema.Schema { return schema.Object(nil) }

func (m *slowChatModel) BindTools([]tools.Tool) (ChatModel, error) { return m, nil }

func (m *slowChatModel) Capabilities() ChatModelCapabilities { return ChatModelCapabilities{} }

func messageContent(input []messages.Message) string {
	if len(input) == 0 {
		return ""
	}
	return input[len(input)-1].Content
}

// blockingStream blocks in Next until ctx is done, like an in-flight HTTP
// stream read.
type blockingStream struct {
	model *slowChatModel
	done  bool
}

func (s *blockingStream) Next(ctx context.Context) (messages.Message, bool, error) {
	if s.done {
		return messages.Message{}, false, nil
	}
	s.model.signalEntered()
	select {
	case <-ctx.Done():
		return messages.Message{}, false, fmt.Errorf("stream read: %w", ctx.Err())
	case <-time.After(30 * time.Second):
		s.done = true
		return messages.AI("done"), true, nil
	}
}

func (s *blockingStream) Close() error { return nil }

// cancelRecorder records the chat-model lifecycle events per run, with the
// prompt each run carried, mirroring Python's _RecordingHandler.
type cancelRecorder struct {
	mu      sync.Mutex
	events  []callbacks.Event
	prompts map[string]string
}

func newCancelRecorder() *cancelRecorder {
	return &cancelRecorder{prompts: map[string]string{}}
}

func (r *cancelRecorder) HandleEvent(_ context.Context, event callbacks.Event) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, event)
	if event.Kind == callbacks.EventChatModelStart {
		if input, ok := event.Input.([]messages.Message); ok {
			r.prompts[event.RunID] = messageContent(input)
		}
	}
	return nil
}

// names renders the recorded events as "start"/"end"/"error" in arrival order.
func (r *cancelRecorder) names() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.events))
	for i, event := range r.events {
		out[i] = cancelEventName(event.Kind)
	}
	return out
}

// terminalByPrompt maps prompt → terminal event name, failing when any run
// ended more than once.
func (r *cancelRecorder) terminalByPrompt(t *testing.T) map[string]string {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	out := map[string]string{}
	for _, event := range r.events {
		name := cancelEventName(event.Kind)
		if name == "start" {
			continue
		}
		prompt := r.prompts[event.RunID]
		if prev, ok := out[prompt]; ok {
			t.Fatalf("run for prompt %q ended twice: %s then %s", prompt, prev, name)
		}
		out[prompt] = name
	}
	return out
}

func (r *cancelRecorder) errors() []error {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []error
	for _, event := range r.events {
		if cancelEventName(event.Kind) == "error" && event.Err != nil {
			out = append(out, event.Err)
		}
	}
	return out
}

func cancelEventName(kind callbacks.EventKind) string {
	switch kind {
	case callbacks.EventChatModelStart:
		return "start"
	case callbacks.EventChatModelEnd:
		return "end"
	case callbacks.EventChatModelError:
		return "error"
	default:
		return string(kind)
	}
}

// invokeWithRecorder runs model.Invoke with the recorder attached and a
// dedicated run ID, like Python's model.ainvoke("hello",
// config={"callbacks": [handler]}).
func invokeWithRecorder(
	ctx context.Context,
	t *testing.T,
	model *slowChatModel,
	recorder *cancelRecorder,
	prompt string,
) error {
	t.Helper()
	_, err := model.Invoke(ctx, []messages.Message{messages.Human(prompt)},
		runnables.WithRunID(runnables.NewRunID()),
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	return err
}

// assertStartError asserts the recorded sequence is exactly [start, error]
// for the single run (Python: handler.names == ["start", "error"]).
func assertStartError(t *testing.T, recorder *cancelRecorder) {
	t.Helper()
	if names := recorder.names(); len(names) != 2 || names[0] != "start" || names[1] != "error" {
		t.Fatalf("recorded events %v, want [start error]", names)
	}
}

// Python test_ainvoke_timeout_ends_run_with_error (#42294): a timeout
// cancelling ainvoke still ends the run with an error event. The Go analog
// of asyncio.timeout is a caller's ctx deadline (WithTimeout), and a deadline
// is Python's TimeoutError — traced as a plain error, NOT cancelled (the
// #42294 refinement; hard cancels keep the recorded cancelled divergence in
// the tests below). Go's Invoke cannot stream internally (no streaming=True
// analog: the central and partner Invoke paths are plain request calls), so
// Python's streaming parametrization is covered by the dedicated
// Stream-cancellation test below.
func TestInvokeTimeoutEndsRunWithError(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	errCh := make(chan error, 1)
	go func() {
		errCh <- invokeWithRecorder(ctx, t, model, recorder, "hello")
	}()
	model.waitEntered(t, 1)

	err := <-errCh
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("invoke error %v, want context.DeadlineExceeded", err)
	}
	assertStartError(t, recorder)
	errs := recorder.errors()
	if len(errs) != 1 || !errors.Is(errs[0], context.DeadlineExceeded) {
		t.Fatalf("error events %v, want the deadline", errs)
	}
	// The tracer does NOT classify a deadline as cancelled: Python surfaces a
	// timeout as TimeoutError, which stays a plain error (like an
	// httpx.ReadTimeout), so the run keeps its derived error status.
	if status := tracers.RunStatusFromError(errs[0]); status != "" {
		t.Fatalf("RunStatusFromError(%v) = %q, want empty (not cancelled)", errs[0], status)
	}
}

// Python test_ainvoke_task_cancel_ends_run_with_error (#42294): task.cancel()
// ends the run and still propagates the cancellation to the caller.
func TestInvokeTaskCancelEndsRunWithError(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		errCh <- invokeWithRecorder(ctx, t, model, recorder, "hello")
	}()
	model.waitEntered(t, 1)
	cancel()

	err := <-errCh
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("invoke error %v, want context.Canceled", err)
	}
	assertStartError(t, recorder)
}

// Python test_ainvoke_expected_cancellation_is_traced_as_cancelled (#42294):
// an intentional stop traces status "cancelled" — the Go cancel cause carries
// the ExpectedCancellation where Python carries it in the CancelledError
// message.
func TestInvokeExpectedCancellationIsTracedAsCancelled(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()

	ctx, cancel := context.WithCancelCause(context.Background())
	errCh := make(chan error, 1)
	go func() {
		errCh <- invokeWithRecorder(ctx, t, model, recorder, "hello")
	}()
	model.waitEntered(t, 1)
	cancel(&tracers.ExpectedCancellation{Reason: "user stopped the agent"})

	err := <-errCh
	var expected *tracers.ExpectedCancellation
	if !errors.As(err, &expected) || expected.Reason != "user stopped the agent" {
		t.Fatalf("invoke error %v, want the ExpectedCancellation cause", err)
	}
	assertStartError(t, recorder)
	errs := recorder.errors()
	if len(errs) != 1 {
		t.Fatalf("error events %v, want exactly one", errs)
	}
	if status := tracers.RunStatusFromError(errs[0]); status != "cancelled" {
		t.Fatalf("RunStatusFromError(%v) = %q, want cancelled", errs[0], status)
	}
}

// Python test_abatch_cancel_ends_every_run, both cancel modes collapsed into
// the deterministic entered-then-cancel shape (#42294): every prompt that
// started ends exactly once with the cancellation; unstarted ones never
// appear.
func TestBatchCancelEndsEveryStartedRun(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()
	prompts := []string{"one", "two", "three"}
	inputs := make([][]messages.Message, len(prompts))
	for i, prompt := range prompts {
		inputs[i] = []messages.Message{messages.Human(prompt)}
	}

	ctx, cancel := context.WithCancelCause(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, batchErr := model.Batch(
			ctx, inputs,
			runnables.WithMaxConcurrency(len(prompts)),
			runnables.WithCallbacks(callbacks.NewManager(recorder)),
		)
		errCh <- batchErr
	}()
	model.waitEntered(t, len(prompts))
	cancel(nil) // plain cancellation

	batchErr := <-errCh
	if !errors.Is(batchErr, context.Canceled) {
		t.Fatalf("batch error %v, want the cancellation", batchErr)
	}
	// All three prompts were in flight (waitEntered), so every run must have
	// ended exactly once with the cancellation — ParallelMap joins the
	// in-flight calls before returning, so no event can land later.
	terminals := recorder.terminalByPrompt(t)
	for _, prompt := range prompts {
		if terminals[prompt] != "error" {
			t.Fatalf("prompt %q ended with %q, want error", prompt, terminals[prompt])
		}
	}
	if names := recorder.names(); len(names) != 2*len(prompts) {
		t.Fatalf("recorded events %v, want start+error per prompt", names)
	}
	for _, err := range recorder.errors() {
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error event %v, want the cancellation", err)
		}
		if status := tracers.RunStatusFromError(err); status != "cancelled" {
			t.Fatalf("RunStatusFromError(%v) = %q, want cancelled", err, status)
		}
	}
}

// Python test_agenerate_cancel_ends_each_run_with_its_outcome (#42294): a
// prompt that already finished keeps its success; unfinished ones end with
// the cancellation.
func TestBatchCancelEndsFinishedRunsWithTheirOutcome(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()
	inputs := [][]messages.Message{
		{messages.Human("slow")},
		{messages.Human("fast")},
		{messages.Human("slow2")},
	}

	ctx, cancel := context.WithCancelCause(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, batchErr := model.Batch(
			ctx, inputs,
			runnables.WithMaxConcurrency(len(inputs)),
			runnables.WithCallbacks(callbacks.NewManager(recorder)),
		)
		errCh <- batchErr
	}()
	// All three calls entered (the fast one enters and then completes
	// unconditionally, so it keeps its own end whatever the cancellation).
	model.waitEntered(t, len(inputs))
	cancel(nil)

	<-errCh
	terminals := recorder.terminalByPrompt(t)
	if terminals["fast"] != "end" {
		t.Fatalf("fast prompt ended with %q, want end", terminals["fast"])
	}
	if terminals["slow"] != "error" || terminals["slow2"] != "error" {
		t.Fatalf("slow prompts ended %v/%v, want error/error", terminals["slow"], terminals["slow2"])
	}
}

// Stream leg: a cancellation cutting a chat-model stream ends the run exactly
// once with the cancellation, carrying the model input (the #41820 data.input
// thread) and classified cancelled (#42294 — Python: "astream already reports
// cancellations").
func TestStreamCancelEndsRunWithError(t *testing.T) {
	model := newSlowChatModel()
	recorder := newCancelRecorder()
	input := []messages.Message{messages.Human("hello")}

	ctx, cancel := context.WithCancelCause(context.Background())
	stream, err := model.Stream(ctx, input,
		runnables.WithRunID(runnables.NewRunID()),
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	nextErrCh := make(chan error, 1)
	go func() {
		_, _, nextErr := stream.Next(ctx)
		nextErrCh <- nextErr
	}()
	model.waitEntered(t, 1)
	cancel(nil)

	nextErr := <-nextErrCh
	if !errors.Is(nextErr, context.Canceled) {
		t.Fatalf("next error %v, want the cancellation", nextErr)
	}
	assertStartError(t, recorder)
	errs := recorder.errors()
	if len(errs) != 1 || !errors.Is(errs[0], context.Canceled) {
		t.Fatalf("error events %v, want the cancellation", errs)
	}
	if status := tracers.RunStatusFromError(errs[0]); status != "cancelled" {
		t.Fatalf("RunStatusFromError(%v) = %q, want cancelled", errs[0], status)
	}
}
