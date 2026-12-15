package retrievers_test

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/documents"
	"github.com/projanvil/langchain-golang/core/retrievers"
	"github.com/projanvil/langchain-golang/core/runnables"
)

// Ported from Python's BaseRetriever.invoke/ainvoke callback contract
// (libs/core/langchain_core/retrievers.py:179-300) and its observable
// behavior asserted through the core test suite (fake/callbacks.py +
// test_runnable_events_v2.py): invoke emits on_retriever_start with the query
// as input and the run name, then on_retriever_end(documents) — or
// on_retriever_error followed by re-raising (#41820) — exactly once per run.

// cbFuncRetriever returns fixed documents and records the queries it received;
// the Go analog of Python's HardCodedRetriever test double.
type cbFuncRetriever struct {
	docs    []documents.Document
	err     error
	queries []string
}

func (r *cbFuncRetriever) GetRelevantDocuments(ctx context.Context, query string) ([]documents.Document, error) {
	// Mirror the ctx.Err() guard every in-repo retriever performs.
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r.queries = append(r.queries, query)
	if r.err != nil {
		return nil, r.err
	}
	return append([]documents.Document(nil), r.docs...), nil
}

// cbFailingRetriever is a pointer-receiver retriever used to pin the type-name
// run name derivation.
type cbFailingRetriever struct {
	err error
}

func (r *cbFailingRetriever) GetRelevantDocuments(context.Context, string) ([]documents.Document, error) {
	return nil, r.err
}

func cbStubDocs() []documents.Document {
	return []documents.Document{
		documents.New("hello world!", map[string]any{"foo": "bar"}),
		documents.New("goodbye world!", map[string]any{"food": "spare"}),
	}
}

// TestInvokeEmitsStartAndEnd pins the happy-path contract: exactly one start
// and one end sharing a run id, input = the query, output = the documents,
// name from the retriever's Go type (Python get_name() analog), caller
// tags/metadata and parent id passed through.
func TestInvokeEmitsStartAndEnd(t *testing.T) {
	recorder := callbacks.NewRecorder()
	docs := cbStubDocs()
	retriever := &cbFuncRetriever{docs: docs}

	got, err := retrievers.Invoke(t.Context(), retriever, "hello",
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithParentID("parent-run"),
		runnables.WithTags("rag"),
		runnables.WithMetadata("tenant", "acme"),
	)
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !reflect.DeepEqual(got, docs) {
		t.Fatalf("docs %#v, want %#v", got, docs)
	}
	if len(retriever.queries) != 1 || retriever.queries[0] != "hello" {
		t.Fatalf("queries %v, want [hello]", retriever.queries)
	}

	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events %d, want 2 (start + end): %#v", len(events), events)
	}
	start, end := events[0], events[1]
	if start.Kind != callbacks.EventRetrieverStart || end.Kind != callbacks.EventRetrieverEnd {
		t.Fatalf("kinds %s/%s, want retriever_start/retriever_end", start.Kind, end.Kind)
	}
	if start.Name != "cbFuncRetriever" || end.Name != "cbFuncRetriever" {
		t.Fatalf("names %q/%q, want the Go type name (Python get_name())", start.Name, end.Name)
	}
	if start.RunID == "" || start.RunID != end.RunID {
		t.Fatalf("run ids %q/%q must pair into one run", start.RunID, end.RunID)
	}
	if start.ParentID != "parent-run" || end.ParentID != "parent-run" {
		t.Fatalf("parent ids %q/%q, want parent-run", start.ParentID, end.ParentID)
	}
	if start.Input != "hello" {
		t.Fatalf("start input %#v, want the query", start.Input)
	}
	if gotOut, ok := end.Output.([]documents.Document); !ok || !reflect.DeepEqual(gotOut, docs) {
		t.Fatalf("end output %#v, want the documents", end.Output)
	}
	for _, event := range events {
		if !reflect.DeepEqual(event.Tags, []string{"rag"}) {
			t.Fatalf("event %s tags %#v, want [rag]", event.Kind, event.Tags)
		}
		if event.Metadata["tenant"] != "acme" {
			t.Fatalf("event %s metadata %#v, want tenant=acme", event.Kind, event.Metadata)
		}
		if event.Timestamp.IsZero() {
			t.Fatalf("event %s missing timestamp", event.Kind)
		}
	}
}

// Python's run_name override: runnables.WithName wins over the type-derived
// default name.
func TestInvokeNameOverride(t *testing.T) {
	recorder := callbacks.NewRecorder()

	if _, err := retrievers.Invoke(t.Context(), &cbFuncRetriever{}, "q",
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithName("my_retriever"),
	); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	for _, event := range recorder.Events() {
		if event.Name != "my_retriever" {
			t.Fatalf("event %s name %q, want my_retriever", event.Kind, event.Name)
		}
	}
}

// A caller-supplied RunID (Python's run_id kwarg popped by invoke) becomes
// the retrieval run's own id.
func TestInvokeRunIDOverride(t *testing.T) {
	recorder := callbacks.NewRecorder()

	if _, err := retrievers.Invoke(t.Context(), &cbFuncRetriever{docs: cbStubDocs()}, "q",
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithRunID("fixed-run"),
	); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	for _, event := range recorder.Events() {
		if event.RunID != "fixed-run" {
			t.Fatalf("event %s run id %q, want fixed-run", event.Kind, event.RunID)
		}
	}
}

// Without any callback manager (options or context) Invoke is a plain
// passthrough: the retriever runs, nothing is emitted.
func TestInvokeWithoutCallbacksPassthrough(t *testing.T) {
	recorder := callbacks.NewRecorder()
	retriever := &cbFuncRetriever{docs: cbStubDocs()}

	got, err := retrievers.Invoke(t.Context(), retriever, "q")
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("docs %d, want 2", len(got))
	}
	if events := recorder.Events(); len(events) != 0 {
		t.Fatalf("emitted %#v, want none", events)
	}
	// An empty (handler-less) manager in ctx is equally inert.
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager())
	if _, err := retrievers.Invoke(ctx, retriever, "q"); err != nil {
		t.Fatalf("invoke with empty ctx manager: %v", err)
	}
	if events := recorder.Events(); len(events) != 0 {
		t.Fatalf("emitted %#v, want none", events)
	}
}

// A manager discovered from the context (callbacks.ContextWithManager)
// drives emission without explicit options.
func TestInvokeCtxManagerDiscovery(t *testing.T) {
	recorder := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(recorder))
	retriever := &cbFuncRetriever{docs: cbStubDocs()}

	docs, err := retrievers.Invoke(ctx, retriever, "q")
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(docs) != 2 {
		t.Fatalf("docs %d, want 2", len(docs))
	}
	if kinds := cbEventKinds(recorder.Events()); !reflect.DeepEqual(kinds,
		[]callbacks.EventKind{callbacks.EventRetrieverStart, callbacks.EventRetrieverEnd}) {
		t.Fatalf("kinds %v, want [retriever_start retriever_end]", kinds)
	}
}

// Python retrievers.py:227-229: the error path emits on_retriever_error and
// re-raises — the returned error is the retrieval error itself, the event
// carries it plus the start input (#41820), and no end event fires.
func TestInvokeErrorEmitsErrorAndReraises(t *testing.T) {
	recorder := callbacks.NewRecorder()
	failure := errors.New("retriever failed")
	retriever := &cbFailingRetriever{err: failure}

	_, err := retrievers.Invoke(t.Context(), retriever, "hi",
		runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if !errors.Is(err, failure) {
		t.Fatalf("error %v, want the original retrieval error", err)
	}

	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events %d, want 2 (start + error): %#v", len(events), events)
	}
	start, failureEvent := events[0], events[1]
	if start.Kind != callbacks.EventRetrieverStart || failureEvent.Kind != callbacks.EventRetrieverError {
		t.Fatalf("kinds %s/%s, want retriever_start/retriever_error", start.Kind, failureEvent.Kind)
	}
	if start.RunID == "" || start.RunID != failureEvent.RunID {
		t.Fatalf("run ids %q/%q must pair into one run", start.RunID, failureEvent.RunID)
	}
	if failureEvent.Input != "hi" {
		t.Fatalf("error input %#v, want the start input (Python data.input)", failureEvent.Input)
	}
	if failureEvent.Error != failure.Error() {
		t.Fatalf("error text %q, want %q", failureEvent.Error, failure.Error())
	}
	if failureEvent.Err != failure {
		t.Fatalf("preserved error %v, want the original", failureEvent.Err)
	}
	if failureEvent.Name != "cbFailingRetriever" {
		t.Fatalf("pointer-receiver type name %q, want cbFailingRetriever", failureEvent.Name)
	}
}

// Handler errors must not fail the business call (core/runnables chainRun
// convention): a failing handler never changes the retrieval result.
func TestInvokeSwallowsHandlerErrors(t *testing.T) {
	retriever := &cbFuncRetriever{docs: cbStubDocs()}

	docs, err := retrievers.Invoke(t.Context(), retriever, "q",
		runnables.WithCallbacks(callbacks.NewManager(cbFailingHandler{})))
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(docs) != 2 {
		t.Fatalf("docs %d, want 2", len(docs))
	}
}

// Handler errors on the error path must not mask the retrieval error either.
func TestInvokeHandlerErrorDoesNotMaskRetrievalError(t *testing.T) {
	failure := errors.New("retriever failed")
	retriever := &cbFailingRetriever{err: failure}

	_, err := retrievers.Invoke(t.Context(), retriever, "q",
		runnables.WithCallbacks(callbacks.NewManager(cbFailingHandler{})))
	if !errors.Is(err, failure) {
		t.Fatalf("error %v, want the original retrieval error", err)
	}
}

// A cancelled context still emits start, then the error event carrying the
// ctx error and the start input, and the ctx error is re-raised (Python
// emits start before the guarded retrieval).
func TestInvokeCancelledContextEmitsError(t *testing.T) {
	recorder := callbacks.NewRecorder()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	retriever := &cbFuncRetriever{docs: cbStubDocs()}

	_, err := retrievers.Invoke(ctx, retriever, "q",
		runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v, want context.Canceled", err)
	}
	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events %#v, want start + error", events)
	}
	failureEvent := events[1]
	if failureEvent.Kind != callbacks.EventRetrieverError || !errors.Is(failureEvent.Err, context.Canceled) {
		t.Fatalf("final event %#v, want retriever_error carrying context.Canceled", failureEvent)
	}
	if failureEvent.Input != "q" {
		t.Fatalf("error input %#v, want the query", failureEvent.Input)
	}
}

// Python's ensemble.py passes run_manager.get_child(tag=f"retriever_{i+1}")
// to every member invoke: routing a composite through Invoke makes each
// member a child run parented to the composite's run and inheriting its
// tags, while the composite itself emits exactly one start + end.
func TestInvokeCompositeNestsMemberRuns(t *testing.T) {
	recorder := callbacks.NewRecorder()
	ensemble, err := retrievers.NewEnsembleRetriever([]retrievers.Retriever{
		&cbFuncRetriever{docs: []documents.Document{documents.New("a", nil)}},
		&cbFuncRetriever{docs: []documents.Document{documents.New("b", nil)}},
	})
	if err != nil {
		t.Fatalf("new ensemble: %v", err)
	}

	docs, err := retrievers.Invoke(t.Context(), ensemble, "q",
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
		runnables.WithTags("rag"),
	)
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(docs) != 2 {
		t.Fatalf("docs %d, want 2 fused documents", len(docs))
	}

	events := recorder.Events()
	kinds := cbEventKinds(events)
	// One composite start, two member runs, one composite end.
	want := []callbacks.EventKind{
		callbacks.EventRetrieverStart,                              // ensemble
		callbacks.EventRetrieverStart, callbacks.EventRetrieverEnd, // member 1
		callbacks.EventRetrieverStart, callbacks.EventRetrieverEnd, // member 2
		callbacks.EventRetrieverEnd, // ensemble
	}
	if !reflect.DeepEqual(kinds, want) {
		t.Fatalf("kinds %v, want %v", kinds, want)
	}

	compositeRunID := events[0].RunID
	if compositeRunID == "" {
		t.Fatal("ensemble run id must be set")
	}
	if events[len(events)-1].RunID != compositeRunID {
		t.Fatalf("ensemble end run id %q, want %q", events[len(events)-1].RunID, compositeRunID)
	}
	// The composite events carry the caller tag only; the members inherit it
	// plus Python's per-member tag.
	if !reflect.DeepEqual(events[0].Tags, []string{"rag"}) {
		t.Fatalf("ensemble start tags %#v, want [rag]", events[0].Tags)
	}
	for i, event := range events[1:5] {
		if event.RunID == compositeRunID {
			t.Fatalf("member event %d reuses the ensemble run id", i)
		}
		if event.ParentID != compositeRunID {
			t.Fatalf("member event %d parent id %q, want the ensemble run %q", i, event.ParentID, compositeRunID)
		}
		wantTag := "retriever_1"
		if i >= 2 {
			wantTag = "retriever_2"
		}
		if !reflect.DeepEqual(event.Tags, []string{"rag", wantTag}) {
			t.Fatalf("member event %d tags %#v, want [rag %s]", i, event.Tags, wantTag)
		}
	}
}

// AsRunnable drives the retriever through every Runnable surface via Invoke,
// so each surface emits the same single start + end (or error).
func TestAsRunnableSurfacesEmitOnce(t *testing.T) {
	docs := cbStubDocs()
	retriever := &cbFuncRetriever{docs: docs}
	runnable := retrievers.AsRunnable(retriever)

	// The Runnable contract's schemas describe the query-to-documents shape.
	if got := runnable.InputSchema()["type"]; got != "string" {
		t.Fatalf("input schema type %v, want string", got)
	}
	if got := runnable.OutputSchema()["type"]; got != "array" {
		t.Fatalf("output schema type %v, want array", got)
	}

	// Invoke surface.
	recorder := callbacks.NewRecorder()
	got, err := runnable.Invoke(t.Context(), "q", runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !reflect.DeepEqual(got, docs) {
		t.Fatalf("docs %#v, want %#v", got, docs)
	}
	if kinds := cbEventKinds(recorder.Events()); !reflect.DeepEqual(kinds,
		[]callbacks.EventKind{callbacks.EventRetrieverStart, callbacks.EventRetrieverEnd}) {
		t.Fatalf("invoke surface kinds %v", kinds)
	}

	// Batch surface: one run per input (BaseRetriever default batch).
	recorder = callbacks.NewRecorder()
	batched, err := runnable.Batch(t.Context(), []string{"q1", "q2"}, runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if err != nil {
		t.Fatalf("batch: %v", err)
	}
	if len(batched) != 2 || len(batched[0]) != 2 || len(batched[1]) != 2 {
		t.Fatalf("batch results %#v", batched)
	}
	batchEvents := recorder.Events()
	if len(batchEvents) != 4 {
		t.Fatalf("batch events %d, want 2 runs x 2", len(batchEvents))
	}
	if batchEvents[0].RunID == batchEvents[2].RunID {
		t.Fatal("batch element runs must mint distinct run ids")
	}

	// Batch with a caller-supplied RunID: the id shifts to the elements'
	// parent (Func.Batch semantics), never onto an element run itself.
	recorder = callbacks.NewRecorder()
	if _, err := runnable.Batch(t.Context(), []string{"q1"}, runnables.WithCallbacks(callbacks.NewManager(recorder)), runnables.WithRunID("batch-run")); err != nil {
		t.Fatalf("batch: %v", err)
	}
	for _, event := range recorder.Events() {
		if event.RunID == "batch-run" {
			t.Fatal("element run must not reuse the caller-supplied run id")
		}
		if event.ParentID != "batch-run" {
			t.Fatalf("element parent id %q, want batch-run", event.ParentID)
		}
	}

	// Stream surface: single chunk, one start + end pair.
	recorder = callbacks.NewRecorder()
	stream, err := runnable.Stream(t.Context(), "q", runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	chunks := 0
	for {
		if _, ok, err := stream.Next(t.Context()); err != nil {
			t.Fatalf("stream next: %v", err)
		} else if !ok {
			break
		}
		chunks++
	}
	if chunks != 1 {
		t.Fatalf("stream chunks %d, want 1", chunks)
	}
	if kinds := cbEventKinds(recorder.Events()); !reflect.DeepEqual(kinds,
		[]callbacks.EventKind{callbacks.EventRetrieverStart, callbacks.EventRetrieverEnd}) {
		t.Fatalf("stream surface kinds %v", kinds)
	}

	// Stream failure: the constructor error surfaces after retriever_error.
	recorder = callbacks.NewRecorder()
	failing := retrievers.AsRunnable(&cbFailingRetriever{err: errors.New("retriever failed")})
	if _, err := failing.Stream(t.Context(), "q", runnables.WithCallbacks(callbacks.NewManager(recorder))); err == nil {
		t.Fatal("stream should surface the retrieval error")
	}
	if kinds := cbEventKinds(recorder.Events()); !reflect.DeepEqual(kinds,
		[]callbacks.EventKind{callbacks.EventRetrieverStart, callbacks.EventRetrieverError}) {
		t.Fatalf("failing stream kinds %v", kinds)
	}
}

// A nil retriever is rejected like core/tools.CreateRetrieverTool does, and
// nothing is emitted.
func TestInvokeNilRetriever(t *testing.T) {
	recorder := callbacks.NewRecorder()
	if _, err := retrievers.Invoke(t.Context(), nil, "q", runnables.WithCallbacks(callbacks.NewManager(recorder))); err == nil {
		t.Fatal("nil retriever must be rejected")
	}
	if events := recorder.Events(); len(events) != 0 {
		t.Fatalf("emitted %#v, want none", events)
	}
}

// The anonymous-type fallback: a retriever whose Go type has no name gets
// the stable default run name "retriever".
func TestRetrieverNameAnonymousTypeFallback(t *testing.T) {
	recorder := callbacks.NewRecorder()
	anonymous := struct {
		retrievers.Retriever
	}{Retriever: &cbFuncRetriever{docs: cbStubDocs()}}

	if _, err := retrievers.Invoke(t.Context(), anonymous, "q",
		runnables.WithCallbacks(callbacks.NewManager(recorder))); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	for _, event := range recorder.Events() {
		if event.Name != "retriever" {
			t.Fatalf("event %s name %q, want the anonymous-type fallback %q", event.Kind, event.Name, "retriever")
		}
	}
}

// ---- helpers -------------------------------------------------------------

// cbFailingHandler fails every event, the Go analog of a raising Python
// callback handler.
type cbFailingHandler struct{}

func (cbFailingHandler) HandleEvent(context.Context, callbacks.Event) error {
	return errors.New("handler failed")
}

func cbEventKinds(events []callbacks.Event) []callbacks.EventKind {
	kinds := make([]callbacks.EventKind, 0, len(events))
	for _, event := range events {
		kinds = append(kinds, event.Kind)
	}
	return kinds
}
