// This file implements retriever lifecycle callbacks: the Go counterpart of
// Python's BaseRetriever.invoke/ainvoke instrumentation
// (libs/core/langchain_core/retrievers.py:179-300). Python's BaseRetriever is
// a Runnable whose invoke emits on_retriever_start (input=query, name=run_name
// or get_name(), a run id), runs the retrieval, then emits
// on_retriever_end(documents) — or on_retriever_error(err) followed by
// re-raising the error (#41820).
//
// Go's Retriever interface has no config parameter and stays unchanged: the
// emission boundary is the package-level Invoke function plus AsRunnable, the
// adapter that lets a retriever drive runnables (chains, StreamEvents) as its
// own run the way Python's Runnable subclass does. Emission lives at this
// boundary, NOT inside each retriever, so every retrieval invoked through it
// emits exactly one start and exactly one end-or-error, and composite
// retrievers that route their member calls back through Invoke produce nested
// child runs (Python's run_manager.get_child() behavior) without ever
// double-reporting their own.
//
// The v2 StreamEvents projection (core/runnables/eventstream.go) maps the
// three kinds onto on_retriever_start / on_retriever_end / on_retriever_error
// with data.input / data.output / data.error + data.input.

package retrievers

import (
	"context"
	"fmt"
	"reflect"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/documents"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
)

// Invoke runs one retrieval with retriever lifecycle callbacks, mirroring
// BaseRetriever.invoke (libs/core/langchain_core/retrievers.py:179): it emits
// EventRetrieverStart with Input set to the query, calls the retriever, then
// emits EventRetrieverEnd with Output set to the documents — or, on failure,
// EventRetrieverError carrying the error and the query as Input (#41820)
// before returning the error unchanged.
//
// The callback manager resolves from the caller's options (runnables.WithCallbacks)
// first and from the context second (callbacks.ContextWithManager — installed
// here for nested retrievers, and by every instrumented runnables run), so a
// retriever called inside an instrumented chain emits as a child run. With no
// manager on either channel the retrieval is a plain passthrough: nothing is
// emitted and behavior matches calling GetRelevantDocuments directly.
//
// Event fields follow the existing conventions (core/language emitChatEvent,
// core/runnables chainRun): Name comes from runnables.WithName (Python's
// run_name) or, unset, from the retriever's Go type (Python's get_name());
// RunID comes from runnables.WithRunID or is freshly minted; ParentID, Tags,
// and Metadata pass through from the options. Metadata is the caller's only —
// Go retriever types carry no static metadata and there is no LangSmith
// retriever-parameter analog (Python merges ls_retriever_name et al. into
// inheritable_metadata; see DIVERGENCES.md). Handler errors are swallowed:
// instrumentation must never fail the business call (the core/runnables
// chainRun convention; chat models are the deliberate exception).
func Invoke(
	ctx context.Context,
	r Retriever,
	query string,
	opts ...runnables.Option,
) ([]documents.Document, error) {
	if r == nil {
		return nil, fmt.Errorf("retriever is required")
	}
	cfg := runnables.NewConfig(opts...)
	manager := cfg.Callbacks
	if manager.Empty() {
		// Context fallback: a manager installed by an enclosing instrumented
		// run (or by this boundary for the caller's own retriever run) drives
		// emission without explicit options. Known limitation: the generic
		// carrier installed by core/runnables chain runs carries no parent
		// run ID, so a bare Invoke inside a chain body projects as a
		// root-level run — callers wanting exact parent linkage forward the
		// chain's options (as the Fn contract already passes them) instead of
		// relying on the context.
		if discovered, ok := callbacks.ManagerFromContext(ctx); ok && !discovered.Empty() {
			manager = discovered
		}
	}
	if manager.Empty() {
		return r.GetRelevantDocuments(ctx, query)
	}

	run := retrieverRun{
		manager:  manager,
		runID:    cfg.RunID,
		parentID: cfg.ParentID,
		name:     cfg.Name,
		tags:     cfg.Tags,
		metadata: cfg.Metadata,
		input:    query,
	}
	if run.runID == "" {
		run.runID = runnables.NewRunID()
	}
	if run.name == "" {
		run.name = retrieverName(r)
	}
	run.emit(ctx, callbacks.Event{Kind: callbacks.EventRetrieverStart, Input: query})

	// Child context for nested retrievers: a composite routed through Invoke
	// calls Invoke(ctx, member, ...) with this ctx, so members emit as child
	// runs parented to this run and inherit its tags/metadata — Python's
	// run_manager.get_child() (ensemble.py/multi_query.py pass it to every
	// member retriever.invoke).
	child := manager.Child(run.runID).WithTags(cfg.Tags...).WithMetadata(cfg.Metadata)
	docs, err := r.GetRelevantDocuments(callbacks.ContextWithManager(ctx, child), query)
	if err != nil {
		run.emit(ctx, callbacks.Event{
			Kind:  callbacks.EventRetrieverError,
			Input: run.input,
			Error: err.Error(),
			Err:   err,
		})
		return nil, err
	}
	run.emit(ctx, callbacks.Event{Kind: callbacks.EventRetrieverEnd, Output: docs})
	return docs, nil
}

// retrieverRun tracks one retrieval run; it mirrors core/runnables chainRun:
// fixed identity fields so start/end/error pair by RunID into one run tree
// node, and the start input snapshot attached to the error event (#41820:
// Python's _send_error reports the failing run's input in data["input"]).
type retrieverRun struct {
	manager  callbacks.Manager
	runID    string
	parentID string
	name     string
	tags     []string
	metadata map[string]any
	input    string
}

// emit fills the run identity fields and dispatches to the manager. Handler
// errors are swallowed: instrumentation must never fail the business call.
// Tags and metadata are passed by reference (not cloned); handlers must not
// mutate them.
func (r retrieverRun) emit(ctx context.Context, event callbacks.Event) {
	event.Name = r.name
	event.RunID = r.runID
	event.ParentID = r.parentID
	event.Tags = r.tags
	event.Metadata = r.metadata
	_ = r.manager.Emit(ctx, event)
}

// retrieverName derives the default run name from the retriever's Go type,
// the counterpart of Python's Serializable.get_name() (the class name):
// Static becomes "Static", *TimeWeightedVectorStoreRetriever becomes
// "TimeWeightedVectorStoreRetriever". Anonymous struct types have no name and
// fall back to "retriever".
func retrieverName(r Retriever) string {
	t := reflect.TypeOf(r)
	if t == nil {
		return "retriever"
	}
	if t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if name := t.Name(); name != "" {
		return name
	}
	return "retriever"
}

// AsRunnable adapts a retriever to the Runnable contract so it composes in
// chains (retriever | formatter) and drives runnables.StreamEvents as its own
// root run — the way Python's BaseRetriever, a Runnable subclass, supports
// invoke/batch/stream/astream_events directly. Every surface routes through
// Invoke, so each invocation emits the same single start plus one
// end-or-error regardless of surface; Stream is the single-chunk stream
// Python's default Runnable.stream produces for a retriever, and Batch is
// one run per input (a caller-supplied RunID shifts to the elements' parent,
// Func.Batch semantics).
func AsRunnable(r Retriever) runnables.Runnable[string, []documents.Document] {
	return retrieverRunnable{inner: r}
}

// retrieverRunnable is AsRunnable's adapter; Invoke guards a nil inner.
type retrieverRunnable struct {
	inner Retriever
}

var _ runnables.Runnable[string, []documents.Document] = retrieverRunnable{}

// Invoke retrieves documents for the query (BaseRetriever.invoke).
func (r retrieverRunnable) Invoke(
	ctx context.Context,
	query string,
	opts ...runnables.Option,
) ([]documents.Document, error) {
	return Invoke(ctx, r.inner, query, opts...)
}

// Batch retrieves documents for every query while preserving order, bounded
// by the config's MaxConcurrency; with callbacks active each element is its
// own run (BaseRetriever default Runnable.batch).
func (r retrieverRunnable) Batch(
	ctx context.Context,
	queries []string,
	opts ...runnables.Option,
) ([][]documents.Document, error) {
	if cfg := runnables.NewConfig(opts...); !cfg.Callbacks.Empty() && cfg.RunID != "" {
		// The caller's RunID names the batch elements' parent, not one of
		// the element runs; each Invoke mints its own fresh run ID.
		opts = append(append([]runnables.Option(nil), opts...), runnables.Option(func(c *runnables.Config) {
			if c.ParentID == "" {
				c.ParentID = c.RunID
			}
			c.RunID = ""
		}))
	}
	return runnables.ParallelMap(ctx, runnables.NewConfig(opts...), queries, func(ctx context.Context, query string) ([]documents.Document, error) {
		return Invoke(ctx, r.inner, query, opts...)
	})
}

// Stream retrieves documents and yields them as one chunk (BaseRetriever
// default Runnable.stream: a single full result). A retrieval failure
// surfaces as the Stream constructor error after on_retriever_error fired.
func (r retrieverRunnable) Stream(
	ctx context.Context,
	query string,
	opts ...runnables.Option,
) (runnables.Stream[[]documents.Document], error) {
	docs, err := Invoke(ctx, r.inner, query, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([][]documents.Document{docs}), nil
}

// InputSchema describes the query input.
func (r retrieverRunnable) InputSchema() schema.Schema {
	return schema.String("retrieval query")
}

// OutputSchema describes the retrieved document list.
func (r retrieverRunnable) OutputSchema() schema.Schema {
	return schema.Schema{
		"type":        "array",
		"description": "retrieved documents",
		"items":       schema.String("document page content"),
	}
}
