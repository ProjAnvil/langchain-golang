package graph

// typed.go is the typed StateGraph façade — the Go port of Python
// langgraph's generic graph surface (graph/state.py):
//
//	class StateGraph(Generic[StateT, ContextT, InputT, OutputT])
//	class CompiledStateGraph(Pregel[StateT, ContextT, InputT, OutputT])
//
// Python's type parameters are a static-analysis layer over a dynamic
// dict/channel runtime; the Go façade is the same design in Go terms: the
// generics live in a boundary layer (node adapters, typed invoke, typed
// state readers) while the underlying graph — channels, reducers,
// interrupts, Send/Command, checkpoints, streaming — stays the untyped
// Python-parity core. Interrupt payloads, Command updates, and checkpoint
// values are untyped in Python too and are NOT covered by this layer.
//
// Go methods cannot introduce type parameters, so the generic constructors
// are package-level functions; the ContextT parameter's carrier is
// graph.TypedContext (runtime.ContextOf asserts exact-typed bags only):
//
//	g := graph.NewStateGraph()
//	g.AddNode("step", graph.Node(func(rt runtime.Runtime, s MyState) (MyState, error) { ... }))
//	cg, err := graph.CompileTyped[MyState, MyInput, MyOutput](g)
//	out, err := cg.Invoke(ctx, MyInput{...})
//
// The per-node variant mirrors Python's add_node(input_schema=...): the node
// sees (and returns) a schema-shaped view of the state, so its update
// touches exactly that schema's fields.

import (
	"context"
	"fmt"
	"iter"
	"reflect"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// TypedNode adapts a typed node function to the dynamic NodeFunc. The state
// map is decoded into S (Python's `_coerce_state` boundary) and the returned
// S flattens into updates over ALL its fields — Python's `_state_items`
// model-return semantics, where a typed return overwrites every declared
// key (zero values included).
//
// Boundary contract (Python's model-return footgun, inherited verbatim):
// returning a freshly constructed struct literal writes the zero value of
// every unset field — a LastValue channel is wiped, and under a reducer the
// decoded-and-appended value folds onto the channel AGAIN (double-append;
// the delta discipline applies). Returning the decoded-and-mutated state
// re-writes every current value, which is safe for idempotent reducers but
// can clobber under concurrent supersteps. Python's mainstream escape —
// returning a partial dict of only the changed keys — has no typed Go
// spelling on this adapter; use TypedUpdate (nil pointer fields skip the
// write) or TypedNodeWith (a per-node subset schema) for partial updates,
// or the dynamic NodeFunc layer directly.
func TypedNode[S any](fn func(rt runtime.Runtime, state S) (S, error)) NodeFunc {
	return func(rt runtime.Runtime, state map[string]any) (any, error) {
		typed, err := DecodeState[S](state)
		if err != nil {
			return nil, err
		}
		out, err := fn(rt, typed)
		if err != nil {
			return nil, err
		}
		return EncodeUpdate(out)
	}
}

// TypedNodeWith is TypedNode with a per-node schema U (Python's
// add_node(input_schema=...)): the node receives U decoded from the state's
// U-fields and its return updates exactly U's fields (all of them — zero
// values included; U is a subset of S statically, not per call). The
// constructor validates U ⊆ S — every json key of U must be a declared key
// of S — because the Go core auto-creates a channel for unknown keys where
// Python warns and drops the write (pregel/_algo.py), so a mistyped U tag
// would otherwise persist as a silent orphan state key.
func TypedNodeWith[S, U any](fn func(rt runtime.Runtime, state U) (U, error)) NodeFunc {
	if err := validateSubset[S, U](); err != nil {
		return failingNode(err)
	}
	return func(rt runtime.Runtime, state map[string]any) (any, error) {
		var typed U
		if err := (ReflectCodec{}).DecodeState(state, &typed); err != nil {
			return nil, err
		}
		out, err := fn(rt, typed)
		if err != nil {
			return nil, err
		}
		return (ReflectCodec{}).EncodeUpdate(out)
	}
}

// TypedUpdate is the typed spelling of Python's mainstream partial-update
// pattern (a node returning a plain dict of only the changed keys): the node
// receives the full S and returns a U whose NIL POINTER fields are skipped —
// only the fields the node actually set become channel writes. A non-nil
// pointer writes through, including to a zero value, so "write zero" stays
// expressible (*x = 0). U ⊆ S is validated like TypedNodeWith. The write
// granularity is static per node (U's field set); a dynamic per-call key set
// has no typed Go spelling — use the dynamic NodeFunc layer for that.
func TypedUpdate[S, U any](fn func(rt runtime.Runtime, state S) (U, error)) NodeFunc {
	if err := validateSubset[S, U](); err != nil {
		return failingNode(err)
	}
	return func(rt runtime.Runtime, state map[string]any) (any, error) {
		typed, err := DecodeState[S](state)
		if err != nil {
			return nil, err
		}
		out, err := fn(rt, typed)
		if err != nil {
			return nil, err
		}
		return encodePartialUpdate(out)
	}
}

// validateSubset fails fast when U declares a state key S does not (issue
// #7): the orphan key would silently persist in the Go core's auto-created
// channel instead of Python's warn-and-drop.
func validateSubset[S, U any]() error {
	var s S
	var u U
	stateType := structTypeOf[S]()
	if stateType == nil {
		return fmt.Errorf("graph: typed node state schema %T is not a struct — the typed façade needs a struct state (json tags key the channels)", s)
	}
	updateType := structTypeOf[U]()
	if updateType == nil {
		return fmt.Errorf("graph: typed node update schema %T is not a struct — partial updates need a struct schema (pointer fields skip the write)", u)
	}
	stateKeys := map[string]bool{}
	for _, f := range layoutOf(stateType).fields {
		stateKeys[f.key] = true
	}
	for _, f := range layoutOf(updateType).fields {
		if !stateKeys[f.key] {
			return fmt.Errorf("graph: typed node update schema %T declares key %q which the state schema %T does not — fix the json tag or extend the state", u, f.key, s)
		}
	}
	return nil
}

// structTypeOf peels pointers and interfaces down to T's struct type,
// reporting nil when T is not (transitively) a struct.
func structTypeOf[T any]() reflect.Type {
	t := reflect.TypeOf((*T)(nil)).Elem()
	for t.Kind() == reflect.Pointer || t.Kind() == reflect.Interface {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return nil
	}
	return t
}

// failingNode wraps a construction-time validation error into a NodeFunc
// that fails on first (and every) invocation, keeping the error at the
// boundary that caused it.
func failingNode(err error) NodeFunc {
	return func(runtime.Runtime, map[string]any) (any, error) {
		return nil, err
	}
}

// TypedRoute adapts a typed conditional-edge router to ConditionalEdge.
func TypedRoute[S any](fn func(rt runtime.Runtime, state S) ([]any, error)) ConditionalEdge {
	return func(rt runtime.Runtime, state map[string]any) ([]any, error) {
		typed, err := DecodeState[S](state)
		if err != nil {
			return nil, err
		}
		return fn(rt, typed)
	}
}

// DecodeState materializes a typed state from a dynamic state map using the
// default codec. Exported for tests and for consumer-side decoding of
// snapshots and stream chunks.
func DecodeState[S any](state map[string]any) (S, error) {
	var out S
	if err := (ReflectCodec{}).DecodeState(state, &out); err != nil {
		return out, err
	}
	return out, nil
}

// EncodeUpdate flattens a typed update into a channel-write map using the
// default codec. Exported for tests and for typed UpdateState payloads.
func EncodeUpdate[U any](v U) (map[string]any, error) {
	return (ReflectCodec{}).EncodeUpdate(v)
}

// TypedCompiledGraph is a typed handle on a compiled graph
// (CompiledStateGraph in Python): typed invoke over In/Out plus typed state
// readers for observability. The zero In/Out distinction matches Python's
// input_schema/output_schema; In = Out = S is the common shape.
type TypedCompiledGraph[S, In, Out any] struct {
	*CompiledGraph
	Codec Codec
}

// CompileTyped compiles a StateGraph into its typed handle
// (StateGraph.compile() -> CompiledStateGraph). The type parameters mirror
// Python's Generic[StateT, InputT, OutputT] triple; ContextT lives on
// runtime.ContextOf instead (see below).
func CompileTyped[S, In, Out any](g *StateGraph, opts ...CompileOption) (*TypedCompiledGraph[S, In, Out], error) {
	cg, err := g.Compile(opts...)
	if err != nil {
		return nil, err
	}
	return &TypedCompiledGraph[S, In, Out]{CompiledGraph: cg, Codec: ReflectCodec{}}, nil
}

// Invoke runs the graph from a typed input and decodes the result state
// into Out (an interrupt pause decodes the pause-time state the same way).
func (t *TypedCompiledGraph[S, In, Out]) Invoke(ctx context.Context, input In) (Out, error) {
	return t.InvokeWithOptions(ctx, input, Options{})
}

// InvokeWithOptions is Invoke with run options; resume flows stay dynamic
// (Options.Resume carries interrupt answers, as in Python).
func (t *TypedCompiledGraph[S, In, Out]) InvokeWithOptions(ctx context.Context, input In, opts Options) (Out, error) {
	encoded, err := t.Codec.EncodeUpdate(input)
	if err != nil {
		var zero Out
		return zero, fmt.Errorf("graph: encode typed input: %w", err)
	}
	res, err := t.CompiledGraph.InvokeWithOptions(ctx, encoded, opts)
	if err != nil {
		var zero Out
		return zero, err
	}
	var out Out
	if err := t.Codec.DecodeState(res.Values, &out); err != nil {
		return out, err
	}
	return out, nil
}

// Resume continues an interrupted run without sending a new input — the
// typed spelling of Python's invoke(None, config): the thread's
// checkpointed state passes through untouched (a zero In encoded by Invoke
// would overwrite every declared key with zeros instead, which is the
// full-field input contract, not a resume).
func (t *TypedCompiledGraph[S, In, Out]) Resume(ctx context.Context, opts Options) (Out, error) {
	res, err := t.ResumeDetailed(ctx, opts)
	return res.Out, err
}

// ResumeDetailed is Resume returning the typed decode alongside the raw
// Result (interrupt list and pause-time values).
func (t *TypedCompiledGraph[S, In, Out]) ResumeDetailed(ctx context.Context, opts Options) (TypedResult[Out], error) {
	res, err := t.CompiledGraph.InvokeWithOptions(ctx, map[string]any{}, opts)
	if err != nil {
		return TypedResult[Out]{}, err
	}
	var out Out
	if err := t.Codec.DecodeState(res.Values, &out); err != nil {
		return TypedResult[Out]{}, err
	}
	return TypedResult[Out]{Out: out, Values: res.Values, Interrupts: res.Interrupts}, nil
}

// TypedContext decodes the run-scoped context bag into T — the Go analog of
// Python's Runtime[ContextT] with _coerce_context (main.py:4562 coerces the
// dict to the context_schema model). ok is false when no context is
// configured; a configured context that fails to decode errors loudly.
func TypedContext[T any](rt runtime.Runtime) (T, bool, error) {
	bag, ok := rt.Context.(map[string]any)
	if !ok {
		var zero T
		if rt.Context == nil {
			return zero, false, nil
		}
		return zero, false, fmt.Errorf("graph: runtime context is %T, want a map bag", rt.Context)
	}
	var out T
	if err := (ReflectCodec{}).DecodeState(bag, &out); err != nil {
		var zero T
		return zero, true, err
	}
	return out, true, nil
}

// TypedResult pairs the decoded Out with the run's dynamic Result (interrupt
// payloads included) so consumers keep the untyped surface Python exposes.
type TypedResult[Out any] struct {
	Out        Out
	Values     map[string]any
	Interrupts []types.Interrupt
}

// InvokeDetailed is Invoke returning the typed decode alongside the raw
// Result (interrupt list and pause-time values).
func (t *TypedCompiledGraph[S, In, Out]) InvokeDetailed(ctx context.Context, input In, opts Options) (TypedResult[Out], error) {
	encoded, err := t.Codec.EncodeUpdate(input)
	if err != nil {
		return TypedResult[Out]{}, fmt.Errorf("graph: encode typed input: %w", err)
	}
	res, err := t.CompiledGraph.InvokeWithOptions(ctx, encoded, opts)
	if err != nil {
		return TypedResult[Out]{}, err
	}
	var out Out
	if err := t.Codec.DecodeState(res.Values, &out); err != nil {
		return TypedResult[Out]{}, err
	}
	return TypedResult[Out]{Out: out, Values: res.Values, Interrupts: res.Interrupts}, nil
}

// TypedSnapshot is a state-history entry with the channel map decoded into
// S — the observability surface (Python exposes StateSnapshot with dynamic
// values; the typed decode is the Go addition).
type TypedSnapshot[S any] struct {
	Snapshot StateSnapshot
	State    S
}

// State decodes the thread's current state into S (observability read).
func (t *TypedCompiledGraph[S, In, Out]) State(ctx context.Context, cfg checkpoint.Config) (TypedSnapshot[S], error) {
	snap, err := t.CompiledGraph.GetState(ctx, cfg)
	if err != nil {
		return TypedSnapshot[S]{}, err
	}
	var state S
	if err := t.Codec.DecodeState(snap.Values, &state); err != nil {
		return TypedSnapshot[S]{}, err
	}
	return TypedSnapshot[S]{Snapshot: snap, State: state}, nil
}

// StateHistory decodes the thread's state history into S entries, newest
// first (matching GetStateHistory's order).
func (t *TypedCompiledGraph[S, In, Out]) StateHistory(ctx context.Context, cfg checkpoint.Config, opts checkpoint.ListOptions) ([]TypedSnapshot[S], error) {
	snaps, err := t.CompiledGraph.GetStateHistory(ctx, cfg, opts)
	if err != nil {
		return nil, err
	}
	out := make([]TypedSnapshot[S], len(snaps))
	for i, snap := range snaps {
		var state S
		if err := t.Codec.DecodeState(snap.Values, &state); err != nil {
			return nil, err
		}
		out[i] = TypedSnapshot[S]{Snapshot: snap, State: state}
	}
	return out, nil
}

// StreamValues invokes the graph streaming, yielding the decoded S value
// for every values-mode chunk (each chunk decodes against the partial state
// carried on the chunk, as Python's stream_mode="values" surfaces the
// growing state). Non-values chunks are skipped; stream errors terminate
// the sequence.
func (t *TypedCompiledGraph[S, In, Out]) StreamValues(ctx context.Context, input In, opts StreamOptions) iter.Seq2[S, error] {
	return func(yield func(S, error) bool) {
		encoded, err := t.Codec.EncodeUpdate(input)
		if err != nil {
			var zero S
			yield(zero, fmt.Errorf("graph: encode typed input: %w", err))
			return
		}
		for chunk, err := range t.CompiledGraph.Stream(ctx, encoded, opts) {
			if err != nil {
				var zero S
				yield(zero, err)
				return
			}
			if chunk.Mode != StreamValues {
				continue
			}
			values, _ := chunk.Payload.(map[string]any)
			var state S
			if err := t.Codec.DecodeState(values, &state); err != nil {
				var zero S
				yield(zero, err)
				return
			}
			if !yield(state, nil) {
				return
			}
		}
	}
}
