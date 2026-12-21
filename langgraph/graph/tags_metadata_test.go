package graph

// Tests for run-level tracing tags/metadata (Options.Tags/Options.Metadata,
// Python's invoke `config={"tags": [...], "metadata": {...}}`) and node-level
// metadata (NodePolicies.Metadata, Python's `add_node(..., metadata=...)`).
//
// Python semantics being pinned (pregel/_algo.py:655-706, prepare_single_task):
// every task's config merges the invoke config with
// {"metadata": taskMetadata, "tags": proc.tags} where taskMetadata starts
// from the langgraph_* task keys and is overlaid by the node's metadata —
// so run metadata is the base, the executor's langgraph_* keys sit in the
// middle, and node metadata wins conflicts. Every tracer (callback handler)
// attached to the run observes the merged tags/metadata on every event the
// task (or anything it invokes) emits, and the invoke config propagates into
// subgraph runs.

import (
	"context"
	"errors"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// tagsNode is a node that invokes a Func runnable with the node context's
// callback manager fanned into its config (the documented emit path), so the
// tracer sees chain events carrying the task's tags/metadata.
func tagsNode(rt runtime.Runtime, _ map[string]any) (any, error) {
	manager, ok := callbacks.ManagerFromContext(rt)
	if !ok {
		return nil, errors.New("tags metadata test: no callback manager in the node context")
	}
	fn := runnables.NewFunc(
		func(_ context.Context, _ string, _ ...runnables.Option) (string, error) {
			return "ok", nil
		},
		schema.String(""), schema.String(""),
	)
	out, err := fn.Invoke(rt, "in", runnables.WithCallbacks(manager))
	if err != nil {
		return nil, err
	}
	return map[string]any{"out": out}, nil
}

// errNoManager is the error tagsNode-free nodes return when a manager was
// installed where the test expects none.
var errNoManager = errors.New("unexpected manager: the run installed none")

// eventsByKind flattens the recorder's events for assertions.
func eventsByKind(events []callbacks.Event, kind callbacks.EventKind) []callbacks.Event {
	var out []callbacks.Event
	for _, e := range events {
		if e.Kind == kind {
			out = append(out, e)
		}
	}
	return out
}

// TestRunTagsAndMetadataOnChainEvents pins that Options.Tags/Metadata reach
// the chain events a node's runnable emits (Python: invoke config tags and
// metadata propagate onto every task run and its children).
func TestRunTagsAndMetadataOnChainEvents(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("worker", tagsNode)
	g.AddEdge(types.START, "worker")
	g.AddEdge("worker", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	recorder := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(recorder))
	_, err = cg.InvokeWithOptions(ctx, nil, Options{
		Tags:     []string{"wave", "traced"},
		Metadata: map[string]any{"tenant": "acme", "env": "test"},
	})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}
	starts := eventsByKind(recorder.Events(), callbacks.EventChainStart)
	if len(starts) != 1 {
		t.Fatalf("chain_start events = %d, want 1", len(starts))
	}
	ev := starts[0]
	if got, want := ev.Tags, []string{"wave", "traced"}; !equalStrings(got, want) {
		t.Fatalf("chain_start Tags = %v, want %v", got, want)
	}
	if got := ev.Metadata["tenant"]; got != "acme" {
		t.Fatalf("chain_start Metadata[tenant] = %v, want acme", got)
	}
	if got := ev.Metadata["env"]; got != "test" {
		t.Fatalf("chain_start Metadata[env] = %v, want test", got)
	}
	// The executor's langgraph_* task keys ride the same events (Python's
	// task metadata).
	if got := ev.Metadata["langgraph_node"]; got != "worker" {
		t.Fatalf("Metadata[langgraph_node] = %v, want worker", got)
	}
	if _, ok := ev.Metadata["langgraph_step"]; !ok {
		t.Fatalf("Metadata missing langgraph_step: %v", ev.Metadata)
	}
	if _, ok := ev.Metadata["langgraph_triggers"]; !ok {
		t.Fatalf("Metadata missing langgraph_triggers: %v", ev.Metadata)
	}
	if _, ok := ev.Metadata["langgraph_checkpoint_ns"]; !ok {
		t.Fatalf("Metadata missing langgraph_checkpoint_ns: %v", ev.Metadata)
	}
	// The end event carries them too (every event of the run, not just start).
	ends := eventsByKind(recorder.Events(), callbacks.EventChainEnd)
	if len(ends) != 1 {
		t.Fatalf("chain_end events = %d, want 1", len(ends))
	}
	if !equalStrings(ends[0].Tags, []string{"wave", "traced"}) {
		t.Fatalf("chain_end Tags = %v, want [wave traced]", ends[0].Tags)
	}
	if got := ends[0].Metadata["tenant"]; got != "acme" {
		t.Fatalf("chain_end Metadata[tenant] = %v, want acme", got)
	}
}

// TestNodeMetadataOverridesRunMetadata pins the merge order (Python:
// metadata.update(proc.metadata) after the config merge, _algo.py:665-667):
// run metadata is the base and the node's NodePolicies.Metadata overlays it,
// key by key.
func TestNodeMetadataOverridesRunMetadata(t *testing.T) {
	g := NewStateGraph()
	g.AddNodeWithPolicies("worker", tagsNode, NodePolicies{
		Metadata: map[string]any{
			"tenant": "node-tenant", // overrides the run's value
			"node":   "specific",    // node-only key
		},
	})
	g.AddEdge(types.START, "worker")
	g.AddEdge("worker", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	recorder := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(recorder))
	_, err = cg.InvokeWithOptions(ctx, nil, Options{
		Metadata: map[string]any{"tenant": "run-tenant", "run": "r1"},
	})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}
	starts := eventsByKind(recorder.Events(), callbacks.EventChainStart)
	if len(starts) != 1 {
		t.Fatalf("chain_start events = %d, want 1", len(starts))
	}
	md := starts[0].Metadata
	if got := md["tenant"]; got != "node-tenant" {
		t.Fatalf("Metadata[tenant] = %v, want node-tenant (node metadata overlays run metadata)", got)
	}
	if got := md["node"]; got != "specific" {
		t.Fatalf("Metadata[node] = %v, want specific", got)
	}
	if got := md["run"]; got != "r1" {
		t.Fatalf("Metadata[run] = %v, want r1 (run keys survive the overlay)", got)
	}
}

// TestNodeMetadataWithoutRunOptions pins that a node's metadata applies with
// no run-level Options set (Python: add_node(metadata=...) works standalone).
func TestNodeMetadataWithoutRunOptions(t *testing.T) {
	g := NewStateGraph()
	g.AddNodeWithPolicies("worker", tagsNode, NodePolicies{
		Metadata: map[string]any{"node": "specific"},
	})
	g.AddEdge(types.START, "worker")
	g.AddEdge("worker", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	recorder := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(recorder))
	if _, err := cg.Invoke(ctx, nil); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	starts := eventsByKind(recorder.Events(), callbacks.EventChainStart)
	if len(starts) != 1 {
		t.Fatalf("chain_start events = %d, want 1", len(starts))
	}
	if got := starts[0].Metadata["node"]; got != "specific" {
		t.Fatalf("Metadata[node] = %v, want specific", got)
	}
	if got := starts[0].Metadata["langgraph_node"]; got != "worker" {
		t.Fatalf("Metadata[langgraph_node] = %v, want worker", got)
	}
}

// TestTagsMetadataPropagateIntoSubgraph pins that the parent run's
// Options.Tags/Metadata ride into subgraph runs (Python's config
// propagation), and that a child node's own NodePolicies.Metadata still
// overlays them at the child's task layer.
func TestTagsMetadataPropagateIntoSubgraph(t *testing.T) {
	child := NewStateGraph()
	child.AddNodeWithPolicies("inner", tagsNode, NodePolicies{
		Metadata: map[string]any{"tenant": "child-tenant"},
	})
	child.AddEdge(types.START, "inner")
	child.AddEdge("inner", types.END)
	childCG, err := child.Compile()
	if err != nil {
		t.Fatalf("child Compile() error = %v", err)
	}

	g := NewStateGraph()
	g.AddNode("outer", tagsNode)
	g.AddSubgraph("sub", childCG)
	g.AddEdge(types.START, "outer")
	g.AddEdge("outer", "sub")
	g.AddEdge("sub", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	recorder := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(recorder))
	if _, err := cg.InvokeWithOptions(ctx, nil, Options{
		Tags:     []string{"parent-tag"},
		Metadata: map[string]any{"tenant": "parent-tenant", "run": "r9"},
	}); err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}

	// The outer node's events carry the parent's tags/metadata...
	outerStarts := chainStartsForNode(recorder.Events(), "outer")
	if len(outerStarts) == 0 {
		t.Fatalf("no chain_start events for the outer node's runnable: %+v", recorder.Events())
	}
	if !equalStrings(outerStarts[0].Tags, []string{"parent-tag"}) {
		t.Fatalf("outer Tags = %v, want [parent-tag]", outerStarts[0].Tags)
	}
	if got := outerStarts[0].Metadata["run"]; got != "r9" {
		t.Fatalf("outer Metadata[run] = %v, want r9", got)
	}
	// ...and the SUBGRAPH node's events carry them too...
	subStarts := chainStartsForNode(recorder.Events(), "inner")
	if len(subStarts) == 0 {
		t.Fatalf("no chain_start events for the subgraph node's runnable: %+v", recorder.Events())
	}
	if !equalStrings(subStarts[0].Tags, []string{"parent-tag"}) {
		t.Fatalf("subgraph Tags = %v, want [parent-tag] (propagated)", subStarts[0].Tags)
	}
	// ...with the child node's metadata overlaying the run's.
	if got := subStarts[0].Metadata["tenant"]; got != "child-tenant" {
		t.Fatalf("subgraph Metadata[tenant] = %v, want child-tenant (child node overlays run metadata)", got)
	}
	if got := subStarts[0].Metadata["run"]; got != "r9" {
		t.Fatalf("subgraph Metadata[run] = %v, want r9", got)
	}
	// The child task's langgraph_node is the child's node name.
	if got := subStarts[0].Metadata["langgraph_node"]; got != "inner" {
		t.Fatalf("subgraph Metadata[langgraph_node] = %v, want inner", got)
	}
}

// chainStartsForNode returns chain_start events whose langgraph_node
// metadata names node (the outer test's "worker" runs in both the parent and
// the subgraph graphs, so node-name filtering is needed).
func chainStartsForNode(events []callbacks.Event, node string) []callbacks.Event {
	var out []callbacks.Event
	for _, e := range events {
		if e.Kind != callbacks.EventChainStart {
			continue
		}
		if e.Metadata["langgraph_node"] == node {
			out = append(out, e)
		}
	}
	return out
}

// TestTagsMetadataInertWithoutManager pins the documented inertness: no
// callback manager in the run context means nothing to attach to (Go has no
// ambient tracer chain), and the run still completes.
func TestTagsMetadataInertWithoutManager(t *testing.T) {
	g := NewStateGraph()
	g.AddNodeWithPolicies("worker", func(rt runtime.Runtime, _ map[string]any) (any, error) {
		if _, ok := callbacks.ManagerFromContext(rt); ok {
			return nil, errNoManager
		}
		return map[string]any{"done": true}, nil
	}, NodePolicies{Metadata: map[string]any{"k": "v"}})
	g.AddEdge(types.START, "worker")
	g.AddEdge("worker", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	res, err := cg.InvokeWithOptions(t.Context(), nil, Options{
		Tags:     []string{"t"},
		Metadata: map[string]any{"m": 1},
	})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}
	if res.Values["done"] != true {
		t.Fatalf("done = %v, want true", res.Values["done"])
	}
}

// equalStrings compares string slices element-wise.
func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
