package graph

// Tests for deferred nodes (NodePolicies.Defer / AddNodeWithDefer), ported
// from Python 1.3.5's `add_node(..., defer=True)` tests:
//
//   - test_in_one_fan_out_state_graph_defer_node (tests/test_pregel.py:2090,
//     sync, both use_waiting_edge variants): the deferred node runs exactly
//     once AFTER all concurrent non-deferred work, stream order, and the
//     interrupt_after / interrupt_before + update_state resume round trips.
//   - test_update_state_that_snapshots_keeps_a_deferred_node_pending
//     (tests/test_delta_channel_update_state.py:520, plain-channel variant):
//     an update_state at a pause keeps the armed deferred node in Next.
//   - test_update_state_with_the_head_checkpoint_id_keeps_a_deferred_node
//     (tests/test_delta_channel_fork.py:900): same, addressed at the head.
//
// Go shape notes: Python leaves analyzer_one/c without outgoing edges (a node
// with no writers just ends its branch); Go's staticNext requires an explicit
// outgoing edge, so such nodes are wired to types.END (same pattern as
// join_test.go's TestJoinExactlyOnceAcrossSupersteps).

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// deferFanOutGraph builds the test_pregel.py:2090 graph: rewrite_query ->
// retriever_one -> analyzer_one, rewrite_query -> retriever_two, and qa
// (deferred) fed either by two plain edges or by a waiting edge.
func deferFanOutGraph(t *testing.T, qaCalls *int, useWaitingEdge bool) *StateGraph {
	t.Helper()
	g := NewStateGraph()
	g.AddReducer("docs", sortedAddReducer)
	g.AddNode("rewrite_query", func(_ runtime.Runtime, state map[string]any) (any, error) {
		return map[string]any{"query": "query: " + state["query"].(string)}, nil
	})
	g.AddNode("analyzer_one", func(_ runtime.Runtime, state map[string]any) (any, error) {
		return map[string]any{"query": "analyzed: " + state["query"].(string)}, nil
	})
	g.AddNode("retriever_one", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"docs": []string{"doc1", "doc2"}}, nil
	})
	g.AddNode("retriever_two", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"docs": []string{"doc3", "doc4"}}, nil
	})
	g.AddNodeWithDefer("qa", func(_ runtime.Runtime, state map[string]any) (any, error) {
		*qaCalls++
		docs, _ := state["docs"].([]string)
		return map[string]any{"answer": strings.Join(docs, ",")}, nil
	})
	g.SetEntryPoint("rewrite_query")
	g.AddEdge("rewrite_query", "retriever_one")
	g.AddEdge("retriever_one", "analyzer_one")
	g.AddEdge("rewrite_query", "retriever_two")
	if useWaitingEdge {
		g.AddJoinEdge([]string{"retriever_one", "retriever_two"}, "qa")
	} else {
		g.AddEdge("retriever_one", "qa")
		g.AddEdge("retriever_two", "qa")
	}
	g.SetFinishPoint("qa")
	// Go divergence: Python leaves analyzer_one/retriever_two without
	// outgoing edges; Go requires an explicit one.
	g.AddEdge("analyzer_one", types.END)
	g.AddEdge("retriever_two", types.END)
	return g
}

var deferWantValues = map[string]any{
	"query":  "analyzed: query: what is weather in sf",
	"docs":   []string{"doc1", "doc2", "doc3", "doc4"},
	"answer": "doc1,doc2,doc3,doc4",
}

// TestDeferFanOutPlainEdges ports test_in_one_fan_out_state_graph_defer_node
// (use_waiting_edge=False): two plain edges arm qa twice; qa runs ONCE, after
// both retrievers AND after the downstream analyzer — the deferred flush
// waits for all other work ("defer until the run is about to end").
func TestDeferFanOutPlainEdges(t *testing.T) {
	var qaCalls int
	cg, err := deferFanOutGraph(t, &qaCalls, false).Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	res, err := cg.Invoke(t.Context(), map[string]any{"query": "what is weather in sf"})
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if !reflect.DeepEqual(res.Values, deferWantValues) {
		t.Fatalf("Values = %v, want %v", res.Values, deferWantValues)
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls = %d, want 1 (arms coalesce; runs after all work)", qaCalls)
	}

	// Stream order matches Python's supersteps: qa is the last superstep.
	var updates []any
	for c, err := range cg.Stream(t.Context(), map[string]any{"query": "what is weather in sf"},
		StreamOptions{Modes: []StreamMode{StreamUpdates}}) {
		if err != nil {
			t.Fatalf("Stream() error = %v", err)
		}
		updates = append(updates, c.Payload)
	}
	wantUpdates := []any{
		map[string]any{"rewrite_query": map[string]any{"query": "query: what is weather in sf"}},
		map[string]any{"retriever_one": map[string]any{"docs": []string{"doc1", "doc2"}}},
		map[string]any{"retriever_two": map[string]any{"docs": []string{"doc3", "doc4"}}},
		map[string]any{"analyzer_one": map[string]any{"query": "analyzed: query: what is weather in sf"}},
		map[string]any{"qa": map[string]any{"answer": "doc1,doc2,doc3,doc4"}},
	}
	if !reflect.DeepEqual(updates, wantUpdates) {
		t.Fatalf("updates = %v, want %v", updates, wantUpdates)
	}
}

// TestDeferFanOutWaitingEdge ports the use_waiting_edge=True variant: the
// deferred child sits behind an AddJoinEdge barrier; the filled barrier arms
// it (Python's NamedBarrierValueAfterFinish), and qa still runs exactly once,
// after analyzer_one (the last regular node).
func TestDeferFanOutWaitingEdge(t *testing.T) {
	var qaCalls int
	cg, err := deferFanOutGraph(t, &qaCalls, true).Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	res, err := cg.Invoke(t.Context(), map[string]any{"query": "what is weather in sf"})
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if res.Values["answer"] != "doc1,doc2,doc3,doc4" {
		t.Fatalf("answer = %v, want doc1,doc2,doc3,doc4", res.Values["answer"])
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls = %d, want 1", qaCalls)
	}
}

// TestDeferInterruptAfterResume ports the interrupt_after=["analyzer_one"]
// variant (test_pregel.py:2305-2321): the pause lands before the deferred
// flush; the resume dispatches qa from the pause checkpoint's Next and qa
// runs exactly once.
func TestDeferInterruptAfterResume(t *testing.T) {
	var qaCalls int
	g := deferFanOutGraph(t, &qaCalls, false)
	cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()), WithInterruptAfter("analyzer_one"))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	ctx := t.Context()
	paused, err := cg.InvokeWithOptions(ctx, map[string]any{"query": "what is weather in sf"}, Options{ThreadID: "1"})
	if err != nil {
		t.Fatalf("run1 error = %v", err)
	}
	if len(paused.Interrupts) != 1 {
		t.Fatalf("run1 Interrupts = %v, want 1", paused.Interrupts)
	}
	if qaCalls != 0 {
		t.Fatalf("qaCalls after pause = %d, want 0", qaCalls)
	}
	done, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "1"})
	if err != nil {
		t.Fatalf("resume error = %v", err)
	}
	if done.Values["answer"] != "doc1,doc2,doc3,doc4" {
		t.Fatalf("resume answer = %v", done.Values["answer"])
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls after resume = %d, want 1", qaCalls)
	}
}

// TestDeferInterruptBeforeAndUpdateState ports the interrupt_before=["qa"]
// variant (test_pregel.py:2323-2382): the run pauses before the deferred
// dispatch; update_state at the paused position keeps qa in Next (the update
// checkpoint plans the flush), and the resume runs qa against the updated
// state.
func TestDeferInterruptBeforeAndUpdateState(t *testing.T) {
	var qaCalls int
	g := deferFanOutGraph(t, &qaCalls, false)
	cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()), WithInterruptBefore("qa"))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	ctx := t.Context()
	paused, err := cg.InvokeWithOptions(ctx, map[string]any{"query": "what is weather in sf"}, Options{ThreadID: "2"})
	if err != nil {
		t.Fatalf("run1 error = %v", err)
	}
	if len(paused.Interrupts) != 1 {
		t.Fatalf("run1 Interrupts = %v, want 1", paused.Interrupts)
	}
	if qaCalls != 0 {
		t.Fatalf("qaCalls after pause = %d, want 0", qaCalls)
	}

	// Python calls update_state without as_node (it infers the paused-before
	// node qa); Go requires the node explicitly when the graph has several.
	cfg, err := cg.UpdateState(ctx, checkpoint.Config{ThreadID: "2"}, map[string]any{"docs": []string{"doc5"}}, "qa")
	if err != nil {
		t.Fatalf("UpdateState() error = %v", err)
	}
	snap, err := cg.GetState(ctx, checkpoint.Config{ThreadID: "2"})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	if !slices.Equal(snap.Next, []string{"qa"}) {
		t.Fatalf("GetState Next = %v, want [qa] (deferred node stays pending)", snap.Next)
	}
	_ = cfg

	done, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "2"})
	if err != nil {
		t.Fatalf("resume error = %v", err)
	}
	if got, want := done.Values["answer"], "doc1,doc2,doc3,doc4,doc5"; got != want {
		t.Fatalf("resume answer = %v, want %v", got, want)
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls after resume = %d, want 1", qaCalls)
	}
	final, err := cg.GetState(ctx, checkpoint.Config{ThreadID: "2"})
	if err != nil {
		t.Fatalf("final GetState() error = %v", err)
	}
	if len(final.Next) != 0 {
		t.Fatalf("final Next = %v, want empty", final.Next)
	}
}

// TestDeferUpdateStateKeepsDeferredPending ports
// test_update_state_that_snapshots_keeps_a_deferred_node_pending
// (test_delta_channel_update_state.py:520, plain channels): pausing after a
// (the deferred b is armed but unfinished — no quiet point was reached), then
// updating state as the OTHER successor c, fires the finish broadcast inside
// the update's apply path and plans b in Next; the following nil-input run
// executes b last.
func TestDeferUpdateStateKeepsDeferredPending(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	g := NewStateGraph()
	g.AddReducer("messages", channels.AppendSliceReducer)
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"messages": []string{"a"}}, nil
	})
	g.AddNodeWithDefer("b", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"messages": []string{"b"}}, nil
	})
	g.AddNode("c", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return nil, nil
	})
	g.AddEdge(types.START, "a")
	g.AddEdge("a", "b")
	g.AddEdge("a", "c")
	g.SetFinishPoint("c")
	// Go divergence: Python leaves b without outgoing edges; Go requires an
	// explicit one.
	g.AddEdge("b", types.END)
	cg, err := g.Compile(WithCheckpointer(saver), WithInterruptAfter("a"))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	ctx := t.Context()
	paused, err := cg.InvokeWithOptions(ctx, map[string]any{"messages": []string{"s"}}, Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("run1 error = %v", err)
	}
	if len(paused.Interrupts) != 1 {
		t.Fatalf("run1 Interrupts = %v, want 1", paused.Interrupts)
	}

	// The arm is held UNFINISHED channel state in the pause checkpoint
	// (Python's (value, finished=False) branch-channel checkpoint).
	tup, err := saver.GetTuple(ctx, checkpoint.Config{ThreadID: "t"})
	if err != nil || tup == nil {
		t.Fatalf("GetTuple() = %v, %v", tup, err)
	}
	armState, ok := tup.Checkpoint.ChannelValues["branch:to:b"].(map[string]any)
	if !ok {
		t.Fatalf("checkpoint branch:to:b = %T, want the arm state map", tup.Checkpoint.ChannelValues["branch:to:b"])
	}
	if armState["finished"] != false {
		t.Fatalf("arm finished = %v, want false (held, not yet dispatched)", armState["finished"])
	}

	if _, err := cg.UpdateState(ctx, checkpoint.Config{ThreadID: "t"}, map[string]any{"messages": []string{"u"}}, "c"); err != nil {
		t.Fatalf("UpdateState() error = %v", err)
	}
	final, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("final run error = %v", err)
	}
	if !slices.Equal(final.Values["messages"].([]string), []string{"s", "a", "u", "b"}) {
		t.Fatalf("messages = %v, want [s a u b]", final.Values["messages"])
	}
	snap, err := cg.GetState(ctx, checkpoint.Config{ThreadID: "t"})
	if err != nil {
		t.Fatalf("final GetState() error = %v", err)
	}
	if len(snap.Next) != 0 {
		t.Fatalf("final Next = %v, want empty", snap.Next)
	}
}

// TestDeferCommandGoto pins Command.Goto into a deferred node (Python:
// map_command writes branch:to:<node>, _io.py:68-69): b arms at a's commit
// and runs at the quiet point, once.
func TestDeferCommandGoto(t *testing.T) {
	var aCalls, bCalls int
	var order []string
	var mu sync.Mutex
	record := func(name string) { mu.Lock(); order = append(order, name); mu.Unlock() }
	g := NewStateGraph()
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		aCalls++
		record("a")
		return &types.Command{Goto: To("b")}, nil
	})
	g.AddNodeWithDefer("b", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		bCalls++
		record("b")
		return nil, nil
	})
	g.AddEdge(types.START, "a")
	g.AddEdge("b", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	if _, err := cg.Invoke(t.Context(), nil); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if aCalls != 1 || bCalls != 1 {
		t.Fatalf("a=%d b=%d, want 1/1", aCalls, bCalls)
	}
	if !slices.Equal(order, []string{"a", "b"}) {
		t.Fatalf("order = %v, want [a b] (b runs at the quiet point, not during a's superstep)", order)
	}
}

// TestDeferWaitsForConcurrentTasks is the narrowest form of the Python
// fan-out pin: two plain edges from two CONCURRENT parents arm the same
// deferred child; the child runs exactly once, after both.
func TestDeferWaitsForConcurrentTasks(t *testing.T) {
	var qaCalls int
	var mu sync.Mutex
	var answers []string
	g := NewStateGraph()
	g.AddReducer("docs", sortedAddReducer)
	g.AddNode("entry", joinNoop)
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"docs": []string{"doc1"}}, nil
	})
	g.AddNode("b", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"docs": []string{"doc2"}}, nil
	})
	g.AddNodeWithDefer("qa", func(_ runtime.Runtime, state map[string]any) (any, error) {
		mu.Lock()
		qaCalls++
		docs, _ := state["docs"].([]string)
		answers = append(answers, strings.Join(docs, ","))
		mu.Unlock()
		return nil, nil
	})
	g.AddEdge(types.START, "entry")
	g.AddEdge("entry", "a")
	g.AddEdge("entry", "b")
	g.AddEdge("a", "qa")
	g.AddEdge("b", "qa")
	g.SetFinishPoint("qa")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	res, err := cg.Invoke(t.Context(), nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls = %d, want 1 (two arms coalesce)", qaCalls)
	}
	if !slices.Equal(answers, []string{"doc1,doc2"}) {
		t.Fatalf("answers = %v, want [doc1,doc2] (saw both parents' writes)", answers)
	}
	if res.Values["qa_ran"] == nil && len(res.Values) == 0 {
		t.Fatalf("Values empty: %v", res.Values)
	}
}

// TestDeferSendBypasses pins that a types.Send to a deferred node bypasses
// the deferral (Python parity: push tasks do not consult defer,
// _algo.py:941): the Send task runs in its own superstep, and the plain-edge
// arm still flushes the node once more afterwards.
func TestDeferSendBypasses(t *testing.T) {
	var qaCalls int
	var mu sync.Mutex
	var answers []string
	g := NewStateGraph()
	g.AddReducer("docs", sortedAddReducer)
	g.AddNode("entry", joinNoop)
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"docs": []string{"doc1"}}, nil
	})
	g.AddNodeWithDefer("qa", func(_ runtime.Runtime, state map[string]any) (any, error) {
		mu.Lock()
		qaCalls++
		docs, _ := state["docs"].([]string)
		answers = append(answers, strings.Join(docs, ","))
		mu.Unlock()
		return nil, nil
	})
	g.AddEdge(types.START, "entry")
	g.AddConditionalEdges("entry", func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
		return []any{&types.Send{Node: "qa", Arg: map[string]any{"docs": []string{"sent"}}}, "a"}, nil
	})
	g.AddEdge("a", "qa")
	g.SetFinishPoint("qa")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	if _, err := cg.Invoke(t.Context(), nil); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if qaCalls != 2 {
		t.Fatalf("qaCalls = %d, want 2 (Send bypass + deferred flush)", qaCalls)
	}
	if !slices.Equal(answers, []string{"sent", "doc1"}) {
		t.Fatalf("answers = %v, want [sent doc1] (Send first, flush second)", answers)
	}
}

// TestDeferInNodeInterruptResume pins that an in-node Interrupt inside a
// deferred node pauses the run with the task re-planned in Next, and the
// resume completes it — and that a sibling's completed writes replay without
// re-running (the JoinParentInterruptResume closure, now over a deferred
// child).
func TestDeferInNodeInterruptResume(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var aCalls, bCalls int
	g := NewStateGraph()
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		aCalls++
		return map[string]any{"a_done": true}, nil
	})
	g.AddNodeWithDefer("b", func(rt runtime.Runtime, _ map[string]any) (any, error) {
		bCalls++
		Interrupt(rt, "b needs input")
		return map[string]any{"b_done": true}, nil
	})
	g.AddEdge(types.START, "a")
	g.AddEdge("a", "b")
	g.SetFinishPoint("b")
	cg, err := g.Compile(WithCheckpointer(saver))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	ctx := t.Context()
	paused, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("run1 error = %v", err)
	}
	if len(paused.Interrupts) != 1 {
		t.Fatalf("run1 Interrupts = %v, want 1", paused.Interrupts)
	}
	if aCalls != 1 || bCalls != 1 {
		t.Fatalf("after pause: a=%d b=%d, want 1/1", aCalls, bCalls)
	}
	res, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "t", Resume: "ok"})
	if err != nil {
		t.Fatalf("resume error = %v", err)
	}
	if aCalls != 1 {
		t.Fatalf("aCalls = %d after resume, want 1 (replayed)", aCalls)
	}
	if bCalls != 2 {
		t.Fatalf("bCalls = %d after resume, want 2", bCalls)
	}
	if res.Values["b_done"] != true {
		t.Fatalf("b_done = %v, want true", res.Values["b_done"])
	}
}

// TestDeferSeveralArmedRunTogether pins the flush batching: two deferred
// nodes armed by the same parent run in ONE superstep (both after all other
// work), each exactly once.
func TestDeferSeveralArmedRunTogether(t *testing.T) {
	var mu sync.Mutex
	seen := map[string]int{}
	g := NewStateGraph()
	g.AddNode("entry", joinNoop)
	g.AddNode("worker", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		mu.Lock()
		seen["worker"]++
		mu.Unlock()
		return nil, nil
	})
	g.AddNodeWithDefer("d1", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		mu.Lock()
		seen["d1"]++
		mu.Unlock()
		return nil, nil
	})
	g.AddNodeWithDefer("d2", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		mu.Lock()
		seen["d2"]++
		mu.Unlock()
		return nil, nil
	})
	g.AddEdge(types.START, "entry")
	g.AddEdge("entry", "worker")
	g.AddEdge("worker", "d1")
	g.AddEdge("worker", "d2")
	g.SetFinishPoint("d1")
	g.SetFinishPoint("d2")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	if _, err := cg.Invoke(t.Context(), nil); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if seen["worker"] != 1 || seen["d1"] != 1 || seen["d2"] != 1 {
		t.Fatalf("calls = %v, want worker/d1/d2 all 1", seen)
	}
}

// TestDeferInsideLoop pins the loop shape: the deferred node runs once per
// round, at each round's quiet point (a deferred flush does not collapse the
// loop).
func TestDeferInsideLoop(t *testing.T) {
	var workerCalls, finCalls int
	g := NewStateGraph()
	g.AddReducer("count", func(existing, update any) (any, error) {
		e, _ := existing.(int)
		u, _ := update.(int)
		return e + u, nil
	})
	g.AddNode("worker", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		workerCalls++
		return map[string]any{"count": 1}, nil
	})
	g.AddNodeWithDefer("fin", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		finCalls++
		return nil, nil
	})
	g.AddEdge(types.START, "worker")
	g.AddConditionalEdges("worker", func(_ runtime.Runtime, state map[string]any) ([]any, error) {
		if n, _ := state["count"].(int); n >= 2 {
			return To("fin"), nil
		}
		return To("worker"), nil
	})
	g.SetFinishPoint("fin")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	res, err := cg.Invoke(t.Context(), nil)
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if workerCalls != 2 {
		t.Fatalf("workerCalls = %d, want 2", workerCalls)
	}
	if finCalls != 1 {
		t.Fatalf("finCalls = %d, want 1 (single arm at the loop's quiet point)", finCalls)
	}
	if res.Values["count"].(int) != 2 {
		t.Fatalf("count = %v, want 2", res.Values["count"])
	}
}

// TestDeferNotLeaked pins that the arm channel is control plane: it never
// appears in Result.Values, node inputs, stream chunks, or GetState values,
// while still persisting in the raw checkpoint.
func TestDeferNotLeaked(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	var bCalls int
	g := NewStateGraph()
	g.AddNode("a", joinNoop)
	g.AddNodeWithDefer("b", func(_ runtime.Runtime, state map[string]any) (any, error) {
		bCalls++
		if _, leaked := state["branch:to:b"]; leaked {
			t.Error("arm key leaked into node input")
		}
		return map[string]any{"b_done": true}, nil
	})
	g.AddEdge(types.START, "a")
	g.AddEdge("a", "b")
	g.SetFinishPoint("b")
	cg, err := g.Compile(WithCheckpointer(saver))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	ctx := t.Context()
	res, err := cg.InvokeWithOptions(ctx, nil, Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	if bCalls != 1 {
		t.Fatalf("bCalls = %d, want 1", bCalls)
	}
	if _, leaked := res.Values["branch:to:b"]; leaked {
		t.Fatal("arm key leaked into Result.Values")
	}
	for c, err := range cg.Stream(ctx, nil, StreamOptions{Options: Options{ThreadID: "t"}, Modes: []StreamMode{StreamValues, StreamUpdates, StreamDebug}}) {
		if err != nil {
			t.Fatalf("Stream() error = %v", err)
		}
		data, jerr := json.Marshal(c.Payload)
		if jerr != nil {
			t.Fatalf("marshal chunk: %v", jerr)
		}
		if strings.Contains(string(data), "branch:to:") {
			t.Fatalf("arm key leaked into %s chunk: %s", c.Mode, data)
		}
	}
	snap, err := cg.GetState(ctx, checkpoint.Config{ThreadID: "t"})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	if _, leaked := snap.Values["branch:to:b"]; leaked {
		t.Fatal("arm key leaked into GetState Values")
	}
	tup, err := saver.GetTuple(ctx, checkpoint.Config{ThreadID: "t"})
	if err != nil || tup == nil {
		t.Fatalf("GetTuple() = %v, %v", tup, err)
	}
	// After b ran, the arm channel is consumed (empty) — omitted from the
	// checkpoint per the empty-omit contract.
	if _, present := tup.Checkpoint.ChannelValues["branch:to:b"]; present {
		t.Fatalf("consumed arm channel persisted: %v", tup.Checkpoint.ChannelValues["branch:to:b"])
	}
}

// TestDeferColdInstanceResume pins that a held arm round-trips through the
// checkpoint (the JSON-saver encoding of the arm state is pinned at the
// channel level in channels/last_value_after_finish_test.go): pause with the
// arm held unfinished, then resume through a freshly COMPILED instance over
// the same thread — the restored channel state must still flush qa exactly
// once.
func TestDeferColdInstanceResume(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	newGraph := func(t *testing.T, qaCalls *int) *CompiledGraph {
		t.Helper()
		cg, err := deferFanOutGraph(t, qaCalls, false).
			Compile(WithCheckpointer(saver), WithInterruptAfter("analyzer_one"))
		if err != nil {
			t.Fatalf("Compile() error = %v", err)
		}
		return cg
	}
	var qaCalls int
	cg := newGraph(t, &qaCalls)
	ctx := t.Context()
	if _, err := cg.InvokeWithOptions(ctx, map[string]any{"query": "q"}, Options{ThreadID: "t"}); err != nil {
		t.Fatalf("run1 error = %v", err)
	}
	if qaCalls != 0 {
		t.Fatalf("qaCalls after pause = %d, want 0", qaCalls)
	}
	// Resume through a freshly compiled instance over the same thread
	// (channels restored from the checkpoint's arm state).
	cg2 := newGraph(t, &qaCalls)
	done, err := cg2.InvokeWithOptions(ctx, nil, Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("resume error = %v", err)
	}
	if qaCalls != 1 {
		t.Fatalf("qaCalls after cold resume = %d, want 1", qaCalls)
	}
	if done.Values["answer"] != "doc1,doc2,doc3,doc4" {
		t.Fatalf("resume answer = %v", done.Values["answer"])
	}
}

// TestDeferExportMetadata pins the export marker (Python's draw_graph sets
// metadata["defer"]=True on deferred nodes, pregel/_draw.py:223-224).
func TestDeferExportMetadata(t *testing.T) {
	g := deferFanOutGraph(t, new(int), false)
	graph := g.GetGraph()
	found := map[string]bool{}
	for _, n := range graph.Nodes {
		if n.ID == types.START || n.ID == types.END {
			continue
		}
		deferred, _ := n.Metadata["defer"].(bool)
		found[n.ID] = deferred
	}
	if !found["qa"] {
		t.Fatalf("qa metadata missing defer=true: %v", graph.Nodes)
	}
	for _, name := range []string{"rewrite_query", "analyzer_one", "retriever_one", "retriever_two"} {
		if found[name] {
			t.Fatalf("node %q exported defer=true, want false", name)
		}
	}
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	cgraph := cg.GetGraph()
	for _, n := range cgraph.Nodes {
		if n.ID == "qa" {
			if v, ok := n.Metadata["defer"].(bool); !ok || !v {
				t.Fatalf("compiled export qa defer metadata = %v, want true", n.Metadata)
			}
		}
	}
}

// TestDeferArmChannelRegistered pins Compile's arm-channel registration
// (Python's attach_node swapping the trigger channel to LastValueAfterFinish)
// and its collision check.
func TestDeferArmChannelRegistered(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("a", joinNoop)
	g.AddNodeWithDefer("b", joinNoop)
	g.AddEdge(types.START, "a")
	g.AddEdge("a", "b")
	g.SetFinishPoint("b")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	proto, ok := cg.channelProtos["branch:to:b"]
	if !ok {
		t.Fatal("channelProtos missing branch:to:b")
	}
	if _, isFinishGated := proto.(interface{ Finish() bool }); !isFinishGated {
		t.Fatalf("branch:to:b proto = %T, want a finish-gated channel", proto)
	}
	if _, isBarrier := proto.(*channels.Barrier); isBarrier {
		t.Fatal("branch:to:b must not be a Barrier")
	}
	// A user-registered AddChannel on the arm key is a collision.
	g2 := NewStateGraph()
	g2.AddNode("a", joinNoop)
	g2.AddNodeWithDefer("b", joinNoop)
	g2.AddEdge(types.START, "a")
	g2.AddEdge("a", "b")
	g2.SetFinishPoint("b")
	g2.AddChannel("branch:to:b", channels.NewLastValue())
	if _, err := g2.Compile(); err == nil || !strings.Contains(err.Error(), "duplicate deferred-node channel") {
		t.Fatalf("Compile() error = %v, want duplicate deferred-node channel", err)
	}
	// Compile stays re-entrant (the builder's protos are not polluted).
	if _, err := g.Compile(); err != nil {
		t.Fatalf("second Compile() error = %v", err)
	}
}
