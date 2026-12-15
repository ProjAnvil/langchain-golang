package graph

// Tests for cooperative draining (#9281): a caller-supplied RunControl
// plumbed through Options/Runtime that the run loop consumes at the superstep
// boundary — after the interrupt_before resolution, so breakpoints win over
// draining (Python 10f1fabb3). A drained run finishes the current superstep
// (writes applied, loop checkpoint saved with the next task set), then stops
// with a GraphDrainedError; a later nil-input resume continues from the
// boundary.

import (
	"errors"
	"reflect"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// drainState is the total=False-style state the drain graphs run over.
type drainState = map[string]any

// drainTwoNodeGraph builds first -> second over a free-form state, recording
// which nodes ran. firstFn supplies node "first"'s body (the one requesting
// the drain); "second" returns {"second": "done"}.
func drainTwoNodeGraph(t *testing.T, firstFn func(runtime.Runtime, drainState) (any, error), opts ...CompileOption) *CompiledGraph {
	t.Helper()
	g := NewStateGraph()
	g.AddNode("first", firstFn)
	g.AddNode("second", func(runtime.Runtime, drainState) (any, error) {
		return drainState{"second": "done"}, nil
	})
	g.AddEdge(types.START, "first")
	g.AddEdge("first", "second")
	g.AddEdge("second", types.END)
	cg, err := g.Compile(opts...)
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	return cg
}

// TestRunControlDrainStopsAtSuperstepBoundary verifies the core drain
// contract: the drain-requesting superstep completes (its write is applied
// and checkpointed, next=[second]), "second" never runs, the run stops with
// a GraphDrainedError carrying the reason, and a nil-input resume continues
// from the boundary to completion (Python's
// test_run_control_request_drain_stops_future_steps +
// test_drain_with_exit_durability_persists_resume_checkpoint shape).
func TestRunControlDrainStopsAtSuperstepBoundary(t *testing.T) {
	for _, tc := range []struct {
		name       string
		durability Durability
	}{
		{"sync durability", ""},
		{"exit durability", DurabilityExit},
	} {
		t.Run(tc.name, func(t *testing.T) {
			control := runtime.NewRunControl()
			cg := drainTwoNodeGraph(t,
				func(runtime.Runtime, drainState) (any, error) {
					control.RequestDrain("sigterm")
					return drainState{"first": "done"}, nil
				},
				WithCheckpointer(checkpoint.NewMemorySaver()),
			)

			opts := Options{ThreadID: "drain-boundary", Control: control}
			if tc.durability != "" {
				opts = opts.WithRunDurability(tc.durability)
			}
			res, err := cg.InvokeWithOptions(t.Context(), drainState{}, opts)
			drained, ok := errors.AsType[*types.GraphDrainedError](err)
			if !ok {
				t.Fatalf("InvokeWithOptions() error = %v, want a *types.GraphDrainedError", err)
			}
			if drained.Reason != "sigterm" {
				t.Errorf("drain reason = %q, want %q", drained.Reason, "sigterm")
			}
			snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: "drain-boundary"})
			if err != nil {
				t.Fatalf("GetState() error = %v", err)
			}
			if !reflect.DeepEqual(snap.Next, []string{"second"}) {
				t.Fatalf("checkpoint next = %v, want [second] (saved at the drain boundary)", snap.Next)
			}
			if got := snap.Values["first"]; got != "done" {
				t.Errorf("checkpoint values = %v, want the drained run's write persisted", snap.Values)
			}

			// Resume with a fresh control continues from the boundary.
			res, err = cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "drain-boundary"})
			if err != nil {
				t.Fatalf("resume InvokeWithOptions() error = %v", err)
			}
			want := drainState{"first": "done", "second": "done"}
			if !reflect.DeepEqual(res.Values, want) {
				t.Fatalf("resumed state = %v, want %v", res.Values, want)
			}
		})
	}
}

// TestRunControlDrainViaRuntime verifies the Runtime plumbing: a node
// requests the drain through the run-scoped rt.Control (#9281 wires
// Runtime.Control to the run loop's control), with the default "shutdown"
// reason.
func TestRunControlDrainViaRuntime(t *testing.T) {
	var nodeControl *runtime.RunControl
	cg := drainTwoNodeGraph(t,
		func(rt runtime.Runtime, _ drainState) (any, error) {
			nodeControl = rt.Control
			rt.Control.RequestDrain("") // empty reason normalizes to "shutdown"
			return drainState{"first": "done"}, nil
		},
		WithCheckpointer(checkpoint.NewMemorySaver()),
	)

	_, err := cg.InvokeWithOptions(t.Context(), drainState{}, Options{ThreadID: "drain-runtime"})
	drained, ok := errors.AsType[*types.GraphDrainedError](err)
	if !ok {
		t.Fatalf("InvokeWithOptions() error = %v, want a *types.GraphDrainedError", err)
	}
	if drained.Reason != "shutdown" {
		t.Errorf("drain reason = %q, want the default %q", drained.Reason, "shutdown")
	}
	if nodeControl == nil || !nodeControl.DrainRequested() {
		t.Error("rt.Control is nil or not drained, want the run-scoped control the loop consumed")
	}
}

// TestRunControlDrainInTerminalStepFinishesNormally verifies that a drain
// requested during the LAST superstep never trips: with no next task the run
// completes normally (Python's tick checks "no tasks" before the drain).
func TestRunControlDrainInTerminalStepFinishesNormally(t *testing.T) {
	control := runtime.NewRunControl()
	g := NewStateGraph()
	g.AddNode("only", func(runtime.Runtime, drainState) (any, error) {
		control.RequestDrain("shutdown")
		return drainState{"value": "done"}, nil
	})
	g.AddEdge(types.START, "only")
	g.AddEdge("only", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	res, err := cg.InvokeWithOptions(t.Context(), drainState{}, Options{Control: control})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v, want a normal completion", err)
	}
	if !reflect.DeepEqual(res.Values, drainState{"value": "done"}) {
		t.Fatalf("state = %v, want {value: done}", res.Values)
	}
	if !control.DrainRequested() {
		t.Error("control.DrainRequested() = false, want true")
	}
}

// TestRunControlDrainBeforeInterruptBeforeStopsAtBreakpoint verifies the
// precedence rule of 10f1fabb3: when a drain is requested during the step
// right before an interrupt_before breakpoint, the run stops AT the
// breakpoint (an interrupt pause, resumable) rather than draining — a resume
// passes the next step's breakpoints, so draining in front of one would skip
// it. The resume then runs the breakpointed node to completion.
func TestRunControlDrainBeforeInterruptBeforeStopsAtBreakpoint(t *testing.T) {
	var secondRuns []string
	control := runtime.NewRunControl()
	cg := drainTwoNodeGraph(t,
		func(rt runtime.Runtime, _ drainState) (any, error) {
			rt.Control.RequestDrain("rollout")
			return drainState{"first": "done"}, nil
		},
		WithCheckpointer(checkpoint.NewMemorySaver()),
		WithInterruptBefore("second"),
	)

	res, err := cg.InvokeWithOptions(t.Context(), drainState{}, Options{ThreadID: "drain-breakpoint", Control: control})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v, want the breakpoint pause, not a drain error", err)
	}
	if len(res.Interrupts) == 0 {
		t.Fatalf("interrupts = %v, want the interrupt_before pause to win over the drain", res.Interrupts)
	}
	if len(secondRuns) != 0 {
		t.Fatalf("second ran %v, want it paused at the breakpoint", secondRuns)
	}

	snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: "drain-breakpoint"})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	if !slices.Equal(snap.Next, []string{"second"}) {
		t.Fatalf("checkpoint next = %v, want [second] (paused at the breakpoint)", snap.Next)
	}

	// A resume (fresh control) runs the breakpointed node and completes.
	res, err = cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "drain-breakpoint"})
	if err != nil {
		t.Fatalf("resume InvokeWithOptions() error = %v", err)
	}
	want := drainState{"first": "done", "second": "done"}
	if !reflect.DeepEqual(res.Values, want) {
		t.Fatalf("resumed state = %v, want %v", res.Values, want)
	}
}

// TestRunControlDrainFromSubgraph ports Python's
// test_subgraph_drain_never_reruns_a_step matrix (#10088, fe46975ac) to the
// graph shape of the former drain-from-subgraph test
// (test_drain_from_subgraph_can_resume_parent): a drain requested inside an
// AddSubgraph child stops the run AT A BOUNDARY, and the thread resumes to
// completion with every node run exactly once. The matrix axis is whether the
// child saves as it goes:
//
//   - durability=async: the child inherits the checkpointing parent's saver
//     (Go compiles subgraph children without their own checkpointer, the
//     Python `checkpointer=None` inheritance) and durability, so it drains
//     at its OWN boundary: child_first ran, the drain bubbles (Python's
//     GraphDrained), and the resume continues inside the child
//     (child_second) before the parent continues. Under the pre-#10088 code
//     the boundary check had no nested guard, so this case is unchanged.
//
//   - durability=exit: the child does not save as it goes, so #10088 stops
//     it from draining at its own boundary — it RUNS TO COMPLETION
//     (child_first and child_second both ran before the drain) and the
//     PARENT drains at the parent's own boundary (parent_second never ran).
//     A resume would otherwise rerun the parent's unfinished node and repeat
//     the child's finished steps. This is the row that changes under
//     #10088: the pre-fix code (no nested guard) stopped the child at
//     child_first.
//
// Python's third matrix row (`checkpointer=False`) has no Go equivalent:
// a subgraph child always inherits the checkpointing parent's saver (see
// AddSubgraph), so the uncheckpointed-child form of the guard is covered by
// TestRunControlDrainUncheckpointedChildFinishes below.
func TestRunControlDrainFromSubgraph(t *testing.T) {
	for _, tc := range []struct {
		name           string
		durability     Durability
		ranBeforeDrain []string // child nodes that ran before the drain surfaced
	}{
		{"durability=async", DurabilityAsync, []string{"child_first"}},
		{"durability=exit", DurabilityExit, []string{"child_first", "child_second"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			control := runtime.NewRunControl()
			var childRan, parentSecondRan []string

			child := NewStateGraph()
			child.AddNode("child_first", func(rt runtime.Runtime, _ drainState) (any, error) {
				childRan = append(childRan, "child_first")
				control.RequestDrain("sigterm")
				return drainState{"child_first": "done"}, nil
			})
			child.AddNode("child_second", func(runtime.Runtime, drainState) (any, error) {
				childRan = append(childRan, "child_second")
				return drainState{"child_second": "done"}, nil
			})
			child.AddEdge(types.START, "child_first")
			child.AddEdge("child_first", "child_second")
			child.AddEdge("child_second", types.END)
			compiledChild, err := child.Compile()
			if err != nil {
				t.Fatalf("child Compile() error = %v", err)
			}

			parent := NewStateGraph()
			parent.AddSubgraph("child", compiledChild)
			parent.AddNode("parent_second", func(runtime.Runtime, drainState) (any, error) {
				parentSecondRan = append(parentSecondRan, "yes")
				return drainState{"parent_second": "done"}, nil
			})
			parent.AddEdge(types.START, "child")
			parent.AddEdge("child", "parent_second")
			parent.AddEdge("parent_second", types.END)
			cg, err := parent.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
			if err != nil {
				t.Fatalf("Compile() error = %v", err)
			}

			opts := Options{ThreadID: "drain-subgraph-" + tc.name, Control: control}.WithRunDurability(tc.durability)
			_, err = cg.InvokeWithOptions(t.Context(), drainState{}, opts)
			drained, ok := errors.AsType[*types.GraphDrainedError](err)
			if !ok {
				t.Fatalf("InvokeWithOptions() error = %v, want the child's *types.GraphDrainedError to surface", err)
			}
			if drained.Reason != "sigterm" {
				t.Errorf("drain reason = %q, want %q", drained.Reason, "sigterm")
			}
			if !slices.Equal(childRan, tc.ranBeforeDrain) {
				t.Fatalf("child ran %v, want %v before the drain", childRan, tc.ranBeforeDrain)
			}
			if len(parentSecondRan) != 0 {
				t.Errorf("parent_second ran before the drain, want it pending at the parent's boundary")
			}

			res, err := cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "drain-subgraph-" + tc.name}.WithRunDurability(tc.durability))
			if err != nil {
				t.Fatalf("resume InvokeWithOptions() error = %v", err)
			}
			want := drainState{"child_first": "done", "child_second": "done", "parent_second": "done"}
			if !reflect.DeepEqual(res.Values, want) {
				t.Fatalf("resumed state = %v, want %v", res.Values, want)
			}
			// Both rows end with every child node run exactly once across the
			// whole flow — for the exit row that is the #10088 contract: the
			// child finished before the drain, and the resume (which
			// continues at the parent's boundary) must not rerun ANY of its
			// steps; for the async row the resume continues inside the child
			// from its own namespace's checkpoint (child_second only).
			if !slices.Equal(childRan, []string{"child_first", "child_second"}) {
				t.Errorf("child ran %v across the whole flow, want each node exactly once (never rerun)", childRan)
			}
			if len(parentSecondRan) != 1 {
				t.Errorf("parent_second ran %d times, want 1", len(parentSecondRan))
			}
		})
	}
}

// TestSubgraphDrainNeverRerunsAnEarlierSubgraph ports Python's
// test_drain_never_reruns_an_earlier_subgraph_in_the_same_node (#10088): a
// node calls subgraph x, then subgraph y. A drain during y must not make the
// resume run x again — under exit durability x saved nothing, so #10088 lets
// y finish before the parent drains at its own boundary. (Python also pins
// durability=async for the same graph: y inherits the parent's saver there,
// drains at its own boundary, and the resume continues inside y — each node
// still exactly once, which the TestRunControlDrainFromSubgraph async case
// covers for a single child.)
func TestSubgraphDrainNeverRerunsAnEarlierSubgraph(t *testing.T) {
	for _, durability := range []Durability{DurabilitySync, DurabilityAsync, DurabilityExit} {
		t.Run(string(durability), func(t *testing.T) {
			control := runtime.NewRunControl()
			runs := map[string]int{}
			runOnce := func(name string) {
				runs[name]++
			}

			subgraph := func(prefix string) *CompiledGraph {
				b := NewStateGraph()
				b.AddNode(prefix+"1", func(runtime.Runtime, drainState) (any, error) {
					runOnce(prefix + "1")
					if prefix == "y" {
						control.RequestDrain("sigterm")
					}
					return drainState{prefix + "1": "done"}, nil
				})
				b.AddNode(prefix+"2", func(runtime.Runtime, drainState) (any, error) {
					runOnce(prefix + "2")
					return drainState{prefix + "2": "done"}, nil
				})
				b.AddEdge(types.START, prefix+"1")
				b.AddEdge(prefix+"1", prefix+"2")
				b.AddEdge(prefix+"2", types.END)
				cg, err := b.Compile()
				if err != nil {
					t.Fatalf("subgraph %s Compile() error = %v", prefix, err)
				}
				return cg
			}
			x, y := subgraph("x"), subgraph("y")

			b := NewStateGraph()
			b.AddNode("both", func(_ runtime.Runtime, state drainState) (any, error) {
				// x runs to completion, then y runs: the parent's resume
				// reruns "both" if the superstep never committed, which must
				// not rerun x's steps.
				if _, err := x.InvokeWithOptions(t.Context(), drainState{}, Options{}); err != nil {
					return nil, err
				}
				res, err := y.InvokeWithOptions(t.Context(), drainState{}, Options{})
				if err != nil {
					return nil, err
				}
				return res.Values, nil
			})
			b.AddNode("after", func(runtime.Runtime, drainState) (any, error) {
				return drainState{"after": "done"}, nil
			})
			b.AddEdge(types.START, "both")
			b.AddEdge("both", "after")
			b.AddEdge("after", types.END)
			cg, err := b.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
			if err != nil {
				t.Fatalf("Compile() error = %v", err)
			}

			thread := "drain-two-subgraphs-" + string(durability)
			opts := Options{ThreadID: thread, Control: control}.WithRunDurability(durability)
			if _, err := cg.InvokeWithOptions(t.Context(), drainState{}, opts); err != nil {
				if _, ok := errors.AsType[*types.GraphDrainedError](err); !ok {
					t.Fatalf("InvokeWithOptions() error = %v, want a *types.GraphDrainedError", err)
				}
			}

			// y must have finished (y1 and y2 ran) before the parent drained,
			// and x ran exactly once. Under the pre-#10088 code y drained at
			// its own boundary; the resume reran "both" and x with it.
			for _, name := range []string{"x1", "x2", "y1", "y2"} {
				if runs[name] != 1 {
					t.Fatalf("%s ran %d times before the resume, want exactly 1 (runs = %v)", name, runs[name], runs)
				}
			}

			if _, err := cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: thread}.WithRunDurability(durability)); err != nil {
				t.Fatalf("resume InvokeWithOptions() error = %v", err)
			}
			for _, name := range []string{"x1", "x2", "y1", "y2"} {
				if runs[name] != 1 {
					t.Fatalf("%s ran %d times after the resume, want exactly 1 — the resume must never rerun a subgraph step (runs = %v)", name, runs[name], runs)
				}
			}
		})
	}
}

// TestRunControlDrainUncheckpointedChildFinishes covers the checkpointer-nil
// clause of the #10088 nested drain guard: a nested run with NO checkpointer
// (a node invokes a graph with the enclosing run's context — Python's
// contextvar config propagation — while nothing checkpoints) must not stop at
// its own drain boundary. It runs to completion and the parent drains at the
// parent's own boundary, so a resume-style rerun of the parent's node would
// not repeat the child's finished steps. Python's matrix row
// (`checkpointer=False`) has no Go compile-time equivalent — AddSubgraph
// children always inherit the checkpointing parent's saver — so this is the
// only shape where the clause is reachable.
func TestRunControlDrainUncheckpointedChildFinishes(t *testing.T) {
	control := runtime.NewRunControl()
	var childRan []string
	var parentSecondRan int
	var childValues drainState

	child := NewStateGraph()
	child.AddNode("child_first", func(runtime.Runtime, drainState) (any, error) {
		childRan = append(childRan, "child_first")
		control.RequestDrain("sigterm")
		return drainState{"child_first": "done"}, nil
	})
	child.AddNode("child_second", func(runtime.Runtime, drainState) (any, error) {
		childRan = append(childRan, "child_second")
		return drainState{"child_second": "done"}, nil
	})
	child.AddEdge(types.START, "child_first")
	child.AddEdge("child_first", "child_second")
	child.AddEdge("child_second", types.END)
	compiledChild, err := child.Compile()
	if err != nil {
		t.Fatalf("child Compile() error = %v", err)
	}

	parent := NewStateGraph()
	parent.AddNode("wrapper", func(rt runtime.Runtime, _ drainState) (any, error) {
		// Invoke the child with the enclosing run's context: Python's
		// contextvar propagation makes this a nested run.
		res, err := compiledChild.InvokeWithOptions(rt, drainState{}, Options{})
		if err != nil {
			return nil, err
		}
		childValues = res.Values
		return res.Values, nil
	})
	parent.AddNode("parent_second", func(runtime.Runtime, drainState) (any, error) {
		parentSecondRan++
		return drainState{"parent_second": "done"}, nil
	})
	parent.AddEdge(types.START, "wrapper")
	parent.AddEdge("wrapper", "parent_second")
	parent.AddEdge("parent_second", types.END)
	cg, err := parent.Compile() // no checkpointer: the child run has none either
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	if _, err := cg.InvokeWithOptions(t.Context(), drainState{}, Options{Control: control}); err != nil {
		if _, ok := errors.AsType[*types.GraphDrainedError](err); !ok {
			t.Fatalf("InvokeWithOptions() error = %v, want the parent's *types.GraphDrainedError", err)
		}
	}
	if !slices.Equal(childRan, []string{"child_first", "child_second"}) {
		t.Fatalf("child ran %v, want it to finish (child_first AND child_second) before the parent drains", childRan)
	}
	if parentSecondRan != 0 {
		t.Errorf("parent_second ran %d times, want it pending at the parent's own boundary", parentSecondRan)
	}
	if !reflect.DeepEqual(childValues, drainState{"child_first": "done", "child_second": "done"}) {
		t.Errorf("child run values = %v, want the finished child's state (it must not pause)", childValues)
	}
}

// TestBreakpointBesideDrainStopsAtBreakpoint ports Python's
// test_breakpoint_beside_drain_stops_at_breakpoint (#10088, sync): two
// subgraphs run in parallel in one parent superstep — `gated` stops at its
// interrupt_before breakpoint while `drainer` drains. The step must end as an
// INTERRUPT: a drained run is resumed with no input, which would continue
// past the breakpoint (the Agent Server resumes drained runs automatically),
// so a drain must never preempt a breakpoint in the same superstep. The
// drained child task continues from its own checkpoint when the run is
// resumed, and no node runs twice.
func TestBreakpointBesideDrainStopsAtBreakpoint(t *testing.T) {
	var mu sync.Mutex
	var runs []string
	record := func(name string) {
		mu.Lock()
		defer mu.Unlock()
		runs = append(runs, name)
	}
	// started gates the drain: `drainer` requests it only once `gated`'s g1
	// has started, so `gated` reaches its breakpoint rather than draining
	// before it (Python's threading.Event).
	started := make(chan struct{})
	control := runtime.NewRunControl()

	node := func(name string, drain bool) func(runtime.Runtime, drainState) (any, error) {
		return func(_ runtime.Runtime, _ drainState) (any, error) {
			record(name)
			if name == "g1" {
				close(started)
			}
			if drain {
				select {
				case <-started:
				case <-time.After(5 * time.Second):
					return nil, errors.New("test timed out waiting for g1 to start")
				}
				control.RequestDrain("sigterm")
			}
			return drainState{name: "done"}, nil
		}
	}

	gated := NewStateGraph()
	gated.AddNode("g1", node("g1", false))
	gated.AddNode("g2", node("g2", false))
	gated.AddEdge(types.START, "g1")
	gated.AddEdge("g1", "g2")
	gated.AddEdge("g2", types.END)
	compiledGated, err := gated.Compile(WithInterruptBefore("g2"))
	if err != nil {
		t.Fatalf("gated Compile() error = %v", err)
	}

	drainer := NewStateGraph()
	drainer.AddNode("d1", node("d1", true))
	drainer.AddNode("d2", node("d2", false))
	drainer.AddEdge(types.START, "d1")
	drainer.AddEdge("d1", "d2")
	drainer.AddEdge("d2", types.END)
	compiledDrainer, err := drainer.Compile()
	if err != nil {
		t.Fatalf("drainer Compile() error = %v", err)
	}

	parent := NewStateGraph()
	parent.AddSubgraph("gated", compiledGated)
	parent.AddSubgraph("drainer", compiledDrainer)
	// Python fans both subgraphs out of START (add_edge(START, ...) twice);
	// the Go builder takes one entry, so the parallel superstep is expressed
	// as a conditional entry router returning both targets (Python parity:
	// both tasks plan into the same superstep).
	parent.SetConditionalEntryPoint(func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
		return To("gated", "drainer"), nil
	})
	parent.AddEdge("gated", types.END)
	parent.AddEdge("drainer", types.END)
	cg, err := parent.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	thread := "breakpoint-beside-drain"
	if _, err := cg.InvokeWithOptions(t.Context(), drainState{}, Options{ThreadID: thread, Control: control}); err != nil {
		t.Fatalf("InvokeWithOptions() error = %v, want the breakpoint pause, not the drain error", err)
	}
	snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: thread})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	slices.Sort(snap.Next)
	if !slices.Equal(snap.Next, []string{"drainer", "gated"}) {
		t.Fatalf("checkpoint next = %v, want both subgraph tasks pending", snap.Next)
	}
	// Task goroutines interleave: compare as a set (Python's sorted(runs)).
	firstPass := slices.Clone(runs)
	slices.Sort(firstPass)
	if !slices.Equal(firstPass, []string{"d1", "g1"}) {
		t.Fatalf("runs = %v, want exactly d1 and g1", runs)
	}

	if _, err := cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: thread}); err != nil {
		t.Fatalf("resume InvokeWithOptions() error = %v", err)
	}
	slices.Sort(runs)
	if !slices.Equal(runs, []string{"d1", "d2", "g1", "g2"}) {
		t.Fatalf("runs after resume = %v, want each node exactly once", runs)
	}
}
