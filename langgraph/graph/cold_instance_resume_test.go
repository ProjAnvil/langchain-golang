package graph

// Cold-instance resume tests (issue #3): resuming a paused thread from a
// FRESH CompiledGraph instance (same saver, same thread) must bind on the
// first call — Python's durable-resume contract, delivered through the
// run-level NULL-task RESUME write (nullResumeSlot, mirroring
// get_null_resume) rather than per-task queue matching.

import (
	"context"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// pauseResumeGraph builds start → interrupting-node → END over the given
// saver. A fresh Compile of the same builder stands in for a fresh process.
func pauseResumeGraph(t *testing.T, saver checkpoint.Saver) *CompiledGraph {
	t.Helper()
	g := NewStateGraph()
	g.AddNode("start", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return nil, nil
	})
	g.AddNode("approval", func(ctx runtime.Runtime, _ map[string]any) (any, error) {
		v := Interrupt(ctx, "approve?")
		return map[string]any{"answer": v}, nil
	})
	g.AddEdge(types.START, "start")
	g.AddEdge("start", "approval")
	g.AddEdge("approval", types.END)
	cg, err := g.Compile(WithCheckpointer(saver))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	return cg
}

// TestColdInstanceResumeBindsFirstTry: a root-level in-node interrupt
// resumed from a second CompiledGraph instance (same saver + thread) binds
// on the first resume.
func TestColdInstanceResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()

	a := pauseResumeGraph(t, saver)
	first, err := a.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"})
	if err != nil {
		t.Fatalf("first Invoke() error = %v", err)
	}
	if len(first.Interrupts) != 1 || first.Interrupts[0].Value != "approve?" {
		t.Fatalf("expected one interrupt (approve?), got %+v", first.Interrupts)
	}

	b := pauseResumeGraph(t, saver)
	second, err := b.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("cold resume error = %v", err)
	}
	if len(second.Interrupts) != 0 {
		t.Fatalf("cold resume re-raised the pause: %+v", second.Interrupts)
	}
	if second.Values["answer"] != "y" {
		t.Fatalf("cold resume value = %v, want y", second.Values["answer"])
	}
}

// TestColdInstanceSubgraphResumeBindsFirstTry: the same contract with the
// interrupt inside a child graph embedded via AddSubgraph (the shape agent
// runtimes embed their agents in a host graph).
func TestColdInstanceSubgraphResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	build := func() *CompiledGraph {
		child := NewStateGraph()
		child.AddNode("inner", func(ctx runtime.Runtime, _ map[string]any) (any, error) {
			v := Interrupt(ctx, "approve?")
			return map[string]any{"answer": v}, nil
		})
		child.AddEdge(types.START, "inner")
		child.AddEdge("inner", types.END)
		childCG, err := child.Compile()
		if err != nil {
			t.Fatalf("Compile child: %v", err)
		}
		g := NewStateGraph()
		g.AddNode("start", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return nil, nil
		})
		g.AddSubgraph("agent", childCG)
		g.AddEdge(types.START, "start")
		g.AddEdge("start", "agent")
		g.AddEdge("agent", types.END)
		cg, err := g.Compile(WithCheckpointer(saver))
		if err != nil {
			t.Fatalf("Compile() error = %v", err)
		}
		return cg
	}

	a := build()
	first, err := a.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"})
	if err != nil {
		t.Fatalf("first Invoke() error = %v", err)
	}
	if len(first.Interrupts) != 1 || first.Interrupts[0].Value != "approve?" {
		t.Fatalf("expected one interrupt (approve?), got %+v", first.Interrupts)
	}

	b := build()
	second, err := b.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("cold resume error = %v", err)
	}
	if len(second.Interrupts) != 0 {
		t.Fatalf("cold resume re-raised the pause: %+v", second.Interrupts)
	}
	if second.Values["answer"] != "y" {
		t.Fatalf("cold resume value = %v, want y", second.Values["answer"])
	}
}

// TestScalarResumePersistsNullResumeWrite locks the persisted half of the
// Python mechanism: an unscoped scalar resume records a ReservedResume write
// under NullTaskID against the resumed checkpoint before the run ticks
// (map_command → put_writes(NULL_TASK_ID, [(RESUME, v)]), _io.py:74-75 +
// _loop.py:1089-1103), so the delivery survives a crash between the resume
// call and the interrupt consumption.
func TestScalarResumePersistsNullResumeWrite(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	cg := pauseResumeGraph(t, saver)
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("first Invoke() error = %v", err)
	}
	pauseTup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if err != nil || pauseTup == nil {
		t.Fatalf("GetTuple: %+v %v", pauseTup, err)
	}
	pauseID := pauseTup.Config.CheckpointID

	if _, err := cg.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "t1", Resume: "y"}); err != nil {
		t.Fatalf("resume error = %v", err)
	}
	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: pauseID})
	if err != nil || tup == nil {
		t.Fatalf("GetTuple(pause): %+v %v", tup, err)
	}
	found := false
	for _, w := range tup.PendingWrites {
		if w.TaskID == checkpoint.NullTaskID && w.Channel == checkpoint.ReservedResume {
			found = true
			if w.Value != "y" {
				t.Fatalf("null RESUME write value = %v, want y", w.Value)
			}
		}
	}
	if !found {
		t.Fatalf("pause checkpoint pending writes carry no (NullTaskID, %s) write: %+v", checkpoint.ReservedResume, tup.PendingWrites)
	}
}

// TestNullResumeConsumedOnceByFirstInterruptingTask locks the consumption
// half: the run-level slot delivers to the FIRST task whose Interrupt call
// exhausts its queue, exactly once (get_null_resume(True) removes the write
// from the shared pending list — types.py:1104-1110); a second task sharing
// the slot re-raises. Also pins the ordering: the task's own queue is
// consumed before the null value.
func TestNullResumeConsumedOnceByFirstInterruptingTask(t *testing.T) {
	slot := &nullResumeSlot{value: "null-value"}
	first := &taskInterruptState{resumeQueue: []any{"queued"}, nodeName: "a", null: slot}
	second := &taskInterruptState{nodeName: "b", null: slot}

	ctxA := context.WithValue(t.Context(), interruptCtxKey{}, first)
	// Queue first, then the null value.
	if v := interruptWithSchema(ctxA, "q1", nil); v != "queued" {
		t.Fatalf("first Interrupt = %v, want queued", v)
	}
	if v := interruptWithSchema(ctxA, "q2", nil); v != "null-value" {
		t.Fatalf("second Interrupt = %v, want null-value", v)
	}
	// The consumed null value joins the queue, so a re-raise from here would
	// persist the full prefix; a third call re-raises.
	if !panicsWithGraphInterrupt(func() { interruptWithSchema(ctxA, "q3", nil) }) {
		t.Fatal("third Interrupt must re-raise after queue and null are consumed")
	}

	// The other task sharing the slot gets nothing: it re-raises.
	ctxB := context.WithValue(t.Context(), interruptCtxKey{}, second)
	if !panicsWithGraphInterrupt(func() { interruptWithSchema(ctxB, "qb", nil) }) {
		t.Fatal("second task's Interrupt must re-raise (slot already consumed)")
	}
}

func panicsWithGraphInterrupt(fn func()) (panicked bool) {
	defer func() {
		if r := recover(); r != nil {
			if _, ok := r.(*types.GraphInterrupt); !ok {
				panic(r)
			}
			panicked = true
		}
	}()
	fn()
	return false
}

// TestPlanResumeScalarRidesNullSlotNotQueues locks the plan-side change: an
// unscoped scalar resume produces EMPTY task queues (the value rides the
// run-level null slot instead), while a map resume still lands in the
// addressed task's queue — the Python split (scalar → NULL write, map →
// scratchpad matching).
func TestPlanResumeScalarRidesNullSlotNotQueues(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	cg := pauseResumeGraph(t, saver)
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("first Invoke() error = %v", err)
	}
	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if err != nil || tup == nil {
		t.Fatalf("GetTuple: %+v %v", tup, err)
	}

	plan, err := cg.planResume(tup, "y", "", false, false)
	if err != nil {
		t.Fatalf("planResume(scalar): %v", err)
	}
	for id, queue := range plan.resumeValues {
		if len(queue) != 0 {
			t.Fatalf("scalar resume must ride the null slot, not task %s queue %v", id, queue)
		}
	}

	intr := tup.PendingWrites[len(tup.PendingWrites)-1].Value.(types.Interrupt)
	plan, err = cg.planResume(tup, map[string]any{intr.ID: "y"}, "", false, false)
	if err != nil {
		t.Fatalf("planResume(map): %v", err)
	}
	anyQueued := false
	for _, queue := range plan.resumeValues {
		if len(queue) == 1 && queue[0] == "y" {
			anyQueued = true
		}
	}
	if !anyQueued {
		t.Fatalf("map resume must land in the addressed task's queue: %v", plan.resumeValues)
	}
}

// TestSendDispatchedColdResumeBindsFirstTry: the interrupting node is
// dispatched via Send from a conditional entry point (per-action fan-out
// shape) — the restored Send task consumes the null-resume slot through the
// same context chain as an edge-dispatched task.
func TestSendDispatchedColdResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	build := func() *CompiledGraph {
		g := NewStateGraph()
		g.AddNode("approval", func(ctx runtime.Runtime, state map[string]any) (any, error) {
			v := Interrupt(ctx, "approve "+state["who"].(string))
			return map[string]any{"answer": v}, nil
		})
		g.SetConditionalEntryPoint(func(runtime.Runtime, map[string]any) ([]any, error) {
			return []any{&types.Send{Node: "approval", Arg: map[string]any{"who": "a"}}}, nil
		})
		g.AddEdge("approval", types.END)
		cg, err := g.Compile(WithCheckpointer(saver))
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		return cg
	}
	a := build()
	first, err := a.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"})
	if err != nil || len(first.Interrupts) != 1 {
		t.Fatalf("pause: err=%v interrupts=%+v", err, first.Interrupts)
	}
	b := build()
	second, err := b.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("cold resume: %v", err)
	}
	if len(second.Interrupts) != 0 {
		t.Fatalf("Send-dispatched cold resume re-raised: %+v", second.Interrupts)
	}
}

// TestCancelledTurnColdResumeBindsFirstTry: the first turn's context is
// cancelled AFTER the pause returned, then a fresh instance resumes — the
// session cancelled/closed shape.
func TestCancelledTurnColdResumeBindsFirstTry(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	build := func() *CompiledGraph { return pauseResumeGraph(t, saver) }

	ctx, cancel := context.WithCancel(t.Context())
	a := build()
	first, err := a.InvokeWithOptions(ctx, map[string]any{}, Options{ThreadID: "t1"})
	if err != nil || len(first.Interrupts) != 1 {
		t.Fatalf("pause: err=%v interrupts=%+v", err, first.Interrupts)
	}
	cancel()
	time.Sleep(time.Millisecond)

	b := build()
	second, err := b.InvokeWithOptions(t.Context(), nil, Options{ThreadID: "t1", Resume: "y"})
	if err != nil {
		t.Fatalf("cold resume: %v", err)
	}
	if len(second.Interrupts) != 0 {
		t.Fatalf("cancelled-turn cold resume re-raised: %+v", second.Interrupts)
	}
	if second.Values["answer"] != "y" {
		t.Fatalf("answer = %v", second.Values["answer"])
	}
}
