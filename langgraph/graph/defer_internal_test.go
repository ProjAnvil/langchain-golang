package graph

// White-box tests for the deferred-node scheduling helpers (armDeferred,
// routeNext, deferFlush, consumeDeferredArms, settleInitial,
// taskEventMetadata): the defensive branches — channel update errors,
// already-seen arms, not-ran nodes — that the behavioral suite cannot reach
// through Invoke.

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// errChannel is a channel whose Update always fails (to drive the arm
// error paths) or always no-ops (to drive the unchanged path).
type errChannel struct{ silent bool }

func (c *errChannel) Update(values []any) (bool, error) {
	if c.silent {
		return false, nil
	}
	return false, errors.New("boom")
}
func (c *errChannel) Get() (any, error)                   { return nil, channels.ErrEmptyChannel }
func (c *errChannel) IsAvailable() bool                   { return false }
func (c *errChannel) Checkpoint() (any, bool)             { return nil, false }
func (c *errChannel) FromCheckpoint(any) channels.Channel { return c }

// TestArmDeferredErrorAndNoop drives armDeferred's two defensive branches:
// a failing channel update surfaces wrapped, and a no-change update skips
// the version bump.
func TestArmDeferredErrorAndNoop(t *testing.T) {
	rs := newRunState(map[string]channels.Channel{
		branchKeyFor("x"): &errChannel{},
	})
	if err := rs.armDeferred(branchKeyFor("x")); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("armDeferred error = %v, want wrapped boom", err)
	}
	rs2 := newRunState(map[string]channels.Channel{
		branchKeyFor("x"): &errChannel{silent: true},
	})
	if err := rs2.armDeferred(branchKeyFor("x")); err != nil {
		t.Fatalf("armDeferred no-change error = %v, want nil", err)
	}
	if len(rs2.versions) != 0 {
		t.Fatalf("versions = %v, want empty (no bump on unchanged)", rs2.versions)
	}
}

// TestRouteNextErrorPropagates drives routeNext's arm-error return.
func TestRouteNextErrorPropagates(t *testing.T) {
	g := &CompiledGraph{deferred: map[string]bool{"x": true}}
	rs := newRunState(map[string]channels.Channel{
		branchKeyFor("x"): &errChannel{},
	})
	if _, err := g.routeNext(rs, []task{{node: "x"}}); err == nil {
		t.Fatal("routeNext error = nil, want the arm error")
	}
	// And settleInitial propagates the same error.
	if _, err := g.settleInitial(rs, []task{{node: "x"}}); err == nil {
		t.Fatal("settleInitial error = nil, want the arm error")
	}
}

// TestConsumeDeferredArmsGuards drives consumeDeferredArms's guards: an
// empty deferred set returns immediately, a not-ran node is skipped, and a
// fresher arm (seen < versions) stays held while an equal-version arm is
// consumed.
func TestConsumeDeferredArmsGuards(t *testing.T) {
	g := &CompiledGraph{}
	g.consumeDeferredArms(newRunState(nil), map[string]bool{"x": true}) // empty set: no-op

	g = &CompiledGraph{deferred: map[string]bool{"x": true}}
	rs := newRunState(map[string]channels.Channel{branchKeyFor("x"): channels.NewLastValueAfterFinish()})
	// Not ran: skipped entirely.
	g.consumeDeferredArms(rs, map[string]bool{"y": true})
	// Ran with a fresher arm: seen < versions — the arm stays held.
	rs.seen["x"] = map[string]int64{branchKeyFor("x"): 1}
	rs.versions[branchKeyFor("x")] = 2
	ch := rs.channelFor(branchKeyFor("x"))
	_, _ = ch.Update([]any{types.START})
	ch.(interface{ Finish() bool }).Finish()
	g.consumeDeferredArms(rs, map[string]bool{"x": true})
	if !ch.IsAvailable() {
		t.Fatal("fresh arm was consumed; it must stay held for the next quiet point")
	}
	// Ran with an equal-version arm: consumed.
	rs.seen["x"][branchKeyFor("x")] = 2
	g.consumeDeferredArms(rs, map[string]bool{"x": true})
	if ch.IsAvailable() {
		t.Fatal("arm not consumed at equal version")
	}
}

// TestDeferFlushSeenGuard drives deferFlush's already-seen guard: a
// dispatched arm whose versions-seen mark is current does not dispatch
// again.
func TestDeferFlushSeenGuard(t *testing.T) {
	g := &CompiledGraph{deferred: map[string]bool{"x": true}}
	rs := newRunState(map[string]channels.Channel{branchKeyFor("x"): channels.NewLastValueAfterFinish()})
	ch := rs.channelFor(branchKeyFor("x"))
	_, _ = ch.Update([]any{types.START})
	ch.(interface{ Finish() bool }).Finish()
	rs.versions[branchKeyFor("x")] = 3
	rs.seen["x"] = map[string]int64{branchKeyFor("x"): 3}
	if got := g.deferFlush(rs); len(got) != 0 {
		t.Fatalf("deferFlush = %v, want nil (arm already seen)", got)
	}
	// An unmarked arm dispatches.
	rs2 := newRunState(map[string]channels.Channel{branchKeyFor("x"): channels.NewLastValueAfterFinish()})
	ch2 := rs2.channelFor(branchKeyFor("x"))
	_, _ = ch2.Update([]any{types.START})
	ch2.(interface{ Finish() bool }).Finish()
	rs2.versions[branchKeyFor("x")] = 1
	got := g.deferFlush(rs2)
	if len(got) != 1 || got[0].node != "x" || got[0].trigger != branchKeyFor("x") {
		t.Fatalf("deferFlush = %v, want the x dispatch with the branch trigger", got)
	}
}

// TestTaskEventMetadataDeferredTrigger pins the langgraph_triggers value for
// a deferred flush dispatch (Python records the branch channel as the
// trigger) and the metadata-absent nil shortcut.
func TestTaskEventMetadataDeferredTrigger(t *testing.T) {
	g := &CompiledGraph{
		deferred: map[string]bool{"qa": true},
		policies: map[string]NodePolicies{
			"qa": {Metadata: map[string]any{"team": "retrieval"}},
		},
	}
	md := g.taskEventMetadata(Options{}, task{node: "qa", trigger: branchKeyFor("qa")}, 4, "tid")
	if md == nil {
		t.Fatal("taskEventMetadata = nil, want the node metadata dict")
	}
	if got := md["langgraph_triggers"]; !slices.Equal(got.([]string), []string{branchKeyFor("qa")}) {
		t.Fatalf("langgraph_triggers = %v, want [branch:to:qa]", got)
	}
	if got := md["team"]; got != "retrieval" {
		t.Fatalf("team = %v, want retrieval", got)
	}
	if got := md["langgraph_step"]; got != 4 {
		t.Fatalf("langgraph_step = %v, want 4", got)
	}
	if got, want := md["langgraph_checkpoint_ns"], taskCheckpointNS("", "qa", "tid"); got != want {
		t.Fatalf("langgraph_checkpoint_ns = %v, want %v", got, want)
	}
	// No run metadata and no node metadata: nil (the wrap call site skips).
	if nilMd := (&CompiledGraph{}).taskEventMetadata(Options{}, task{node: "n"}, 1, ""); nilMd != nil {
		t.Fatalf("taskEventMetadata = %v, want nil", nilMd)
	}
}

// TestSettleInitialRegularTaskShortCircuit pins that a regular entry task
// bypasses the finish broadcast entirely (no dispatch of armed nodes while
// regular work remains).
func TestSettleInitialRegularTaskShortCircuit(t *testing.T) {
	g := &CompiledGraph{
		deferred: map[string]bool{"d": true},
		channelProtos: map[string]channels.Channel{
			branchKeyFor("d"): channels.NewLastValueAfterFinish(),
		},
	}
	rs := newRunState(g.channelProtos)
	if err := rs.armDeferred(branchKeyFor("d")); err != nil {
		t.Fatalf("armDeferred: %v", err)
	}
	got, err := g.settleInitial(rs, []task{{node: "entry"}})
	if err != nil {
		t.Fatalf("settleInitial error = %v", err)
	}
	if len(got) != 1 || got[0].node != "entry" {
		t.Fatalf("settleInitial = %v, want the regular entry task only", got)
	}
	// With no regular task, the held arm flushes.
	rs.finishChannels()
	flushed := g.deferFlush(rs)
	if len(flushed) != 1 || flushed[0].node != "d" {
		t.Fatalf("deferFlush = %v, want the armed d", flushed)
	}
}
