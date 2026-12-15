package graph

import (
	"context"
	"errors"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

func TestCheckpointSinkSyncPutCheckpoint(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	sink := newCheckpointSink(saver, DurabilitySync, t.Context(), nil, nil)

	cp := checkpoint.Checkpoint{
		V:             1,
		ID:            "cp-1",
		TS:            time.Now(),
		ChannelValues: map[string]any{"x": 42},
	}
	cfg := checkpoint.Config{ThreadID: "t1"}

	resultCfg, err := sink.putCheckpoint(t.Context(), cfg, cp, checkpoint.Metadata{Source: "input", Step: -1}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if resultCfg.CheckpointID != "cp-1" {
		t.Fatalf("expected checkpoint ID cp-1, got %s", resultCfg.CheckpointID)
	}

	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if err != nil || tup == nil {
		t.Fatal("checkpoint not found in saver")
	}

	if err := sink.flush(); err != nil {
		t.Fatal(err)
	}
}

func TestCheckpointSinkSyncPutWrites(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	saver.Put(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-1", TS: time.Now(),
	}, checkpoint.Metadata{Source: "input", Step: -1}, nil)

	sink := newCheckpointSink(saver, DurabilitySync, t.Context(), nil, nil)

	writes := []checkpoint.Write{{Channel: "msg", Value: "hello"}}
	err := sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: "cp-1"}, writes, "task-1", "", false)
	if err != nil {
		t.Fatal(err)
	}

	tup, _ := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if len(tup.PendingWrites) == 0 {
		t.Fatal("expected pending writes in saver")
	}

	sink.flush()
}

func TestCheckpointSinkAsyncOrdering(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	// Seed a checkpoint
	saver.Put(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-1", TS: time.Now(),
	}, checkpoint.Metadata{Source: "input", Step: -1}, nil)

	sink := newCheckpointSink(saver, DurabilityAsync, t.Context(), nil, nil)

	// Submit 3 PutWrites + 1 PutCheckpoint
	for i := range 3 {
		err := sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: "cp-1"},
			[]checkpoint.Write{{Channel: "ch", Value: i}}, "task-write", "", false)
		if err != nil {
			t.Fatal(err)
		}
	}

	_, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: "cp-1"},
		checkpoint.Checkpoint{V: 1, ID: "cp-2", TS: time.Now(), ChannelValues: map[string]any{"ch": 3}},
		checkpoint.Metadata{Source: "loop", Step: 0}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	if err := sink.flush(); err != nil {
		t.Fatal(err)
	}

	// Verify checkpoint cp-2 exists
	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if err != nil || tup == nil {
		t.Fatal("expected checkpoint after flush")
	}
}

func TestCheckpointSinkAsyncPanicRecovery(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	saver.Put(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-1", TS: time.Now(),
	}, checkpoint.Metadata{Source: "input", Step: -1}, nil)

	// Create a saver wrapper that panics on first Put
	callCount := 0
	panicky := &panickySaver{Saver: saver, panicOnPutCount: 1, callCount: &callCount}

	sink := newCheckpointSink(panicky, DurabilityAsync, t.Context(), nil, nil)

	// Submit a Put that will panic: the worker records the panic as its
	// error (#9235) and STOPS — nothing later in the run is saved past the
	// failure.
	sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-99", TS: time.Now(),
	}, checkpoint.Metadata{Source: "loop", Step: 0}, nil, nil)
	<-sink.workerDone

	// Once the worker has exited, further requests deterministically return
	// the worker's error instead of landing in the abandoned channel.
	err := sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: "cp-1"},
		[]checkpoint.Write{{Channel: "ch", Value: "after-panic"}}, "task-survive", "", false)
	if err == nil {
		t.Fatal("putWrites() after the worker died = nil, want the panic error")
	}
	if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-100", TS: time.Now(),
	}, checkpoint.Metadata{Source: "loop", Step: 1}, nil, nil); err == nil {
		t.Fatal("putCheckpoint() after the worker died = nil, want the panic error")
	}

	flushErr := sink.flush()
	if flushErr == nil {
		t.Fatal("expected flush to return the panic error")
	}
}

type panickySaver struct {
	checkpoint.Saver
	panicOnPutCount int
	callCount       *int
}

func (p *panickySaver) Put(ctx context.Context, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, nv map[string]int64) (checkpoint.Config, error) {
	*p.callCount++
	if *p.callCount == p.panicOnPutCount {
		panic("simulated saver panic")
	}
	return p.Saver.Put(ctx, cfg, cp, md, nv)
}

func TestCheckpointSinkAsyncNoLeak(t *testing.T) {
	before := runtime.NumGoroutine()
	saver := checkpoint.NewMemorySaver()
	saver.Put(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
		V: 1, ID: "cp-1", TS: time.Now(),
	}, checkpoint.Metadata{Source: "input", Step: -1}, nil)

	for i := range 5 {
		sink := newCheckpointSink(saver, DurabilityAsync, t.Context(), nil, nil)
		sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t1", CheckpointID: "cp-1"},
			[]checkpoint.Write{{Channel: "ch", Value: i}}, "task", "", false)
		sink.flush()
	}

	time.Sleep(50 * time.Millisecond)
	after := runtime.NumGoroutine()
	if after > before {
		t.Errorf("goroutine leak: before=%d after=%d", before, after)
	}
}

func TestCloneAnyShallow(t *testing.T) {
	t.Run("nil", func(t *testing.T) {
		if got := cloneAnyShallow(nil); got != nil {
			t.Fatalf("cloneAnyShallow(nil) = %v, want nil", got)
		}
	})
	t.Run("scalar shared as-is", func(t *testing.T) {
		if got := cloneAnyShallow(42); got != 42 {
			t.Fatalf("cloneAnyShallow(42) = %v, want 42", got)
		}
	})
	t.Run("slice gets a new backing array", func(t *testing.T) {
		orig := []int{1, 2, 3}
		cloned, ok := cloneAnyShallow(orig).([]int)
		if !ok || len(cloned) != 3 {
			t.Fatalf("cloneAnyShallow(slice) = %v, want an []int of length 3", cloned)
		}
		orig[0] = 99
		if cloned[0] != 1 {
			t.Fatalf("cloned slice shares its backing array with the original: %v", cloned)
		}
	})
	t.Run("map gets a new map", func(t *testing.T) {
		orig := map[string]int{"a": 1}
		cloned, ok := cloneAnyShallow(orig).(map[string]int)
		if !ok || cloned["a"] != 1 {
			t.Fatalf("cloneAnyShallow(map) = %v, want a map[string]int copy", cloned)
		}
		orig["b"] = 2
		if _, exists := cloned["b"]; exists {
			t.Fatalf("cloned map shares storage with the original: %v", cloned)
		}
	})
}

func TestSinkRequestExecuteUnknownKind(t *testing.T) {
	req := sinkRequest{kind: sinkRequestKind(99)}
	if err := req.execute(checkpoint.NewMemorySaver(), newTranscriptForks(nil), t.Context()); err == nil {
		t.Fatal("execute() error = nil, want an unknown-kind error")
	}
}

func TestCheckpointSinkUnknownDurabilityMode(t *testing.T) {
	// An unrecognized durability mode is a no-op: no saver calls, no error.
	sink := &checkpointSink{mode: Durability("weird")}
	cfg, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t"},
		checkpoint.Checkpoint{V: 1, ID: "cp", TS: time.Now()}, checkpoint.Metadata{}, nil, nil)
	if err != nil {
		t.Fatalf("putCheckpoint() error = %v", err)
	}
	if cfg.CheckpointID != "cp" {
		t.Fatalf("putCheckpoint() cfg = %+v, want the new checkpoint ID", cfg)
	}
	if err := sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t"},
		[]checkpoint.Write{{Channel: "ch", Value: 1}}, "task", "", false); err != nil {
		t.Fatalf("putWrites() error = %v", err)
	}
}

func TestCheckpointSinkAsyncRequestsAfterFlush(t *testing.T) {
	// After flush the worker has exited: further requests must return
	// immediately via the workerDone guard instead of blocking on writeCh.
	saver := checkpoint.NewMemorySaver()
	sink := newCheckpointSink(saver, DurabilityAsync, t.Context(), nil, nil)
	if err := sink.flush(); err != nil {
		t.Fatalf("flush() error = %v", err)
	}
	if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t"},
		checkpoint.Checkpoint{V: 1, ID: "cp", TS: time.Now()}, checkpoint.Metadata{}, nil, nil); err != nil {
		t.Fatalf("putCheckpoint() after flush error = %v", err)
	}
	if err := sink.putWrites(t.Context(), checkpoint.Config{ThreadID: "t"},
		[]checkpoint.Write{{Channel: "ch", Value: 1}}, "task", "", false); err != nil {
		t.Fatalf("putWrites() after flush error = %v", err)
	}
}

func TestCheckpointSinkAsyncWorkerErrorSurfacesAtFlush(t *testing.T) {
	sink := newCheckpointSink(&putErrSaver{Saver: checkpoint.NewMemorySaver()}, DurabilityAsync, t.Context(), nil, nil)
	if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t"},
		checkpoint.Checkpoint{V: 1, ID: "cp", TS: time.Now()}, checkpoint.Metadata{}, nil, nil); err != nil {
		t.Fatalf("putCheckpoint() error = %v, want nil (async defers errors to flush)", err)
	}
	if err := sink.flush(); !errors.Is(err, errSaverBoom) {
		t.Fatalf("flush() error = %v, want %v", err, errSaverBoom)
	}
}

// newExitSinkWithState builds an exit-mode sink whose flush context carries a
// runState with one delta channel (snapshotFrequency 1) that received an
// Overwrite, so flushExit exercises the overwrite/snapshot bookkeeping.
func newExitSinkWithState(t *testing.T, saver checkpoint.Saver) *checkpointSink {
	t.Helper()
	rs := newRunState(map[string]channels.Channel{
		"d": channels.NewDeltaChannel(intBatchReducer, func() any { return []int{} }, 1),
	})
	if _, err := rs.applyWrites([]taskWrites{{node: "n", update: map[string]any{
		"d": channels.NewOverwrite([]int{2}),
		"x": 1,
	}}}); err != nil {
		t.Fatalf("applyWrites() error = %v", err)
	}
	sink := newCheckpointSink(saver, DurabilityExit, t.Context(), nil, nil)
	sink.setFlushContext(t.Context(), Options{ThreadID: "t"}, rs,
		checkpoint.Config{ThreadID: "t", CheckpointID: "final"}, checkpoint.Metadata{Source: "loop", Step: 0})
	sink.accumulateExitWrites([]checkpoint.Write{{Channel: "x", Value: 1}}, "task-1", "")
	return sink
}

func TestFlushExitNilSaverOrRunState(t *testing.T) {
	if err := (&checkpointSink{mode: DurabilityExit}).flushExit(); err != nil {
		t.Fatalf("flushExit() with nil saver error = %v, want nil", err)
	}
	if err := (&checkpointSink{saver: checkpoint.NewMemorySaver(), mode: DurabilityExit}).flushExit(); err != nil {
		t.Fatalf("flushExit() with nil run state error = %v, want nil", err)
	}
}

func TestFlushExitSuccess(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	sink := newExitSinkWithState(t, saver)
	if err := sink.flushExit(); err != nil {
		t.Fatalf("flushExit() error = %v", err)
	}
	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t"})
	if err != nil || tup == nil {
		t.Fatalf("final checkpoint not persisted: tup = %v, err = %v", tup, err)
	}
	if tup.Config.CheckpointID != "final" {
		t.Fatalf("final checkpoint ID = %q, want %q", tup.Config.CheckpointID, "final")
	}
}

func TestCheckpointSinkExitAnchorPrecedesFinalAcrossMilliseconds(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	sink := newExitSinkWithState(t, saver)
	finalID := checkpoint.NewID(int(checkpointSeq.Add(1)))
	sink.flushCfg.CheckpointID = finalID
	prefix, _, _ := strings.Cut(finalID, "-")
	finalMillis, err := strconv.ParseInt(prefix, 10, 64)
	if err != nil {
		t.Fatalf("checkpoint timestamp: %v", err)
	}
	for time.Now().UnixMilli() <= finalMillis {
		timer := time.NewTimer(time.Until(time.UnixMilli(finalMillis + 1)))
		select {
		case <-timer.C:
		case <-t.Context().Done():
			timer.Stop()
			t.Fatal("test context canceled while waiting for checkpoint clock boundary")
		}
	}
	if err := sink.flushExit(); err != nil {
		t.Fatalf("flushExit: %v", err)
	}
	tuples, err := saver.List(t.Context(), checkpoint.Config{ThreadID: "t"}, checkpoint.ListOptions{})
	if err != nil || len(tuples) != 2 {
		t.Fatalf("List: %d checkpoints, err=%v, want final and anchor", len(tuples), err)
	}
	if tuples[0].Config.CheckpointID != finalID {
		t.Fatalf("latest checkpoint = %q, want final %q", tuples[0].Config.CheckpointID, finalID)
	}
	if tuples[0].ParentConfig == nil || *tuples[0].ParentConfig != tuples[1].Config {
		t.Fatalf("final parent = %#v, want persisted anchor %#v", tuples[0].ParentConfig, tuples[1].Config)
	}
	if tuples[0].Checkpoint.ChannelValues["x"] != 1 {
		t.Fatalf("final state = %#v, want x=1", tuples[0].Checkpoint.ChannelValues)
	}
}

func TestFlushExitSaverErrors(t *testing.T) {
	t.Run("stub checkpoint put error", func(t *testing.T) {
		sink := newExitSinkWithState(t, &putErrSaver{Saver: checkpoint.NewMemorySaver()})
		if err := sink.flushExit(); !errors.Is(err, errSaverBoom) {
			t.Fatalf("flushExit() error = %v, want %v", err, errSaverBoom)
		}
	})
	t.Run("delta writes put error", func(t *testing.T) {
		sink := newExitSinkWithState(t, &putWritesErrSaver{Saver: checkpoint.NewMemorySaver()})
		if err := sink.flushExit(); !errors.Is(err, errSaverBoom) {
			t.Fatalf("flushExit() error = %v, want %v", err, errSaverBoom)
		}
	})
	t.Run("final checkpoint put error", func(t *testing.T) {
		sink := newExitSinkWithState(t, &failNthPutSaver{Saver: checkpoint.NewMemorySaver(), n: 2})
		if err := sink.flushExit(); !errors.Is(err, errSaverBoom) {
			t.Fatalf("flushExit() error = %v, want %v", err, errSaverBoom)
		}
	})
}

// TestCheckpointSinkPutCheckpointError pins the #10139 accessor: an async
// sink reports nothing while the worker is alive, and reports the FIRST
// failed save's error once the worker has stopped — the error the invoke
// loop raises before dispatching another superstep (the Go analogue of
// Python's recorded _put_checkpoint_error raised at the top of tick,
// 067c03a12). Sync and exit sinks have no background put to poll and never
// report here.
func TestCheckpointSinkPutCheckpointError(t *testing.T) {
	t.Run("async reports the first failed save once the worker stopped", func(t *testing.T) {
		sink := newCheckpointSink(&putErrSaver{Saver: checkpoint.NewMemorySaver()}, DurabilityAsync, t.Context(), nil, nil)
		if err := sink.putCheckpointError(); err != nil {
			t.Fatalf("putCheckpointError() before any save = %v, want nil", err)
		}
		if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
			V: 1, ID: "cp-1", TS: time.Now(),
		}, checkpoint.Metadata{Source: "loop", Step: 0}, nil, nil); err != nil {
			t.Fatalf("putCheckpoint() enqueue error = %v, want nil (the failure is still in flight)", err)
		}
		<-sink.workerDone
		if err := sink.putCheckpointError(); !errors.Is(err, errSaverBoom) {
			t.Fatalf("putCheckpointError() after the worker died = %v, want %v", err, errSaverBoom)
		}
	})
	t.Run("sync never reports", func(t *testing.T) {
		sink := newCheckpointSink(&putErrSaver{Saver: checkpoint.NewMemorySaver()}, DurabilitySync, t.Context(), nil, nil)
		if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
			V: 1, ID: "cp-1", TS: time.Now(),
		}, checkpoint.Metadata{Source: "loop", Step: 0}, nil, nil); err == nil {
			t.Fatal("putCheckpoint() = nil, want the inline sync save error")
		}
		if err := sink.putCheckpointError(); err != nil {
			t.Fatalf("putCheckpointError() = %v, want nil (sync failures surface inline at the save site)", err)
		}
	})
	t.Run("exit never reports", func(t *testing.T) {
		sink := newCheckpointSink(&putErrSaver{Saver: checkpoint.NewMemorySaver()}, DurabilityExit, t.Context(), nil, nil)
		if _, err := sink.putCheckpoint(t.Context(), checkpoint.Config{ThreadID: "t1"}, checkpoint.Checkpoint{
			V: 1, ID: "cp-1", TS: time.Now(),
		}, checkpoint.Metadata{Source: "loop", Step: 0}, nil, nil); err != nil {
			t.Fatalf("putCheckpoint() error = %v, want nil (exit defers to the flush)", err)
		}
		if err := sink.putCheckpointError(); err != nil {
			t.Fatalf("putCheckpointError() = %v, want nil (exit failures surface at the flush)", err)
		}
	})
}

// TestPutPauseCheckpointExitMarksTranscriptsPut pins the #10097 invariant
// claimed at the sync/async call site (graph.go saveCheckpoint): under exit
// durability the transcript after_put hook fires at the actual put sites —
// flushExit AND putPauseCheckpointExit. A pause checkpoint carrying a
// transcript write must mark the channel's entries stored (Python's
// mark_transcripts_put / after_put): the channel's next checkpoint write
// appends only the entries past the pause head instead of re-sending the
// whole list, exactly like a flushExit put.
func TestPutPauseCheckpointExitMarksTranscriptsPut(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	msgs := []messages.Message{
		{Role: messages.RoleHuman, Content: "hi", ID: "h1"},
		{Role: messages.RoleAI, Content: "reply", ID: "a1"},
	}
	ch := channels.NewTranscriptChannel()
	if _, err := ch.Update([]any{msgs}); err != nil {
		t.Fatalf("Update: %v", err)
	}
	w, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint missing after the first write")
	}
	write := w.(checkpoint.TranscriptWrite)
	if write.Head != 2 {
		t.Fatalf("pause checkpoint head = %d, want 2", write.Head)
	}
	rs := newRunState(map[string]channels.Channel{"messages": channels.NewTranscriptChannel()})
	rs.channels["messages"] = ch
	sink := newCheckpointSink(saver, DurabilityExit, t.Context(), nil, rs)

	resultCfg, err := sink.putPauseCheckpointExit(t.Context(),
		checkpoint.Config{ThreadID: "t"}, checkpoint.Checkpoint{
			V:               1,
			ID:              "cp-pause",
			TS:              time.Now(),
			ChannelValues:   map[string]any{"messages": w},
			ChannelVersions: map[string]int64{"messages": 2},
		}, checkpoint.Metadata{Source: "loop", Step: 1}, nil, nil)
	if err != nil {
		t.Fatalf("putPauseCheckpointExit: %v", err)
	}
	if resultCfg.CheckpointID != "cp-pause" {
		t.Fatalf("result checkpoint ID = %q, want cp-pause", resultCfg.CheckpointID)
	}

	// The hook advanced the channel's stored head: appending now writes a
	// checkpoint whose transcript write carries only the new entry past
	// base 2 (without the mark it would re-send every entry from base 0).
	if _, err := ch.Update([]any{[]messages.Message{
		{Role: messages.RoleAI, Content: "next", ID: "a2"},
	}}); err != nil {
		t.Fatalf("Update after the pause put: %v", err)
	}
	w2, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint missing after the append")
	}
	appendWrite := w2.(checkpoint.TranscriptWrite)
	if appendWrite.Base != 2 || len(appendWrite.Entries) != 1 || appendWrite.Entries[0].MessageID != "a2" {
		t.Fatalf(
			"post-put write = base %d entries %+v, want base 2 carrying only a2 (transcripts marked at the pause put)",
			appendWrite.Base, appendWrite.Entries)
	}
	if appendWrite.TranscriptID != write.TranscriptID {
		t.Fatalf("post-put write forked to %q, want the pause transcript %q",
			appendWrite.TranscriptID, write.TranscriptID)
	}

	// The stored checkpoint reads back with the transcript pointer the
	// channel now counts as stored.
	tup, err := saver.GetTuple(t.Context(), checkpoint.Config{ThreadID: "t"})
	if err != nil || tup == nil {
		t.Fatalf("pause checkpoint not persisted: tup = %v, err = %v", tup, err)
	}
	ref, ok := checkpoint.AsTranscriptRef(tup.Checkpoint.ChannelValues["messages"])
	if !ok || ref.TranscriptID != write.TranscriptID || ref.Head != 2 {
		t.Fatalf("stored value = %#v, want the transcript pointer of %q through 2", tup.Checkpoint.ChannelValues["messages"], write.TranscriptID)
	}
	// The suppressed flush still succeeds (the pause state is definitive).
	if err := sink.flush(); err != nil {
		t.Fatalf("flush after the pause: %v", err)
	}
}
