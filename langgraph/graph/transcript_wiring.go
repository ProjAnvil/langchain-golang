package graph

// TranscriptChannel wiring — the Go port of Python's pregel/_checkpoint.py
// transcript support and the _loop.py / main.py call sites (#10097, #10109):
//
//   - restore: a stored checkpoint.TranscriptRef is read through the saver's
//     GetTranscript and handed to the channel's FromCheckpoint (Python's
//     channels_from_checkpoint transcript branch). Every reader of saved
//     state goes through it: the run loop's restore paths (new turn, resume,
//     UpdateState) and the read-only projections (GetState /
//     GetStateHistory).
//   - write: the loop calls markTranscriptsPut when it hands a checkpoint to
//     the saver's put — the same point where Python advances
//     checkpoint_previous_versions (_loop.py:1424-1427) — without waiting
//     for the put to finish.
//   - conflicts (#10109): transcriptForks wraps the saver's put for one run
//     (Python's TranscriptForks), moving an append onto a fork of its
//     transcript when another run appended there first, and rewriting the
//     still-stale pointers of later puts onto the fork chain in place.

import (
	"context"
	"errors"
	"fmt"
	"maps"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// hydrateTranscriptChannels restores every channel whose checkpoint value is
// a transcript pointer, the Go form of the transcript branches of Python's
// channels_from_checkpoint (pregel/_checkpoint.py, #10097): each stored
// checkpoint.TranscriptRef is read through saver.GetTranscript, and the
// result restores the channel — a TranscriptChannel from the transcript
// itself, and any other registered channel from the messages its entries
// carry (#10221: a thread that switches its `messages` channel away from
// TranscriptChannel keeps its messages instead of receiving the raw
// pointer). Run paths call it right after runState.restore (the analog of
// Python's loop calling channels_from_checkpoint), before the run's writes
// apply. Keys holding a plain list or a delta snapshot blob are left to
// restore's own handling — those threads never write transcripts. A key the
// graph no longer registers at all keeps the raw pointer as its restored
// value (undefined to read, as in Python).
func (g *CompiledGraph) hydrateTranscriptChannels(ctx context.Context, tup *checkpoint.Tuple, rs *runState) error {
	if g.checkpointer == nil {
		return nil
	}
	for key, raw := range tup.Checkpoint.ChannelValues {
		ref, ok := checkpoint.AsTranscriptRef(raw)
		if !ok {
			continue
		}
		proto, ok := g.channelProtos[key]
		if !ok {
			continue // unregistered key: the raw pointer stays, as in Python
		}
		tr, err := g.checkpointer.GetTranscript(ctx, tup.Config, ref)
		if err != nil {
			return fmt.Errorf("graph: reading transcript for channel %q of thread %q: %w", key, tup.Config.ThreadID, err)
		}
		if tc, ok := channels.AsTranscript(proto); ok {
			rs.channels[key] = tc.FromCheckpoint(tr)
		} else {
			// A channel that was a TranscriptChannel loads its messages
			// (Python: `spec.from_checkpoint(_entry_values(transcripts[k]))`).
			rs.channels[key] = proto.FromCheckpoint(transcriptEntryValues(tr))
		}
	}
	return nil
}

// resolveTranscriptValues replaces the stored transcript pointers of a
// checkpoint's channel values with the message lists they read as, for the
// read-only projections GetState/GetStateHistory (Python: every
// get_state/get_state_history goes through channels_from_checkpoint too,
// #10097). A registered non-transcript channel restores from the entries'
// values (#10221); keys that hold no pointer, or that the graph no longer
// registers, pass through unchanged.
func (g *CompiledGraph) resolveTranscriptValues(ctx context.Context, tup *checkpoint.Tuple, values map[string]any) error {
	if g.checkpointer == nil {
		return nil
	}
	for key, raw := range values {
		ref, ok := checkpoint.AsTranscriptRef(raw)
		if !ok {
			continue
		}
		proto, ok := g.channelProtos[key]
		if !ok {
			continue
		}
		tr, err := g.checkpointer.GetTranscript(ctx, tup.Config, ref)
		if err != nil {
			return fmt.Errorf("graph: reading transcript for channel %q of thread %q: %w", key, tup.Config.ThreadID, err)
		}
		ch := proto
		if tc, ok := channels.AsTranscript(proto); ok {
			ch = tc.FromCheckpoint(tr)
		} else {
			ch = proto.FromCheckpoint(transcriptEntryValues(tr))
		}
		if v, err := ch.Get(); err == nil {
			values[key] = v
		}
	}
	return nil
}

// transcriptEntryValues returns the messages a transcript's entries carry
// (Python's _entry_values, #10221): the seed for a channel restored after
// its thread switched away from TranscriptChannel. A TranscriptChannel only
// stores messages.Message values, so the assertion cannot fail for a
// well-formed transcript.
func transcriptEntryValues(tr checkpoint.Transcript) []messages.Message {
	values := make([]messages.Message, len(tr.Entries))
	for i, e := range tr.Entries {
		m, _ := e.Value.(messages.Message)
		values[i] = m
	}
	return values
}

// markTranscriptsPut tells the channels that wrote a transcript into cp that
// it was handed to the saver's put (Python's mark_transcripts_put,
// pregel/_checkpoint.py, #10097; the loop calls it at the checkpoint_previous_versions
// advance). Call it before the channels change again, without waiting for
// the put to return: the next checkpoint's parent is this one either way.
func markTranscriptsPut(rs *runState, cp checkpoint.Checkpoint) error {
	for k, v := range cp.ChannelValues {
		w, ok := checkpoint.AsTranscriptWrite(v)
		if !ok {
			continue
		}
		ch, ok := channels.AsTranscript(rs.channels[k])
		if !ok {
			// Unreachable via the executor (a TranscriptWrite is only ever
			// snapshotted from a transcript channel); a mismatch means the
			// channel set changed mid-run — refuse like Python's cast would.
			return fmt.Errorf("graph: checkpoint carries a transcript write for %q but the run state has no transcript channel there", k)
		}
		if err := ch.AfterPut(checkpoint.TranscriptRef{TranscriptID: w.TranscriptID, Head: w.Head}); err != nil {
			return err
		}
	}
	return nil
}

// transcriptForks saves one chain of checkpoints, moving an append onto a
// fork of its transcript when another run appended there first (#10109) —
// the Go port of Python's pregel/_checkpoint.py TranscriptForks.
//
// Two runs that load the same messages of a transcript and both append to
// them write the same seqs, so the saver rejects the second put with
// TranscriptConflictError. That run's appends then go to a new fork of the
// transcript, as an edit of a saved message does, and the run goes on with
// its own messages, as it would with the plain messages reducer.
//
// The channels never learn of the fork. Their later checkpoints still name
// the old transcript, some made before the conflict was known (async
// durability), so each put rewrites the writes of the checkpoint it is
// given, in place, to name the fork.
//
// Not in Python's fix, and unchanged here: concurrent writers conflicting in
// any other way (both run, but one edited a message the other's parent
// checkpoint points at) still fail the second run — the fork path moves only
// appends whose transcript the parent checkpoint points at.
type transcriptForks struct {
	// forks maps superseded transcript ids to the fork that replaced them.
	forks map[string]string
	// parent holds the transcript ids (per channel) of the checkpoint the
	// first put names as its parent (Python's _transcript_ids(parent)).
	parent map[string]string
}

// newTranscriptForks starts a fork chain; tup is the checkpoint the first
// put names as its parent (nil for a fresh thread, Python's
// `TranscriptForks(saved.checkpoint if saved else None)`).
func newTranscriptForks(tup *checkpoint.Tuple) *transcriptForks {
	var parent map[string]string
	if tup != nil {
		parent = transcriptIDs(tup.Checkpoint.ChannelValues)
	}
	return &transcriptForks{forks: map[string]string{}, parent: parent}
}

// putCheckpoint is the fork-aware checkpoint put (Python's
// TranscriptForks.put / aput — Go's context covers both). It rewrites the
// checkpoint's transcript pointers onto the known forks, puts, and on a
// transcript conflict from a concurrent append moves every append whose
// transcript equals the parent checkpoint's to a fresh fork and re-puts the
// SAME checkpoint (the saver stored nothing of the rejected put).
func (f *transcriptForks) putCheckpoint(ctx context.Context, saver checkpoint.Saver, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, newVersions map[string]int64) (checkpoint.Config, error) {
	cp = f.moveOntoForks(cp)
	next, err := saver.Put(ctx, cfg, cp, md, newVersions)
	var conflict *checkpoint.TranscriptConflictError
	if errors.As(err, &conflict) {
		cp, moved := f.forkAppends(cp)
		if !moved {
			return next, err
		}
		next, err = saver.Put(ctx, cfg, cp, md, newVersions)
	}
	f.parent = transcriptIDs(cp.ChannelValues)
	return next, err
}

// moveOntoForks rewrites every TranscriptWrite of cp onto the fork chain
// (Python's _move_onto_forks). The checkpoint's values map is copied only
// when something changes, so the common path never aliases or mutates the
// caller's checkpoint.
func (f *transcriptForks) moveOntoForks(cp checkpoint.Checkpoint) checkpoint.Checkpoint {
	if len(f.forks) == 0 {
		return cp
	}
	stale := false
	for _, v := range cp.ChannelValues {
		w, ok := checkpoint.AsTranscriptWrite(v)
		if !ok {
			continue
		}
		if f.latest(w.TranscriptID) != w.TranscriptID ||
			(w.ParentTranscriptID != "" && f.latest(w.ParentTranscriptID) != w.ParentTranscriptID) {
			stale = true
			break
		}
	}
	if !stale {
		return cp
	}
	out := cp
	out.ChannelValues = maps.Clone(cp.ChannelValues)
	for k, v := range out.ChannelValues {
		w, ok := checkpoint.AsTranscriptWrite(v)
		if !ok {
			continue
		}
		w.TranscriptID = f.latest(w.TranscriptID)
		if w.ParentTranscriptID != "" {
			w.ParentTranscriptID = f.latest(w.ParentTranscriptID)
		}
		out.ChannelValues[k] = w
	}
	return out
}

// latest resolves a transcript id through the fork chain to its current
// successor (Python's _latest).
func (f *transcriptForks) latest(transcriptID string) string {
	for {
		next, ok := f.forks[transcriptID]
		if !ok {
			return transcriptID
		}
		transcriptID = next
	}
}

// forkAppends moves each write that appends to the transcript its parent
// checkpoint points at onto a new fork of it, and reports whether there was
// one (Python's _fork_appends). The checkpoint's values map is cloned before
// the first move, so the caller's map is never mutated.
//
// The saver does not say which transcript conflicted, so every append moves.
// A fork reads the same as the transcript it leaves. Any other write with
// entries creates its transcript under a new id, which no other run can have
// written to.
func (f *transcriptForks) forkAppends(cp checkpoint.Checkpoint) (checkpoint.Checkpoint, bool) {
	move := false
	for k, v := range cp.ChannelValues {
		w, ok := checkpoint.AsTranscriptWrite(v)
		if !ok || len(w.Entries) == 0 {
			continue
		}
		if w.TranscriptID != f.parent[k] {
			continue
		}
		move = true
		break
	}
	if !move {
		return cp, false
	}
	out := cp
	out.ChannelValues = maps.Clone(cp.ChannelValues)
	moved := false
	for k, v := range out.ChannelValues {
		w, ok := checkpoint.AsTranscriptWrite(v)
		if !ok || len(w.Entries) == 0 {
			continue
		}
		if w.TranscriptID != f.parent[k] {
			continue
		}
		forkID := uuid.New().String()
		f.forks[w.TranscriptID] = forkID
		w.TranscriptID = forkID
		w.ParentTranscriptID = f.parent[k]
		w.ForkSeq = w.Base
		out.ChannelValues[k] = w
		moved = true
	}
	return out, moved
}

// transcriptIDs returns each channel's transcript pointer in a checkpoint's
// channel values (Python's _transcript_ids).
func transcriptIDs(values map[string]any) map[string]string {
	out := make(map[string]string)
	for k, v := range values {
		if ref, ok := checkpoint.AsTranscriptRef(v); ok {
			out[k] = ref.TranscriptID
			continue
		}
		if w, ok := checkpoint.AsTranscriptWrite(v); ok {
			out[k] = w.TranscriptID
		}
	}
	return out
}
