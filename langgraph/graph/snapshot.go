package graph

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// StateSnapshot is a read-only view of one checkpoint in a thread's history,
// mirroring Python's `langgraph.pregel.StateSnapshot`.
type StateSnapshot struct {
	// Values is the graph state at this checkpoint: every channel's value.
	Values map[string]any
	// Next names the nodes planned for the superstep after this checkpoint;
	// empty when the run had reached END at this point.
	Next []string
	// Config selects exactly this checkpoint (ThreadID + CheckpointID).
	Config checkpoint.Config
	// Metadata describes how the checkpoint was produced (Source/Step).
	Metadata checkpoint.Metadata
	// CreatedAt is the checkpoint's wall-clock creation time.
	CreatedAt time.Time
	// ParentConfig selects this checkpoint's put-time parent (D3); nil for a
	// thread's first checkpoint.
	ParentConfig *checkpoint.Config
	// Interrupts holds the interrupts pending against this checkpoint when it
	// records a paused run; empty otherwise.
	Interrupts []types.Interrupt
	// Tasks describes the tasks planned for the superstep after this
	// checkpoint, mirroring Python's StateSnapshot.tasks (tuple of
	// PregelTask, types.py:597). Empty when the run had reached END.
	Tasks []SnapshotTask
}

// SnapshotTask describes one task planned for the superstep after a
// checkpoint — the scoped Go subset of Python's PregelTask (types.py:597):
// id, name, path, interrupts. (Python's error/result/subgraph-state fields
// are out of scope for this port; pending state writes of completed sibling
// tasks are replayed via resume, not surfaced here.)
type SnapshotTask struct {
	// ID is the task's deterministic planned ID (graph.TaskID over the
	// owning checkpoint, step, node, and Send arg).
	ID string
	// Name is the node the task will invoke (PregelTask.name).
	Name string
	// Path is the task path recorded on the task's pending writes
	// (checkpoint.Write.TaskPath); empty at all current call sites, kept for
	// parity with PregelTask.path.
	Path string
	// Interrupts are the interrupts pending against this task
	// (PregelTask.interrupts).
	Interrupts []types.Interrupt
}

// BulkUpdate is a single state update within a bulk superstep, mirroring one
// `(values, as_node, task_id)` tuple of Python's `StateUpdate` passed to
// `graph.bulk_update_state`.
type BulkUpdate struct {
	// Values are the state writes to apply, attributed to AsNode.
	Values map[string]any
	// AsNode names the registered node the update is attributed to; it may be
	// left empty only when the graph has exactly one node (see UpdateState).
	AsNode string
	// TaskID is reserved for pending-write task-path addressing, mirroring
	// Python's optional `task_id` (which is secondary to the values/as_node
	// pair). The current single-update UpdateState path does not support
	// task-path pending writes, so TaskID is accepted but not used yet.
	TaskID string
}

// GetState returns the snapshot of the checkpoint identified by cfg — the
// checkpoint pinned by cfg.CheckpointID, or the thread's latest when it is
// empty — mirroring Python's `graph.get_state(config)`. It requires a
// checkpointer (see WithCheckpointer).
func (g *CompiledGraph) GetState(ctx context.Context, cfg checkpoint.Config) (StateSnapshot, error) {
	if g.checkpointer == nil {
		return StateSnapshot{}, fmt.Errorf("graph: GetState requires a checkpointer (see WithCheckpointer)")
	}
	tup, err := g.checkpointer.GetTuple(ctx, cfg)
	if err != nil {
		return StateSnapshot{}, fmt.Errorf("graph: GetState: %w", err)
	}
	if tup == nil {
		if cfg.CheckpointID != "" {
			return StateSnapshot{}, fmt.Errorf("graph: no checkpoint %q found for thread %q", cfg.CheckpointID, cfg.ThreadID)
		}
		return StateSnapshot{}, fmt.Errorf("graph: no checkpoint found for thread %q", cfg.ThreadID)
	}
	snap := g.snapshotFromTuple(tup)
	// Reconstruct delta channels that used sentinel-only storage (absent from
	// ChannelValues) by walking the parent chain for the nearest snapshot blob
	// and ancestor writes.
	g.reconstructDeltaChannels(ctx, tup, snap.Values)
	// Resolve transcript pointers to the message lists they read as
	// (#10097 — every reader of saved state goes through the transcript
	// branch of Python's channels_from_checkpoint).
	if err := g.resolveTranscriptValues(ctx, tup, snap.Values); err != nil {
		return StateSnapshot{}, err
	}
	return snap, nil
}

// GetStateHistory returns the thread's checkpoint history as snapshots,
// newest first, filtered by opts, mirroring Python's
// `graph.get_state_history(config)`. It requires a checkpointer.
//
// Limitation (D3): after a time-travel fork, the history mixes both branches
// (Saver.List is ID-ordered, not branch-aware); each snapshot's ParentConfig
// chain still identifies its actual branch.
func (g *CompiledGraph) GetStateHistory(ctx context.Context, cfg checkpoint.Config, opts checkpoint.ListOptions) ([]StateSnapshot, error) {
	if g.checkpointer == nil {
		return nil, fmt.Errorf("graph: GetStateHistory requires a checkpointer (see WithCheckpointer)")
	}
	tuples, err := g.checkpointer.List(ctx, cfg, opts)
	if err != nil {
		return nil, fmt.Errorf("graph: GetStateHistory: %w", err)
	}
	snaps := make([]StateSnapshot, len(tuples))
	for i := range tuples {
		snaps[i] = g.snapshotFromTuple(&tuples[i])
		g.reconstructDeltaChannels(ctx, &tuples[i], snaps[i].Values)
		// Resolve transcript pointers to their message lists (#10097).
		if err := g.resolveTranscriptValues(ctx, &tuples[i], snaps[i].Values); err != nil {
			return nil, err
		}
	}
	return snaps, nil
}

// UpdateState applies values to the checkpoint identified by cfg as a single
// write batch attributed to asNode, then saves the result as a new checkpoint
// with Metadata.Source "update", mirroring Python's
// `graph.update_state(config, values, as_node)`. The new checkpoint's Next is
// re-resolved from asNode's static/conditional edges against the updated
// state, and its ParentConfig points at the checkpoint it builds on (D3). The
// returned Config selects the new checkpoint, which is now the thread's
// latest (a subsequent nil-input invoke resumes from it).
//
// asNode must name a registered node; it may be left empty only when the
// graph has exactly one node, in which case the update is attributed to it.
// UpdateState requires a checkpointer (see WithCheckpointer).
func (g *CompiledGraph) UpdateState(ctx context.Context, cfg checkpoint.Config, values map[string]any, asNode string) (checkpoint.Config, error) {
	if g.checkpointer == nil {
		return checkpoint.Config{}, fmt.Errorf("graph: UpdateState requires a checkpointer (see WithCheckpointer)")
	}
	if asNode == "" {
		if len(g.nodes) != 1 {
			return checkpoint.Config{}, fmt.Errorf("graph: UpdateState requires asNode (graph has %d nodes)", len(g.nodes))
		}
		for name := range g.nodes {
			asNode = name
		}
	}
	if _, ok := g.nodes[asNode]; !ok {
		return checkpoint.Config{}, fmt.Errorf("graph: UpdateState: unknown node %q", asNode)
	}
	tup, err := g.checkpointer.GetTuple(ctx, cfg)
	if err != nil {
		return checkpoint.Config{}, fmt.Errorf("graph: UpdateState: %w", err)
	}
	if tup == nil {
		if cfg.CheckpointID != "" {
			return checkpoint.Config{}, fmt.Errorf("graph: no checkpoint %q found for thread %q", cfg.CheckpointID, cfg.ThreadID)
		}
		return checkpoint.Config{}, fmt.Errorf("graph: no checkpoint found for thread %q", cfg.ThreadID)
	}

	rs := newRunState(g.channelProtos)
	rs.restore(tup.Checkpoint)
	rs.step = tup.Metadata.Step
	// Restore transcript channels from the stored pointers (#10097): the
	// write is relative to the checkpoint it applies to, and an update on an
	// earlier checkpoint forks instead of changing what later checkpoints
	// read.
	if err := g.hydrateTranscriptChannels(ctx, tup, rs); err != nil {
		return checkpoint.Config{}, err
	}
	// Seed deltaCounters from the loaded checkpoint so the update checkpoint's
	// counter advancement continues the per-channel cadence (S3). (For
	// Source=="update" saveCheckpoint force-snapshots all available delta
	// channels, so the advanced counters end up zeroed in the saved metadata —
	// but the advancement still runs for parity with the loop path.)
	rs.deltaCounters = maps.Clone(tup.Metadata.CountersSinceDeltaSnapshot)
	// Hydrate sentinel delta channels from the ancestor history before the
	// update applies, so an update writing a delta key snapshots the
	// accumulated value plus the update, and an untouched delta key survives
	// into the update checkpoint (Python #9165/#9142).
	g.hydrateDeltaChannels(ctx, tup, rs, nil)
	// #9275: stamp message IDs onto the values BEFORE the update applies, so
	// the force-snapshot persists (and GetState replays) the IDs this update
	// reads — Python's update_state stamps the writes it then applies. The
	// caller's map and messages are never mutated.
	values = g.ensureMessageIDs(values)
	if _, err := rs.applyWrites([]taskWrites{{node: asNode, update: values}}); err != nil {
		return checkpoint.Config{}, err
	}
	// applyWrites records the writer task's pre-write view as versions-seen
	// for EVERY channel (Go's whole-map copy), but Python's update_state
	// writer task triggers on [INTERRUPT] only (main.py builds
	// PregelTaskWrites(..., [INTERRUPT])) — an arm restored from the
	// checkpoint was never seen by this synthetic task, so undo the copy for
	// deferred arm channels or the finish broadcast below would treat the
	// restored arms as already-dispatched and drop them from Next.
	for node := range g.deferred {
		if rs.seen[asNode] != nil {
			delete(rs.seen[asNode], branchKeyFor(node))
		}
	}
	dests, err := g.staticNext(ctx, asNode, rs.snapshot())
	if err != nil {
		return checkpoint.Config{}, err
	}
	// Defer routing parity with the run loop: a deferred successor of asNode
	// arms instead of being planned, and when the update leaves no regular
	// successor the finish broadcast fires inside the update's apply_writes
	// too (Python's update_state runs as_node's writers through the same
	// apply_writes, pregel/_algo.py:336-343) — so armed deferred nodes,
	// including arms held from earlier supersteps, land in the update
	// checkpoint's Next exactly where a resumed run would dispatch them.
	dests, err = g.routeNext(rs, dests)
	if err != nil {
		return checkpoint.Config{}, err
	}
	if !hasRegularTasks(dests) {
		rs.finishChannels()
		dests = append(dests, g.deferFlush(rs)...)
	}
	// Save into the SAME namespace the tuple was read from (a subgraph-
	// namespace update must not leak into the root namespace), and carry
	// Metadata.Parents forward so the update checkpoint keeps the cross-graph
	// position links of the checkpoint it builds on. S6: the update checkpoint
	// steps past the checkpoint it builds on (Python main.py:1734).
	md := checkpoint.Metadata{Source: "update", Step: tup.Metadata.Step + 1, Parents: tup.Metadata.Parents}
	// UpdateState always persists synchronously (not subject to async/exit
	// durability — it's a manual operation outside the invoke loop).
	updateSink := newCheckpointSink(g.checkpointer, DurabilitySync, ctx, tup, rs)
	return g.saveCheckpoint(ctx,
		updateSink,
		Options{ThreadID: cfg.ThreadID, checkpointNS: cfg.CheckpointNS}, rs, tup.Config,
		md, plannedTasks(dests), false, nil)
}

// BulkUpdateState applies a sequence of state-update supersteps to the
// checkpoint identified by cfg and returns the Config of the final resulting
// checkpoint, mirroring Python's `graph.bulk_update_state(config, supersteps)`.
// Each superstep is a list of BulkUpdate entries applied sequentially: every
// update delegates to UpdateState with its Values/AsNode pair, and the Config
// returned by one update feeds the next, so the checkpoint is stepped forward
// once per update.
//
// BulkUpdate.TaskID is reserved (mirroring Python's optional `task_id`, which
// is secondary to the values/as_node pair): the single-update UpdateState path
// does not yet support task-path pending writes, so TaskID is accepted but not
// used.
//
// BulkUpdateState requires a checkpointer (see WithCheckpointer) and at least
// one non-empty superstep.
func (g *CompiledGraph) BulkUpdateState(ctx context.Context, cfg checkpoint.Config, supersteps [][]BulkUpdate) (checkpoint.Config, error) {
	if g.checkpointer == nil {
		return checkpoint.Config{}, fmt.Errorf("graph: BulkUpdateState requires a checkpointer (see WithCheckpointer)")
	}
	if len(supersteps) == 0 {
		return checkpoint.Config{}, fmt.Errorf("graph: BulkUpdateState: no supersteps provided")
	}
	for _, superstep := range supersteps {
		if len(superstep) == 0 {
			return checkpoint.Config{}, fmt.Errorf("graph: BulkUpdateState: no updates provided")
		}
	}

	curCfg := cfg
	for _, superstep := range supersteps {
		for _, u := range superstep {
			next, err := g.UpdateState(ctx, curCfg, u.Values, u.AsNode)
			if err != nil {
				return checkpoint.Config{}, err
			}
			curCfg = next
		}
	}
	return curCfg, nil
}

// snapshotFromTuple projects a checkpoint tuple into its StateSnapshot view:
// the channel values (minus join barrier channels — control plane, excluded
// from Python's output_keys as well), the planned next nodes, and any pending
// interrupts (reconstructed from ReservedInterrupt pending writes). Delta
// snapshot blobs stored in ChannelValues are unwrapped to their inner values.
func (g *CompiledGraph) snapshotFromTuple(tup *checkpoint.Tuple) StateSnapshot {
	values := maps.Clone(tup.Checkpoint.ChannelValues)
	if values == nil {
		// A checkpoint whose channel values round-tripped through a
		// persistent saver as an empty (or omitted) map decodes to nil;
		// Values must stay assignable for delta reconstruction below.
		values = map[string]any{}
	}
	for key, val := range values {
		if isControlKey(g.channelProtos, key) {
			delete(values, key)
			continue
		}
		// Unwrap delta snapshot blobs into their plain values.
		if unwrapped, ok := channels.UnwrapDeltaSnapshot(val); ok {
			values[key] = unwrapped
		}
	}
	next := make([]string, 0, len(tup.Checkpoint.Next))
	tasks := make([]SnapshotTask, 0, len(tup.Checkpoint.Next))
	for _, pt := range tup.Checkpoint.Next {
		next = append(next, pt.Node)
		tasks = append(tasks, snapshotTask(pt, tup.PendingWrites))
	}
	return StateSnapshot{
		Values:       values,
		Next:         next,
		Config:       tup.Config,
		Metadata:     tup.Metadata,
		CreatedAt:    tup.Checkpoint.TS,
		ParentConfig: tup.ParentConfig,
		Interrupts:   interruptsFromWrites(tup.PendingWrites),
		Tasks:        tasks,
	}
}

// snapshotTask projects one planned task plus its pending-write attachments
// into a SnapshotTask, mirroring the per-task interrupt collection of
// Python's tasks_w_writes (pregel/debug.py:231-236). Interrupt writes match
// the task by planned ID (in-node interrupts, persistInterruptAndResume) or
// — for interrupt_before/after pauses — by NODE NAME, which the boundary
// path uses as the write's task ID (persistInterrupts, resume.go:57-66).
func snapshotTask(pt checkpoint.PlannedTask, writes []checkpoint.Write) SnapshotTask {
	st := SnapshotTask{ID: pt.ID, Name: pt.Node}
	for _, w := range writes {
		if w.TaskID != pt.ID && w.TaskID != pt.Node {
			continue
		}
		if st.Path == "" {
			st.Path = w.TaskPath
		}
		if w.Channel == checkpoint.ReservedInterrupt {
			st.Interrupts = append(st.Interrupts, interruptsFromWrite(w.Value)...)
		}
	}
	return st
}

// reconstructDeltaChannels fills in delta channels that used sentinel-only
// storage (absent from ChannelValues) by walking the checkpoint parent chain.
// For each registered delta channel absent from values, it walks ancestors
// (following ParentConfig) collecting PendingWrites for that channel and
// looking for the nearest snapshot blob. The snapshot blob (or plain value)
// becomes the seed; collected writes are replayed on top via the channel's
// ReplayWrites method.
//
// This mirrors Python's BaseCheckpointSaver.get_delta_channel_history ancestor
// walk and lives in the read path (GetState/GetStateHistory). The writes it
// replays are persisted by the normal executor loop: each completed task's
// writes are anchored on the loop checkpoint that observed them
// (graph/graph.go's checkpointing block after the superstep commit, via
// checkpointSink.putWrites), matching Python pregel's per-task put_writes.
func (g *CompiledGraph) reconstructDeltaChannels(ctx context.Context, tup *checkpoint.Tuple, values map[string]any) {
	present := func(key string) bool { _, ok := values[key]; return ok }
	for key, channel := range g.rebuildDeltaChannels(ctx, tup, g.walkKeys(g.channelProtos, tup.Checkpoint.ChannelVersions, present), nil) {
		if v, err := channel.Get(); err == nil {
			values[key] = v
		}
	}
}

// hydrateDeltaChannels reconstructs sentinel delta channels into the run
// state rs from the ancestor history of tup, so resumed/new-turn/update runs
// continue the accumulated value instead of starting from empty (Python
// langgraph hydrates delta channels on every state-restore path — #8548,
// #9170, #9165). Channels absent from history stay absent.
//
// skipTaskIDs (resume only) names tasks whose writes on tup ITSELF are
// excluded from the seed: the resumed run re-applies them via
// planResume.replayWrites, so seeding them here would double-count
// (Python #9114). nil includes every write.
func (g *CompiledGraph) hydrateDeltaChannels(ctx context.Context, tup *checkpoint.Tuple, rs *runState, skipTaskIDs map[string]bool) {
	present := func(key string) bool { _, ok := rs.channels[key]; return ok }
	maps.Copy(rs.channels, g.rebuildDeltaChannels(ctx, tup, g.walkKeys(g.channelProtos, tup.Checkpoint.ChannelVersions, present), skipTaskIDs))
}

// walkKeys returns the registered channel keys absent from the starting view
// whose reconstruction needs the ancestor walk (#9302 mirrors Python's
// _delta_channels_to_replay):
//
//   - a DeltaChannel with nothing stored here always walks (the
//     never-written filter inside rebuildDeltaChannels bounds it);
//   - a plain BinaryOperator reducer with a recorded version but nothing
//     stored was written as a DeltaChannel before its annotation changed:
//     a BinaryOperator stores its value at every version, so one with a
//     version and no value is an ex-delta sentinel and is rebuilt the same
//     way. The version must be recorded strictly — a plain field that was
//     never written reads empty, not walked. A TranscriptChannel stores a
//     pointer, so the same shape marks a thread it no longer points at
//     (#10221).
//
// present reports whether the starting view (GetState's projected values, or
// the channels a run state already materialized) already carries the key.
func (g *CompiledGraph) walkKeys(protos map[string]channels.Channel, versions map[string]int64, present func(string) bool) []string {
	var keys []string
	for key, proto := range protos {
		if present(key) {
			continue
		}
		if channels.IsDelta(proto) {
			keys = append(keys, key)
			continue
		}
		if channels.IsBinaryOperator(proto) || channels.IsTranscript(proto) {
			if _, everWritten := versions[key]; everWritten {
				keys = append(keys, key)
			}
		}
	}
	return keys
}

// rebuildDeltaChannels walks tup's ancestor chain and returns the
// reconstructed delta channel OBJECTS for the given keys (seeded from the
// nearest snapshot blob or plain value, then replayed with every collected
// pending write, oldest first). Keys that never resolve to an available
// value are omitted from the result. skipTaskIDs (see hydrateDeltaChannels)
// filters only tup's OWN pending writes; ancestors' writes always count.
func (g *CompiledGraph) rebuildDeltaChannels(ctx context.Context, tup *checkpoint.Tuple, deltaKeys []string, skipTaskIDs map[string]bool) map[string]channels.Channel {
	if len(deltaKeys) == 0 {
		return nil
	}
	// Never-written short-circuit (Python langgraph #9141): ChannelVersions
	// carries a key for every channel ever written and is copied forward
	// through every checkpoint, so a delta key absent from the loaded
	// checkpoint's versions was never written anywhere in its ancestry —
	// no history walk can resolve it. The filter only applies when versions
	// are present: executor-produced checkpoints always carry versions for
	// written channels, but synthetic tuples (and migration data) may pair
	// writes with an empty versions map, and those must still walk. An
	// exit-mode stub (Source "input", Step -2, no versions) is the one
	// executor-produced empty-versions shape: its accumulated writes are
	// anchors for the run's final checkpoint, not state — when the flush
	// failed and the stub is the thread's latest, it must read EMPTY
	// (Python's walk requires the key in the starting checkpoint's
	// channel_versions), so the filter applies to it too (#9235).
	if len(tup.Checkpoint.ChannelVersions) > 0 || isExitStubTuple(tup) {
		writable := deltaKeys[:0]
		for _, key := range deltaKeys {
			if _, everWritten := tup.Checkpoint.ChannelVersions[key]; everWritten {
				writable = append(writable, key)
			}
		}
		deltaKeys = writable
		if len(deltaKeys) == 0 {
			return nil
		}
	}
	// Walk the parent chain. For each delta channel, collect pending writes
	// (reversed — oldest first) and look for a snapshot blob seed.
	collected := make(map[string][]any, len(deltaKeys))
	seeded := make(map[string]any, len(deltaKeys))
	remaining := make(map[string]bool, len(deltaKeys))
	for _, k := range deltaKeys {
		remaining[k] = true
	}

	// Also check the current tuple's pending writes (interrupt-path writes).
	collectDeltaWrites(tup.PendingWrites, deltaKeys, skipTaskIDs, collected, remaining)

	cursor := tup.ParentConfig
	for cursor != nil && cursor.CheckpointID != "" && len(remaining) > 0 {
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		ancestor, err := g.checkpointer.GetTuple(ctx, *cursor)
		if err != nil || ancestor == nil {
			break
		}
		// Check for a snapshot blob or plain value in this ancestor's
		// ChannelValues BEFORE collecting its pending writes: writes anchor
		// on the checkpoint that observed them, whose values already fold
		// them in, so an ancestor that carries a value for a channel subsumes
		// that superstep's writes for it — collecting both would replay the
		// superstep twice (a cadence-snapshot checkpoint and #9235's
		// blob-with-pending-writes shapes both hit this).
		for _, key := range deltaKeys {
			if !remaining[key] {
				continue
			}
			if raw, ok := ancestor.Checkpoint.ChannelValues[key]; ok {
				if ref, isRef := checkpoint.AsTranscriptRef(raw); isRef {
					// A thread whose channel was a TranscriptChannel before:
					// the pointer resolves to the transcript's entry values
					// (#10221 — "when the delta history walk reaches a
					// transcript pointer"). A read failure leaves the key
					// unseeded and the walk going (the ancestor GetTuple
					// failure above degrades the same way).
					if tr, err := g.checkpointer.GetTranscript(ctx, ancestor.Config, ref); err == nil {
						seeded[key] = transcriptEntryValues(tr)
						delete(remaining, key)
					}
				} else if unwrapped, isSnap := channels.UnwrapDeltaSnapshot(raw); isSnap {
					seeded[key] = unwrapped
					delete(remaining, key)
				} else {
					seeded[key] = raw // plain-value seed (migration)
					delete(remaining, key)
				}
			}
		}
		// Collect writes from this ancestor (reversed: pending writes are
		// stored oldest-first; the walk is newest-to-oldest, so prepend).
		collectDeltaWrites(ancestor.PendingWrites, deltaKeys, nil, collected, remaining)
		cursor = ancestor.ParentConfig
	}

	out := make(map[string]channels.Channel, len(deltaKeys))
	// Reconstruct each channel from seed + collected writes.
	for _, key := range deltaKeys {
		proto := g.channelProtos[key]
		var seed any
		hasSeed := false
		if s, ok := seeded[key]; ok {
			seed, hasSeed = s, true
		}
		ch := proto.FromCheckpoint(nil)
		if hasSeed {
			ch = proto.FromCheckpoint(seed)
		} else if channels.IsTranscript(proto) {
			// A thread written as a DeltaChannel stays a plain list (#10221):
			// the empty-list seed restores the channel in plain mode, so it
			// never writes a transcript holding all its history.
			ch = proto.FromCheckpoint([]messages.Message{})
		}
		// Replay collected writes (oldest-to-newest). collectDeltaWrites
		// already stored them in arrival order (oldest first within each
		// checkpoint, but across checkpoints they are newest-checkpoint-first
		// since we walk backward — reverse to get oldest-first).
		writes := collected[key]
		if len(writes) > 0 {
			// Reverse: we walked newest-to-oldest, so writes are in reverse
			// chronological order.
			slices.Reverse(writes)
			if d, ok := channels.AsDelta(ch); ok {
				d.ReplayWrites(writes)
			} else {
				// A plain reducer (an ex-DeltaChannel, #9302): one Update per
				// write — the writes span many supersteps, and a single
				// batched call would reject a second Overwrite and drop the
				// writes after one. On a reducer error, keep the last good
				// value (deliberate hardening — Python propagates the error;
				// mirrors DeltaChannel.ReplayWrites keeping its base).
				for _, w := range writes {
					if _, err := ch.Update([]any{w}); err != nil {
						break
					}
				}
			}
		}
		if ch.IsAvailable() {
			out[key] = ch
		}
	}
	return out
}

// isExitStubTuple reports whether tup is an exit-mode flush anchor stub
// (flushExit's no-parent anchor: Source "input", Step -2). Such a stub holds
// no channel state of its own — its pending writes are anchors for the run's
// deferred final checkpoint — so when it is the walk's starting tuple those
// writes must not reconstruct state (#9235; mirrors Python's walk gate, which
// requires the channel key in the starting checkpoint's channel_versions).
func isExitStubTuple(tup *checkpoint.Tuple) bool {
	return tup.Metadata.Source == "input" && tup.Metadata.Step == -2 && len(tup.Checkpoint.ChannelVersions) == 0
}

// collectDeltaWrites scans writes for entries targeting any of the delta
// channel keys, appending their values to the corresponding collected slice.
// skipTaskIDs (nil = keep all) drops the named tasks' writes — used to keep
// a resumed run's replayed siblings' writes out of the hydration seed.
func collectDeltaWrites(writes []checkpoint.Write, deltaKeys []string, skipTaskIDs map[string]bool, collected map[string][]any, remaining map[string]bool) {
	for _, key := range deltaKeys {
		if !remaining[key] {
			continue
		}
		for _, w := range slices.Backward(writes) {
			if skipTaskIDs != nil && skipTaskIDs[w.TaskID] {
				continue
			}
			if w.Channel == key {
				collected[key] = append(collected[key], w.Value)
			}
		}
	}
}
