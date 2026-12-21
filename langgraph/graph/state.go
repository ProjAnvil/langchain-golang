package graph

import (
	"fmt"
	"maps"
	"slices"

	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// inputNodeName attributes the initial/new-turn input write batch in the
// VersionsSeen bookkeeping, standing in for Python's INPUT pseudo-task.
const inputNodeName = "__input__"

// taskWrites is one task's state writes for a single superstep: node names
// the task for VersionsSeen bookkeeping and update is the partial state
// update the task produced (nil when the task wrote nothing).
type taskWrites struct {
	node   string
	update map[string]any
}

// runState is the executor's channel-backed working state for one run: one
// channels.Channel per state key, the last version written to each channel,
// per-node versions-seen bookkeeping, and the current superstep number
// (-1 before the first superstep commits, mirroring Python's step counter).
type runState struct {
	protos            map[string]channels.Channel
	channels          map[string]channels.Channel
	versions          map[string]int64
	seen              map[string]map[string]int64
	step              int
	deltaCounters     map[string][2]int // counters_since_delta_snapshot; nil if no delta channels
	deltaOverwriteChs map[string]bool   // delta channels with Overwrite since last snapshot
	updatedChannels   map[string]bool   // channels bumped this superstep
}

func newRunState(protos map[string]channels.Channel) *runState {
	return &runState{
		protos:   protos,
		channels: map[string]channels.Channel{},
		versions: map[string]int64{},
		seen:     map[string]map[string]int64{},
		step:     -1,
	}
}

// protoFor returns the registered channel prototype for key, defaulting to a
// LastValue channel for unregistered keys.
func (rs *runState) protoFor(key string) channels.Channel {
	if p, ok := rs.protos[key]; ok {
		return p
	}
	return channels.NewLastValue()
}

// channelFor returns the channel for key, creating a fresh one from the
// key's prototype on first use.
func (rs *runState) channelFor(key string) channels.Channel {
	if ch, ok := rs.channels[key]; ok {
		return ch
	}
	ch := rs.protoFor(key).FromCheckpoint(nil)
	rs.channels[key] = ch
	return ch
}

// restore replaces the working state with a checkpoint's channel values and
// version bookkeeping, rebuilding each channel through its prototype.
func (rs *runState) restore(cp checkpoint.Checkpoint) {
	rs.channels = make(map[string]channels.Channel, len(cp.ChannelValues))
	for key, value := range cp.ChannelValues {
		rs.channels[key] = rs.protoFor(key).FromCheckpoint(value)
	}
	rs.versions = maps.Clone(cp.ChannelVersions)
	if rs.versions == nil {
		// Savers that JSON-encode the checkpoint (sqlite/postgres) decode an
		// empty ChannelVersions map as nil (`omitempty` drops it); applyWrites
		// assigns into rs.versions, so restore must guarantee a non-nil map.
		rs.versions = map[string]int64{}
	}
	rs.seen = cloneSeen(cp.VersionsSeen)
}

// snapshot returns the externally visible graph state: the current value of
// every available channel, minus control-plane channels (join barriers and
// deferred-node arm channels; Python likewise excludes join keys and
// branch:to:* channels from output_keys). Keys whose channel is empty
// (never written, or expired) are absent.
func (rs *runState) snapshot() map[string]any {
	out := make(map[string]any, len(rs.channels))
	for key, ch := range rs.channels {
		if isControlKey(rs.protos, key) {
			continue
		}
		if v, err := ch.Get(); err == nil {
			out[key] = v
		}
	}
	return out
}

// channelValues returns the per-channel serializable snapshots stored in a
// checkpoint's ChannelValues, omitting empty channels.
func (rs *runState) channelValues() map[string]any {
	out := make(map[string]any, len(rs.channels))
	for key, ch := range rs.channels {
		if v, ok := ch.Checkpoint(); ok {
			out[key] = v
		}
	}
	return out
}

// checkpointValues returns per-channel values for checkpoint storage. Delta
// channels in channelsToSnapshot write a SnapshotBlob; other delta channels are
// omitted (sentinel). Non-delta channels use Checkpoint() as before. Mirrors
// Python's create_checkpoint channel_values assembly (_checkpoint.py:170-205).
func (rs *runState) checkpointValues(channelsToSnapshot map[string]bool) map[string]any {
	out := make(map[string]any, len(rs.channels))
	for key, ch := range rs.channels {
		if channelsToSnapshot != nil && channelsToSnapshot[key] {
			if d, ok := channels.AsDelta(ch); ok && d.IsAvailable() {
				if blob, ok := d.SnapshotBlob(); ok {
					out[key] = blob
				}
			}
			continue
		}
		if _, ok := channels.AsDelta(ch); ok {
			continue // sentinel — omit non-snapshot delta channel
		}
		if v, ok := ch.Checkpoint(); ok {
			out[key] = v
		}
	}
	return out
}

// deltaRepairSnapshots returns the forced-snapshot payload for a checkpoint
// put: a SnapshotBlob for every available delta channel, keyed by channel
// name (nil when the run has no available delta channel). It is computed from
// live channel state at put time and carried with the put so that, if one of
// the checkpoint's delta writes later fails, the checkpoint can be re-put
// with these blobs materialized — the failed write's effect is already folded
// into the channel value, so the repaired checkpoint reads complete without
// the write that never landed (#9235; see checkpointSink.repairPut).
//
// exclude names channels suppressed by THIS pause save (see saveCheckpoint):
// their anchored pause writes postdate the checkpoint's values, so the blob —
// computed from the same pre-write live state — would not fold them in, and
// materializing it would strand every landed write (the ancestor walk stops
// at a stored value). Suppressed channels stay sentinel in the repair too;
// the walk then reconstructs them from the writes that did land.
func (rs *runState) deltaRepairSnapshots(exclude map[string]bool) map[string]any {
	var out map[string]any
	for key, ch := range rs.channels {
		if exclude[key] {
			continue
		}
		d, ok := channels.AsDelta(ch)
		if !ok || !d.IsAvailable() {
			continue
		}
		blob, ok := d.SnapshotBlob()
		if !ok {
			continue
		}
		if out == nil {
			out = make(map[string]any, len(rs.channels))
		}
		out[key] = blob
	}
	return out
}

// applyWrites commits one superstep's writes to the channels, implementing
// Python's `apply_writes` algorithm (pregel/_algo.py):
//
//  1. Record each task's pre-write view of the channel versions
//     (versions_seen).
//  2. Compute ONE global next version: max(all channel versions) + 1.
//  3. Batch-update each written channel with its writes in deterministic
//     task order (sorted key order within one task's update); a channel
//     that reports a change is bumped to the shared next version.
//  4. Notify every untouched available channel of the step boundary with an
//     empty Update, which is how expiring channels (Ephemeral,
//     non-accumulating Topic) clear themselves; channels that change are
//     bumped to the shared next version as well.
//
// The bool result reports whether at least one NON-JOIN channel version was
// bumped; the stream emission layer gates `values` chunks on it (mirroring
// Python's `updated_channels ∩ output_keys` gate — join barrier channels are
// not in output_keys, so a superstep that only moved a barrier emits no
// values chunk). Join channels still get their version bump.
func (rs *runState) applyWrites(writes []taskWrites) (bool, error) {
	// updatedChannels records the channels bumped this superstep; reset per
	// call. deltaOverwriteChs is NOT reset here — it accumulates across
	// supersteps until a snapshot clears it (matching Python's
	// _delta_channels_with_overwrite, _loop.py:686-690).
	rs.updatedChannels = make(map[string]bool)

	for _, w := range writes {
		if rs.seen[w.node] == nil {
			rs.seen[w.node] = map[string]int64{}
		}
		maps.Copy(rs.seen[w.node], rs.versions)
	}

	var nextVersion int64 = 1
	for _, v := range rs.versions {
		if v >= nextVersion {
			nextVersion = v + 1
		}
	}

	// Group this superstep's writes per channel. Iterating the task slice
	// (never a map) keeps the fold order of multi-write channels
	// deterministic across runs.
	grouped := map[string][]any{}
	var writtenOrder []string
	for _, w := range writes {
		keys := slices.Sorted(maps.Keys(w.update))
		for _, k := range keys {
			if _, ok := grouped[k]; !ok {
				writtenOrder = append(writtenOrder, k)
			}
			grouped[k] = append(grouped[k], w.update[k])
		}
	}

	written := make(map[string]bool, len(grouped))
	anyChanged := false
	for _, key := range writtenOrder {
		changed, err := rs.channelFor(key).Update(grouped[key])
		if err != nil {
			return false, fmt.Errorf("graph: applying writes to key %q: %w", key, err)
		}
		written[key] = true
		if changed {
			rs.versions[key] = nextVersion
			rs.updatedChannels[key] = true
			if !isControlKey(rs.protos, key) {
				anyChanged = true
			}
		}
	}

	untouched := make([]string, 0, len(rs.channels))
	for key, ch := range rs.channels {
		if !written[key] && ch.IsAvailable() {
			untouched = append(untouched, key)
		}
	}
	slices.Sort(untouched)
	for _, key := range untouched {
		changed, err := rs.channels[key].Update(nil)
		if err != nil {
			return false, fmt.Errorf("graph: step-boundary update for key %q: %w", key, err)
		}
		if changed {
			rs.versions[key] = nextVersion
			rs.updatedChannels[key] = true
			if !isControlKey(rs.protos, key) {
				anyChanged = true
			}
		}
	}

	// Track delta channels that received an Overwrite (force snapshot on the
	// next checkpoint). Mirrors Python _loop.py:686-690. This set accumulates
	// across supersteps until a checkpoint clears it.
	for _, w := range writes {
		for key, v := range w.update {
			if _, ok := channels.AsOverwrite(v); !ok {
				continue
			}
			if _, isDelta := channels.AsDelta(rs.channels[key]); isDelta {
				if rs.deltaOverwriteChs == nil {
					rs.deltaOverwriteChs = make(map[string]bool)
				}
				rs.deltaOverwriteChs[key] = true
			}
		}
	}
	return anyChanged, nil
}

// isControlKey reports whether key is executor-owned control-plane state: a
// join barrier (channels.Barrier, Python's NamedBarrierValue) or a deferred
// node's finish-gated arm channel (branch:to:<node>, a LastValueAfterFinish
// — recognized structurally by its Finish hook, the same assertion the
// executor uses to broadcast finish). Like join keys, arm channels are
// hidden from every user-visible state view (snapshots, node inputs, stream
// chunks, GetState values) while their state still persists in checkpoints
// (channelValues does not filter).
func isControlKey(protos map[string]channels.Channel, key string) bool {
	proto := protos[key]
	if proto == nil {
		return false
	}
	if _, ok := proto.(*channels.Barrier); ok {
		return true
	}
	_, ok := proto.(interface{ Finish() bool })
	return ok
}

// armDeferred writes one deferred destination's arm (its branch:to:<node>
// channel, Python's branch:to: write from the predecessor's writers,
// graph/state.py:1558-1564): the value is stored but NOT available — Python's
// LastValueAfterFinish keeps finished=False until the run's finish broadcast.
// Repeat arms coalesce (last write wins) and the version bumps so a resume's
// trigger bookkeeping (versions vs versions-seen) stays consistent.
func (rs *runState) armDeferred(key string) error {
	ch := rs.channelFor(key)
	changed, err := ch.Update([]any{types.START})
	if err != nil {
		return fmt.Errorf("graph: arming deferred node channel %q: %w", key, err)
	}
	if !changed {
		return nil
	}
	var nextVersion int64 = 1
	for _, v := range rs.versions {
		if v >= nextVersion {
			nextVersion = v + 1
		}
	}
	rs.versions[key] = nextVersion
	return nil
}

// finishChannels broadcasts the end-of-run finish to every finish-gated
// channel (Python's apply_writes tail, pregel/_algo.py:336-343: "If this is
// (tentatively) the last superstep, notify all channels of finish"). A
// LastValueAfterFinish arm channel holding a value flips to available, which
// is what dispatches the armed deferred node in the next superstep. Version
// bumps follow Python (each finished channel advances to next_version so
// versions-seen bookkeeping sees the trigger as fresh).
func (rs *runState) finishChannels() {
	var nextVersion int64 = 1
	for _, v := range rs.versions {
		if v >= nextVersion {
			nextVersion = v + 1
		}
	}
	for _, key := range slices.Sorted(maps.Keys(rs.channels)) {
		fin, ok := rs.channels[key].(interface{ Finish() bool })
		if !ok {
			continue
		}
		if fin.Finish() {
			rs.versions[key] = nextVersion
		}
	}
}

func cloneSeen(seen map[string]map[string]int64) map[string]map[string]int64 {
	out := make(map[string]map[string]int64, len(seen))
	for node, versions := range seen {
		out[node] = maps.Clone(versions)
	}
	return out
}
