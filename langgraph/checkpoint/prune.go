package checkpoint

import "fmt"

// PruneOption tunes a Prune call. Upstream 0.7.0 extended prune with a
// keep_last override (langgraph_redis langgraph/checkpoint/redis/__init__.py:1690
// `keep_last: Optional[int] = None`, resolved by
// BaseRedisSaver._resolve_prune_keep_last, redis/base.py:1222-1246): the
// number of most-recent checkpoints retained PER NAMESPACE, taking precedence
// over the strategy when provided, with 0 meaning "remove all" and a
// negative value rejected. Go's Saver.Prune cannot grow a required parameter
// without breaking implementors, so the override rides on the existing call
// as a variadic option — existing Prune(ctx, ids, strategy) calls compile
// unchanged, and PruneKeepLatest with no option is exactly keep_last=1
// (keep_last=None resolving to 1 for the keep_latest strategy upstream).
//
// The bare-string thread_ids check of _resolve_prune_keep_last
// (redis/base.py:1230-1233) has no Go counterpart: Go's []string cannot
// confound a scalar.
type PruneOption func(*pruneSettings)

// pruneSettings is the mutable target of PruneOption values.
type pruneSettings struct {
	keepLast    int
	keepLastSet bool
}

// WithKeepLast overrides the per-namespace retention count of Prune: the
// keep_last most-recent checkpoints per namespace survive, DeltaChannel
// support ancestors included (keep_last is not a strict storage cap —
// reconstruction dependencies can keep more, up to the whole chain, per the
// upstream docstring, redis/__init__.py:1722-1726). keep_last=0 removes all
// checkpoints of the threads (writes included) regardless of strategy;
// keep_last takes precedence over the strategy when provided (upstream:
// "When provided, takes precedence over strategy", redis/__init__.py:1722-
// 1724 — including over PruneDeleteAll, so DeleteAll + WithKeepLast(2) keeps
// the two newest per namespace). A negative value fails the Prune call.
func WithKeepLast(n int) PruneOption {
	return func(s *pruneSettings) { s.keepLast, s.keepLastSet = n, true }
}

// ResolvePruneKeepLast validates a Prune call's strategy and options and
// returns the effective per-namespace retention count, porting Python's
// BaseRedisSaver._resolve_prune_keep_last
// (langgraph_redis/langgraph/checkpoint/redis/base.py:1222-1246): an unknown
// strategy or a negative keep_last is an error ("even with keep_last",
// redis/__init__.py:1733-1735), and the default is 0 for PruneDeleteAll and
// 1 for PruneKeepLatest. Every saver calls this first, so a rejecting call
// mutates nothing. 0 means "remove all checkpoints per namespace".
func ResolvePruneKeepLast(strategy PruneStrategy, opts []PruneOption) (int, error) {
	switch strategy {
	case PruneKeepLatest, PruneDeleteAll:
	default:
		return 0, fmt.Errorf("unknown prune strategy %q", strategy)
	}
	settings := pruneSettings{}
	for _, opt := range opts {
		if opt != nil {
			opt(&settings)
		}
	}
	if settings.keepLastSet {
		if settings.keepLast < 0 {
			return 0, fmt.Errorf("prune keep_last must be >= 0, got %d", settings.keepLast)
		}
		return settings.keepLast, nil
	}
	if strategy == PruneDeleteAll {
		return 0, nil
	}
	return 1, nil
}

// PruneNode is one checkpoint's prune-relevant summary for
// PruneAncestorsToKeep — the wire-shape-independent projection the
// memory/sqlite/redis savers build from their own storage (the postgres
// saver keeps its SQL-native implementation, postgres/prune.go
// deltaCheckpointsToKeep, which reads the same fields from its tables).
type PruneNode struct {
	// Parent is the checkpoint's parent checkpoint ID, "" for a chain root.
	Parent string
	// Inline names the channels this checkpoint stores a value for — the
	// keys of its ChannelValues. A DeltaChannel is inline ONLY at a snapshot
	// point (a {"type": "__delta_snapshot__", ...} envelope, written every
	// snapshot_frequency updates); between snapshots it is sentinel-only and
	// absent. Any inline entry counts, including a plain migration value and
	// (unlike the postgres blob model's JSON-null reading, base.py:265) a nil
	// one — Go's inline-model reconstruction (graph rebuildDeltaChannels)
	// seeds from any present key, so prune must protect exactly those.
	Inline []string
	// Written names the channels this checkpoint carries pending writes for
	// (PutWrites rows). Delta-channel reconstruction replays ancestor writes
	// (Python's get_delta_channel_history accumulating checkpoint_writes,
	// base/__init__.py:419-427), so a write-only ancestor is load-bearing.
	Written []string
	// Counters names the channels in the checkpoint's metadata
	// CountersSinceDeltaSnapshot — the executor's per-step record of which
	// DeltaChannels this graph carries (Go: checkpoint_sink.go stamps it on
	// every loop flush; Python postgres PRUNE_DELTA_CHANNELS_SQL reads the
	// same keys, base.py:184-212).
	Counters []string
	// NamesAll reports whether this checkpoint names every DeltaChannel it
	// stores no value for: a "loop" checkpoint does, an UpdateState one only
	// when it stamps counters — the Go analog of the pre-1.2.13 update_state
	// robustness branch (base.py:255-269, postgres prune.go pruneChainSQL's
	// names_all). Computed by the caller as Source == "loop" || Counters
	// non-empty.
	NamesAll bool
}

// PruneAncestorsToKeep ports the reference prune's ancestor-dependency walk
// (postgres/prune.go deltaCheckpointsToKeep, itself a port of Python
// _delta_checkpoints, libs/checkpoint-postgres base.py:360-394, extended to
// every saver by langgraph-redis 0.7.0 #224/#254): the checkpoints `head`
// (any retained one) reads its DeltaChannels from, newest first — up its
// ancestors, each channel's pending writes and stored values until every
// channel is seeded.
//
// It also walks past checkpoints that name none of the channels (the
// update_state robustness branch): everything down to the first checkpoint
// that names all of them is kept, so a counter-less update chain survives
// until the next run names the channels. Only UNREAD channels count for the
// written/stored test: once a channel's history is covered by an earlier
// (newer) seed, older checkpoints holding it can go.
//
// Visiting each checkpoint once makes a parent-link loop an error
// (langgraph-redis #252 raises ValueError "Cyclic checkpoint ancestry"
// before any keys for the thread are deleted, redis/__init__.py:1790-1795) —
// a divergence from the postgres saver, whose SQL walk ends the keep window
// silently at a loop (upstream libs/checkpoint-postgres test_prune.py:442
// pins that behavior there).
//
// channels is the namespace's DeltaChannel set (counters keys plus
// snapshot-envelope channels across the namespace's checkpoints — the
// inline-model reading of PRUNE_DELTA_CHANNELS_SQL). nodes must carry every
// checkpoint of the namespace. The returned IDs are in chain order (newest
// first), duplicates removed.
func PruneAncestorsToKeep(head string, channels []string, nodes map[string]PruneNode) ([]string, error) {
	// Per-checkpoint seed/write lookup, keyed like the postgres port's
	// cid+"\x00"+channel composite.
	stored := make(map[string]bool, len(nodes)*2)
	written := make(map[string]bool, len(nodes)*2)
	for id, node := range nodes {
		for _, ch := range node.Inline {
			stored[id+"\x00"+ch] = true
		}
		for _, ch := range node.Written {
			written[id+"\x00"+ch] = true
		}
	}

	unread := make(map[string]bool, len(channels))
	for _, ch := range channels {
		unread[ch] = true
	}
	var read []string
	unnamed := true
	cid := head
	visited := make(map[string]bool, len(nodes))
	for len(unread) > 0 || unnamed {
		node, ok := nodes[cid]
		if !ok {
			break // a missing parent, or the chain root
		}
		if visited[cid] {
			return nil, fmt.Errorf("cyclic checkpoint ancestry at %q", cid)
		}
		visited[cid] = true
		// The head reads a checkpoint when it still names nothing (the
		// unnamed prefix) or the checkpoint holds a write or stored value for
		// a channel not seeded yet — note only UNREAD channels count: once a
		// channel's history is covered by an earlier (newer) seed, older
		// checkpoints holding it go.
		used := unnamed
		if !used {
			for ch := range unread {
				if stored[cid+"\x00"+ch] || written[cid+"\x00"+ch] {
					used = true
					break
				}
			}
		}
		if used {
			read = append(read, cid)
		}
		for ch := range unread {
			if stored[cid+"\x00"+ch] {
				delete(unread, ch)
			}
		}
		unnamed = unnamed && !node.NamesAll
		cid = node.Parent
	}
	return read, nil
}

// DeltaSnapshotMarker is the discriminator a DeltaChannel snapshot carries in
// stored channel values: the JSON-native map
// {"type": "__delta_snapshot__", "value": ...} written by
// channels.DeltaChannel.SnapshotBlob (channels/delta.go:11 — Python's
// _DeltaSnapshot, langgraph/checkpoint/serde/types.py). The postgres saver
// reads the same marker from checkpoint_blobs blob content.
const DeltaSnapshotMarker = "__delta_snapshot__"

// IsDeltaSnapshotEnvelope reports whether v is a DeltaChannel snapshot
// envelope as stored in a checkpoint's ChannelValues: the JSON-native map
// form SnapshotBlob returns, or a serde round trip of it (the typed struct
// never reaches a saver's stored form; see channels/delta.go asDeltaSnapshot
// for the read-side twin). A user channel value that merely happens to be a
// map with this "type" key reads as a snapshot — the same false positive the
// postgres blob-content marker and Python's inline `true` marker accept.
func IsDeltaSnapshotEnvelope(v any) bool {
	m, ok := v.(map[string]any)
	if !ok {
		return false
	}
	if t, ok := m["type"].(string); !ok || t != DeltaSnapshotMarker {
		return false
	}
	_, ok = m["value"]
	return ok
}
