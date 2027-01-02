package redis

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	goredis "github.com/redis/go-redis/v9"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// reservedWriteIdx maps reserved channels to the negative write idx used in
// overwrite mode, approximating Python's WRITES_IDX_MAP
// `{ERROR: -1, SCHEDULED: -2, INTERRUPT: -3, RESUME: -4}`
// (`libs/checkpoint/langgraph/checkpoint/base/__init__.py:795`), exactly as
// the sqlite/postgres savers do: the Go runtime has no SCHEDULED counterpart,
// so the -2 slot stays empty. `__tasks__` is NOT in the map (Python parity):
// its writes take the positional idx, so several `__tasks__` writes in one
// batch each occupy their own slot and ALL survive.
var reservedWriteIdx = map[string]int{
	checkpoint.ReservedError:     -1,
	checkpoint.ReservedInterrupt: -3,
	checkpoint.ReservedResume:    -4,
}

// Saver is a checkpoint.Saver backed by Redis, the Go port of Python's
// langgraph-checkpoint-redis RedisSaver. It is safe for concurrent use (the
// go-redis client manages the connection pool).
//
// Unlike Python's saver it needs no Setup call: the storage model uses only
// plain Redis commands (hashes, strings, sorted sets), so there are no
// RediSearch indexes to create. See doc.go for the key layout and the
// documented divergences from Python.
type Saver struct {
	client        goredis.UniversalClient
	serde         checkpoint.Serializer
	ttl           time.Duration
	refreshOnRead bool
	ownsClient    bool
}

var _ checkpoint.Saver = (*Saver)(nil)

// Option configures a Saver.
type Option func(*Saver)

// WithTTL applies an expiration to every checkpoint, write, and ordering key
// the Saver writes (EXPIRE on Put/PutWrites), the Go counterpart of Python's
// `ttl={"default_ttl": minutes}` config. TTL application is best-effort,
// mirroring Python's expire_with_retry semantics: failures never fail the
// write itself. A non-positive ttl (the default) disables TTL management.
func WithTTL(ttl time.Duration) Option {
	return func(s *Saver) { s.ttl = ttl }
}

// WithRefreshOnRead re-applies the configured TTL to a checkpoint's keys
// whenever it is read (GetTuple/List), mirroring Python's
// `ttl={"refresh_on_read": True}` config. It is a no-op without WithTTL.
func WithRefreshOnRead(refresh bool) Option {
	return func(s *Saver) { s.refreshOnRead = refresh }
}

// New returns a Saver on client, persisting through serde. Both arguments
// are required; New panics on a nil client or nil serde (programmer error —
// Python's RedisSaver likewise cannot function without a connection). The
// caller keeps ownership of client; Close does not close it.
func New(client goredis.UniversalClient, serde checkpoint.Serializer, opts ...Option) *Saver {
	if client == nil {
		panic("redis: New requires a non-nil redis.UniversalClient")
	}
	if serde == nil {
		panic("redis: New requires a non-nil checkpoint.Serializer")
	}
	s := &Saver{client: client, serde: serde}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// NewFromConnString parses connString as a Redis URL (`redis://`,
// `rediss://`), verifies connectivity, and returns a Saver on the new
// client. The Saver owns the client; Close closes it.
func NewFromConnString(ctx context.Context, connString string, serde checkpoint.Serializer, opts ...Option) (*Saver, error) {
	cfg, err := goredis.ParseURL(connString)
	if err != nil {
		return nil, fmt.Errorf("redis saver: parse connection string: %w", err)
	}
	client := goredis.NewClient(cfg)
	if err := client.Ping(ctx).Err(); err != nil {
		_ = client.Close()
		return nil, fmt.Errorf("redis saver: connect: %w", err)
	}
	s := New(client, serde, opts...)
	s.ownsClient = true
	return s, nil
}

// Close closes the underlying client when the Saver owns it
// (NewFromConnString); for caller-supplied clients it is a no-op.
func (s *Saver) Close() error {
	if s.ownsClient {
		return s.client.Close()
	}
	return nil
}

// GetTuple implements checkpoint.Saver: the checkpoint identified by
// cfg.CheckpointID, or the latest (highest ID) for the thread/namespace when
// it is empty; (nil, nil) when no matching checkpoint exists.
func (s *Saver) GetTuple(ctx context.Context, cfg checkpoint.Config) (*checkpoint.Tuple, error) {
	id := cfg.CheckpointID
	if id == "" {
		ids, err := s.client.ZRevRange(ctx, zsetKey(cfg.ThreadID, cfg.CheckpointNS), 0, 0).Result()
		if err != nil {
			return nil, fmt.Errorf("redis: latest checkpoint for thread %q (ns %q): %w", cfg.ThreadID, cfg.CheckpointNS, err)
		}
		if len(ids) == 0 {
			return nil, nil
		}
		id = ids[0]
	}
	return s.loadTuple(ctx, cfg.ThreadID, cfg.CheckpointNS, id)
}

// List implements checkpoint.Saver: newest (highest checkpoint ID) first,
// restricted to IDs strictly before opts.Before and to metadata containing
// opts.Filter, capped by opts.Limit. Filtering happens in process and
// precedes the limit, mirroring Python's WHERE-before-LIMIT ordering.
func (s *Saver) List(ctx context.Context, cfg checkpoint.Config, opts checkpoint.ListOptions) ([]checkpoint.Tuple, error) {
	// All members share score 0, so ZREVRANGE returns them in reverse
	// lexicographic member order — newest checkpoint ID first, since
	// checkpoint.NewID makes lexicographic order match chronological order.
	ids, err := s.client.ZRevRange(ctx, zsetKey(cfg.ThreadID, cfg.CheckpointNS), 0, -1).Result()
	if err != nil {
		return nil, fmt.Errorf("redis: list thread %q (ns %q): %w", cfg.ThreadID, cfg.CheckpointNS, err)
	}
	out := make([]checkpoint.Tuple, 0, len(ids))
	for _, id := range ids {
		// The Before comparison is plain lexicographic ID order. Upstream
		// compares checkpoint_id_timestamp(checkpoint_id) — the time a
		// Python ID encodes — as a numeric checkpoint_ts range query and
		// DROPS IDs that encode no time (a uuid4, say) from a before-filtered
		// listing (langgraph_redis util.py:29-54 checkpoint_id_timestamp,
		// list at __init__.py:277-284; #206/#212). checkpoint.NewID is built
		// so lexicographic order IS chronological order (id.go), which makes
		// the lexicographic comparison exactly equivalent for every
		// Go-minted ID; a foreign (non-NewID) ID degrades to string order
		// instead of being dropped — a deliberate divergence, unchanged here.
		if opts.Before != nil && opts.Before.CheckpointID != "" && id >= opts.Before.CheckpointID {
			continue
		}
		tup, err := s.loadTuple(ctx, cfg.ThreadID, cfg.CheckpointNS, id)
		if err != nil {
			return nil, err
		}
		if tup == nil {
			continue // index entry without a hash (e.g. TTL-expired): skip
		}
		if !checkpoint.MetadataMatchesFilter(tup.Metadata, opts.Filter) {
			continue
		}
		out = append(out, *tup)
		if opts.Limit > 0 && len(out) >= opts.Limit {
			break
		}
	}
	return out, nil
}

// Put implements checkpoint.Saver. cfg.CheckpointID, when non-empty, is
// recorded as the new checkpoint's parent link (D3); newVersions is merged
// into the stored ChannelVersions.
func (s *Saver) Put(ctx context.Context, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, newVersions map[string]int64) (checkpoint.Config, error) {
	stored := cp
	if len(newVersions) > 0 {
		stored.ChannelVersions = maps.Clone(cp.ChannelVersions)
		if stored.ChannelVersions == nil {
			stored.ChannelVersions = map[string]int64{}
		}
		maps.Copy(stored.ChannelVersions, newVersions)
	}
	blob, err := s.encodeCheckpoint(stored)
	if err != nil {
		return checkpoint.Config{}, fmt.Errorf("redis: encode checkpoint %q: %w", cp.ID, err)
	}
	mdBlob, err := encodeMetadata(md)
	if err != nil {
		return checkpoint.Config{}, fmt.Errorf("redis: encode metadata for %q: %w", cp.ID, err)
	}
	key := checkpointKey(cfg.ThreadID, cfg.CheckpointNS, cp.ID)
	zkey := zsetKey(cfg.ThreadID, cfg.CheckpointNS)
	pipe := s.client.Pipeline()
	// The parent field is always written (empty when there is no parent) so a
	// re-Put of the same checkpoint ID fully replaces the previous record,
	// matching sqlite's INSERT OR REPLACE row semantics.
	pipe.HSet(ctx, key,
		fieldParent, cfg.CheckpointID,
		fieldType, checkpointBlobType,
		fieldCheckpoint, blob,
		fieldMetadata, mdBlob)
	pipe.ZAdd(ctx, zkey, goredis.Z{Score: 0, Member: cp.ID})
	if _, err := pipe.Exec(ctx); err != nil {
		return checkpoint.Config{}, fmt.Errorf("redis: put checkpoint %q: %w", cp.ID, err)
	}
	s.applyTTL(ctx, key, zkey)
	return checkpoint.Config{ThreadID: cfg.ThreadID, CheckpointNS: cfg.CheckpointNS, CheckpointID: cp.ID}, nil
}

// PutWrites implements checkpoint.Saver. The write mode is a BATCH-level
// decision mirroring Python's put_writes (and the Go sqlite/postgres
// savers): when EVERY write in the batch targets a reserved channel, slots
// are overwritten (SET); otherwise the first write to a slot wins
// (SET NX). Reserved channels keep their negative idx even in mixed
// batches, like Python's `WRITES_IDX_MAP.get(channel, idx)`.
func (s *Saver) PutWrites(ctx context.Context, cfg checkpoint.Config, writes []checkpoint.Write, taskID, taskPath string) error {
	cpID, err := s.resolveCheckpointID(ctx, cfg)
	if err != nil {
		return err
	}
	replace := allReserved(writes)

	// Encode every write before touching Redis so a serialization failure
	// cannot leave a half-written batch.
	blobs := make([][]byte, len(writes))
	keys := make([]string, len(writes))
	for i, w := range writes {
		idx := i
		if reserved, ok := reservedWriteIdx[w.Channel]; ok {
			idx = reserved
		}
		typ, data, err := s.serde.DumpsTyped(w.Value)
		if err != nil {
			return fmt.Errorf("redis: encode write %d to channel %q: %w", i, w.Channel, err)
		}
		blob, err := json.Marshal(storedWrite{
			TaskID: taskID, TaskPath: taskPath, Channel: w.Channel,
			Idx: idx, Type: typ, Data: data,
		})
		if err != nil {
			return fmt.Errorf("redis: encode write %d to channel %q: %w", i, w.Channel, err)
		}
		blobs[i] = blob
		keys[i] = writeKey(cfg.ThreadID, cfg.CheckpointNS, cpID, taskID, idx)
	}

	pipe := s.client.Pipeline()
	for i := range writes {
		if replace {
			pipe.Set(ctx, keys[i], blobs[i], 0)
		} else {
			pipe.SetNX(ctx, keys[i], blobs[i], 0)
		}
	}
	if _, err := pipe.Exec(ctx); err != nil {
		return fmt.Errorf("redis: put writes for checkpoint %q: %w", cpID, err)
	}
	s.applyTTL(ctx, keys...)
	return nil
}

// DeleteThread implements checkpoint.Saver: every checkpoint hash, pending
// write, and ordering zset of the thread, across all namespaces.
func (s *Saver) DeleteThread(ctx context.Context, threadID string) error {
	patterns := []string{
		checkpointScanPattern(threadID),
		writeScanPattern(threadID, "", ""),
		zsetScanPattern(threadID),
	}
	for _, pattern := range patterns {
		keys, err := s.scanKeys(ctx, pattern)
		if err != nil {
			return fmt.Errorf("redis: delete thread %q: %w", threadID, err)
		}
		if len(keys) == 0 {
			continue
		}
		if err := s.client.Del(ctx, keys...).Err(); err != nil {
			return fmt.Errorf("redis: delete thread %q: %w", threadID, err)
		}
	}
	return nil
}

// DeleteForRuns implements checkpoint.Saver: scans every checkpoint hash,
// matches the metadata run_id, and deletes matching hashes plus their writes
// and ordering-zset members. Run IDs span threads, so this is a full
// checkpoint-key scan (the key layout has no run_id index — same shape as
// Python, which filters on the metadata column). The DeltaChannel warning on
// the Saver interface (base/__init__.py:340-346) applies: deleting a run can
// sever a live thread's delta-channel ancestor history — documented only,
// mirroring Python.
func (s *Saver) DeleteForRuns(ctx context.Context, runIDs []string) error {
	if len(runIDs) == 0 {
		return nil
	}
	drop := make(map[string]bool, len(runIDs))
	for _, id := range runIDs {
		drop[id] = true
	}
	keys, err := s.scanKeys(ctx, checkpointPrefix+`*`)
	if err != nil {
		return fmt.Errorf("redis: delete for runs: scan: %w", err)
	}
	for _, key := range keys {
		mdBlob, err := s.client.HGet(ctx, key, fieldMetadata).Result()
		if err != nil {
			return fmt.Errorf("redis: delete for runs: read metadata of %q: %w", key, err)
		}
		md, err := decodeMetadata([]byte(mdBlob))
		if err != nil {
			return fmt.Errorf("redis: delete for runs: decode metadata of %q: %w", key, err)
		}
		if md.RunID == "" || !drop[md.RunID] {
			continue
		}
		parts, ok := parsePrefixedKey(checkpointPrefix, key)
		if !ok || len(parts) != 3 {
			return fmt.Errorf("redis: delete for runs: malformed checkpoint key %q", key)
		}
		threadID, ns, cpID := parts[0], parts[1], parts[2]
		writeKeys, err := s.scanKeys(ctx, writeScanPattern(threadID, ns, cpID))
		if err != nil {
			return fmt.Errorf("redis: delete for runs: scan writes of %q: %w", key, err)
		}
		pipe := s.client.Pipeline()
		pipe.Del(ctx, append(writeKeys, key)...)
		pipe.ZRem(ctx, zsetKey(threadID, ns), cpID)
		if _, err := pipe.Exec(ctx); err != nil {
			return fmt.Errorf("redis: delete for runs: delete %q: %w", key, err)
		}
	}
	return nil
}

// CopyThread implements checkpoint.Saver: every checkpoint hash, its writes,
// and its zset membership are duplicated under the destination thread
// (checkpoint IDs, namespaces, and parent links preserved — the complete
// parent chain, per Python's copy_thread contract). A nonexistent source is
// a no-op. applyTTL stamps the configured TTL on the new keys, matching Put.
func (s *Saver) CopyThread(ctx context.Context, srcThreadID, dstThreadID string) error {
	keys, err := s.scanKeys(ctx, checkpointScanPattern(srcThreadID))
	if err != nil {
		return fmt.Errorf("redis: copy thread %q -> %q: %w", srcThreadID, dstThreadID, err)
	}
	srcWritePrefix := checkpointWritePrefix + escapeKeyComponent(srcThreadID) + ":"
	dstWritePrefix := checkpointWritePrefix + escapeKeyComponent(dstThreadID) + ":"
	for _, key := range keys {
		parts, ok := parsePrefixedKey(checkpointPrefix, key)
		if !ok || len(parts) != 3 {
			return fmt.Errorf("redis: copy thread: malformed checkpoint key %q", key)
		}
		ns, cpID := parts[1], parts[2]
		fields, err := s.client.HGetAll(ctx, key).Result()
		if err != nil {
			return fmt.Errorf("redis: copy thread: read %q: %w", key, err)
		}
		if len(fields) == 0 {
			continue // vanished between SCAN and HGETALL
		}
		dstKey := checkpointKey(dstThreadID, ns, cpID)
		dstZSet := zsetKey(dstThreadID, ns)
		fieldPairs := make([]any, 0, len(fields)*2)
		for k, v := range fields {
			fieldPairs = append(fieldPairs, k, v)
		}
		pipe := s.client.Pipeline()
		pipe.HSet(ctx, dstKey, fieldPairs...)
		pipe.ZAdd(ctx, dstZSet, goredis.Z{Score: 0, Member: cpID})
		if _, err := pipe.Exec(ctx); err != nil {
			return fmt.Errorf("redis: copy thread: write %q: %w", dstKey, err)
		}
		s.applyTTL(ctx, dstKey, dstZSet)
		// Pending writes of this checkpoint: GET + SET under the dst thread
		// component (string swap — the thread is the first write-key
		// component).
		writeKeys, err := s.scanKeys(ctx, writeScanPattern(srcThreadID, ns, cpID))
		if err != nil {
			return fmt.Errorf("redis: copy thread: scan writes of %q: %w", key, err)
		}
		for _, wk := range writeKeys {
			val, err := s.client.Get(ctx, wk).Result()
			if err != nil {
				return fmt.Errorf("redis: copy thread: read write %q: %w", wk, err)
			}
			dstWK := dstWritePrefix + strings.TrimPrefix(wk, srcWritePrefix)
			if err := s.client.Set(ctx, dstWK, val, 0).Err(); err != nil {
				return fmt.Errorf("redis: copy thread: write %q: %w", dstWK, err)
			}
			s.applyTTL(ctx, dstWK)
		}
	}
	return nil
}

// Prune implements checkpoint.Saver with the reference 0.7.0 algorithm
// (postgres/prune.go, upstream #224/#254; Python base/__init__.py:406-447):
// per namespace zset it keeps the keep_last most-recent checkpoint IDs (IDs
// order chronologically) plus — for DeltaChannel threads — the ancestors the
// kept ones read their delta history from (checkpoint.PruneAncestorsToKeep
// over each checkpoint hash's inline channel values and pending-write keys),
// relinks each kept hash's parent field onto the next one kept, and stamps
// zero delta-channel counters into the oldest kept hash's metadata for the
// next prune. keep_last=0 removes the whole thread via DeleteThread.
//
// Planning (all reads and ancestor walks) completes for every namespace of a
// thread before any delete of that thread runs, so a cyclic parent chain —
// an error per langgraph-redis #252 (redis/__init__.py:1790-1795) — fails
// the prune before any of the thread's keys are deleted. Unknown threads are
// no-ops; an unknown strategy, a negative keep_last, and an empty thread
// list are errors.
func (s *Saver) Prune(ctx context.Context, threadIDs []string, strategy checkpoint.PruneStrategy, opts ...checkpoint.PruneOption) error {
	keepLast, err := checkpoint.ResolvePruneKeepLast(strategy, opts)
	if err != nil {
		return fmt.Errorf("redis: prune: %w", err)
	}
	if len(threadIDs) == 0 {
		return fmt.Errorf("redis: prune: thread_ids must be a non-empty sequence")
	}
	for _, threadID := range threadIDs {
		if keepLast == 0 {
			if err := s.DeleteThread(ctx, threadID); err != nil {
				return fmt.Errorf("redis: prune(delete) thread %q: %w", threadID, err)
			}
			continue
		}
		if err := s.pruneKeepLatest(ctx, threadID, keepLast); err != nil {
			return err
		}
	}
	return nil
}

// redisPruneCheckpoint is one loaded checkpoint hash of a pruned thread,
// reduced to the fields the keep walk needs.
type redisPruneCheckpoint struct {
	id     string
	parent string
	// inline names the channels storing a value in the blob (envelope or
	// plain — presence is the seed test, per checkpoint.PruneNode.Inline).
	inline []string
	// envelopes names the channels whose stored value is a delta snapshot.
	envelopes []string
	source    string
	counters  []string
	md        checkpoint.Metadata
	// metadataBlob is the raw metadata field, kept for the counters stamp.
	metadataBlob string
}

// redisPruneBlob is the lean projection of the checkpoint hash's blob that
// prune reads: the inline channel-value map only (same JSON shape as the
// sqlite saver's blob — storedCheckpoint). Values stay raw; a delta snapshot
// is detected by its {"type": "__delta_snapshot__"} discriminator
// (checkpoint.DeltaSnapshotMarker) without decoding the value.
type redisPruneBlob struct {
	ChannelValues map[string]json.RawMessage `json:"channel_values"`
}

// blobDeltaSnapshotType probes a raw stored channel value for the delta
// snapshot envelope (the same content-marker read the postgres saver does on
// checkpoint_blobs, postgres/prune.go deltaSnapshotMarker).
func blobDeltaSnapshotType(raw json.RawMessage) bool {
	var probe struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return false
	}
	return probe.Type == checkpoint.DeltaSnapshotMarker
}

// redisNSPrunePlan is one namespace's computed prune outcome; every
// namespace is planned before any delete runs so a cycle in a later
// namespace leaves the thread intact.
type redisNSPrunePlan struct {
	ns            string
	zkey          string
	ids           []string // newest first
	cps           []redisPruneCheckpoint
	kept          []string // window + protected ancestors, deduped
	evicted       []string // window misses, minus protected
	writeKeys     map[string][]string
	deltaChannels []string
}

// pruneKeepLatest plans and applies keep_latest (keepLast >= 1) for one
// thread.
func (s *Saver) pruneKeepLatest(ctx context.Context, threadID string, keepLast int) error {
	zkeys, err := s.scanKeys(ctx, zsetScanPattern(threadID))
	if err != nil {
		return fmt.Errorf("redis: prune thread %q: scan namespaces: %w", threadID, err)
	}
	slices.Sort(zkeys) // deterministic plan order under SCAN

	var plans []redisNSPrunePlan
	for _, zkey := range zkeys {
		parts, ok := parsePrefixedKey(checkpointZSetPrefix, zkey)
		if !ok || len(parts) != 2 {
			return fmt.Errorf("redis: prune: malformed zset key %q", zkey)
		}
		ns := parts[1]
		// All members carry score 0, so ZRange returns them in lexicographic
		// member order — chronological, ascending; newest first when
		// reversed.
		members, err := s.client.ZRange(ctx, zkey, 0, -1).Result()
		if err != nil {
			return fmt.Errorf("redis: prune thread %q ns %q: %w", threadID, ns, err)
		}
		if len(members) <= keepLast {
			continue // the retention window covers the namespace
		}
		slices.Reverse(members)
		plan := redisNSPrunePlan{ns: ns, zkey: zkey, ids: members, kept: slices.Clone(members[:keepLast])}
		retained := members[:keepLast]

		// Load every checkpoint of the namespace (hash fields only — no
		// writes read, no TTL refresh, like Python's _read_prune_checkpoints,
		// langgraph_redis __init__.py:1674-1683).
		cps := make([]redisPruneCheckpoint, len(plan.ids))
		pipe := s.client.Pipeline()
		cmds := make([]*goredis.SliceCmd, len(plan.ids))
		for i, id := range plan.ids {
			cmds[i] = pipe.HMGet(ctx, checkpointKey(threadID, ns, id), fieldParent, fieldCheckpoint, fieldMetadata)
		}
		if _, err := pipe.Exec(ctx); err != nil {
			return fmt.Errorf("redis: prune thread %q ns %q: load checkpoints: %w", threadID, ns, err)
		}
		for i, cmd := range cmds {
			vals, err := cmd.Result()
			if err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: load checkpoint %q: %w", threadID, ns, plan.ids[i], err)
			}
			cp := redisPruneCheckpoint{id: plan.ids[i]}
			if len(vals) != 3 {
				return fmt.Errorf("redis: prune thread %q ns %q: checkpoint %q: short reply", threadID, ns, cp.id)
			}
			if s, ok := vals[0].(string); ok {
				cp.parent = s
			}
			blob, _ := vals[1].(string)
			mdBlob, _ := vals[2].(string)
			md, err := decodeMetadata([]byte(mdBlob))
			if err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: decode metadata of %q: %w", threadID, ns, cp.id, err)
			}
			cp.metadataBlob = mdBlob
			cp.md = md
			cp.source = md.Source
			for ch := range md.CountersSinceDeltaSnapshot {
				cp.counters = append(cp.counters, ch)
			}
			var proj redisPruneBlob
			if err := json.Unmarshal([]byte(blob), &proj); err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: decode blob of %q: %w", threadID, ns, cp.id, err)
			}
			for ch, raw := range proj.ChannelValues {
				cp.inline = append(cp.inline, ch)
				if blobDeltaSnapshotType(raw) {
					cp.envelopes = append(cp.envelopes, ch)
				}
			}
			cps[i] = cp
		}

		// Pending-write channels per checkpoint (the pruneWrittenSQL
		// reading): delta reconstruction replays ancestor write keys, so a
		// write-only ancestor is load-bearing. The write keys carry
		// (task, idx) but not the channel, so the values are read.
		wkeyPattern := writeScanPattern(threadID, ns, "")
		wkeys, err := s.scanKeys(ctx, wkeyPattern)
		if err != nil {
			return fmt.Errorf("redis: prune thread %q ns %q: scan writes: %w", threadID, ns, err)
		}
		plan.writeKeys = make(map[string][]string, len(plan.ids))
		byCheckpoint := map[string][]string{}
		if len(wkeys) > 0 {
			pipe = s.client.Pipeline()
			wcmds := make([]*goredis.StringCmd, len(wkeys))
			owners := make([]string, len(wkeys))
			for i, wkey := range wkeys {
				wcmds[i] = pipe.Get(ctx, wkey)
				if wparts, ok := parsePrefixedKey(checkpointWritePrefix, wkey); ok && len(wparts) >= 3 {
					owners[i] = wparts[2] // thread, ns, checkpoint id, ...
				}
			}
			_, _ = pipe.Exec(ctx) // per-command errors checked below
			for i, cmd := range wcmds {
				raw, err := cmd.Result()
				if errors.Is(err, goredis.Nil) {
					continue // vanished between SCAN and GET (e.g. TTL)
				}
				if err != nil {
					return fmt.Errorf("redis: prune thread %q ns %q: read write key: %w", threadID, ns, err)
				}
				var sw storedWrite
				if err := json.Unmarshal([]byte(raw), &sw); err != nil {
					return fmt.Errorf("redis: prune thread %q ns %q: decode write: %w", threadID, ns, err)
				}
				byCheckpoint[owners[i]] = append(byCheckpoint[owners[i]], sw.Channel)
				plan.writeKeys[owners[i]] = append(plan.writeKeys[owners[i]], wkeys[i])
			}
		}

		// The namespace's DeltaChannels: counters keys plus snapshot-envelope
		// channels across all its checkpoints (PRUNE_DELTA_CHANNELS_SQL).
		for _, cp := range cps {
			plan.deltaChannels = append(plan.deltaChannels, cp.counters...)
			plan.deltaChannels = append(plan.deltaChannels, cp.envelopes...)
		}
		slices.Sort(plan.deltaChannels)
		plan.deltaChannels = slices.Compact(plan.deltaChannels)
		if len(plan.deltaChannels) > 0 {
			nodes := make(map[string]checkpoint.PruneNode, len(cps))
			for _, cp := range cps {
				nodes[cp.id] = checkpoint.PruneNode{
					Parent:   cp.parent,
					Inline:   cp.inline,
					Written:  byCheckpoint[cp.id],
					Counters: cp.counters,
					NamesAll: cp.source == "loop" || len(cp.counters) > 0,
				}
			}
			for _, head := range retained {
				read, err := checkpoint.PruneAncestorsToKeep(head, plan.deltaChannels, nodes)
				if err != nil {
					return fmt.Errorf("redis: prune thread %q (ns %q): %w", threadID, ns, err)
				}
				plan.kept = append(plan.kept, read...)
			}
			plan.kept = dedupKeepFirst(plan.kept)
		}
		keptSet := make(map[string]bool, len(plan.kept))
		for _, id := range plan.kept {
			keptSet[id] = true
		}
		for _, id := range plan.ids[keepLast:] {
			if !keptSet[id] {
				plan.evicted = append(plan.evicted, id)
			}
		}
		plan.cps = cps
		plans = append(plans, plan)
	}

	// Apply the plans — every walk above has succeeded, so from here on the
	// thread's prune cannot fail on ancestry.
	for _, plan := range plans {
		keptSet := make(map[string]bool, len(plan.kept))
		for _, id := range plan.kept {
			keptSet[id] = true
		}
		parentByID := make(map[string]string, len(plan.cps))
		var oldestKept string
		mdByID := make(map[string]string, len(plan.cps))
		for i, id := range plan.ids {
			parentByID[id] = plan.cps[i].parent
			mdByID[id] = plan.cps[i].metadataBlob
			if keptSet[id] && (oldestKept == "" || id < oldestKept) {
				oldestKept = id
			}
		}
		// Relink each kept checkpoint's parent onto the next one kept — the
		// nearest kept ancestor of its ORIGINAL parent chain, the root for
		// the last kept one (PRUNE_PARENTS_SQL, postgres/prune.go:162-165).
		pipe := s.client.Pipeline()
		processed := map[string]bool{}
		for _, id := range plan.kept {
			relinked := ""
			processed[id] = true // self-excluded: a cyclic edge must not relink id onto itself
			seen := map[string]bool{}
			for p := parentByID[id]; p != "" && !seen[p]; p = parentByID[p] {
				seen[p] = true // a cyclic chain terminates the walk
				// The first KEPT ancestor not yet relinked itself: skipping
				// already-processed ones is what makes the last kept
				// checkpoint root-linked even when a cyclic edge points back
				// at a kept newer one (upstream's positional "the last kept
				// one becomes the root", PRUNE_PARENTS_SQL,
				// postgres/prune.go:162-165).
				if keptSet[p] && !processed[p] {
					relinked = p
					break
				}
			}
			if relinked != parentByID[id] {
				pipe.HSet(ctx, checkpointKey(threadID, plan.ns, id), fieldParent, relinked)
			}
		}
		// Delete the evicted checkpoints with their write keys and zset
		// membership.
		for _, id := range plan.evicted {
			pipe.Del(ctx, append(slices.Clone(plan.writeKeys[id]), checkpointKey(threadID, plan.ns, id))...)
			pipe.ZRem(ctx, plan.zkey, id)
		}
		if _, err := pipe.Exec(ctx); err != nil {
			return fmt.Errorf("redis: prune thread %q ns %q: apply: %w", threadID, plan.ns, err)
		}
		// Stamp zero counters for every delta channel into the oldest kept
		// hash's metadata, so the next prune still knows the names after the
		// naming hashes are deleted (pruneCountersSQL,
		// postgres/prune.go:128-135; a zero counter reads the same as a
		// missing one).
		if len(plan.deltaChannels) > 0 && oldestKept != "" {
			md, err := decodeMetadata([]byte(mdByID[oldestKept]))
			if err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: decode metadata of %q: %w", threadID, plan.ns, oldestKept, err)
			}
			counters := make(map[string][2]int, len(md.CountersSinceDeltaSnapshot)+len(plan.deltaChannels))
			maps.Copy(counters, md.CountersSinceDeltaSnapshot)
			for _, ch := range plan.deltaChannels {
				if _, ok := counters[ch]; !ok {
					counters[ch] = [2]int{0, 0}
				}
			}
			md.CountersSinceDeltaSnapshot = counters
			mdBlob, err := encodeMetadata(md)
			if err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: encode counters stamp: %w", threadID, plan.ns, err)
			}
			if err := s.client.HSet(ctx, checkpointKey(threadID, plan.ns, oldestKept), fieldMetadata, mdBlob).Err(); err != nil {
				return fmt.Errorf("redis: prune thread %q ns %q: stamp counters on %q: %w", threadID, plan.ns, oldestKept, err)
			}
		}
	}
	return nil
}

// resolveCheckpointID resolves cfg to a stored checkpoint ID — cfg's own ID,
// or the latest for the thread/namespace when empty — and errors when no such
// checkpoint exists, matching MemorySaver's PutWrites behavior.
func (s *Saver) resolveCheckpointID(ctx context.Context, cfg checkpoint.Config) (string, error) {
	if cfg.CheckpointID != "" {
		n, err := s.client.Exists(ctx, checkpointKey(cfg.ThreadID, cfg.CheckpointNS, cfg.CheckpointID)).Result()
		if err != nil {
			return "", fmt.Errorf("redis: PutWrites: %w", err)
		}
		if n == 0 {
			return "", fmt.Errorf("redis: PutWrites: no checkpoint %q for thread %q (ns %q)",
				cfg.CheckpointID, cfg.ThreadID, cfg.CheckpointNS)
		}
		return cfg.CheckpointID, nil
	}
	ids, err := s.client.ZRevRange(ctx, zsetKey(cfg.ThreadID, cfg.CheckpointNS), 0, 0).Result()
	if err != nil {
		return "", fmt.Errorf("redis: PutWrites: %w", err)
	}
	if len(ids) == 0 {
		return "", fmt.Errorf("redis: PutWrites: no checkpoint %q for thread %q (ns %q)",
			cfg.CheckpointID, cfg.ThreadID, cfg.CheckpointNS)
	}
	return ids[0], nil
}

// loadTuple reads one checkpoint hash and its pending writes and assembles
// the full Tuple. It returns (nil, nil) when the hash does not exist.
func (s *Saver) loadTuple(ctx context.Context, threadID, ns, cpID string) (*checkpoint.Tuple, error) {
	key := checkpointKey(threadID, ns, cpID)
	fields, err := s.client.HGetAll(ctx, key).Result()
	if err != nil {
		return nil, fmt.Errorf("redis: load checkpoint %q: %w", cpID, err)
	}
	if len(fields) == 0 {
		return nil, nil
	}
	cp, err := s.decodeCheckpoint(fields[fieldType], []byte(fields[fieldCheckpoint]))
	if err != nil {
		return nil, fmt.Errorf("redis: decode checkpoint %q: %w", cpID, err)
	}
	md, err := decodeMetadata([]byte(fields[fieldMetadata]))
	if err != nil {
		return nil, fmt.Errorf("redis: decode metadata for %q: %w", cpID, err)
	}
	writes, writeKeys, err := s.loadWrites(ctx, threadID, ns, cpID)
	if err != nil {
		return nil, err
	}
	tup := &checkpoint.Tuple{
		Config:        checkpoint.Config{ThreadID: threadID, CheckpointNS: ns, CheckpointID: cpID},
		Checkpoint:    cp,
		Metadata:      md,
		PendingWrites: writes,
	}
	if parent := fields[fieldParent]; parent != "" {
		tup.ParentConfig = &checkpoint.Config{ThreadID: threadID, CheckpointNS: ns, CheckpointID: parent}
	}
	if s.refreshOnRead {
		s.applyTTL(ctx, append(writeKeys, key, zsetKey(threadID, ns))...)
	}
	return tup, nil
}

// loadWrites returns the pending writes recorded against a checkpoint,
// ordered by (task_path, task_id, idx) exactly like the sqlite/postgres
// savers (the writes_sort_key order live execution applies a superstep's
// tasks in — Python #8544), plus the keys they were read from (for TTL
// refresh).
func (s *Saver) loadWrites(ctx context.Context, threadID, ns, cpID string) ([]checkpoint.Write, []string, error) {
	keys, err := s.scanKeys(ctx, writeScanPattern(threadID, ns, cpID))
	if err != nil {
		return nil, nil, fmt.Errorf("redis: load writes for checkpoint %q: %w", cpID, err)
	}
	if len(keys) == 0 {
		return nil, nil, nil
	}
	pipe := s.client.Pipeline()
	cmds := make([]*goredis.StringCmd, len(keys))
	for i, key := range keys {
		cmds[i] = pipe.Get(ctx, key)
	}
	// Each command carries its own error, so the pipeline's aggregate result
	// (the first failing command's error) adds nothing; check per command.
	_, _ = pipe.Exec(ctx)
	stored := make([]storedWrite, 0, len(keys))
	liveKeys := make([]string, 0, len(keys))
	for i, cmd := range cmds {
		raw, err := cmd.Result()
		if errors.Is(err, goredis.Nil) {
			continue // vanished between SCAN and GET (e.g. TTL): skip
		}
		if err != nil {
			return nil, nil, fmt.Errorf("redis: load writes for checkpoint %q: %w", cpID, err)
		}
		var sw storedWrite
		if err := json.Unmarshal([]byte(raw), &sw); err != nil {
			return nil, nil, fmt.Errorf("redis: decode write %q for checkpoint %q: %w", keys[i], cpID, err)
		}
		stored = append(stored, sw)
		liveKeys = append(liveKeys, keys[i])
	}
	slices.SortFunc(stored, func(a, b storedWrite) int {
		return cmp.Or(
			cmp.Compare(a.TaskPath, b.TaskPath),
			cmp.Compare(a.TaskID, b.TaskID),
			cmp.Compare(a.Idx, b.Idx),
		)
	})
	out := make([]checkpoint.Write, len(stored))
	for i, sw := range stored {
		v, err := s.serde.LoadsTyped(sw.Type, sw.Data)
		if err != nil {
			return nil, nil, fmt.Errorf("redis: decode write to channel %q: %w", sw.Channel, err)
		}
		out[i] = checkpoint.Write{
			TaskID:   sw.TaskID,
			TaskPath: sw.TaskPath,
			Channel:  sw.Channel,
			Value:    v,
		}
	}
	return out, liveKeys, nil
}

// scanKeys collects every key matching pattern with SCAN.
func (s *Saver) scanKeys(ctx context.Context, pattern string) ([]string, error) {
	var keys []string
	var cursor uint64
	for {
		batch, next, err := s.client.Scan(ctx, cursor, pattern, 100).Result()
		if err != nil {
			return nil, err
		}
		keys = append(keys, batch...)
		cursor = next
		if cursor == 0 {
			return keys, nil
		}
	}
}

// applyTTL best-effort EXPIREs keys, mirroring Python's expire_with_retry
// semantics: TTL failures never fail the operation that wrote the keys.
func (s *Saver) applyTTL(ctx context.Context, keys ...string) {
	if s.ttl <= 0 || len(keys) == 0 {
		return
	}
	pipe := s.client.Pipeline()
	for _, key := range keys {
		pipe.Expire(ctx, key, s.ttl)
	}
	_, _ = pipe.Exec(ctx) //nolint:errcheck // best-effort by design
}

// allReserved reports whether every write in the batch targets a reserved
// channel (the empty batch vacuously qualifies, as in Python's `all(...)`,
// and writes nothing either way).
func allReserved(writes []checkpoint.Write) bool {
	for _, w := range writes {
		if _, ok := reservedWriteIdx[w.Channel]; ok {
			continue
		}
		return false
	}
	return true
}

// dedupKeepFirst keeps the first occurrence of each ID, mirroring Python's
// list(dict.fromkeys(ids + read)).
func dedupKeepFirst(ids []string) []string {
	seen := make(map[string]bool, len(ids))
	out := ids[:0]
	for _, id := range ids {
		if !seen[id] {
			seen[id] = true
			out = append(out, id)
		}
	}
	return out
}

// GetTranscript implements the Saver transcript API by refusing: Python has
// no Redis saver with transcript storage either; BaseCheckpointSaver.
// get_transcript (base/__init__.py:616) raises NotImplementedError, and the
// Go analog of that failure is ErrTranscriptNotSupported (#10089). A graph
// using the beta channels.TranscriptChannel with this saver fails earlier,
// at its first checkpoint write: the serde registry rejects a
// TranscriptWrite just as Python's msgpack serializer raises TypeError on a
// _TranscriptWrite (#10097).
func (s *Saver) GetTranscript(ctx context.Context, cfg checkpoint.Config, ref checkpoint.TranscriptRef) (checkpoint.Transcript, error) {
	return checkpoint.Transcript{}, checkpoint.ErrTranscriptNotSupported
}
