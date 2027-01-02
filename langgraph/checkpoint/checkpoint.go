// Package checkpoint implements the checkpoint persistence contract of the Go
// port of Python's langgraph: the versioned Checkpoint snapshot type, the
// Saver read/write interface, and the in-memory MemorySaver, mirroring
// `langgraph.checkpoint.base` / `langgraph.checkpoint.memory`.
//
// Scope note: checkpoints are versioned and retained per thread (full
// history, listable and addressable by ID, so time-travel/forking is
// possible), but storage is in memory only; persistent backends are a later
// milestone. The Serializer interface is the serde contract those backends
// persist through (see langgraph/checkpoint/serde for the JSON registry
// implementation).
package checkpoint

import (
	"context"
	"time"
)

// Config identifies a checkpoint position within a thread, mirroring the
// checkpoint-relevant fields of Python's `RunnableConfig`
// (`configurable.thread_id` / `checkpoint_ns` / `checkpoint_id`).
type Config struct {
	// ThreadID identifies the conversation/run the checkpoint belongs to.
	ThreadID string
	// CheckpointNS namespaces checkpoints within a thread: "" is the root
	// graph; subgraph runs use "node" or "a/b"-style paths.
	CheckpointNS string
	// CheckpointID selects a specific checkpoint; empty means "the latest".
	CheckpointID string
}

// Checkpoint is a versioned snapshot of a graph run's channel state at one
// superstep boundary, mirroring Python's `langgraph.checkpoint.base.Checkpoint`.
type Checkpoint struct {
	// V is the Go checkpoint format version, always 1.
	V int
	// ID identifies this checkpoint. NewID(step) produces IDs whose
	// lexicographic order matches chronological order.
	ID string
	// TS is the wall-clock time the checkpoint was created.
	TS time.Time
	// ChannelValues is the value of each channel (state key) at this point.
	ChannelValues map[string]any
	// ChannelVersions is the last version written to each channel.
	ChannelVersions map[string]int64
	// VersionsSeen records, per node, the channel versions that node had
	// observed when it last ran: node -> channel -> version.
	VersionsSeen map[string]map[string]int64
	// Next lists the tasks scheduled for the superstep after this checkpoint.
	Next []PlannedTask
}

// PlannedTask is a node invocation scheduled for a future superstep,
// mirroring what Python persists in a checkpoint's `pending_sends` / Pregel
// task descriptions.
type PlannedTask struct {
	// ID is the deterministic task identity, TaskID(cpID, step, node, arg)
	// (assigned by the versioned executor in M2 Task 3).
	ID string
	// Node is the name of the node to invoke.
	Node string
	// Arg is the per-invocation input; non-nil only for Send-driven
	// invocations (nil means "use the shared graph state").
	Arg map[string]any
}

// Metadata describes how a checkpoint was produced, mirroring Python's
// `CheckpointMetadata`.
type Metadata struct {
	// Source is one of "input" (initial/new-turn input), "loop" (a superstep
	// boundary), "update" (a manual state update), or "fork" (a time-travel
	// fork).
	Source string
	// Step is the superstep number: -1 for the "input" checkpoint, 0 for the
	// first "loop" checkpoint.
	Step int
	// RunID is the ID of the run that created this checkpoint, mirroring
	// Python's CheckpointMetadata.run_id (base/__init__.py:61). Empty when
	// the caller did not stamp one; DeleteForRuns selects on it.
	RunID string
	// Parents maps checkpoint namespace -> parent checkpoint ID.
	Parents map[string]string
	// CountersSinceDeltaSnapshot tracks per-channel (updates, supersteps)
	// since the last delta snapshot, mirroring Python's
	// counters_since_delta_snapshot metadata field. Keyed by channel name;
	// [0]=updates, [1]=supersteps. Nil/empty when no delta channels exist
	// or the checkpoint predates this feature.
	CountersSinceDeltaSnapshot map[string][2]int
}

// Reserved channel names used in Write.Channel for control-plane writes that
// are not user state keys, mirroring Python's reserved channels
// (`langgraph.constants.INTERRUPT` / `TASKS` / `ERROR`).
const (
	// ReservedInterrupt persists a raised interrupt; Value is types.Interrupt.
	ReservedInterrupt = "__interrupt__"
	// ReservedTasks persists a scheduled Send; Value is types.Send (plain
	// node names are normalized to Send{Node: name}, per D4). The value is
	// Python's TASKS literal (`__pregel_tasks`, _internal/_constants.py:32);
	// checkpoints written before v0.19.2 used `__tasks__`, which the savers
	// rename on load (legacyTasksKey below).
	ReservedTasks = "__pregel_tasks"
	// ReservedError persists a task error; Value is a string.
	ReservedError = "__error__"
	// ReservedReturn persists a functional-API task's return value (fn package),
	// mirroring Python's `__return__` (`_internal/_constants.py:22`).
	ReservedReturn = "__return__"
	// ReservedResume persists the ordered prefix of resume values a re-run task
	// has already consumed (one write per value, in consumption order), so a
	// later resume rebuilds the full ordered queue instead of misaligning the
	// new value onto an already-answered interrupt (Python parity: `types.py`
	// interrupt() sends (RESUME, scratchpad.resume); `RESUME = "__resume__"`,
	// `_internal/_constants.py:11`).
	ReservedResume = "__resume__"
	// ReservedFnConsumed persists how many resume values a functional-API
	// task's execution consumed via Interrupt before completing (fn package);
	// Value is an int. Go runs fn tasks inside the entrypoint node, so they
	// share the node's single resume queue (Python gives each @task call its
	// own Pregel task and scratchpad): when such a task's result is replayed
	// from a checkpoint instead of re-executed, its Interrupt calls do not
	// re-fire, and this count lets the replay advance the shared queue past
	// the values the original execution consumed, keeping later Interrupt
	// calls aligned with their resume values. Go-only compensation — Python
	// has no counterpart write.
	ReservedFnConsumed = "__fn_consumed__"
)

// LegacyTasksKey is the pre-v0.19.2 spelling of ReservedTasks. The durable
// savers rename it on load so checkpoints written before the rename keep
// resuming (see DIVERGENCES.md).
const LegacyTasksKey = "__tasks__"

// NullTaskID is the synthetic task ID for input writes persisted via PutWrites,
// matching Python's NULL_TASK_ID (_internal/_constants.py:93). Used by the
// executor to persist delta-channel input writes so GetState can replay them
// via reconstructDeltaChannels.
const NullTaskID = "00000000-0000-0000-0000-000000000000"

// Write is a single pending write recorded against a checkpoint by a task,
// mirroring Python's `PendingWrite` (task_id, channel, value).
type Write struct {
	// TaskID identifies the task that produced the write (stamped by
	// Saver.PutWrites).
	TaskID string
	// TaskPath identifies the task's position within the run, mirroring
	// Python's `task_path` (PendingWrite / the checkpoint_writes column,
	// added there in migration v9). Stamped by Saver.PutWrites; all current
	// in-repo call sites pass "".
	TaskPath string
	// Channel is the state key written, or one of the Reserved* constants.
	Channel string
	// Value is the written value.
	Value any
}

// Tuple bundles a checkpoint with everything needed to resume from it,
// mirroring Python's `CheckpointTuple`.
type Tuple struct {
	Config     Config
	Checkpoint Checkpoint
	Metadata   Metadata
	// ParentConfig is the put-time position of the parent checkpoint (D3),
	// nil for a thread's first checkpoint.
	ParentConfig *Config
	// PendingWrites holds the writes recorded against this checkpoint via
	// PutWrites, in insertion order.
	PendingWrites []Write
}

// Serializer converts channel values, pending-write values, and checkpoint
// metadata to and from bytes for persistent Saver backends, mirroring the
// typed dumps/loads contract of Python's `SerializerProtocol`
// (`langgraph.checkpoint.serde.base`). The `typ` tag identifies the encoding
// so LoadsTyped can restore the original Go types that plain JSON would lose.
type Serializer interface {
	// DumpsTyped encodes v, returning a type tag and the encoded bytes.
	// Implementations reject values they cannot round-trip losslessly
	// rather than silently degrading them.
	DumpsTyped(v any) (typ string, data []byte, err error)
	// LoadsTyped decodes data previously produced by DumpsTyped with the
	// same tag, restoring the original value.
	LoadsTyped(typ string, data []byte) (any, error)
}

// Cache stores a completed graph task's writes keyed by a policy-computed
// cache key, so a later task with the same input replays the stored writes
// instead of re-executing the node (see graph.CachePolicy). It mirrors
// Python's `langgraph.cache.base.BaseCache`.
//
// Packaging divergence from Python (which ships `langgraph.cache.*`): the Go
// cache lives here beside Saver because checkpoint imports nothing from
// graph, keeping the dependency direction acyclic.
//
// ns namespaces entries (the executor uses "writes/<node>"); Clear removes a
// whole namespace. TTLs are absolute expiries checked on read (Python
// parity).
type Cache interface {
	// Get returns the writes stored under ns/key, or ok=false when no entry
	// exists or it has expired.
	Get(ctx context.Context, ns, key string) (writes []Write, ok bool, err error)
	// Set stores writes under ns/key; ttl is the entry's lifetime from now,
	// with ttl <= 0 meaning the entry never expires.
	Set(ctx context.Context, ns, key string, writes []Write, ttl time.Duration) error
	// Clear removes every entry in namespace ns.
	Clear(ctx context.Context, ns string) error
}

// ListOptions filters Saver.List results.
type ListOptions struct {
	// Before, when non-nil with a non-empty CheckpointID, restricts results
	// to checkpoints strictly before that one (older IDs, same thread and
	// namespace).
	Before *Config
	// Filter, when non-empty, restricts results to checkpoints whose
	// metadata contains the filter under Postgres @>-style containment (see
	// MetadataMatchesFilter). Filter keys are closed to source/step/parents
	// — the fields of Metadata. Filter is applied before Limit, mirroring
	// Python's WHERE-before-LIMIT ordering.
	Filter map[string]any
	// Limit caps the number of returned tuples; 0 means no limit.
	Limit int
}

// Saver persists versioned checkpoints and their pending writes, mirroring
// the read/write contract of Python's `BaseCheckpointSaver`.
//
// This is a breaking redesign of the M1 Saver (single latest checkpoint per
// thread, no context, no history): checkpoints are now immutable,
// ID-addressable snapshots retained per thread until DeleteThread.
//
// Python parity note — with_allowlist (base/__init__.py:713) is deliberately
// NOT ported: it exists to extend the msgpack strict-deserialization
// allowlist of JsonPlusSerializer/EncryptedSerializer. The Go serde
// (checkpoint/serde) has no msgpack at all; its JSON serializer is a closed
// type registry that already rejects unregistered types on BOTH encode and
// decode (serde/json.go:57), so there is no allowlist to extend and no
// per-saver clone machinery to mirror.
type Saver interface {
	// GetTuple returns the tuple for cfg — the checkpoint identified by
	// cfg.CheckpointID, or the latest when it is empty — or (nil, nil) when
	// no matching checkpoint exists.
	GetTuple(ctx context.Context, cfg Config) (*Tuple, error)
	// List returns the checkpoint history for cfg.ThreadID/cfg.CheckpointNS,
	// newest first, filtered by opts.
	List(ctx context.Context, cfg Config, opts ListOptions) ([]Tuple, error)
	// Put stores cp as a new checkpoint and returns the Config identifying
	// it. cfg carries the caller's current position: when cfg.CheckpointID
	// is non-empty it is recorded as the new checkpoint's parent link (D3).
	// newVersions, when non-nil, is merged into the stored ChannelVersions.
	Put(ctx context.Context, cfg Config, cp Checkpoint, md Metadata, newVersions map[string]int64) (Config, error)
	// PutWrites records writes (each stamped with taskID and taskPath)
	// against the pending writes of the checkpoint identified by cfg,
	// erroring when no such checkpoint exists. Re-writing the same task is
	// deduplicated per write slot: the first write to a regular channel
	// wins, while a batch whose channels are all reserved replaces the
	// stored values (Python's WRITES_IDX_MAP put_writes semantics, pinned
	// by the savertest contract suite).
	PutWrites(ctx context.Context, cfg Config, writes []Write, taskID, taskPath string) error
	// DeleteThread removes all checkpoints and pending writes for threadID.
	DeleteThread(ctx context.Context, threadID string) error
	// DeleteForRuns removes all checkpoints and pending writes whose
	// metadata RunID is in runIDs, across every thread and namespace,
	// mirroring Python's BaseCheckpointSaver.delete_for_runs
	// (base/__init__.py:331). An empty runIDs and unknown run IDs are no-op
	// successes. Checkpoints with an empty RunID never match.
	//
	// WARNING — DeltaChannel (base/__init__.py:340-346): deleting a run that
	// produced ancestor checkpoint writes — or the only delta snapshot — for
	// a still-live thread breaks reconstruction of any DeltaChannel whose
	// history depended on those rows. This port mirrors Python: the method
	// deletes unconditionally; the warning is documentation only, no
	// behavioral safeguard.
	DeleteForRuns(ctx context.Context, runIDs []string) error
	// CopyThread duplicates every checkpoint of srcThreadID — all
	// namespaces, full history including parent links — plus their pending
	// writes onto dstThreadID, mirroring Python's copy_thread
	// (base/__init__.py:350). Checkpoint IDs are preserved, so a dst
	// checkpoint colliding with an existing dst ID is replaced. A
	// nonexistent source is a no-op success; the source is never modified.
	CopyThread(ctx context.Context, srcThreadID, dstThreadID string) error
	// Prune removes checkpoints of the listed threads, mirroring Python's
	// prune (base/__init__.py:406-447) as upstream 0.7.0 implements it: every
	// shipping saver now runs the DeltaChannel-aware reference algorithm
	// (#224/#254; the postgres saver is upstream's reference implementation,
	// #10351, ported in postgres/prune.go). Per namespace it keeps the
	// keep_last most-recent checkpoints (1 by default — PruneKeepLatest with
	// no option is upstream keep_last=1) plus, for threads using a
	// DeltaChannel, the ancestor checkpoints the kept ones read their delta
	// history from: each channel's pending writes and stored values back to
	// the nearest snapshot (or inline value), walked past counter-less update
	// checkpoints; each kept checkpoint's parent is relinked onto the next
	// one kept; and the oldest checkpoint kept is stamped with zero counters
	// for every delta channel, so the next prune still knows the names after
	// the naming checkpoints are deleted. keep_last is not a strict storage
	// cap: DeltaChannel dependencies may keep more, including the whole
	// chain. WithKeepLast supplies the keep_last override; keep_last=0
	// removes all checkpoints and writes of the threads (it takes precedence
	// over the strategy, including PruneDeleteAll — PruneDeleteAll with no
	// option is keep_last=0, DeleteThread semantics).
	//
	// Errors (langgraph-redis #252, _resolve_prune_keep_last,
	// redis/base.py:1222-1246): an unknown strategy, a negative keep_last,
	// and an EMPTY thread_ids list are errors — Python raises ValueError on
	// the empty list (redis/base.py:1234-1235) and this port does the same
	// instead of the previous silent no-op. Unknown thread IDs remain no-op
	// successes. A cyclic parent chain discovered by the ancestor walk fails
	// that thread's prune before any of its checkpoints are deleted
	// (redis/__init__.py:1790-1795); the postgres saver instead ends the
	// keep window silently at the loop, its upstream's pinned behavior
	// (libs/checkpoint-postgres test_prune.py:442).
	Prune(ctx context.Context, threadIDs []string, strategy PruneStrategy, opts ...PruneOption) error
	// GetTranscript reads a transcript up to ref.Head in the thread and
	// namespace of cfg — the beta transcript API of Python's
	// BaseCheckpointSaver.get_transcript (base/__init__.py:616, #10089).
	// The method is on the interface because Python's contract puts it on
	// the base class (raising NotImplementedError); the Go analog of that
	// failure is ErrTranscriptNotSupported, returned by every saver except
	// MemorySaver (Python's InMemorySaver is likewise the only implementor).
	// A graph using the beta channels.TranscriptChannel with such a saver
	// fails earlier, at its first checkpoint write: the serde registry
	// rejects a TranscriptWrite the same way Python's Postgres/SQLite
	// serializers raise TypeError on a _TranscriptWrite (#10097).
	// Python also defines the async twin aget_transcript; Go's
	// context-based API needs no second method.
	GetTranscript(ctx context.Context, cfg Config, ref TranscriptRef) (Transcript, error)
}

// PruneStrategy selects how Saver.Prune trims a thread's checkpoints,
// mirroring Python's `strategy` literal (base/__init__.py:378).
type PruneStrategy string

const (
	// PruneKeepLatest retains the most recent checkpoint per namespace plus
	// what it reads its DeltaChannel history from (see Saver.Prune); exactly
	// upstream's keep_latest with the default keep_last=1.
	PruneKeepLatest PruneStrategy = "keep_latest"
	// PruneDeleteAll removes all checkpoints and writes of the thread
	// (DeleteThread semantics) — upstream's keep_last=0 default for delete.
	PruneDeleteAll PruneStrategy = "delete"
)

// Get returns the checkpoint identified by cfg without metadata, parent
// config, or pending writes — the Go analogue of Python's
// BaseCheckpointSaver.get (base/__init__.py:227), which is a concrete method
// delegating to get_tuple. Go interfaces cannot carry default
// implementations, so Get is a package-level helper over s.GetTuple.
func Get(ctx context.Context, s Saver, cfg Config) (*Checkpoint, error) {
	tup, err := s.GetTuple(ctx, cfg)
	if err != nil || tup == nil {
		return nil, err
	}
	return &tup.Checkpoint, nil
}
