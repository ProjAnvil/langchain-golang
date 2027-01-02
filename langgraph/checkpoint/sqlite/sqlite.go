package sqlite

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"time"

	_ "modernc.org/sqlite" // database/sql driver name `sqlite` (pure Go, no cgo)

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// setupSQL mirrors Python's `SqliteSaver.setup` exactly: WAL journal mode and
// the two-table schema (`libs/checkpoint-sqlite/.../sqlite/__init__.py`).
const setupSQL = `
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
`

const (
	insertCheckpointSQL = `INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) VALUES (?, ?, ?, ?, ?, ?, ?)`
	insertOrIgnoreSQL   = `INSERT OR IGNORE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
	insertOrReplaceSQL  = `INSERT OR REPLACE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
	// selectWritesSQL orders by the writes_sort_key (task_path, task_id,
	// idx) — the order live execution applies a superstep's tasks in (Python
	// #8544), so replaying order-sensitive reducers rebuilds the value the
	// run produced. Writes stored without a task path (graph input, older
	// rows) sort first, which is also where live execution applies input.
	selectWritesSQL = `SELECT task_id, task_path, channel, type, value FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ? ORDER BY task_path, task_id, idx`
)

// checkpointBlobType is the `type` column value for checkpoint blobs: the
// storedCheckpoint projection encoded as plain JSON.
const checkpointBlobType = "json"

// reservedWriteIdx maps reserved channels to the negative write idx used with
// INSERT OR REPLACE, approximating Python's WRITES_IDX_MAP
// `{ERROR: -1, SCHEDULED: -2, INTERRUPT: -3, RESUME: -4}`
// (`libs/checkpoint/langgraph/checkpoint/base/__init__.py:795`): the Go
// runtime has no SCHEDULED counterpart, so the -2 slot stays empty, and
// checkpoint.ReservedError is currently unused by the executor — its mapping
// is kept for forward compatibility.
//
// TASKS is NOT in Python's map — Python's TASKS writes go through the
// positional idx — and neither is Go's `__tasks__`: it takes the positional
// idx like any regular channel, so multiple `__tasks__` writes in one batch
// (a multi-destination Command.Goto) each occupy their own slot and ALL
// survive, matching Python and MemorySaver. (An earlier revision assigned
// `__tasks__` the reserved idx -2, collapsing same-batch `__tasks__` writes
// to one row; see doc.go for the pre-1.0 behavior-change note.)
// `__resume__` at idx -4 is lossless by construction: like Python
// (one RESUME write per interrupt() call whose value is the WHOLE
// accumulated scratchpad list, types.py:905-925), the Go executor persists
// the consumed resume prefix as a SINGLE write carrying the full ordered
// list (see graph.persistInterruptAndResume), so last-write-wins has
// nothing to collapse.
var reservedWriteIdx = map[string]int{
	checkpoint.ReservedError:     -1,
	checkpoint.ReservedInterrupt: -3,
	checkpoint.ReservedResume:    -4,
}

// Saver is a checkpoint.Saver backed by a SQLite database. It is safe for
// concurrent use: the underlying pool is limited to a single connection (the
// Go equivalent of Python's single connection guarded by a lock), which also
// keeps `:memory:` databases consistent across calls.
type Saver struct {
	db    *sql.DB
	serde checkpoint.Serializer
}

var _ checkpoint.Saver = (*Saver)(nil)

// New opens (creating if needed) the SQLite database at path — or an
// in-memory database for `:memory:` — applies the schema, and returns a Saver
// persisting through serde. An empty path opens a private temporary on-disk
// database that is deleted when the Saver is closed (modernc.org/sqlite
// empty-DSN behavior). The caller must Close the Saver.
func New(path string, serde checkpoint.Serializer) (*Saver, error) {
	if serde == nil {
		return nil, errors.New("sqlite: New requires a non-nil checkpoint.Serializer")
	}
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, fmt.Errorf("sqlite: open %q: %w", path, err)
	}
	// One connection serializes all access (SQLite allows a single writer)
	// and gives `:memory:` a single, stable database.
	db.SetMaxOpenConns(1)
	if _, err := db.Exec(setupSQL); err != nil {
		err = fmt.Errorf("sqlite: setup %q: %w", path, err)
		closeWithError(db, &err)
		return nil, err
	}
	if err := ensureTaskPathColumn(db); err != nil {
		closeWithError(db, &err)
		return nil, err
	}
	return &Saver{db: db, serde: serde}, nil
}

// ensureTaskPathColumn adds the task_path column to writes tables created
// before the M5 schema evolution (Python added task_path in migration v9;
// Go sqlite savers created before M5 lack it).
func ensureTaskPathColumn(db *sql.DB) (retErr error) {
	rows, err := db.Query(`PRAGMA table_info(writes)`)
	if err != nil {
		return fmt.Errorf("sqlite: inspect writes schema: %w", err)
	}
	defer closeWithError(rows, &retErr)
	for rows.Next() {
		var cid int
		var name, typ string
		var notNull int
		var dflt any
		var pk int
		if err := rows.Scan(&cid, &name, &typ, &notNull, &dflt, &pk); err != nil {
			return fmt.Errorf("sqlite: inspect writes schema: %w", err)
		}
		if name == "task_path" {
			return rows.Err()
		}
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("sqlite: inspect writes schema: %w", err)
	}
	if _, err := db.Exec(`ALTER TABLE writes ADD COLUMN task_path TEXT NOT NULL DEFAULT ''`); err != nil {
		return fmt.Errorf("sqlite: add writes.task_path column: %w", err)
	}
	return nil
}

// Close closes the underlying database.
func (s *Saver) Close() error {
	return s.db.Close()
}

// GetTuple implements checkpoint.Saver.
func (s *Saver) GetTuple(ctx context.Context, cfg checkpoint.Config) (*checkpoint.Tuple, error) {
	var row *sql.Row
	if cfg.CheckpointID != "" {
		row = s.db.QueryRowContext(ctx,
			`SELECT thread_id, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?`,
			cfg.ThreadID, cfg.CheckpointNS, cfg.CheckpointID)
	} else {
		row = s.db.QueryRowContext(ctx,
			`SELECT thread_id, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC LIMIT 1`,
			cfg.ThreadID, cfg.CheckpointNS)
	}
	tup, err := s.buildTuple(ctx, cfg.CheckpointNS, row)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return tup, nil
}

// buildTuple scans a single checkpoints row and assembles its full Tuple.
// Safe on the single pooled connection: *sql.Row.Scan fully consumes the row.
func (s *Saver) buildTuple(ctx context.Context, ns string, row *sql.Row) (*checkpoint.Tuple, error) {
	raw, err := scanCheckpointRow(row)
	if err != nil {
		return nil, err
	}
	return s.finishTuple(ctx, ns, raw)
}

// List implements checkpoint.Saver: newest (highest checkpoint ID) first,
// restricted to IDs strictly before opts.Before and to metadata containing
// opts.Filter, capped by opts.Limit. With a non-empty Filter the SQL query
// omits LIMIT — filtering happens in process and must precede the limit,
// mirroring Python's WHERE-before-LIMIT ordering.
func (s *Saver) List(ctx context.Context, cfg checkpoint.Config, opts checkpoint.ListOptions) ([]checkpoint.Tuple, error) {
	query := `SELECT thread_id, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ?`
	args := []any{cfg.ThreadID, cfg.CheckpointNS}
	if opts.Before != nil && opts.Before.CheckpointID != "" {
		query += ` AND checkpoint_id < ?`
		args = append(args, opts.Before.CheckpointID)
	}
	query += ` ORDER BY checkpoint_id DESC`
	if opts.Limit > 0 && len(opts.Filter) == 0 {
		query += ` LIMIT ?`
		args = append(args, opts.Limit)
	}
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("sqlite: list thread %q: %w", cfg.ThreadID, err)
	}
	// Scan every row BEFORE decoding any of them: with a single pooled
	// connection, running the per-checkpoint writes query while this result
	// set is still open would deadlock the pool.
	var raw []rawCheckpointRow
	for rows.Next() {
		r, err := scanCheckpointRow(rows)
		if err != nil {
			return nil, fmt.Errorf("sqlite: list thread %q: %w", cfg.ThreadID, errors.Join(err, rows.Close()))
		}
		raw = append(raw, r)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("sqlite: list thread %q: %w", cfg.ThreadID, errors.Join(err, rows.Close()))
	}
	if err := rows.Close(); err != nil {
		return nil, fmt.Errorf("sqlite: list thread %q: %w", cfg.ThreadID, err)
	}

	out := make([]checkpoint.Tuple, 0, len(raw))
	for _, r := range raw {
		tup, err := s.finishTuple(ctx, cfg.CheckpointNS, r)
		if err != nil {
			return nil, err
		}
		if !checkpoint.MetadataMatchesFilter(tup.Metadata, opts.Filter) {
			continue
		}
		out = append(out, *tup)
		if opts.Limit > 0 && len(opts.Filter) > 0 && len(out) >= opts.Limit {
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
		return checkpoint.Config{}, fmt.Errorf("sqlite: encode checkpoint %q: %w", cp.ID, err)
	}
	mdBlob, err := encodeMetadata(md)
	if err != nil {
		return checkpoint.Config{}, fmt.Errorf("sqlite: encode metadata for %q: %w", cp.ID, err)
	}
	var parent *string
	if cfg.CheckpointID != "" {
		parent = &cfg.CheckpointID
	}
	if _, err := s.db.ExecContext(ctx, insertCheckpointSQL,
		cfg.ThreadID, cfg.CheckpointNS, cp.ID, parent, checkpointBlobType, blob, mdBlob); err != nil {
		return checkpoint.Config{}, fmt.Errorf("sqlite: put checkpoint %q: %w", cp.ID, err)
	}
	return checkpoint.Config{ThreadID: cfg.ThreadID, CheckpointNS: cfg.CheckpointNS, CheckpointID: cp.ID}, nil
}

// PutWrites implements checkpoint.Saver. The insert mode is a BATCH-level
// decision mirroring Python's `SqliteSaver.put_writes`: when EVERY write in
// the batch targets a reserved channel, rows use INSERT OR REPLACE with the
// reserved negative idx (re-invocation overwrites); otherwise rows use
// INSERT OR IGNORE with the positional idx (first write wins). Reserved
// channels keep their negative idx even in mixed batches, like Python's
// `WRITES_IDX_MAP.get(channel, idx)`.
func (s *Saver) PutWrites(ctx context.Context, cfg checkpoint.Config, writes []checkpoint.Write, taskID, taskPath string) (retErr error) {
	cpID, err := s.resolveCheckpointID(ctx, cfg)
	if err != nil {
		return err
	}
	query := insertOrIgnoreSQL
	if allReserved(writes) {
		query = insertOrReplaceSQL
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: put writes for checkpoint %q: %w", cpID, err)
	}
	defer rollbackWithError(tx, &retErr)
	stmt, err := tx.PrepareContext(ctx, query)
	if err != nil {
		return fmt.Errorf("sqlite: put writes for checkpoint %q: %w", cpID, err)
	}
	defer closeWithError(stmt, &retErr)
	for i, w := range writes {
		idx := i
		if reserved, ok := reservedWriteIdx[w.Channel]; ok {
			idx = reserved
		}
		typ, data, err := s.serde.DumpsTyped(w.Value)
		if err != nil {
			return fmt.Errorf("sqlite: encode write %d to channel %q: %w", i, w.Channel, err)
		}
		if _, err := stmt.ExecContext(ctx, cfg.ThreadID, cfg.CheckpointNS, cpID, taskID, idx, w.Channel, typ, data, taskPath); err != nil {
			return fmt.Errorf("sqlite: put write %d to channel %q: %w", i, w.Channel, err)
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: put writes for checkpoint %q: %w", cpID, err)
	}
	return nil
}

// DeleteThread implements checkpoint.Saver.
func (s *Saver) DeleteThread(ctx context.Context, threadID string) (retErr error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: delete thread %q: %w", threadID, err)
	}
	defer rollbackWithError(tx, &retErr)
	if _, err := tx.ExecContext(ctx, `DELETE FROM checkpoints WHERE thread_id = ?`, threadID); err != nil {
		return fmt.Errorf("sqlite: delete thread %q: %w", threadID, err)
	}
	if _, err := tx.ExecContext(ctx, `DELETE FROM writes WHERE thread_id = ?`, threadID); err != nil {
		return fmt.Errorf("sqlite: delete thread %q: %w", threadID, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: delete thread %q: %w", threadID, err)
	}
	return nil
}

// DeleteForRuns implements checkpoint.Saver: every checkpoint whose metadata
// run_id is listed, plus its writes, across all threads and namespaces
// (json_extract reads the metadata blob's run_id; NULL — no run_id — never
// matches because runIDs entries are non-empty strings and a SQL NULL never
// equals an IN-list element). The DeltaChannel warning on the Saver
// interface (base/__init__.py:340-346) applies: deleting a run can sever a
// live thread's delta-channel ancestor history — documented only, mirroring
// Python.
func (s *Saver) DeleteForRuns(ctx context.Context, runIDs []string) (retErr error) {
	if len(runIDs) == 0 {
		return nil
	}
	placeholders := make([]string, len(runIDs))
	args := make([]any, len(runIDs))
	for i, id := range runIDs {
		placeholders[i] = "?"
		args[i] = id
	}
	in := strings.Join(placeholders, ", ")
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: delete for runs: %w", err)
	}
	defer rollbackWithError(tx, &retErr)
	if _, err := tx.ExecContext(ctx,
		`DELETE FROM writes WHERE (thread_id, checkpoint_ns, checkpoint_id) IN (SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints WHERE json_extract(metadata, '$.run_id') IN (`+in+`))`,
		args...); err != nil {
		return fmt.Errorf("sqlite: delete writes for runs: %w", err)
	}
	if _, err := tx.ExecContext(ctx,
		`DELETE FROM checkpoints WHERE json_extract(metadata, '$.run_id') IN (`+in+`)`,
		args...); err != nil {
		return fmt.Errorf("sqlite: delete checkpoints for runs: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: delete for runs: %w", err)
	}
	return nil
}

// CopyThread implements checkpoint.Saver: INSERT ... SELECT with the thread
// replaced, preserving checkpoint IDs, namespaces, parent links, and writes
// (Python's copy_thread must carry the complete parent chain,
// base/__init__.py:361-371). A nonexistent source inserts nothing.
func (s *Saver) CopyThread(ctx context.Context, srcThreadID, dstThreadID string) (retErr error) {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: copy thread %q -> %q: %w", srcThreadID, dstThreadID, err)
	}
	defer rollbackWithError(tx, &retErr)
	if _, err := tx.ExecContext(ctx,
		`INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) SELECT ?, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ?`,
		dstThreadID, srcThreadID); err != nil {
		return fmt.Errorf("sqlite: copy checkpoints %q -> %q: %w", srcThreadID, dstThreadID, err)
	}
	if _, err := tx.ExecContext(ctx,
		`INSERT OR REPLACE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path) SELECT ?, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path FROM writes WHERE thread_id = ?`,
		dstThreadID, srcThreadID); err != nil {
		return fmt.Errorf("sqlite: copy writes %q -> %q: %w", srcThreadID, dstThreadID, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: copy thread %q -> %q: %w", srcThreadID, dstThreadID, err)
	}
	return nil
}

// Prune implements checkpoint.Saver with the reference 0.7.0 algorithm
// (postgres/prune.go, upstream #224/#254; Python base/__init__.py:406-447):
// per namespace it keeps the keep_last most-recent checkpoints plus — for
// DeltaChannel threads — the ancestors the kept ones read their delta history
// from (checkpoint.PruneAncestorsToKeep over each row's inline channel values
// and pending writes), relinks each kept checkpoint's parent onto the next
// one kept, and stamps zero delta-channel counters onto the oldest one kept
// for the next prune. keep_last=0 removes the thread's checkpoints and
// writes. Everything runs in one transaction per call, so a failure (unknown
// strategy, negative keep_last, empty thread list, cyclic ancestry per #252)
// leaves every thread untouched; unknown threads are no-ops. The keep rows'
// original parent chains are read before any DELETE so relinks compress
// through deleted checkpoints.
func (s *Saver) Prune(ctx context.Context, threadIDs []string, strategy checkpoint.PruneStrategy, opts ...checkpoint.PruneOption) (retErr error) {
	keepLast, err := checkpoint.ResolvePruneKeepLast(strategy, opts)
	if err != nil {
		return fmt.Errorf("sqlite: prune: %w", err)
	}
	if len(threadIDs) == 0 {
		return fmt.Errorf("sqlite: prune: thread_ids must be a non-empty sequence")
	}
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("sqlite: prune: %w", err)
	}
	defer rollbackWithError(tx, &retErr)
	for _, threadID := range threadIDs {
		if keepLast == 0 {
			for _, table := range []string{"writes", "checkpoints"} {
				if _, err := tx.ExecContext(ctx, `DELETE FROM `+table+` WHERE thread_id = ?`, threadID); err != nil {
					return fmt.Errorf("sqlite: prune(delete) thread %q: %w", threadID, err)
				}
			}
			continue
		}
		if err := s.pruneKeepLatestTx(ctx, tx, threadID, keepLast); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("sqlite: prune: %w", err)
	}
	return nil
}

// sqlitePruneRow is one loaded checkpoints row of a pruned thread, decoded
// down to the fields the keep walk needs.
type sqlitePruneRow struct {
	ns     string
	id     string
	parent sql.NullString
	// inline names the channels storing a value in the blob (envelope or
	// plain — presence is the seed test, per checkpoint.PruneNode.Inline).
	inline []string
	// envelopes names the channels whose stored value is a delta snapshot.
	envelopes []string
	source    string
	counters  []string
	md        checkpoint.Metadata
}

// sqlitePruneBlob is the lean projection of a stored checkpoint blob prune
// reads: the inline channel-value map only. Values stay raw — a delta
// snapshot is detected by its {"type": "__delta_snapshot__"} discriminator
// (checkpoint.DeltaSnapshotMarker), not decoded.
type sqlitePruneBlob struct {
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

// pruneKeepLatestTx applies keep_latest (keepLast >= 1) to one thread inside
// the caller's transaction.
func (s *Saver) pruneKeepLatestTx(ctx context.Context, tx *sql.Tx, threadID string, keepLast int) error {
	rows, err := tx.QueryContext(ctx,
		`SELECT checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata FROM checkpoints WHERE thread_id = ?`,
		threadID)
	if err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load checkpoints: %w", threadID, err)
	}
	var cps []sqlitePruneRow
	for rows.Next() {
		var r sqlitePruneRow
		var blob []byte
		var mdBlob []byte
		if err := rows.Scan(&r.ns, &r.id, &r.parent, &blob, &mdBlob); err != nil {
			return fmt.Errorf("sqlite: prune thread %q: scan checkpoint: %w", threadID, errors.Join(err, rows.Close()))
		}
		md, err := decodeMetadata(mdBlob)
		if err != nil {
			return fmt.Errorf("sqlite: prune thread %q: decode metadata of %q: %w", threadID, r.id, errors.Join(err, rows.Close()))
		}
		r.md = md
		r.source = md.Source
		for ch := range md.CountersSinceDeltaSnapshot {
			r.counters = append(r.counters, ch)
		}
		var proj sqlitePruneBlob
		if err := json.Unmarshal(blob, &proj); err != nil {
			return fmt.Errorf("sqlite: prune thread %q: decode blob of %q: %w", threadID, r.id, errors.Join(err, rows.Close()))
		}
		for ch, raw := range proj.ChannelValues {
			r.inline = append(r.inline, ch)
			if blobDeltaSnapshotType(raw) {
				r.envelopes = append(r.envelopes, ch)
			}
		}
		cps = append(cps, r)
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load checkpoints: %w", threadID, errors.Join(err, rows.Close()))
	}
	if err := rows.Close(); err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load checkpoints: %w", threadID, err)
	}

	// Pending-write channels per checkpoint (the postgres pruneWrittenSQL
	// reading, postgres/prune.go:121-123): delta reconstruction replays
	// ancestor writes, so a write-only ancestor is load-bearing.
	wrows, err := tx.QueryContext(ctx,
		`SELECT DISTINCT checkpoint_ns, checkpoint_id, channel FROM writes WHERE thread_id = ?`, threadID)
	if err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load writes: %w", threadID, err)
	}
	written := map[string][]string{} // ns + "\x00" + checkpoint id -> channels
	for wrows.Next() {
		var ns, id, channel string
		if err := wrows.Scan(&ns, &id, &channel); err != nil {
			return fmt.Errorf("sqlite: prune thread %q: scan write: %w", threadID, errors.Join(err, wrows.Close()))
		}
		key := ns + "\x00" + id
		written[key] = append(written[key], channel)
	}
	if err := wrows.Err(); err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load writes: %w", threadID, errors.Join(err, wrows.Close()))
	}
	if err := wrows.Close(); err != nil {
		return fmt.Errorf("sqlite: prune thread %q: load writes: %w", threadID, err)
	}

	// Group rows per namespace, newest first.
	perNS := map[string][]sqlitePruneRow{}
	for _, r := range cps {
		perNS[r.ns] = append(perNS[r.ns], r)
	}
	type nsPlan struct {
		ns            string
		rows          []sqlitePruneRow
		ids           []string // newest first
		kept          []string
		deltaChannels []string
	}
	var plans []nsPlan
	namespaces := make([]string, 0, len(perNS))
	for ns := range perNS {
		namespaces = append(namespaces, ns)
	}
	slices.Sort(namespaces)
	for _, ns := range namespaces {
		rowsOfNS := perNS[ns]
		slices.SortFunc(rowsOfNS, func(a, b sqlitePruneRow) int { return cmp.Compare(b.id, a.id) })
		if len(rowsOfNS) <= keepLast {
			continue // the retention window covers the namespace
		}
		plan := nsPlan{ns: ns, rows: rowsOfNS, ids: make([]string, len(rowsOfNS))}
		for i, r := range rowsOfNS {
			plan.ids[i] = r.id
		}
		plan.kept = slices.Clone(plan.ids[:keepLast])
		// The namespace's DeltaChannels: counters keys plus snapshot-envelope
		// channels across all its checkpoints (PRUNE_DELTA_CHANNELS_SQL).
		for _, r := range rowsOfNS {
			plan.deltaChannels = append(plan.deltaChannels, r.counters...)
			plan.deltaChannels = append(plan.deltaChannels, r.envelopes...)
		}
		slices.Sort(plan.deltaChannels)
		plan.deltaChannels = slices.Compact(plan.deltaChannels)
		if len(plan.deltaChannels) > 0 {
			nodes := make(map[string]checkpoint.PruneNode, len(rowsOfNS))
			for _, r := range rowsOfNS {
				nodes[r.id] = checkpoint.PruneNode{
					Parent:   r.parent.String,
					Inline:   r.inline,
					Written:  written[ns+"\x00"+r.id],
					Counters: r.counters,
					NamesAll: r.source == "loop" || len(r.counters) > 0,
				}
			}
			for _, head := range plan.kept {
				read, err := checkpoint.PruneAncestorsToKeep(head, plan.deltaChannels, nodes)
				if err != nil {
					return fmt.Errorf("sqlite: prune thread %q (ns %q): %w", threadID, ns, err)
				}
				plan.kept = append(plan.kept, read...)
			}
			plan.kept = dedupKeepFirst(plan.kept)
		}
		plans = append(plans, plan)
	}

	// Apply: relink kept parents, delete the rest (writes first, like the
	// previous shape), stamp the oldest kept's counters.
	for _, plan := range plans {
		keptSet := make(map[string]bool, len(plan.kept))
		for _, id := range plan.kept {
			keptSet[id] = true
		}
		parentByID := make(map[string]string, len(plan.rows))
		for _, r := range plan.rows {
			parentByID[r.id] = r.parent.String
		}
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
				if _, err := tx.ExecContext(ctx,
					`UPDATE checkpoints SET parent_checkpoint_id = ? WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?`,
					nullStringOr(relinked), threadID, plan.ns, id); err != nil {
					return fmt.Errorf("sqlite: prune thread %q (ns %q): relink %q: %w", threadID, plan.ns, id, err)
				}
			}
		}
		evicted := make([]string, 0, len(plan.ids)-len(plan.kept))
		for _, id := range plan.ids[keepLast:] {
			if !keptSet[id] {
				evicted = append(evicted, id)
			}
		}
		if len(evicted) > 0 {
			for _, table := range []string{"writes", "checkpoints"} {
				if err := deleteRowsByIDs(ctx, tx, table, threadID, plan.ns, evicted); err != nil {
					return err
				}
			}
		}
		if len(plan.deltaChannels) > 0 {
			oldest := plan.kept[0]
			for _, id := range plan.kept[1:] {
				if id < oldest {
					oldest = id
				}
			}
			var stampRow *sqlitePruneRow
			for i := range plan.rows {
				if plan.rows[i].id == oldest {
					stampRow = &plan.rows[i]
					break
				}
			}
			counters := make(map[string][2]int, len(stampRow.md.CountersSinceDeltaSnapshot)+len(plan.deltaChannels))
			maps.Copy(counters, stampRow.md.CountersSinceDeltaSnapshot)
			for _, ch := range plan.deltaChannels {
				if _, ok := counters[ch]; !ok {
					counters[ch] = [2]int{0, 0}
				}
			}
			stampRow.md.CountersSinceDeltaSnapshot = counters
			mdBlob, err := encodeMetadata(stampRow.md)
			if err != nil {
				return fmt.Errorf("sqlite: prune thread %q (ns %q): encode counters stamp: %w", threadID, plan.ns, err)
			}
			if _, err := tx.ExecContext(ctx,
				`UPDATE checkpoints SET metadata = ? WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?`,
				mdBlob, threadID, plan.ns, oldest); err != nil {
				return fmt.Errorf("sqlite: prune thread %q (ns %q): stamp counters on %q: %w", threadID, plan.ns, oldest, err)
			}
		}
	}
	return nil
}

// deleteRowsByIDs deletes one table's rows of (threadID, ns) whose
// checkpoint_id is in ids, chunked to stay under SQLite's variable limit.
func deleteRowsByIDs(ctx context.Context, tx *sql.Tx, table, threadID, ns string, ids []string) error {
	const chunk = 500
	for start := 0; start < len(ids); start += chunk {
		end := min(start+chunk, len(ids))
		part := ids[start:end]
		placeholders := strings.Repeat("?,", len(part))
		placeholders = placeholders[:len(placeholders)-1]
		args := make([]any, 0, len(part)+2)
		args = append(args, threadID, ns)
		for _, id := range part {
			args = append(args, id)
		}
		if _, err := tx.ExecContext(ctx,
			`DELETE FROM `+table+` WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id IN (`+placeholders+`)`,
			args...); err != nil {
			return fmt.Errorf("sqlite: prune: delete %s of thread %q (ns %q): %w", table, threadID, ns, err)
		}
	}
	return nil
}

// nullStringOr converts "" to a SQL NULL parent link.
func nullStringOr(s string) any {
	if s == "" {
		return nil
	}
	return s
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

// resolveCheckpointID resolves cfg to a stored checkpoint ID — cfg's own ID,
// or the latest for the thread/namespace when empty — and errors when no such
// checkpoint exists, matching MemorySaver's PutWrites behavior.
func (s *Saver) resolveCheckpointID(ctx context.Context, cfg checkpoint.Config) (string, error) {
	if cfg.CheckpointID != "" {
		var id string
		err := s.db.QueryRowContext(ctx,
			`SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?`,
			cfg.ThreadID, cfg.CheckpointNS, cfg.CheckpointID).Scan(&id)
		if errors.Is(err, sql.ErrNoRows) {
			return "", fmt.Errorf("sqlite: PutWrites: no checkpoint %q for thread %q (ns %q)",
				cfg.CheckpointID, cfg.ThreadID, cfg.CheckpointNS)
		}
		if err != nil {
			return "", fmt.Errorf("sqlite: PutWrites: %w", err)
		}
		return id, nil
	}
	var id string
	err := s.db.QueryRowContext(ctx,
		`SELECT checkpoint_id FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC LIMIT 1`,
		cfg.ThreadID, cfg.CheckpointNS).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return "", fmt.Errorf("sqlite: PutWrites: no checkpoint %q for thread %q (ns %q)",
			cfg.CheckpointID, cfg.ThreadID, cfg.CheckpointNS)
	}
	if err != nil {
		return "", fmt.Errorf("sqlite: PutWrites: %w", err)
	}
	return id, nil
}

// allReserved reports whether every write in the batch targets a reserved
// channel (the empty batch vacuously qualifies, as in Python's `all(...)`,
// and inserts nothing either way).
func allReserved(writes []checkpoint.Write) bool {
	for _, w := range writes {
		if _, ok := reservedWriteIdx[w.Channel]; !ok {
			return false
		}
	}
	return true
}

// rowScanner abstracts *sql.Row / *sql.Rows so one scan path serves both
// GetTuple and List.
type rowScanner interface {
	Scan(dest ...any) error
}

// rawCheckpointRow is one scanned checkpoints row, not yet decoded.
type rawCheckpointRow struct {
	threadID string
	cpID     string
	parent   sql.NullString
	typ      string
	blob     []byte
	mdBlob   []byte
}

// scanCheckpointRow scans one row of (thread_id, checkpoint_id,
// parent_checkpoint_id, type, checkpoint, metadata).
func scanCheckpointRow(row rowScanner) (rawCheckpointRow, error) {
	var r rawCheckpointRow
	err := row.Scan(&r.threadID, &r.cpID, &r.parent, &r.typ, &r.blob, &r.mdBlob)
	return r, err
}

// finishTuple decodes a scanned checkpoints row and assembles the full Tuple,
// including pending writes ordered by task_id, idx as in Python.
func (s *Saver) finishTuple(ctx context.Context, ns string, r rawCheckpointRow) (*checkpoint.Tuple, error) {
	cp, err := s.decodeCheckpoint(r.typ, r.blob)
	if err != nil {
		return nil, fmt.Errorf("sqlite: decode checkpoint %q: %w", r.cpID, err)
	}
	md, err := decodeMetadata(r.mdBlob)
	if err != nil {
		return nil, fmt.Errorf("sqlite: decode metadata for %q: %w", r.cpID, err)
	}
	writes, err := s.loadWrites(ctx, r.threadID, ns, r.cpID)
	if err != nil {
		return nil, err
	}
	tup := &checkpoint.Tuple{
		Config:        checkpoint.Config{ThreadID: r.threadID, CheckpointNS: ns, CheckpointID: r.cpID},
		Checkpoint:    cp,
		Metadata:      md,
		PendingWrites: writes,
	}
	if r.parent.Valid {
		tup.ParentConfig = &checkpoint.Config{ThreadID: r.threadID, CheckpointNS: ns, CheckpointID: r.parent.String}
	}
	return tup, nil
}

// loadWrites returns the pending writes recorded against a checkpoint,
// ordered by (task_id, idx) exactly like Python's `SqliteSaver`.
func (s *Saver) loadWrites(ctx context.Context, threadID, ns, cpID string) (_ []checkpoint.Write, retErr error) {
	rows, err := s.db.QueryContext(ctx, selectWritesSQL, threadID, ns, cpID)
	if err != nil {
		return nil, fmt.Errorf("sqlite: load writes for checkpoint %q: %w", cpID, err)
	}
	defer closeWithError(rows, &retErr)

	var out []checkpoint.Write
	for rows.Next() {
		var w checkpoint.Write
		var typ string
		var data []byte
		if err := rows.Scan(&w.TaskID, &w.TaskPath, &w.Channel, &typ, &data); err != nil {
			return nil, fmt.Errorf("sqlite: load writes for checkpoint %q: %w", cpID, err)
		}
		v, err := s.serde.LoadsTyped(typ, data)
		if err != nil {
			return nil, fmt.Errorf("sqlite: decode write to channel %q: %w", w.Channel, err)
		}
		w.Value = v
		out = append(out, w)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("sqlite: load writes for checkpoint %q: %w", cpID, err)
	}
	return out, nil
}

func closeWithError(closer io.Closer, retErr *error) {
	if err := closer.Close(); err != nil {
		*retErr = errors.Join(*retErr, fmt.Errorf("sqlite: close: %w", err))
	}
}

func rollbackWithError(tx interface{ Rollback() error }, retErr *error) {
	if err := tx.Rollback(); err != nil && !errors.Is(err, sql.ErrTxDone) {
		*retErr = errors.Join(*retErr, fmt.Errorf("sqlite: rollback: %w", err))
	}
}

// encodeValue runs one channel value / write value through the serde.
func (s *Saver) encodeValue(v any) (storedValue, error) {
	typ, data, err := s.serde.DumpsTyped(v)
	if err != nil {
		return storedValue{}, err
	}
	return storedValue{Type: typ, Data: data}, nil
}

// decodeValue restores a value encoded by encodeValue.
func (s *Saver) decodeValue(sv storedValue) (any, error) {
	return s.serde.LoadsTyped(sv.Type, sv.Data)
}

// storedCheckpoint is the JSON-safe projection of checkpoint.Checkpoint
// persisted in the checkpoints table's `checkpoint` blob column, encoded as
// plain JSON (blob `type` = "json"):
//   - V, ID: plain fields; TS as RFC3339Nano via encoding/json's time.Time
//     handling.
//   - ChannelValues: each value individually through the Serializer (type tag
//     plus data) so typed values — `[]string`, `[]messages.Message`, `int`,
//     `types.Interrupt`, ... — round-trip exactly instead of degrading to
//     JSON-decoded `[]any` / `float64`.
//   - ChannelVersions / VersionsSeen: plain JSON integer maps (Go-typed
//     fields, so encoding/json restores them exactly).
//   - Next: planned tasks; Arg values through the Serializer like channel
//     values.
type storedCheckpoint struct {
	V               int                         `json:"v"`
	ID              string                      `json:"id"`
	TS              time.Time                   `json:"ts"`
	ChannelValues   map[string]storedValue      `json:"channel_values,omitempty"`
	ChannelVersions map[string]int64            `json:"channel_versions,omitempty"`
	VersionsSeen    map[string]map[string]int64 `json:"versions_seen,omitempty"`
	Next            []storedTask                `json:"next,omitempty"`
}

// storedValue is one serde-typed value embedded in the checkpoint blob.
type storedValue struct {
	Type string          `json:"type"`
	Data json.RawMessage `json:"data"`
}

// storedTask is the projection of checkpoint.PlannedTask.
type storedTask struct {
	ID   string                 `json:"id"`
	Node string                 `json:"node"`
	Arg  map[string]storedValue `json:"arg,omitempty"`
}

// encodeCheckpoint projects cp into its JSON-safe stored form and marshals it.
func (s *Saver) encodeCheckpoint(cp checkpoint.Checkpoint) ([]byte, error) {
	proj := storedCheckpoint{
		V:               cp.V,
		ID:              cp.ID,
		TS:              cp.TS,
		ChannelVersions: cp.ChannelVersions,
		VersionsSeen:    cp.VersionsSeen,
	}
	if cp.ChannelValues != nil {
		proj.ChannelValues = make(map[string]storedValue, len(cp.ChannelValues))
		for channel, v := range cp.ChannelValues {
			sv, err := s.encodeValue(v)
			if err != nil {
				return nil, fmt.Errorf("channel %q: %w", channel, err)
			}
			proj.ChannelValues[channel] = sv
		}
	}
	if cp.Next != nil {
		proj.Next = make([]storedTask, len(cp.Next))
		for i, task := range cp.Next {
			st := storedTask{ID: task.ID, Node: task.Node}
			if task.Arg != nil {
				st.Arg = make(map[string]storedValue, len(task.Arg))
				for k, v := range task.Arg {
					sv, err := s.encodeValue(v)
					if err != nil {
						return nil, fmt.Errorf("next task %q arg %q: %w", task.ID, k, err)
					}
					st.Arg[k] = sv
				}
			}
			proj.Next[i] = st
		}
	}
	return json.Marshal(proj)
}

// decodeCheckpoint restores a Checkpoint from its stored blob. typ must be
// checkpointBlobType — the projection is always plain JSON.
func (s *Saver) decodeCheckpoint(typ string, blob []byte) (checkpoint.Checkpoint, error) {
	if typ != checkpointBlobType {
		return checkpoint.Checkpoint{}, fmt.Errorf("unknown checkpoint blob type %q", typ)
	}
	var proj storedCheckpoint
	if err := json.Unmarshal(blob, &proj); err != nil {
		return checkpoint.Checkpoint{}, err
	}
	cp := checkpoint.Checkpoint{
		V:               proj.V,
		ID:              proj.ID,
		TS:              proj.TS,
		ChannelVersions: proj.ChannelVersions,
		VersionsSeen:    proj.VersionsSeen,
	}
	if proj.ChannelValues != nil {
		cp.ChannelValues = make(map[string]any, len(proj.ChannelValues))
		for channel, sv := range proj.ChannelValues {
			v, err := s.decodeValue(sv)
			if err != nil {
				return checkpoint.Checkpoint{}, fmt.Errorf("channel %q: %w", channel, err)
			}
			// Pre-v0.19.2 checkpoints spell ReservedTasks as __tasks__;
			// rename on load so pending Sends keep resuming.
			if channel == checkpoint.LegacyTasksKey {
				channel = checkpoint.ReservedTasks
			}
			cp.ChannelValues[channel] = v
		}
	}
	if proj.Next != nil {
		cp.Next = make([]checkpoint.PlannedTask, len(proj.Next))
		for i, st := range proj.Next {
			task := checkpoint.PlannedTask{ID: st.ID, Node: st.Node}
			if st.Arg != nil {
				task.Arg = make(map[string]any, len(st.Arg))
				for k, sv := range st.Arg {
					v, err := s.decodeValue(sv)
					if err != nil {
						return checkpoint.Checkpoint{}, fmt.Errorf("next task %q arg %q: %w", st.ID, k, err)
					}
					task.Arg[k] = v
				}
			}
			cp.Next[i] = task
		}
	}
	return cp, nil
}

// storedMetadata is the plain-JSON projection of checkpoint.Metadata persisted
// in the `metadata` blob column, mirroring Python's `json.dumps(metadata)`.
// CountersSinceDeltaSnapshot is persisted since the 0.7.0 prune wave: the
// reference prune discovers a namespace's DeltaChannels from those keys
// (PRUNE_DELTA_CHANNELS_SQL, libs/checkpoint-postgres base.py:184-212), and
// the executor restores its snapshot cadence from the same field on resume
// (snapshot.go deltaCounters) — rows written before the field existed decode
// with nil counters, exactly as before.
type storedMetadata struct {
	Source                     string            `json:"source"`
	Step                       int               `json:"step"`
	Parents                    map[string]string `json:"parents,omitempty"`
	RunID                      string            `json:"run_id,omitempty"`
	CountersSinceDeltaSnapshot map[string][2]int `json:"counters_since_delta_snapshot,omitempty"`
}

func encodeMetadata(md checkpoint.Metadata) ([]byte, error) {
	return json.Marshal(storedMetadata{
		Source:                     md.Source,
		Step:                       md.Step,
		Parents:                    md.Parents,
		RunID:                      md.RunID,
		CountersSinceDeltaSnapshot: md.CountersSinceDeltaSnapshot,
	})
}

func decodeMetadata(blob []byte) (checkpoint.Metadata, error) {
	if len(blob) == 0 {
		return checkpoint.Metadata{}, nil
	}
	var stored storedMetadata
	if err := json.Unmarshal(blob, &stored); err != nil {
		return checkpoint.Metadata{}, err
	}
	return checkpoint.Metadata{
		Source:                     stored.Source,
		Step:                       stored.Step,
		Parents:                    stored.Parents,
		RunID:                      stored.RunID,
		CountersSinceDeltaSnapshot: stored.CountersSinceDeltaSnapshot,
	}, nil
}

// GetTranscript implements the Saver transcript API by refusing: Python's
// Postgres and SQLite savers inherit BaseCheckpointSaver.get_transcript
// (base/__init__.py:616), which raises NotImplementedError — the Go analog
// of that failure is ErrTranscriptNotSupported (#10089). A graph using the
// beta channels.TranscriptChannel with this saver fails earlier, at its
// first checkpoint write: the serde registry rejects a TranscriptWrite just
// as Python's msgpack serializer raises TypeError on a _TranscriptWrite
// (#10097).
func (s *Saver) GetTranscript(ctx context.Context, cfg checkpoint.Config, ref checkpoint.TranscriptRef) (checkpoint.Transcript, error) {
	return checkpoint.Transcript{}, checkpoint.ErrTranscriptNotSupported
}
