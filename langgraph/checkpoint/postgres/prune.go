package postgres

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/jackc/pgx/v5"
)

// deltaSnapshotMarker is the discriminator a DeltaChannel snapshot blob
// carries in checkpoint_blobs.blob (the JSON-native map form written by
// channels.DeltaChannel.SnapshotBlob). Python detects a delta snapshot by an
// INLINE `true` marker in channel_values with a blob behind it
// (base.py:179-183); the Go executor stores no inline marker — the snapshot
// envelope lives in the blob row itself, so the marker is read from the blob
// content (channels/delta.go:11).
const deltaSnapshotMarker = "__delta_snapshot__"

// Prune keep_latest SQL, mirroring Python base.py's PRUNE_* statements
// (langgraph-checkpoint-postgres base.py:184-335) with $n placeholders and
// BIGINT version casts (the Go blob-version column divergence, doc.go).
// Deviations from the Python statements, both Go wire-format facts:
//   - sends_parent (PRUNE_HEADS_SQL's v<4 branch) is omitted: pending writes
//     anchor on the checkpoint that observed them in Go as in Python v4+
//     (Go checkpoints carry planned tasks inline in Checkpoint.Next), and
//     every Go checkpoint reads as v1, so the Python pre-v4 parent-keep
//     would fire unconditionally and keep chains alive that Go readers
//     never consult.
//   - the metadata 'delta_writes_versioned' thread mark is omitted: it is
//     written only by LangGraph.js DeltaChannel graphs (base.py:179-183).
const (
	// pruneHeadsSQL is the keep window: the keep_last newest checkpoints per
	// namespace (keep_last=1 reduces to the single head the original
	// DISTINCT ON query picked), each with the root-graph checkpoint its
	// subgraph call started from and whether that one is saved.
	pruneHeadsSQL = `
SELECT
    h.checkpoint_ns,
    h.checkpoint_id AS head,
    h.metadata -> 'parents' ->> '' AS root,
    EXISTS (
        SELECT 1 FROM checkpoints r
        WHERE r.thread_id = $1 AND r.checkpoint_ns = ''
        AND r.checkpoint_id = h.metadata -> 'parents' ->> ''
    ) AS root_saved
FROM (
    SELECT checkpoint_ns, checkpoint_id, metadata,
           ROW_NUMBER() OVER (PARTITION BY checkpoint_ns ORDER BY checkpoint_id DESC) AS rn
    FROM checkpoints
    WHERE thread_id = $2
) AS h
WHERE h.rn <= $3
ORDER BY h.checkpoint_ns, h.checkpoint_id DESC`

	// The DeltaChannels of each namespace: update counters in checkpoint
	// metadata, or a snapshot blob behind a channel version (Python
	// PRUNE_DELTA_CHANNELS_SQL, base.py:184-212, minus the JS-only mark).
	pruneDeltaChannelsSQL = `
SELECT
    checkpoint_ns,
    array_remove(array_agg(channel), NULL) AS channels
FROM (
    SELECT
        checkpoint_ns,
        jsonb_object_keys(metadata -> 'counters_since_delta_snapshot') AS channel
    FROM checkpoints
    WHERE thread_id = $1
    UNION
    SELECT c.checkpoint_ns, v.key
    FROM checkpoints c
    CROSS JOIN LATERAL jsonb_each(c.checkpoint -> 'channel_versions') AS v
    CROSS JOIN LATERAL (
        SELECT 1 FROM checkpoint_blobs b
        WHERE b.thread_id = c.thread_id
        AND b.checkpoint_ns = c.checkpoint_ns
        AND b.channel = v.key
        AND b.version = (c.checkpoint -> 'channel_versions' ->> v.key)::bigint
        AND b.type = 'json'
        AND (convert_from(b.blob, 'UTF8'))::jsonb ->> 'type' = '` + deltaSnapshotMarker + `'
        LIMIT 1
    ) AS snapshot
    WHERE c.thread_id = $2
) AS found
GROUP BY checkpoint_ns`

	// What deltaCheckpointsToKeep walks: one row per (checkpoint, channel).
	// `stored` is the Go reading of Python's inline-or-blob seed test — the
	// channel carries a value on this checkpoint: an inline entry (present,
	// non-null — the `<> 'null'` comparison reads a JSON null inline value as
	// no value, exactly Python base.py:265, because `->` returns the jsonb
	// `null` value, not SQL NULL, for a present null key) or a non-empty
	// blob at the version this checkpoint's channel_versions points at
	// (version-addressed, so it is visible from every checkpoint still
	// carrying that version). names_all is whether the checkpoint names every
	// DeltaChannel it stores no value for: a run checkpoint does (source
	// loop), an UpdateState one only when it stamps counters — the Go analog
	// of the pre-1.2.13 update_state robustness branch (base.py:255-269).
	pruneChainSQL = `
SELECT
    c.checkpoint_id,
    c.parent_checkpoint_id,
    (c.metadata ->> 'source' = 'loop'
     OR c.metadata ? 'counters_since_delta_snapshot') AS names_all,
    ch AS channel,
    (COALESCE(c.checkpoint -> 'channel_values' -> ch <> 'null'::jsonb, false) OR EXISTS (
        SELECT 1 FROM checkpoint_blobs b
        WHERE b.thread_id = c.thread_id
        AND b.checkpoint_ns = c.checkpoint_ns
        AND b.channel = ch
        AND b.version = (c.checkpoint -> 'channel_versions' ->> ch)::bigint
        AND b.type <> 'empty'
    )) AS stored
FROM checkpoints c
LEFT JOIN unnest($1::text[]) AS ch ON true
WHERE c.thread_id = $2 AND c.checkpoint_ns = $3`

	pruneWrittenSQL = `
SELECT DISTINCT checkpoint_id, channel FROM checkpoint_writes
WHERE thread_id = $1 AND checkpoint_ns = $2 AND channel = ANY($3::text[])`

	// The checkpoints that name a channel may be deleted, so the oldest one
	// kept names them all for the next prune (PRUNE_COUNTERS_SQL,
	// base.py:315-323). A zero counter reads the same as a missing one.
	pruneCountersSQL = `
UPDATE checkpoints SET metadata = jsonb_set(
    metadata,
    '{counters_since_delta_snapshot}',
    $1::jsonb || COALESCE(metadata -> 'counters_since_delta_snapshot', '{}')
)
WHERE thread_id = $2 AND checkpoint_ns = $3 AND checkpoint_id = $4
AND NOT COALESCE(metadata -> 'counters_since_delta_snapshot', '{}') ?& $5::text[]`

	pruneUnkeptSQL = `
SELECT checkpoint_id FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id <> ALL($3::text[])`

	// The ORIGINAL parent chain of the namespace, read before any DELETE so
	// a kept checkpoint whose parent (or a whole evicted run of ancestors)
	// is deleted relinks onto the nearest kept ancestor.
	pruneAllParentsSQL = `
SELECT checkpoint_id, parent_checkpoint_id FROM checkpoints
WHERE thread_id = $1 AND checkpoint_ns = $2`

	// A run saves a superstep's writes in the background, where they can
	// commit before their checkpoint does, so they go by the checkpoints
	// deleted (PRUNE_WRITES_SQL, base.py:287-292).
	pruneWritesSQL = `
DELETE FROM checkpoint_writes
WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = ANY($3::text[])`

	pruneCheckpointsSQL = `
WITH deleted AS (
    DELETE FROM checkpoints
    WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id <> ALL($3::text[])
    RETURNING checkpoint -> 'channel_versions' AS versions
)
SELECT DISTINCT v.key AS channel, v.value::bigint AS version
FROM deleted
CROSS JOIN LATERAL jsonb_each_text(deleted.versions) AS v`

	// Each kept checkpoint's parent becomes the next one kept; the last kept
	// one becomes the root (PRUNE_PARENTS_SQL, base.py:305-309). The
	// IS DISTINCT FROM guard skips rows whose link is already right, so a
	// second prune rewrites nothing.
	pruneParentsSQL = `
UPDATE checkpoints SET parent_checkpoint_id = $1::jsonb ->> checkpoint_id
WHERE thread_id = $2 AND checkpoint_ns = $3
AND parent_checkpoint_id IS DISTINCT FROM $1::jsonb ->> checkpoint_id`

	pruneReferencedBlobsSQL = `
SELECT DISTINCT v.key AS channel, (c.checkpoint -> 'channel_versions' ->> v.key)::bigint AS version
FROM checkpoints c
CROSS JOIN LATERAL jsonb_each_text(c.checkpoint -> 'channel_versions') AS v
WHERE c.thread_id = $1 AND c.checkpoint_ns = $2`

	pruneBlobsSQL = `
DELETE FROM checkpoint_blobs
WHERE thread_id = $1 AND checkpoint_ns = $2 AND channel = $3 AND version = ANY($4::bigint[])`
)

// pruneSubgraphCallsSQL is the three-table namespace deletion for subgraph
// calls (PRUNE_SUBGRAPH_CALLS_SQL, base.py:337-341).
var pruneSubgraphCallsSQL = []string{
	`DELETE FROM checkpoints WHERE thread_id = $1 AND checkpoint_ns = ANY($2::text[])`,
	`DELETE FROM checkpoint_writes WHERE thread_id = $1 AND checkpoint_ns = ANY($2::text[])`,
	`DELETE FROM checkpoint_blobs WHERE thread_id = $1 AND checkpoint_ns = ANY($2::text[])`,
}

// blobRef is one (channel, version) blob reference.
type blobRef struct {
	channel string
	version int64
}

// chainRow is one checkpoint row of pruneChainSQL.
type chainRow struct {
	parent   *string
	namesAll bool
}

// deltaCheckpointsToKeep ports Python _delta_checkpoints (base.py:360-394):
// the checkpoints `head` reads its delta channels from, newest first — up its
// ancestors, each channel's writes and version-addressed stored values until
// every channel is seeded. It also walks past checkpoints that name none of
// the channels (the update_state robustness branch): everything down to the
// first checkpoint that names all of them is kept, so a counter-less update
// chain survives until the next run names the channels. Visiting each
// checkpoint once makes a parent-link loop terminate.
func deltaCheckpointsToKeep(ctx context.Context, tx pgx.Tx, threadID, ns, head string, channels []string) ([]string, error) {
	rows, err := tx.Query(ctx, pruneChainSQL, channels, threadID, ns)
	if err != nil {
		return nil, fmt.Errorf("postgres saver: prune chain: %w", err)
	}
	unvisited := map[string]chainRow{}
	stored := map[string]bool{} // checkpointID + "\x00" + channel
	for rows.Next() {
		var cid, channel string
		var r chainRow
		var storedCol bool
		if err := rows.Scan(&cid, &r.parent, &r.namesAll, &channel, &storedCol); err != nil {
			rows.Close()
			return nil, fmt.Errorf("postgres saver: prune chain: %w", err)
		}
		unvisited[cid] = r
		if storedCol {
			stored[cid+"\x00"+channel] = true
		}
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, fmt.Errorf("postgres saver: prune chain: %w", err)
	}
	rows.Close()

	rows, err = tx.Query(ctx, pruneWrittenSQL, threadID, ns, channels)
	if err != nil {
		return nil, fmt.Errorf("postgres saver: prune written: %w", err)
	}
	written := map[string]bool{}
	for rows.Next() {
		var cid, channel string
		if err := rows.Scan(&cid, &channel); err != nil {
			rows.Close()
			return nil, fmt.Errorf("postgres saver: prune written: %w", err)
		}
		written[cid+"\x00"+channel] = true
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, fmt.Errorf("postgres saver: prune written: %w", err)
	}
	rows.Close()

	var read []string
	unread := map[string]bool{}
	for _, ch := range channels {
		unread[ch] = true
	}
	unnamed := true
	cid := head
	for len(unread) > 0 || unnamed {
		row, ok := unvisited[cid]
		if !ok {
			break // a missing parent, a parent-link loop, or the root
		}
		delete(unvisited, cid)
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
		unnamed = unnamed && !row.namesAll
		if row.parent != nil {
			cid = *row.parent
		} else {
			cid = ""
		}
	}
	return read, nil
}

// garbageBlobs ports Python _garbage_blobs (base.py:344-353): blob
// (channel, version) pairs a deleted checkpoint referenced and no kept one
// does, by channel.
func garbageBlobs(freed, referenced []blobRef) map[string][]int64 {
	kept := make(map[blobRef]bool, len(referenced))
	for _, r := range referenced {
		kept[r] = true
	}
	garbage := map[string][]int64{}
	for _, r := range freed {
		if !kept[r] {
			garbage[r.channel] = append(garbage[r.channel], r.version)
		}
	}
	return garbage
}

// pruneKeepLatestTx ports Python _keep_latest (base.py:397-446) for one
// thread inside its REPEATABLE READ transaction: everything reads one
// snapshot, so what a run saves meanwhile is neither seen nor deleted,
// whatever its checkpoint ID. keepLast is the per-namespace retention window
// (keep_last; 1 reduces to the single-head shape this port shipped before
// the keep_last wave).
func (s *Saver) pruneKeepLatestTx(ctx context.Context, tx pgx.Tx, threadID string, keepLast int) error {
	// Per namespace: the keep window (newest first) and, per window
	// checkpoint, the root-graph checkpoint its subgraph call started from,
	// with whether that one is saved.
	rows, err := tx.Query(ctx, pruneHeadsSQL, threadID, threadID, keepLast)
	if err != nil {
		return fmt.Errorf("postgres saver: prune heads: %w", err)
	}
	type headRow struct {
		ns        string
		head      string
		root      *string
		rootSaved bool
	}
	var headGroups []struct {
		ns    string
		heads []headRow
	}
	var heads []headRow
	for rows.Next() {
		var h headRow
		if err := rows.Scan(&h.ns, &h.head, &h.root, &h.rootSaved); err != nil {
			rows.Close()
			return fmt.Errorf("postgres saver: prune heads: %w", err)
		}
		if len(headGroups) == 0 || headGroups[len(headGroups)-1].ns != h.ns {
			headGroups = append(headGroups, struct {
				ns    string
				heads []headRow
			}{ns: h.ns})
		}
		headGroups[len(headGroups)-1].heads = append(headGroups[len(headGroups)-1].heads, h)
		heads = append(heads, h)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return fmt.Errorf("postgres saver: prune heads: %w", err)
	}
	rows.Close()

	// The DeltaChannels of each namespace.
	rows, err = tx.Query(ctx, pruneDeltaChannelsSQL, threadID, threadID)
	if err != nil {
		return fmt.Errorf("postgres saver: prune delta channels: %w", err)
	}
	deltaChannels := map[string][]string{}
	for rows.Next() {
		var ns string
		var channels []string
		if err := rows.Scan(&ns, &channels); err != nil {
			rows.Close()
			return fmt.Errorf("postgres saver: prune delta channels: %w", err)
		}
		deltaChannels[ns] = channels
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return fmt.Errorf("postgres saver: prune delta channels: %w", err)
	}
	rows.Close()

	kept := make(map[string][]string, len(headGroups))
	for _, g := range headGroups {
		ids := make([]string, 0, len(g.heads))
		for _, h := range g.heads {
			ids = append(ids, h.head)
		}
		kept[g.ns] = ids
	}
	// A subgraph call's namespace has its task ID after a ":", unlike a
	// checkpointer=True subgraph's, whose state outlives each call. A call
	// goes with the root checkpoint it started from, but only once that one
	// is saved: runs save in the background, so a call can commit first.
	var calls []string
	for _, h := range heads {
		if h.rootSaved && h.root != nil && strings.Contains(h.ns, ":") &&
			!slices.Contains(kept[""], *h.root) && !slices.Contains(calls, h.ns) {
			calls = append(calls, h.ns)
		}
	}
	if len(calls) > 0 {
		for _, sql := range pruneSubgraphCallsSQL {
			if _, err := tx.Exec(ctx, sql, threadID, calls); err != nil {
				return fmt.Errorf("postgres saver: prune subgraph calls: %w", err)
			}
		}
	}
	for _, g := range headGroups {
		if slices.Contains(calls, g.ns) {
			continue
		}
		ns := g.ns
		ids := kept[ns]
		if channels, ok := deltaChannels[ns]; ok {
			// The history of every checkpoint in the keep window.
			for _, head := range ids {
				read, err := deltaCheckpointsToKeep(ctx, tx, threadID, ns, head, channels)
				if err != nil {
					return err
				}
				ids = append(ids, read...)
			}
			ids = dedupStrings(ids)
			kept[ns] = ids
			// Stamp zero counters for every delta channel onto the oldest
			// checkpoint kept, so the next prune still knows the names after
			// the naming checkpoints are deleted.
			oldest := ids[0]
			for _, id := range ids[1:] {
				if id < oldest {
					oldest = id
				}
			}
			zeros := make(map[string][2]int, len(channels))
			for _, ch := range channels {
				zeros[ch] = [2]int{0, 0}
			}
			zerosJSON, err := json.Marshal(zeros)
			if err != nil {
				return fmt.Errorf("postgres saver: prune counters: %w", err)
			}
			if _, err := tx.Exec(ctx, pruneCountersSQL,
				string(zerosJSON), threadID, ns, oldest, channels); err != nil {
				return fmt.Errorf("postgres saver: prune counters: %w", err)
			}
		}
		// Each kept checkpoint's parent becomes the nearest kept ancestor of
		// its original parent chain (the next one kept when the chain is
		// contiguous); the last kept one becomes the root. Original links are
		// read BEFORE any DELETE so relinks compress through evicted
		// checkpoints.
		prows, err := tx.Query(ctx, pruneAllParentsSQL, threadID, ns)
		if err != nil {
			return fmt.Errorf("postgres saver: prune parents: %w", err)
		}
		parentByID := map[string]*string{}
		for prows.Next() {
			var id string
			var parent *string
			if err := prows.Scan(&id, &parent); err != nil {
				prows.Close()
				return fmt.Errorf("postgres saver: prune parents: %w", err)
			}
			parentByID[id] = parent
		}
		if err := prows.Err(); err != nil {
			prows.Close()
			return fmt.Errorf("postgres saver: prune parents: %w", err)
		}
		prows.Close()
		unkept, err := scanStrings(ctx, tx, pruneUnkeptSQL, threadID, ns, ids)
		if err != nil {
			return err
		}
		if len(unkept) > 0 {
			if _, err := tx.Exec(ctx, pruneWritesSQL, threadID, ns, unkept); err != nil {
				return fmt.Errorf("postgres saver: prune writes: %w", err)
			}
		}
		freed, err := scanBlobRefs(ctx, tx, pruneCheckpointsSQL, threadID, ns, ids)
		if err != nil {
			return err
		}
		parents := make(map[string]any, len(ids))
		processed := map[string]bool{}
		for _, id := range ids {
			var relink *string
			processed[id] = true // self-excluded: a cyclic edge must not relink id onto itself
			seen := map[string]bool{}
			for p := parentByID[id]; p != nil && *p != "" && !seen[*p]; p = parentByID[*p] {
				seen[*p] = true // a cyclic chain terminates the walk
				// The first KEPT ancestor not yet relinked itself: skipping
				// already-processed ones is what keeps the last kept
				// checkpoint root-linked even when a cyclic edge points back
				// at a kept newer one (the positional "the last kept one
				// becomes the root" of PRUNE_PARENTS_SQL).
				if slices.Contains(ids, *p) && !processed[*p] {
					relink = p
					break
				}
			}
			parents[id] = relink
		}
		parentsJSON, err := json.Marshal(parents)
		if err != nil {
			return fmt.Errorf("postgres saver: prune parents: %w", err)
		}
		if _, err := tx.Exec(ctx, pruneParentsSQL, string(parentsJSON), threadID, ns); err != nil {
			return fmt.Errorf("postgres saver: prune parents: %w", err)
		}
		if len(freed) > 0 {
			referenced, err := scanBlobRefs(ctx, tx, pruneReferencedBlobsSQL, threadID, ns)
			if err != nil {
				return err
			}
			garbage := garbageBlobs(freed, referenced)
			for _, channel := range slices.Sorted(maps.Keys(garbage)) {
				if _, err := tx.Exec(ctx, pruneBlobsSQL, threadID, ns, channel, garbage[channel]); err != nil {
					return fmt.Errorf("postgres saver: prune blobs: %w", err)
				}
			}
		}
	}
	return nil
}

// scanStrings runs a SELECT returning one text column.
func scanStrings(ctx context.Context, tx pgx.Tx, query string, args ...any) ([]string, error) {
	rows, err := tx.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("postgres saver: prune: %w", err)
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var v string
		if err := rows.Scan(&v); err != nil {
			return nil, fmt.Errorf("postgres saver: prune: %w", err)
		}
		out = append(out, v)
	}
	return out, rows.Err()
}

// scanBlobRefs runs a SELECT returning (channel, version) pairs.
func scanBlobRefs(ctx context.Context, tx pgx.Tx, query string, args ...any) ([]blobRef, error) {
	rows, err := tx.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("postgres saver: prune: %w", err)
	}
	defer rows.Close()
	var out []blobRef
	for rows.Next() {
		var r blobRef
		if err := rows.Scan(&r.channel, &r.version); err != nil {
			return nil, fmt.Errorf("postgres saver: prune: %w", err)
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// dedupStrings keeps the first occurrence of each ID, mirroring Python's
// list(dict.fromkeys(ids + read)).
func dedupStrings(ids []string) []string {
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
