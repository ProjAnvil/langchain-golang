package postgres_test

import (
	"fmt"
	"maps"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// The tests here port libs/checkpoint-postgres/tests/test_prune.py's
// DeltaChannel cases (upstream #10351) onto the Go wire format. Storage
// differences that adjust expectations relative to Python (documented in
// prune.go): a Go delta snapshot lives ONLY as an envelope blob
// ({"type": "__delta_snapshot__", ...} in checkpoint_blobs) — there is no
// inline `true` marker — and a blob at a checkpoint's version seeds that
// checkpoint regardless of which checkpoint first stored it, because Go
// readers (assemble + the graph ancestor walk) reconstruct the value from
// every version carrier that way. Python conservatively seeds only the
// marker checkpoint (savers 3.1.0/3.1.1 compat), so its "s.." and
// "s..w." cases keep one checkpoint more than Go needs.

// deltaSnapshotEnvelope is the JSON-native blob a DeltaChannel snapshot
// writes into channel values (channels.DeltaChannel.SnapshotBlob).
func deltaSnapshotEnvelope(v any) map[string]any {
	return map[string]any{"type": "__delta_snapshot__", "value": v}
}

// prunePut mirrors test_prune.py's _put helper: one checkpoint on
// (threadID, ns) chained onto parent, carrying values/versions and metadata
// (source defaults to "loop", step to the put's step), with newVersions
// restricted to the value keys like Python. An empty id mints a fresh one.
func prunePut(t *testing.T, s checkpoint.Saver, threadID, ns string, parent *checkpoint.Config, step int, values map[string]any, versions map[string]int64, md checkpoint.Metadata, id string) checkpoint.Config {
	t.Helper()
	if md.Source == "" {
		md.Source = "loop"
	}
	md.Step = step
	if id == "" {
		id = checkpoint.NewID(step)
	}
	cp := checkpoint.Checkpoint{
		V:               1,
		ID:              id,
		TS:              time.Date(2026, 8, 8, 12, 0, 0, 0, time.UTC),
		ChannelValues:   values,
		ChannelVersions: versions,
	}
	cfg := checkpoint.Config{ThreadID: threadID, CheckpointNS: ns}
	if parent != nil {
		cfg.CheckpointID = parent.CheckpointID
	}
	newVersions := map[string]int64{}
	for k := range values {
		newVersions[k] = versions[k]
	}
	next, err := s.Put(t.Context(), cfg, cp, md, newVersions)
	if err != nil {
		t.Fatalf("Put cp %q on %s/%q: %v", id, threadID, ns, err)
	}
	return next
}

// pruneCounters is test_prune.py's _counters: update metadata naming every
// listed channel with a (1, 1) counter.
func pruneCounters(channels ...string) checkpoint.Metadata {
	counters := make(map[string][2]int, len(channels))
	for _, ch := range channels {
		counters[ch] = [2]int{1, 1}
	}
	return checkpoint.Metadata{CountersSinceDeltaSnapshot: counters}
}

// deltaThread mirrors test_prune.py's _delta_thread: one checkpoint per
// character of each channel's line — `s` stores a value for the channel,
// `w` holds a write to it, `b` both, and `x` has a new version of it with
// neither. value is what an s/b mark stores. md, when nil, names every
// channel with (1, 1) counters like Python's default.
func deltaThread(t *testing.T, s checkpoint.Saver, threadID string, lines map[string]string, value any, md func(i int) checkpoint.Metadata) []checkpoint.Config {
	t.Helper()
	names := slices.Sorted(maps.Keys(lines))
	n := len(lines[names[0]])
	if md == nil {
		md = func(int) checkpoint.Metadata { return pruneCounters(names...) }
	}
	versions := map[string]int64{}
	last := map[string]byte{}
	var configs []checkpoint.Config
	for i := range n {
		marks := make(map[string]byte, len(names))
		for _, ch := range names {
			marks[ch] = lines[ch][i]
		}
		for _, ch := range names {
			mark, prev := marks[ch], last[ch]
			if mark == 's' || mark == 'b' || mark == 'x' || prev == 'w' || prev == 'b' {
				versions[ch] = int64(i)
			}
		}
		values := map[string]any{}
		for _, ch := range names {
			if marks[ch] == 's' || marks[ch] == 'b' {
				values[ch] = value
			}
		}
		cfg := prunePut(t, s, threadID, "", lastConfig(configs), i, values, maps.Clone(versions), md(i), "")
		for _, ch := range names {
			mark := marks[ch]
			if mark == 'w' || mark == 'b' {
				writes := []checkpoint.Write{{Channel: ch, Value: fmt.Sprintf("%s%d", ch, i)}}
				if err := s.PutWrites(t.Context(), cfg, writes, fmt.Sprintf("task-%s%d", ch, i), ""); err != nil {
					t.Fatalf("PutWrites %s%d: %v", ch, i, err)
				}
			}
		}
		configs = append(configs, cfg)
		last = marks
	}
	return configs
}

// lastConfig returns the newest config of a chain, or nil for an empty one.
func lastConfig(configs []checkpoint.Config) *checkpoint.Config {
	if len(configs) == 0 {
		return nil
	}
	return &configs[len(configs)-1]
}

// threeCheckpoints mirrors test_prune.py's _three_checkpoints: a plain
// (non-delta) chain whose channels "a" and "s" store composite values, with
// a pending write on "a" per checkpoint.
func threeCheckpoints(t *testing.T, s checkpoint.Saver, threadID, ns string) []checkpoint.Config {
	t.Helper()
	steps := []struct {
		values   map[string]any
		versions map[string]int64
	}{
		{map[string]any{"a": []any{1.0}, "s": []any{"shared"}}, map[string]int64{"a": 1, "s": 1}},
		{map[string]any{"a": []any{1.0, 2.0}}, map[string]int64{"a": 2, "s": 1}},
		{map[string]any{"a": []any{1.0, 2.0, 3.0}}, map[string]int64{"a": 3, "s": 1}},
	}
	var configs []checkpoint.Config
	for i, step := range steps {
		cfg := prunePut(t, s, threadID, ns, lastConfig(configs), i, step.values, step.versions, checkpoint.Metadata{}, "")
		if err := s.PutWrites(t.Context(), cfg, []checkpoint.Write{{Channel: "a", Value: float64(i)}}, fmt.Sprintf("task-a%d", i), ""); err != nil {
			t.Fatalf("PutWrites step %d: %v", i, err)
		}
		configs = append(configs, cfg)
	}
	return configs
}

// unwrapSnapshot mirrors channels.UnwrapDeltaSnapshot for the JSON-map form
// a serde round trip produces (channels/delta.go asDeltaSnapshot): the
// envelope the executor writes for a DeltaChannel snapshot.
func unwrapSnapshot(v any) (any, bool) {
	m, ok := v.(map[string]any)
	if !ok {
		return nil, false
	}
	typ, ok := m["type"].(string)
	if !ok || typ != "__delta_snapshot__" {
		return nil, false
	}
	inner, ok := m["value"]
	return inner, ok
}

// chanHistory is one channel's reconstruction as a Go reader assembles it:
// the stored value (inline or merged blob, snapshot-unwrapped) when the
// starting checkpoint carries one, plus the ancestor writes replayed on
// top, oldest first. Mirrors graph.rebuildDeltaChannels: an ancestor
// carrying a VALUE for the channel seeds it and subsumes that ancestor's
// own writes (they fold into the value at save time), and only still
// unseeded channels collect writes.
type chanHistory struct {
	Value    any
	HasValue bool
	Writes   []any
}

func readDelta(t *testing.T, s checkpoint.Saver, cfg checkpoint.Config, chanList []string) map[string]chanHistory {
	t.Helper()
	tup, err := s.GetTuple(t.Context(), cfg)
	if err != nil || tup == nil {
		t.Fatalf("GetTuple head: %v, %v", tup, err)
	}
	out := map[string]chanHistory{}
	remaining := map[string]bool{}
	seed := func(ch string, raw any) {
		h := out[ch]
		h.HasValue = true
		if inner, isSnap := unwrapSnapshot(raw); isSnap {
			h.Value = inner
		} else {
			h.Value = raw
		}
		out[ch] = h
	}
	for _, ch := range chanList {
		if raw, ok := tup.Checkpoint.ChannelValues[ch]; ok {
			seed(ch, raw)
		} else {
			remaining[ch] = true
		}
	}
	collect := func(writes []checkpoint.Write) {
		for _, ch := range chanList {
			if !remaining[ch] {
				continue
			}
			for _, w := range writes {
				if w.Channel == ch {
					h := out[ch]
					h.Writes = append([]any{w.Value}, h.Writes...) // prepend: newest first
					out[ch] = h
				}
			}
		}
	}
	collect(tup.PendingWrites)
	cursor := tup.ParentConfig
	for cursor != nil && cursor.CheckpointID != "" && len(remaining) > 0 {
		ancestor, err := s.GetTuple(t.Context(), *cursor)
		if err != nil || ancestor == nil {
			break
		}
		for _, ch := range chanList {
			if !remaining[ch] {
				continue
			}
			if raw, ok := ancestor.Checkpoint.ChannelValues[ch]; ok {
				seed(ch, raw)
				delete(remaining, ch)
			}
		}
		collect(ancestor.PendingWrites)
		cursor = ancestor.ParentConfig
	}
	return out
}

// pruneLink is one surviving checkpoint of a pruned chain: its index in the
// put order, its parent's index (-1 for a root), and the row's xmin so a
// second prune can be shown to rewrite nothing.
type pruneLink struct {
	idx       int
	parentIdx int
	xmin      string
}

// pruneLinks mirrors test_prune.py's _links: each checkpoint left with its
// parent, both by index, rows ordered by checkpoint_id (= put order).
func pruneLinks(t *testing.T, pool *pgxpool.Pool, configs []checkpoint.Config) []pruneLink {
	t.Helper()
	ids := make([]string, len(configs))
	index := map[string]int{}
	for i, cfg := range configs {
		ids[i] = cfg.CheckpointID
		index[cfg.CheckpointID] = i
	}
	rows, err := pool.Query(t.Context(),
		`SELECT checkpoint_id, parent_checkpoint_id, xmin::text FROM checkpoints WHERE checkpoint_id = ANY($1) ORDER BY checkpoint_id`, ids)
	if err != nil {
		t.Fatalf("query links: %v", err)
	}
	defer rows.Close()
	var out []pruneLink
	for rows.Next() {
		var cid string
		var parent *string
		var xmin string
		if err := rows.Scan(&cid, &parent, &xmin); err != nil {
			t.Fatalf("scan link: %v", err)
		}
		link := pruneLink{idx: index[cid], parentIdx: -1, xmin: xmin}
		if parent != nil {
			if _, ok := index[*parent]; !ok {
				t.Fatalf("parent %q of %q outside the chain", *parent, cid)
			}
			link.parentIdx = index[*parent]
		}
		out = append(out, link)
	}
	if err := rows.Err(); err != nil {
		t.Fatalf("iterate links: %v", err)
	}
	return out
}

// keptLinks asserts the surviving rows of configs are exactly kept (index
// order), each relinked onto the next one kept.
func keptLinks(t *testing.T, got []pruneLink, kept []int) []pruneLink {
	t.Helper()
	want := make([]pruneLink, len(kept))
	for i, idx := range kept {
		want[i] = pruneLink{idx: idx, parentIdx: -1, xmin: "x"}
		if i > 0 {
			want[i].parentIdx = kept[i-1]
		}
	}
	if len(got) != len(want) {
		t.Fatalf("surviving links = %+v, want kept %v", got, kept)
	}
	for i := range want {
		if got[i].idx != want[i].idx || got[i].parentIdx != want[i].parentIdx {
			t.Fatalf("surviving links = %+v, want kept %v (parent chain broken at %d)", got, kept, i)
		}
	}
	return got
}

// assertSameCheckpointApartFromParent asserts two tuples of the same
// checkpoint ID read identically, ignoring the parent link (a prune may
// relink it).
func assertSameCheckpointApartFromParent(t *testing.T, before, after *checkpoint.Tuple) {
	t.Helper()
	if before == nil || after == nil {
		t.Fatalf("tuple missing: before=%v after=%v", before, after)
	}
	if before.Config.CheckpointID != after.Config.CheckpointID {
		t.Fatalf("different checkpoints: %q vs %q", before.Config.CheckpointID, after.Config.CheckpointID)
	}
	if !reflect.DeepEqual(before.Checkpoint, after.Checkpoint) {
		t.Fatalf("checkpoint %q changed:\nbefore %+v\nafter  %+v", before.Config.CheckpointID, before.Checkpoint, after.Checkpoint)
	}
	if !reflect.DeepEqual(before.Metadata, after.Metadata) {
		t.Fatalf("metadata %q changed:\nbefore %+v\nafter  %+v", before.Config.CheckpointID, before.Metadata, after.Metadata)
	}
	if !reflect.DeepEqual(before.PendingWrites, after.PendingWrites) {
		t.Fatalf("pending writes %q changed:\nbefore %+v\nafter  %+v", before.Config.CheckpointID, before.PendingWrites, after.PendingWrites)
	}
}

// TestPruneKeepsEachNamespaceHeadWithItsWritesAndBlobs ports
// test_keep_latest_keeps_each_namespace_head_with_its_writes_and_blobs
// (test_prune.py:230): a thread whose namespaces include a "task-id" style
// subgraph-call-shaped one (no parents metadata, so it is not a call) keeps
// each namespace's head with its writes and referenced blobs, root-linked;
// other threads are untouched.
func TestPruneKeepsEachNamespaceHeadWithItsWritesAndBlobs(t *testing.T) {
	ctx := t.Context()
	s := newEmptySaver(t)
	pool := newPool(t)

	threadID, otherID := "prune-heads", "prune-heads-other"
	headOf := map[string]checkpoint.Config{}
	for _, ns := range []string{"", "sub:1"} {
		cfgs := threeCheckpoints(t, s, threadID, ns)
		headOf[ns] = cfgs[2]
	}
	threeCheckpoints(t, s, otherID, "")
	before := map[string]*checkpoint.Tuple{}
	for ns, head := range headOf {
		tup, err := s.GetTuple(ctx, head)
		if err != nil || tup == nil {
			t.Fatalf("GetTuple head %q: %v, %v", ns, tup, err)
		}
		before[ns] = tup
	}

	if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
		t.Fatalf("Prune: %v", err)
	}

	// Exactly the two heads survive, each with its writes and its referenced
	// blobs (a@3, s@1; a@1 and a@2 are garbage-collected).
	checkpointRows := mustRows(t, pool, `SELECT checkpoint_ns, checkpoint_id FROM checkpoints WHERE thread_id = $1 ORDER BY 1, 2`, threadID)
	wantCheckpoints := [][]string{{"", headOf[""].CheckpointID}, {"sub:1", headOf["sub:1"].CheckpointID}}
	if !reflect.DeepEqual(checkpointRows, wantCheckpoints) {
		t.Fatalf("checkpoints after prune = %v, want %v", checkpointRows, wantCheckpoints)
	}
	writeRows := mustRows(t, pool, `SELECT checkpoint_ns, checkpoint_id FROM checkpoint_writes WHERE thread_id = $1 ORDER BY 1, 2`, threadID)
	if !reflect.DeepEqual(writeRows, wantCheckpoints) {
		t.Fatalf("writes after prune = %v, want exactly the heads' %v", writeRows, wantCheckpoints)
	}
	blobRows := mustRows(t, pool, `SELECT checkpoint_ns, channel, version::text FROM checkpoint_blobs WHERE thread_id = $1 ORDER BY 1, 2, 3`, threadID)
	wantBlobs := [][]string{
		{"", "a", "3"}, {"", "s", "1"},
		{"sub:1", "a", "3"}, {"sub:1", "s", "1"},
	}
	if !reflect.DeepEqual(blobRows, wantBlobs) {
		t.Fatalf("blobs after prune = %v, want %v", blobRows, wantBlobs)
	}
	for ns, head := range headOf {
		after, err := s.GetTuple(ctx, head)
		if err != nil || after == nil {
			t.Fatalf("GetTuple head %q after prune: %v, %v", ns, after, err)
		}
		assertSameCheckpointApartFromParent(t, before[ns], after)
		if after.ParentConfig != nil {
			t.Fatalf("head %q parent = %v after prune, want nil (root-linked)", ns, after.ParentConfig)
		}
	}
	otherAfter := mustRows(t, pool, `SELECT checkpoint_ns, checkpoint_id FROM checkpoints WHERE thread_id = $1 ORDER BY 1, 2`, otherID)
	if len(otherAfter) != 3 {
		t.Fatalf("other thread checkpoints = %v, want 3 untouched", otherAfter)
	}
}

// mustRows returns a query's rows as string slices for exact comparisons.
func mustRows(t *testing.T, pool *pgxpool.Pool, query string, args ...any) [][]string {
	t.Helper()
	rows, err := pool.Query(t.Context(), query, args...)
	if err != nil {
		t.Fatalf("query %q: %v", query, err)
	}
	defer rows.Close()
	var out [][]string
	for rows.Next() {
		vals, err := rows.Values()
		if err != nil {
			t.Fatalf("scan row of %q: %v", query, err)
		}
		row := make([]string, len(vals))
		for i, v := range vals {
			switch x := v.(type) {
			case string:
				row[i] = x
			case int32:
				row[i] = fmt.Sprintf("%d", x)
			case int64:
				row[i] = fmt.Sprintf("%d", x)
			default:
				row[i] = fmt.Sprintf("%v", x)
			}
		}
		out = append(out, row)
	}
	if err := rows.Err(); err != nil {
		t.Fatalf("iterate %q: %v", query, err)
	}
	return out
}

// TestPruneKeepsWhatTheHeadReadsFromDeltaChannels ports
// test_keep_latest_keeps_what_the_head_reads_its_delta_channels_from
// (test_prune.py:262), including the PR's 6→4→2 keep chain ("back to the
// snapshot"): the head plus what it reads its delta channels from survive,
// relinked parent-to-next-kept, a fork branch off the chain is deleted, the
// head reads the same before and after, and a second prune rewrites no row.
func TestPruneKeepsWhatTheHeadReadsFromDeltaChannels(t *testing.T) {
	for _, tc := range []struct {
		name     string
		lines    map[string]string
		kept     []int
		diverges string // non-empty: a deliberate Go/Python expectation note
	}{
		{"back_to_the_snapshot", map[string]string{"m": "wb..w."}, []int{1, 4, 5}, ""},
		{"never_stored", map[string]string{"m": "w.w."}, []int{0, 2, 3}, ""},
		{"stored_by_the_head", map[string]string{"m": "wws"}, []int{2}, ""},
		{"stored_where_nothing_wrote", map[string]string{"m": "sxw."}, []int{0, 2, 3}, ""},
		// Python keeps [0, 2]: it seeds a snapshot blob only from the marker
		// checkpoint (3.1.0/3.1.1 reader compat). Go readers reconstruct from
		// any version carrier, so the head reading the blob through its own
		// version needs nothing older.
		{"the_head_has_the_snapshots_version", map[string]string{"m": "s.."}, []int{2}, "python keeps [0, 2]"},
		{"stored_under_the_same_version", map[string]string{"m": "s..w."}, []int{3, 4}, "python keeps [0, 3, 4]"},
		{"several_channels", map[string]string{
			"m":      "ww.b.w.",
			"f":      ".bw....",
			"unused": ".......",
		}, []int{1, 2, 3, 5, 6}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.diverges != "" {
				t.Logf("expectation diverges from Python test_prune.py: %s", tc.diverges)
			}
			ctx := t.Context()
			s := newEmptySaver(t)
			pool := newPool(t)

			ordinaryID, deltaID := "prune-ordinary", "prune-delta"
			threeCheckpoints(t, s, ordinaryID, "")
			configs := deltaThread(t, s, deltaID, tc.lines, deltaSnapshotEnvelope("snapshot"), nil)
			head := lastConfig(configs)
			headID := head.CheckpointID
			// A fork branch off configs[0] with an ID sorting below every
			// real one (Python's "0" + id trick): on the head's sibling
			// branch, so never kept by the ancestor walk.
			branch := prunePut(t, s, deltaID, "", &configs[0], 99, nil, map[string]int64{"m": 999}, checkpoint.Metadata{Step: 99}, "0"+headID[1:])
			if err := s.PutWrites(ctx, branch, []checkpoint.Write{{Channel: "m", Value: "branch"}}, "task-branch", ""); err != nil {
				t.Fatalf("PutWrites branch: %v", err)
			}
			chanList := slices.Sorted(maps.Keys(tc.lines))
			loaded := map[string]*checkpoint.Tuple{}
			for _, cfg := range configs {
				tup, err := s.GetTuple(ctx, cfg)
				if err != nil || tup == nil {
					t.Fatalf("GetTuple: %v, %v", tup, err)
				}
				loaded[tup.Config.CheckpointID] = tup
			}
			before := readDelta(t, s, *head, chanList)

			if err := s.Prune(ctx, []string{ordinaryID, deltaID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			links := keptLinks(t, pruneLinks(t, pool, configs), tc.kept)
			if got := readDelta(t, s, *head, chanList); !reflect.DeepEqual(got, before) {
				t.Fatalf("head reads differ after prune:\nbefore %+v\nafter  %+v", before, got)
			}
			for _, i := range tc.kept {
				cfg := configs[i]
				after, err := s.GetTuple(ctx, cfg)
				if err != nil || after == nil {
					t.Fatalf("GetTuple kept %d: %v, %v", i, after, err)
				}
				assertSameCheckpointApartFromParent(t, loaded[cfg.CheckpointID], after)
			}
			if ids := mustRows(t, pool, `SELECT checkpoint_id FROM checkpoints WHERE thread_id = $1`, ordinaryID); len(ids) != 1 {
				t.Fatalf("ordinary thread = %v, want one checkpoint", ids)
			}

			// A second prune changes no row (xmin included).
			if err := s.Prune(ctx, []string{deltaID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("second Prune: %v", err)
			}
			if again := pruneLinks(t, pool, configs); !reflect.DeepEqual(again, links) {
				t.Fatalf("second prune changed rows: %+v -> %+v", links, again)
			}
		})
	}
}

// TestPruneStopsAtAPlainValueButNotNullOrEmptyBlob ports
// test_keep_latest_stops_at_a_plain_value_but_not_at_null_or_an_empty_blob
// (test_prune.py:317): a plain stored value ends the keep window, a null
// inline value and "empty" blobs do not.
func TestPruneStopsAtAPlainValueButNotNullOrEmptyBlob(t *testing.T) {
	for _, tc := range []struct {
		value any
		kept  []int
	}{
		{[]any{1.0}, []int{1, 2, 3}},
		{0.0, []int{1, 2, 3}},
		{"", []int{1, 2, 3}},
		{false, []int{1, 2, 3}},
		{nil, []int{0, 1, 2, 3}},
	} {
		t.Run(fmt.Sprintf("%v", tc.value), func(t *testing.T) {
			ctx := t.Context()
			s := newEmptySaver(t)
			pool := newPool(t)
			threadID := "prune-plain-value"

			configs := deltaThread(t, s, threadID, map[string]string{"m": "wbw."}, tc.value, nil)
			// LangGraph.js saves a blob even for a version with no value.
			for _, v := range []int{2, 3} {
				if _, err := pool.Exec(ctx,
					`INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type) VALUES ($1, '', 'm', $2, 'empty')`,
					threadID, v); err != nil {
					t.Fatalf("insert empty blob: %v", err)
				}
			}
			head := lastConfig(configs)
			before := readDelta(t, s, *head, []string{"m"})

			if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			keptLinks(t, pruneLinks(t, pool, configs), tc.kept)
			if got := readDelta(t, s, *head, []string{"m"}); !reflect.DeepEqual(got, before) {
				t.Fatalf("head reads differ after prune:\nbefore %+v\nafter  %+v", before, got)
			}
		})
	}
}

// namedBy maps test_prune.py's NAMED metadata to Go: "r" (a run) names
// another channel, "u" (an update) names "m", "o" (an old update) names
// nothing. Source merge mirrors the Python helper: the dict overrides the
// loop default, and prunePut stamps source "loop" only when unset.
var namedBy = map[byte]func(int) checkpoint.Metadata{
	'r': func(int) checkpoint.Metadata { return pruneCounters("f") },
	'u': func(int) checkpoint.Metadata { return withUpdateSource(pruneCounters("m")) },
	'o': func(int) checkpoint.Metadata { return withUpdateSource(checkpoint.Metadata{}) },
}

func withUpdateSource(md checkpoint.Metadata) checkpoint.Metadata {
	md.Source = "update"
	return md
}

// TestPruneKeepsTheHistoryOfAChannelNothingNames ports
// test_keep_latest_keeps_the_history_of_a_channel_nothing_names
// (test_prune.py:374): update checkpoints that stamp no counters keep their
// whole delta history until a checkpoint naming every channel — the Go
// analog of pre-1.2.13 update_state. Two prunes in a row agree. (The
// MARKED "delta_writes_versioned" parametrizations are not ported: that
// metadata mark is written only by LangGraph.js graphs.)
func TestPruneKeepsTheHistoryOfAChannelNothingNames(t *testing.T) {
	for _, tc := range []struct {
		name    string
		line    string
		savedBy string
		kept    []int
	}{
		{"old_update", "sb.", "rro", []int{1, 2}},
		{"old_updates", "sbw.", "rroo", []int{1, 2, 3}},
		{"old_update_then_a_run", "sb.s", "rror", []int{3}},
		{"update", "sw..", "rrru", []int{1, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			s := newEmptySaver(t)
			pool := newPool(t)
			threadID := "prune-unnamed-" + tc.name

			configs := deltaThread(t, s, threadID, map[string]string{"m": tc.line}, []any{"snapshot"},
				func(i int) checkpoint.Metadata { return namedBy[tc.savedBy[i]](i) })
			head := lastConfig(configs)
			before := readDelta(t, s, *head, []string{"m"})

			for round := range 2 {
				if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
					t.Fatalf("Prune round %d: %v", round, err)
				}
				keptLinks(t, pruneLinks(t, pool, configs), tc.kept)
				if got := readDelta(t, s, *head, []string{"m"}); !reflect.DeepEqual(got, before) {
					t.Fatalf("round %d: head reads differ:\nbefore %+v\nafter  %+v", round, before, got)
				}
			}
		})
	}
}

// TestPruneNamesTheDeltaChannelsForTheNextPrune ports
// test_keep_latest_names_the_delta_channels_for_the_next_prune
// (test_prune.py:407): the oldest checkpoint kept gets zero counters for
// every delta channel, and the next prune keeps its history.
func TestPruneNamesTheDeltaChannelsForTheNextPrune(t *testing.T) {
	for _, tc := range []struct {
		name   string
		line   string
		value  any
		names  string // per checkpoint: '.' names nothing, else a channel name
		oldest int
		wantMd map[string][2]int
	}{
		{"only_the_head_left", "wws", []any{1.0}, ".m.", 2, map[string][2]int{"m": {0, 0}}},
		{"history_left", "w..", nil, "fm.", 0, map[string][2]int{"f": {1, 1}, "m": {0, 0}}},
		{"snapshot_marker", "bw.", deltaSnapshotEnvelope(1.0), "...", 0, map[string][2]int{"m": {0, 0}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			s := newEmptySaver(t)
			threadID := "prune-names-" + tc.name

			configs := deltaThread(t, s, threadID, map[string]string{"m": tc.line}, tc.value, func(i int) checkpoint.Metadata {
				if tc.names[i] == '.' {
					return checkpoint.Metadata{}
				}
				return pruneCounters(string(tc.names[i]))
			})

			if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			oldest, err := s.GetTuple(ctx, configs[tc.oldest])
			if err != nil || oldest == nil {
				t.Fatalf("GetTuple oldest: %v, %v", oldest, err)
			}
			if !reflect.DeepEqual(oldest.Metadata.CountersSinceDeltaSnapshot, tc.wantMd) {
				t.Fatalf("oldest counters = %+v, want %+v", oldest.Metadata.CountersSinceDeltaSnapshot, tc.wantMd)
			}

			// The next prune still keeps the history: a delta write plus an
			// unnamed update on top, then prune, then read. Go anchors an
			// update's delta writes on the update checkpoint itself: a value
			// carrier's own writes are subsumed by its stored value on read,
			// so Python's shape (put_writes against the pre-update
			// checkpoint) would fold the write into that value here.
			head := lastConfig(configs)
			next := prunePut(t, s, threadID, "", head, 3, nil, map[string]int64{"m": 3}, checkpoint.Metadata{Source: "update"}, "")
			if err := s.PutWrites(ctx, next, []checkpoint.Write{{Channel: "m", Value: "new"}}, "task-new", ""); err != nil {
				t.Fatalf("PutWrites new: %v", err)
			}
			before := readDelta(t, s, next, []string{"m"})
			if last := before["m"].Writes; len(last) == 0 || last[len(last)-1] != "new" {
				t.Fatalf("reads before the next prune = %+v, want the \"new\" write last", before)
			}

			if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("second Prune: %v", err)
			}
			if got := readDelta(t, s, next, []string{"m"}); !reflect.DeepEqual(got, before) {
				t.Fatalf("head reads differ after the second prune:\nbefore %+v\nafter  %+v", before, got)
			}
		})
	}
}

// TestPruneEndsAtAMissingOrLoopingParent ports
// test_keep_latest_ends_at_a_parent_that_is_missing_or_loops
// (test_prune.py:442): a dangling parent id or a parent-link loop ends the
// keep window without failing the prune.
func TestPruneEndsAtAMissingOrLoopingParent(t *testing.T) {
	for _, tc := range []struct {
		name string
		loop bool
	}{
		{"missing", false},
		{"loop", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			s := newEmptySaver(t)
			pool := newPool(t)
			threadID := "prune-parent-" + tc.name

			configs := deltaThread(t, s, threadID, map[string]string{"m": "b.w.", "unused": "...."},
				deltaSnapshotEnvelope("snapshot"), nil)
			if tc.loop {
				if _, err := pool.Exec(ctx,
					`UPDATE checkpoints SET parent_checkpoint_id = $1 WHERE checkpoint_id = $2`,
					configs[len(configs)-1].CheckpointID, configs[0].CheckpointID); err != nil {
					t.Fatalf("loop the parent chain: %v", err)
				}
			} else if _, err := pool.Exec(ctx,
				`UPDATE checkpoints SET parent_checkpoint_id = 'missing' WHERE checkpoint_id = $1`,
				configs[0].CheckpointID); err != nil {
				t.Fatalf("dangle the parent chain: %v", err)
			}
			head := lastConfig(configs)
			before := readDelta(t, s, *head, []string{"m"})

			if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			keptLinks(t, pruneLinks(t, pool, configs), []int{0, 2, 3})
			if got := readDelta(t, s, *head, []string{"m"}); !reflect.DeepEqual(got, before) {
				t.Fatalf("head reads differ after prune:\nbefore %+v\nafter  %+v", before, got)
			}
		})
	}
}

// TestPruneKeepsAThreadStoringAPlainTrue ports
// test_keep_latest_prunes_a_thread_storing_a_plain_true (test_prune.py:535):
// an inline bool true is a plain value, not a delta-snapshot marker — the
// thread prunes down to its head like any other.
func TestPruneKeepsAThreadStoringAPlainTrue(t *testing.T) {
	ctx := t.Context()
	s := newEmptySaver(t)
	pool := newPool(t)
	threadID := "prune-plain-true"

	first := prunePut(t, s, threadID, "", nil, 0,
		map[string]any{"flag": true, "a": []any{1.0}},
		map[string]int64{"flag": 1, "a": 1}, checkpoint.Metadata{}, "")
	head := prunePut(t, s, threadID, "", &first, 1,
		map[string]any{"flag": true},
		map[string]int64{"flag": 2, "a": 1}, checkpoint.Metadata{}, "")

	if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
		t.Fatalf("Prune: %v", err)
	}

	rows := mustRows(t, pool, `SELECT checkpoint_ns, checkpoint_id FROM checkpoints WHERE thread_id = $1`, threadID)
	want := [][]string{{"", head.CheckpointID}}
	if !reflect.DeepEqual(rows, want) {
		t.Fatalf("checkpoints after prune = %v, want %v", rows, want)
	}
}

// TestPruneDeletesSubgraphCallWithItsRootCheckpoint ports
// test_keep_latest_deletes_a_subgraph_call_with_the_checkpoint_it_started_from
// (test_prune.py:747): a call namespace (task ID after a ":") goes with the
// root checkpoint it started from once that one is saved and not kept; an
// interrupted call (root kept), an unsaved root, and a checkpointer=True
// namespace stay.
func TestPruneDeletesSubgraphCallWithItsRootCheckpoint(t *testing.T) {
	for _, tc := range []struct {
		line     string
		rootKept int
	}{
		{"..", 1}, // the root cp of "finished:1" is deleted with its call
		{"w.", 2},
	} {
		name := map[int]string{1: "deleted", 2: "kept_as_history"}[tc.rootKept]
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			s := newEmptySaver(t)
			pool := newPool(t)
			threadID := "prune-calls-" + name

			configs := deltaThread(t, s, threadID, map[string]string{"m": tc.line}, deltaSnapshotEnvelope("snapshot"), nil)
			unsaved := checkpoint.NewID(99)
			startedFrom := map[string]string{
				"finished:1":        configs[0].CheckpointID,
				"interrupted:2":     lastConfig(configs).CheckpointID,
				"running:3":         unsaved,
				"checkpointer_true": configs[0].CheckpointID,
			}
			for ns, root := range startedFrom {
				md := checkpoint.Metadata{Parents: map[string]string{"": root}}
				var parent *checkpoint.Config
				for range 3 {
					parentCfg := prunePut(t, s, threadID, ns, parent, 0, nil, nil, md, "")
					parent = &parentCfg
				}
			}

			if err := s.Prune(ctx, []string{threadID}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			if got := len(pruneLinks(t, pool, configs)); got != tc.rootKept {
				t.Fatalf("root ns checkpoints = %d, want %d", got, tc.rootKept)
			}
			remaining := map[string]bool{}
			for _, r := range mustRows(t, pool,
				`SELECT DISTINCT checkpoint_ns FROM checkpoints WHERE thread_id = $1`, threadID) {
				remaining[r[0]] = true
			}
			delete(remaining, "")
			want := map[string]bool{"interrupted:2": true, "running:3": true, "checkpointer_true": true}
			if !reflect.DeepEqual(remaining, want) {
				t.Fatalf("non-root namespaces after prune = %v, want %v", remaining, want)
			}
		})
	}
}

// TestPruneDeleteRemovesEveryRowOfTheThreads ports
// test_delete_removes_every_row_of_the_threads (test_prune.py:575) for a
// delta thread: the delete strategy removes checkpoints, writes and blobs
// of plain AND delta threads alike, leaving other threads alone.
func TestPruneDeleteRemovesEveryRowOfTheThreads(t *testing.T) {
	ctx := t.Context()
	s := newEmptySaver(t)
	pool := newPool(t)

	ordinaryID, deltaID, otherID := "del-ordinary", "del-delta", "del-other"
	threeCheckpoints(t, s, ordinaryID, "")
	deltaThread(t, s, deltaID, map[string]string{"m": "wb."}, deltaSnapshotEnvelope("snapshot"), nil)
	threeCheckpoints(t, s, otherID, "")

	if err := s.Prune(ctx, []string{ordinaryID, deltaID}, checkpoint.PruneDeleteAll); err != nil {
		t.Fatalf("Prune(delete): %v", err)
	}

	for _, tid := range []string{ordinaryID, deltaID} {
		for table, query := range map[string]string{
			"checkpoints": `SELECT checkpoint_id FROM checkpoints WHERE thread_id = $1`,
			"writes":      `SELECT checkpoint_id FROM checkpoint_writes WHERE thread_id = $1`,
			"blobs":       `SELECT channel FROM checkpoint_blobs WHERE thread_id = $1`,
		} {
			if rows := mustRows(t, pool, query, tid); len(rows) != 0 {
				t.Fatalf("%s of %s after delete = %v, want empty", table, tid, rows)
			}
		}
	}
	if rows := mustRows(t, pool, `SELECT checkpoint_id FROM checkpoints WHERE thread_id = $1`, otherID); len(rows) != 3 {
		t.Fatalf("other thread after delete = %v, want 3 untouched", rows)
	}
}
