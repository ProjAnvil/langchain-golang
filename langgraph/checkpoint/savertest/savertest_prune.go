package savertest

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// The prune contract tests pin the 0.7.0 reference prune shared by every
// saver: the DeltaChannel ancestor-dependency closure (#224/#254; the
// postgres saver is upstream's reference implementation, #10351), the
// keep_last window, parent relinking, the counters stamp that names the
// delta channels for the next prune, and idempotence. They port the shape
// of libs/checkpoint-postgres tests/test_prune.py and langgraph-redis 0.7.0
// onto the saver API — no backend-specific SQL, so all four savers run the
// same assertions (the scenarios are chosen where the inline-value savers
// and the blob-addressed postgres agree exactly; per-saver wire differences
// are pinned in the savers' own packages).

// deltaEnvelope is the JSON-native blob a DeltaChannel snapshot writes into
// channel values (channels.DeltaChannel.SnapshotBlob).
func deltaEnvelope(v any) map[string]any {
	return map[string]any{"type": "__delta_snapshot__", "value": v}
}

// unwrapDeltaEnvelope mirrors channels.UnwrapDeltaSnapshot for the map form
// a serde round trip produces.
func unwrapDeltaEnvelope(v any) (any, bool) {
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

// deltaCounters names every listed channel with a (1, 1) counter, the
// executor's per-step metadata shape.
func deltaCounters(channels ...string) checkpoint.Metadata {
	counters := make(map[string][2]int, len(channels))
	for _, ch := range channels {
		counters[ch] = [2]int{1, 1}
	}
	return checkpoint.Metadata{Source: "loop", CountersSinceDeltaSnapshot: counters}
}

// putDeltaThread builds an inline-model DeltaChannel thread on (tid, ns),
// one checkpoint per character of each channel's line — `s` stores a delta
// snapshot envelope for the channel, `w` holds a pending write to it, `b`
// both, `.` neither — chained through Put parent configs (the shape of
// libs/checkpoint-postgres test_prune.py's _delta_thread). Channel versions
// advance the way the blob-addressed postgres wire needs (a bump wherever a
// value is stored or the previous step wrote), with newVersions restricted
// to the value keys, so the same builder serves every saver. Every
// checkpoint is a "loop" source; md, when nil, names every channel with
// (1, 1) counters like the upstream default. Returns the configs and the
// checkpoints in put order.
func putDeltaThread(t *testing.T, s checkpoint.Saver, tid, ns string, lines map[string]string, value any, md func(i int) checkpoint.Metadata) ([]checkpoint.Config, []checkpoint.Checkpoint) {
	t.Helper()
	ctx := context.Background()
	names := sortedKeys(lines)
	n := len(lines[names[0]])
	if md == nil {
		md = func(int) checkpoint.Metadata { return deltaCounters(names...) }
	}
	versions := map[string]int64{}
	last := map[string]byte{}
	var configs []checkpoint.Config
	var checkpoints []checkpoint.Checkpoint
	for i := range n {
		marks := make(map[string]byte, len(names))
		for _, ch := range names {
			marks[ch] = lines[ch][i]
		}
		for _, ch := range names {
			mark, prev := marks[ch], last[ch]
			if mark == 's' || mark == 'b' || prev == 'w' || prev == 'b' {
				versions[ch] = int64(i)
			}
		}
		values := map[string]any{}
		for _, ch := range names {
			if marks[ch] == 's' || marks[ch] == 'b' {
				values[ch] = deltaEnvelope(value)
			}
		}
		newVersions := map[string]int64{}
		for k := range values {
			newVersions[k] = versions[k]
		}
		cp := checkpoint.Checkpoint{
			V:               1,
			ID:              checkpoint.NewID(i + 1),
			ChannelValues:   values,
			ChannelVersions: cloneVersions(versions),
		}
		cfg := checkpoint.Config{ThreadID: tid, CheckpointNS: ns}
		if len(configs) > 0 {
			cfg.CheckpointID = configs[len(configs)-1].CheckpointID
		}
		next, err := s.Put(ctx, cfg, cp, md(i), newVersions)
		if err != nil {
			t.Fatalf("Put delta step %d on %s/%q: %v", i, tid, ns, err)
		}
		for _, ch := range names {
			mark := marks[ch]
			if mark == 'w' || mark == 'b' {
				writes := []checkpoint.Write{{Channel: ch, Value: fmt.Sprintf("%s%d", ch, i)}}
				if err := s.PutWrites(ctx, next, writes, fmt.Sprintf("task-%s%d", ch, i), ""); err != nil {
					t.Fatalf("PutWrites %s%d: %v", ch, i, err)
				}
			}
		}
		configs = append(configs, next)
		checkpoints = append(checkpoints, cp)
		last = marks
	}
	return configs, checkpoints
}

// sortedKeys returns a map's string keys, sorted.
func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

func cloneVersions(v map[string]int64) map[string]int64 {
	out := make(map[string]int64, len(v))
	for k, x := range v {
		out[k] = x
	}
	return out
}

// deltaChanHistory is one channel's reconstruction as a Go reader assembles
// it: the stored value (snapshot-unwrapped) when the starting checkpoint
// carries one, plus the ancestor writes replayed on top, oldest first.
// Mirrors graph.rebuildDeltaChannels: an ancestor carrying a VALUE seeds it
// and subsumes that ancestor's own writes, and only still unseeded channels
// collect writes.
type deltaChanHistory struct {
	Value    any
	HasValue bool
	Writes   []any
}

// readDeltaHistory reconstructs the delta channels of cfg by walking the
// parent chain through the saver API only (GetTuple), the way
// graph.rebuildDeltaChannels does. Bounded by a visited set so a cyclic
// parent chain terminates.
func readDeltaHistory(t *testing.T, s checkpoint.Saver, cfg checkpoint.Config, chanList []string) map[string]deltaChanHistory {
	t.Helper()
	ctx := context.Background()
	tup, err := s.GetTuple(ctx, cfg)
	if err != nil || tup == nil {
		t.Fatalf("GetTuple head: %v, %v", tup, err)
	}
	out := map[string]deltaChanHistory{}
	remaining := map[string]bool{}
	seed := func(ch string, raw any) {
		h := out[ch]
		h.HasValue = true
		if inner, isSnap := unwrapDeltaEnvelope(raw); isSnap {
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
	visited := map[string]bool{tup.Config.CheckpointID: true}
	cursor := tup.ParentConfig
	for cursor != nil && cursor.CheckpointID != "" && len(remaining) > 0 {
		if visited[cursor.CheckpointID] {
			break // cyclic ancestry: stop where reconstruction would
		}
		visited[cursor.CheckpointID] = true
		ancestor, err := s.GetTuple(ctx, *cursor)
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
// put order and its parent's index (-1 for a root).
type pruneLink struct {
	idx       int
	parentIdx int
}

// saverPruneLinks reads the surviving checkpoints of configs with their
// parent links through the saver API, ordered by index (= put order).
func saverPruneLinks(t *testing.T, s checkpoint.Saver, configs []checkpoint.Config) []pruneLink {
	t.Helper()
	ctx := context.Background()
	index := map[string]int{}
	for i, cfg := range configs {
		index[cfg.CheckpointID] = i
	}
	var out []pruneLink
	for i, cfg := range configs {
		tup, err := s.GetTuple(ctx, cfg)
		if err != nil {
			t.Fatalf("GetTuple %q: %v", cfg.CheckpointID, err)
		}
		if tup == nil {
			continue
		}
		link := pruneLink{idx: i, parentIdx: -1}
		if tup.ParentConfig != nil {
			pi, ok := index[tup.ParentConfig.CheckpointID]
			if !ok {
				t.Fatalf("parent %q of %q outside the chain", tup.ParentConfig.CheckpointID, cfg.CheckpointID)
			}
			link.parentIdx = pi
		}
		out = append(out, link)
	}
	return out
}

// assertKeptLinks asserts the surviving checkpoints of the chain are exactly
// kept (index order), each relinked onto the previous one kept.
func assertKeptLinks(t *testing.T, got []pruneLink, kept []int) {
	t.Helper()
	if len(got) != len(kept) {
		t.Fatalf("surviving links = %+v, want kept %v", got, kept)
	}
	for i, link := range got {
		wantParent := -1
		if i > 0 {
			wantParent = kept[i-1]
		}
		if link.idx != kept[i] || link.parentIdx != wantParent {
			t.Fatalf("surviving links = %+v, want kept %v (parent chain broken at %d)", got, kept, i)
		}
	}
}

// testPruneDeltaChannelThread pins the ancestor-dependency closure: prune
// keeps what the head reads its delta channels from (each channel's pending
// writes back to the nearest snapshot), relinks the kept chain, stamps the
// oldest kept with the channel names for the next prune, and leaves the
// head's reconstruction identical. A second prune changes nothing.
// (Shapes ported from libs/checkpoint-postgres test_prune.py:262 and :407;
// the inline-value savers and postgres agree on these exact kept sets.)
func testPruneDeltaChannelThread(t *testing.T, newSaver func(t *testing.T) checkpoint.Saver) {
	t.Helper()
	for _, tc := range []struct {
		name  string
		lines map[string]string
		md    func(i int) checkpoint.Metadata
		kept  []int
		// oldest is the put-order index of the oldest checkpoint kept; stamp
		// is its expected counters after the prune's zero-fill.
		oldest int
		stamp  map[string][2]int
	}{
		{
			name:   "back_to_the_snapshot",
			lines:  map[string]string{"m": "wb..w."},
			kept:   []int{1, 4, 5},
			oldest: 1,
			// The oldest kept already names m, so the zero-fill is a no-op.
			stamp: map[string][2]int{"m": {1, 1}},
		},
		{
			name:   "stored_by_the_head",
			lines:  map[string]string{"m": "wws"},
			kept:   []int{2},
			oldest: 2,
			stamp:  map[string][2]int{"m": {1, 1}},
		},
		{
			name: "names_the_next_prune",
			lines: map[string]string{
				"m": "b.w.",
			},
			md: func(i int) checkpoint.Metadata {
				if i == 0 {
					// The seed checkpoint names only f — a channel this
					// thread's counters otherwise attribute to later steps —
					// so the prune's zero-fill has something to add.
					return deltaCounters("f")
				}
				return deltaCounters("m")
			},
			// m seeds at cp0 and cp2's write is load-bearing; cp1 (no value,
			// no write) goes. cp0 is the oldest kept and names only f, so the
			// stamp adds a zero m entry.
			kept:   []int{0, 2, 3},
			oldest: 0,
			stamp:  map[string][2]int{"f": {1, 1}, "m": {0, 0}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			s := newSaver(t)
			tid := "prune-delta-" + tc.name

			names := sortedKeys(tc.lines)
			configs, _ := putDeltaThread(t, s, tid, "", tc.lines, "snapshot", tc.md)
			head := configs[len(configs)-1]
			before := readDeltaHistory(t, s, head, names)

			if err := s.Prune(ctx, []string{tid}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("Prune: %v", err)
			}

			assertKeptLinks(t, saverPruneLinks(t, s, configs), tc.kept)
			if got := readDeltaHistory(t, s, head, names); !reflect.DeepEqual(got, before) {
				t.Fatalf("head reads differ after prune:\nbefore %+v\nafter  %+v", before, got)
			}

			// The counters stamp: the oldest kept names every delta channel
			// for the next prune (missing entries zero-filled).
			oldest, err := s.GetTuple(ctx, configs[tc.oldest])
			if err != nil || oldest == nil {
				t.Fatalf("GetTuple oldest kept: %v, %v", oldest, err)
			}
			if got := oldest.Metadata.CountersSinceDeltaSnapshot; !reflect.DeepEqual(got, tc.stamp) {
				t.Fatalf("oldest kept counters = %+v, want %+v", got, tc.stamp)
			}

			// Idempotence: a second prune changes no surviving checkpoint,
			// link, counters stamp, or read.
			linksAfterFirst := saverPruneLinks(t, s, configs)
			if err := s.Prune(ctx, []string{tid}, checkpoint.PruneKeepLatest); err != nil {
				t.Fatalf("second Prune: %v", err)
			}
			if linksAfterSecond := saverPruneLinks(t, s, configs); !slices.Equal(linksAfterFirst, linksAfterSecond) {
				t.Fatalf("second prune changed links: %+v -> %+v", linksAfterFirst, linksAfterSecond)
			}
			if got := readDeltaHistory(t, s, head, names); !reflect.DeepEqual(got, before) {
				t.Fatalf("second prune changed head reads:\nbefore %+v\nafter  %+v", before, got)
			}
			after2, err := s.GetTuple(ctx, configs[tc.oldest])
			if err != nil || after2 == nil {
				t.Fatalf("GetTuple oldest kept (2nd): %v, %v", after2, err)
			}
			if got := after2.Metadata.CountersSinceDeltaSnapshot; !reflect.DeepEqual(got, tc.stamp) {
				t.Fatalf("second prune changed oldest counters: %+v, want %+v", got, tc.stamp)
			}
		})
	}
}

// testPruneKeepLast pins the keep_last window: the keep_last most-recent
// checkpoints per namespace survive with parent relinking; keep_last=1
// equals PruneKeepLatest; keep_last=0 removes everything; keep_last
// overrides the strategy (including delete); a negative keep_last is an
// error; on a DeltaChannel thread the window plus the dependency closure
// both survive (upstream _partition_prune_candidates,
// langgraph-redis redis/base.py:993-1017, _resolve_prune_keep_last
// redis/base.py:1222-1246).
func testPruneKeepLast(t *testing.T, newSaver func(t *testing.T) checkpoint.Saver) {
	t.Helper()
	ctx := context.Background()

	t.Run("window_and_relink", func(t *testing.T) {
		s := newSaver(t)
		cfgs := putChain(t, s, "t1", "", 5, nil)
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(3)); err != nil {
			t.Fatalf("Prune(keep_last=3): %v", err)
		}
		ids := listIDs(t, s, checkpoint.Config{ThreadID: "t1"})
		want := []string{cfgs[4].CheckpointID, cfgs[3].CheckpointID, cfgs[2].CheckpointID}
		if !slices.Equal(ids, want) {
			t.Fatalf("after keep_last=3: %v, want %v (newest first)", ids, want)
		}
		// Parents relink onto the next one kept; the last kept is root-linked.
		assertKeptLinks(t, saverPruneLinks(t, s, cfgs), []int{2, 3, 4})
		// Idempotent.
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(3)); err != nil {
			t.Fatalf("second Prune(keep_last=3): %v", err)
		}
		if ids := listIDs(t, s, checkpoint.Config{ThreadID: "t1"}); !slices.Equal(ids, want) {
			t.Fatalf("second keep_last=3 prune changed ids: %v", ids)
		}
	})

	t.Run("one_equals_keep_latest", func(t *testing.T) {
		s := newSaver(t)
		cfgs := putChain(t, s, "t1", "", 3, nil)
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(1)); err != nil {
			t.Fatalf("Prune(keep_last=1): %v", err)
		}
		if ids := listIDs(t, s, checkpoint.Config{ThreadID: "t1"}); len(ids) != 1 || ids[0] != cfgs[2].CheckpointID {
			t.Fatalf("keep_last=1 = %v, want keep_latest [%q]", ids, cfgs[2].CheckpointID)
		}
	})

	t.Run("zero_removes_all", func(t *testing.T) {
		s := newSaver(t)
		cfgs := putChain(t, s, "t1", "", 3, nil)
		if err := s.PutWrites(ctx, cfgs[2], []checkpoint.Write{{Channel: "c", Value: "v"}}, "task-1", ""); err != nil {
			t.Fatalf("PutWrites: %v", err)
		}
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(0)); err != nil {
			t.Fatalf("Prune(keep_last=0): %v", err)
		}
		tup, err := s.GetTuple(ctx, checkpoint.Config{ThreadID: "t1"})
		if err != nil || tup != nil {
			t.Fatalf("after keep_last=0: GetTuple = %v, %v; want nil, nil", tup, err)
		}
	})

	t.Run("overrides_delete_strategy", func(t *testing.T) {
		s := newSaver(t)
		cfgs := putChain(t, s, "t1", "", 4, nil)
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneDeleteAll, checkpoint.WithKeepLast(2)); err != nil {
			t.Fatalf("Prune(delete, keep_last=2): %v", err)
		}
		ids := listIDs(t, s, checkpoint.Config{ThreadID: "t1"})
		want := []string{cfgs[3].CheckpointID, cfgs[2].CheckpointID}
		if !slices.Equal(ids, want) {
			t.Fatalf("delete with keep_last=2 = %v, want %v (keep_last takes precedence)", ids, want)
		}
	})

	t.Run("negative_errors", func(t *testing.T) {
		s := newSaver(t)
		putChain(t, s, "t1", "", 2, nil)
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(-1)); err == nil {
			t.Fatal("Prune(keep_last=-1) = nil error, want error")
		}
		if ids := listIDs(t, s, checkpoint.Config{ThreadID: "t1"}); len(ids) != 2 {
			t.Fatalf("failed prune damaged the thread: %v", ids)
		}
	})

	t.Run("delta_window_plus_closure", func(t *testing.T) {
		s := newSaver(t)
		configs, _ := putDeltaThread(t, s, "t1", "", map[string]string{"m": "wb..w."}, "snapshot", nil)
		head := configs[len(configs)-1]
		before := readDeltaHistory(t, s, head, []string{"m"})
		if err := s.Prune(ctx, []string{"t1"}, checkpoint.PruneKeepLatest, checkpoint.WithKeepLast(2)); err != nil {
			t.Fatalf("Prune(keep_last=2): %v", err)
		}
		// Window {4, 5} plus the closure {1}: the head still reads the same.
		assertKeptLinks(t, saverPruneLinks(t, s, configs), []int{1, 4, 5})
		if got := readDeltaHistory(t, s, head, []string{"m"}); !reflect.DeepEqual(got, before) {
			t.Fatalf("head reads differ after keep_last=2:\nbefore %+v\nafter  %+v", before, got)
		}
	})
}

// testPruneCyclicAncestrySafe pins the safety contract on a cyclic parent
// chain: the prune either fails loud (langgraph-redis #252 raises before any
// keys of the thread are deleted — memory/sqlite/redis) or ends the keep
// window at the loop (the postgres saver, upstream test_prune.py:442) — and
// in BOTH cases the head's delta reconstruction is unchanged. The thread
// carries counters (so the dependency walk runs and reaches the loop) but no
// stored value, making the walk circle the chain.
func testPruneCyclicAncestrySafe(t *testing.T, newSaver func(t *testing.T) checkpoint.Saver) {
	t.Helper()
	ctx := context.Background()
	s := newSaver(t)
	tid := "prune-cycle"

	configs, cps := putDeltaThread(t, s, tid, "", map[string]string{"m": "...."}, nil, nil)
	head := configs[len(configs)-1]
	before := readDeltaHistory(t, s, head, []string{"m"})

	// Loop the chain: the oldest checkpoint's parent becomes the head,
	// replacing its record (Put re-put semantics keep the blob, change the
	// parent link).
	looped := cps[0]
	loopedCfg := checkpoint.Config{ThreadID: tid, CheckpointID: head.CheckpointID}
	if _, err := s.Put(ctx, loopedCfg, looped, deltaCounters("m"), nil); err != nil {
		t.Fatalf("re-Put loop: %v", err)
	}

	err := s.Prune(ctx, []string{tid}, checkpoint.PruneKeepLatest)
	if err != nil {
		// Fail-loud saver: the thread must be untouched.
		if links := saverPruneLinks(t, s, configs); len(links) != len(configs) {
			t.Fatalf("failing prune still deleted: %+v", links)
		}
	}
	if got := readDeltaHistory(t, s, head, []string{"m"}); !reflect.DeepEqual(got, before) {
		t.Fatalf("head reads differ after cyclic prune (err=%v):\nbefore %+v\nafter  %+v", err, before, got)
	}
}
