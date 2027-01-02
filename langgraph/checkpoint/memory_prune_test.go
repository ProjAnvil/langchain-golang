package checkpoint

import (
	"strings"
	"testing"
)

// TestMemorySaverPruneCyclicAncestryRaises pins the fail-loud cyclic-ancestry
// behavior of the reference prune on MemorySaver: langgraph-redis #252 raises
// (ValueError "Cyclic checkpoint ancestry") BEFORE any keys of the thread are
// deleted (redis/__init__.py:1790-1795); the postgres saver deliberately
// differs (its upstream ends the keep window silently, test_prune.py:442 —
// see the shared savertest safety contract).
func TestMemorySaverPruneCyclicAncestryRaises(t *testing.T) {
	ctx := t.Context()
	s := NewMemorySaver()

	// A DeltaChannel thread (counters name the channel) whose parent chain is
	// looped: cp0's parent points back at the head. No stored values, so the
	// dependency walk circles the chain and must discover the loop.
	counters := Metadata{Source: "loop", CountersSinceDeltaSnapshot: map[string][2]int{"m": {1, 1}}}
	var cfg Config
	ids := make([]string, 4)
	for i := range 4 {
		cp := Checkpoint{V: 1, ID: NewID(i + 1), ChannelVersions: map[string]int64{"m": int64(i)}}
		next, err := s.Put(ctx, cfg, cp, counters, nil)
		if err != nil {
			t.Fatalf("Put %d: %v", i, err)
		}
		ids[i] = cp.ID
		cfg = next
	}
	looped := Checkpoint{V: 1, ID: ids[0], ChannelVersions: map[string]int64{"m": 0}}
	if _, err := s.Put(ctx, Config{ThreadID: cfg.ThreadID, CheckpointID: ids[3]}, looped, counters, nil); err != nil {
		t.Fatalf("re-Put loop edge: %v", err)
	}

	err := s.Prune(ctx, []string{cfg.ThreadID}, PruneKeepLatest)
	if err == nil {
		t.Fatal("Prune on a cyclic-ancestry thread = nil error, want error")
	}
	if !strings.Contains(err.Error(), "cyclic checkpoint ancestry") {
		t.Fatalf("Prune error = %v, want a cyclic-ancestry failure", err)
	}
	// The failing prune must not have deleted anything.
	tups, err := s.List(ctx, Config{ThreadID: cfg.ThreadID}, ListOptions{})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(tups) != 4 {
		t.Fatalf("failing prune deleted checkpoints: %d survive, want 4", len(tups))
	}
}
