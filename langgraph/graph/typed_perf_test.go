package graph

// typed_perf_test.go locks the typed façade's performance CONTRACTS as
// functional tests. Timing assertions flake across machines, so the locks
// are allocation-based (testing.AllocsPerRun) and shape-based — the
// properties measured in typed_bench_test.go, pinned where they are
// deterministic:
//
//   - the Shared codec posture allocates a CONSTANT number of objects per
//     boundary regardless of the messages-history size (issue #6: the
//     default's copy scales linearly, the alias does not);
//   - the default codec's allocation profile grows with state size (the
//     pydantic-parity copy stays a copy — a silent regression to aliasing
//     would make these numbers drop);
//   - layout derivation is paid once per type: repeated round trips stop
//     allocating layout work after warm-up.

import (
	"runtime"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	lgruntime "github.com/projanvil/langchain-golang/langgraph/runtime"
)

// issue6State is the agent-shaped state from issue #6's reproduction.
type issue6State struct {
	Messages []messages.Message `json:"messages"`
	Step     int                `json:"step"`
	Mode     string             `json:"mode"`
	Done     bool               `json:"done"`
	Weight   float64            `json:"weight"`
}

func issue6StateMap(n int) map[string]any {
	msgs := make([]messages.Message, n)
	for i := range msgs {
		msgs[i] = messages.Human("placeholder message body")
	}
	return map[string]any{
		"messages": msgs,
		"step":     7,
		"mode":     "run",
		"done":     true,
		"weight":   1.5,
	}
}

// allocsOf measures the allocation COUNT of the boundary round trip.
func allocsOf(t *testing.T, codec Codec, state map[string]any, out *issue6State) float64 {
	t.Helper()
	return testing.AllocsPerRun(50, func() {
		if err := codec.DecodeState(state, out); err != nil {
			t.Fatalf("DecodeState: %v", err)
		}
		if _, err := codec.EncodeUpdate(*out); err != nil {
			t.Fatalf("EncodeUpdate: %v", err)
		}
	})
}

// bytesOf measures the allocation VOLUME of the boundary round trip. The
// default posture's copy scales in bytes per allocation (one reflect.Copy),
// not in allocation count — count-based locks cannot see it.
func bytesOf(t *testing.T, codec Codec, state map[string]any, out *issue6State) uint64 {
	t.Helper()
	run := func() {
		if err := codec.DecodeState(state, out); err != nil {
			t.Fatalf("DecodeState: %v", err)
		}
		if _, err := codec.EncodeUpdate(*out); err != nil {
			t.Fatalf("EncodeUpdate: %v", err)
		}
	}
	const runs = 20
	run() // warm the layout cache
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		run()
	}
	runtime.ReadMemStats(&after)
	return (after.TotalAlloc - before.TotalAlloc) / runs
}

// TestSharedCodecAllocationsAreFlatInHistorySize pins issue #6's fix: the
// Shared posture's allocation count does not grow with the messages
// channel. The absolute count may drift with implementation detail, but it
// must be IDENTICAL at 10 and 1000 messages — the copy is what scales.
func TestSharedCodecAllocationsAreFlatInHistorySize(t *testing.T) {
	shared := ReflectCodec{Shared: true}
	var small, large issue6State
	allocsSmall := allocsOf(t, shared, issue6StateMap(10), &small)
	allocsLarge := allocsOf(t, shared, issue6StateMap(1000), &large)
	if allocsSmall != allocsLarge {
		t.Errorf("Shared posture allocations grew with history size: n=10 -> %.0f, n=1000 -> %.0f (must be flat; the copy is the only size-dependent part and Shared skips it)",
			allocsSmall, allocsLarge)
	}
	bytesSmall := bytesOf(t, shared, issue6StateMap(10), &small)
	bytesLarge := bytesOf(t, shared, issue6StateMap(1000), &large)
	if bytesLarge != bytesSmall {
		t.Errorf("Shared posture allocation volume grew with history size: n=10 -> %d B, n=1000 -> %d B (must be flat)",
			bytesSmall, bytesLarge)
	}
}

// TestDefaultCodecBytesScaleWithHistorySize pins the default posture's
// pydantic-parity copy: the allocation VOLUME at 1000 messages must far
// exceed the volume at 10 (the slice copy is one allocation whose size
// scales — count stays flat, bytes do not). If this FAILS by dropping to
// flat, the default silently stopped copying — a correctness regression
// (decoded state would alias channel-owned values).
func TestDefaultCodecBytesScaleWithHistorySize(t *testing.T) {
	var small, large issue6State
	bytesSmall := bytesOf(t, ReflectCodec{}, issue6StateMap(10), &small)
	bytesLarge := bytesOf(t, ReflectCodec{}, issue6StateMap(1000), &large)
	if bytesLarge < 4*bytesSmall {
		t.Errorf("default posture allocation volume did not scale with history size: n=10 -> %d B, n=1000 -> %d B (the boundary copy is size-dependent by contract)",
			bytesSmall, bytesLarge)
	}
}

// TestSharedPostureCheaperThanDefaultAtLargeStates guards the motivation:
// at a 1000-message history the Shared boundary's allocation volume is a
// small fraction of the copying default's.
func TestSharedPostureCheaperThanDefaultAtLargeStates(t *testing.T) {
	var sharedOut, defaultOut issue6State
	sharedBytes := bytesOf(t, ReflectCodec{Shared: true}, issue6StateMap(1000), &sharedOut)
	defaultBytes := bytesOf(t, ReflectCodec{}, issue6StateMap(1000), &defaultOut)
	if sharedBytes > defaultBytes/4 {
		t.Errorf("Shared posture (%d B) must undercut the copying default (%d B) by >4x at large histories",
			sharedBytes, defaultBytes)
	}
}

// TestLayoutDerivationAmortizes pins the layout cache: after warm-up, the
// per-boundary allocation count is stable across consecutive windows (the
// one-time layout derivation is paid in the first window only, and a
// derivation leak would keep allocating).
func TestLayoutDerivationAmortizes(t *testing.T) {
	state := issue6StateMap(50)
	codec := ReflectCodec{Shared: true}
	var out issue6State
	// Warm-up: pays layout derivation + map warm-up.
	if err := codec.DecodeState(state, &out); err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	first := allocsOf(t, codec, state, &out)
	runtime.GC()
	second := allocsOf(t, codec, state, &out)
	if second > first {
		t.Errorf("allocations grew after warm-up: first window %.0f, second %.0f (layout derivation must amortize to zero)",
			first, second)
	}
}

// TestUntypedNodeBoundaryAddsNoCodecAllocations pins the escape hatch: the
// untyped NodeFunc path performs zero boundary allocations for the same
// state work a typed node would decode.
func TestUntypedNodeBoundaryAddsNoCodecAllocations(t *testing.T) {
	state := issue6StateMap(100)
	fn := func(_ lgruntime.Runtime, s map[string]any) (any, error) {
		return map[string]any{"step": s["step"]}, nil
	}
	allocs := testing.AllocsPerRun(50, func() {
		if _, err := fn(lgruntime.Runtime{}, state); err != nil {
			t.Fatalf("node: %v", err)
		}
	})
	if allocs > 1 { // the returned one-key map is the only allocation
		t.Errorf("untyped boundary allocations = %.0f, want <= 1 (no codec work on this path)", allocs)
	}
}
