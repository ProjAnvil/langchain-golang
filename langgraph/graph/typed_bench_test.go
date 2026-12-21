package graph

// typed_bench_test.go measures the typed façade's boundary cost against the
// untyped NodeFunc path: the per-node decode/encode round trip (ReflectCodec)
// and the end-to-end graph run. Python pays the equivalent cost through
// pydantic's _coerce_state at every node boundary.

import (
	"fmt"
	"testing"

	"github.com/projanvil/langchain-golang/langgraph/runtime"
)

type benchState struct {
	Query   string   `json:"query"`
	Items   []string `json:"items"`
	Total   int      `json:"total"`
	Notes   []string `json:"notes"`
	Enabled bool     `json:"enabled"`
}

func benchMap() map[string]any {
	return map[string]any{
		"query":   "find widgets",
		"items":   []any{"a", "b", "c"},
		"total":   float64(3),
		"notes":   []any{"n1", "n2"},
		"enabled": true,
	}
}

// BenchmarkCodecRoundTrip isolates the per-node decode(state→S)+encode(S→map)
// cost the typed adapters add.
func BenchmarkCodecRoundTrip(b *testing.B) {
	state := benchMap()
	codec := ReflectCodec{}
	var out benchState
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := codec.DecodeState(state, &out); err != nil {
			b.Fatal(err)
		}
		out.Total++
		if _, err := codec.EncodeUpdate(out); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkUntypedNode runs a 3-node graph on plain NodeFuncs.
func BenchmarkUntypedNode(b *testing.B) {
	g := NewStateGraph()
	step := func(_ runtime.Runtime, state map[string]any) (any, error) {
		total, _ := state["total"].(int)
		return map[string]any{"total": total + 1}, nil
	}
	g.AddNode("a", step)
	g.AddNode("b", step)
	g.AddNode("c", step)
	g.AddEdge("a", "b")
	g.AddEdge("b", "c")
	g.SetEntryPoint("a")
	g.SetFinishPoint("c")
	cg, err := g.Compile()
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := cg.Invoke(b.Context(), map[string]any{"total": 0}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkTypedNode runs the same graph through TypedNode adapters.
func BenchmarkTypedNode(b *testing.B) {
	g := NewStateGraph()
	step := TypedNode(func(_ runtime.Runtime, s benchState) (benchState, error) {
		s.Total++
		return s, nil
	})
	g.AddNode("a", step)
	g.AddNode("b", step)
	g.AddNode("c", step)
	g.AddEdge("a", "b")
	g.AddEdge("b", "c")
	g.SetEntryPoint("a")
	g.SetFinishPoint("c")
	cg, err := g.Compile()
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, err := cg.Invoke(b.Context(), map[string]any{"total": 0}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkIssue6DecodeEncode reproduces issue #6's matrix: the boundary
// round trip against a state carrying a growing messages slice, in both
// postures — the default (boundary copies, pydantic parity) and Shared
// (read-only aliasing, the TypedDict posture).
func BenchmarkIssue6DecodeEncode(b *testing.B) {
	for _, n := range []int{10, 100, 1000} {
		msgs := make([]string, n)
		for i := range msgs {
			msgs[i] = "placeholder message body"
		}
		st := map[string]any{"messages": msgs, "step": 7, "mode": "run", "done": true, "weight": 1.5}
		for _, shared := range []bool{false, true} {
			codec := ReflectCodec{Shared: shared}
			label := fmt.Sprintf("n=%d/shared=%v", n, shared)
			b.Run(label, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					var s bigState
					if err := codec.DecodeState(st, &s); err != nil {
						b.Fatal(err)
					}
					if _, err := codec.EncodeUpdate(s); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// bigState is the issue-#6 agent-shaped state: a growing messages slice
// plus four scalar fields.
type bigState struct {
	Messages []string `json:"messages"`
	Step     int      `json:"step"`
	Mode     string   `json:"mode"`
	Done     bool     `json:"done"`
	Weight   float64  `json:"weight"`
}
