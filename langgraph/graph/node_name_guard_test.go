package graph

import (
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/langgraph/runtime"
)

// Node names carrying "/" or ":" would silently corrupt subgraph
// checkpoint_ns and task-id parsing (both are built from node names with
// those separators); Python rejects its own NS separators at add_node time
// (state.py:809-813), and this port must reject its own.
func TestAddNodeRejectsSeparatorCharacters(t *testing.T) {
	for _, name := range []string{"a/b", "a:b", "lead/follow", "ns:task"} {
		g := NewStateGraph()
		g.AddNode(name, func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return nil, nil
		})
		if g.err == nil {
			t.Fatalf("AddNode(%q) accepted a reserved separator", name)
		}
		if !strings.Contains(g.err.Error(), "reserved character") {
			t.Fatalf("AddNode(%q) error = %v, want the reserved-character message", name, g.err)
		}
	}
	// Sanity: plain names pass.
	g := NewStateGraph()
	g.AddNode("plain", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	if g.err != nil {
		t.Fatalf("plain name rejected: %v", g.err)
	}
}
