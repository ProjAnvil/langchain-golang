// Package agentruntime is a thin alias layer over the public
// `github.com/projanvil/langchain-golang/langgraph` packages, kept so
// existing consumers (langchain/agents) compile unchanged after the graph
// runtime was promoted out of `internal`. New code should import the
// langgraph packages directly.
package agentruntime

import "github.com/projanvil/langchain-golang/langgraph/types"

const (
	START       = types.START
	END         = types.END
	ParentGraph = types.ParentGraph
)

// Send aliases types.Send: a directional dispatch invoking a node with
// per-invocation input (Python's langgraph.types.Send).
type Send = types.Send

// Command aliases types.Command: a state update and/or routing decision
// returned by a node or tool (Python's langgraph.types.Command).
type Command = types.Command

// Interrupt aliases types.Interrupt: one pause in graph execution surfaced to
// the caller (Python's langgraph.types.Interrupt).
type Interrupt = types.Interrupt

// GraphInterrupt aliases types.GraphInterrupt: the sentinel error a node's
// execution stops with on an unresolved Interrupt (Python's GraphInterrupt
// GraphBubbleUp exception).
type GraphInterrupt = types.GraphInterrupt
