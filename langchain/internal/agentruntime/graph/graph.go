// Package graph is a thin alias layer over
// `github.com/projanvil/langchain-golang/langgraph/graph`; see that package
// for documentation. New code should import langgraph/graph directly.
package graph

import lcgraph "github.com/projanvil/langchain-golang/langgraph/graph"

// NodeFunc aliases lcgraph.NodeFunc: a node's execution function, receiving
// the runtime and current state and returning an update or error.
type NodeFunc = lcgraph.NodeFunc

// ConditionalEdge aliases lcgraph.ConditionalEdge: a router returning the
// next node names or Sends based on state (Python's add_conditional_edges
// callables).
type ConditionalEdge = lcgraph.ConditionalEdge

// StateGraph aliases lcgraph.StateGraph: the graph builder (Python's
// langgraph.graph.StateGraph).
type StateGraph = lcgraph.StateGraph

// CompileOption aliases lcgraph.CompileOption: an option configuring Compile.
type CompileOption = lcgraph.CompileOption

// CompiledGraph aliases lcgraph.CompiledGraph: an executable graph (Python's
// CompiledStateGraph).
type CompiledGraph = lcgraph.CompiledGraph

// Options aliases lcgraph.Options: the per-invocation configuration of a run.
type Options = lcgraph.Options

// Result aliases lcgraph.Result: Invoke's outcome, splitting final values
// from pending interrupts.
type Result = lcgraph.Result

// RawEventKind aliases lcgraph.RawEventKind: the graph-level lifecycle kinds
// (node start/end) of streamed internal events.
type RawEventKind = lcgraph.RawEventKind

// RawEvent aliases lcgraph.RawEvent: one graph-internal streaming lifecycle
// event.
type RawEvent = lcgraph.RawEvent

// NodeEventSink aliases lcgraph.NodeEventSink: the goroutine-safe receiver of
// RawEvents during a streamed execution.
type NodeEventSink = lcgraph.NodeEventSink

const (
	RawNodeStart = lcgraph.RawNodeStart
	RawNodeEnd   = lcgraph.RawNodeEnd
)

var (
	To                   = lcgraph.To
	NewStateGraph        = lcgraph.NewStateGraph
	WithCheckpointer     = lcgraph.WithCheckpointer
	WithRecursionLimit   = lcgraph.WithRecursionLimit
	WithInterruptBefore  = lcgraph.WithInterruptBefore
	WithInterruptAfter   = lcgraph.WithInterruptAfter
	Interrupt            = lcgraph.Interrupt
	ContextWithEventSink = lcgraph.ContextWithEventSink
	EventSinkFromContext = lcgraph.EventSinkFromContext
)
