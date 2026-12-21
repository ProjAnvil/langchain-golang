// Package checkpoint is a thin alias layer over
// `github.com/projanvil/langchain-golang/langgraph/checkpoint`; see that
// package for documentation. New code should import langgraph/checkpoint
// directly.
//
// The shim remains for in-repo compatibility only. Note that the Saver
// interface broke twice pre-1.0: in M2 (the versioned
// GetTuple/List/Put/PutWrites/DeleteThread contract keyed by Config replaced
// the M1 Get/Put/Delete methods) and in M5 (ListOptions gained Filter,
// Write gained TaskPath, and PutWrites gained a taskPath parameter); the
// type aliases still resolve unchanged.
package checkpoint

import "github.com/projanvil/langchain-golang/langgraph/checkpoint"

// Config aliases checkpoint.Config: a checkpoint position within a thread
// (Python's RunnableConfig configurable fields).
type Config = checkpoint.Config

// Checkpoint aliases checkpoint.Checkpoint: a versioned snapshot of a run's
// channel state at a superstep boundary.
type Checkpoint = checkpoint.Checkpoint

// PlannedTask aliases checkpoint.PlannedTask: a node invocation scheduled for
// a future superstep.
type PlannedTask = checkpoint.PlannedTask

// Metadata aliases checkpoint.Metadata: how a checkpoint was produced
// (Python's CheckpointMetadata).
type Metadata = checkpoint.Metadata

// Write aliases checkpoint.Write: one pending write a task recorded against a
// checkpoint (Python's PendingWrite).
type Write = checkpoint.Write

// Tuple aliases checkpoint.Tuple: a checkpoint bundled with everything needed
// to resume from it (Python's CheckpointTuple).
type Tuple = checkpoint.Tuple

// ListOptions aliases checkpoint.ListOptions: the filters for Saver.List.
type ListOptions = checkpoint.ListOptions

// Saver aliases checkpoint.Saver: the versioned checkpoint persistence
// contract (GetTuple/List/Put/PutWrites/DeleteThread).
type Saver = checkpoint.Saver

// MemorySaver aliases checkpoint.MemorySaver: the in-memory Saver (Python's
// InMemorySaver).
type MemorySaver = checkpoint.MemorySaver

// NewMemorySaver aliases checkpoint.NewMemorySaver, which constructs an empty
// MemorySaver.
var NewMemorySaver = checkpoint.NewMemorySaver
