package channels

// lastValueAfterFinish mirrors Python's `LastValueAfterFinish` channel
// (channels/last_value.py:81-151): it buffers the last value received but
// only makes it available after Finish; once consumed (Consume), the value
// is cleared. Unlike LastValue, any number of writes per step is allowed
// and the last one wins.
type lastValueAfterFinish struct {
	value    any
	set      bool
	finished bool
}

// LastValueAfterFinishState is the Checkpoint payload of a
// LastValueAfterFinish channel: the buffered value plus whether Finish has
// been called on it (Python checkpoints the tuple `(value, finished)`).
type LastValueAfterFinishState struct {
	Value    any
	Finished bool
}

// NewLastValueAfterFinish returns a `Channel` equivalent to Python's
// `LastValueAfterFinish`. The Channel interface has no Finish hook, so the
// concrete type exposes Finish/Consume as additional methods, reached the
// same way the executor reaches Barrier.Consume — via an
// `interface{ Finish() bool }` / `interface{ Consume() bool }` assertion.
//
// The graph executor uses this channel for `defer=True` nodes: each deferred
// node gets a `branch:to:<node>` LastValueAfterFinish prototype registered at
// Compile time (Python's attach_node, graph/state.py:1530-1535), routing
// writes into the node arm it, and the executor broadcasts Finish at the
// quiet points of the run (Python's apply_writes tail, pregel/_algo.py:336-343),
// which dispatches the held node once every other superstep task has
// completed.
func NewLastValueAfterFinish() Channel {
	return &lastValueAfterFinish{}
}

func (c *lastValueAfterFinish) Update(values []any) (bool, error) {
	if len(values) == 0 {
		return false, nil
	}
	// Python: self.finished = False; self.value = values[-1]
	c.finished = false
	c.value, c.set = values[len(values)-1], true
	return true, nil
}

func (c *lastValueAfterFinish) Get() (any, error) {
	if !c.set || !c.finished {
		return nil, ErrEmptyChannel
	}
	return c.value, nil
}

func (c *lastValueAfterFinish) IsAvailable() bool {
	return c.set && c.finished
}

// Checkpoint persists the buffered value plus the finish flag as a JSON-native
// map ("value"/"finished"), mirroring Python's `(value, finished)` tuple. The
// map shape (not a struct) keeps the payload encodable by every saver,
// including the JSON serde registry (which only serializes JSON-native values
// and registered envelope types); the value itself must likewise be
// serde-encodable, which holds for executor-produced arms (the types.START
// string). An empty channel is omitted from the checkpoint, matching the
// other channels' empty-omit contract.
func (c *lastValueAfterFinish) Checkpoint() (any, bool) {
	if !c.set {
		return nil, false
	}
	return map[string]any{"value": c.value, "finished": c.finished}, true
}

// FromCheckpoint restores a channel from a Checkpoint payload. Accepted
// shapes: nil (the omitted-channel restore: a fresh channel), the JSON-native
// map {"value", "finished"} this type's Checkpoint returns (as stored, and as
// JSON-decoded by the savers), and the typed LastValueAfterFinishState
// (in-memory callers predating the map shape). Anything else starts empty,
// mirroring Python's `if checkpoint is not MISSING` guard.
func (c *lastValueAfterFinish) FromCheckpoint(value any) Channel {
	switch st := value.(type) {
	case LastValueAfterFinishState:
		return &lastValueAfterFinish{value: st.Value, set: true, finished: st.Finished}
	case map[string]any:
		out := &lastValueAfterFinish{}
		if v, ok := st["value"]; ok {
			out.value = v
			out.set = true
		}
		if f, ok := st["finished"].(bool); ok {
			out.finished = f
		}
		return out
	default:
		// nil (omitted channel) or a foreign payload: start empty.
		return &lastValueAfterFinish{}
	}
}

// Finish marks the buffered value available, mirroring Python's finish():
// true only on the unfinished-with-value transition.
func (c *lastValueAfterFinish) Finish() bool {
	if !c.finished && c.set {
		c.finished = true
		return true
	}
	return false
}

// Consume clears a finished value, mirroring Python's consume(): true only
// when the channel was finished.
func (c *lastValueAfterFinish) Consume() bool {
	if c.finished {
		c.finished = false
		c.value, c.set = nil, false
		return true
	}
	return false
}
