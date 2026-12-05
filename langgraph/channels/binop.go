package channels

import "reflect"

// binaryOperator mirrors Python's `BinaryOperatorAggregate` channel: it
// folds each superstep's writes into the current value with a `Reducer`
// (e.g. `AppendSliceReducer` or `MessagesReducer`).
type binaryOperator struct {
	op         Reducer
	value      any
	set        bool
	messagesOp bool
}

// NewBinaryOperator returns a `Channel` equivalent to Python's
// `BinaryOperatorAggregate`, reducing writes left-to-right with op.
func NewBinaryOperator(op Reducer) Channel {
	return &binaryOperator{op: op, messagesOp: isMessagesReducer(op)}
}

// isMessagesReducer identifies the canonical messages reducer. Go function
// values are not comparable, so this compares code pointers — the same
// approach used for the messages-delta marker in DeltaChannel.
func isMessagesReducer(op Reducer) bool {
	if op == nil {
		return false
	}
	a := reflect.ValueOf(op).Pointer()
	b := reflect.ValueOf(Reducer(MessagesReducer)).Pointer()
	return a != 0 && a == b
}

// IsMessagesBinaryOperator reports whether ch is a BinaryOperatorAggregate
// whose reducer is MessagesReducer (Python's add_messages). It gates the
// message-ID stamping extended in langgraph 1.2.24 (#9772).
func IsMessagesBinaryOperator(ch Channel) bool {
	b, ok := ch.(*binaryOperator)
	return ok && b.messagesOp
}

func (c *binaryOperator) Update(values []any) (bool, error) {
	if len(values) == 0 {
		return false, nil
	}
	seenOverwrite := false
	for _, v := range values {
		if !c.set {
			// The first value seeds the channel; op is not applied
			// (mirrors Python's MISSING path: binop.update consumes
			// values[0] before its Overwrite-detection loop, reachable
			// only when typ() is not instantiable — Python's
			// instantiable types instead seed typ() at construction and
			// reduce on every update, storing an Overwrite's inner
			// value, which this unwrap matches). Overwrite means "write
			// Value directly" (overwrite.go), and storing the marker itself
			// would leak the wrapper into Get/Checkpoint and every later
			// merge's type assertions (pinned by
			// TestBinaryOperatorSeedsOverwriteInnerValue; DIVERGENCES.md,
			// "langgraph binop zero-seed parity").
			if ow, ok := AsOverwrite(v); ok {
				v = ow
			}
			c.value, c.set = v, true
			continue
		}
		if ow, ok := AsOverwrite(v); ok {
			if seenOverwrite {
				return false, &InvalidUpdateError{
					Channel: "BinaryOperator",
					Reason:  "can receive only one Overwrite value per super-step",
				}
			}
			// The Overwrite REPLACES the entire accumulated value,
			// bypassing the reducer. Mirrors Python's binop.update: after
			// an Overwrite, subsequent non-Overwrite values in the same
			// super-step are skipped (the `if not seen_overwrite` guard).
			c.value = ow
			seenOverwrite = true
			continue
		}
		if !seenOverwrite {
			next, err := c.op(c.value, v)
			if err != nil {
				return false, err
			}
			c.value = next
		}
	}
	return true, nil
}

func (c *binaryOperator) Get() (any, error) {
	if !c.set {
		return nil, ErrEmptyChannel
	}
	return c.value, nil
}

func (c *binaryOperator) IsAvailable() bool {
	return c.set
}

func (c *binaryOperator) Checkpoint() (any, bool) {
	if !c.set {
		return nil, false
	}
	return c.value, true
}

func (c *binaryOperator) FromCheckpoint(value any) Channel {
	// A thread written while this field was a DeltaChannel stores snapshot
	// blobs: unwrap one to its inner value instead of restoring the blob
	// struct as the channel's value (#9302, mirrors Python's
	// BinaryOperatorAggregate.from_checkpoint unwrapping _DeltaSnapshot).
	if inner, ok := asDeltaSnapshot(value); ok {
		value = inner
	}
	if value == nil {
		return &binaryOperator{op: c.op, messagesOp: c.messagesOp}
	}
	return &binaryOperator{op: c.op, value: value, set: true, messagesOp: c.messagesOp}
}

// IsBinaryOperator reports whether ch is a binaryOperator (the channel behind
// StateGraph.AddReducer). The checkpoint walk uses it to recognize plain
// reducers that were DeltaChannels when the thread was written (#9302).
func IsBinaryOperator(ch Channel) bool {
	_, ok := ch.(*binaryOperator)
	return ok
}
