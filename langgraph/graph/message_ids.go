package graph

// ensureMessageIDs gives every message written to a messages channel a
// stable, non-empty ID before the write is applied or persisted — the Go half
// of Python's ensure_message_ids (langgraph/pregel/_messages.py, #9275 and
// #9772; only the ID half applies: Go's write surface has no strings/dicts
// to coerce).
//
// A DeltaChannel replays its saved writes on every read and MessagesReducer
// does not fill in missing IDs, so a message saved without an ID comes back
// without one on every read and nothing can target it by ID (a RemoveMessage
// update by a later turn errors on the unknown ID). Stamping happens at the
// producers — the superstep's task outcomes, the graph input, and UpdateState
// values — so the same stamped writes are applied live, streamed, and
// persisted on every path downstream of them: the task-writes commit and
// pause persistence (completedTaskWrites), the delta input writes
// (persistDeltaInputWrites), UpdateState's force-snapshot, and the exit
// accumulator (checkpointSink.putWrites receives already-stamped writes).
//
// Gating mirrors Python's channel check: a DeltaChannel built by
// channels.NewMessagesDeltaChannel, or a BinaryOperatorAggregate whose reducer
// is MessagesReducer (add_messages). Other channels keep their old behavior.
// Go's input map is already keyed by target channel, so the START-input case
// from #9772 is covered by the same per-channel pass.
//
// #9991 (Python 733613272): a ROOT run's input messages with no ID (or an
// empty one) get a deterministic id derived from the run id instead of a
// random one — InputMessageID(runID, key, index), a uuid5 whose form is a
// fixed contract servers rely on (langgraph-api's /transcript looks a run's
// input messages up by id without reading checkpoints). The derivation rides
// the graph-INPUT stamping pass only (ensureInputMessageIDs); task outcomes
// and UpdateState keep random ids, exactly like Python, where only the
// `_first` input path passes a run id. Nested runs never derive (the loop
// gates on `not is_nested`), and a derived id already present on the thread
// falls back to a random id with a warning, so a reused run id cannot
// replace an earlier run's messages.

import (
	"fmt"
	"log/slog"
	"maps"
	"sync/atomic"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// messageIDSeq supplies the clock sequence for message IDs minted by
// newMessageID (a per-process counter; see checkpoint.NewID).
var messageIDSeq atomic.Int64

// newMessageID mints an ID for a message written without one, mirroring
// Python's str(uuid4()) in ensure_message_ids. It reuses the repo's
// dependency-free ID idiom (checkpoint.NewID: timestamp-clockseq-random):
// message IDs carry no ordering requirement, only uniqueness within and
// across processes.
func newMessageID() string {
	return checkpoint.NewID(int(messageIDSeq.Add(1)))
}

// InputMessageID returns the ID a run's input message gets when it has none,
// the Go form of Python's exported input_message_id
// (langgraph.graph.message, #9991). runID is the run's Options.RunID (Python's
// `configurable["run_id"]`) and must parse as a UUID — anything else is an
// error, mirroring Python's ValueError. key is the channel the message is
// written to and index its position in the list written there, 0 when it is
// written alone.
//
// The uuid5(runID, "input:{key}:{index}") form is a FIXED CONTRACT: servers
// store and look the id up by it without reading checkpoints, so it will not
// change. Each run on a thread needs its own run id — a run reusing an
// earlier run's id would derive that run's ids; the loop detects the clash
// against the thread's saved channels and falls back to a random id with a
// warning (see inputMessageIDs).
func InputMessageID(runID, key string, index int) (string, error) {
	namespace, err := uuid.Parse(runID)
	if err != nil {
		return "", fmt.Errorf("graph: input message id run id %q is not a UUID: %w", runID, err)
	}
	// uuid5 is SHA-1 based (RFC 4122 §5.3 / RFC 9562 §5.5) — the same
	// derivation as Python's uuid.uuid5, so ids match across the two runtimes
	// for the same (runID, key, index).
	return uuid.NewSHA1(namespace, []byte(fmt.Sprintf("input:%s:%d", key, index))).String(), nil
}

// ensureMessageIDs returns update with every messages-channel entry stamped
// by withMessageIDsAt (no input ids: every id-less message gets a random one).
// The caller's map and values are never mutated: when any entry changes, a new
// map is returned with only that entry replaced; otherwise update is returned
// as-is. Task outcomes and UpdateState values stamp here — Python derives ids
// on the graph-input path only, so neither site passes a run id (#9991).
func (g *CompiledGraph) ensureMessageIDs(update map[string]any) map[string]any {
	return g.ensureInputMessageIDs(update, "", nil)
}

// ensureInputMessageIDs is ensureMessageIDs with the graph-input derivation
// of #9991: when runID is a non-empty UUID, each messages-channel entry's
// id-less messages get InputMessageID(runID, key, index); a non-UUID runID
// (or the empty "" of the no-derivation sites) leaves every stamped id
// random. saved holds the thread's channel values as the run loaded them (nil
// for a fresh thread): a derived id already present there falls back to a
// random id, with a warning.
func (g *CompiledGraph) ensureInputMessageIDs(update map[string]any, runID string, saved map[string]any) map[string]any {
	if len(update) == 0 {
		return update
	}
	var out map[string]any
	for k, v := range update {
		stamped, changed := g.stampChannelValue(k, v, inputMessageIDs(runID, k, saved))
		if !changed {
			continue
		}
		if out == nil {
			out = make(map[string]any, len(update))
			maps.Copy(out, update)
		}
		out[k] = stamped
	}
	if out == nil {
		return update
	}
	return out
}

// inputMessageIDs returns the per-index id resolver for one input channel
// (Python's _input_ids): InputMessageID(runID, key, index), falling back to a
// random id when the derived id is already present in saved[key] — the
// thread's saved value for the channel — with a warning. A runID that is not
// a UUID (including the no-derivation "") returns nil: every stamped id is
// random, the pre-#9991 behavior. The saved ids are computed lazily, on the
// first derivation, and cached for the channel (Python's `taken`).
func inputMessageIDs(runID, key string, saved map[string]any) func(index int) string {
	if _, err := uuid.Parse(runID); err != nil {
		return nil
	}
	var taken map[string]struct{}
	return func(index int) string {
		id, err := InputMessageID(runID, key, index)
		if err != nil {
			// Unreachable (runID parsed above); a random id keeps the
			// resolver total.
			return newMessageID()
		}
		if taken == nil {
			taken = savedMessageIDs(saved[key])
		}
		if _, used := taken[id]; !used {
			return id
		}
		slog.Warn(fmt.Sprintf("graph: run %s reuses an earlier run's id: the input message at %s[%d] gets a random id so it does not replace that run's message", runID, key, index))
		return newMessageID()
	}
}

// savedMessageIDs collects the message ids already present in a thread's
// saved channel value (Python's _saved_message_ids): the ids of
// []messages.Message / []messages.MessageUpdate elements, and of the string
// "id" fields of JSON-decoded message maps (a delta snapshot blob read back
// through a serde saver). A value that is not a message list — including a
// sentinel delta stored below its snapshot cadence — yields nothing, the
// same shape as Python's `not isinstance(value, list)` guard.
func savedMessageIDs(v any) map[string]struct{} {
	switch list := v.(type) {
	case []messages.Message:
		out := make(map[string]struct{}, len(list))
		for _, m := range list {
			if m.ID != "" {
				out[m.ID] = struct{}{}
			}
		}
		return out
	case []messages.MessageUpdate:
		out := map[string]struct{}{}
		for _, el := range list {
			switch m := el.(type) {
			case messages.Message:
				if m.ID != "" {
					out[m.ID] = struct{}{}
				}
			case messages.RemoveMessage:
				if m.ID != "" {
					out[m.ID] = struct{}{}
				}
			}
		}
		return out
	case []any:
		out := map[string]struct{}{}
		for _, el := range list {
			if m, ok := el.(map[string]any); ok {
				if id, ok := m["id"].(string); ok && id != "" {
					out[id] = struct{}{}
				}
			}
		}
		return out
	}
	return map[string]struct{}{}
}

// stampChannelValue stamps a write addressed to key when its channel reducer
// is a messages reducer. Python #9772 extended stamping from DeltaChannels to
// add_messages BinaryOperatorAggregates and to graph input writes; Go's input
// map is already channel-keyed, so this single check covers both paths.
// inputIDs carries the input derivation of #9991 (nil everywhere but the
// graph-input stamping pass).
//
// #10097: a beta channels.TranscriptChannel is stamped exactly like an
// add_messages channel (Python's _channel_value_with_message_ids: add=True,
// delta_messages=False), so a message gets the id it is saved and streamed
// with before it reaches the transcript entries.
func (g *CompiledGraph) stampChannelValue(key string, v any, inputIDs func(index int) string) (any, bool) {
	proto, ok := g.channelProtos[key]
	if !ok {
		return v, false
	}
	if d, ok := channels.AsDelta(proto); ok {
		if d.IsMessagesDelta() {
			return withMessageIDsAt(v, inputIDs)
		}
		return v, false
	}
	if channels.IsMessagesBinaryOperator(proto) {
		return withMessageIDsAt(v, inputIDs)
	}
	if channels.IsTranscript(proto) {
		return withMessageIDsAt(v, inputIDs)
	}
	return v, false
}

// withMessageIDs stamps a non-empty ID onto every message in a write value
// addressed to a messages delta channel, returning the new value and whether
// anything changed. It never mutates the caller's data: a changed write is a
// copy (new slice, new Overwrite) with stamped Message values.
//
// The shapes accepted are the ones MessagesReducer accepts:
// []messages.Message and []messages.MessageUpdate (a Message element with an
// empty ID gets one; a RemoveMessage is a command whose empty ID means
// "remove all", so it is never stamped), plus a channels.Overwrite wrapping
// either. Anything else — including []messages.RemoveMessage and values that
// are not message writes at all — is returned unchanged, so it fails where it
// always has when the reducer reads it.
func withMessageIDs(v any) (any, bool) {
	return withMessageIDsAt(v, nil)
}

// withMessageIDsAt is withMessageIDs with the #9991 input resolver: index i
// of a write gets inputIDs(i) when set (the run-derived input id), else a
// random one.
func withMessageIDsAt(v any, inputIDs func(index int) string) (any, bool) {
	if inner, ok := channels.AsOverwrite(v); ok {
		stamped, changed := withMessageIDsAt(inner, inputIDs)
		if !changed {
			return v, false
		}
		return channels.NewOverwrite(stamped), true
	}
	switch list := v.(type) {
	case []messages.Message:
		changed := false
		out := make([]messages.Message, len(list))
		for i, m := range list {
			if m.ID == "" {
				m.ID = messageIDAt(inputIDs, i)
				changed = true
			}
			out[i] = m
		}
		if !changed {
			return v, false
		}
		return out, true
	case []messages.MessageUpdate:
		changed := false
		out := make([]messages.MessageUpdate, len(list))
		for i, el := range list {
			if m, ok := el.(messages.Message); ok && m.ID == "" {
				m.ID = messageIDAt(inputIDs, i)
				changed = true
				el = m
			}
			out[i] = el
		}
		if !changed {
			return v, false
		}
		return out, true
	}
	return v, false
}

// messageIDAt resolves the ID for the message at index of a stamped write:
// the run-derived input id when the write is a root run's input (#9991),
// else a freshly minted random one.
func messageIDAt(inputIDs func(index int) string, index int) string {
	if inputIDs == nil {
		return newMessageID()
	}
	return inputIDs(index)
}
