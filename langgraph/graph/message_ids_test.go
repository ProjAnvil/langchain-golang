package graph

// Tests for the messages-delta-channel ID stamping hook (#9275): every
// message written to a DeltaChannel whose reducer is the messages reducer
// gets a stable, non-empty ID before the write is applied or persisted, on
// each persist path — task writes, delta input writes (NullTaskID), UpdateState
// and the exit accumulator. A write that changes is replaced by a copy; the
// caller's messages are never mutated.

import (
	"bytes"
	"fmt"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// messagesDeltaGraph builds START -> a -> END over a "messages" key backed by
// a messages delta channel with snapshotFrequency=100, so every value lives
// only as per-task pending writes reconstructed by the ancestor walk — exactly
// the replay surface #9275 hardens. nodeFn supplies node "a"'s result.
func messagesDeltaGraph(t *testing.T, nodeFn func(runtime.Runtime, map[string]any) (any, error), opts ...CompileOption) *CompiledGraph {
	t.Helper()
	g := NewStateGraph()
	g.AddChannel("messages",
		channels.NewMessagesDeltaChannel(func() any { return []messages.Message{} }, 100))
	g.AddNode("a", nodeFn)
	g.AddEdge(types.START, "a")
	g.AddEdge("a", types.END)
	cg, err := g.Compile(opts...)
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	return cg
}

// messageIDs extracts the ordered IDs from a messages channel value, in both
// the typed form (memory-saver replay) and the JSON-decoded form (a delta
// snapshot blob read back through a serde saver).
func messageIDs(v any) []string {
	switch list := v.(type) {
	case []messages.Message:
		ids := make([]string, len(list))
		for i, m := range list {
			ids[i] = m.ID
		}
		return ids
	case []any:
		ids := make([]string, len(list))
		for i, el := range list {
			if m, ok := el.(map[string]any); ok {
				if id, ok := m["id"].(string); ok {
					ids[i] = id
				}
			}
		}
		return ids
	}
	return nil
}

// requireStableIDs reads the thread's state twice and asserts exactly one
// message whose ID is non-empty and identical across both reads (a DeltaChannel
// replays saved writes on every read, so an unstamped write would come back
// empty — or, once stamped at read time, different — on each read).
func requireStableIDs(t *testing.T, cg *CompiledGraph, threadID string) string {
	t.Helper()
	ctx := t.Context()
	snap1, err := cg.GetState(ctx, checkpoint.Config{ThreadID: threadID})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	ids1 := messageIDs(snap1.Values["messages"])
	if len(ids1) != 1 {
		t.Fatalf("messages = %v, want exactly one message", ids1)
	}
	if ids1[0] == "" {
		t.Fatal("message read back with an empty ID; want a stamped non-empty ID")
	}
	snap2, err := cg.GetState(ctx, checkpoint.Config{ThreadID: threadID})
	if err != nil {
		t.Fatalf("GetState() (2nd read) error = %v", err)
	}
	ids2 := messageIDs(snap2.Values["messages"])
	if len(ids2) != 1 || ids2[0] != ids1[0] {
		t.Fatalf("message ID unstable across reads: first %q, second %v", ids1[0], ids2)
	}
	return ids1[0]
}

// requireRemoveByID issues a RemoveMessage update targeting id and asserts the
// message is gone: the stamped ID must be the one the reducer dedups and
// tombstones by, or the targeted update errors.
func requireRemoveByID(t *testing.T, cg *CompiledGraph, threadID, id string) {
	t.Helper()
	ctx := t.Context()
	if _, err := cg.UpdateState(ctx, checkpoint.Config{ThreadID: threadID},
		map[string]any{"messages": []messages.RemoveMessage{{ID: id}}}, "a"); err != nil {
		t.Fatalf("UpdateState(RemoveMessage) error = %v", err)
	}
	snap, err := cg.GetState(ctx, checkpoint.Config{ThreadID: threadID})
	if err != nil {
		t.Fatalf("GetState() after remove error = %v", err)
	}
	if ids := messageIDs(snap.Values["messages"]); len(ids) != 0 {
		t.Fatalf("messages after RemoveMessage by stamped ID = %v, want none", ids)
	}
}

// idlessHuman builds a message with an empty ID, the Go equivalent of
// Python's HumanMessage("...", id=None). Constructors now mint auto IDs
// (#42073), so tests of explicit stamping must start without one.
func idlessHuman(content string) messages.Message {
	return messages.Message{Role: messages.RoleHuman, Content: content}
}

// TestMessagesDeltaTaskWritesGetStableIDs is the task-writes commit path: a
// node writes a message with an empty ID; the persisted per-task write must
// carry a stable ID, a targeted RemoveMessage by that ID must work, and the
// caller's message must still have its empty ID afterwards.
func TestMessagesDeltaTaskWritesGetStableIDs(t *testing.T) {
	orig := []messages.Message{idlessHuman("hi")}
	cg := messagesDeltaGraph(t,
		func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{"messages": orig}, nil
		},
		WithCheckpointer(checkpoint.NewMemorySaver()))

	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	id := requireStableIDs(t, cg, "t1")
	requireRemoveByID(t, cg, "t1", id)

	if orig[0].ID != "" {
		t.Fatalf("caller's message mutated: ID = %q, want empty", orig[0].ID)
	}
}

// TestMessagesDeltaInputWritesGetStableIDs is the delta input writes path
// (NullTaskID pending writes persisted by persistDeltaInputWrites): graph
// input with an empty-ID message must be saved with a stable ID.
func TestMessagesDeltaInputWritesGetStableIDs(t *testing.T) {
	orig := []messages.Message{idlessHuman("input")}
	input := map[string]any{"messages": orig}
	cg := messagesDeltaGraph(t,
		func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil },
		WithCheckpointer(checkpoint.NewMemorySaver()))

	if _, err := cg.InvokeWithOptions(t.Context(), input, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	id := requireStableIDs(t, cg, "t1")
	requireRemoveByID(t, cg, "t1", id)

	if orig[0].ID != "" {
		t.Fatalf("caller's input message mutated: ID = %q, want empty", orig[0].ID)
	}
}

// TestMessagesDeltaUpdateStateStampsIDs is the UpdateState path: values
// applied by UpdateState must be stamped before they are applied and
// force-snapshotted, without mutating the caller's values map.
func TestMessagesDeltaUpdateStateStampsIDs(t *testing.T) {
	cg := messagesDeltaGraph(t,
		func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil },
		WithCheckpointer(checkpoint.NewMemorySaver()))
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}

	orig := []messages.Message{idlessHuman("upd")}
	values := map[string]any{"messages": orig}
	if _, err := cg.UpdateState(t.Context(), checkpoint.Config{ThreadID: "t1"}, values, "a"); err != nil {
		t.Fatalf("UpdateState() error = %v", err)
	}
	id := requireStableIDs(t, cg, "t1")
	requireRemoveByID(t, cg, "t1", id)

	if orig[0].ID != "" {
		t.Fatalf("caller's update message mutated: ID = %q, want empty", orig[0].ID)
	}
}

// TestMessagesDeltaExitAccumulatorStampsIDs is the exit-accumulator path:
// under exit durability the task's writes reach the saver only through
// flushExit's accumulator, so the stamped IDs must survive that deferral.
func TestMessagesDeltaExitAccumulatorStampsIDs(t *testing.T) {
	orig := []messages.Message{idlessHuman("exit")}
	cg := messagesDeltaGraph(t,
		func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{"messages": orig}, nil
		},
		WithCheckpointer(checkpoint.NewMemorySaver()), WithDurability(DurabilityExit))

	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	id := requireStableIDs(t, cg, "t1")
	requireRemoveByID(t, cg, "t1", id)

	if orig[0].ID != "" {
		t.Fatalf("caller's message mutated: ID = %q, want empty", orig[0].ID)
	}
}

// TestMessagesDeltaGatingLeavesOtherChannelsAlone pins the gate: messages
// delta channels and add_messages BinaryOperator channels are stamped (#9772),
// while a DeltaChannel with another reducer keeps its values verbatim.
func TestMessagesDeltaGatingLeavesOtherChannelsAlone(t *testing.T) {
	g := NewStateGraph()
	g.AddReducer("plain", channels.MessagesReducer)
	g.AddChannel("log", channels.NewDeltaChannel(
		func(existing any, updates []any) (any, error) {
			base, _ := existing.([]string)
			out := append([]string{}, base...)
			for _, u := range updates {
				out = append(out, u.(string))
			}
			return out, nil
		}, func() any { return []string{} }, 100))
	origPlain := []messages.Message{idlessHuman("plain")}
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"plain": origPlain, "log": "tok"}, nil
	})
	g.AddEdge(types.START, "a")
	g.AddEdge("a", types.END)
	cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{}, Options{ThreadID: "t1"}); err != nil {
		t.Fatalf("Invoke() error = %v", err)
	}
	snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: "t1"})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	if plain, ok := snap.Values["plain"].([]messages.Message); !ok || len(plain) != 1 || plain[0].ID == "" {
		t.Fatalf("plain add_messages channel value = %#v, want a stamped message ID", snap.Values["plain"])
	}
	if logv, ok := snap.Values["log"].([]string); !ok || len(logv) != 1 || logv[0] != "tok" {
		t.Fatalf("non-messages delta channel value = %#v, want [tok] verbatim", snap.Values["log"])
	}
	if origPlain[0].ID != "" {
		t.Fatalf("caller's plain-channel message mutated: ID = %q, want empty", origPlain[0].ID)
	}
}

// TestWithMessageIDsShapes covers the write shapes withMessageIDs accepts:
// message slices (only empty IDs stamped, existing IDs kept), MessageUpdate
// slices (RemoveMessage sentinels untouched), Overwrite-wrapped message lists,
// and values that are not message writes at all (left as-is). The caller's
// slices are never mutated.
func TestWithMessageIDsShapes(t *testing.T) {
	// []messages.Message with a mix of empty and existing IDs.
	orig := []messages.Message{idlessHuman("a"), {Role: messages.RoleHuman, Content: "b", ID: "kept"}}
	got, changed := withMessageIDs(orig)
	if !changed {
		t.Fatal("withMessageIDs([]messages.Message) reported no change")
	}
	stamped, ok := got.([]messages.Message)
	if !ok || len(stamped) != 2 {
		t.Fatalf("stamped value = %#v, want []messages.Message of len 2", got)
	}
	if stamped[0].ID == "" || stamped[0].Content != "a" {
		t.Fatalf("first message = %#v, want a stamped copy with content kept", stamped[0])
	}
	if stamped[1].ID != "kept" {
		t.Fatalf("existing ID not preserved: %#v", stamped[1])
	}
	if orig[0].ID != "" {
		t.Fatalf("caller's slice mutated: orig[0].ID = %q, want empty", orig[0].ID)
	}

	// No empty IDs: value reported unchanged.
	same := []messages.Message{{Role: messages.RoleHuman, Content: "x", ID: "id1"}}
	if got, changed = withMessageIDs(same); changed || !reflect.DeepEqual(got, same) {
		t.Fatalf("withMessageIDs(all-IDed) = (%#v, %v), want the same slice unchanged", got, changed)
	}

	// []messages.MessageUpdate: Message elements stamped, RemoveMessage left.
	origUpdates := []messages.MessageUpdate{
		idlessHuman("u"),
		messages.RemoveMessage{ID: ""},
		messages.RemoveMessage{ID: "rm"},
	}
	got, changed = withMessageIDs(origUpdates)
	if !changed {
		t.Fatal("withMessageIDs([]messages.MessageUpdate) reported no change")
	}
	updates, ok := got.([]messages.MessageUpdate)
	if !ok || len(updates) != 3 {
		t.Fatalf("stamped value = %#v, want []messages.MessageUpdate of len 3", got)
	}
	if m, ok := updates[0].(messages.Message); !ok || m.ID == "" {
		t.Fatalf("Message element = %#v, want a stamped copy", updates[0])
	}
	if rm, ok := updates[1].(messages.RemoveMessage); !ok || rm.ID != "" {
		t.Fatalf("remove-all sentinel = %#v, want its empty ID untouched", updates[1])
	}
	if rm, ok := updates[2].(messages.RemoveMessage); !ok || rm.ID != "rm" {
		t.Fatalf("RemoveMessage = %#v, want its ID untouched", updates[2])
	}
	if m := origUpdates[0].(messages.Message); m.ID != "" {
		t.Fatalf("caller's update slice mutated: ID = %q, want empty", m.ID)
	}

	// []messages.RemoveMessage: commands, never stamped.
	rems := []messages.RemoveMessage{{ID: ""}}
	if got, changed = withMessageIDs(rems); changed || !reflect.DeepEqual(got, rems) {
		t.Fatalf("withMessageIDs([]messages.RemoveMessage) = (%#v, %v), want unchanged", got, changed)
	}

	// Overwrite wrapping a message list: stamped inside, rewrapped as a copy.
	origOw := []messages.Message{idlessHuman("ow")}
	ow := channels.NewOverwrite(origOw)
	got, changed = withMessageIDs(ow)
	if !changed {
		t.Fatal("withMessageIDs(Overwrite) reported no change")
	}
	inner, ok := channels.AsOverwrite(got)
	if !ok {
		t.Fatalf("stamped Overwrite = %#v, want an Overwrite", got)
	}
	if m, ok := inner.([]messages.Message); !ok || len(m) != 1 || m[0].ID == "" {
		t.Fatalf("Overwrite inner = %#v, want a stamped message list", inner)
	}
	if origOw[0].ID != "" {
		t.Fatalf("caller's Overwrite list mutated: ID = %q, want empty", origOw[0].ID)
	}
	if owInner, ok := channels.AsOverwrite(ow); ok {
		if m, ok := owInner.([]messages.Message); ok && m[0].ID != "" {
			t.Fatal("original Overwrite value mutated")
		}
	}

	// A non-message write: left as-is.
	if got, changed = withMessageIDs("tok"); changed || got != any("tok") {
		t.Fatalf("withMessageIDs(string) = (%#v, %v), want unchanged", got, changed)
	}
	if got, changed = withMessageIDs(nil); changed || got != nil {
		t.Fatalf("withMessageIDs(nil) = (%#v, %v), want unchanged", got, changed)
	}
}

// TestEnsureMessageIDsReplacesChangedWritesOnly pins the map-level contract:
// entries for non-gated keys are shared (same underlying values), a changed
// entry is replaced in a NEW map, and an update map with nothing to stamp is
// returned as-is.
func TestEnsureMessageIDsReplacesChangedWritesOnly(t *testing.T) {
	g := NewStateGraph()
	g.AddChannel("messages",
		channels.NewMessagesDeltaChannel(func() any { return []messages.Message{} }, 100))
	g.AddChannel("other", channels.NewLastValue())
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g.AddEdge(types.START, "a")
	g.AddEdge("a", types.END)
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	origMsgs := []messages.Message{idlessHuman("m")}
	origPlain := []messages.Message{idlessHuman("p")}
	update := map[string]any{"messages": origMsgs, "other": origPlain}
	out := cg.ensureMessageIDs(update)
	if out == nil {
		t.Fatal("ensureMessageIDs returned nil")
	}
	if _, ok := out["messages"].([]messages.Message); !ok {
		t.Fatalf("out[messages] = %#v, want a stamped message slice", out["messages"])
	}
	if plain, ok := out["other"].([]messages.Message); !ok || !reflect.DeepEqual(plain, origPlain) || &plain[0] != &origPlain[0] {
		t.Fatalf("out[other] = %#v, want the caller's value shared for non-gated keys", out["other"])
	}
	if update["messages"].([]messages.Message)[0].ID != "" {
		t.Fatal("caller's update map mutated")
	}

	same := map[string]any{"other": origPlain}
	if out = cg.ensureMessageIDs(same); out == nil || !reflect.DeepEqual(out, same) {
		t.Fatalf("ensureMessageIDs(no gated keys) = %#v, want the same map", out)
	}
}

// Python #9772: an input message written to an add_messages channel must be
// stamped before it is saved, so a later RemoveMessage can target it and a
// replay cannot mint a different ID. Go's input map is channel-keyed, so the
// same ensureMessageIDs pass covers it.
func TestInputMessageIDStableOnAddMessagesChannel(t *testing.T) {
	g := NewStateGraph()
	g.AddReducer("messages", channels.MessagesReducer)
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g.AddEdge(types.START, "a")
	g.AddEdge("a", types.END)
	cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}

	original := idlessHuman("input")
	if _, err := cg.InvokeWithOptions(t.Context(),
		map[string]any{"messages": []messages.Message{original}},
		Options{ThreadID: "input-ids"}); err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}
	if original.ID != "" {
		t.Fatalf("caller's input message mutated: ID = %q", original.ID)
	}
	snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: "input-ids"})
	if err != nil {
		t.Fatalf("GetState() error = %v", err)
	}
	stored, ok := snap.Values["messages"].([]messages.Message)
	if !ok || len(stored) != 1 || stored[0].ID == "" {
		t.Fatalf("stored messages = %#v, want one message with a stamped ID", snap.Values["messages"])
	}
	requireRemoveByID(t, cg, "input-ids", stored[0].ID)
}

// --- #9991: id-less input message ids derive from the run id ---------------

// deriveRunID is the run id the derivation tests use — Python's RUN_ID
// (test_delta_channel_id_stability.py, 733613272).
var deriveRunID = uuid.MustParse("0190c5d2-7f3a-7c11-8a5e-2b9d4e6f1a03")

// deriveInputID is the expected derived id for (deriveRunID, key, index).
func deriveInputID(key string, index int) string {
	return uuid.NewSHA1(deriveRunID, []byte(fmt.Sprintf("input:%s:%d", key, index))).String()
}

// deriveMessagesGraph builds START -> a -> END over a "messages" key backed
// by either a MessagesReducer (Python's add_messages) or a messages delta
// channel (Python's DeltaChannel(_messages_delta_reducer)).
func deriveMessagesGraph(t *testing.T, delta bool) *CompiledGraph {
	t.Helper()
	g := NewStateGraph()
	if delta {
		g.AddChannel("messages",
			channels.NewMessagesDeltaChannel(func() any { return []messages.Message{} }, 100))
	} else {
		g.AddReducer("messages", channels.MessagesReducer)
	}
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g.AddEdge(types.START, "a")
	g.AddEdge("a", types.END)
	cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("Compile() error = %v", err)
	}
	return cg
}

// TestInputMessageIDPublishedForm pins the exported form of InputMessageID:
// uuid5(run_id, "input:{key}:{index}") is a FIXED contract servers store and
// look up (Python's test_input_message_id_keeps_its_published_form; the
// expected value is Python's, so the two runtimes agree byte-for-byte).
func TestInputMessageIDPublishedForm(t *testing.T) {
	const expected = "0c7842db-233a-5f61-ba71-2129f8461750"
	got, err := InputMessageID(deriveRunID.String(), "messages", 0)
	if err != nil {
		t.Fatalf("InputMessageID(uuid) error = %v", err)
	}
	if got != expected {
		t.Fatalf("InputMessageID(runID, messages, 0) = %q, want %q", got, expected)
	}
	// Same derivation for each (key, index): Python's
	// test_an_input_message_gets_an_id_from_the_run_id matrix.
	if id := deriveInputID("messages", 2); id != "16921451-385a-539e-be46-d4011a7bfa25" {
		t.Fatalf("deriveInputID(messages, 2) = %q, want Python's uuid5 output", id)
	}
	// A non-UUID run id is an error (Python raises ValueError).
	if _, err := InputMessageID("not-a-uuid", "messages", 0); err == nil {
		t.Fatal("InputMessageID(non-UUID) error = nil, want an error")
	}
}

// TestAnInputMessageGetsAnIDFromTheRunID is the end-to-end derivation: a
// root run's input message with no id (or an empty one) gets
// InputMessageID(runID, channel, index) on both messages-channel kinds, and
// the derived id is what the thread saves (Python's
// test_an_input_message_gets_an_id_from_the_run_id +
// test_an_async_run_gets_input_ids_from_the_run_id).
func TestAnInputMessageGetsAnIDFromTheRunID(t *testing.T) {
	for _, tc := range []struct {
		name  string
		delta bool
	}{
		{"add_messages", false},
		{"messages delta", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cg := deriveMessagesGraph(t, tc.delta)
			thread := "derive-" + tc.name
			res, err := cg.InvokeWithOptions(t.Context(),
				map[string]any{"messages": []messages.Message{idlessHuman("hello")}},
				Options{ThreadID: thread, RunID: deriveRunID.String()})
			if err != nil {
				t.Fatalf("InvokeWithOptions() error = %v", err)
			}
			if ids := messageIDs(res.Values["messages"]); len(ids) != 1 || ids[0] != deriveInputID("messages", 0) {
				t.Fatalf("run output messages = %v, want the derived id %q", ids, deriveInputID("messages", 0))
			}
			snap, err := cg.GetState(t.Context(), checkpoint.Config{ThreadID: thread})
			if err != nil {
				t.Fatalf("GetState() error = %v", err)
			}
			if ids := messageIDs(snap.Values["messages"]); len(ids) != 1 || ids[0] != deriveInputID("messages", 0) {
				t.Fatalf("saved messages = %v, want the derived id %q", ids, deriveInputID("messages", 0))
			}
		})
	}
}

// TestInputMessagesGetIDsByTheirIndex pins the per-index derivation and the
// kept-id rule (Python's test_input_messages_get_ids_by_their_index): index
// i derives from (runID, channel, i); a non-empty id is kept; an empty-string
// id is replaced like a missing one.
func TestInputMessagesGetIDsByTheirIndex(t *testing.T) {
	cg := deriveMessagesGraph(t, false)
	res, err := cg.InvokeWithOptions(t.Context(),
		map[string]any{"messages": []messages.Message{
			idlessHuman("a"),
			{Role: messages.RoleHuman, Content: "b", ID: "kept"},
			{Role: messages.RoleHuman, Content: "c"}, // empty id, stamped below
			idlessHuman("d"),
			idlessHuman("e"),
		}},
		Options{ThreadID: "derive-index", RunID: deriveRunID.String()})
	if err != nil {
		t.Fatalf("InvokeWithOptions() error = %v", err)
	}
	got := messageIDs(res.Values["messages"])
	if len(got) != 5 {
		t.Fatalf("messages = %v, want 5", got)
	}
	want := []string{
		deriveInputID("messages", 0),
		"kept",
		deriveInputID("messages", 2),
		deriveInputID("messages", 3),
		deriveInputID("messages", 4),
	}
	if !slices.Equal(got, want) {
		t.Fatalf("message ids = %v, want %v", got, want)
	}
}

// TestInputWithoutRunIDGetsRandomIDs pins the fallbacks (Python's
// test_an_input_without_a_run_id_gets_random_ids): without a run id, or with
// one that is not a UUID, ids stay random — never derived.
func TestInputWithoutRunIDGetsRandomIDs(t *testing.T) {
	for _, tc := range []struct {
		name  string
		runID string
	}{
		{"no run id", ""},
		{"a run id that is not a UUID", "not-a-uuid"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cg := deriveMessagesGraph(t, false)
			res, err := cg.InvokeWithOptions(t.Context(),
				map[string]any{"messages": []messages.Message{idlessHuman("hello"), idlessHuman("world")}},
				Options{ThreadID: "derive-fallback-" + tc.name, RunID: tc.runID})
			if err != nil {
				t.Fatalf("InvokeWithOptions() error = %v", err)
			}
			got := messageIDs(res.Values["messages"])
			if len(got) != 2 {
				t.Fatalf("messages = %v, want 2", got)
			}
			for i, id := range got {
				if id == deriveInputID("messages", i) {
					t.Fatalf("message %d id = %q, want a random id (never derived)", i, id)
				}
				if id == got[1-i] {
					t.Fatalf("message ids collide: %v", got)
				}
			}
		})
	}
}

// TestRunReusingAnEarlierRunIDKeepsThatRunsMessages pins the clash fallback
// (Python's test_a_run_that_reuses_an_earlier_run_id_keeps_that_runs_messages):
// a second turn whose run id derives an id ALREADY on the thread gets a
// random id instead (with a warning), so the earlier run's message is not
// replaced. Python's trace-run-id sibling test (turns reusing the config's
// top-level run_id) has no Go axis — Options.RunID IS the configurable run
// id; this test covers the reuse mechanics for both.
func TestRunReusingAnEarlierRunIDKeepsThatRunsMessages(t *testing.T) {
	var logBuf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	cg := deriveMessagesGraph(t, false)
	deriving := Options{ThreadID: "derive-reuse", RunID: deriveRunID.String()}
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{"messages": []messages.Message{idlessHuman("first")}}, deriving); err != nil {
		t.Fatalf("first InvokeWithOptions() error = %v", err)
	}
	// An intervening turn with a different run id writes "second" between the
	// first turn's message and the reuse.
	other := Options{ThreadID: "derive-reuse", RunID: uuid.New().String()}
	if _, err := cg.InvokeWithOptions(t.Context(), map[string]any{"messages": []messages.Message{idlessHuman("second")}}, other); err != nil {
		t.Fatalf("second InvokeWithOptions() error = %v", err)
	}
	res, err := cg.InvokeWithOptions(t.Context(), map[string]any{"messages": []messages.Message{idlessHuman("third")}}, deriving)
	if err != nil {
		t.Fatalf("third InvokeWithOptions() error = %v", err)
	}

	msgs, ok := res.Values["messages"].([]messages.Message)
	if !ok || len(msgs) != 3 {
		t.Fatalf("messages = %#v, want [first second third]", res.Values["messages"])
	}
	for i, want := range []string{"first", "second", "third"} {
		if msgs[i].Content != want {
			t.Fatalf("message %d = %q, want %q — a reused run id must not replace an earlier run's message", i, msgs[i].Content, want)
		}
	}
	if msgs[0].ID != deriveInputID("messages", 0) {
		t.Errorf("first message id = %q, want the derived id kept", msgs[0].ID)
	}
	if msgs[2].ID == deriveInputID("messages", 0) {
		t.Errorf("third message id = the derived id %q, want a random id (already on the thread)", msgs[2].ID)
	}
	if !strings.Contains(logBuf.String(), "reuses an earlier run's id") {
		t.Errorf("log = %q, want the reuse warning", logBuf.String())
	}
}

// TestAGraphANodeInvokesDoesNotGetTheCallersInputIDs pins the root-run gate
// (Python's test_a_graph_a_node_invokes_does_not_get_the_callers_input_ids):
// only the ROOT run derives. A graph a node invokes — through the AddSubgraph
// wrapper (the caller's run id is not propagated) or on its own thread with
// no run id — keeps random ids, so it never collides with the caller's
// derived ones.
// TestAGraphANodeInvokesDoesNotGetTheCallersInputIDs pins the root-run gate
// (Python's test_a_graph_a_node_invokes_does_not_get_the_callers_input_ids):
// only the ROOT run derives. A graph a node invokes — with the enclosing
// run's context (Python's contextvar propagation, the "as a subgraph" shape)
// or on its own thread — never derives, so its input keeps random ids and
// cannot collide with the caller's derived ones. The AddSubgraph wrapper
// covers the same gate structurally: it never propagates Options.RunID.
func TestAGraphANodeInvokesDoesNotGetTheCallersInputIDs(t *testing.T) {
	for _, tc := range []struct {
		name      string
		ownThread bool // child invoked on its own checkpointed thread
	}{
		{"as a subgraph", false},
		{"on its own thread", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			child := NewStateGraph()
			child.AddReducer("messages", channels.MessagesReducer)
			child.AddNode("reply", func(_ runtime.Runtime, _ map[string]any) (any, error) {
				return map[string]any{"messages": []messages.Message{{Role: messages.RoleAI, Content: "reply"}}}, nil
			})
			child.AddEdge(types.START, "reply")
			child.AddEdge("reply", types.END)
			compiledChild, err := child.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
			if err != nil {
				t.Fatalf("child Compile() error = %v", err)
			}
			childIDs := make(chan string, 1)

			g := NewStateGraph()
			g.AddReducer("messages", channels.MessagesReducer)
			g.AddNode("call_child", func(rt runtime.Runtime, _ map[string]any) (any, error) {
				// Fresh input "task", the enclosing run's context — Python's
				// `child.invoke({"messages": "task"}, child_config)`; the
				// own-thread variant passes an explicit ThreadID instead of
				// inheriting the caller's.
				opts := Options{}
				if tc.ownThread {
					opts.ThreadID = "child-thread"
				}
				res, err := compiledChild.InvokeWithOptions(rt,
					map[string]any{"messages": []messages.Message{idlessHuman("task")}}, opts)
				if err != nil {
					return nil, err
				}
				childIDs <- messageIDs(res.Values["messages"])[0]
				return nil, nil
			})
			g.AddEdge(types.START, "call_child")
			g.AddEdge("call_child", types.END)
			cg, err := g.Compile(WithCheckpointer(checkpoint.NewMemorySaver()))
			if err != nil {
				t.Fatalf("Compile() error = %v", err)
			}

			res, err := cg.InvokeWithOptions(t.Context(),
				map[string]any{"messages": []messages.Message{idlessHuman("hello")}},
				Options{ThreadID: "derive-parent", RunID: deriveRunID.String()})
			if err != nil {
				t.Fatalf("InvokeWithOptions() error = %v", err)
			}
			parentIDs := messageIDs(res.Values["messages"])
			if len(parentIDs) == 0 || parentIDs[0] != deriveInputID("messages", 0) {
				t.Fatalf("parent input message id = %v, want the derived id %q", parentIDs, deriveInputID("messages", 0))
			}
			got := <-childIDs
			if got == deriveInputID("messages", 0) {
				t.Fatalf("child input message id = %q, want a random id — a graph a node invokes must not derive from the caller's run id", got)
			}
		})
	}
}

// TestSavedMessageIDs pins every branch of the saved-id veto collector
// (Python _saved_message_ids): message lists, delta update lists, JSON-decoded
// map lists, and non-list values.
func TestSavedMessageIDs(t *testing.T) {
	ai := messages.Message{Role: messages.RoleAI, Content: "hi", ID: "ai-1"}
	human := messages.Message{Role: messages.RoleHuman, Content: "yo", ID: "human-1"}
	idless := messages.Message{Role: messages.RoleHuman, Content: "no-id"}

	msgs := savedMessageIDs([]messages.Message{ai, human, idless})
	if len(msgs) != 2 {
		t.Errorf("message list ids = %v, want ai-1+human-1 only", msgs)
	}
	if _, ok := msgs["ai-1"]; !ok {
		t.Errorf("message list ids missing ai-1: %v", msgs)
	}

	remove := messages.RemoveMessage{ID: "rm-1"}
	updates := savedMessageIDs([]messages.MessageUpdate{ai, remove, idless})
	if len(updates) != 2 {
		t.Errorf("update list ids = %v, want ai-1+rm-1 only", updates)
	}
	if _, ok := updates["rm-1"]; !ok {
		t.Errorf("update list ids missing rm-1: %v", updates)
	}

	decoded := savedMessageIDs([]any{
		map[string]any{"id": "map-1"},
		map[string]any{"id": ""},
		map[string]any{"other": true},
		"not-a-map",
	})
	if len(decoded) != 1 {
		t.Errorf("decoded map ids = %v, want map-1 only", decoded)
	}
	if _, ok := decoded["map-1"]; !ok {
		t.Errorf("decoded map ids missing map-1: %v", decoded)
	}

	if got := savedMessageIDs("a string is not a message list"); len(got) != 0 {
		t.Errorf("non-list value ids = %v, want empty", got)
	}
	if got := savedMessageIDs(42); len(got) != 0 {
		t.Errorf("int value ids = %v, want empty", got)
	}
}
