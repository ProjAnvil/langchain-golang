package graph

// Port of Python's tests/test_pregel_transcript.py (PRs #10097, #10106,
// #10115, #10109): real StateGraph runs over the in-memory saver in every
// durability mode, compared at every checkpoint of get_state_history with
// the same graph on the plain messages reducer.
//
// Adaptations from the Python fixtures:
//   - Python's update_state(config, None, "__copy__") copies a checkpoint
//     without re-resolving Next; Go has no __copy__ node, so the copied-
//     checkpoint tests use UpdateState with nil values (no writes — the
//     transcript pointer carries forward identically; Next re-resolves from
//     the attributed node, which the assertions do not compare).
//   - Python's run_id rides the invoke config's metadata; Go stamps
//     Options.RunID onto the checkpoint metadata (saveCheckpoint), which is
//     what DeleteForRuns selects on.
//   - Python has separate sync and async graph APIs; Go has one API whose
//     DurabilityAsync mode runs the puts on the background sink worker, so
//     the async variants of the Python tests fold into the durability
//     matrix.
//   - Python's "graphs run with a checkpoint package without transcripts"
//     subprocess test is N/A: Go is a single module, and the import-fallback
//     stand-ins Python needs for the langgraph-checkpoint version floor have
//     no Go counterpart.

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// --- harness ---

// msgH is a human message whose content is its id (the fixtures' h()).
func msgH(id string) messages.Message {
	return messages.Message{Role: messages.RoleHuman, Content: id, ID: id}
}

// msgHText is a human message with an explicit id and content.
func msgHText(id, text string) messages.Message {
	return messages.Message{Role: messages.RoleHuman, Content: text, ID: id}
}

// msgAI is an AI message with an explicit id and content.
func msgAI(id, text string) messages.Message {
	return messages.Message{Role: messages.RoleAI, Content: text, ID: id}
}

// msgIDs extracts the ids of a state's messages value.
func msgIDs(t *testing.T, v any) []string {
	t.Helper()
	list, ok := v.([]messages.Message)
	if !ok {
		t.Fatalf("messages value is %T, want []messages.Message", v)
	}
	out := make([]string, 0, len(list))
	for _, m := range list {
		out = append(out, m.ID)
	}
	return out
}

func msgContents(t *testing.T, v any) []string {
	t.Helper()
	list, ok := v.([]messages.Message)
	if !ok {
		t.Fatalf("messages value is %T, want []messages.Message", v)
	}
	out := make([]string, 0, len(list))
	for _, m := range list {
		out = append(out, m.Content)
	}
	return out
}

// recEntry is one (transcript id, seq) entry recorded at put time.
type recEntry struct {
	transcriptID string
	seq          int
}

// recordingSaver records the transcript entries of every put — the port of
// the fixtures' RecordingSaver (an InMemorySaver with a puts ledger).
type recordingSaver struct {
	*checkpoint.MemorySaver

	mu   sync.Mutex
	puts [][]recEntry
}

func newRecordingSaver() *recordingSaver {
	return &recordingSaver{MemorySaver: checkpoint.NewMemorySaver()}
}

func (s *recordingSaver) Put(ctx context.Context, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, newVersions map[string]int64) (checkpoint.Config, error) {
	var entries []recEntry
	for _, v := range cp.ChannelValues {
		if w, ok := checkpoint.AsTranscriptWrite(v); ok {
			for _, e := range w.Entries {
				entries = append(entries, recEntry{w.TranscriptID, e.Seq})
			}
		}
	}
	s.mu.Lock()
	s.puts = append(s.puts, entries)
	s.mu.Unlock()
	return s.MemorySaver.Put(ctx, cfg, cp, md, newVersions)
}

func (s *recordingSaver) ledger() []recEntry {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []recEntry
	for _, put := range s.puts {
		out = append(out, put...)
	}
	return out
}

func (s *recordingSaver) transcriptIDs() map[string]bool {
	out := map[string]bool{}
	for _, e := range s.ledger() {
		out[e.transcriptID] = true
	}
	return out
}

// latestRef reads the latest checkpoint's transcript pointer.
func (s *recordingSaver) latestRef(t *testing.T, cfg checkpoint.Config) checkpoint.TranscriptRef {
	t.Helper()
	tup, err := s.GetTuple(context.Background(), cfg)
	if err != nil || tup == nil {
		t.Fatalf("latestRef: tup=%v err=%v", tup, err)
	}
	r, ok := checkpoint.AsTranscriptRef(tup.Checkpoint.ChannelValues["messages"])
	if !ok {
		t.Fatalf("latest checkpoint stores %#v, want a transcript pointer", tup.Checkpoint.ChannelValues["messages"])
	}
	return r
}

// schemaKind picks the messages channel registration (transcript vs plain
// reducer) — the fixtures' State/PlainState pair, plus the DeltaState shape
// of the #10221 switch tests.
type schemaKind int

const (
	schemaTranscript schemaKind = iota
	schemaPlain
	// schemaDelta registers messages as a DeltaChannel (Python's DeltaState
	// with _messages_delta_reducer). The high snapshot frequency keeps writes
	// as deltas, exercising the ancestor walk on switch.
	schemaDelta
)

func (k schemaKind) apply(g *StateGraph) {
	switch k {
	case schemaTranscript:
		g.AddChannel("messages", channels.NewTranscriptChannel())
	case schemaDelta:
		g.AddChannel("messages", channels.NewDeltaChannel(
			channels.BatchFromReducer(channels.MessagesReducer),
			func() any { return []messages.Message{} }, 10))
	default:
		g.AddReducer("messages", channels.Reducer(channels.MessagesReducer))
	}
}

type graphBuilder func(g *StateGraph)

// build compiles the builder with the schema and saver.
func buildTranscriptGraph(t *testing.T, b graphBuilder, schema schemaKind, saver checkpoint.Saver, opts ...CompileOption) *CompiledGraph {
	t.Helper()
	g := NewStateGraph()
	schema.apply(g)
	b(g)
	all := append([]CompileOption{WithCheckpointer(saver)}, opts...)
	cg, err := g.Compile(all...)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	return cg
}

// histRow is one (messages, next) row of a state history (Python's history()).
type histRow struct {
	msgs any
	next []string
}

func transcriptHistory(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) []histRow {
	t.Helper()
	snaps, err := g.GetStateHistory(context.Background(), cfg, checkpoint.ListOptions{})
	if err != nil {
		t.Fatalf("GetStateHistory: %v", err)
	}
	out := make([]histRow, 0, len(snaps))
	for _, s := range snaps {
		out = append(out, histRow{msgs: s.Values["messages"], next: s.Next})
	}
	return out
}

// scenario drives one compiled graph through a fixed sequence of calls.
type transcriptScenario func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config)

// assertTranscriptMatchesPlain runs the scenario against the transcript graph
// and the plain-reducer graph and compares every checkpoint of their state
// histories (Python's assert_matches_add_messages).
func assertTranscriptMatchesPlain(t *testing.T, b graphBuilder, sc transcriptScenario, opts ...CompileOption) *recordingSaver {
	t.Helper()
	saver := newRecordingSaver()
	cfg := checkpoint.Config{ThreadID: "t"}
	g := buildTranscriptGraph(t, b, schemaTranscript, saver, opts...)
	plain := buildTranscriptGraph(t, b, schemaPlain, checkpoint.NewMemorySaver(), opts...)
	sc(t, g, cfg)
	sc(t, plain, cfg)
	got, want := transcriptHistory(t, g, cfg), transcriptHistory(t, plain, cfg)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("history mismatch:\n got %#v\nwant %#v", got, want)
	}
	return saver
}

// assertEachEntrySentOnce ports assert_each_entry_sent_once: no entry is
// written twice across a run's puts.
func assertEachEntrySentOnce(t *testing.T, saver *recordingSaver) {
	t.Helper()
	sent := saver.ledger()
	seen := map[recEntry]bool{}
	for _, e := range sent {
		if seen[e] {
			t.Fatalf("entry %+v sent twice: %v", e, sent)
		}
		seen[e] = true
	}
}

func invokeTranscript(t *testing.T, g *CompiledGraph, input map[string]any, opts Options) map[string]any {
	t.Helper()
	res, err := g.InvokeWithOptions(context.Background(), input, opts)
	if err != nil {
		t.Fatalf("InvokeWithOptions(%+v): %v", opts, err)
	}
	return res.Values
}

// twoReplies ports two_replies: first -> second, each appending one reply
// with a deterministic id.
func twoReplies(g *StateGraph) {
	var mu sync.Mutex
	i := -1
	next := func() int {
		mu.Lock()
		defer mu.Unlock()
		i++
		return i
	}
	reply := func(_ runtime.Runtime, _ map[string]any) (any, error) {
		k := next()
		return map[string]any{"messages": []messages.Message{msgAI(fmt.Sprintf("ai-%d", k), fmt.Sprintf("reply %d", k))}}, nil
	}
	g.AddNode("first", reply)
	g.AddNode("second", reply)
	g.AddEdge(types.START, "first")
	g.AddEdge("first", "second")
	g.AddEdge("second", types.END)
}

// twoEdits ports two_edits: two nodes rewriting the same message id.
func twoEdits(g *StateGraph) {
	g.AddNode("edit_once", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"messages": []messages.Message{msgHText("h", "edited once")}}, nil
	})
	g.AddNode("edit_twice", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"messages": []messages.Message{msgHText("h", "edited twice")}}, nil
	})
	g.AddEdge(types.START, "edit_once")
	g.AddEdge("edit_once", "edit_twice")
	g.AddEdge("edit_twice", types.END)
}

// askAfterReply ports ask_after_reply: reply, then a node that interrupts
// and writes the resume value as a message.
func askAfterReply(g *StateGraph) {
	g.AddNode("reply", func(_ runtime.Runtime, _ map[string]any) (any, error) {
		return map[string]any{"messages": []messages.Message{msgAI("ai-0", "reply")}}, nil
	})
	g.AddNode("ask", func(rt runtime.Runtime, _ map[string]any) (any, error) {
		answer, _ := Interrupt(rt, "approve?").(string)
		return map[string]any{"messages": []messages.Message{msgHText("answer", answer)}}, nil
	})
	g.AddEdge(types.START, "reply")
	g.AddEdge("reply", "ask")
	g.AddEdge("ask", types.END)
}

var allDurabilities = []Durability{DurabilitySync, DurabilityAsync, DurabilityExit}

// entriesPerPut ports ENTRIES_PER_PUT: how many entries each non-empty put
// carries per durability mode (two runs of the two-reply graph, one message
// per step).
var entriesPerPut = map[Durability][]int{
	DurabilitySync:  {1, 1, 1, 1, 1, 1},
	DurabilityAsync: {1, 1, 1, 1, 1, 1},
	DurabilityExit:  {3, 3},
}

// --- #10097: runs, reloads, durability modes ---

// TestTranscriptGraphRunsOnOneThreadAppendToOneTranscript ports
// test_runs_on_one_thread_append_to_one_transcript (and its async variant:
// Go folds ainvoke into DurabilityAsync).
func TestTranscriptGraphRunsOnOneThreadAppendToOneTranscript(t *testing.T) {
	for _, d := range allDurabilities {
		t.Run(string(d), func(t *testing.T) {
			saver := newRecordingSaver()
			g := buildTranscriptGraph(t, twoReplies, schemaTranscript, saver)
			cfg := checkpoint.Config{ThreadID: "t"}

			invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-0")}}, Options{ThreadID: "t", Durability: d})
			out := invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-1")}}, Options{ThreadID: "t", Durability: d})

			if want := []string{"h-0", "ai-0", "ai-1", "h-1", "ai-2", "ai-3"}; !slices.Equal(msgIDs(t, out["messages"]), want) {
				t.Fatalf("out ids = %v, want %v", msgIDs(t, out["messages"]), want)
			}
			if got := invokeTranscript(t, g, nil, Options{ThreadID: "t"}); !reflect.DeepEqual(got, out) {
				t.Fatalf("reload values = %#v, want %#v", got, out)
			}
			tid := saver.latestRef(t, cfg).TranscriptID
			want := make([]recEntry, 0, 6)
			for seq := 1; seq <= 6; seq++ {
				want = append(want, recEntry{tid, seq})
			}
			if got := saver.ledger(); !reflect.DeepEqual(got, want) {
				t.Fatalf("sent = %v, want %v", got, want)
			}
			var sizes []int
			saver.mu.Lock()
			for _, put := range saver.puts {
				if len(put) > 0 {
					sizes = append(sizes, len(put))
				}
			}
			saver.mu.Unlock()
			if !slices.Equal(sizes, entriesPerPut[d]) {
				t.Fatalf("put sizes = %v, want %v", sizes, entriesPerPut[d])
			}
		})
	}
}

// TestTranscriptGraphRemovesAndEditsForkAndHistoryReadsEveryCheckpoint ports
// test_removes_and_edits_fork_and_history_still_reads_every_checkpoint.
func TestTranscriptGraphRemovesAndEditsForkAndHistoryReadsEveryCheckpoint(t *testing.T) {
	for _, d := range allDurabilities {
		t.Run(string(d), func(t *testing.T) {
			sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
				for _, upd := range []any{
					[]messages.Message{msgH("h")},
					[]messages.RemoveMessage{{ID: "ai-0"}},
					[]messages.Message{msgHText("h", "hi, edited")},
				} {
					invokeTranscript(t, g, map[string]any{"messages": upd}, Options{ThreadID: cfg.ThreadID, Durability: d})
				}
			}
			saver := assertTranscriptMatchesPlain(t, twoReplies, sc)
			assertEachEntrySentOnce(t, saver)
			if got := len(saver.transcriptIDs()); got != 3 {
				t.Fatalf("transcript ids = %d, want 3 (the remove and the edit each fork)", got)
			}
		})
	}
}

// TestTranscriptGraphEditsInOneRunForkOffTheLastPut ports
// test_edits_in_one_run_fork_off_the_last_put.
func TestTranscriptGraphEditsInOneRunForkOffTheLastPut(t *testing.T) {
	transcriptsAfterTwoEdits := map[Durability]int{
		DurabilitySync: 3, DurabilityAsync: 3, DurabilityExit: 1,
	}
	for _, d := range allDurabilities {
		t.Run(string(d), func(t *testing.T) {
			sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
				invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h")}}, Options{ThreadID: cfg.ThreadID, Durability: d})
			}
			saver := assertTranscriptMatchesPlain(t, twoEdits, sc)
			assertEachEntrySentOnce(t, saver)
			if got := len(saver.transcriptIDs()); got != transcriptsAfterTwoEdits[d] {
				t.Fatalf("transcript ids = %d, want %d", got, transcriptsAfterTwoEdits[d])
			}
		})
	}
}

// TestTranscriptGraphInterruptAndResume ports test_interrupt_and_resume
// (and its async variant).
func TestTranscriptGraphInterruptAndResume(t *testing.T) {
	for _, d := range allDurabilities {
		t.Run(string(d), func(t *testing.T) {
			saver := newRecordingSaver()
			g := buildTranscriptGraph(t, askAfterReply, schemaTranscript, saver)
			cfg := checkpoint.Config{ThreadID: "t"}

			invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgHText("h", "hi")}}, Options{ThreadID: "t", Durability: d})
			waiting, err := g.GetState(context.Background(), cfg)
			if err != nil {
				t.Fatal(err)
			}
			if want := []string{"h", "ai-0"}; !slices.Equal(msgIDs(t, waiting.Values["messages"]), want) {
				t.Fatalf("waiting ids = %v, want %v", msgIDs(t, waiting.Values["messages"]), want)
			}
			if !slices.Equal(waiting.Next, []string{"ask"}) {
				t.Fatalf("waiting next = %v", waiting.Next)
			}
			out := invokeTranscript(t, g, nil, Options{ThreadID: "t", Resume: "yes", Durability: d})

			if want := []string{"hi", "reply", "yes"}; !slices.Equal(msgContents(t, out["messages"]), want) {
				t.Fatalf("out contents = %v, want %v", msgContents(t, out["messages"]), want)
			}
			if got := invokeTranscript(t, g, nil, Options{ThreadID: "t"}); !reflect.DeepEqual(got, out) {
				t.Fatalf("reload values = %#v, want %#v", got, out)
			}
			tid := saver.latestRef(t, cfg).TranscriptID
			want := make([]recEntry, 0, 3)
			for seq := 1; seq <= 3; seq++ {
				want = append(want, recEntry{tid, seq})
			}
			if got := saver.ledger(); !reflect.DeepEqual(got, want) {
				t.Fatalf("sent = %v, want %v", got, want)
			}
		})
	}
}

// --- update_state / bulk_update_state ---

// TestTranscriptGraphUpdateStateAppendsAndEditsLikeMessagesReducer ports
// test_update_state_appends_and_edits_like_add_messages.
func TestTranscriptGraphUpdateStateAppendsAndEditsLikeMessagesReducer(t *testing.T) {
	sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
		invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: cfg.ThreadID})
		if _, err := g.UpdateState(context.Background(), cfg, map[string]any{"messages": []messages.Message{msgH("note")}}, "first"); err != nil {
			t.Fatal(err)
		}
		if _, err := g.UpdateState(context.Background(), cfg, map[string]any{"messages": []messages.Message{msgAI("ai-0", "fixed")}}, "first"); err != nil {
			t.Fatal(err)
		}
		invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-1")}}, Options{ThreadID: cfg.ThreadID})
	}
	assertEachEntrySentOnce(t, assertTranscriptMatchesPlain(t, twoReplies, sc))
}

// TestTranscriptGraphBulkUpdateStateReadsLikeMessagesReducer ports
// test_bulk_update_state_reads_like_add_messages.
func TestTranscriptGraphBulkUpdateStateReadsLikeMessagesReducer(t *testing.T) {
	sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
		invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgHText("h", "hi")}}, Options{ThreadID: cfg.ThreadID})
		if _, err := g.BulkUpdateState(context.Background(), cfg, [][]BulkUpdate{
			{{Values: map[string]any{"messages": []messages.Message{msgH("a")}}, AsNode: "first"}},
			{{Values: map[string]any{"messages": []messages.RemoveMessage{{ID: "h"}}}, AsNode: "second"}},
			{{Values: map[string]any{"messages": []messages.Message{msgH("b")}}, AsNode: "first"}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	assertEachEntrySentOnce(t, assertTranscriptMatchesPlain(t, twoReplies, sc))
}

// TestTranscriptGraphUpdateStateOnEarlierCheckpointLeavesLaterOnesAsTheyWere
// ports test_update_state_on_an_earlier_checkpoint_leaves_later_ones_as_they_were.
func TestTranscriptGraphUpdateStateOnEarlierCheckpointLeavesLaterOnesAsTheyWere(t *testing.T) {
	sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
		invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: cfg.ThreadID})
		snaps, err := g.GetStateHistory(context.Background(), cfg, checkpoint.ListOptions{})
		if err != nil {
			t.Fatal(err)
		}
		var target checkpoint.Config
		for _, s := range snaps {
			if slices.Equal(s.Next, []string{"second"}) {
				target = s.Config
				break
			}
		}
		if target.CheckpointID == "" {
			t.Fatal("no checkpoint with next=second")
		}
		if _, err := g.UpdateState(context.Background(), target, map[string]any{"messages": []messages.Message{msgH("aside")}}, "first"); err != nil {
			t.Fatal(err)
		}
	}
	assertEachEntrySentOnce(t, assertTranscriptMatchesPlain(t, twoReplies, sc))
}

// --- #10106: resending a saved message ---

// TestTranscriptGraphResendingSavedMessageReturnsAndStreams ports
// test_resending_a_saved_message_returns_and_streams_like_add_messages.
func TestTranscriptGraphResendingSavedMessageReturnsAndStreams(t *testing.T) {
	type resendResult struct {
		returned map[string]any
		streamed []map[string]any
	}
	resend := func(t *testing.T, schema schemaKind) resendResult {
		quiet := buildTranscriptGraph(t, func(g *StateGraph) {
			g.AddNode("quiet", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
			g.AddEdge(types.START, "quiet")
			g.AddEdge("quiet", types.END)
		}, schema, checkpoint.NewMemorySaver())
		replying := buildTranscriptGraph(t, twoReplies, schema, checkpoint.NewMemorySaver())
		hi := map[string]any{"messages": []messages.Message{msgH("hi")}}
		for _, g := range []*CompiledGraph{quiet, replying} {
			invokeTranscript(t, g, hi, Options{ThreadID: "t"})
		}
		returned := invokeTranscript(t, quiet, hi, Options{ThreadID: "t"})
		var streamed []map[string]any
		for chunk, err := range replying.Stream(context.Background(), hi, StreamOptions{
			Options: Options{ThreadID: "t"},
			Modes:   []StreamMode{StreamValues},
		}) {
			if err != nil {
				t.Fatalf("Stream: %v", err)
			}
			streamed = append(streamed, chunk.Payload.(map[string]any))
		}
		return resendResult{returned: returned, streamed: streamed}
	}
	got, want := resend(t, schemaTranscript), resend(t, schemaPlain)
	if !reflect.DeepEqual(got.returned, want.returned) {
		t.Fatalf("resend returned %#v, want %#v (a resend must return the state, #10106)", got.returned, want.returned)
	}
	if len(got.streamed) != len(want.streamed) {
		t.Fatalf("resend streamed %d values events, want %d", len(got.streamed), len(want.streamed))
	}
	for i := range got.streamed {
		if !reflect.DeepEqual(got.streamed[i]["messages"], want.streamed[i]["messages"]) {
			t.Fatalf("values event %d = %#v, want %#v", i, got.streamed[i]["messages"], want.streamed[i]["messages"])
		}
	}
}

// --- #10115: time travel ---

// latestTranscriptConfig returns the latest checkpoint's config, or the
// latest whose Next is exactly next when non-nil (the fixtures' Api.latest).
func latestTranscriptConfig(t *testing.T, g *CompiledGraph, cfg checkpoint.Config, next []string) checkpoint.Config {
	t.Helper()
	snaps, err := g.GetStateHistory(context.Background(), cfg, checkpoint.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range snaps {
		if next == nil || slices.Equal(s.Next, next) {
			return s.Config
		}
	}
	t.Fatalf("no checkpoint with next=%v", next)
	return checkpoint.Config{}
}

// TestTranscriptGraphRunFromOlderCheckpointForksAndBothBranchesKeepAppending
// ports test_a_run_from_an_older_checkpoint_forks_and_both_branches_keep_appending
// (new_input and replay variants).
func TestTranscriptGraphRunFromOlderCheckpointForksAndBothBranchesKeepAppending(t *testing.T) {
	for _, replay := range []bool{false, true} {
		for _, d := range allDurabilities {
			name := "new_input"
			if replay {
				name = "replay"
			}
			t.Run(name+"/"+string(d), func(t *testing.T) {
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: cfg.ThreadID})
					endOfFirst := latestTranscriptConfig(t, g, cfg, nil)
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-1")}}, Options{ThreadID: cfg.ThreadID})
					oldBranch := latestTranscriptConfig(t, g, cfg, nil)
					if replay {
						middle := latestTranscriptConfig(t, g, cfg, []string{"second"})
						invokeTranscript(t, g, nil, Options{ThreadID: cfg.ThreadID, CheckpointID: middle.CheckpointID, Durability: d})
					} else {
						invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-2")}},
							Options{ThreadID: cfg.ThreadID, CheckpointID: endOfFirst.CheckpointID, Durability: d})
					}
					newBranch := latestTranscriptConfig(t, g, cfg, nil)
					for _, head := range []checkpoint.Config{oldBranch, newBranch} {
						invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("more")}},
							Options{ThreadID: cfg.ThreadID, CheckpointID: head.CheckpointID, Durability: d})
					}
				}
				saver := assertTranscriptMatchesPlain(t, twoReplies, sc)
				assertEachEntrySentOnce(t, saver)
				if got := len(saver.transcriptIDs()); got != 2 {
					t.Fatalf("transcript ids = %d, want 2", got)
				}
			})
		}
	}
}

// updateRow ports one UPDATES row: the messages of one update_state call,
// then the transcript count the thread ends with when the update is on the
// latest checkpoint.
type updateRow struct {
	name        string
	update      func(saved []messages.Message) any
	transcripts int
}

func updateRows() []updateRow {
	return []updateRow{
		{"append", func([]messages.Message) any { return []messages.Message{msgH("note")} }, 1},
		{"edit", func([]messages.Message) any { return []messages.Message{msgAI("ai-0", "fixed")} }, 2},
		{"remove", func([]messages.Message) any { return []messages.RemoveMessage{{ID: "ai-0"}} }, 2},
		{"remove_last", func(saved []messages.Message) any {
			return []messages.RemoveMessage{{ID: saved[len(saved)-1].ID}}
		}, 2},
		{"remove_all", func([]messages.Message) any {
			return []messages.MessageUpdate{messages.RemoveMessage{}, msgH("summary")}
		}, 2},
		{"overwrite", func([]messages.Message) any {
			return channels.NewOverwrite([]messages.Message{msgH("only")})
		}, 2},
		{"overwrite_with_more", func(saved []messages.Message) any {
			return channels.NewOverwrite(append(append([]messages.Message{}, saved...), msgH("more")))
		}, 1},
		{"overwrite_unchanged", func(saved []messages.Message) any {
			return channels.NewOverwrite(append([]messages.Message{}, saved...))
		}, 1},
		{"resend_unchanged", func(saved []messages.Message) any {
			return append([]messages.Message{}, saved...)
		}, 1},
	}
}

// transcriptUpdateValues wraps an update row's value the way UpdateState
// writes it (an Overwrite rides as the write value itself, exactly like a
// node would return it).
func transcriptUpdateValues(upd any) map[string]any {
	return map[string]any{"messages": upd}
}

// TestTranscriptGraphThreadForksAfterUpdateStateUnlessItKeptTheLatestMessages
// ports test_a_thread_forks_after_update_state_unless_it_kept_the_latest_messages.
func TestTranscriptGraphThreadForksAfterUpdateStateUnlessItKeptTheLatestMessages(t *testing.T) {
	for _, older := range []bool{false, true} {
		for _, row := range updateRows() {
			t.Run(fmt.Sprintf("%s/%s", row.name, map[bool]string{false: "latest", true: "older"}[older]), func(t *testing.T) {
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: cfg.ThreadID})
					var target checkpoint.Config
					if older {
						target = latestTranscriptConfig(t, g, cfg, []string{"second"})
					} else {
						target = latestTranscriptConfig(t, g, cfg, nil)
					}
					snap, err := g.GetState(context.Background(), target)
					if err != nil {
						t.Fatal(err)
					}
					saved, _ := snap.Values["messages"].([]messages.Message)
					if _, err := g.UpdateState(context.Background(), target, transcriptUpdateValues(row.update(saved)), "first"); err != nil {
						t.Fatal(err)
					}
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-1")}}, Options{ThreadID: cfg.ThreadID})
				}
				saver := assertTranscriptMatchesPlain(t, twoReplies, sc)
				assertEachEntrySentOnce(t, saver)
				want := row.transcripts
				if older {
					want = 2 // the older checkpoint's transcript already holds a later message
				}
				if got := len(saver.transcriptIDs()); got != want {
					t.Fatalf("transcript ids = %d, want %d", got, want)
				}
			})
		}
	}
}

// TestTranscriptGraphCopiedCheckpointPointsAtItsSourcesMessages ports
// test_a_copied_checkpoint_points_at_its_sources_messages_without_new_entries
// (adapted: UpdateState with nil values is the Go form of __copy__).
func TestTranscriptGraphCopiedCheckpointPointsAtItsSourcesMessages(t *testing.T) {
	for _, older := range []bool{false, true} {
		t.Run(map[bool]string{false: "latest", true: "older"}[older], func(t *testing.T) {
			saver := newRecordingSaver()
			g := buildTranscriptGraph(t, twoReplies, schemaTranscript, saver)
			cfg := checkpoint.Config{ThreadID: "t"}
			invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: "t"})
			var source checkpoint.Config
			if older {
				source = latestTranscriptConfig(t, g, cfg, []string{"second"})
			} else {
				source = latestTranscriptConfig(t, g, cfg, nil)
			}
			copied, err := g.UpdateState(context.Background(), source, nil, "first")
			if err != nil {
				t.Fatal(err)
			}
			var lastPut []recEntry
			saver.mu.Lock()
			if len(saver.puts) > 0 {
				lastPut = saver.puts[len(saver.puts)-1]
			}
			saver.mu.Unlock()
			if len(lastPut) != 0 {
				t.Fatalf("the copy's put carried entries: %v", lastPut)
			}
			if saver.latestRef(t, cfg) != saver.latestRef(t, copied) {
				t.Fatalf("copy ref %v != source ref %v", saver.latestRef(t, copied), saver.latestRef(t, cfg))
			}
			copiedSnap, err := g.GetState(context.Background(), copied)
			if err != nil {
				t.Fatal(err)
			}
			sourceSnap, err := g.GetState(context.Background(), source)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(copiedSnap.Values["messages"], sourceSnap.Values["messages"]) {
				t.Fatalf("copied values %#v != source values %#v", copiedSnap.Values["messages"], sourceSnap.Values["messages"])
			}
		})
	}
}

// bulkRow ports one BULK_UPDATES row.
type bulkRow struct {
	name       string
	supersteps [][]BulkUpdate
	onLatest   int
	onOlder    int
}

// transcriptMsgUpdates converts mixed message/removal values into the typed
// update slice Go's reducer accepts.
func transcriptMsgUpdates(values ...any) []messages.MessageUpdate {
	out := make([]messages.MessageUpdate, 0, len(values))
	for _, v := range values {
		switch m := v.(type) {
		case messages.Message:
			out = append(out, m)
		case messages.RemoveMessage:
			out = append(out, m)
		default:
			panic(fmt.Sprintf("transcriptMsgUpdates: unsupported %T", v))
		}
	}
	return out
}

func bulkRows() []bulkRow {
	upd := func(node string, values any) BulkUpdate {
		return BulkUpdate{Values: map[string]any{"messages": values}, AsNode: node}
	}
	msgs := func(node string, ms ...messages.Message) BulkUpdate {
		return BulkUpdate{Values: map[string]any{"messages": ms}, AsNode: node}
	}
	return []bulkRow{
		{"appends", [][]BulkUpdate{
			{msgs("first", msgH("a"))}, {msgs("second", msgH("b"))},
		}, 1, 2},
		{"two_updates_in_one_superstep", [][]BulkUpdate{
			{msgs("first", msgH("a")), msgs("second", msgH("b"))},
			{msgs("first", msgH("c"))},
		}, 1, 2},
		{"append_edit_remove", [][]BulkUpdate{
			{msgs("first", msgH("a"))},
			{msgs("second", msgAI("ai-0", "fixed"))},
			{upd("first", []messages.RemoveMessage{{ID: "a"}})},
		}, 3, 4},
		{"remove_all_then_append", [][]BulkUpdate{
			{upd("first", transcriptMsgUpdates(messages.RemoveMessage{}, msgH("summary")))},
			{msgs("first", msgH("c"))},
		}, 2, 2},
		{"overwrite_then_append", [][]BulkUpdate{
			{upd("first", channels.NewOverwrite([]messages.Message{msgH("only")}))},
			{msgs("second", msgH("c"))},
		}, 2, 2},
		{"copy", [][]BulkUpdate{
			{{Values: nil, AsNode: "first"}},
		}, 1, 2},
		{"copy_then_edit", [][]BulkUpdate{
			{{Values: nil, AsNode: "first"}},
			{msgs("first", msgAI("ai-0", "fixed"))},
		}, 2, 2},
	}
}

// TestTranscriptGraphBulkUpdateStateForksAtEachSuperstepThatChangesASavedMessage
// ports test_bulk_update_state_forks_at_each_superstep_that_changes_a_saved_message.
func TestTranscriptGraphBulkUpdateStateForksAtEachSuperstepThatChangesASavedMessage(t *testing.T) {
	for _, older := range []bool{false, true} {
		for _, row := range bulkRows() {
			t.Run(fmt.Sprintf("%s/%s", row.name, map[bool]string{false: "latest", true: "older"}[older]), func(t *testing.T) {
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: cfg.ThreadID})
					var target checkpoint.Config
					if older {
						target = latestTranscriptConfig(t, g, cfg, []string{"second"})
					} else {
						target = latestTranscriptConfig(t, g, cfg, nil)
					}
					if _, err := g.BulkUpdateState(context.Background(), target, row.supersteps); err != nil {
						t.Fatal(err)
					}
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-1")}}, Options{ThreadID: cfg.ThreadID})
				}
				saver := assertTranscriptMatchesPlain(t, twoReplies, sc)
				assertEachEntrySentOnce(t, saver)
				want := row.onLatest
				if older {
					want = row.onOlder
				}
				if got := len(saver.transcriptIDs()); got != want {
					t.Fatalf("transcript ids = %d, want %d", got, want)
				}
			})
		}
	}
}

// --- failed / cancelled runs ---

// replyGraphBody builds the first -> second graph whose second node replies
// deterministically; failingSecond makes the second node fail.
func replyGraphBody(second NodeFunc) graphBuilder {
	return func(g *StateGraph) {
		g.AddNode("first", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{"messages": []messages.Message{msgAI("first-1", "first")}}, nil
		})
		g.AddNode("second", second)
		g.AddEdge(types.START, "first")
		g.AddEdge("first", "second")
		g.AddEdge("second", types.END)
	}
}

// TestTranscriptGraphRunAfterFailedRunContinuesFromWhatTheThreadKept ports
// test_the_run_after_a_failed_run_continues_from_what_the_thread_kept: a run
// stops partway; the thread keeps what it saved, or the run is rolled back
// by deleting its checkpoints, leaving (or dropping) the entries they point
// at.
//
// Python's drop_entries variant deletes the stored entries no remaining
// checkpoint reads; the Go MemorySaver keeps no exported seam for that (the
// entries stay stored but unreachable — no remaining pointer names them past
// the kept checkpoints' heads), so the drop_entries row asserts the same
// read-back behavior without the physical delete, noted inline.
func TestTranscriptGraphRunAfterFailedRunContinuesFromWhatTheThreadKept(t *testing.T) {
	rollbacks := []struct {
		name        string
		rollback    bool
		transcripts int
	}{
		{"no_rollback", false, 1},
		{"rollback_keeping_entries", true, 2},
	}
	for _, d := range allDurabilities {
		for _, rc := range rollbacks {
			t.Run(string(d)+"/"+rc.name, func(t *testing.T) {
				stopErr := fmt.Errorf("stopped")
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config, saver checkpoint.Saver) {
					withRun := func(runID string) Options {
						return Options{ThreadID: cfg.ThreadID, RunID: runID, Durability: d}
					}
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, withRun("r1"))
					if _, err := g.InvokeWithOptions(context.Background(),
						map[string]any{"messages": []messages.Message{msgH("h-1")}}, withRun("r2")); err == nil ||
						!strings.Contains(err.Error(), stopErr.Error()) {
						t.Fatalf("second run error = %v, want %v", err, stopErr)
					}
					if rc.rollback {
						if err := saver.DeleteForRuns(context.Background(), []string{"r2"}); err != nil {
							t.Fatal(err)
						}
					}
					invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("h-2")}}, withRun("r3"))
				}

				runOn := func(schema schemaKind) []histRow {
					saver := newRecordingSaver()
					failSecond := func(_ runtime.Runtime, _ map[string]any) (any, error) {
						return nil, stopErr
					}
					okSecond := func(_ runtime.Runtime, _ map[string]any) (any, error) {
						return map[string]any{"messages": []messages.Message{msgAI("second-2", "second")}}, nil
					}
					// The second node fails only on run r2: the run id rides
					// the runtime's execution meta (Python reads
					// config["metadata"]["run_id"]).
					second := func(rt runtime.Runtime, state map[string]any) (any, error) {
						if rt.ExecutionInfo.RunID == "r2" {
							return failSecond(rt, state)
						}
						return okSecond(rt, state)
					}
					g := buildTranscriptGraph(t, replyGraphBody(second), schema, saver)
					cfg := checkpoint.Config{ThreadID: "t"}
					sc(t, g, cfg, saver)
					return transcriptHistory(t, g, cfg)
				}
				got := runOn(schemaTranscript)
				want := runOn(schemaPlain)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("history mismatch:\n got %#v\nwant %#v", got, want)
				}

				// The transcript-count assertion needs the ledger of the
				// transcript run; re-run the scenario once more against a
				// fresh recording saver.
				saver := newRecordingSaver()
				second := func(rt runtime.Runtime, _ map[string]any) (any, error) {
					if rt.ExecutionInfo.RunID == "r2" {
						return nil, stopErr
					}
					return map[string]any{"messages": []messages.Message{msgAI("second-2", "second")}}, nil
				}
				g := buildTranscriptGraph(t, replyGraphBody(second), schemaTranscript, saver)
				cfg := checkpoint.Config{ThreadID: "t"}
				sc(t, g, cfg, saver)
				if got := len(saver.transcriptIDs()); got != rc.transcripts {
					t.Fatalf("transcript ids = %d, want %d", got, rc.transcripts)
				}
			})
		}
	}
}

// --- one-step writers ---

// TestTranscriptGraphWritersInOneStepStoreMessagesInAddMessagesOrder ports
// test_writers_in_one_step_store_messages_in_add_messages_order.
func TestTranscriptGraphWritersInOneStepStoreMessagesInAddMessagesOrder(t *testing.T) {
	replyAs := func(name string) NodeFunc {
		return func(_ runtime.Runtime, state map[string]any) (any, error) {
			n := len(state["messages"].([]messages.Message))
			return map[string]any{"messages": []messages.Message{msgAI(fmt.Sprintf("%s-%d", name, n), name)}}, nil
		}
	}
	builds := map[string]struct {
		b           graphBuilder
		transcripts int
	}{
		"three_nodes": {func(g *StateGraph) {
			for _, name := range []string{"a", "b", "c"} {
				g.AddNode(name, replyAs(name))
				g.AddEdge(name, types.END)
			}
			g.SetConditionalEntryPoint(func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
				return To("a", "b", "c"), nil
			})
		}, 1},
		"send_fan_out": {func(g *StateGraph) {
			g.AddNode("worker", func(_ runtime.Runtime, task map[string]any) (any, error) {
				n := task["n"].(int)
				seen := task["seen"].(int)
				id := fmt.Sprintf("worker-%d-%d", n, seen)
				return map[string]any{"messages": []messages.Message{msgAI(id, fmt.Sprintf("worker-%d", n))}}, nil
			})
			g.AddEdge("worker", types.END)
			g.SetConditionalEntryPoint(func(_ runtime.Runtime, state map[string]any) ([]any, error) {
				seen := len(state["messages"].([]messages.Message))
				var sends []any
				for n := 0; n < 3; n++ {
					sends = append(sends, &types.Send{Node: "worker", Arg: map[string]any{"n": n, "seen": seen}})
				}
				return sends, nil
			})
		}, 1},
		"interrupt_beside_a_reply": {func(g *StateGraph) {
			g.AddNode("reply", replyAs("reply"))
			g.AddNode("ask", func(rt runtime.Runtime, state map[string]any) (any, error) {
				answer, _ := Interrupt(rt, "anything else?").(string)
				n := len(state["messages"].([]messages.Message))
				return map[string]any{"messages": []messages.Message{msgHText(fmt.Sprintf("answer-%d", n), answer)}}, nil
			})
			g.AddEdge("reply", types.END)
			g.AddEdge("ask", types.END)
			g.SetConditionalEntryPoint(func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
				return To("reply", "ask"), nil
			})
		}, 1},
		"edit_and_remove_beside_a_reply": {func(g *StateGraph) {
			g.AddNode("reply", replyAs("reply"))
			g.AddNode("edit_first", func(_ runtime.Runtime, state map[string]any) (any, error) {
				ms := state["messages"].([]messages.Message)
				if len(ms) < 3 {
					return nil, nil
				}
				edited := ms[0]
				edited.Content = "edited"
				return map[string]any{"messages": []messages.Message{edited}}, nil
			})
			g.AddNode("remove_second", func(_ runtime.Runtime, state map[string]any) (any, error) {
				ms := state["messages"].([]messages.Message)
				if len(ms) < 3 {
					return nil, nil
				}
				return map[string]any{"messages": []messages.RemoveMessage{{ID: ms[1].ID}}}, nil
			})
			g.AddEdge("reply", types.END)
			g.AddEdge("edit_first", types.END)
			g.AddEdge("remove_second", types.END)
			g.SetConditionalEntryPoint(func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
				return To("reply", "edit_first", "remove_second"), nil
			})
		}, 2},
	}
	for name, bc := range builds {
		for _, d := range allDurabilities {
			t.Run(name+"/"+string(d), func(t *testing.T) {
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
					for turn := 0; turn < 2; turn++ {
						invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgHText(fmt.Sprintf("h-%d", turn), "hi")}}, Options{ThreadID: cfg.ThreadID, Durability: d})
						snap, err := g.GetState(context.Background(), cfg)
						if err != nil {
							t.Fatal(err)
						}
						if len(snap.Interrupts) > 0 {
							invokeTranscript(t, g, nil, Options{ThreadID: cfg.ThreadID, Resume: "yes", Durability: d})
						}
					}
				}
				saver := assertTranscriptMatchesPlain(t, bc.b, sc)
				assertEachEntrySentOnce(t, saver)
				if got := len(saver.transcriptIDs()); got != bc.transcripts {
					t.Fatalf("transcript ids = %d, want %d", got, bc.transcripts)
				}
			})
		}
	}
}

// --- middleware-style rewrites of saved messages ---

// TestTranscriptGraphMiddlewareRewritesForkWhereTheyChangeASavedMessage ports
// test_middleware_rewrites_fork_where_they_change_a_saved_message with
// representative rows (no_rewrite, tool_output_replaced, user_message_tagged,
// summarizing, and the reviewed-tool-call edit that Python performs in place
// — in Go a modified copy written back, the same observable write).
func TestTranscriptGraphMiddlewareRewritesForkWhereTheyChangeASavedMessage(t *testing.T) {
	toolAgent := func(rewrite func([]messages.Message) []messages.Message) graphBuilder {
		return func(g *StateGraph) {
			// Python's build() creates the id counter fresh per graph, so the
			// transcript and plain graphs mint the same deterministic ids.
			var mu sync.Mutex
			i := -1
			next := func() int {
				mu.Lock()
				defer mu.Unlock()
				i++
				return i
			}
			g.AddNode("model", func(_ runtime.Runtime, _ map[string]any) (any, error) {
				n := next()
				call := messages.ToolCall{ID: fmt.Sprintf("call-%d", n), Name: "read_file", Args: map[string]any{}}
				return map[string]any{"messages": []messages.Message{{
					Role: messages.RoleAI, ID: fmt.Sprintf("ai-%d", n), ToolCalls: []messages.ToolCall{call},
				}}}, nil
			})
			g.AddNode("tool", func(_ runtime.Runtime, state map[string]any) (any, error) {
				ms := state["messages"].([]messages.Message)
				call := ms[len(ms)-1].ToolCalls[0]
				return map[string]any{"messages": []messages.Message{{
					Role: messages.RoleTool, ToolCallID: call.ID, Content: "contents", ID: "result-" + call.ID,
				}}}, nil
			})
			g.AddNode("reply", func(_ runtime.Runtime, state map[string]any) (any, error) {
				done := msgAI(fmt.Sprintf("ai-%d", next()), "done")
				return map[string]any{"messages": append(rewrite(state["messages"].([]messages.Message)), done)}, nil
			})
			g.AddEdge(types.START, "model")
			g.AddEdge("model", "tool")
			g.AddEdge("tool", "reply")
			g.AddEdge("reply", types.END)
		}
	}
	summarizing := func(g *StateGraph) {
		var mu sync.Mutex
		i := -1
		next := func() int {
			mu.Lock()
			defer mu.Unlock()
			i++
			return i
		}
		g.AddNode("summarize", func(_ runtime.Runtime, state map[string]any) (any, error) {
			ms := state["messages"].([]messages.Message)
			if len(ms) < 3 {
				return nil, nil
			}
			summary := msgHText(fmt.Sprintf("summary-%d", len(ms)), "summary")
			out := []messages.MessageUpdate{messages.RemoveMessage{}, summary}
			for _, m := range ms[len(ms)-2:] {
				out = append(out, m)
			}
			return map[string]any{"messages": out}, nil
		})
		g.AddNode("model", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{"messages": []messages.Message{msgAI(fmt.Sprintf("ai-%d", next()), "ok")}}, nil
		})
		g.AddEdge(types.START, "summarize")
		g.AddEdge("summarize", "model")
		g.AddEdge("model", types.END)
	}
	reviewing := func(g *StateGraph) {
		var mu sync.Mutex
		i := -1
		next := func() int {
			mu.Lock()
			defer mu.Unlock()
			i++
			return i
		}
		g.AddNode("model", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			n := next()
			calls := []messages.ToolCall{
				{ID: fmt.Sprintf("send-%d", n), Name: "send_email", Args: map[string]any{"to": "a"}},
				{ID: fmt.Sprintf("delete-%d", n), Name: "delete_file", Args: map[string]any{}},
			}
			return map[string]any{"messages": []messages.Message{{
				Role: messages.RoleAI, ID: fmt.Sprintf("ai-%d", n), ToolCalls: calls,
			}}}, nil
		})
		g.AddNode("review", func(rt runtime.Runtime, state map[string]any) (any, error) {
			to, _ := Interrupt(rt, "review").(string)
			ms := state["messages"].([]messages.Message)
			call := ms[len(ms)-1]
			send, del := call.ToolCalls[0], call.ToolCalls[1]
			// Python edits the saved call in place and writes the same object
			// back; Go writes a modified copy — the channel must still store
			// the change.
			call.ToolCalls = []messages.ToolCall{{ID: send.ID, Name: send.Name, Args: map[string]any{"to": to}}}
			rejected := messages.Message{
				Role: messages.RoleTool, Content: "rejected", ToolCallID: del.ID, ID: "rejected-" + del.ID,
			}
			return map[string]any{"messages": []messages.Message{call, rejected}}, nil
		})
		g.AddEdge(types.START, "model")
		g.AddEdge("model", "review")
		g.AddEdge("review", types.END)
	}

	cases := []struct {
		name                   string
		b                      graphBuilder
		putEachStep, putAtExit int
	}{
		{"no_rewrite", toolAgent(func(ms []messages.Message) []messages.Message { return nil }), 1, 1},
		{"tool_output_replaced", toolAgent(func(ms []messages.Message) []messages.Message {
			for i := len(ms) - 1; i >= 0; i-- {
				if ms[i].Role == messages.RoleTool {
					out := ms[i]
					out.Content = "saved to /large_tool_results/" + out.ToolCallID
					return []messages.Message{out}
				}
			}
			return nil
		}), 3, 1},
		{"user_message_tagged", toolAgent(func(ms []messages.Message) []messages.Message {
			for i := len(ms) - 1; i >= 0; i-- {
				if ms[i].Role == messages.RoleHuman {
					out := ms[i]
					out.Content = "/history/" + out.ID + ".md"
					return []messages.Message{out}
				}
			}
			return nil
		}), 3, 1},
		{"older_messages_replaced_by_a_summary", summarizing, 2, 2},
		{"reviewed_tool_call_edited", reviewing, 3, 3},
	}
	for _, tc := range cases {
		for _, d := range allDurabilities {
			t.Run(tc.name+"/"+string(d), func(t *testing.T) {
				sc := func(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) {
					for turn := 0; turn < 2; turn++ {
						invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgHText(fmt.Sprintf("h-%d", turn), "what's wrong here?")}}, Options{ThreadID: cfg.ThreadID, Durability: d})
						snap, err := g.GetState(context.Background(), cfg)
						if err != nil {
							t.Fatal(err)
						}
						if len(snap.Interrupts) > 0 {
							invokeTranscript(t, g, nil, Options{ThreadID: cfg.ThreadID, Resume: "a", Durability: d})
						}
					}
				}
				saver := assertTranscriptMatchesPlain(t, tc.b, sc)
				assertEachEntrySentOnce(t, saver)
				want := tc.putEachStep
				if d == DurabilityExit {
					want = tc.putAtExit
				}
				if got := len(saver.transcriptIDs()); got != want {
					t.Fatalf("transcript ids = %d, want %d", got, want)
				}
			})
		}
	}
}

// --- message ids (#10097's ensure_message_ids change) ---

// TestTranscriptGraphInputMessageGetsIDFromRunID ports
// test_an_input_message_gets_an_id_from_the_run_id (the dict/pair/string
// Python input shapes fold into the typed Go shape, the only input form the
// Go surface takes).
func TestTranscriptGraphInputMessageGetsIDFromRunID(t *testing.T) {
	runID := "0190c5d2-7f3a-7c11-8a5e-2b9d4e6f1a03"
	g := buildTranscriptGraph(t, twoReplies, schemaTranscript, checkpoint.NewMemorySaver())
	out := invokeTranscript(t, g, map[string]any{"messages": []messages.Message{{Role: messages.RoleHuman, Content: "hello"}}},
		Options{ThreadID: "t", RunID: runID})
	want, err := InputMessageID(runID, "messages", 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := msgIDs(t, out["messages"])[0]; got != want {
		t.Fatalf("input message id = %q, want %q", got, want)
	}
}

// TestTranscriptGraphNodeMessageStreamsTheIDItIsSavedWith ports
// test_a_node_message_streams_the_id_it_is_saved_with.
func TestTranscriptGraphNodeMessageStreamsTheIDItIsSavedWith(t *testing.T) {
	g := buildTranscriptGraph(t, func(g *StateGraph) {
		g.AddNode("reply", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			// No explicit id: the stamping pass gives this exact write the id
			// that is streamed and saved.
			return map[string]any{"messages": []messages.Message{{Role: messages.RoleAI, Content: "x"}}}, nil
		})
		g.AddEdge(types.START, "reply")
		g.AddEdge("reply", types.END)
	}, schemaTranscript, checkpoint.NewMemorySaver())

	var streamed map[string]any
	for chunk, err := range g.Stream(context.Background(), map[string]any{"messages": []messages.Message{msgH("hi")}}, StreamOptions{
		Options: Options{ThreadID: "t"},
		Modes:   []StreamMode{StreamUpdates},
	}) {
		if err != nil {
			t.Fatalf("Stream: %v", err)
		}
		if chunk.Mode == StreamUpdates {
			streamed = chunk.Payload.(map[string]any)
		}
	}
	nodeUpd, ok := streamed["reply"].(map[string]any)
	if !ok {
		t.Fatalf("streamed update = %#v", streamed)
	}
	streamedMsgs := nodeUpd["messages"].([]messages.Message)
	saved, err := g.GetState(context.Background(), checkpoint.Config{ThreadID: "t"})
	if err != nil {
		t.Fatal(err)
	}
	savedMsgs := saved.Values["messages"].([]messages.Message)
	if streamedMsgs[len(streamedMsgs)-1].ID == "" || streamedMsgs[len(streamedMsgs)-1].ID != savedMsgs[len(savedMsgs)-1].ID {
		t.Fatalf("streamed id %q != saved id %q", streamedMsgs[len(streamedMsgs)-1].ID, savedMsgs[len(savedMsgs)-1].ID)
	}
}

// --- #10109: two concurrent runs both finish ---

// laggingSaver ports LaggingSaver: puts lag 10ms so a run's later checkpoints
// land before its conflict is known, counting the conflicts.
type laggingSaver struct {
	*checkpoint.MemorySaver
	mu        sync.Mutex
	conflicts int
	delay     time.Duration
}

func (s *laggingSaver) Put(ctx context.Context, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, newVersions map[string]int64) (checkpoint.Config, error) {
	if s.delay > 0 {
		time.Sleep(s.delay)
	}
	cfgOut, err := s.MemorySaver.Put(ctx, cfg, cp, md, newVersions)
	var conflict *checkpoint.TranscriptConflictError
	if err != nil && errorsAsTranscriptConflict(err, &conflict) {
		s.mu.Lock()
		s.conflicts++
		s.mu.Unlock()
	}
	return cfgOut, err
}

func errorsAsTranscriptConflict(err error, target **checkpoint.TranscriptConflictError) bool {
	c, ok := err.(*checkpoint.TranscriptConflictError)
	if ok {
		*target = c
	}
	return ok
}

// overlap coordinates the two resumes of one interrupt (Python's Overlap):
// the "late" resume blocks inside its first step until released.
type overlap struct {
	gate     string
	entered  chan struct{}
	released chan struct{}
}

func (ov *overlap) hold(answer string) {
	if answer != ov.gate {
		return
	}
	close(ov.entered)
	select {
	case <-ov.released:
	case <-time.After(10 * time.Second):
		panic("the late run was never released")
	}
}

// raceGraphBuilder builds one of the RACES graphs.
type raceGraphBuilder func(g *StateGraph, schema schemaKind, ov *overlap)

func transcriptHoldNode(schema schemaKind, ov *overlap) NodeFunc {
	_ = schema
	return func(rt runtime.Runtime, state map[string]any) (any, error) {
		answer, _ := Interrupt(rt, "approve?").(string)
		ov.hold(answer)
		return map[string]any{"messages": []messages.Message{msgH(answer)}, "approved": answer}, nil
	}
}

func transcriptReplyNode(schema schemaKind) NodeFunc {
	_ = schema
	return func(_ runtime.Runtime, state map[string]any) (any, error) {
		approved, _ := state["approved"].(string)
		return map[string]any{"messages": []messages.Message{msgAI("ok-"+approved, "ok")}}, nil
	}
}

func raceAskThenReply(g *StateGraph, schema schemaKind, ov *overlap) {
	schema.apply(g)
	g.AddNode("ask", transcriptHoldNode(schema, ov))
	g.AddNode("reply", transcriptReplyNode(schema))
	g.AddEdge(types.START, "ask")
	g.AddEdge("ask", "reply")
	g.AddEdge("reply", types.END)
}

func raceApproveThenReply(g *StateGraph, schema schemaKind, ov *overlap) {
	schema.apply(g)
	g.AddNode("approve", func(rt runtime.Runtime, _ map[string]any) (any, error) {
		answer, _ := Interrupt(rt, "approve?").(string)
		ov.hold(answer)
		return map[string]any{"approved": answer}, nil
	})
	g.AddNode("reply", transcriptReplyNode(schema))
	g.AddEdge(types.START, "approve")
	g.AddEdge("approve", "reply")
	g.AddEdge("reply", types.END)
}

func raceAskReplyThenEdit(g *StateGraph, schema schemaKind, ov *overlap) {
	schema.apply(g)
	g.AddNode("ask", transcriptHoldNode(schema, ov))
	g.AddNode("reply", transcriptReplyNode(schema))
	g.AddNode("check", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g.AddNode("edit", func(_ runtime.Runtime, state map[string]any) (any, error) {
		answer, _ := state["approved"].(string)
		return map[string]any{"messages": []messages.Message{msgHText(answer, answer+", edited")}}, nil
	})
	g.AddEdge(types.START, "ask")
	g.AddEdge("ask", "reply")
	g.AddEdge("reply", "check")
	g.AddEdge("check", "edit")
	g.AddEdge("edit", types.END)
}

// runTranscriptRace ports race(): run twice from one interrupt, the "late"
// resume blocked until the "early" resume finished.
func runTranscriptRace(t *testing.T, b raceGraphBuilder, schema schemaKind, d Durability) (*CompiledGraph, *laggingSaver) {
	t.Helper()
	saver := &laggingSaver{MemorySaver: checkpoint.NewMemorySaver(), delay: 10 * time.Millisecond}
	ov := &overlap{gate: "late", entered: make(chan struct{}), released: make(chan struct{})}
	g := buildTranscriptGraph(t, func(g *StateGraph) { b(g, schema, ov) }, schema, saver)
	invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: "t"})

	type result struct {
		vals map[string]any
		err  error
	}
	done := make(chan result, 1)
	go func() {
		res, err := g.InvokeWithOptions(context.Background(), nil, Options{ThreadID: "t", Resume: "late", Durability: d})
		done <- result{res.Values, err}
	}()
	select {
	case <-ov.entered:
	case <-time.After(10 * time.Second):
		t.Fatal("the late run never reached its first step")
	}
	invokeTranscript(t, g, nil, Options{ThreadID: "t", Resume: "early", Durability: d})
	close(ov.released)
	select {
	case r := <-done:
		if r.err != nil {
			t.Fatalf("late run: %v", r.err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the late run never finished")
	}

	invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("next")}}, Options{ThreadID: "t"})
	return g, saver
}

// TestTranscriptGraphTwoRunsOnOneThreadBothFinish ports
// test_two_runs_appending_to_one_thread_both_finish_as_with_add_messages
// (and its async variant — Go's DurabilityAsync is the async mode).
func TestTranscriptGraphTwoRunsOnOneThreadBothFinish(t *testing.T) {
	races := map[string]raceGraphBuilder{
		"ask_then_reply":                 raceAskThenReply,
		"approve_then_reply":             raceApproveThenReply,
		"ask_reply_then_edit_the_answer": raceAskReplyThenEdit,
	}
	for name, b := range races {
		for _, d := range allDurabilities {
			t.Run(name+"/"+string(d), func(t *testing.T) {
				g, saver := runTranscriptRace(t, b, schemaTranscript, d)
				plain, plainSaver := runTranscriptRace(t, b, schemaPlain, d)

				saver.mu.Lock()
				conflicts := saver.conflicts
				saver.mu.Unlock()
				if conflicts != 1 {
					t.Fatalf("conflicts = %d, want 1 (the late run's save never conflicted)", conflicts)
				}
				_ = plainSaver
				got, want := transcriptHistory(t, g, checkpoint.Config{ThreadID: "t"}), transcriptHistory(t, plain, checkpoint.Config{ThreadID: "t"})
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("history mismatch:\n got %#v\nwant %#v", got, want)
				}
			})
		}
	}
}

// holdsUpdates ports HoldsUpdates: update-source puts block until released,
// while counting conflicts through the lagging base.
type holdsUpdates struct {
	laggingSaver
	held        chan struct{}
	released    chan struct{}
	releaseOnce sync.Once
	heldOnce    sync.Once
}

func newHoldsUpdates() *holdsUpdates {
	return &holdsUpdates{
		laggingSaver: laggingSaver{MemorySaver: checkpoint.NewMemorySaver()},
		held:         make(chan struct{}),
		released:     make(chan struct{}),
	}
}

func (s *holdsUpdates) Put(ctx context.Context, cfg checkpoint.Config, cp checkpoint.Checkpoint, md checkpoint.Metadata, newVersions map[string]int64) (checkpoint.Config, error) {
	if md.Source == "update" {
		s.heldOnce.Do(func() { close(s.held) })
		select {
		case <-s.released:
		case <-time.After(10 * time.Second):
			return checkpoint.Config{}, fmt.Errorf("the update's save was never released")
		}
	}
	return s.laggingSaver.Put(ctx, cfg, cp, md, newVersions)
}

// TestTranscriptGraphUpdateSavedAfterRunAppendedKeepsBoth ports
// test_an_update_saved_after_a_run_appended_keeps_both_as_with_add_messages
// (update_state and bulk_update_state variants).
func TestTranscriptGraphUpdateSavedAfterRunAppendedKeepsBoth(t *testing.T) {
	for _, bulk := range []bool{false, true} {
		name := "update_state"
		if bulk {
			name = "bulk_update_state"
		}
		t.Run(name, func(t *testing.T) {
			raceOnce := func(t *testing.T, schema schemaKind) ([]histRow, *holdsUpdates) {
				saver := newHoldsUpdates()
				g := buildTranscriptGraph(t, func(g *StateGraph) {
					g.AddNode("reply", func(_ runtime.Runtime, state map[string]any) (any, error) {
						ms := state["messages"].([]messages.Message)
						return map[string]any{"messages": []messages.Message{msgAI("ok-"+ms[len(ms)-1].ID, "ok")}}, nil
					})
					g.AddEdge(types.START, "reply")
					g.AddEdge("reply", types.END)
				}, schema, saver)
				cfg := checkpoint.Config{ThreadID: "t"}
				invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: "t"})

				type result struct{ err error }
				done := make(chan result, 1)
				go func() {
					var err error
					if bulk {
						_, err = g.BulkUpdateState(context.Background(), cfg, [][]BulkUpdate{
							{{Values: map[string]any{"messages": []messages.Message{msgH("first")}}, AsNode: "reply"}},
							{{Values: map[string]any{"messages": []messages.Message{msgH("second")}}, AsNode: "reply"}},
						})
					} else {
						_, err = g.UpdateState(context.Background(), cfg, map[string]any{"messages": []messages.Message{msgH("first")}}, "reply")
					}
					done <- result{err}
				}()
				select {
				case <-saver.held:
				case <-time.After(10 * time.Second):
					t.Fatal("the update's save never reached the saver")
				}
				invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("run")}}, Options{ThreadID: "t"})
				saver.releaseOnce.Do(func() { close(saver.released) })
				select {
				case r := <-done:
					if r.err != nil {
						t.Fatalf("update: %v", r.err)
					}
				case <-time.After(10 * time.Second):
					t.Fatal("the update never finished")
				}
				invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("next")}}, Options{ThreadID: "t"})
				return transcriptHistory(t, g, cfg), saver
			}

			gotH, saver := raceOnce(t, schemaTranscript)
			wantH, _ := raceOnce(t, schemaPlain)

			saver.mu.Lock()
			conflicts := saver.conflicts
			saver.mu.Unlock()
			if conflicts != 1 {
				t.Fatalf("conflicts = %d, want 1 (the update's save never conflicted)", conflicts)
			}
			if !reflect.DeepEqual(gotH, wantH) {
				t.Fatalf("history mismatch:\n got %#v\nwant %#v", gotH, wantH)
			}
		})
	}
}

// failingTranscriptSaver stores checkpoints but can be switched to fail
// every transcript read, pinning the restore-path error surfacing: a run (or
// a read) that must resolve a stored pointer through a broken saver fails
// loudly instead of reading short (Python: the get_transcript error
// propagates out of channels_from_checkpoint).
type failingTranscriptSaver struct {
	*checkpoint.MemorySaver
	mu     sync.Mutex
	broken bool
}

func (s *failingTranscriptSaver) breakReads() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.broken = true
}

func (s *failingTranscriptSaver) GetTranscript(ctx context.Context, cfg checkpoint.Config, ref checkpoint.TranscriptRef) (checkpoint.Transcript, error) {
	s.mu.Lock()
	broken := s.broken
	s.mu.Unlock()
	if broken {
		return checkpoint.Transcript{}, fmt.Errorf("transcript read failed for %s", ref.TranscriptID)
	}
	return s.MemorySaver.GetTranscript(ctx, cfg, ref)
}

// TestTranscriptGraphBrokenTranscriptReadFailsTheRun exercises the hydration
// and read-projection error paths (hydrateTranscriptChannels /
// resolveTranscriptValues).
func TestTranscriptGraphBrokenTranscriptReadFailsTheRun(t *testing.T) {
	saver := &failingTranscriptSaver{MemorySaver: checkpoint.NewMemorySaver()}
	g := buildTranscriptGraph(t, twoReplies, schemaTranscript, saver)
	cfg := checkpoint.Config{ThreadID: "t"}
	invokeTranscript(t, g, map[string]any{"messages": []messages.Message{msgH("hi")}}, Options{ThreadID: "t"})
	saver.breakReads()

	// The continuation run must fail at the transcript read.
	_, err := g.InvokeWithOptions(context.Background(), map[string]any{"messages": []messages.Message{msgH("again")}}, Options{ThreadID: "t"})
	if err == nil || !strings.Contains(err.Error(), "transcript read failed") {
		t.Fatalf("continuation error = %v, want the transcript read failure", err)
	}
	// GetState must fail the same way.
	if _, err := g.GetState(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "transcript read failed") {
		t.Fatalf("GetState error = %v, want the transcript read failure", err)
	}
	// GetStateHistory too.
	if _, err := g.GetStateHistory(context.Background(), cfg, checkpoint.ListOptions{}); err == nil || !strings.Contains(err.Error(), "transcript read failed") {
		t.Fatalf("GetStateHistory error = %v, want the transcript read failure", err)
	}
	// UpdateState too.
	if _, err := g.UpdateState(context.Background(), cfg, map[string]any{"messages": []messages.Message{msgH("x")}}, "first"); err == nil || !strings.Contains(err.Error(), "transcript read failed") {
		t.Fatalf("UpdateState error = %v, want the transcript read failure", err)
	}
}

// --- #10221: switching channels mid-thread ---

// echoBuilder ports echo: one node appending "echo <last content>".
func echoBuilder(g *StateGraph) {
	g.AddNode("reply", func(_ runtime.Runtime, state map[string]any) (any, error) {
		msgs, _ := state["messages"].([]messages.Message)
		last := msgs[len(msgs)-1]
		return map[string]any{"messages": []messages.Message{
			messages.AI("echo " + last.Content),
		}}, nil
	})
	g.AddEdge(types.START, "reply")
	g.AddEdge("reply", types.END)
}

// echoContents reads a thread's message contents through GetState (Python's
// contents()).
func echoContents(t *testing.T, g *CompiledGraph, cfg checkpoint.Config) []string {
	t.Helper()
	snap, err := g.GetState(context.Background(), cfg)
	if err != nil {
		t.Fatalf("GetState: %v", err)
	}
	msgs, _ := snap.Values["messages"].([]messages.Message)
	out := make([]string, 0, len(msgs))
	for _, m := range msgs {
		out = append(out, m.Content)
	}
	return out
}

// TestTranscriptGraphThreadKeepsMessagesWhenChannelChanges ports
// test_a_thread_keeps_its_messages_when_the_channel_changes (#10221): a
// thread whose `messages` channel switches to or from TranscriptChannel
// keeps its messages and is never rewritten into a transcript.
func TestTranscriptGraphThreadKeepsMessagesWhenChannelChanges(t *testing.T) {
	cases := []struct {
		name   string
		before schemaKind
		after  schemaKind
	}{
		{"delta-to-transcript", schemaDelta, schemaTranscript},
		{"plain-to-transcript", schemaPlain, schemaTranscript},
		{"transcript-to-delta", schemaTranscript, schemaDelta},
		{"transcript-to-plain", schemaTranscript, schemaPlain},
	}
	want := []string{"one", "echo one", "two", "echo two", "three", "echo three"}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			saver := checkpoint.NewMemorySaver()
			cfg := checkpoint.Config{ThreadID: "t"}
			echo := func(k schemaKind) *CompiledGraph {
				return buildTranscriptGraph(t, echoBuilder, k, saver)
			}
			for _, content := range []string{"one", "two"} {
				invokeTranscript(t, echo(tc.before),
					map[string]any{"messages": []messages.Message{messages.Human(content)}},
					Options{ThreadID: "t"})
			}
			invokeTranscript(t, echo(tc.after),
				map[string]any{"messages": []messages.Message{messages.Human("three")}},
				Options{ThreadID: "t"})

			if got := echoContents(t, echo(tc.after), cfg); !slices.Equal(got, want) {
				t.Fatalf("contents = %v, want %v", got, want)
			}
			if tc.after == schemaTranscript {
				// The old messages stay where they are: the thread writes no
				// transcript — the stored value stays a plain list.
				tup, err := saver.GetTuple(context.Background(), cfg)
				if err != nil || tup == nil {
					t.Fatalf("GetTuple: tup=%v err=%v", tup, err)
				}
				if _, isRef := checkpoint.AsTranscriptRef(tup.Checkpoint.ChannelValues["messages"]); isRef {
					t.Fatalf("stored messages = transcript pointer, want a plain list")
				}
				if _, isList := tup.Checkpoint.ChannelValues["messages"].([]messages.Message); !isList {
					t.Fatalf("stored messages = %T, want a plain list",
						tup.Checkpoint.ChannelValues["messages"])
				}
			}
		})
	}
}

// TestTranscriptGraphNewThreadWhoseFirstWriteIsEmptyWritesATranscript ports
// test_a_new_thread_whose_first_write_is_empty_writes_a_transcript (#10221):
// an empty first write leaves the thread empty without a version, and the
// first real write still starts a transcript.
func TestTranscriptGraphNewThreadWhoseFirstWriteIsEmptyWritesATranscript(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	cfg := checkpoint.Config{ThreadID: "t"}
	noop := buildTranscriptGraph(t, func(g *StateGraph) {
		g.AddNode("noop", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{"messages": []messages.Message{}}, nil
		})
		g.AddEdge(types.START, "noop")
		g.AddEdge("noop", types.END)
	}, schemaTranscript, saver)
	invokeTranscript(t, noop, map[string]any{"messages": []messages.Message{}}, Options{ThreadID: "t"})

	echo := buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver)
	invokeTranscript(t, echo,
		map[string]any{"messages": []messages.Message{messages.Human("hi")}},
		Options{ThreadID: "t"})

	tup, err := saver.GetTuple(context.Background(), cfg)
	if err != nil || tup == nil {
		t.Fatalf("GetTuple: tup=%v err=%v", tup, err)
	}
	if _, ok := checkpoint.AsTranscriptRef(tup.Checkpoint.ChannelValues["messages"]); !ok {
		t.Fatalf("stored messages = %#v, want a transcript pointer",
			tup.Checkpoint.ChannelValues["messages"])
	}
}

// TestTranscriptGraphGetStateAcrossChannelSwitches covers the read side of
// #10221 — the reader's schema differs from the writer's while the thread's
// latest checkpoint still holds the writer's storage form (no invoke of the
// new schema has replaced it yet).
func TestTranscriptGraphGetStateAcrossChannelSwitches(t *testing.T) {
	want := []string{"one", "echo one"}

	t.Run("transcript thread read by a plain schema", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		cfg := checkpoint.Config{ThreadID: "t"}
		invokeTranscript(t, buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver),
			map[string]any{"messages": []messages.Message{messages.Human("one")}},
			Options{ThreadID: "t"})

		if got := echoContents(t, buildTranscriptGraph(t, echoBuilder, schemaPlain, saver), cfg); !slices.Equal(got, want) {
			t.Fatalf("contents = %v, want %v", got, want)
		}
	})

	t.Run("transcript thread read by a delta schema", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		cfg := checkpoint.Config{ThreadID: "t"}
		invokeTranscript(t, buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver),
			map[string]any{"messages": []messages.Message{messages.Human("one")}},
			Options{ThreadID: "t"})

		if got := echoContents(t, buildTranscriptGraph(t, echoBuilder, schemaDelta, saver), cfg); !slices.Equal(got, want) {
			t.Fatalf("contents = %v, want %v", got, want)
		}
	})

	t.Run("delta thread read by a transcript schema", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		cfg := checkpoint.Config{ThreadID: "t"}
		// One delta superstep, no snapshot yet (frequency 10): the value
		// lives only in pending writes, so the read walks the history and
		// restores the channel as a plain list (#10221).
		invokeTranscript(t, buildTranscriptGraph(t, echoBuilder, schemaDelta, saver),
			map[string]any{"messages": []messages.Message{messages.Human("one")}},
			Options{ThreadID: "t"})

		if got := echoContents(t, buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver), cfg); !slices.Equal(got, want) {
			t.Fatalf("contents = %v, want %v", got, want)
		}
	})

	t.Run("transcript-then-delta thread read after the switch", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		cfg := checkpoint.Config{ThreadID: "t"}
		invokeTranscript(t, buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver),
			map[string]any{"messages": []messages.Message{messages.Human("one")}},
			Options{ThreadID: "t"})
		// A delta run appends past the transcript pointer without a
		// snapshot: the ancestor walk reaches the transcript pointer and
		// seeds from its entries (#10221).
		invokeTranscript(t, buildTranscriptGraph(t, twoReplies, schemaDelta, saver),
			map[string]any{"messages": []messages.Message{messages.Human("two")}},
			Options{ThreadID: "t"})

		got := echoContents(t, buildTranscriptGraph(t, echoBuilder, schemaDelta, saver), cfg)
		if !slices.Equal(got, []string{"one", "echo one", "two", "reply 0", "reply 1"}) {
			t.Fatalf("contents = %v", got)
		}
	})

	t.Run("graph without the key leaves the raw pointer alone", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		cfg := checkpoint.Config{ThreadID: "t"}
		invokeTranscript(t, buildTranscriptGraph(t, echoBuilder, schemaTranscript, saver),
			map[string]any{"messages": []messages.Message{messages.Human("one")}},
			Options{ThreadID: "t"})

		g := NewStateGraph() // no "messages" channel registered at all
		g.AddReducer("other", channels.Reducer(channels.MessagesReducer))
		g.AddNode("noop", func(_ runtime.Runtime, _ map[string]any) (any, error) {
			return map[string]any{}, nil
		})
		g.AddEdge(types.START, "noop")
		g.AddEdge("noop", types.END)
		reader, err := g.Compile(WithCheckpointer(saver))
		if err != nil {
			t.Fatalf("Compile: %v", err)
		}
		snap, err := reader.GetState(context.Background(), cfg)
		if err != nil {
			t.Fatalf("GetState: %v", err)
		}
		if _, isRef := checkpoint.AsTranscriptRef(snap.Values["messages"]); !isRef {
			t.Fatalf("messages = %#v, want the raw pointer left as-is", snap.Values["messages"])
		}
		if _, err := reader.InvokeWithOptions(context.Background(),
			map[string]any{"other": []messages.Message{}}, Options{ThreadID: "t"}); err != nil {
			t.Fatalf("InvokeWithOptions on a graph without the key: %v", err)
		}
	})
}
