package channels

// Port of Python's tests/test_channels_transcript.py (PRs #10089, #10106):
// the TranscriptChannel rule matrix, each rule checked through a real
// MemorySaver put and read back with GetTranscript.
//
// Adaptations from the Python fixtures (documented per test where relevant):
//   - Python's message objects are mutable and shared, so its in-place-edit
//     family (mutate ch.get()'s objects, then write back / defer the put)
//     exercises the channel's deep-copy bookkeeping. Go's messages.Message
//     values have no aliasing, so the deep-copy machinery has no Go
//     counterpart: tests that only observed unwritten in-place changes are
//     dropped (an unwritten change cannot exist), and their written-back
//     variants port as ordinary modified-message writes.
//   - Python's add_messages fills in missing message ids inside the channel;
//     Go stamps ids at the producers (the graph layer's ensureMessageIDs),
//     so a channel-level id-less write raises InvalidUpdateError instead
//     (the Overwrite path behaves the same in both runtimes — the reducer
//     never sees an Overwrite's inner list, so the id is missing there too).

import (
	"context"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// h mirrors the harness's h(id, text): a human message whose content is its
// id, or the given text override.
func h(id string, text ...string) messages.Message {
	c := id
	if len(text) > 0 {
		c = text[0]
	}
	return messages.Message{Role: messages.RoleHuman, Content: c, ID: id}
}

// a mirrors a(id, text): an AI message, content defaulting to the id when
// the override is empty (Python's `text or id`).
func a(id, text string) messages.Message {
	if text == "" {
		text = id
	}
	return messages.Message{Role: messages.RoleAI, Content: text, ID: id}
}

// entryRow is one (seq, message id, content) row of a write or transcript.
type entryRow struct {
	Seq     int
	ID      string
	Content string
}

func rowsOf(entries []checkpoint.TranscriptEntry) []entryRow {
	out := make([]entryRow, 0, len(entries))
	for _, e := range entries {
		m := e.Value.(messages.Message)
		out = append(out, entryRow{e.Seq, e.MessageID, m.Content})
	}
	return out
}

// thread is one thread in a MemorySaver — the port of the Python harness's
// Thread class: load resolves a stored pointer through GetTranscript, put
// takes the channel's write, calls AfterPut (as a background put would be
// called), then stores the checkpoint.
type thread struct {
	t       *testing.T
	saver   *checkpoint.MemorySaver
	latest  checkpoint.Config
	version int64
}

func newThread(t *testing.T) *thread {
	return &thread{
		t:      t,
		saver:  checkpoint.NewMemorySaver(),
		latest: checkpoint.Config{ThreadID: "t"},
	}
}

func (th *thread) fatalf(format string, args ...any) {
	th.t.Fatalf(format, args...)
}

// load restores the channel from the checkpoint at at (or the latest).
func (th *thread) load(at *checkpoint.Config) *TranscriptChannel {
	cfg := th.latest
	if at != nil {
		cfg = *at
	}
	tup, err := th.saver.GetTuple(context.Background(), cfg)
	if err != nil {
		th.fatalf("GetTuple: %v", err)
	}
	if tup == nil {
		return NewTranscriptChannel().FromCheckpoint(nil).(*TranscriptChannel)
	}
	value, stored := tup.Checkpoint.ChannelValues["messages"]
	if !stored {
		return NewTranscriptChannel().FromCheckpoint(nil).(*TranscriptChannel)
	}
	if ref, ok := checkpoint.AsTranscriptRef(value); ok {
		tr, err := th.saver.GetTranscript(context.Background(), tup.Config, ref)
		if err != nil {
			th.fatalf("GetTranscript: %v", err)
		}
		return NewTranscriptChannel().FromCheckpoint(tr).(*TranscriptChannel)
	}
	return NewTranscriptChannel().FromCheckpoint(value).(*TranscriptChannel)
}

// putLater mirrors put_later: take the channel's checkpoint, call AfterPut
// now (as before a background put), and return what is put plus the save
// function.
func (th *thread) putLater(ch *TranscriptChannel, changed bool, at *checkpoint.Config) (any, func()) {
	parent := th.latest
	if at != nil {
		parent = *at
	}
	tup, err := th.saver.GetTuple(context.Background(), parent)
	if err != nil {
		th.fatalf("GetTuple(parent): %v", err)
	}
	versions := map[string]int64{}
	if tup != nil {
		for k, v := range tup.Checkpoint.ChannelVersions {
			versions[k] = v
		}
	}
	newVersions := map[string]int64{}
	if changed {
		th.version++
		versions["messages"] = th.version
		newVersions["messages"] = th.version
	}
	value, ok := ch.Checkpoint()
	if !ok {
		value = nil
	}
	cp := checkpoint.Checkpoint{
		V:               1,
		ID:              checkpoint.NewID(int(nextTestID.Add(1))),
		ChannelVersions: versions,
	}
	if value != nil {
		cp.ChannelValues = map[string]any{"messages": value}
	}
	if w, ok := value.(checkpoint.TranscriptWrite); ok {
		if err := ch.AfterPut(checkpoint.TranscriptRef{TranscriptID: w.TranscriptID, Head: w.Head}); err != nil {
			th.fatalf("AfterPut: %v", err)
		}
	}
	save := func() {
		cfg, err := th.saver.Put(context.Background(), parent, cp, checkpoint.Metadata{}, newVersions)
		if err != nil {
			th.fatalf("Put: %v", err)
		}
		th.latest = cfg
	}
	return value, save
}

// put mirrors put: put_later then save, and check the thread reads back what
// the channel holds.
func (th *thread) put(ch *TranscriptChannel, changed bool, at *checkpoint.Config) any {
	value, save := th.putLater(ch, changed, at)
	save()
	if got := th.load(nil).value; !reflect.DeepEqual(got, ch.value) {
		th.fatalf("thread reads back %#v, want %#v", got, ch.value)
	}
	return value
}

// step mirrors step: load once, apply one update per superstep to the same
// channel, and put once.
func (th *thread) step(at *checkpoint.Config, supersteps ...[]any) any {
	ch := th.load(at)
	changed := false
	for _, updates := range supersteps {
		c, err := ch.Update(updates)
		if err != nil {
			th.fatalf("Update: %v", err)
		}
		changed = changed || c
	}
	return th.put(ch, changed, at)
}

// read mirrors read: the (message id, content) rows of a transcript.
func (th *thread) read(transcriptID string, head int) []entryRow {
	tr, err := th.saver.GetTranscript(context.Background(), th.latest, checkpoint.TranscriptRef{TranscriptID: transcriptID, Head: head})
	if err != nil {
		th.fatalf("GetTranscript(read): %v", err)
	}
	return rowsOf(tr.Entries)
}

var nextTestID atomic.Int64

// referenceChannel is the BinaryOperatorAggregate(list, add_messages) the
// matrix is checked against.
func referenceChannel() Channel {
	return NewBinaryOperator(Reducer(MessagesReducer))
}

func mustUpdate(t *testing.T, ch Channel, updates []any) bool {
	t.Helper()
	changed, err := ch.Update(updates)
	if err != nil {
		t.Fatalf("Update: %v", err)
	}
	return changed
}

// TestTranscriptMatchesMessagesReducer ports test_matches_add_messages: a
// 13-case matrix run against the messages-reducer BinaryOperator from a new
// thread and from a plain-list thread, three ways — a run per superstep
// ("reload"), a put after every superstep ("sync"), and one put at the end
// ("exit").
func TestTranscriptMatchesMessagesReducer(t *testing.T) {
	type step = []any
	list := func(ms ...messages.Message) []any {
		return []any{ms}
	}
	cases := map[string][]step{
		"append":                      {list(h("h0"), a("a0", "")), list(h("h1")), list(a("a1", ""))},
		"resend unchanged":            {list(h("h0"), a("a0", "")), list(h("h0"), a("a0", ""))},
		"edit":                        {list(h("h0"), a("a0", ""), h("h1")), list(a("a0", "edited"))},
		"edit then append":            {list(h("h0"), a("a0", "")), list(a("a0", "edited"), h("h1"))},
		"remove middle":               {list(h("h0"), a("a0", ""), h("h1")), []any{[]messages.RemoveMessage{messages.RemoveMessage{ID: "a0"}}}},
		"remove last":                 {list(h("h0"), a("a0", "")), []any{[]messages.RemoveMessage{messages.RemoveMessage{ID: "a0"}}}},
		"remove all":                  {list(h("h0"), a("a0", "")), []any{[]messages.MessageUpdate{messages.RemoveMessage{}, h("s", "summary")}}},
		"remove all to empty":         {list(h("h0")), []any{[]messages.MessageUpdate{messages.RemoveMessage{}}}},
		"overwrite":                   {list(h("h0"), a("a0", "")), []any{NewOverwrite([]messages.Message{h("h0"), h("x")})}},
		"overwrite superset":          {list(h("h0")), []any{NewOverwrite([]messages.Message{h("h0"), a("a0", "")})}},
		"overwrite then write in one": {list(h("h0")), []any{NewOverwrite([]messages.Message{h("x")}), []messages.Message{a("ignored", "")}}},
		"several writes in one step":  {list(h("h0")), []any{[]messages.Message{a("a0", "")}}, []any{[]messages.Message{a("a0", "edited")}}},
		"edit, then edit again":       {list(h("h0"), a("a0", ""), h("h1")), []any{[]messages.Message{h("h1", "edited")}}, []any{[]messages.Message{h("h0", "edited")}}},
	}

	names := []string{
		"append", "resend unchanged", "edit", "edit then append",
		"remove middle", "remove last", "remove all", "remove all to empty",
		"overwrite", "overwrite superset", "overwrite then write in one",
		"several writes in one step", "edit, then edit again",
	}
	for _, name := range names {
		for _, plain := range []bool{false, true} {
			for _, puts := range []string{"reload", "sync", "exit"} {
				t.Run(name+"/"+map[bool]string{false: "new thread", true: "plain list"}[plain]+"/"+puts, func(t *testing.T) {
					th := newThread(t)
					if plain {
						fresh := NewTranscriptChannel().FromCheckpoint([]messages.Message{}).(*TranscriptChannel)
						th.put(fresh, true, nil)
					}
					reference := referenceChannel()
					ch := th.load(nil)
					changed := false
					for _, updates := range cases[name] {
						mustUpdate(t, reference, updates)
						if puts == "reload" {
							th.step(nil, updates)
							continue
						}
						if c, err := ch.Update(updates); err != nil {
							t.Fatalf("Update: %v", err)
						} else {
							changed = changed || c
						}
						if puts == "sync" {
							th.put(ch, changed, nil)
							changed = false
						}
					}
					if puts == "exit" {
						th.put(ch, changed, nil)
					}
					got, err := th.load(nil).Get()
					if err != nil {
						t.Fatalf("Get: %v", err)
					}
					want, _ := reference.Get()
					if !reflect.DeepEqual(got, want) {
						t.Fatalf("thread reads %#v, want %#v", got, want)
					}
					tup, err := th.saver.GetTuple(context.Background(), th.latest)
					if err != nil || tup == nil {
						t.Fatalf("GetTuple: %v %v", tup, err)
					}
					stored := tup.Checkpoint.ChannelValues["messages"]
					if plain {
						if _, isRef := checkpoint.AsTranscriptRef(stored); isRef {
							t.Fatalf("plain thread stores a transcript pointer: %#v", stored)
						}
					} else {
						if _, isRef := checkpoint.AsTranscriptRef(stored); !isRef {
							t.Fatalf("transcript thread stores %#v, want a pointer", stored)
						}
					}
				})
			}
		}
	}
}

// TestTranscriptAppendWritesOnlyTheTail ports test_append_writes_only_the_tail.
func TestTranscriptAppendWritesOnlyTheTail(t *testing.T) {
	th := newThread(t)
	first := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}}).(checkpoint.TranscriptWrite)
	if first.Base != 0 || first.Head != 2 || first.ParentTranscriptID != "" {
		t.Fatalf("first write = %+v", first)
	}
	if got := rowsOf(first.Entries); !reflect.DeepEqual(got, []entryRow{{1, "h0", "h0"}, {2, "a0", "a0"}}) {
		t.Fatalf("first entries = %+v", got)
	}

	second := th.step(nil, []any{[]messages.Message{h("h1")}}).(checkpoint.TranscriptWrite)
	if second.TranscriptID != first.TranscriptID {
		t.Fatalf("second write moved to transcript %q", second.TranscriptID)
	}
	if second.Base != 2 || second.Head != 3 || second.ParentTranscriptID != "" {
		t.Fatalf("second write = %+v", second)
	}
	if got := rowsOf(second.Entries); !reflect.DeepEqual(got, []entryRow{{3, "h1", "h1"}}) {
		t.Fatalf("second entries = %+v", got)
	}
}

// TestResendUnchangedMakesAVersionButStoresNothing ports
// test_resend_unchanged_makes_a_version_but_stores_nothing (#10106).
func TestResendUnchangedMakesAVersionButStoresNothing(t *testing.T) {
	th := newThread(t)
	first := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}}).(checkpoint.TranscriptWrite)
	ch := th.load(nil)

	if !mustUpdate(t, ch, []any{[]messages.Message{h("h0"), a("a0", "")}}) {
		t.Fatal("unchanged write must still report changed (#10106)")
	}
	write := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if write.TranscriptID != first.TranscriptID || write.Base != 2 || write.Head != 2 {
		t.Fatalf("write = %+v, want same transcript through 2..2", write)
	}
	if len(write.Entries) != 0 {
		t.Fatalf("unchanged write stored entries: %+v", write.Entries)
	}
}

// TestTranscriptEditForksAtTheEditedMessage ports
// test_edit_forks_at_the_edited_message.
func TestTranscriptEditForksAtTheEditedMessage(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", ""), h("h1"), a("a1", "")}}).(checkpoint.TranscriptWrite)

	edit := th.step(nil, []any{[]messages.Message{a("a0", "edited")}}).(checkpoint.TranscriptWrite)
	if edit.TranscriptID == original.TranscriptID {
		t.Fatal("edit must fork")
	}
	if edit.ParentTranscriptID != original.TranscriptID || edit.ForkSeq != 1 || edit.Base != 1 || edit.Head != 4 {
		t.Fatalf("edit write = %+v", edit)
	}
	if got := rowsOf(edit.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "edited"}, {3, "h1", "h1"}, {4, "a1", "a1"}}) {
		t.Fatalf("edit entries = %+v", got)
	}
	if got := th.read(original.TranscriptID, 4); !reflect.DeepEqual(got, []entryRow{{1, "h0", "h0"}, {2, "a0", "a0"}, {3, "h1", "h1"}, {4, "a1", "a1"}}) {
		t.Fatalf("original transcript reads = %+v", got)
	}
}

// TestTranscriptRemoveForksAndCopiesTheRest ports
// test_remove_forks_and_copies_the_rest.
func TestTranscriptRemoveForksAndCopiesTheRest(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", ""), h("h1"), a("a1", "")}}).(checkpoint.TranscriptWrite)

	remove := th.step(nil, []any{[]messages.RemoveMessage{{ID: "h1"}}}).(checkpoint.TranscriptWrite)
	if remove.ParentTranscriptID != original.TranscriptID || remove.ForkSeq != 2 {
		t.Fatalf("remove write = %+v", remove)
	}
	if got := rowsOf(remove.Entries); !reflect.DeepEqual(got, []entryRow{{3, "a1", "a1"}}) {
		t.Fatalf("remove entries = %+v", got)
	}
}

// TestTranscriptEditBeforeFirstPutRewritesInPlace ports
// test_edit_before_the_first_put_rewrites_in_place.
func TestTranscriptEditBeforeFirstPutRewritesInPlace(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{h("x"), a("y", "")}})
	first, _ := ch.Checkpoint()
	firstID := first.(checkpoint.TranscriptWrite).TranscriptID

	mustUpdate(t, ch, []any{[]messages.Message{a("y", "edited")}})
	write := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if write.TranscriptID != firstID || write.ParentTranscriptID != "" || write.Base != 0 {
		t.Fatalf("write = %+v, want the first transcript from base 0", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{1, "x", "x"}, {2, "y", "edited"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptEditOfAMessageAddedInTheSameRunDoesNotFork ports
// test_edit_of_a_message_added_in_the_same_run_does_not_fork.
func TestTranscriptEditOfAMessageAddedInTheSameRunDoesNotFork(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil,
		[]any{[]messages.Message{a("a0", "draft")}},
		[]any{[]messages.Message{a("a0", "final")}},
	).(checkpoint.TranscriptWrite)
	if write.TranscriptID != original.TranscriptID || write.Base != 1 || write.ParentTranscriptID != "" {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "final"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptTwoEditsInOneRunForkOnce ports
// test_two_edits_in_one_run_fork_once.
func TestTranscriptTwoEditsInOneRunForkOnce(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", ""), h("h1"), a("a1", "")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil,
		[]any{[]messages.Message{a("a0", "edited")}},
		[]any{[]messages.RemoveMessage{{ID: "h1"}}},
	).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != original.TranscriptID || write.ForkSeq != 1 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "edited"}, {3, "a1", "a1"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptPutAfterEveryStepForksOffTheLastPut ports
// test_put_after_every_step_forks_off_the_last_put.
func TestTranscriptPutAfterEveryStepForksOffTheLastPut(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{h("h0"), a("a0", "")}})
	first := th.put(ch, true, nil).(checkpoint.TranscriptWrite)

	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "v2")}})
	second := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if second.ParentTranscriptID != first.TranscriptID || second.ForkSeq != 1 || second.Base != 1 {
		t.Fatalf("second write = %+v", second)
	}
	if got := rowsOf(second.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "v2"}}) {
		t.Fatalf("second entries = %+v", got)
	}

	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "v3")}})
	third := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if third.ParentTranscriptID != second.TranscriptID || third.ForkSeq != 1 {
		t.Fatalf("third write = %+v", third)
	}

	mustUpdate(t, ch, []any{[]messages.Message{h("h1")}})
	fourth := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if fourth.TranscriptID != third.TranscriptID || fourth.Base != 2 || fourth.ParentTranscriptID != "" {
		t.Fatalf("fourth write = %+v", fourth)
	}
	if got := rowsOf(fourth.Entries); !reflect.DeepEqual(got, []entryRow{{3, "h1", "h1"}}) {
		t.Fatalf("fourth entries = %+v", got)
	}
}

// TestTranscriptPutOncePerRunThenForkOffThatPut ports
// test_put_once_per_run_then_fork_off_that_put.
func TestTranscriptPutOncePerRunThenForkOffThatPut(t *testing.T) {
	th := newThread(t)
	first := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}}).(checkpoint.TranscriptWrite)

	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{h("h1", "draft")}})
	mustUpdate(t, ch, []any{[]messages.Message{h("h1", "final")}})
	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "edited")}})
	second := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if second.ParentTranscriptID != first.TranscriptID || second.ForkSeq != 1 {
		t.Fatalf("second write = %+v", second)
	}
	if got := rowsOf(second.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "edited"}, {3, "h1", "final"}}) {
		t.Fatalf("second entries = %+v", got)
	}

	mustUpdate(t, ch, []any{[]messages.Message{h("h1", "edited")}})
	third := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if third.ParentTranscriptID != second.TranscriptID || third.ForkSeq != 2 {
		t.Fatalf("third write = %+v", third)
	}
	if got := rowsOf(third.Entries); !reflect.DeepEqual(got, []entryRow{{3, "h1", "edited"}}) {
		t.Fatalf("third entries = %+v", got)
	}
}

// TestTranscriptAfterPutNeedsTheCurrentPointer ports
// test_after_put_needs_the_current_pointer.
func TestTranscriptAfterPutNeedsTheCurrentPointer(t *testing.T) {
	th := newThread(t)
	th.step(nil, []any{[]messages.Message{h("h0")}})
	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "")}})
	current, _ := ch.Checkpoint()
	w := current.(checkpoint.TranscriptWrite)

	t.Run("wrong head", func(t *testing.T) {
		ch2 := ch.Copy()
		if err := ch2.AfterPut(checkpoint.TranscriptRef{TranscriptID: w.TranscriptID, Head: 1}); err == nil {
			t.Fatal("AfterPut with the wrong head must fail")
		}
	})
	t.Run("wrong transcript id", func(t *testing.T) {
		ch2 := ch.Copy()
		if err := ch2.AfterPut(checkpoint.TranscriptRef{TranscriptID: "other", Head: w.Head}); err == nil {
			t.Fatal("AfterPut with the wrong transcript id must fail")
		}
	})
}

// TestTranscriptOverwriteForksAtFirstDifference ports
// test_overwrite_forks_at_first_difference.
func TestTranscriptOverwriteForksAtFirstDifference(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", ""), h("h1")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil, []any{NewOverwrite([]messages.Message{h("h0"), a("a0", ""), h("x")})}).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != original.TranscriptID || write.ForkSeq != 2 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{3, "x", "x"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptOverwriteWithASupersetAppends ports
// test_overwrite_with_a_superset_appends.
func TestTranscriptOverwriteWithASupersetAppends(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil, []any{NewOverwrite([]messages.Message{h("h0"), a("a0", "")})}).(checkpoint.TranscriptWrite)
	if write.TranscriptID != original.TranscriptID || write.Base != 1 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "a0"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptRemoveAllForksAtZero ports test_remove_all_forks_at_zero.
func TestTranscriptRemoveAllForksAtZero(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil, []any{[]messages.MessageUpdate{messages.RemoveMessage{}, h("s", "summary")}}).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != original.TranscriptID || write.ForkSeq != 0 || write.Base != 0 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{1, "s", "summary"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptRemoveAllThatResendsAPrefixForksAfterIt ports
// test_remove_all_that_resends_a_prefix_forks_after_it.
func TestTranscriptRemoveAllThatResendsAPrefixForksAfterIt(t *testing.T) {
	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), a("a0", ""), h("h1"), a("a1", "")}}).(checkpoint.TranscriptWrite)

	write := th.step(nil, []any{[]messages.MessageUpdate{
		messages.RemoveMessage{}, h("h0"), a("a0", ""), h("s", "summary"),
	}}).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != original.TranscriptID || write.ForkSeq != 2 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{3, "s", "summary"}}) {
		t.Fatalf("entries = %+v", got)
	}
}

// TestTranscriptHasLaterEntriesForksOnceOnFirstChange ports
// test_has_later_entries_forks_once_on_first_change.
func TestTranscriptHasLaterEntriesForksOnceOnFirstChange(t *testing.T) {
	th := newThread(t)
	first := th.step(nil, []any{[]messages.Message{h("h0")}}).(checkpoint.TranscriptWrite)
	atFirst := th.latest
	th.step(nil, []any{[]messages.Message{a("a0", "")}})

	ch := th.load(&atFirst)
	mustUpdate(t, ch, []any{[]messages.Message{h("h0")}})
	if v, _ := ch.Checkpoint(); v.(checkpoint.TranscriptWrite).TranscriptID != first.TranscriptID {
		t.Fatal("an unchanged write on a later-entries head must not fork yet")
	}

	mustUpdate(t, ch, []any{[]messages.Message{h("x")}})
	fork, _ := ch.Checkpoint()
	forkID := fork.(checkpoint.TranscriptWrite).TranscriptID
	mustUpdate(t, ch, []any{[]messages.Message{h("y")}})
	write := th.put(ch, true, &atFirst).(checkpoint.TranscriptWrite)
	if write.TranscriptID != forkID {
		t.Fatalf("write moved to %q, want the fork %q", write.TranscriptID, forkID)
	}
	if write.ParentTranscriptID != first.TranscriptID || write.ForkSeq != 1 || write.Base != 1 {
		t.Fatalf("write = %+v", write)
	}
	if got := rowsOf(write.Entries); !reflect.DeepEqual(got, []entryRow{{2, "x", "x"}, {3, "y", "y"}}) {
		t.Fatalf("entries = %+v", got)
	}
	if got := th.read(first.TranscriptID, 2); !reflect.DeepEqual(got, []entryRow{{1, "h0", "h0"}, {2, "a0", "a0"}}) {
		t.Fatalf("first transcript reads = %+v", got)
	}

	mustUpdate(t, ch, []any{[]messages.Message{h("z")}})
	after := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if after.TranscriptID != forkID || after.Base != 3 || after.ParentTranscriptID != "" {
		t.Fatalf("after write = %+v", after)
	}
}

// TestTranscriptHasLaterEntriesSurviveAPutWithoutChanges ports
// test_has_later_entries_survive_a_put_without_changes.
func TestTranscriptHasLaterEntriesSurviveAPutWithoutChanges(t *testing.T) {
	th := newThread(t)
	first := th.step(nil, []any{[]messages.Message{h("h0")}}).(checkpoint.TranscriptWrite)
	atFirst := th.latest
	th.step(nil, []any{[]messages.Message{a("a0", "")}})

	ch := th.load(&atFirst)
	th.put(ch, false, &atFirst)
	mustUpdate(t, ch, []any{[]messages.Message{h("x")}})
	write := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != first.TranscriptID || write.ForkSeq != 1 {
		t.Fatalf("write = %+v", write)
	}
}

// TestTranscriptFullListWriteBackStoresOnlyTheTail ports
// test_list_changed_in_place_and_written_back_is_saved (adapted: Go writes
// the whole list back as an ordinary write — there is no in-place append).
func TestTranscriptFullListWriteBackStoresOnlyTheTail(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	base := listOf(ch)
	mustUpdate(t, ch, []any{append(base, h("h0"))})
	th.put(ch, true, nil)

	ch = th.load(nil)
	base = listOf(ch)
	mustUpdate(t, ch, []any{append(base, a("a0", ""))})
	write := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if gotRows := rowsOf(write.Entries); !reflect.DeepEqual(gotRows, []entryRow{{2, "a0", "a0"}}) {
		t.Fatalf("entries = %+v, want only the tail", gotRows)
	}
}

// TestTranscriptCheckpointCarriesTheListAsLastWritten ports
// test_change_in_place_before_the_put_runs_is_not_stored (adapted: the
// write taken now must be stable across a later update, so an async put
// serializing later still stores what was written at take time).
func TestTranscriptCheckpointCarriesTheListAsLastWritten(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{h("h0"), a("a0", "")}})
	write, save := th.putLater(ch, true, nil)

	// A later write must not alter what the taken put stores.
	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "edited")}})
	save()
	if got := th.read(write.(checkpoint.TranscriptWrite).TranscriptID, 2); !reflect.DeepEqual(got, []entryRow{{1, "h0", "h0"}, {2, "a0", "a0"}}) {
		t.Fatalf("stored transcript = %+v", got)
	}
}

// TestTranscriptDeferredPutThenWrittenBackForks ports
// test_change_in_place_before_the_put_runs_then_written_back_forks (adapted:
// the write-back is an ordinary modified-message write).
func TestTranscriptDeferredPutThenWrittenBackForks(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	mustUpdate(t, ch, []any{[]messages.Message{h("h0"), a("a0", "")}})
	first, save := th.putLater(ch, true, nil)

	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "edited")}})
	save()
	second := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if second.ParentTranscriptID != first.(checkpoint.TranscriptWrite).TranscriptID || second.ForkSeq != 1 {
		t.Fatalf("second write = %+v", second)
	}
	if got := rowsOf(second.Entries); !reflect.DeepEqual(got, []entryRow{{2, "a0", "edited"}}) {
		t.Fatalf("second entries = %+v", got)
	}
	if got := th.read(first.(checkpoint.TranscriptWrite).TranscriptID, 2); !reflect.DeepEqual(got, []entryRow{{1, "h0", "h0"}, {2, "a0", "a0"}}) {
		t.Fatalf("first transcript reads = %+v", got)
	}
}

// TestTranscriptCopyDoesNotChangeTheOriginal ports
// test_copy_does_not_change_the_original (minus its in-place tail, which has
// no Go counterpart — see the file doc comment).
func TestTranscriptCopyDoesNotChangeTheOriginal(t *testing.T) {
	th := newThread(t)
	th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}})
	ch := th.load(nil)
	before, _ := ch.Checkpoint()

	copied := ch.Copy()
	mustUpdate(t, copied, []any{[]messages.RemoveMessage{{ID: "a0"}}})
	mustUpdate(t, copied, []any{[]messages.Message{h("h1")}})
	after, _ := ch.Checkpoint()
	if !reflect.DeepEqual(before, after) {
		t.Fatalf("original changed: before %+v, after %+v", before, after)
	}
}

// TestTranscriptCopyContinuesLikeTheOriginal ports
// test_copy_continues_like_the_original.
func TestTranscriptCopyContinuesLikeTheOriginal(t *testing.T) {
	th := newThread(t)
	th.step(nil, []any{[]messages.Message{h("h0")}})
	atFirst := th.latest
	th.step(nil, []any{[]messages.Message{a("a0", "")}})

	// Python's written() projects everything but the fork's own transcript
	// id: each fork mints a fresh one. A plain thread's checkpoint is the
	// list itself and passes through.
	describe := func(v any, ok bool) any {
		if !ok {
			return nil
		}
		if msgs, isList := v.([]messages.Message); isList {
			return msgs
		}
		w := v.(checkpoint.TranscriptWrite)
		return struct {
			Base    int
			Head    int
			Entries []entryRow
			Parent  string
			ForkSeq int
		}{w.Base, w.Head, rowsOf(w.Entries), w.ParentTranscriptID, w.ForkSeq}
	}
	for name, ch := range map[string]*TranscriptChannel{
		"plain":     NewTranscriptChannel().FromCheckpoint([]messages.Message{h("h0")}).(*TranscriptChannel),
		"at first":  th.load(&atFirst),
		"at latest": th.load(nil),
	} {
		t.Run(name, func(t *testing.T) {
			copied := ch.Copy()
			mustUpdate(t, ch, []any{[]messages.Message{h("x")}})
			mustUpdate(t, copied, []any{[]messages.Message{h("x")}})
			got := describe(ch.Checkpoint())
			want := describe(copied.Checkpoint())
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("copy checkpoint = %#v, want %#v", want, got)
			}
		})
	}
}

// TestTranscriptPlainListThreadStaysPlain ports
// test_plain_list_thread_stays_plain and test_plain_list_thread_updates_like_add_messages.
func TestTranscriptPlainListThreadStaysPlain(t *testing.T) {
	th := newThread(t)
	fresh := NewTranscriptChannel().FromCheckpoint([]messages.Message{h("h0")}).(*TranscriptChannel)
	th.put(fresh, true, nil)

	got := th.step(nil, []any{[]messages.Message{a("a0", "")}}).([]messages.Message)
	if !reflect.DeepEqual(got, []messages.Message{h("h0"), a("a0", "")}) {
		t.Fatalf("after append = %#v", got)
	}
	got = th.step(nil, []any{[]messages.Message{a("a0", "edited")}}).([]messages.Message)
	if !reflect.DeepEqual(got, []messages.Message{h("h0"), a("a0", "edited")}) {
		t.Fatalf("after edit = %#v", got)
	}
	got = th.step(nil, []any{NewOverwrite([]messages.Message{h("x")})}).([]messages.Message)
	if !reflect.DeepEqual(got, []messages.Message{h("x")}) {
		t.Fatalf("after overwrite = %#v", got)
	}
}

func TestTranscriptPlainListThreadUpdatesLikeMessagesReducer(t *testing.T) {
	ch := NewTranscriptChannel().FromCheckpoint([]messages.Message{h("h0")}).(*TranscriptChannel)
	if !mustUpdate(t, ch, []any{[]messages.Message{h("h0")}}) {
		t.Fatal("expected changed")
	}
	// An Overwrite can carry an id-less message on a plain thread (the plain
	// path skips the transcript's id rule, Python parity).
	if !mustUpdate(t, ch, []any{NewOverwrite([]messages.Message{{Role: messages.RoleHuman, Content: "no id"}})}) {
		t.Fatal("expected changed")
	}
	v, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("plain checkpoint missing")
	}
	if !reflect.DeepEqual(v.([]messages.Message), []messages.Message{{Role: messages.RoleHuman, Content: "no id"}}) {
		t.Fatalf("plain checkpoint = %#v", v)
	}
}

// TestTranscriptDeltaSnapshotLoadsAsAPlainList ports
// test_delta_channel_snapshot_loads_as_a_plain_list.
func TestTranscriptDeltaSnapshotLoadsAsAPlainList(t *testing.T) {
	ch := NewTranscriptChannel().FromCheckpoint(
		map[string]any{"type": deltaSnapshotType, "value": []messages.Message{h("h0")}},
	).(*TranscriptChannel)
	mustUpdate(t, ch, []any{[]messages.Message{a("a0", "")}})
	v, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint missing")
	}
	if !reflect.DeepEqual(v.([]messages.Message), []messages.Message{h("h0"), a("a0", "")}) {
		t.Fatalf("snapshot-loaded thread checkpoint = %#v", v)
	}
}

// TestTranscriptEntryIDsFollowMessages ports
// test_message_without_id_gets_one_from_add_messages (adapted: Go stamps ids
// at the producers, so the harness writes pre-stamped messages and checks the
// entries carry them).
// TestTranscriptFreshChannelIsAvailableWithEmptyList ports Python's
// transcript.py is_available/get (1.3.3: is_available() unconditionally True,
// get() returns the initial empty list): a fresh channel is available with an
// empty list from construction — never ErrEmptyChannel — so a fresh thread's
// state values carry `messages: []` instead of omitting the channel until its
// first write. Checkpoint still omits the channel (Python's MISSING) until a
// write mints the transcript, and a refused restore stays unavailable.
func TestTranscriptFreshChannelIsAvailableWithEmptyList(t *testing.T) {
	fresh := NewTranscriptChannel()
	if !fresh.IsAvailable() {
		t.Fatal("fresh TranscriptChannel.IsAvailable() = false, want true")
	}
	got, err := fresh.Get()
	if err != nil {
		t.Fatalf("fresh TranscriptChannel.Get() error = %v, want nil", err)
	}
	msgs, ok := got.([]messages.Message)
	if !ok || len(msgs) != 0 {
		t.Fatalf("fresh TranscriptChannel.Get() = %#v, want an empty message list", got)
	}
	if _, ok := fresh.Checkpoint(); ok {
		t.Fatal("fresh TranscriptChannel.Checkpoint() must omit the channel (Python MISSING)")
	}

	// Restored from MISSING (a fresh thread) it stays available-empty, like
	// Python's from_checkpoint(MISSING) leaving the initial [] in place.
	restored, ok := NewTranscriptChannel().FromCheckpoint(nil).(*TranscriptChannel)
	if !ok {
		t.Fatal("FromCheckpoint(nil) did not return a TranscriptChannel")
	}
	if !restored.IsAvailable() {
		t.Fatal("restored-from-MISSING TranscriptChannel.IsAvailable() = false, want true")
	}
	if v, gerr := restored.Get(); gerr != nil || !reflect.DeepEqual(v.([]messages.Message), []messages.Message{}) {
		t.Fatalf("restored-from-MISSING TranscriptChannel.Get() = %#v (err %v), want []", v, gerr)
	}

	// A first write behaves as before: the empty list is the seed.
	if !mustUpdate(t, fresh, []any{[]messages.Message{h("h0")}}) {
		t.Fatal("first write must report changed")
	}
	if v, _ := fresh.Get(); !reflect.DeepEqual(v.([]messages.Message), []messages.Message{h("h0")}) {
		t.Fatalf("value after the first write = %#v, want [h0]", v)
	}
}

// TestTranscriptFreshThreadChannelIsAvailableWithEmptyList drives the same
// rule through the harness's thread (the from-MISSING restore a fresh thread
// performs): the channel reads as an empty list, which is what puts
// `messages: []` into a fresh thread's state values — the executor's
// snapshot includes every channel whose Get succeeds — instead of omitting
// the key until the first write.
func TestTranscriptFreshThreadChannelIsAvailableWithEmptyList(t *testing.T) {
	th := newThread(t)
	ch := th.load(nil)
	if !ch.IsAvailable() {
		t.Fatal("fresh thread's TranscriptChannel.IsAvailable() = false, want true")
	}
	v, err := ch.Get()
	if err != nil {
		t.Fatalf("fresh thread's TranscriptChannel.Get() error = %v, want nil", err)
	}
	if msgs, ok := v.([]messages.Message); !ok || len(msgs) != 0 {
		t.Fatalf("fresh thread's messages value = %#v, want []", v)
	}
}

func TestTranscriptEntryIDsFollowMessages(t *testing.T) {
	ch := NewTranscriptChannel()
	stamped := []messages.Message{
		{Role: messages.RoleHuman, Content: "one", ID: "u1"},
		{Role: messages.RoleHuman, Content: "two", ID: "u2"},
	}
	mustUpdate(t, ch, []any{stamped})
	w, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint missing")
	}
	entries := w.(checkpoint.TranscriptWrite).Entries
	if len(entries) != 2 {
		t.Fatalf("entries = %+v", entries)
	}
	for i, e := range entries {
		if e.MessageID != stamped[i].ID || e.MessageID == "" {
			t.Fatalf("entry %d message id = %q, want %q", i, e.MessageID, stamped[i].ID)
		}
	}
}

// TestTranscriptMessageWithoutIDRaises ports test_message_without_id_raises
// (all four variants; the Overwrite variants match Python exactly, the list
// variants encode Go's producer-side stamping).
func TestTranscriptMessageWithoutIDRaises(t *testing.T) {
	cases := map[string][]any{
		"no id":                 {NewOverwrite([]messages.Message{{Role: messages.RoleHuman, Content: "no id"}})},
		"no id after the first": {NewOverwrite([]messages.Message{h("ok"), {Role: messages.RoleHuman, Content: "no id"}})},
		"empty id":              {[]messages.Message{{Role: messages.RoleHuman, Content: "empty id"}}},
		"not a message":         {NewOverwrite(map[string]any{"role": "user", "content": "not a message", "id": "d"})},
	}
	for name, update := range cases {
		t.Run(name, func(t *testing.T) {
			ch := NewTranscriptChannel()
			_, err := ch.Update(update)
			if err == nil {
				t.Fatal("update must fail")
			}
			var inv *InvalidUpdateError
			if name == "not a message" {
				// The Overwrite payload is not a message list at all; the
				// reducer rejects it before the id rule could.
				return
			}
			if !asInvalidUpdate(err, &inv) || !strings.Contains(err.Error(), "non-empty string id") {
				t.Fatalf("error = %v, want an invalid-update error about ids", err)
			}
			// Python asserts get() == [] (its channel holds an initial empty
			// list; a failed update leaves it untouched) — mirrored here
			// since the channel is available from construction.
			if v, gerr := ch.Get(); gerr != nil || !reflect.DeepEqual(v.([]messages.Message), []messages.Message{}) {
				t.Fatalf("Get after a failed update = %#v (err %v), want []", v, gerr)
			}
			if _, ok := ch.Checkpoint(); ok {
				t.Fatal("checkpoint must stay missing after a failed update")
			}
		})
	}
}

// TestTranscriptOverwriteWithNonListRaises ports
// test_overwrite_with_a_non_list_raises.
func TestTranscriptOverwriteWithNonListRaises(t *testing.T) {
	th := newThread(t)
	th.step(nil, []any{[]messages.Message{h("h0")}})
	ch := th.load(nil)
	_, err := ch.Update([]any{NewOverwrite(h("x"))})
	if err == nil || !strings.Contains(err.Error(), "needs a list") {
		t.Fatalf("error = %v, want a needs-a-list error", err)
	}
	if got, _ := ch.Get(); !reflect.DeepEqual(got.([]messages.Message), []messages.Message{h("h0")}) {
		t.Fatalf("value after the failed overwrite = %#v", got)
	}
}

// TestTranscriptTwoOverwritesInOneStepRaise ports
// test_two_overwrites_in_one_step_raise.
func TestTranscriptTwoOverwritesInOneStepRaise(t *testing.T) {
	ch := NewTranscriptChannel()
	_, err := ch.Update([]any{
		NewOverwrite([]messages.Message{h("x")}),
		NewOverwrite([]messages.Message{h("y")}),
	})
	if err == nil || !strings.Contains(err.Error(), "one Overwrite") {
		t.Fatalf("error = %v, want a one-Overwrite error", err)
	}
}

// TestTranscriptBarePointerIsRefused ports test_bare_pointer_is_refused.
func TestTranscriptBarePointerIsRefused(t *testing.T) {
	ch := NewTranscriptChannel().FromCheckpoint(checkpoint.TranscriptRef{TranscriptID: "t", Head: 0}).(*TranscriptChannel)
	if _, err := ch.Get(); err == nil || !strings.Contains(err.Error(), "GetTranscript") {
		t.Fatalf("Get error = %v, want the get-transcript refusal", err)
	}
	if _, err := ch.Update([]any{[]messages.Message{h("x")}}); err == nil {
		t.Fatal("Update on a refused channel must fail")
	}
	if _, ok := ch.Checkpoint(); ok {
		t.Fatal("Checkpoint on a refused channel must omit itself")
	}
}

// TestTranscriptUnknownCheckpointValueIsRefused ports
// test_unknown_checkpoint_value_is_refused.
func TestTranscriptUnknownCheckpointValueIsRefused(t *testing.T) {
	ch := NewTranscriptChannel().FromCheckpoint(map[string]any{"messages": []any{}}).(*TranscriptChannel)
	if _, err := ch.Get(); err == nil || !strings.Contains(err.Error(), "cannot restore from") {
		t.Fatalf("Get error = %v, want the cannot-restore refusal", err)
	}
}

// TestTranscriptWriteThatUndoesAChangeRestoresTheList ports
// test_write_that_undoes_an_in_place_change_restores_the_list (adapted: the
// undo is an ordinary equal-content write of the popped message).
func TestTranscriptWriteThatUndoesAChangeRestoresTheList(t *testing.T) {
	th := newThread(t)
	th.step(nil, []any{[]messages.Message{h("h0"), a("a0", "")}})
	ch := th.load(nil)
	// The undo write: the list without the last message.
	mustUpdate(t, ch, []any{[]messages.Message{h("h0")}})
	mustUpdate(t, ch, []any{[]messages.Message{h("h0"), a("a0", "")}})
	got, _ := ch.Get()
	if !reflect.DeepEqual(got.([]messages.Message), []messages.Message{h("h0"), a("a0", "")}) {
		t.Fatalf("value = %#v", got)
	}
	write, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint missing")
	}
	if entries := write.(checkpoint.TranscriptWrite).Entries; len(entries) != 0 {
		t.Fatalf("entries = %+v, want none", entries)
	}
}

// TestTranscriptEditedMessageWrittenBackForks ports
// test_message_edited_in_place_and_written_back_forks and
// test_message_changed_inside_a_field_and_written_back_forks (adapted: the
// edit is an ordinary modified-copy write; the tool_calls field change is the
// same shape).
func TestTranscriptEditedMessageWrittenBackForks(t *testing.T) {
	calls := []messages.ToolCall{{ID: "c1", Name: "search"}, {ID: "c2", Name: "delete"}}
	originalMsg := messages.Message{Role: messages.RoleAI, Content: "a0", ID: "a0", ToolCalls: calls}

	th := newThread(t)
	original := th.step(nil, []any{[]messages.Message{h("h0"), originalMsg}}).(checkpoint.TranscriptWrite)

	ch := th.load(nil)
	edited := a("a0", "")
	edited.ToolCalls = calls[:1]
	mustUpdate(t, ch, []any{[]messages.Message{edited, {Role: messages.RoleTool, Content: "rejected", ToolCallID: "c2", ID: "t0"}}})
	write := th.put(ch, true, nil).(checkpoint.TranscriptWrite)
	if write.ParentTranscriptID != original.TranscriptID || write.ForkSeq != 1 {
		t.Fatalf("write = %+v", write)
	}
	ids := []string{}
	for _, e := range write.Entries {
		ids = append(ids, e.MessageID)
	}
	if !reflect.DeepEqual(ids, []string{"a0", "t0"}) {
		t.Fatalf("entry ids = %v", ids)
	}
	if got := write.Entries[0].Value.(messages.Message).ToolCalls; len(got) != 1 || got[0].ID != "c1" {
		t.Fatalf("stored tool calls = %+v", got)
	}
}

// --- small helpers ---

// listOf reads a channel's message list, tolerating an empty channel.
func listOf(ch *TranscriptChannel) []messages.Message {
	v, _ := ch.Get()
	msgs, _ := v.([]messages.Message)
	return msgs
}

func asInvalidUpdate(err error, target **InvalidUpdateError) bool {
	inv, ok := err.(*InvalidUpdateError)
	if ok {
		*target = inv
	}
	return ok
}

// --- search text (#10282, Python test_entries_carry_search_text) ---

// searchTextOf updates ch with msgs and returns the search text of every
// entry its checkpoint write carries.
func searchTextOf(t *testing.T, ch *TranscriptChannel, msgs []messages.Message) []string {
	t.Helper()
	if _, err := ch.Update([]any{msgs}); err != nil {
		t.Fatalf("update: %v", err)
	}
	v, ok := ch.Checkpoint()
	if !ok {
		t.Fatal("checkpoint: no write")
	}
	w, ok := checkpoint.AsTranscriptWrite(v)
	if !ok {
		t.Fatalf("checkpoint: %T, not a transcript write", v)
	}
	out := make([]string, 0, len(w.Entries))
	for _, e := range w.Entries {
		out = append(out, e.SearchText)
	}
	return out
}

func TestTranscriptEntriesCarrySearchText(t *testing.T) {
	// Python builds AIMessage([{"type": "text", "text": "found it"}], ...):
	// block-list content with no plain-string content.
	withToolCall := messages.Message{Role: messages.RoleAI, ID: "a"}
	withToolCall.ContentBlocks = []messages.ContentBlock{
		messages.TextBlock{Text: "found it"},
	}
	withToolCall.ToolCalls = []messages.ToolCall{{
		ID: "c1", Name: "search", Args: map[string]any{"q": "x"},
	}}
	msgs := []messages.Message{
		h("h", "find the invoice"),
		withToolCall,
		{Role: messages.RoleTool, Content: "raw rows", ID: "t", ToolCallID: "c1"},
	}

	// Default: a human or AI message's text; tool output stays out.
	got := searchTextOf(t, NewTranscriptChannel(), msgs)
	want := []string{"find the invoice", "found it", ""}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("default search text = %v, want %v", got, want)
	}

	// search_text=None searches nothing.
	got = searchTextOf(t, NewTranscriptChannelWithSearchText(nil), msgs)
	want = []string{"", "", ""}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("nil search text = %v, want %v", got, want)
	}

	// A custom picker rides Copy and FromCheckpoint.
	upper := NewTranscriptChannelWithSearchText(func(m any) string {
		return m.(messages.Message).ID // case kept: the ids are lowercase here
	})
	got = searchTextOf(t, upper.Copy(), msgs)
	want = []string{"h", "a", "t"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("copy search text = %v, want %v", got, want)
	}
	got = searchTextOf(t, upper.FromCheckpoint(nil).(*TranscriptChannel), msgs)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("from-checkpoint search text = %v, want %v", got, want)
	}
}

// Python's test_equal_compares_search_text has no Go counterpart: Go has no
// channel __eq__ and no re-evaluated annotations (see the TranscriptChannel
// doc note), so schemas cannot disagree on search_text the way Python's can.

// TestTranscriptEmptyWriteOnANewThreadMakesNoVersion ports the #10221 rule
// behind test_a_new_thread_whose_first_write_is_empty_writes_a_transcript:
// a reduce to an empty list with nothing stored reports no change, so the
// channel gets no version and a load has no history to replay. The same
// write on a plain thread still counts (plain threads have no transcript to
// start).
func TestTranscriptEmptyWriteOnANewThreadMakesNoVersion(t *testing.T) {
	ch := NewTranscriptChannel()
	changed, err := ch.Update([]any{[]messages.Message{}})
	if err != nil {
		t.Fatalf("update: %v", err)
	}
	if changed {
		t.Fatal("empty write on a new thread reported changed, want false")
	}
	if _, ok := ch.Checkpoint(); ok {
		t.Fatal("checkpoint after an empty write, want none")
	}

	plain := NewTranscriptChannel().FromCheckpoint([]messages.Message{}).(*TranscriptChannel)
	changed, err = plain.Update([]any{[]messages.Message{}})
	if err != nil {
		t.Fatalf("plain update: %v", err)
	}
	if !changed {
		t.Fatal("empty write on a plain thread reported unchanged, want true")
	}
}
