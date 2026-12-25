package channels

import (
	"fmt"
	"reflect"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
)

// TranscriptChannel mirrors Python's
// `langgraph.channels.transcript.TranscriptChannel` (beta, PRs #10089,
// #10097, #10106, #10109): a message list stored as an append-only
// transcript through the saver's transcript API instead of writing the whole
// list into every checkpoint.
//
// !!! warning "Beta"
//
//	TranscriptChannel is in beta and its API may change in future
//	releases. It needs a checkpointer that implements GetTranscript — in
//	this repo only checkpoint.MemorySaver does; sqlite/postgres/redis
//	refuse (checkpoint.ErrTranscriptNotSupported), and a graph using the
//	channel with them fails at its first checkpoint write when the serde
//	registry rejects the TranscriptWrite, mirroring Python's serializer
//	TypeError (#10097).
//
//	Export status: Python keeps TranscriptChannel UNEXPORTED from
//	`langgraph.channels.__init__` (`__all__` omits it; beta). Go has no
//	`__all__`, so the type is exported from this package — but it is
//	deliberately not registered anywhere (no graph-state helper, no
//	documentation listing it as a supported default), mirroring Python's
//	unexported beta status.
//
// Nodes see the same list as with the messages reducer (Python's
// add_messages): updates go through MessagesReducer, and an Overwrite
// replaces the list. The checkpoint keeps only a pointer
// (checkpoint.TranscriptRef: transcript id + head), and each message is
// written once, as one entry of the transcript:
//
//		checkpoint.TranscriptEntry{Seq, MessageID, Value}
//
//	  - Seq is the message's 1-based position in the list, so entries 1..head
//	    are the list at that checkpoint.
//	  - MessageID is the message's ID. Divergence from Python: Python's
//	    add_messages fills in a missing id inside the channel; Go stamps ids at
//	    the producers (the graph layer's ensureMessageIDs — the established
//	    repo pattern, #9275/#9772), so a message that reaches this channel
//	    without a non-empty string id — which only an Overwrite allows past
//	    the producers — raises InvalidUpdateError. Through a graph, the
//	    observable behavior matches Python: an input or node message written
//	    without an id gets one before it is applied and saved.
//	  - Value is the message as it was last written or loaded.
//
// Entries up to the head of the checkpoint the channel was loaded from, or
// last handed to the saver's put (see AfterPut), are stored. After each
// update the channel compares the new list with its entries by position, and
// at the first difference, index k:
//
//   - No difference: nothing new is stored, but the write still makes a new
//     version (#10106 — Update reports changed for every non-empty write, as
//     the messages-reducer BinaryOperator does, so a resent message still
//     returns state and emits a values chunk).
//   - k at or past the stored head (appends, and edits of messages added
//     since the last save): nothing stored changes, so the next checkpoint
//     appends the entries past the stored head to the same transcript.
//   - k below the stored head: a new transcript forks off the stored one,
//     sharing its first k entries, and the rest of the list is copied into it
//     with the same MessageIDs. An edit, a RemoveMessage, a remove-all or an
//     Overwrite that changes stored messages forks.
//   - The stored head has later entries (HasLaterEntries — the thread was
//     loaded from an earlier checkpoint): an append forks too, at the stored
//     head.
//
// A thread whose checkpoint holds a plain list, or a DeltaChannel snapshot,
// keeps behaving like plain message-list state for its whole life and never
// writes a transcript.
//
// Each entry carries the text thread search should match for its message
// (#10282, langgraph 1.3.6): by default a human or AI message's text (so
// tool output and tool-call arguments stay out); NewTranscriptChannel's
// searchText option chooses per entry (return "" to leave one out), and nil
// searches nothing (Python's search_text=None). The graph layer has no
// channel-equality check like Python's __eq__ (which treats two inline
// lambdas as equal because re-evaluated annotations rebuild them); Go's
// channelProtos map is built once per compiled graph, so schemas cannot
// disagree the way Python's can.
//
// Divergence from Python — in-place edits and deep copies: Python keeps a
// deep copy of each message as it was last written (nodes can mutate message
// objects in place, including before a background put serializes them) and
// compares written messages against those copies, storing the copies into
// entries. Go's messages.Message values are copied on assignment and the
// graph contract forbids mutating the state a node receives, so there is no
// aliasing to defend against: the stored value IS the last-written value,
// the deep-copy machinery (_copies/_log/_recorded) has no Go counterpart,
// and the "message that cannot be compared counts as changed" rule (NumPy
// fields) is unreachable — reflect.DeepEqual always yields a verdict.
//
// Runs that overlap on one thread each keep their own messages (#10109):
// when two runs load the same messages and both append to them, the run
// whose save comes second moves its appends to a new transcript forked off
// the shared one (the graph layer's transcriptForks, wrapping the saver's
// put) and goes on. The channels never learn of the fork.
type TranscriptChannel struct {
	// value is the list nodes see: []messages.Message for a transcript
	// thread, or whatever plain list the thread carries (plain mode /
	// migration). It doubles as Python's _value and _log — Go has no
	// in-place mutation to track, so "as last written" and "what nodes see"
	// are the same slice contents.
	value any
	// plain marks a thread whose checkpoint held a plain list: it stays a
	// plain list for its whole life and never writes a transcript.
	plain bool
	// transcriptID is the transcript this thread appends to; "" is Python's
	// None (nothing written yet).
	transcriptID string
	// savedID is the transcript the last handed-to-put checkpoint pointed
	// at; "" until the first AfterPut.
	savedID string
	// base is how many entries of value (1..base) are already stored — in
	// transcriptID, or in savedID when the channel has forked since the
	// last save.
	base int
	// hasLaterEntries is the loaded Transcript.HasLaterEntries: the stored
	// transcript holds entries above the loaded head, so the first change
	// forks.
	hasLaterEntries bool
	// restoreErr holds the refusal Python raises as a TypeError straight
	// from from_checkpoint (a bare TranscriptRef, or an unknown checkpoint
	// value). Go's Channel.FromCheckpoint cannot return an error, so the
	// refusal surfaces from Get/Update/Checkpoint on the restored channel.
	restoreErr error
	// searchText chooses each entry's search text (Python's _search_text,
	// #10282): nil searches nothing (Python's search_text=None), and the
	// default is messageText. Carried by Copy and FromCheckpoint.
	searchText func(any) string
}

// messageText is the default search text: a human or AI message's text, and
// "" for anything else (Python's _message_text, where `.text or None`
// collapses empty text to None — Go's empty string carries that None).
func messageText(m any) string {
	msg, ok := m.(messages.Message)
	if !ok {
		return ""
	}
	if msg.Role != messages.RoleHuman && msg.Role != messages.RoleAI {
		return ""
	}
	return messages.Text(msg)
}

// NewTranscriptChannel returns the beta TranscriptChannel prototype with the
// default per-entry search text (a human or AI message's text). See the
// type's doc comment for the beta and export-status notes. Like Python, a
// fresh channel already holds an empty list: is_available() is
// unconditionally true and get() returns [] (transcript.py:228-229), so the
// channel is part of a fresh thread's state values instead of being omitted
// until its first write.
func NewTranscriptChannel() *TranscriptChannel {
	return newTranscriptChannel(messageText)
}

// NewTranscriptChannelWithSearchText returns the beta TranscriptChannel
// prototype with a custom per-entry search text (Python's
// `TranscriptChannel(typ, *, search_text=...)`, #10282): searchText is
// called with each stored message and its return value is stored as the
// entry's search text; nil searches nothing (Python's search_text=None, so
// every entry is left out of thread search).
func NewTranscriptChannelWithSearchText(searchText func(any) string) *TranscriptChannel {
	return newTranscriptChannel(searchText)
}

// newTranscriptChannel builds the prototype with searchText's empty-list
// initialization.
func newTranscriptChannel(searchText func(any) string) *TranscriptChannel {
	return &TranscriptChannel{value: []messages.Message{}, searchText: searchText}
}

// IsTranscript reports whether ch is a *TranscriptChannel. The graph layer
// uses it for the restore hydration (a stored pointer must be read through
// the saver's GetTranscript) and for message-id stamping (Python
// #10097: ensure_message_ids treats the channel like an add_messages
// channel).
func IsTranscript(ch Channel) bool {
	_, ok := ch.(*TranscriptChannel)
	return ok
}

// AsTranscript unwraps ch as a *TranscriptChannel, returning (ch, true) if
// it is one.
func AsTranscript(ch Channel) (*TranscriptChannel, bool) {
	t, ok := ch.(*TranscriptChannel)
	return t, ok
}

// Update applies a whole superstep's writes for this key. It mirrors Python's
// TranscriptChannel.update: the writes fold through MessagesReducer the way
// BinaryOperatorAggregate(add_messages) reduces (one Overwrite per
// super-step replaces the list; a second is an InvalidUpdateError), and the
// changed report is TRUE for every non-empty write (#10106), including one
// that leaves the list as it was.
func (c *TranscriptChannel) Update(values []any) (bool, error) {
	if c.restoreErr != nil {
		return false, c.restoreErr
	}
	if len(values) == 0 {
		return false, nil
	}
	newV, err := c.reduce(values)
	if err != nil {
		return false, err
	}
	if c.plain {
		// A plain-list thread updates like the plain messages state and
		// never writes a transcript (Python: `if self._plain: self._value
		// = new; return True`).
		c.value = newV
		return true, nil
	}
	msgs, ok := newV.([]messages.Message)
	if !ok {
		return false, &InvalidUpdateError{
			Channel: "Transcript",
			Reason:  fmt.Sprintf("needs a list of messages, got %T", newV),
		}
	}
	if len(msgs) == 0 && c.transcriptID == "" {
		// Still empty with nothing stored: no version, so a load has no
		// history to replay (#10221) — and a new TranscriptChannel thread
		// whose replay finds no messages still starts a transcript on its
		// first non-empty write.
		return false, nil
	}
	k := c.firstChange(msgs)
	if k < 0 {
		// No difference from the list as last written: nothing stored
		// changes, but the write still makes a new version (#10106).
		c.value = msgs
		return true, nil
	}
	for i := k; i < len(msgs); i++ {
		if msgs[i].ID == "" {
			return false, &InvalidUpdateError{
				Channel: "Transcript",
				Reason: fmt.Sprintf(
					"needs a non-empty string id on every message, got %+v", msgs[i]),
			}
		}
	}
	if k < c.base || (c.hasLaterEntries && c.transcriptID == c.savedID) {
		// Fork: the change touches stored entries (k below the stored head),
		// or the stored transcript has later entries the loaded head hides.
		// The fork shares the first min(k, base) entries.
		c.transcriptID = newTranscriptID()
		c.base = min(k, c.base)
	} else if c.transcriptID == "" {
		c.transcriptID = newTranscriptID()
	}
	c.value = msgs
	return true, nil
}

// reduce folds one step's writes the way Python's _reduce applies
// add_messages: left-to-right over MessagesReducer, with a single Overwrite
// replacing the accumulated value outright (and skipping the writes after
// it). Python's channel reaches the reducer with `_value` as the seed —
// the initial empty list on the first write, which MessagesReducer treats
// as an empty existing side.
func (c *TranscriptChannel) reduce(values []any) (any, error) {
	value := c.value
	seenOverwrite := false
	for _, v := range values {
		if ow, ok := AsOverwrite(v); ok {
			if seenOverwrite {
				return nil, &InvalidUpdateError{
					Channel: "Transcript",
					Reason:  "can receive only one Overwrite value per super-step",
				}
			}
			value = ow
			seenOverwrite = true
			continue
		}
		if !seenOverwrite {
			next, err := MessagesReducer(value, v)
			if err != nil {
				return nil, err
			}
			value = next
		}
	}
	return value, nil
}

// firstChange returns the index of the first position where next differs
// from the list as last written, or -1 when there is none (Python's
// _first_change without the resent bookkeeping — Go's value semantics make
// an equal write indistinguishable from the recorded one, so there is
// nothing to re-record). Positions compare with reflect.DeepEqual, the
// analog of Python's message __eq__ comparison against the recorded copy.
func (c *TranscriptChannel) firstChange(next []messages.Message) int {
	old, _ := c.value.([]messages.Message)
	n := min(len(old), len(next))
	for i := 0; i < n; i++ {
		if !reflect.DeepEqual(old[i], next[i]) {
			return i
		}
	}
	if len(old) == len(next) {
		return -1
	}
	return n
}

// Get returns the current value: an empty message list before the first
// write, mirroring Python's `get()` returning `self._value` — the initial
// empty list a fresh channel carries — rather than raising EmptyChannelError
// (is_available() is unconditionally True, transcript.py:228-229). A channel
// restored from a refused checkpoint value fails here instead (Python raises
// the TypeError at restore time; see restoreErr).
func (c *TranscriptChannel) Get() (any, error) {
	if c.restoreErr != nil {
		return nil, c.restoreErr
	}
	if c.value == nil {
		return []messages.Message{}, nil
	}
	return c.value, nil
}

// IsAvailable reports whether Get would succeed. True for every channel that
// was not refused at restore — Python's is_available is unconditionally
// True; the restoreErr gate stands in for the TypeError Python raises before
// a channel could exist.
func (c *TranscriptChannel) IsAvailable() bool {
	return c.restoreErr == nil
}

// Checkpoint returns the serializable snapshot: the plain list for a plain
// thread, else the checkpoint.TranscriptWrite adding every entry its
// transcript does not hold yet (a write with no entries carries the pointer
// forward). ok=false omits the channel from the checkpoint (Python's
// MISSING) when nothing was written yet.
func (c *TranscriptChannel) Checkpoint() (any, bool) {
	if c.restoreErr != nil {
		return nil, false
	}
	if c.plain {
		if c.value == nil {
			return nil, false
		}
		return c.value, true
	}
	if c.transcriptID == "" {
		return nil, false
	}
	msgs, _ := c.value.([]messages.Message)
	forked := c.savedID != "" && c.transcriptID != c.savedID
	entries := make([]checkpoint.TranscriptEntry, 0, len(msgs)-c.base)
	for i, m := range msgs[c.base:] {
		searchText := ""
		if c.searchText != nil {
			// Python: `self._search_text(m) if self._search_text else None`.
			searchText = c.searchText(m)
		}
		entries = append(entries, checkpoint.TranscriptEntry{
			Seq:        c.base + 1 + i,
			MessageID:  m.ID,
			Value:      m,
			SearchText: searchText,
		})
	}
	w := checkpoint.TranscriptWrite{
		TranscriptID: c.transcriptID,
		Base:         c.base,
		Head:         len(msgs),
		Entries:      entries,
	}
	if forked {
		w.ParentTranscriptID = c.savedID
		w.ForkSeq = c.base
	}
	return w, true
}

// FromCheckpoint returns a fresh channel restored from MISSING (nil), a
// plain list, a DeltaChannel snapshot blob, the saver's GetTranscript
// result (checkpoint.Transcript), or — refused — a bare TranscriptRef or an
// unknown value (Python raises TypeError for the last two; Go's
// Channel.FromCheckpoint cannot return an error, so the refusal surfaces
// from Get/Update/Checkpoint of the restored channel, and the graph layer's
// restore hydration resolves pointers before this method ever sees them).
func (c *TranscriptChannel) FromCheckpoint(value any) Channel {
	newc := &TranscriptChannel{value: []messages.Message{}, searchText: c.searchText}
	if value == nil {
		return newc
	}
	// A DeltaChannel snapshot blob restores its inner value (Python:
	// `if isinstance(checkpoint, _DeltaSnapshot): checkpoint =
	// checkpoint.value`) — a thread switching from a delta channel keeps
	// plain-list behavior.
	if inner, ok := asDeltaSnapshot(value); ok {
		if inner == nil {
			return newc
		}
		value = inner
	}
	switch v := value.(type) {
	case checkpoint.Transcript:
		msgs := make([]messages.Message, len(v.Entries))
		for i, e := range v.Entries {
			m, ok := e.Value.(messages.Message)
			if !ok {
				newc.restoreErr = fmt.Errorf(
					"channels: TranscriptChannel cannot restore transcript %q: entry %d carries %T, want messages.Message",
					v.TranscriptID, e.Seq, e.Value)
				return newc
			}
			msgs[i] = m
		}
		newc.value = msgs
		newc.transcriptID = v.TranscriptID
		newc.savedID = v.TranscriptID
		newc.base = len(v.Entries)
		newc.hasLaterEntries = v.HasLaterEntries
	case []messages.Message:
		newc.plain = true
		newc.value = v
	case []any:
		// A JSON-roundtripped plain list (serde plain-value path).
		newc.plain = true
		newc.value = v
	case checkpoint.TranscriptRef:
		newc.restoreErr = fmt.Errorf(
			"channels: TranscriptChannel holds a transcript pointer; restore it from the saver's GetTranscript result")
	case *checkpoint.TranscriptRef:
		if v == nil {
			return newc
		}
		newc.restoreErr = fmt.Errorf(
			"channels: TranscriptChannel holds a transcript pointer; restore it from the saver's GetTranscript result")
	default:
		newc.restoreErr = fmt.Errorf("channels: TranscriptChannel cannot restore from %T", value)
	}
	return newc
}

// AfterPut records that the checkpoint holding ref was handed to the saver's
// put (Python's after_put, called by the graph layer's markTranscriptsPut at
// the same point where Python advances checkpoint_previous_versions, the
// #10097 wiring). Entries up to ref.Head then count as stored: later
// checkpoints carry only the entries added after them, and a change to a
// stored entry forks. The graph layer calls it before the next update,
// without waiting for the put to return; the next checkpoint's parent is
// this one either way.
//
// An error — Python raises ValueError — means ref is not the pointer
// Checkpoint gives now: a wiring bug, surfaced loudly.
func (c *TranscriptChannel) AfterPut(ref checkpoint.TranscriptRef) error {
	msgs, _ := c.value.([]messages.Message)
	if ref.TranscriptID != c.transcriptID || ref.Head != len(msgs) {
		return fmt.Errorf(
			"channels: TranscriptChannel points at %q through %d, not at %q through %d",
			c.transcriptID, len(msgs), ref.TranscriptID, ref.Head)
	}
	if ref.TranscriptID != c.savedID {
		c.hasLaterEntries = false
	}
	c.savedID = ref.TranscriptID
	c.base = ref.Head
	return nil
}

// Copy returns a channel with the same state Python's copy() produces:
// the value list is shared (Go slices share their backing array, as Python's
// copy shares the list object) and the version-tracking fields are carried
// over. The Go executor never copies channels per task (it applies writes to
// the shared run state), so this exists for API parity and tests.
func (c *TranscriptChannel) Copy() *TranscriptChannel {
	newc := *c
	return &newc
}

// newTranscriptID mints a fresh transcript id, mirroring Python's
// str(uuid.uuid4()) in TranscriptChannel.update. The google/uuid v4 id
// carries no ordering requirement, only uniqueness.
func newTranscriptID() string {
	return uuid.New().String()
}

// String helps error messages identify the channel kind.
func (c *TranscriptChannel) String() string {
	return fmt.Sprintf("TranscriptChannel(transcriptID=%q, base=%d, plain=%t)",
		c.transcriptID, c.base, c.plain)
}
