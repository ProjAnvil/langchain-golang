package checkpoint

import (
	"errors"
	"fmt"
)

// Transcript support types, mirroring the transcript types of Python's
// `langgraph.checkpoint.serde.types` (`_TranscriptEntry`, `_TranscriptRef`,
// `_TranscriptWrite`, `_Transcript`) and the `TranscriptConflictError` of
// `langgraph.checkpoint.base`. They back the beta TranscriptChannel (Python
// #10089/#10097): a graph state key can store its message list as an
// append-only transcript through the saver's transcript API instead of
// writing the whole list into every checkpoint.
//
// Like everything transcript-related, the types are beta. Python keeps
// `TranscriptChannel` unexported from `langgraph.channels.__init__`; the Go
// port has no `__all__`, so the types here are exported Go-side, but nothing
// registers or documents them as a supported default (see
// langgraph/channels/transcript.go for the channel-side note).
//
// Serialization note: these structs are deliberately NOT members of the
// checkpoint/serde closed registry. Python's savers without transcript
// support (Postgres, SQLite) fail a `_TranscriptWrite` at the first
// checkpoint write with a serializer TypeError (#10097); the Go serde's
// closed registry produces exactly that failure ("serde: unregistered type")
// for sqlite/postgres/redis, while the in-memory MemorySaver stores values
// without serde and implements the transcript API fully.

// TranscriptEntry is one immutable entry of a transcript, mirroring Python's
// `_TranscriptEntry`.
//
// The writer must assign Seq. The saver must serialize Value with its own
// serde and must store MessageID as given, so readers can find messages
// without decoding values.
//
// MessageID must be the message's stable id, a non-empty string. Seq is only
// a slot in one transcript; MessageID follows the message across
// transcripts. A writer that rewrites or forks must copy each entry it keeps
// with the MessageID it has in the parent, edited or not. Savers need not
// check this.
//
// SearchText is the entry's text for thread search; the empty string is
// Python's None, which leaves it out. A saver that offers search stores it
// as given, so search never decodes values; other savers may drop it
// (Python #10282, langgraph 1.3.6 — the entry became a four-field tuple and
// the pin on langgraph-checkpoint rose to 4.4.2).
type TranscriptEntry struct {
	Seq        int
	MessageID  string
	Value      any
	SearchText string
}

// TranscriptRef is a pointer to a transcript, stored as the checkpoint's
// value for a channel (Python's `_TranscriptRef`).
type TranscriptRef struct {
	TranscriptID string
	Head         int
}

// TranscriptWrite is what a channel hands Put for a transcript (Python's
// `_TranscriptWrite`).
//
// The saver stores Entries in the checkpoint's transaction and keeps
// TranscriptRef{TranscriptID, Head} as the channel's value. A write carries
// exactly the entries its checkpoint adds:
//
//   - The writer must state Base, the head it appends after. For a transcript
//     the put creates, it must be ForkSeq, or 0 without a parent. Otherwise it
//     must equal the head of the parent checkpoint's pointer to this
//     transcript; a transcript the parent checkpoint does not point at can
//     only be created.
//   - Entries have seqs Base+1 through Head, in order, with no gaps. A write
//     with no entries has Head == Base.
//   - An entry at a seq the transcript already holds raises
//     TranscriptConflictError, whatever its content.
//   - ParentTranscriptID and ForkSeq are set together, on the write that
//     creates a fork. Later writes may omit them; if given, they must match.
//     The parent must already be stored, before this put, in the same thread
//     and namespace, and the parent checkpoint must point at it with a head
//     of at least ForkSeq, so a fork shares only entries its history holds.
//   - Only a channel whose version changed in this put may carry entries, and
//     one put writes each transcript at most once.
//   - A pointer on a channel whose version did not change carries a stored
//     value forward: it must name a stored transcript with entries through
//     Head, and needs nothing from the parent checkpoint.
//   - A put whose checkpoint id is already stored is a replay: its pointers
//     must equal the stored ones, else an error, and its entries must be
//     stored with the same MessageID, else TranscriptConflictError. Their
//     values are not compared, and nothing is stored. A retry resends the
//     same put, with the same checkpoint id.
//
// Breaking any other rule is an error. A rejected put stores nothing. A bare
// TranscriptRef in a checkpoint is checked as a write with no entries.
//
// ParentTranscriptID empty means "no parent"; ForkSeq is meaningful only
// together with it (Python's None pair — Go has no optionals, so the empty
// string carries the "unset" case, and a transcript id is never empty).
type TranscriptWrite struct {
	TranscriptID string
	Base         int
	Head         int
	Entries      []TranscriptEntry
	// ParentTranscriptID and ForkSeq are set together, on the write that
	// creates a fork. Empty/0 means the write extends (or carries) an
	// existing transcript with no new fork.
	ParentTranscriptID string
	ForkSeq            int
}

// Transcript is the result of reading a transcript up to a ref's head, with
// ancestors' shared prefixes resolved (Python's `_Transcript`).
//
// TranscriptID is the transcript that was read, even where its entries come
// from an ancestor, so a writer that loads it can keep appending to it.
//
// Reading a head past the stored entries is an error.
//
// HasLaterEntries is true when the transcript holds an entry of its own
// above the requested head. A writer that loaded such a head must fork on its
// first write instead of appending.
type Transcript struct {
	TranscriptID    string
	Entries         []TranscriptEntry
	HasLaterEntries bool
}

// TranscriptConflictError mirrors Python's
// `langgraph.checkpoint.base.TranscriptConflictError`: a transcript entry
// already exists at this seq with different content (or a concurrent run
// appended to the seqs this put claims).
type TranscriptConflictError struct {
	Message string
}

// Error implements the error interface, prefixing the saver's conflict
// message.
func (e *TranscriptConflictError) Error() string {
	return "checkpoint: transcript conflict: " + e.Message
}

// ErrTranscriptNotSupported is returned by savers that do not implement the
// transcript API, mirroring the NotImplementedError of Python's
// BaseCheckpointSaver.get_transcript. A graph using TranscriptChannel with
// such a saver fails at its first checkpoint write instead (the serde rejects
// the TranscriptWrite).
var ErrTranscriptNotSupported = errors.New("checkpoint: this saver does not implement transcript storage (see the beta TranscriptChannel in langgraph/channels)")

// AsTranscriptRef recognizes v as a TranscriptRef (typed struct or pointer),
// returning the value and true. It is the isinstance(_TranscriptRef) check of
// Python's channels_from_checkpoint / InMemorySaver._checkpoint_refs.
func AsTranscriptRef(v any) (TranscriptRef, bool) {
	switch r := v.(type) {
	case TranscriptRef:
		return r, true
	case *TranscriptRef:
		if r == nil {
			return TranscriptRef{}, false
		}
		return *r, true
	}
	return TranscriptRef{}, false
}

// AsTranscriptWrite recognizes v as a TranscriptWrite (typed struct or
// pointer), returning the value and true. It is the
// isinstance(_TranscriptWrite) check of Python's mark_transcripts_put /
// InMemorySaver._put_transcripts.
func AsTranscriptWrite(v any) (TranscriptWrite, bool) {
	switch w := v.(type) {
	case TranscriptWrite:
		return w, true
	case *TranscriptWrite:
		if w == nil {
			return TranscriptWrite{}, false
		}
		return *w, true
	}
	return TranscriptWrite{}, false
}

// entryStored is one stored transcript entry: the message id as given at put
// time plus the serialized (in-memory) value.
type entryStored struct {
	messageID string
	value     any
}

// transcriptKey identifies one transcript within a saver: thread ID,
// checkpoint namespace, transcript ID (Python's (thread_id, checkpoint_ns,
// transcript_id) tuple keys).
type transcriptKey struct {
	threadID     string
	checkpointNS string
	transcriptID string
}

// transcriptFork records how a transcript forks off its parent, mirroring
// Python's `(parent transcript ID, fork seq) | None` transcripts map value.
// A nil *transcriptFork stored in the map is a transcript created without a
// parent; presence in the map (nil or not) means the transcript is stored.
type transcriptFork struct {
	parentID string
	forkSeq  int
}

// validateTranscriptEntryIDs checks every entry of every write for a
// non-empty string message id (Python's _put_transcripts first loop).
func validateTranscriptEntryIDs(writes map[string]TranscriptWrite) error {
	for k, w := range writes {
		for _, e := range w.Entries {
			if e.MessageID == "" {
				return fmt.Errorf(
					"checkpoint: transcript %s (channel %s): entry %d needs a non-empty message_id",
					w.TranscriptID, k, e.Seq)
			}
		}
	}
	return nil
}
