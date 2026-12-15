package checkpoint

import (
	"context"
	"fmt"
	"slices"
)

// Transcript storage for MemorySaver, the Go equivalent of Python's
// InMemorySaver transcript support (#9725 saver contract, #10089 channel,
// #10097 wiring): `transcripts` maps a transcript to how it forks off its
// parent (nil fork = created without a parent), and `transcriptEntries`
// holds its own entries by seq. Put validates each TranscriptWrite / bare
// TranscriptRef by the rules on TranscriptWrite and stores the pointer
// TranscriptRef{TranscriptID, Head} as the checkpoint's channel value, so a
// restored checkpoint carries pointers, not writes — exactly Python's
// InMemorySaver._put_transcripts.

// putTranscripts checks each TranscriptWrite in values (a bare TranscriptRef
// is checked as a write with no entries), replaces it with its pointer in the
// returned map, and returns a function that stores the entries — to call once
// the rest of the checkpoint is stored. Nothing is mutated when it returns an
// error; a rejected put stores nothing.
//
// newVersions is Go's stand-in for Python's `new_versions` argument: Python
// checks `k not in new_versions` to tell writes from carried pointers. The Go
// executor passes complete ChannelVersions in the checkpoint and nil here, so
// versioned-ness is derived against the PARENT checkpoint's stored versions
// (cfg.CheckpointID): a channel whose version differs from the parent's is
// written by this put; one with the parent's version carries a pointer
// forward. On a thread's first checkpoint every versioned channel counts as
// written, matching Python's empty checkpoint_previous_versions.
func (s *MemorySaver) putTranscripts(cfg Config, cpID string, values map[string]any, cpVersions map[string]int64) (map[string]any, func(), error) {
	writes := make(map[string]TranscriptWrite)
	for k, v := range values {
		if ref, ok := AsTranscriptRef(v); ok {
			writes[k] = TranscriptWrite{TranscriptID: ref.TranscriptID, Base: ref.Head, Head: ref.Head}
			continue
		}
		if w, ok := AsTranscriptWrite(v); ok {
			writes[k] = w
		}
	}
	if len(writes) == 0 {
		return values, func() {}, nil
	}
	storedValues := make(map[string]any, len(values))
	for k, v := range values {
		if w, ok := writes[k]; ok {
			storedValues[k] = TranscriptRef{TranscriptID: w.TranscriptID, Head: w.Head}
			continue
		}
		storedValues[k] = v
	}
	if err := validateTranscriptEntryIDs(writes); err != nil {
		return nil, nil, err
	}

	threadID, ns := cfg.ThreadID, cfg.CheckpointNS
	// A re-put of an existing checkpoint id is a replay: pointers must equal
	// the stored ones and entries must be stored with the same message ids.
	// Nothing is stored; the caller still replaces the checkpoint blob (the
	// row replace of MemorySaver.Put), as Python's put does.
	if _, replay := s.threads[threadID][ns][cpID]; replay {
		storedRefs := s.checkpointRefs(threadID, ns, cpID, writes)
		for k, w := range writes {
			if got, ok := storedRefs[k]; !ok || got != (TranscriptRef{TranscriptID: w.TranscriptID, Head: w.Head}) {
				return nil, nil, fmt.Errorf(
					"checkpoint: replay of checkpoint %s changes the pointer on %s", cpID, k)
			}
			stored := s.transcriptEntries[transcriptKey{threadID, ns, w.TranscriptID}]
			for _, e := range w.Entries {
				se, ok := stored[e.Seq]
				if !ok || se.messageID != e.MessageID {
					return nil, nil, &TranscriptConflictError{Message: fmt.Sprintf(
						"replay of checkpoint %s changes entry %d of transcript %s", cpID, e.Seq, w.TranscriptID)}
				}
			}
		}
		return storedValues, func() {}, nil
	}

	// parentVersions decides which channels this put WROTE (see the
	// newVersions doc above); parentHeads is what the parent checkpoint
	// points at (Python's _parent_refs).
	var parentVersions map[string]int64
	if parent, ok := s.threads[threadID][ns][cfg.CheckpointID]; ok {
		parentVersions = parent.cp.ChannelVersions
	}
	versioned := func(k string) bool {
		v, has := cpVersions[k]
		pv, hasParent := parentVersions[k]
		return has && (!hasParent || v != pv)
	}
	parentHeads := make(map[string]int, len(writes))
	for k := range writes {
		if ref, ok := s.checkpointRefs(threadID, ns, cfg.CheckpointID, map[string]TranscriptWrite{k: {}})[k]; ok {
			parentHeads[ref.TranscriptID] = ref.Head
		}
	}

	// transcript -> (fork point, entries this put adds); Python's `staged`.
	type stagedWrite struct {
		fork  *transcriptFork
		added map[int]entryStored
	}
	staged := make(map[transcriptKey]stagedWrite, len(writes))
	for k, w := range writes {
		tk := transcriptKey{threadID, ns, w.TranscriptID}
		if _, dup := staged[tk]; dup {
			return nil, nil, fmt.Errorf("checkpoint: transcript %s: written twice in one put", w.TranscriptID)
		}
		versionedK := versioned(k)
		if len(w.Entries) > 0 && !versionedK {
			return nil, nil, fmt.Errorf(
				"checkpoint: transcript %s: entries on unversioned channel %s", w.TranscriptID, k)
		}
		hasParent := w.ParentTranscriptID != ""
		// ParentTranscriptID and ForkSeq go together (Python's
		// `(parent is None) != (fork_seq is None)` check). Go encodes "unset"
		// as ""/0, so the rejectable form is a ForkSeq without a parent; a
		// parent with ForkSeq 0 is a legitimate fork-at-root (REMOVE_ALL).
		if !hasParent && w.ForkSeq != 0 {
			return nil, nil, fmt.Errorf(
				"checkpoint: transcript %s: parent_transcript_id and fork_seq go together", w.TranscriptID)
		}
		var given *transcriptFork
		if hasParent {
			given = &transcriptFork{parentID: w.ParentTranscriptID, forkSeq: w.ForkSeq}
		}
		fork, ok := s.transcripts[tk]
		if ok {
			if given != nil && *given != *orNil(fork) {
				return nil, nil, fmt.Errorf(
					"checkpoint: transcript %s: fork point differs from its own", w.TranscriptID)
			}
			if !versionedK {
				// Carried pointer: must name stored entries.
				if !(w.Base == w.Head && 0 <= w.Head && w.Head <= s.lastSeq(tk)) {
					return nil, nil, fmt.Errorf(
						"checkpoint: transcript %s: a carried pointer must name stored entries, got head %d", w.TranscriptID, w.Head)
				}
				staged[tk] = stagedWrite{fork: fork, added: map[int]entryStored{}}
				continue
			}
			if _, pointed := parentHeads[w.TranscriptID]; !pointed {
				return nil, nil, fmt.Errorf(
					"checkpoint: transcript %s: the parent checkpoint does not point at it", w.TranscriptID)
			}
			if w.Base != parentHeads[w.TranscriptID] {
				return nil, nil, fmt.Errorf(
					"checkpoint: transcript %s: base %d is not the parent checkpoint's head %d",
					w.TranscriptID, w.Base, parentHeads[w.TranscriptID])
			}
		} else {
			if !versionedK {
				return nil, nil, fmt.Errorf(
					"checkpoint: transcript %s: a carried pointer must name a stored transcript", w.TranscriptID)
			}
			if given != nil {
				parent := transcriptKey{threadID, ns, given.parentID}
				if _, storedParent := s.transcripts[parent]; !storedParent ||
					!(0 <= given.forkSeq && given.forkSeq <= s.lastSeq(parent)) {
					return nil, nil, fmt.Errorf(
						"checkpoint: transcript %s: no stored parent entry at fork_seq %d", w.TranscriptID, given.forkSeq)
				}
				if head, pointed := parentHeads[given.parentID]; !pointed || head < given.forkSeq {
					return nil, nil, fmt.Errorf(
						"checkpoint: transcript %s: the parent checkpoint does not point at %s through fork_seq %d",
						w.TranscriptID, given.parentID, given.forkSeq)
				}
			}
			fork = given
			wantBase := 0
			if given != nil {
				wantBase = given.forkSeq
			}
			if w.Base != wantBase {
				return nil, nil, fmt.Errorf(
					"checkpoint: transcript %s: base of a new transcript must be its fork_seq or 0, got %d",
					w.TranscriptID, w.Base)
			}
		}
		seqs := make([]int, 0, len(w.Entries))
		for _, e := range w.Entries {
			seqs = append(seqs, e.Seq)
		}
		if w.Head < w.Base || !slices.Equal(seqs, seqRange(w.Base+1, w.Head+1)) {
			return nil, nil, fmt.Errorf(
				"checkpoint: transcript %s: entries must be seqs %d..%d, got %v", w.TranscriptID, w.Base+1, w.Head, seqs)
		}
		stored := s.transcriptEntries[tk]
		added := make(map[int]entryStored, len(w.Entries))
		for _, e := range w.Entries {
			if _, occupied := stored[e.Seq]; occupied {
				return nil, nil, &TranscriptConflictError{Message: fmt.Sprintf(
					"transcript %s already holds an entry in %d..%d", w.TranscriptID, w.Base+1, w.Head)}
			}
			added[e.Seq] = entryStored{messageID: e.MessageID, value: e.Value}
		}
		staged[tk] = stagedWrite{fork: fork, added: added}
	}

	commit := func() {
		for tk, sw := range staged {
			s.transcripts[tk] = sw.fork
			if s.transcriptEntries[tk] == nil {
				s.transcriptEntries[tk] = map[int]entryStored{}
			}
			for seq, e := range sw.added {
				s.transcriptEntries[tk][seq] = e
			}
		}
	}
	return storedValues, commit, nil
}

// lastSeq returns the highest seq a transcript can hold: its own fork point
// plus its own entries (Python's _last_seq).
func (s *MemorySaver) lastSeq(tk transcriptKey) int {
	fork := s.transcripts[tk]
	floor := 0
	if fork != nil {
		floor = fork.forkSeq
	}
	return floor + len(s.transcriptEntries[tk])
}

// checkpointRefs returns the transcript pointers a stored checkpoint holds on
// the written channels (Python's _checkpoint_refs). Since Put already
// replaced writes with refs at store time, the stored channel values are
// read directly.
func (s *MemorySaver) checkpointRefs(threadID, ns, cpID string, writes map[string]TranscriptWrite) map[string]TranscriptRef {
	refs := map[string]TranscriptRef{}
	st, ok := s.threads[threadID][ns][cpID]
	if !ok {
		return refs
	}
	for k := range writes {
		if ref, ok := AsTranscriptRef(st.cp.ChannelValues[k]); ok {
			refs[k] = ref
		}
	}
	return refs
}

// GetTranscript implements Saver (Python's InMemorySaver.get_transcript,
// #10089): read entries 1..ref.Head of the transcript, resolving shared
// prefixes through the fork chain, and report whether the transcript holds
// entries of its own above the head.
func (s *MemorySaver) GetTranscript(ctx context.Context, cfg Config, ref TranscriptRef) (Transcript, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tk := transcriptKey{cfg.ThreadID, cfg.CheckpointNS, ref.TranscriptID}
	own := s.transcriptEntries[tk]
	tid, head := ref.TranscriptID, ref.Head
	var entries []TranscriptEntry
	for tid != "" {
		k := transcriptKey{cfg.ThreadID, cfg.CheckpointNS, tid}
		fork := s.transcripts[k]
		floor := 0
		if fork != nil {
			floor = fork.forkSeq
		}
		for seq, e := range s.transcriptEntries[k] {
			if floor < seq && seq <= head {
				entries = append(entries, TranscriptEntry{Seq: seq, MessageID: e.messageID, Value: e.value})
			}
		}
		if fork != nil {
			tid, head = fork.parentID, min(head, fork.forkSeq)
		} else {
			tid, head = "", 0
		}
	}
	if len(entries) != ref.Head {
		return Transcript{}, fmt.Errorf(
			"checkpoint: transcript %s: %d entries through head %d", ref.TranscriptID, len(entries), ref.Head)
	}
	slices.SortFunc(entries, func(a, b TranscriptEntry) int { return a.Seq - b.Seq })
	hasLater := false
	for seq := range own {
		if seq > ref.Head {
			hasLater = true
			break
		}
	}
	return Transcript{TranscriptID: ref.TranscriptID, Entries: entries, HasLaterEntries: hasLater}, nil
}

// orNil dereferences fork for comparison with a caller-provided fork point;
// a nil fork (transcript created without a parent) compares unequal to any
// given fork, mirroring Python's tuple/None comparison.
func orNil(fork *transcriptFork) *transcriptFork {
	if fork == nil {
		return &transcriptFork{parentID: "", forkSeq: 0}
	}
	return fork
}

// seqRange returns low..high-1 (empty when low >= high).
func seqRange(low, high int) []int {
	if low >= high {
		return nil
	}
	out := make([]int, 0, high-low)
	for i := low; i < high; i++ {
		out = append(out, i)
	}
	return out
}
