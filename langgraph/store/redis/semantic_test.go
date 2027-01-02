package redis_test

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/alicebob/miniredis/v2"

	"github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/langgraph/store"
	"github.com/projanvil/langchain-golang/langgraph/store/redis"
	"github.com/projanvil/langchain-golang/langgraph/store/storetest"
)

// TestStoreSemanticConformance runs the shared semantic-search conformance
// suite against an indexed store on a fresh miniredis server per subtest.
func TestStoreSemanticConformance(t *testing.T) {
	storetest.RunSemantic(t, func(t *testing.T, embed embeddings.Embeddings) store.Store {
		s, _ := newIndexedStore(t, store.IndexConfig{Embed: embed, Fields: []string{"text"}})
		return s
	})
}

// runeEmbedder is the deterministic embedder used below (each rune of the
// text increments bucket int(rune)%dims), so expected cosine similarities
// are computable by hand over texts built from 'a'-'h' (distinct buckets
// mod 8): cos("aa","aaa") = 1; cos("aa","aab") = 2/sqrt(5); cos("aa","bbb") = 0.
type runeEmbedder struct{ dims int }

var _ embeddings.Embeddings = runeEmbedder{}

func (e runeEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float64, error) {
	out := make([][]float64, len(texts))
	for i, text := range texts {
		out[i] = e.embed(text)
	}
	return out, nil
}

func (e runeEmbedder) EmbedQuery(_ context.Context, text string) ([]float64, error) {
	return e.embed(text), nil
}

func (e runeEmbedder) embed(text string) []float64 {
	v := make([]float64, e.dims)
	for _, r := range text {
		v[int(r)%e.dims]++
	}
	return v
}

// newRuneStore builds an indexed store with the deterministic embedder.
func newRuneStore(t *testing.T, fields []string, opts ...redis.Option) (*redis.Store, *miniredis.Miniredis) {
	t.Helper()
	return newIndexedStore(t, store.IndexConfig{Embed: runeEmbedder{dims: 8}, Fields: fields}, opts...)
}

// TestSemanticBruteForceRanking pins exact brute-force scores under the
// deterministic embedder, across several namespaces under one prefix — the
// pure-Redis path's in-process cosine must reproduce the in-memory store's
// ranking byte for byte.
func TestSemanticBruteForceRanking(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, []string{"text"})

	puts := []struct {
		ns   []string
		key  string
		text string
	}{
		{[]string{"docs", "x"}, "k1", "aaa"}, // cos=1 vs "aa"
		{[]string{"docs", "y"}, "k3", "aab"}, // cos=2/sqrt(5)
		{[]string{"docs", "z"}, "k2", "bbb"}, // cos=0
	}
	for _, p := range puts {
		if err := s.Put(ctx, p.ns, p.key, map[string]any{"text": p.text}, nil); err != nil {
			t.Fatalf("Put %s: %v", p.key, err)
		}
	}

	results, err := s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa"})
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	wantKeys := []string{"k1", "k3", "k2"}
	wantScores := []float64{1, 2 / math.Sqrt(5), 0}
	if len(results) != len(wantKeys) {
		t.Fatalf("Search returned %d results, want %d", len(results), len(wantKeys))
	}
	for i := range wantKeys {
		if results[i].Key != wantKeys[i] {
			t.Fatalf("results[%d].Key = %q, want %q (order %+v)", i, results[i].Key, wantKeys[i], results)
		}
		if math.Abs(results[i].Score-wantScores[i]) > 1e-9 {
			t.Errorf("results[%d].Score = %v, want %v", i, results[i].Score, wantScores[i])
		}
	}

	// An empty query is not semantic: deterministic key order, zero scores.
	results, err = s.Search(ctx, []string{"docs"}, store.SearchOptions{})
	if err != nil {
		t.Fatalf("Search without query: %v", err)
	}
	for _, r := range results {
		if r.Score != 0 {
			t.Errorf("unranked result %s scored %v, want 0", r.Key, r.Score)
		}
	}
}

// TestSemanticWholeValueDefaultField pins Fields=nil → ["$"]: the sorted-key
// JSON of the whole value is embedded, so items whose JSON differs only in
// the matched text still rank apart.
func TestSemanticWholeValueDefaultField(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, nil) // nil Fields → default ["$"]

	if err := s.Put(ctx, []string{"docs"}, "a", map[string]any{"text": "aaa"}, nil); err != nil {
		t.Fatalf("Put a: %v", err)
	}
	if err := s.Put(ctx, []string{"docs"}, "b", map[string]any{"text": "bbb"}, nil); err != nil {
		t.Fatalf("Put b: %v", err)
	}
	results, err := s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa"})
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != 2 || results[0].Key != "a" {
		t.Fatalf("Search(aa) = %+v, want [a b] with a first", results)
	}
	if results[0].Score <= results[1].Score {
		t.Fatalf("scores not descending: %v then %v", results[0].Score, results[1].Score)
	}
}

// TestSemanticScorelessPadding pins the _batch_search padding semantics:
// items whose fields were never embedded (Put with an empty non-nil index
// slice, standing in for put(..., index=False)) come last at score 0 — after
// every ranked item, even on ties, and only to fill the window.
func TestSemanticScorelessPadding(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, []string{"text"})

	// k1 ranks first (cos=1); k2 has vectors but scores 0; k3 was never
	// embedded and pads the tail.
	if err := s.Put(ctx, []string{"docs"}, "k1", map[string]any{"text": "aaa"}, nil); err != nil {
		t.Fatalf("Put k1: %v", err)
	}
	if err := s.Put(ctx, []string{"docs"}, "k2", map[string]any{"text": "bbb"}, nil); err != nil {
		t.Fatalf("Put k2: %v", err)
	}
	if err := s.Put(ctx, []string{"docs"}, "k3", map[string]any{"text": "zzz"}, []string{}); err != nil {
		t.Fatalf("Put k3 unembedded: %v", err)
	}

	// Full window: ranked k1,k2 first, then the scoreless k3.
	results, err := s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa"})
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != 3 || results[0].Key != "k1" || results[1].Key != "k2" || results[2].Key != "k3" {
		t.Fatalf("Search(aa) = %+v, want [k1 k2 k3]", results)
	}
	if results[2].Score != 0 {
		t.Errorf("padded score = %v, want 0", results[2].Score)
	}

	// A limit of 2 fills with ranked results only — no padding past the
	// window.
	results, err = s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa", Limit: 2})
	if err != nil {
		t.Fatalf("Search limit=2: %v", err)
	}
	if len(results) != 2 || results[0].Key != "k1" || results[1].Key != "k2" {
		t.Fatalf("Search(aa, limit=2) = %+v, want [k1 k2]", results)
	}

	// A large offset skips the ranked window; scoreless items still pad.
	results, err = s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa", Offset: 2})
	if err != nil {
		t.Fatalf("Search offset=2: %v", err)
	}
	if len(results) != 1 || results[0].Key != "k3" || results[0].Score != 0 {
		t.Fatalf("Search(aa, offset=2) = %+v, want [k3] with score 0", results)
	}
}

// TestSemanticFilterBeforeRank pins filter-before-rank-before-limit: the
// filter narrows the candidate set first (so the best raw match can be
// excluded), then cosine ranks what survives, then offset/limit applies.
func TestSemanticFilterBeforeRank(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, []string{"text"})

	puts := []struct {
		key, kind, text string
	}{
		{"k1", "x", "bbb"},
		{"k2", "x", "aab"},
		{"k3", "y", "aaa"}, // the best match for "aa", but kind=y
	}
	for _, p := range puts {
		if err := s.Put(ctx, []string{"docs"}, p.key, map[string]any{"kind": p.kind, "text": p.text}, nil); err != nil {
			t.Fatalf("Put %s: %v", p.key, err)
		}
	}
	results, err := s.Search(ctx, []string{"docs"}, store.SearchOptions{
		Query:  "aa",
		Filter: map[string]any{"kind": "x"},
	})
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != 2 || results[0].Key != "k2" || results[1].Key != "k1" {
		t.Fatalf("Search(aa, kind=x) = %+v, want [k2 k1] (k3 filtered before ranking)", results)
	}

	// The filter applies before the limit: an operator filter narrowing to
	// one candidate yields exactly it even with several matches.
	results, err = s.Search(ctx, []string{"docs"}, store.SearchOptions{
		Query:  "aa",
		Filter: map[string]any{"kind": map[string]any{"$ne": "y"}},
		Limit:  1,
	})
	if err != nil {
		t.Fatalf("Search with operator filter: %v", err)
	}
	if len(results) != 1 || results[0].Key != "k2" {
		t.Fatalf("Search(aa, kind!=y, limit=1) = %+v, want [k2]", results)
	}
}

// TestSemanticUpdateRecomputesVectors pins the wholesale vector replacement:
// a re-Put re-embeds, so the old text no longer ranks and the new one does.
func TestSemanticUpdateRecomputesVectors(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, []string{"text"})
	ns := []string{"docs"}

	if err := s.Put(ctx, ns, "k", map[string]any{"text": "aaa"}, nil); err != nil {
		t.Fatalf("Put aaa: %v", err)
	}
	if err := s.Put(ctx, ns, "k", map[string]any{"text": "bbb"}, nil); err != nil {
		t.Fatalf("Put bbb: %v", err)
	}
	results, err := s.Search(ctx, ns, store.SearchOptions{Query: "aa"})
	if err != nil {
		t.Fatalf("Search(aa): %v", err)
	}
	if len(results) != 1 || results[0].Key != "k" || results[0].Score != 0 {
		t.Fatalf("Search(aa) after update = %+v, want [k] with score 0", results)
	}
	results, err = s.Search(ctx, ns, store.SearchOptions{Query: "bb"})
	if err != nil {
		t.Fatalf("Search(bb): %v", err)
	}
	if len(results) != 1 || results[0].Key != "k" || math.Abs(results[0].Score-1) > 1e-9 {
		t.Fatalf("Search(bb) after update = %+v, want [k] with score 1", results)
	}
}

// TestSemanticConcurrentPutSearch hammers Put+Search on one indexed store
// from many goroutines: because each item's vectors live inside its own hash
// and are written by one atomic HSET, concurrent semantic reads must never
// see a torn record or error — the pure-Redis counterpart of upstream's
// index-rebuild lock (run under -race for the memory-model evidence).
func TestSemanticConcurrentPutSearch(t *testing.T) {
	ctx := t.Context()
	s, _ := newRuneStore(t, []string{"text"})

	const goroutines = 8
	const rounds = 15
	errs := make(chan error, goroutines*rounds*2)
	var wg sync.WaitGroup
	for g := range goroutines {
		wg.Go(func() {
			ns := []string{"docs", fmt.Sprintf("g%d", g)}
			for i := range rounds {
				text := strings.Repeat(string(rune('a'+i%6)), i%5+1)
				if err := s.Put(ctx, ns, fmt.Sprintf("k%d", i), map[string]any{"text": text}, nil); err != nil {
					errs <- fmt.Errorf("put: %w", err)
					return
				}
				if _, err := s.Search(ctx, []string{"docs"}, store.SearchOptions{Query: "aa", Limit: 5}); err != nil {
					errs <- fmt.Errorf("search: %w", err)
					return
				}
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Errorf("concurrent semantic: %v", err)
	}
}
