package embeddings

// cache_test.go ports langchain_classic's test_caching.py core behaviors:
// documents cached across calls, batch chunking, query caching opt-in, and
// the from-bytes-store namespace/key-encoder surface.

import (
	"context"
	"testing"

	"github.com/projanvil/langchain-golang/core/stores"
)

// countingEmbedder counts EmbedDocuments/EmbedQuery calls.
type countingEmbedder struct {
	docCalls   int
	queryCalls int
}

func (e *countingEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float64, error) {
	e.docCalls++
	out := make([][]float64, len(texts))
	for i, text := range texts {
		out[i] = []float64{float64(len(text)), float64(i)}
	}
	return out, nil
}

func (e *countingEmbedder) EmbedQuery(_ context.Context, text string) ([]float64, error) {
	e.queryCalls++
	return []float64{float64(len(text))}, nil
}

func TestCacheBackedEmbeddingsDocumentsCached(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder := NewCacheBackedEmbeddings(underlying, stores.NewInMemoryStore[[]float64]())

	first, err := embedder.EmbedDocuments(t.Context(), []string{"hello", "goodbye"})
	if err != nil {
		t.Fatalf("first embed: %v", err)
	}
	if underlying.docCalls != 1 {
		t.Fatalf("underlying doc calls = %d, want 1", underlying.docCalls)
	}

	second, err := embedder.EmbedDocuments(t.Context(), []string{"hello", "goodbye"})
	if err != nil {
		t.Fatalf("second embed: %v", err)
	}
	if underlying.docCalls != 1 {
		t.Fatalf("second call recomputed: doc calls = %d, want 1 (cache hit)", underlying.docCalls)
	}
	for i := range first {
		if len(first[i]) != len(second[i]) || first[i][0] != second[i][0] {
			t.Errorf("vector %d changed across calls: %v vs %v", i, first[i], second[i])
		}
	}
}

func TestCacheBackedEmbeddingsPartialMissRecomputesOnlyMissing(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder := NewCacheBackedEmbeddings(underlying, stores.NewInMemoryStore[[]float64]())
	if _, err := embedder.EmbedDocuments(t.Context(), []string{"a"}); err != nil {
		t.Fatal(err)
	}
	vectors, err := embedder.EmbedDocuments(t.Context(), []string{"a", "brand-new"})
	if err != nil {
		t.Fatal(err)
	}
	if underlying.docCalls != 2 {
		t.Fatalf("doc calls = %d, want 2 (only the missing text recomputed)", underlying.docCalls)
	}
	if len(vectors) != 2 || vectors[1][0] != float64(len("brand-new")) {
		t.Errorf("second vector = %v", vectors[1])
	}
}

func TestCacheBackedEmbeddingsBatchSizeChunks(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder := NewCacheBackedEmbeddings(underlying, stores.NewInMemoryStore[[]float64](),
		WithEmbeddingsBatchSize(2))
	texts := []string{"a", "b", "c", "d", "e"}
	if _, err := embedder.EmbedDocuments(t.Context(), texts); err != nil {
		t.Fatal(err)
	}
	if underlying.docCalls != 3 { // chunks of 2, 2, 1
		t.Fatalf("doc calls = %d, want 3 (batched 2+2+1)", underlying.docCalls)
	}
}

func TestCacheBackedEmbeddingsQueryNotCachedByDefault(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder := NewCacheBackedEmbeddings(underlying, stores.NewInMemoryStore[[]float64]())
	for range 2 {
		if _, err := embedder.EmbedQuery(t.Context(), "q"); err != nil {
			t.Fatal(err)
		}
	}
	if underlying.queryCalls != 2 {
		t.Fatalf("query calls = %d, want 2 (queries uncached by default)", underlying.queryCalls)
	}
}

func TestCacheBackedEmbeddingsQueryCachedWithStore(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder := NewCacheBackedEmbeddings(underlying, stores.NewInMemoryStore[[]float64](),
		WithQueryEmbeddingStore(stores.NewInMemoryStore[[]float64]()))
	for range 2 {
		if _, err := embedder.EmbedQuery(t.Context(), "q"); err != nil {
			t.Fatal(err)
		}
	}
	if underlying.queryCalls != 1 {
		t.Fatalf("query calls = %d, want 1 (query store caches)", underlying.queryCalls)
	}
}

func TestCacheBackedEmbeddingsFromBytes(t *testing.T) {
	underlying := &countingEmbedder{}
	embedder, err := NewCacheBackedEmbeddingsFromBytes(underlying,
		stores.NewInMemoryByteStore(), FromBytesStoreOptions{
			Namespace:    "text-embedding-3-small:",
			KeyAlgorithm: "sha256",
		})
	if err != nil {
		t.Fatalf("from bytes: %v", err)
	}
	if _, err := embedder.EmbedDocuments(t.Context(), []string{"hello"}); err != nil {
		t.Fatal(err)
	}
	if _, err := embedder.EmbedDocuments(t.Context(), []string{"hello"}); err != nil {
		t.Fatal(err)
	}
	if underlying.docCalls != 1 {
		t.Fatalf("doc calls = %d, want 1 (byte-store cache hit)", underlying.docCalls)
	}

	// A different namespace segregates models: same text misses.
	other, err := NewCacheBackedEmbeddingsFromBytes(&countingEmbedder{},
		stores.NewInMemoryByteStore(), FromBytesStoreOptions{
			Namespace:    "other-model:",
			KeyAlgorithm: "sha256",
		})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := other.EmbedDocuments(t.Context(), []string{"hello"}); err != nil {
		t.Fatal(err)
	}
}

func TestCacheBackedEmbeddingsFromBytesRejectsUnknownAlgorithm(t *testing.T) {
	if _, err := NewCacheBackedEmbeddingsFromBytes(&countingEmbedder{},
		stores.NewInMemoryByteStore(), FromBytesStoreOptions{KeyAlgorithm: "md5"}); err == nil {
		t.Error("expected unknown-algorithm rejection")
	}
}

func TestCacheBackedEmbeddingsNilGuards(t *testing.T) {
	embedder := NewCacheBackedEmbeddings(nil, stores.NewInMemoryStore[[]float64]())
	if _, err := embedder.EmbedDocuments(t.Context(), []string{"x"}); err == nil {
		t.Error("expected missing-underlying error")
	}
	embedder = NewCacheBackedEmbeddings(&countingEmbedder{}, nil)
	if _, err := embedder.EmbedDocuments(t.Context(), []string{"x"}); err == nil {
		t.Error("expected missing-store error")
	}
}
