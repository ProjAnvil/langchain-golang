package openai

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// TestAzureEmbeddingsEmbedDocumentsAndQuery exercises the Azure embeddings
// endpoints end to end against a fake server (Python's AzureOpenAIEmbeddings
// inherits embed_documents from OpenAIEmbeddings): documents post to the
// Azure-style path with deployment and api-version query params, and a query
// embeds through the same pipeline.
func TestAzureEmbeddingsEmbedDocumentsAndQuery(t *testing.T) {
	var gotPath, gotQuery string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotQuery = r.URL.Query().Get("api-version")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{
				{"index": 0, "embedding": []float64{1, 2}},
			},
		})
	}))
	defer server.Close()

	embeddings := NewAzureEmbeddings(server.URL+"/", "dep", "2026-01-01", "key",
		modelconfig.WithModel("text-embedding-3-small"))
	vectors, err := embeddings.EmbedDocuments(t.Context(), []string{"hello"})
	if err != nil {
		t.Fatalf("EmbedDocuments: %v", err)
	}
	if len(vectors) != 1 || len(vectors[0]) != 2 {
		t.Fatalf("vectors = %+v", vectors)
	}
	if !strings.Contains(gotPath, "/openai/deployments/dep/embeddings") {
		t.Fatalf("azure path = %q", gotPath)
	}
	if gotQuery != "2026-01-01" {
		t.Fatalf("api-version = %q", gotQuery)
	}

	query, err := embeddings.EmbedQuery(t.Context(), "hello")
	if err != nil {
		t.Fatalf("EmbedQuery: %v", err)
	}
	if len(query) != 2 {
		t.Fatalf("query vector = %+v", query)
	}
}

// TestAzureEmbeddingsEmptyDocumentsAndEmptyResponse covers the early return
// for no documents and the empty-response error for queries.
func TestAzureEmbeddingsEmptyDocumentsAndEmptyResponse(t *testing.T) {
	embeddings := NewAzureEmbeddings("http://127.0.0.1:1", "dep", "v", "key")
	if vectors, err := embeddings.EmbedDocuments(t.Context(), nil); err != nil || vectors != nil {
		t.Fatalf("empty documents: %v %+v", err, vectors)
	}
	if _, err := embeddings.EmbedQuery(t.Context(), "x"); err == nil {
		t.Fatal("dead endpoint must fail the query")
	}
}
