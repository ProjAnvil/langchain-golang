package nomic

import (
	"testing"

	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// TestEmbeddingsRegistration_Resolves verifies the init() self-registration:
// ResolveEmbeddings dispatches "nomic" to nomicEmbeddingsFactory and yields a
// *Embeddings with the model string applied. nomic is a Go-only provider —
// absent from Python's init_embeddings table — so this also covers the
// registered-factory half of the embeddings package's parse-time validation.
func TestEmbeddingsRegistration_Resolves(t *testing.T) {
	t.Setenv("NOMIC_API_KEY", "")

	got, err := embeddings.ResolveEmbeddings(embeddings.EmbeddingsSpec{
		Provider: "nomic",
		Model:    "nomic-embed-text-v1.5",
	})
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(*Embeddings)
	if !ok {
		t.Fatalf("expected *nomic.Embeddings, got %T", got)
	}
	if e.Model != "nomic-embed-text-v1.5" {
		t.Fatalf("model not applied: got %q", e.Model)
	}
	if e.BaseURL != "" {
		t.Fatalf("expected empty BaseURL (resolved default at request time), got %q", e.BaseURL)
	}
}

// TestEmbeddingsRegistration_InitEmbeddingsStringPath pins the end-to-end
// "provider:model" string path for the Go-only provider: InitEmbeddings
// accepts "nomic:..." because this package registers a factory, mirroring how
// installing langchain-nomic would (hypothetically) activate the Python
// integration.
func TestEmbeddingsRegistration_InitEmbeddingsStringPath(t *testing.T) {
	spec, err := embeddings.InitEmbeddings("nomic:nomic-embed-text-v1.5")
	if err != nil {
		t.Fatalf("InitEmbeddings rejected the registered nomic provider: %v", err)
	}
	if spec.Provider != "nomic" || spec.Model != "nomic-embed-text-v1.5" {
		t.Fatalf("unexpected spec: %#v", spec)
	}
}

// TestEmbeddingsRegistration_KwargsForwarded ports Python's init_embeddings
// kwargs path: api_key and base_url land on the Embeddings struct fields; the
// API key additionally falls back to NOMIC_API_KEY at request time (tested in
// the package's embeddings tests), and an explicit kwarg wins over the env.
func TestEmbeddingsRegistration_KwargsForwarded(t *testing.T) {
	t.Setenv("NOMIC_API_KEY", "sk-from-env")

	spec, err := embeddings.InitEmbeddings("nomic:nomic-embed-text-v1.5",
		embeddings.WithKwargs(map[string]any{
			"api_key":  "nk-kwarg",
			"base_url": "https://atlas.example.invalid/v1",
		}),
	)
	if err != nil {
		t.Fatalf("InitEmbeddings returned unexpected error: %v", err)
	}
	got, err := embeddings.ResolveEmbeddings(spec)
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(*Embeddings)
	if !ok {
		t.Fatalf("expected *nomic.Embeddings, got %T", got)
	}
	if e.APIKey != "nk-kwarg" {
		t.Fatalf("explicit api_key kwarg must override env: got %q", e.APIKey)
	}
	if e.BaseURL != "https://atlas.example.invalid/v1" {
		t.Fatalf("base_url kwarg not forwarded: got %q", e.BaseURL)
	}
	if e.Model != "nomic-embed-text-v1.5" {
		t.Fatalf("model not applied: got %q", e.Model)
	}
}
