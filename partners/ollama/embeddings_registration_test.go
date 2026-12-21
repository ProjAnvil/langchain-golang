package ollama

import (
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// TestEmbeddingsRegistration_Resolves verifies the init() self-registration:
// ResolveEmbeddings dispatches "ollama" to ollamaEmbeddingsFactory and yields
// an ollama.Embeddings with the model string and the default base URL.
func TestEmbeddingsRegistration_Resolves(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "")

	got, err := embeddings.ResolveEmbeddings(embeddings.EmbeddingsSpec{
		Provider: "ollama",
		Model:    "llama3.2",
	})
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(Embeddings)
	if !ok {
		t.Fatalf("expected ollama.Embeddings, got %T", got)
	}
	if e.config.Model != "llama3.2" {
		t.Fatalf("model not applied: got %q", e.config.Model)
	}
	if e.config.BaseURL != defaultBaseURL {
		t.Fatalf("default base URL not applied: got %q", e.config.BaseURL)
	}
}

// TestEmbeddingsRegistration_HostEnvApplied pins the OLLAMA_HOST mapping: the
// factory applies the env var as the base URL when set.
func TestEmbeddingsRegistration_HostEnvApplied(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "http://127.0.0.1:11500")

	got, err := embeddings.ResolveEmbeddings(embeddings.EmbeddingsSpec{
		Provider: "ollama",
		Model:    "llama3.2",
	})
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(Embeddings)
	if !ok {
		t.Fatalf("expected ollama.Embeddings, got %T", got)
	}
	if e.config.BaseURL != "http://127.0.0.1:11500" {
		t.Fatalf("OLLAMA_HOST not applied: got %q", e.config.BaseURL)
	}
}

// TestEmbeddingsRegistration_KwargsForwarded ports Python's
// init_embeddings kwargs path: the factory reads the modelconfig.Options
// ResolveEmbeddings mapped from spec kwargs, and an explicit kwarg overrides
// the env-derived base URL.
func TestEmbeddingsRegistration_KwargsForwarded(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "http://127.0.0.1:11500")

	spec, err := embeddings.InitEmbeddings("ollama:llama3.2",
		embeddings.WithKwargs(map[string]any{
			"base_url": "http://10.0.0.8:11434",
			"timeout":  20 * time.Second,
		}),
	)
	if err != nil {
		t.Fatalf("InitEmbeddings returned unexpected error: %v", err)
	}
	got, err := embeddings.ResolveEmbeddings(spec)
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(Embeddings)
	if !ok {
		t.Fatalf("expected ollama.Embeddings, got %T", got)
	}
	if e.config.BaseURL != "http://10.0.0.8:11434" {
		t.Fatalf("explicit base_url kwarg must override OLLAMA_HOST: got %q", e.config.BaseURL)
	}
	if e.config.Timeout != 20*time.Second {
		t.Fatalf("timeout kwarg not forwarded: got %v", e.config.Timeout)
	}
	if e.config.Model != "llama3.2" {
		t.Fatalf("model not applied: got %q", e.config.Model)
	}
}

// TestEmbeddingsRegistration_InitEmbeddingsStringPath pins the end-to-end
// "provider:model" string path through InitEmbeddings -> ResolveEmbeddings.
func TestEmbeddingsRegistration_InitEmbeddingsStringPath(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "")

	spec, err := embeddings.InitEmbeddings("ollama:nomic-embed-text")
	if err != nil {
		t.Fatalf("InitEmbeddings rejected ollama: %v", err)
	}
	if spec.Provider != "ollama" || spec.Model != "nomic-embed-text" {
		t.Fatalf("unexpected spec: %#v", spec)
	}
	if _, err := embeddings.ResolveEmbeddings(spec); err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
}
