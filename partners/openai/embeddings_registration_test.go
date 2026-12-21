package openai

import (
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// TestEmbeddingsRegistration_Resolves verifies the init() self-registration:
// ResolveEmbeddings dispatches "openai" to openaiEmbeddingsFactory and yields
// an openai.Embeddings with the model string applied.
func TestEmbeddingsRegistration_Resolves(t *testing.T) {
	got, err := embeddings.ResolveEmbeddings(embeddings.EmbeddingsSpec{
		Provider: "openai",
		Model:    "text-embedding-3-small",
	})
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	e, ok := got.(Embeddings)
	if !ok {
		t.Fatalf("expected openai.Embeddings, got %T", got)
	}
	if e.config.Model != "text-embedding-3-small" {
		t.Fatalf("model not applied: got %q", e.config.Model)
	}
	if e.config.BaseURL != defaultBaseURL {
		t.Fatalf("default base URL not applied: got %q", e.config.BaseURL)
	}
}

// TestEmbeddingsRegistration_KwargsForwarded ports Python's
// init_embeddings("openai:text-embedding-3-small", api_key="sk-...") kwargs
// path: the factory reads the modelconfig.Options ResolveEmbeddings mapped
// from spec kwargs.
func TestEmbeddingsRegistration_KwargsForwarded(t *testing.T) {
	spec, err := embeddings.InitEmbeddings("openai:text-embedding-3-small",
		embeddings.WithKwargs(map[string]any{
			"api_key":  "sk-kwarg",
			"base_url": "https://proxy.example.invalid/v1",
			"timeout":  5,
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
		t.Fatalf("expected openai.Embeddings, got %T", got)
	}
	if e.config.APIKey != "sk-kwarg" {
		t.Fatalf("api_key kwarg not forwarded: got %q", e.config.APIKey)
	}
	if e.config.BaseURL != "https://proxy.example.invalid/v1" {
		t.Fatalf("base_url kwarg not forwarded: got %q", e.config.BaseURL)
	}
	if e.config.Timeout != 5*time.Second {
		t.Fatalf("timeout kwarg not forwarded as 5s: got %v", e.config.Timeout)
	}
}

// TestEmbeddingsRegistration_EnvAndKwargsPrecedence pins the precedence rule:
// env-derived values apply first, an explicit kwarg overrides the env, and a
// field only the env sets keeps the env value.
func TestEmbeddingsRegistration_EnvAndKwargsPrecedence(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-from-env")
	t.Setenv("OPENAI_BASE_URL", "https://env.example.invalid/v1")

	spec, err := embeddings.InitEmbeddings("openai:text-embedding-3-small",
		embeddings.WithKwargs(map[string]any{"api_key": "sk-kwarg"}),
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
		t.Fatalf("expected openai.Embeddings, got %T", got)
	}
	if e.config.APIKey != "sk-kwarg" {
		t.Fatalf("explicit api_key kwarg must override env: got %q", e.config.APIKey)
	}
	if e.config.BaseURL != "https://env.example.invalid/v1" {
		t.Fatalf("env base_url must survive when no kwarg sets it: got %q", e.config.BaseURL)
	}
}
