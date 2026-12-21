package openai

import (
	"os"

	coreembeddings "github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// init self-registers the openai EmbeddingsProviderFactory into the
// langchain/embeddings registry so
// embeddings.ResolveEmbeddings(EmbeddingsSpec{Provider: "openai", Model: ...})
// produces an openai.Embeddings without callers needing to wire it up — the
// embeddings counterpart of the chatmodels registration in init.go and of
// Python, where installing langchain-openai makes
// init_embeddings("openai:...") work. Importing this package (e.g. via a
// blank import in the application entry point) activates "openai" as a
// resolvable embeddings provider.
//
// There is no import cycle: langchain/embeddings does not import
// partners/openai (verified), so this partners/openai ->
// langchain/embeddings edge is one-directional.
func init() {
	embeddings.RegisterEmbeddingsProvider("openai", openaiEmbeddingsFactory)
}

// openaiEmbeddingsFactory adapts the embeddings.EmbeddingsProviderFactory
// signature to NewEmbeddings.
//
// It reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment itself
// (via os.LookupEnv, only applying when set and non-empty) — the same env
// mapping openaiFactory applies for chat models — and passes them as
// modelconfig.WithAPIKey / modelconfig.WithBaseURL alongside
// WithModel(model). Mapped kwargs (modelconfig.Options from
// embeddings.FactoryConfigOptions, e.g. init-time api_key/base_url/timeout)
// are appended AFTER the env-derived options so an explicitly supplied kwarg
// overrides the environment, mirroring Python where explicit kwargs beat
// env-based defaults. NewEmbeddings' built-in defaults (BaseURL
// https://api.openai.com/v1, Timeout 60s, model text-embedding-3-small) still
// apply for fields nothing set.
func openaiEmbeddingsFactory(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
	configOpts := []modelconfig.Option{modelconfig.WithModel(model)}
	if v, ok := os.LookupEnv("OPENAI_API_KEY"); ok && v != "" {
		configOpts = append(configOpts, modelconfig.WithAPIKey(v))
	}
	if v, ok := os.LookupEnv("OPENAI_BASE_URL"); ok && v != "" {
		configOpts = append(configOpts, modelconfig.WithBaseURL(v))
	}
	if kwargsOpts, ok := embeddings.FactoryConfigOptions(opts); ok {
		configOpts = append(configOpts, kwargsOpts...)
	}
	return NewEmbeddings(configOpts...), nil
}
