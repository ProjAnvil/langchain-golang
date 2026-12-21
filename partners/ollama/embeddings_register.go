package ollama

import (
	"os"

	coreembeddings "github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// init self-registers the ollama EmbeddingsProviderFactory into the
// langchain/embeddings registry so
// embeddings.ResolveEmbeddings(EmbeddingsSpec{Provider: "ollama", Model: ...})
// produces an ollama.Embeddings. Importing this package activates "ollama" as
// a resolvable embeddings provider. No import cycle: langchain/embeddings
// does not import partners/ollama.
func init() {
	embeddings.RegisterEmbeddingsProvider("ollama", ollamaEmbeddingsFactory)
}

// ollamaEmbeddingsFactory adapts the embeddings.EmbeddingsProviderFactory
// signature to NewEmbeddings. It reads OLLAMA_HOST (the ollama client's host
// env var) and applies it as the base URL when set and non-empty — the same
// env mapping ollamaFactory applies for chat models. Mapped kwargs (from
// embeddings.FactoryConfigOptions, e.g. init-time base_url/timeout) are
// appended AFTER the env-derived option so an explicitly supplied kwarg
// overrides the environment. NewEmbeddings' built-in defaults (BaseURL
// http://localhost:11434, Timeout 60s, model llama3) still apply for fields
// nothing set. Ollama needs no API key for local serving.
func ollamaEmbeddingsFactory(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
	configOpts := []modelconfig.Option{modelconfig.WithModel(model)}
	if v, ok := os.LookupEnv("OLLAMA_HOST"); ok && v != "" {
		configOpts = append(configOpts, modelconfig.WithBaseURL(v))
	}
	if kwargsOpts, ok := embeddings.FactoryConfigOptions(opts); ok {
		configOpts = append(configOpts, kwargsOpts...)
	}
	return NewEmbeddings(configOpts...), nil
}
