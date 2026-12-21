package nomic

import (
	coreembeddings "github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/langchain/embeddings"
)

// init self-registers the nomic EmbeddingsProviderFactory into the
// langchain/embeddings registry so
// embeddings.ResolveEmbeddings(EmbeddingsSpec{Provider: "nomic", Model: ...})
// produces a *Embeddings. Importing this package (e.g. via a blank import in
// the application entry point) activates "nomic" as a resolvable embeddings
// provider. nomic is a Go-only integration: it has no init_embeddings entry
// in Python's provider table (langchain/embeddings/base.py), and the
// embeddings package accepts "nomic:model" strings only because this
// registration exists (see parseSupportsProvider in langchain/embeddings).
//
// There is no import cycle: langchain/embeddings does not import
// partners/nomic (verified), so this partners/nomic ->
// langchain/embeddings edge is one-directional.
func init() {
	embeddings.RegisterEmbeddingsProvider(providerName, nomicEmbeddingsFactory)
}

// nomicEmbeddingsFactory adapts the embeddings.EmbeddingsProviderFactory
// signature to the struct-based Embeddings type: nomic has no
// modelconfig.Option constructor, so the factory builds the Embeddings
// directly from the model string and reads the kwargs-mapped Config for the
// fields the struct exposes (APIKey, BaseURL).
//
// TaskType and Dimensionality are per-instance struct fields with no generic
// init-time kwarg representation; set them on the returned Embeddings (or
// construct the struct directly) when needed. The API key falls back to the
// NOMIC_API_KEY environment variable inside Embeddings.embed at request time
// (embeddings.go resolvedAPIKey), so the factory need not read the env
// itself. Timeout from mapped kwargs has no Embeddings field today and is
// ignored (requests go through core/httpclient without a per-request
// deadline); this is documented here rather than dropped silently at the
// generic layer.
func nomicEmbeddingsFactory(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
	e := &Embeddings{Model: model}
	if kwargsOpts, ok := embeddings.FactoryConfigOptions(opts); ok {
		config := modelconfig.New(kwargsOpts...)
		if config.APIKey != "" {
			e.APIKey = config.APIKey
		}
		if config.BaseURL != "" {
			e.BaseURL = config.BaseURL
		}
	}
	return e, nil
}
