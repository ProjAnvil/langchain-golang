package embeddings

import (
	"fmt"
	"sync"

	coreembeddings "github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// EmbeddingsProviderFactory constructs a core embeddings implementation for a
// registered provider, the embeddings counterpart of chatmodels.ProviderFactory
// and of Python's _get_embeddings_class_creator creator_func
// (langchain/embeddings/base.py).
//
// Implementations are registered via RegisterEmbeddingsProvider (typically
// from a partner package's init()) and invoked by ResolveEmbeddings.
// ResolveEmbeddings passes nil opts when the EmbeddingsSpec carries no kwargs;
// with kwargs it passes a one-entry map whose internal key holds the
// []modelconfig.Option mapped from those kwargs — read it via
// FactoryConfigOptions and apply the options alongside WithModel(model).
type EmbeddingsProviderFactory func(model string, opts map[string]any) (coreembeddings.Embeddings, error)

// embeddingsFactoryConfigOptionsKey is the opts-map key under which
// ResolveEmbeddings stores the []modelconfig.Option it derived from
// EmbeddingsSpec kwargs. Intentionally unexported: partner factories read the
// slice through FactoryConfigOptions, never by string literal, so the wire
// format between ResolveEmbeddings and factories stays owned by this package.
const embeddingsFactoryConfigOptionsKey = "embeddings_config_options"

// FactoryConfigOptions extracts the []modelconfig.Option that ResolveEmbeddings
// derived from an EmbeddingsSpec's kwargs and stored in the opts map it hands
// to an EmbeddingsProviderFactory. ok is false when the factory was invoked
// without kwargs (ResolveEmbeddings passes a nil opts map in that case) or
// when the map carries no mapped options.
//
// Partner factories apply the returned options AFTER their own defaults so an
// explicitly supplied kwarg (Python's
// init_embeddings("openai:...", api_key=...)) overrides provider defaults, and
// BEFORE partner-package defaults that NewEmbeddings fills in for empty
// config fields.
func FactoryConfigOptions(opts map[string]any) ([]modelconfig.Option, bool) {
	if len(opts) == 0 {
		return nil, false
	}
	value, ok := opts[embeddingsFactoryConfigOptionsKey].([]modelconfig.Option)
	if !ok {
		return nil, false
	}
	return value, true
}

// embeddingsFactories is the global registry of Go-side embeddings provider
// constructors. Like the chatmodels registry it is intentionally SEPARATE from
// BuiltinProviders, which only carries Python-side package/class metadata for
// inference/reference: a provider can appear in BuiltinProviders without a
// registered Go EmbeddingsProviderFactory (adapter-only), and a provider can
// be registered without appearing in BuiltinProviders (a Go-only integration,
// e.g. nomic, which has no init_embeddings entry in Python).
var (
	embeddingsFactoriesMu sync.RWMutex
	embeddingsFactories   = make(map[string]EmbeddingsProviderFactory)
)

// RegisterEmbeddingsProvider registers a Go EmbeddingsProviderFactory under
// the given provider name. The name is normalized via NormalizeProvider before
// insert, so "OpenAI", "openai", and "OPENAI" intentionally collide.
//
// RegisterEmbeddingsProvider is intended to be called from partner packages'
// init() functions (e.g. partners/openai registering "openai"). It is safe for
// concurrent use. Re-registering an existing name overwrites the previous
// factory.
func RegisterEmbeddingsProvider(name string, f EmbeddingsProviderFactory) {
	normalized := NormalizeProvider(name)
	embeddingsFactoriesMu.Lock()
	defer embeddingsFactoriesMu.Unlock()
	embeddingsFactories[normalized] = f
}

// lookupEmbeddingsFactory returns the factory registered for the (normalized)
// provider name, or nil if none is registered. Caller MUST hold at least a
// read lock.
func lookupEmbeddingsFactory(normalizedName string) EmbeddingsProviderFactory {
	return embeddingsFactories[normalizedName]
}

// hasEmbeddingsFactory reports whether a Go EmbeddingsProviderFactory is
// registered for the (already normalized) provider name.
func hasEmbeddingsFactory(normalizedName string) bool {
	embeddingsFactoriesMu.RLock()
	defer embeddingsFactoriesMu.RUnlock()
	return lookupEmbeddingsFactory(normalizedName) != nil
}

// ResolveEmbeddings looks up a registered Go EmbeddingsProviderFactory for
// spec.Provider and invokes it with spec.Model, mirroring Python's
// init_embeddings tail (langchain/embeddings/base.py):
// _get_embeddings_class_creator(provider)(model=model_name, **kwargs) — parse,
// then construct with kwargs.
//
// kwargs forwarding: when spec carries kwargs (WithKwargs), ResolveEmbeddings
// maps the well-known kwargs onto []modelconfig.Option (kwargs.go) and passes
// them to the factory in the opts map under the FactoryConfigOptions key; the
// factory decides how to apply them, exactly as Python's provider class
// consumes **kwargs. Well-known keys that Go cannot express, and
// provider-specific keys, are rejected up front with a typed
// *UnsupportedKwargError rather than silently dropped. When spec carries no
// kwargs the factory receives nil opts.
//
// If no factory is registered for the provider, ResolveEmbeddings returns a
// *UnknownProviderError so callers can distinguish "no Go implementation for
// provider X" from a construction error using errors.As.
func ResolveEmbeddings(spec EmbeddingsSpec) (coreembeddings.Embeddings, error) {
	normalized := NormalizeProvider(spec.Provider)

	embeddingsFactoriesMu.RLock()
	factory := lookupEmbeddingsFactory(normalized)
	embeddingsFactoriesMu.RUnlock()

	if factory == nil {
		return nil, &UnknownProviderError{Provider: spec.Provider}
	}
	var opts map[string]any
	if len(spec.Kwargs) > 0 {
		configOptions, err := kwargsToConfigOptions(spec.Kwargs)
		if err != nil {
			return nil, err
		}
		opts = map[string]any{embeddingsFactoryConfigOptionsKey: configOptions}
	}
	return factory(spec.Model, opts)
}

// UnknownProviderError is returned by ResolveEmbeddings when no Go
// EmbeddingsProviderFactory is registered for the requested provider,
// mirroring chatmodels.UnknownProviderError. Callers can errors.As against
// *UnknownProviderError to distinguish "no Go implementation for provider X"
// from a construction error returned by the factory itself.
type UnknownProviderError struct {
	// Provider is the provider name as it appeared on the EmbeddingsSpec
	// (i.e. BEFORE normalization), so callers see what they passed in.
	Provider string
}

// Error renders the provider as passed in alongside its normalized form,
// with a hint to register a factory.
func (e *UnknownProviderError) Error() string {
	if e == nil {
		return "embeddings: unknown provider"
	}
	return fmt.Sprintf(
		"embeddings: no Go EmbeddingsProviderFactory registered for provider %q (normalized %q); "+
			"register one via RegisterEmbeddingsProvider",
		e.Provider, NormalizeProvider(e.Provider),
	)
}
