package embeddings

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// ProviderInfo describes which Python integration package and class own a
// provider name, mirroring the provider table of Python's
// langchain.embeddings.init_embeddings.
type ProviderInfo struct {
	Package string
	Class   string
}

// BuiltinProviders maps normalized provider names to the Python package and
// class that implement them, mirroring the supported-provider table of
// Python's init_embeddings (langchain/embeddings/base.py). It is reference
// metadata used for validation and error messages only; it carries no Go
// constructors (see RegisterEmbeddingsProvider in resolve.go for the
// construction registry).
var BuiltinProviders = map[string]ProviderInfo{
	"azure_ai":        {Package: "langchain_azure_ai.embeddings", Class: "AzureAIOpenAIApiEmbeddingsModel"},
	"azure_openai":    {Package: "langchain_openai", Class: "AzureOpenAIEmbeddings"},
	"bedrock":         {Package: "langchain_aws", Class: "BedrockEmbeddings"},
	"cohere":          {Package: "langchain_cohere", Class: "CohereEmbeddings"},
	"google_genai":    {Package: "langchain_google_genai", Class: "GoogleGenerativeAIEmbeddings"},
	"google_vertexai": {Package: "langchain_google_vertexai", Class: "VertexAIEmbeddings"},
	"huggingface":     {Package: "langchain_huggingface", Class: "HuggingFaceEmbeddings"},
	"mistralai":       {Package: "langchain_mistralai", Class: "MistralAIEmbeddings"},
	"ollama":          {Package: "langchain_ollama", Class: "OllamaEmbeddings"},
	"openai":          {Package: "langchain_openai", Class: "OpenAIEmbeddings"},
}

// BuiltinProviderNames returns all supported provider names in sorted order.
func BuiltinProviderNames() []string {
	return slices.Sorted(maps.Keys(BuiltinProviders))
}

// NormalizeProvider canonicalizes a provider name: surrounding whitespace is
// trimmed, letters are lowercased, and '-' becomes '_' (mirroring Python's
// provider normalization in init_embeddings).
func NormalizeProvider(provider string) string {
	return strings.ToLower(strings.ReplaceAll(strings.TrimSpace(provider), "-", "_"))
}

// ProviderInfoFor looks up the Python package/class metadata for a provider,
// normalizing the name first.
func ProviderInfoFor(provider string) (ProviderInfo, bool) {
	info, ok := BuiltinProviders[NormalizeProvider(provider)]
	return info, ok
}

// SupportsProvider reports whether a provider is listed in BuiltinProviders
// (after normalization).
func SupportsProvider(provider string) bool {
	_, ok := ProviderInfoFor(provider)
	return ok
}

// parseSupportsProvider reports whether a (normalized) provider name is valid
// at PARSE time: listed in BuiltinProviders (Python's init_embeddings table)
// or backed by a registered Go EmbeddingsProviderFactory. The registry half is
// a Go extension documented on RegisterEmbeddingsProvider: importing a Go
// partner package is the equivalent of installing the Python integration
// package, so a Go-only provider (e.g. "nomic", which has no init_embeddings
// entry in Python) becomes parseable once its factory is registered.
func parseSupportsProvider(normalized string) bool {
	if _, ok := BuiltinProviders[normalized]; ok {
		return true
	}
	return hasEmbeddingsFactory(normalized)
}

func parseModelString(modelName string) (string, string, error) {
	if !strings.Contains(modelName, ":") {
		return "", "", fmt.Errorf(
			"invalid model format %q. Model name must be in format 'provider:model-name'. Supported providers: %v",
			modelName,
			BuiltinProviderNames(),
		)
	}

	parts := strings.SplitN(modelName, ":", 2)
	provider := NormalizeProvider(parts[0])
	model := strings.TrimSpace(parts[1])

	if !parseSupportsProvider(provider) {
		return "", "", unsupportedProviderError(provider)
	}
	if model == "" {
		return "", "", fmt.Errorf("model name cannot be empty")
	}
	return provider, model, nil
}

func inferModelAndProvider(model string, provider string) (string, string, error) {
	if strings.TrimSpace(model) == "" {
		return "", "", fmt.Errorf("model name cannot be empty")
	}
	provider = NormalizeProvider(provider)
	if provider == "" && strings.Contains(model, ":") {
		return parseModelString(model)
	}

	modelName := model
	if provider == "" {
		return "", "", fmt.Errorf(
			"must specify either a model string in format 'provider:model-name' or explicitly set provider from: %v",
			BuiltinProviderNames(),
		)
	}
	if _, ok := BuiltinProviders[provider]; !ok && !hasEmbeddingsFactory(provider) {
		return "", "", unsupportedProviderError(provider)
	}
	return provider, modelName, nil
}

// EmbeddingsSpec is the parsed result of InitEmbeddings/ParseModel: a bare
// model name plus a normalized provider, plus optional init kwargs (see
// WithKwargs) that ResolveEmbeddings forwards to the provider factory as
// modelconfig.Options. Kwargs is nil unless WithKwargs supplied values;
// ParseModel stores a defensive copy, so mutating the caller's map after
// ParseModel has no effect on the spec.
type EmbeddingsSpec struct {
	Model    string
	Provider string
	Kwargs   map[string]any
}

// InitOption configures InitEmbeddings and ParseModel.
type InitOption func(*initOptions)

type initOptions struct {
	provider string
	kwargs   map[string]any
}

// WithProvider sets the provider explicitly, equivalent to Python's
// `provider=` kwarg of init_embeddings. When empty (the default), the
// provider must come from a "provider:model" model string.
func WithProvider(provider string) InitOption {
	return func(opts *initOptions) {
		opts.provider = provider
	}
}

// WithKwargs supplies init_embeddings-style model kwargs (Python's **kwargs
// of init_embeddings, e.g. api_key, base_url, timeout), equivalent to
// `init_embeddings("openai:text-embedding-3-small", api_key="sk-...")`.
// ResolveEmbeddings maps the well-known kwargs onto modelconfig.Options and
// hands them to the provider factory (see kwargs.go for the mapping table and
// the unsupported-kwarg policy); a nil or empty map is a no-op. Calling
// WithKwargs more than once merges maps (later keys win), mirroring how a
// Python kwargs dict accumulates. The map is copied defensively.
func WithKwargs(kwargs map[string]any) InitOption {
	return func(opts *initOptions) {
		if len(kwargs) == 0 {
			return
		}
		if opts.kwargs == nil {
			opts.kwargs = make(map[string]any, len(kwargs))
		}
		maps.Copy(opts.kwargs, kwargs)
	}
}

// ParseModel resolves a model identifier to an EmbeddingsSpec, mirroring
// Python's init_embeddings parsing (langchain/embeddings/base.py). Either
// pass a "provider:model-name" string, or a bare model name plus
// WithProvider; unlike chatmodels.ParseModel there is no prefix-based
// inference, and bare names without a provider are rejected. Note that kwargs
// supplied via WithKwargs are NOT validated here: mirroring Python, where
// kwargs are forwarded to the provider constructor unchecked, validation
// happens in ResolveEmbeddings' kwarg mapping (kwargs.go).
func ParseModel(model string, opts ...InitOption) (EmbeddingsSpec, error) {
	options := initOptions{}
	for _, opt := range opts {
		opt(&options)
	}

	provider, modelName, err := inferModelAndProvider(model, options.provider)
	if err != nil {
		return EmbeddingsSpec{}, err
	}
	spec := EmbeddingsSpec{Model: modelName, Provider: provider}
	if len(options.kwargs) > 0 {
		spec.Kwargs = make(map[string]any, len(options.kwargs))
		maps.Copy(spec.Kwargs, options.kwargs)
	}
	return spec, nil
}

// InitEmbeddings mirrors Python's langchain.embeddings.init_embeddings. Like
// InitChatModel it validates and parses into an EmbeddingsSpec rather than
// constructing an instance — resolve the spec to a Go embeddings via
// ResolveEmbeddings (resolve.go), which also forwards kwargs supplied with
// WithKwargs (Python's **kwargs) to the provider factory.
func InitEmbeddings(model string, opts ...InitOption) (EmbeddingsSpec, error) {
	return ParseModel(model, opts...)
}

func unsupportedProviderError(provider string) error {
	return fmt.Errorf(
		"provider '%s' is not supported. Supported providers and their required packages:\n%s",
		provider,
		providerList(),
	)
}

func providerList() string {
	lines := make([]string, 0, len(BuiltinProviders))
	for _, provider := range BuiltinProviderNames() {
		info := BuiltinProviders[provider]
		lines = append(lines, fmt.Sprintf("  - %s: %s", provider, strings.ReplaceAll(info.Package, "_", "-")))
	}
	return strings.Join(lines, "\n")
}
