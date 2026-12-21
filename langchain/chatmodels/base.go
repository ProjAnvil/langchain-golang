package chatmodels

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// ProviderInfo describes which Python integration package and class own a
// provider name, mirroring one entry of Python's _BUILTIN_PROVIDERS registry
// (langchain/chat_models/base.py).
type ProviderInfo struct {
	Package string
	Class   string
}

// BuiltinProviders maps normalized provider names to the Python package and
// class that implement them, mirroring Python's _BUILTIN_PROVIDERS
// (langchain/chat_models/base.py). It is reference metadata used for
// inference and error messages only; it carries no Go constructors (see
// RegisterProvider in resolve.go for the construction registry).
var BuiltinProviders = map[string]ProviderInfo{
	"anthropic":               {Package: "langchain_anthropic", Class: "ChatAnthropic"},
	"anthropic_bedrock":       {Package: "langchain_aws", Class: "ChatAnthropicBedrock"},
	"azure_ai":                {Package: "langchain_azure_ai.chat_models", Class: "AzureAIOpenAIApiChatModel"},
	"azure_openai":            {Package: "langchain_openai", Class: "AzureChatOpenAI"},
	"baseten":                 {Package: "langchain_baseten", Class: "ChatBaseten"},
	"bedrock":                 {Package: "langchain_aws", Class: "ChatBedrock"},
	"bedrock_converse":        {Package: "langchain_aws", Class: "ChatBedrockConverse"},
	"cohere":                  {Package: "langchain_cohere", Class: "ChatCohere"},
	"deepseek":                {Package: "langchain_deepseek", Class: "ChatDeepSeek"},
	"fireworks":               {Package: "langchain_fireworks", Class: "ChatFireworks"},
	"google_anthropic_vertex": {Package: "langchain_google_vertexai.model_garden", Class: "ChatAnthropicVertex"},
	"google_genai":            {Package: "langchain_google_genai", Class: "ChatGoogleGenerativeAI"},
	"google_vertexai":         {Package: "langchain_google_vertexai", Class: "ChatVertexAI"},
	"groq":                    {Package: "langchain_groq", Class: "ChatGroq"},
	"huggingface":             {Package: "langchain_huggingface", Class: "ChatHuggingFace"},
	"ibm":                     {Package: "langchain_ibm", Class: "ChatWatsonx"},
	"litellm":                 {Package: "langchain_litellm", Class: "ChatLiteLLM"},
	"mistralai":               {Package: "langchain_mistralai", Class: "ChatMistralAI"},
	"nvidia":                  {Package: "langchain_nvidia_ai_endpoints", Class: "ChatNVIDIA"},
	"ollama":                  {Package: "langchain_ollama", Class: "ChatOllama"},
	"openai":                  {Package: "langchain_openai", Class: "ChatOpenAI"},
	"openrouter":              {Package: "langchain_openrouter", Class: "ChatOpenRouter"},
	"perplexity":              {Package: "langchain_perplexity", Class: "ChatPerplexity"},
	"together":                {Package: "langchain_together", Class: "ChatTogether"},
	"upstage":                 {Package: "langchain_upstage", Class: "ChatUpstage"},
	"xai":                     {Package: "langchain_xai", Class: "ChatXAI"},
}

// BuiltinProviderNames returns all supported provider names in sorted order.
func BuiltinProviderNames() []string {
	return slices.Sorted(maps.Keys(BuiltinProviders))
}

// NormalizeProvider canonicalizes a provider name: surrounding whitespace is
// trimmed, letters are lowercased, and '-' becomes '_' (mirroring Python's
// provider normalization in _parse_model), so "OpenAI" and "open-ai" read as
// "open_ai".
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

// InferModelProvider guesses the provider from a model name prefix (e.g.
// "gpt-..." → "openai", "claude..." → "anthropic"), mirroring Python's
// _attempt_infer_model_provider. It returns "" when no prefix matches;
// inference is best-effort, so prefer an explicit provider when available.
func InferModelProvider(modelName string) string {
	return attemptInferModelProvider(modelName)
}

func attemptInferModelProvider(modelName string) string {
	modelLower := strings.ToLower(modelName)

	if hasAnyPrefix(modelLower, "gpt-", "o1", "o3", "chatgpt", "text-davinci") {
		return "openai"
	}
	if strings.HasPrefix(modelLower, "claude") {
		return "anthropic"
	}
	if strings.HasPrefix(modelLower, "command") {
		return "cohere"
	}
	if strings.HasPrefix(modelLower, "accounts/fireworks") {
		return "fireworks"
	}
	if strings.HasPrefix(modelLower, "gemini") {
		return "google_vertexai"
	}
	if hasAnyPrefix(modelLower, "amazon.", "anthropic.", "meta.") {
		return "bedrock"
	}
	if hasAnyPrefix(modelLower, "mistral", "mixtral") {
		return "mistralai"
	}
	if strings.HasPrefix(modelLower, "deepseek") {
		return "deepseek"
	}
	if strings.HasPrefix(modelLower, "grok") {
		return "xai"
	}
	if strings.HasPrefix(modelLower, "sonar") {
		return "perplexity"
	}
	if strings.HasPrefix(modelLower, "solar") {
		return "upstage"
	}
	return ""
}

func parseModel(model string, modelProvider string) (string, string, error) {
	if modelProvider == "" && strings.Contains(model, ":") {
		parts := strings.SplitN(model, ":", 2)
		provider := NormalizeProvider(parts[0])
		if _, ok := BuiltinProviders[provider]; ok {
			modelProvider = provider
			model = parts[1]
		}
	}

	modelProvider = cmp.Or(modelProvider, attemptInferModelProvider(model))
	if modelProvider == "" {
		return "", "", fmt.Errorf(
			"unable to infer model provider for model=%q. Please specify 'model_provider' directly.\n\nSupported providers: %s",
			model,
			strings.Join(BuiltinProviderNames(), ", "),
		)
	}

	modelProvider = NormalizeProvider(modelProvider)
	return model, modelProvider, nil
}

// ChatModelSpec is the parsed result of InitChatModel/ParseModel: a bare
// model name plus a normalized provider, plus optional init kwargs (see
// WithKwargs) that Resolve forwards to the provider factory as
// modelconfig.Options. Kwargs is nil unless WithKwargs supplied values;
// ParseModel stores a defensive copy, so mutating the caller's map after
// ParseModel has no effect on the spec.
type ChatModelSpec struct {
	Model    string
	Provider string
	Kwargs   map[string]any
}

// InitOption configures InitChatModel and ParseModel.
type InitOption func(*initOptions)

type initOptions struct {
	modelProvider string
	kwargs        map[string]any
}

// WithModelProvider sets an explicit provider, equivalent to Python's
// `model_provider=` kwarg of init_chat_model. When empty (the default), the
// provider is parsed from a "provider:model" prefix or inferred from the
// model name.
func WithModelProvider(provider string) InitOption {
	return func(opts *initOptions) {
		opts.modelProvider = provider
	}
}

// WithKwargs supplies init_chat_model-style model kwargs (Python's **kwargs
// of init_chat_model, e.g. temperature, max_tokens, timeout, base_url,
// api_key), equivalent to `init_chat_model("openai:gpt-5.5", temperature=0)`.
// Resolve maps the well-known kwargs onto modelconfig.Options and hands them
// to the provider factory (see kwargs.go for the mapping table and the
// unsupported-kwarg policy); a nil or empty map is a no-op. Calling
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

// ParseModel resolves a model identifier to a ChatModelSpec, mirroring
// Python's _parse_model (langchain/chat_models/base.py). The model may be
// "provider:model" (the prefix wins over WithModelProvider only when no
// explicit provider is given) or a bare name with the provider inferred by
// prefix. It returns an error when the provider cannot be determined or is
// not listed in BuiltinProviders. Note that kwargs supplied via WithKwargs
// are NOT validated here: mirroring Python, where kwargs are forwarded to the
// provider constructor unchecked, validation happens in Resolve's kwarg
// mapping (kwargs.go).
func ParseModel(model string, opts ...InitOption) (ChatModelSpec, error) {
	options := initOptions{}
	for _, opt := range opts {
		opt(&options)
	}

	parsedModel, provider, err := parseModel(model, options.modelProvider)
	if err != nil {
		return ChatModelSpec{}, err
	}
	if _, ok := BuiltinProviders[provider]; !ok {
		return ChatModelSpec{}, fmt.Errorf("unsupported provider='%s'", provider)
	}
	spec := ChatModelSpec{Model: parsedModel, Provider: provider}
	if len(options.kwargs) > 0 {
		spec.Kwargs = make(map[string]any, len(options.kwargs))
		maps.Copy(spec.Kwargs, options.kwargs)
	}
	return spec, nil
}

// InitChatModel mirrors Python's langchain.chat_models.init_chat_model. It
// validates and parses a model identifier into a ChatModelSpec; unlike the
// Python function it does NOT construct a model instance — resolve the spec
// to a Go model via Resolve (resolve.go), which also forwards kwargs supplied
// with WithKwargs (Python's **kwargs) to the provider factory. Only string
// models are accepted; Python's configurable_fields workflow is out of scope.
func InitChatModel(model any, opts ...InitOption) (ChatModelSpec, error) {
	modelString, ok := model.(string)
	if !ok {
		return ChatModelSpec{}, fmt.Errorf("model must be a string")
	}

	return ParseModel(modelString, opts...)
}

func hasAnyPrefix(value string, prefixes ...string) bool {
	for _, prefix := range prefixes {
		if strings.HasPrefix(value, prefix) {
			return true
		}
	}
	return false
}
