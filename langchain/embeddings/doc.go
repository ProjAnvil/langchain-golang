// Package embeddings resolves embedding models from provider:model strings,
// mirroring langchain.embeddings.
//
// Two distinct concerns live in this package, the same split as langchain/chatmodels:
//
//   - Python provider METADATA, used for inference and error messages:
//     BuiltinProviders, BuiltinProviderNames, ProviderInfoFor, SupportsProvider,
//     and NormalizeProvider describe which Python packages and classes own
//     which provider names (e.g. "openai" -> langchain_openai.OpenAIEmbeddings),
//     mirroring Python's init_embeddings provider table
//     (langchain/embeddings/base.py).
//
//   - A Go provider REGISTRY, used for construction: EmbeddingsProviderFactory
//     is a constructor func(model, opts); RegisterEmbeddingsProvider registers
//     one under a provider name (typically from a partner package's init());
//     ResolveEmbeddings constructs the core embeddings for an EmbeddingsSpec
//     by dispatching to the registered factory, returning a typed
//     *UnknownProviderError when no factory is registered. The registry is
//     independent of BuiltinProviders: a provider may have Python metadata and
//     no Go factory (adapter-only) or vice versa (Go-only providers such as
//     "nomic" have no init_embeddings entry in Python).
//
// ParseModel/InitEmbeddings parse a "provider:model-name" string (or a bare
// model name plus WithProvider) into an EmbeddingsSpec, mirroring Python's
// init_embeddings validation; a provider is parseable when it appears in
// BuiltinProviders OR has a registered Go factory. ResolveEmbeddings applies
// kwargs supplied with WithKwargs (Python's **kwargs) as modelconfig.Options
// handed to the factory (see kwargs.go for the mapping table and the
// unsupported-kwarg policy).
//
// partners/openai, partners/ollama, and partners/nomic self-register their
// factories via init() (see their embeddings_register.go files), so
// ResolveEmbeddings(EmbeddingsSpec{Provider: "openai", Model: ...}) produces a
// working embeddings once the relevant partner package is imported.
package embeddings
