package embeddings

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	coreembeddings "github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// fakeEmbeddings is a registered-factory product distinguishable from other
// fakes so tests can assert identity.
type fakeEmbeddings struct {
	dimensions int
}

func (e fakeEmbeddings) EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error) {
	vectors := make([][]float64, len(texts))
	for i := range vectors {
		vectors[i] = make([]float64, e.dimensions)
	}
	return vectors, nil
}

func (e fakeEmbeddings) EmbedQuery(ctx context.Context, text string) ([]float64, error) {
	return make([]float64, e.dimensions), nil
}

var (
	_ coreembeddings.Embeddings = fakeEmbeddings{}
)

// configFromFactoryOpts is the test-side stand-in for a partner factory that
// consumes kwargs: it applies WithModel plus the options ResolveEmbeddings
// mapped from kwargs and builds the resulting Config, mirroring how
// partners/openai reads FactoryConfigOptions inside its embeddings factory.
func configFromFactoryOpts(model string, opts map[string]any) modelconfig.Config {
	configOptions := []modelconfig.Option{modelconfig.WithModel(model)}
	if mapped, ok := FactoryConfigOptions(opts); ok {
		configOptions = append(configOptions, mapped...)
	}
	return modelconfig.New(configOptions...)
}

// TestResolveEmbeddings_RegisteredFactory mirrors chatmodels'
// TestResolve_RegisteredFactory: a fake factory registered under a unique
// provider name receives the model string and nil opts (no kwargs).
func TestResolveEmbeddings_RegisteredFactory(t *testing.T) {
	const provider = "test-fake-provider"

	var capturedModel string
	var capturedOpts map[string]any

	want := fakeEmbeddings{dimensions: 5}

	RegisterEmbeddingsProvider(provider, func(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
		capturedModel = model
		capturedOpts = opts
		return want, nil
	})

	got, err := ResolveEmbeddings(EmbeddingsSpec{Provider: provider, Model: "passed-through-model"})
	if err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	if got != coreembeddings.Embeddings(want) {
		t.Fatalf("ResolveEmbeddings returned a different Embeddings than the factory's product")
	}
	if capturedModel != "passed-through-model" {
		t.Fatalf("factory received model %q, want %q", capturedModel, "passed-through-model")
	}
	if capturedOpts != nil {
		t.Fatalf("factory received opts=%#v, want nil", capturedOpts)
	}
}

// TestResolveEmbeddings_NormalizesProvider verifies ResolveEmbeddings
// normalizes the provider name before lookup, so "Test-Fake-Provider" (mixed
// case, dash) hits the registration made under the normalized key — Python's
// provider.lower().strip() parity (langchain/embeddings/base.py
// _parse_model_string).
func TestResolveEmbeddings_NormalizesProvider(t *testing.T) {
	const provider = "test-fake-provider-normalized"

	RegisterEmbeddingsProvider(provider, func(string, map[string]any) (coreembeddings.Embeddings, error) {
		return fakeEmbeddings{dimensions: 3}, nil
	})

	if _, err := ResolveEmbeddings(EmbeddingsSpec{Provider: "Test-Fake-Provider-Normalized", Model: "m"}); err != nil {
		t.Fatalf("ResolveEmbeddings with denormalized provider name failed: %v", err)
	}
	if _, err := ResolveEmbeddings(EmbeddingsSpec{Provider: "test-fake-provider-normalized", Model: "m"}); err != nil {
		t.Fatalf("ResolveEmbeddings with lowercase provider name failed: %v", err)
	}
}

// TestResolveEmbeddings_UnknownProvider asserts that an unregistered provider
// surfaces a typed *UnknownProviderError (the embeddings counterpart of
// chatmodels.UnknownProviderError) so callers can errors.As it.
func TestResolveEmbeddings_UnknownProvider(t *testing.T) {
	_, err := ResolveEmbeddings(EmbeddingsSpec{Provider: "definitely-not-registered-xyz", Model: "x"})
	if err == nil {
		t.Fatal("expected error for unknown provider, got nil")
	}

	unknownErr, ok := errors.AsType[*UnknownProviderError](err)
	if !ok {
		t.Fatalf("expected *UnknownProviderError, got %T: %v", err, err)
	}
	if unknownErr.Provider != "definitely-not-registered-xyz" {
		t.Fatalf("UnknownProviderError.Provider = %q, want %q",
			unknownErr.Provider, "definitely-not-registered-xyz")
	}
	if !strings.Contains(err.Error(), "RegisterEmbeddingsProvider") {
		t.Fatalf("error %q should hint at RegisterEmbeddingsProvider", err.Error())
	}
}

// TestInitEmbeddings_RegisteredProviderIsParseable covers the Go-only provider
// extension: a provider absent from BuiltinProviders (Python's table) becomes
// parseable through the "provider:model" form once a Go factory is registered
// — importing the partner package is the Go equivalent of installing the
// Python integration package.
func TestInitEmbeddings_RegisteredProviderIsParseable(t *testing.T) {
	const provider = "test-go-only-provider"
	RegisterEmbeddingsProvider(provider, func(string, map[string]any) (coreembeddings.Embeddings, error) {
		return fakeEmbeddings{dimensions: 2}, nil
	})

	spec, err := InitEmbeddings(provider + ":nomic-embed-text-v1.5")
	if err != nil {
		t.Fatalf("InitEmbeddings rejected a registered Go-only provider: %v", err)
	}
	// The dash in the registered name normalizes to an underscore at parse.
	if spec.Provider != NormalizeProvider(provider) || spec.Model != "nomic-embed-text-v1.5" {
		t.Fatalf("unexpected spec: %#v", spec)
	}

	// Unregistered providers stay rejected with Python's message.
	_, err = InitEmbeddings("not-an-integration:model-1")
	if err == nil {
		t.Fatal("expected error for unregistered non-builtin provider")
	}
	if !strings.Contains(err.Error(), "is not supported") {
		t.Fatalf("error %q does not contain %q", err.Error(), "is not supported")
	}
}

// TestResolveEmbeddings_ForwardsKwargsToFactory ports Python's init_embeddings
// kwargs behavior ("init_embeddings('openai:text-embedding-3-small',
// api_key='sk-...')" forwards api_key into the constructor): a fake registered
// provider receives the kwargs ResolveEmbeddings mapped onto
// modelconfig.Options.
func TestResolveEmbeddings_ForwardsKwargsToFactory(t *testing.T) {
	const provider = "test-kwargs-provider"

	var capturedModel string
	var capturedOpts map[string]any
	RegisterEmbeddingsProvider(provider, func(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
		capturedModel = model
		capturedOpts = opts
		return fakeEmbeddings{dimensions: 8}, nil
	})

	spec := EmbeddingsSpec{
		Provider: provider,
		Model:    "text-embedding-3-small",
		Kwargs: map[string]any{
			"api_key":  "sk-test",
			"base_url": "https://example.invalid/v1",
			"timeout":  12.5,
		},
	}
	if _, err := ResolveEmbeddings(spec); err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}

	config := configFromFactoryOpts(capturedModel, capturedOpts)
	if capturedModel != "text-embedding-3-small" {
		t.Fatalf("factory received model %q, want %q", capturedModel, "text-embedding-3-small")
	}
	if config.APIKey != "sk-test" {
		t.Fatalf("api_key was not forwarded: got %q", config.APIKey)
	}
	if config.BaseURL != "https://example.invalid/v1" {
		t.Fatalf("base_url was not forwarded: got %q", config.BaseURL)
	}
	if config.Timeout != 12*time.Second+500*time.Millisecond {
		t.Fatalf("timeout was not forwarded as fractional seconds: got %v", config.Timeout)
	}
}

// TestResolveEmbeddings_RejectsUnsupportedKwargBeforeFactory asserts the
// kwarg mapping error surfaces from ResolveEmbeddings itself (before the
// factory runs) and stays errors.As-able. temperature is the canonical
// embeddings reject: embedding models do not sample.
func TestResolveEmbeddings_RejectsUnsupportedKwargBeforeFactory(t *testing.T) {
	const provider = "test-kwargs-reject-provider"
	factoryRan := false
	RegisterEmbeddingsProvider(provider, func(string, map[string]any) (coreembeddings.Embeddings, error) {
		factoryRan = true
		return fakeEmbeddings{dimensions: 2}, nil
	})

	spec := EmbeddingsSpec{
		Provider: provider,
		Model:    "m",
		Kwargs:   map[string]any{"temperature": 0.5},
	}
	_, err := ResolveEmbeddings(spec)
	if err == nil {
		t.Fatal("expected error for unsupported kwarg")
	}
	if factoryRan {
		t.Fatal("factory must not run when kwarg mapping fails")
	}
	kwargErr, ok := errors.AsType[*UnsupportedKwargError](err)
	if !ok {
		t.Fatalf("expected *UnsupportedKwargError, got %T: %v", err, err)
	}
	if kwargErr.Key != "temperature" {
		t.Fatalf("UnsupportedKwargError.Key = %q, want %q", kwargErr.Key, "temperature")
	}
}

// TestKwargsToConfigOptionsDeterministicError asserts sorted-key iteration:
// when several kwargs are invalid, the error always names the alphabetically
// first one regardless of Go's randomized map iteration order.
func TestKwargsToConfigOptionsDeterministicError(t *testing.T) {
	for range 20 {
		_, err := kwargsToConfigOptions(map[string]any{
			"zzz_dimensions": 1,
			"aaa_dimensions": 2,
		})
		if err == nil {
			t.Fatal("expected error")
		}
		kwargErr, ok := errors.AsType[*UnsupportedKwargError](err)
		if !ok {
			t.Fatalf("expected *UnsupportedKwargError, got %T: %v", err, err)
		}
		if kwargErr.Key != "aaa_dimensions" {
			t.Fatalf("expected the sorted-first key %q to be reported, got %q",
				"aaa_dimensions", kwargErr.Key)
		}
	}
}

// TestInitEmbeddings_KwargsFlowThroughResolve is the end-to-end port of
// Python's one-call usage from the init_embeddings docstring:
// init_embeddings("openai:text-embedding-3-small", api_key="sk-...") — parse
// and kwargs in one InitEmbeddings call, construction in ResolveEmbeddings,
// api_key visible in the constructor input.
func TestInitEmbeddings_KwargsFlowThroughResolve(t *testing.T) {
	var capturedConfig modelconfig.Config
	RegisterEmbeddingsProvider("openai", func(model string, opts map[string]any) (coreembeddings.Embeddings, error) {
		capturedConfig = configFromFactoryOpts(model, opts)
		return fakeEmbeddings{dimensions: 8}, nil
	})

	spec, err := InitEmbeddings("openai:text-embedding-3-small",
		WithKwargs(map[string]any{"api_key": "sk-init-test"}),
	)
	if err != nil {
		t.Fatalf("InitEmbeddings returned unexpected error: %v", err)
	}
	if spec.Model != "text-embedding-3-small" || spec.Provider != "openai" {
		t.Fatalf("unexpected spec: %#v", spec)
	}
	if _, err := ResolveEmbeddings(spec); err != nil {
		t.Fatalf("ResolveEmbeddings returned unexpected error: %v", err)
	}
	if capturedConfig.APIKey != "sk-init-test" {
		t.Fatalf("api_key was not forwarded to the factory: got %q", capturedConfig.APIKey)
	}
}

// TestWithKwargs_MergesAndCopies covers the option semantics: repeated
// WithKwargs merge (later keys win) and the spec holds a defensive copy, so
// mutating the caller's map after ParseModel cannot change what
// ResolveEmbeddings sees.
func TestWithKwargs_MergesAndCopies(t *testing.T) {
	kwargs := map[string]any{"api_key": "first", "base_url": "https://first.invalid"}
	spec, err := ParseModel("openai:text-embedding-3-small",
		WithKwargs(kwargs),
		WithKwargs(map[string]any{"api_key": "second"}),
	)
	if err != nil {
		t.Fatalf("ParseModel returned unexpected error: %v", err)
	}

	if spec.Kwargs["api_key"] != "second" {
		t.Fatalf("expected later WithKwargs to win for api_key, got %v", spec.Kwargs["api_key"])
	}
	if spec.Kwargs["base_url"] != "https://first.invalid" {
		t.Fatalf("expected merged base_url to survive, got %v", spec.Kwargs["base_url"])
	}

	// Defensive copy: mutate the caller map, spec must be unaffected.
	kwargs["api_key"] = "mutated"
	if spec.Kwargs["api_key"] != "second" {
		t.Fatalf("spec aliases the caller's kwargs map: got %v", spec.Kwargs["api_key"])
	}
}

// TestParseModel_NilKwargsKeepsSpecClean asserts WithKwargs with a nil or
// empty map leaves spec.Kwargs nil, so ResolveEmbeddings keeps passing nil
// opts to the factory (the no-kwargs fast path).
func TestParseModel_NilKwargsKeepsSpecClean(t *testing.T) {
	spec, err := ParseModel("openai:text-embedding-3-small", WithKwargs(nil))
	if err != nil {
		t.Fatalf("ParseModel returned unexpected error: %v", err)
	}
	if spec.Kwargs != nil {
		t.Fatalf("expected nil Kwargs, got %#v", spec.Kwargs)
	}
}

// TestKwargsToConfigOptions_MappingTable pins the embeddings kwarg table: the
// mapped options equal the canonical typed modelconfig options. Both sides go
// through modelconfig.New so defaults (MaxRetries, Headers, Extra) cancel out
// in the comparison.
func TestKwargsToConfigOptions_MappingTable(t *testing.T) {
	tests := []struct {
		name        string
		kwargs      map[string]any
		wantOptions []modelconfig.Option
	}{
		{
			name:        "api_key",
			kwargs:      map[string]any{"api_key": "sk-test"},
			wantOptions: []modelconfig.Option{modelconfig.WithAPIKey("sk-test")},
		},
		{
			name:        "base_url",
			kwargs:      map[string]any{"base_url": "https://example.invalid/v1"},
			wantOptions: []modelconfig.Option{modelconfig.WithBaseURL("https://example.invalid/v1")},
		},
		{
			name:        "timeout in seconds (Python semantics)",
			kwargs:      map[string]any{"timeout": 30},
			wantOptions: []modelconfig.Option{modelconfig.WithTimeout(30 * time.Second)},
		},
		{
			name:        "timeout as time.Duration passes through",
			kwargs:      map[string]any{"timeout": time.Minute},
			wantOptions: []modelconfig.Option{modelconfig.WithTimeout(time.Minute)},
		},
		{
			name:        "max_retries",
			kwargs:      map[string]any{"max_retries": 3},
			wantOptions: []modelconfig.Option{modelconfig.WithMaxRetries(3)},
		},
		{
			name: "all well-known kwargs together",
			kwargs: map[string]any{
				"api_key":     "sk-test",
				"base_url":    "https://example.invalid/v1",
				"timeout":     1.5,
				"max_retries": 3,
			},
			wantOptions: []modelconfig.Option{
				modelconfig.WithAPIKey("sk-test"),
				modelconfig.WithBaseURL("https://example.invalid/v1"),
				modelconfig.WithTimeout(1500 * time.Millisecond),
				modelconfig.WithMaxRetries(3),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			options, err := kwargsToConfigOptions(tt.kwargs)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			got := modelconfig.New(options...)
			want := modelconfig.New(tt.wantOptions...)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("config mismatch:\n got %#v\nwant %#v", got, want)
			}
		})
	}
}

// TestKwargsToConfigOptions_Rejects covers the embeddings-specific rejects:
// sampling/generation kwargs that Python would fail on at construction
// (pydantic unknown field) and provider-specific embedding kwargs Go cannot
// express generically.
func TestKwargsToConfigOptions_Rejects(t *testing.T) {
	tests := []struct {
		name      string
		kwargs    map[string]any
		wantKey   string
		errSubstr string
	}{
		{
			name:      "temperature rejected (embeddings do not sample)",
			kwargs:    map[string]any{"temperature": 0.2},
			wantKey:   "temperature",
			errSubstr: "do not sample",
		},
		{
			name:      "max_tokens rejected (embeddings do not generate)",
			kwargs:    map[string]any{"max_tokens": 64},
			wantKey:   "max_tokens",
			errSubstr: "do not generate",
		},
		{
			name:      "duplicate model kwarg rejected (Python TypeError parity)",
			kwargs:    map[string]any{"model": "text-embedding-3-small"},
			wantKey:   "model",
			errSubstr: "passed positionally",
		},
		{
			name:      "provider-specific dimensions rejected",
			kwargs:    map[string]any{"dimensions": 256},
			wantKey:   "dimensions",
			errSubstr: "typed options",
		},
		{
			name:      "wrong type for api_key",
			kwargs:    map[string]any{"api_key": 123},
			wantKey:   "api_key",
			errSubstr: "want a string",
		},
		{
			name:      "wrong type for timeout",
			kwargs:    map[string]any{"timeout": "soon"},
			wantKey:   "timeout",
			errSubstr: "number of seconds",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := kwargsToConfigOptions(tt.kwargs)
			if err == nil {
				t.Fatalf("expected error for kwargs %#v, got nil", tt.kwargs)
			}
			kwargErr, ok := errors.AsType[*UnsupportedKwargError](err)
			if !ok {
				t.Fatalf("expected *UnsupportedKwargError, got %T: %v", err, err)
			}
			if kwargErr.Key != tt.wantKey {
				t.Fatalf("UnsupportedKwargError.Key = %q, want %q", kwargErr.Key, tt.wantKey)
			}
			if tt.errSubstr != "" && !strings.Contains(err.Error(), tt.errSubstr) {
				t.Fatalf("error %q does not contain %q", err.Error(), tt.errSubstr)
			}
		})
	}
}
