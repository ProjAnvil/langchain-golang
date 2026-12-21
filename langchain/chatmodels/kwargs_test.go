package chatmodels

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/ratelimiters"
)

// configFromFactoryOpts is the test-side stand-in for a partner factory that
// consumes kwargs: it applies WithModel plus the options Resolve mapped from
// kwargs and builds the resulting Config, mirroring how partners/openai would
// read FactoryConfigOptions inside openaiFactory.
func configFromFactoryOpts(model string, opts map[string]any) modelconfig.Config {
	configOptions := []modelconfig.Option{modelconfig.WithModel(model)}
	if mapped, ok := FactoryConfigOptions(opts); ok {
		configOptions = append(configOptions, mapped...)
	}
	return modelconfig.New(configOptions...)
}

// TestKwargsToConfigOptions covers the well-known kwarg mapping table
// documented on kwargsToConfigOptions: the mapped options equal the canonical
// typed modelconfig options, and numeric timeout is interpreted as seconds per
// Python's "timeout: Maximum time (in seconds)" docstring. Both sides go
// through modelconfig.New so defaults (MaxRetries, Headers, Extra) cancel out
// in the comparison.
func TestKwargsToConfigOptions(t *testing.T) {
	limiter := ratelimiters.NewInMemory(5, 0, 0)

	tests := []struct {
		name        string
		kwargs      map[string]any
		wantOptions []modelconfig.Option
	}{
		{
			name:        "temperature",
			kwargs:      map[string]any{"temperature": 0.7},
			wantOptions: []modelconfig.Option{modelconfig.WithTemperature(0.7)},
		},
		{
			name:        "temperature as int",
			kwargs:      map[string]any{"temperature": 0},
			wantOptions: []modelconfig.Option{modelconfig.WithTemperature(0)},
		},
		{
			name:        "max_tokens",
			kwargs:      map[string]any{"max_tokens": 512},
			wantOptions: []modelconfig.Option{modelconfig.WithMaxTokens(512)},
		},
		{
			name:        "max_tokens as integral float (JSON decoding shape)",
			kwargs:      map[string]any{"max_tokens": 512.0},
			wantOptions: []modelconfig.Option{modelconfig.WithMaxTokens(512)},
		},
		{
			name:        "timeout in seconds (Python semantics)",
			kwargs:      map[string]any{"timeout": 5},
			wantOptions: []modelconfig.Option{modelconfig.WithTimeout(5 * time.Second)},
		},
		{
			name:        "fractional timeout in seconds",
			kwargs:      map[string]any{"timeout": 2.5},
			wantOptions: []modelconfig.Option{modelconfig.WithTimeout(2500 * time.Millisecond)},
		},
		{
			name:        "timeout as time.Duration passes through",
			kwargs:      map[string]any{"timeout": 90 * time.Second},
			wantOptions: []modelconfig.Option{modelconfig.WithTimeout(90 * time.Second)},
		},
		{
			name:        "max_retries",
			kwargs:      map[string]any{"max_retries": 4},
			wantOptions: []modelconfig.Option{modelconfig.WithMaxRetries(4)},
		},
		{
			name:        "base_url",
			kwargs:      map[string]any{"base_url": "https://example.invalid/v1"},
			wantOptions: []modelconfig.Option{modelconfig.WithBaseURL("https://example.invalid/v1")},
		},
		{
			name:        "api_key",
			kwargs:      map[string]any{"api_key": "sk-test"},
			wantOptions: []modelconfig.Option{modelconfig.WithAPIKey("sk-test")},
		},
		{
			name:        "rate_limiter",
			kwargs:      map[string]any{"rate_limiter": limiter},
			wantOptions: []modelconfig.Option{modelconfig.WithRateLimiter(limiter)},
		},
		{
			name: "all well-known kwargs together",
			kwargs: map[string]any{
				"temperature":  0.7,
				"max_tokens":   512,
				"timeout":      5,
				"max_retries":  4,
				"base_url":     "https://example.invalid/v1",
				"api_key":      "sk-test",
				"rate_limiter": limiter,
			},
			wantOptions: []modelconfig.Option{
				modelconfig.WithTemperature(0.7),
				modelconfig.WithMaxTokens(512),
				modelconfig.WithTimeout(5 * time.Second),
				modelconfig.WithMaxRetries(4),
				modelconfig.WithBaseURL("https://example.invalid/v1"),
				modelconfig.WithAPIKey("sk-test"),
				modelconfig.WithRateLimiter(limiter),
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

// TestKwargsToConfigOptionsErrors covers the unsupported-kwarg policy: keys Go
// cannot express must fail with a typed *UnsupportedKwargError carrying the
// key, never be silently dropped.
func TestKwargsToConfigOptionsErrors(t *testing.T) {
	tests := []struct {
		name      string
		kwargs    map[string]any
		wantKey   string
		errSubstr string
	}{
		{
			name:      "unknown provider-specific kwarg rejected",
			kwargs:    map[string]any{"reasoning_effort": "low"},
			wantKey:   "reasoning_effort",
			errSubstr: "well-known kwargs",
		},
		{
			name:      "duplicate model kwarg rejected (Python TypeError parity)",
			kwargs:    map[string]any{"model": "gpt-5.5"},
			wantKey:   "model",
			errSubstr: "passed positionally",
		},
		{
			name:      "configurable_fields rejected (out of scope)",
			kwargs:    map[string]any{"configurable_fields": "any"},
			wantKey:   "configurable_fields",
			errSubstr: "out of scope",
		},
		{
			name:      "config_prefix rejected (out of scope)",
			kwargs:    map[string]any{"config_prefix": "foo"},
			wantKey:   "config_prefix",
			errSubstr: "out of scope",
		},
		{
			name:      "wrong type for temperature",
			kwargs:    map[string]any{"temperature": "hot"},
			wantKey:   "temperature",
			errSubstr: "want a number",
		},
		{
			name:      "non-integral max_tokens",
			kwargs:    map[string]any{"max_tokens": 12.5},
			wantKey:   "max_tokens",
			errSubstr: "want an integer",
		},
		{
			name:      "non-string base_url",
			kwargs:    map[string]any{"base_url": 42},
			wantKey:   "base_url",
			errSubstr: "want a string",
		},
		{
			name:      "wrong type for rate_limiter",
			kwargs:    map[string]any{"rate_limiter": "fast"},
			wantKey:   "rate_limiter",
			errSubstr: "ratelimiters.RateLimiter",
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

// TestKwargsToConfigOptionsDeterministicError asserts sorted-key iteration:
// when several kwargs are invalid, the error always names the alphabetically
// first one regardless of Go's randomized map iteration order.
func TestKwargsToConfigOptionsDeterministicError(t *testing.T) {
	for range 20 {
		_, err := kwargsToConfigOptions(map[string]any{
			"zzz_unknown": 1,
			"aaa_unknown": 2,
		})
		if err == nil {
			t.Fatal("expected error")
		}
		kwargErr, ok := errors.AsType[*UnsupportedKwargError](err)
		if !ok {
			t.Fatalf("expected *UnsupportedKwargError, got %T: %v", err, err)
		}
		if kwargErr.Key != "aaa_unknown" {
			t.Fatalf("expected the sorted-first key %q to be reported, got %q",
				"aaa_unknown", kwargErr.Key)
		}
	}
}

// TestResolve_ForwardsKwargsToFactory ports Python's init_chat_model kwargs
// behavior ("init_chat_model('openai:gpt-5.5', temperature=0)" forwards
// temperature into the constructor): a fake registered provider receives the
// kwargs Resolve mapped onto modelconfig.Options, and a nil opts map when no
// kwargs are present.
func TestResolve_ForwardsKwargsToFactory(t *testing.T) {
	const provider = "test-kwargs-provider"

	var capturedOpts map[string]any
	RegisterProvider(provider, func(model string, opts map[string]any) (language.ChatModel, error) {
		capturedOpts = opts
		return language.NewFakeChatModel(), nil
	})

	spec := ChatModelSpec{
		Provider: provider,
		Model:    "gpt-5.5",
		Kwargs: map[string]any{
			"temperature": 0.25,
			"max_tokens":  128,
			"timeout":     30,
		},
	}
	if _, err := Resolve(spec); err != nil {
		t.Fatalf("Resolve returned unexpected error: %v", err)
	}

	config := configFromFactoryOpts("gpt-5.5", capturedOpts)
	if config.Temperature == nil || *config.Temperature != 0.25 {
		t.Fatalf("temperature was not forwarded: got %#v", config.Temperature)
	}
	if config.MaxTokens == nil || *config.MaxTokens != 128 {
		t.Fatalf("max_tokens was not forwarded: got %#v", config.MaxTokens)
	}
	if config.Timeout != 30*time.Second {
		t.Fatalf("timeout was not forwarded as 30s: got %v", config.Timeout)
	}
	if config.Model != "gpt-5.5" {
		t.Fatalf("positional model lost: got %q", config.Model)
	}
}

// TestResolve_RejectsUnsupportedKwargBeforeFactory asserts the kwarg mapping
// error surfaces from Resolve itself (before the factory runs) and stays
// errors.As-able.
func TestResolve_RejectsUnsupportedKwargBeforeFactory(t *testing.T) {
	const provider = "test-kwargs-reject-provider"
	factoryRan := false
	RegisterProvider(provider, func(string, map[string]any) (language.ChatModel, error) {
		factoryRan = true
		return language.NewFakeChatModel(), nil
	})

	spec := ChatModelSpec{
		Provider: provider,
		Model:    "m",
		Kwargs:   map[string]any{"stream_usage": true},
	}
	_, err := Resolve(spec)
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
	if kwargErr.Key != "stream_usage" {
		t.Fatalf("UnsupportedKwargError.Key = %q, want %q", kwargErr.Key, "stream_usage")
	}
}

// TestInitChatModel_KwargsFlowThroughResolve is the end-to-end port of
// Python's one-call usage from the init_chat_model docstring:
// init_chat_model("openai:gpt-5.5", temperature=0) — parse and kwargs in one
// InitChatModel call, construction in Resolve, temperature visible in the
// constructor input. The fake factory registers under the real "openai"
// provider name because ParseModel only accepts "provider:model" prefixes
// listed in BuiltinProviders; no partner package can be imported into this
// test binary (partners import chatmodels), so the name is free.
func TestInitChatModel_KwargsFlowThroughResolve(t *testing.T) {
	var capturedConfig modelconfig.Config
	RegisterProvider("openai", func(model string, opts map[string]any) (language.ChatModel, error) {
		capturedConfig = configFromFactoryOpts(model, opts)
		return language.NewFakeChatModel(), nil
	})

	spec, err := InitChatModel("openai:gpt-5.5",
		WithKwargs(map[string]any{"temperature": 0}),
	)
	if err != nil {
		t.Fatalf("InitChatModel returned unexpected error: %v", err)
	}
	if spec.Model != "gpt-5.5" || spec.Provider != "openai" {
		t.Fatalf("unexpected spec: %#v", spec)
	}
	if _, err := Resolve(spec); err != nil {
		t.Fatalf("Resolve returned unexpected error: %v", err)
	}
	if capturedConfig.Temperature == nil || *capturedConfig.Temperature != 0 {
		t.Fatalf("temperature=0 was not forwarded to the factory: got %#v",
			capturedConfig.Temperature)
	}
}

// TestWithKwargs_MergesAndCopies covers the option semantics: repeated
// WithKwargs merge (later keys win) and the spec holds a defensive copy, so
// mutating the caller's map after ParseModel cannot change what Resolve sees.
func TestWithKwargs_MergesAndCopies(t *testing.T) {
	kwargs := map[string]any{"temperature": 0.1, "api_key": "first"}
	spec, err := ParseModel("openai:gpt-5.5",
		WithKwargs(kwargs),
		WithKwargs(map[string]any{"api_key": "second"}),
	)
	if err != nil {
		t.Fatalf("ParseModel returned unexpected error: %v", err)
	}

	if spec.Kwargs["api_key"] != "second" {
		t.Fatalf("expected later WithKwargs to win for api_key, got %v", spec.Kwargs["api_key"])
	}
	if spec.Kwargs["temperature"] != 0.1 {
		t.Fatalf("expected merged temperature to survive, got %v", spec.Kwargs["temperature"])
	}

	// Defensive copy: mutate the caller map, spec must be unaffected.
	kwargs["temperature"] = 99
	if spec.Kwargs["temperature"] != 0.1 {
		t.Fatalf("spec aliases the caller's kwargs map: got %v", spec.Kwargs["temperature"])
	}
}

// TestParseModel_NilKwargsKeepsSpecClean asserts WithKwargs with a nil or
// empty map leaves spec.Kwargs nil, so Resolve keeps passing nil opts to the
// factory (the no-kwargs fast path).
func TestParseModel_NilKwargsKeepsSpecClean(t *testing.T) {
	spec, err := ParseModel("openai:gpt-5.5", WithKwargs(nil))
	if err != nil {
		t.Fatalf("ParseModel returned unexpected error: %v", err)
	}
	if spec.Kwargs != nil {
		t.Fatalf("expected nil Kwargs, got %#v", spec.Kwargs)
	}
}
