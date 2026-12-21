package modelconfig

import (
	"maps"
	"net/http"
	"time"

	"github.com/projanvil/langchain-golang/core/ratelimiters"
)

// CredentialsProvider mints bearer tokens for providers that authenticate
// without a static API key, such as workload identity federation. It is the
// Go analog of Python's anthropic.lib.credentials.AccessTokenProvider. The
// implementation owns refresh and error handling; an empty token means no
// credential is available for this request.
type CredentialsProvider interface {
	BearerToken() string
}

// Config is the normalized provider model configuration.
type Config struct {
	Model                  string
	BaseURL                string
	APIKey                 string
	AuthToken              string
	Credentials            CredentialsProvider
	Headers                map[string]string
	Temperature            *float64
	MaxTokens              *int
	Timeout                time.Duration
	MaxRetries             int
	RetryDelay             time.Duration
	RetryBackoffMultiplier float64
	RetryMaxDelay          time.Duration
	HTTPClient             *http.Client
	// RateLimiter gates every provider request, mirroring Python
	// BaseChatModel.rate_limiter (chat_models.py:402,
	// ChatOpenAI/ChatAnthropic(rate_limiter=...)). It is acquired blocking
	// before each request — after the global LLM cache lookup and before the
	// HTTP call in the invoke path (chat_models.py:2153-2157), and before a
	// stream is opened (chat_models.py:918-919) — so cache hits are never
	// rate limited. The limiter is shared, not cloned (Python likewise
	// excludes it from serialization but keeps the instance at runtime), and
	// never takes part in cache keys.
	RateLimiter ratelimiters.RateLimiter
	// TiktokenModelName overrides the model name used for token counting,
	// mirroring Python ChatOpenAI(tiktoken_model_name=...).
	TiktokenModelName string
	Extra             map[string]any
}

// Option configures a model Config.
type Option func(*Config)

// New creates a normalized config.
func New(opts ...Option) Config {
	cfg := Config{
		MaxRetries: 2,
		Headers:    map[string]string{},
		Extra:      map[string]any{},
	}
	for _, opt := range opts {
		opt(&cfg)
	}
	return cfg
}

// WithModel sets the model name.
func WithModel(model string) Option {
	return func(cfg *Config) {
		cfg.Model = model
	}
}

// WithBaseURL sets the provider base URL.
func WithBaseURL(baseURL string) Option {
	return func(cfg *Config) {
		cfg.BaseURL = baseURL
	}
}

// WithAPIKey sets the provider API key.
func WithAPIKey(apiKey string) Option {
	return func(cfg *Config) {
		cfg.APIKey = apiKey
	}
}

// WithAuthToken sets a bearer token sent in the Authorization header.
func WithAuthToken(token string) Option {
	return func(cfg *Config) {
		cfg.AuthToken = token
	}
}

// WithCredentials sets a bearer-token provider. A static AuthToken wins when
// both are configured, matching Python's static-credential precedence.
func WithCredentials(provider CredentialsProvider) Option {
	return func(cfg *Config) {
		cfg.Credentials = provider
	}
}

// WithHeader sets one provider header.
func WithHeader(name string, value string) Option {
	return func(cfg *Config) {
		if cfg.Headers == nil {
			cfg.Headers = map[string]string{}
		}
		cfg.Headers[name] = value
	}
}

// WithTemperature sets model sampling temperature.
func WithTemperature(temperature float64) Option {
	return func(cfg *Config) {
		cfg.Temperature = &temperature
	}
}

// WithMaxTokens sets the maximum generated token count.
func WithMaxTokens(maxTokens int) Option {
	return func(cfg *Config) {
		cfg.MaxTokens = &maxTokens
	}
}

// WithTimeout sets request timeout.
func WithTimeout(timeout time.Duration) Option {
	return func(cfg *Config) {
		cfg.Timeout = timeout
	}
}

// WithMaxRetries sets retry count.
func WithMaxRetries(maxRetries int) Option {
	return func(cfg *Config) {
		cfg.MaxRetries = maxRetries
	}
}

// WithRetryDelay sets the initial delay between retry attempts.
func WithRetryDelay(delay time.Duration) Option {
	return func(cfg *Config) {
		cfg.RetryDelay = delay
	}
}

// WithRetryBackoffMultiplier sets the multiplier applied to each retry delay.
func WithRetryBackoffMultiplier(multiplier float64) Option {
	return func(cfg *Config) {
		cfg.RetryBackoffMultiplier = multiplier
	}
}

// WithRetryMaxDelay caps the delay between retry attempts.
func WithRetryMaxDelay(delay time.Duration) Option {
	return func(cfg *Config) {
		cfg.RetryMaxDelay = delay
	}
}

// WithHTTPClient sets a custom HTTP client.
func WithHTTPClient(client *http.Client) Option {
	return func(cfg *Config) {
		cfg.HTTPClient = client
	}
}

// WithRateLimiter installs a limiter acquired before every provider request,
// mirroring Python ChatOpenAI(rate_limiter=...) / ChatAnthropic(
// rate_limiter=...) over BaseChatModel.rate_limiter (chat_models.py:402).
// The limiter is acquired blocking — with Python's InMemoryRateLimiter
// semantics (rate_limiters.py:195-248: poll the token bucket until a token
// is available) — adapted to Go by aborting the wait on ctx cancellation
// (Python's blocking loop has no interruption path; the port maps ctx
// cancellation to an error instead of waiting out the token window). The
// acquire sits after the global LLM cache lookup and before the HTTP request
// (chat_models.py:2153-2157: "we usually don't want to rate limit cache
// lookups, but we do want to rate limit API requests"), and before a stream
// is opened (chat_models.py:918-919, 1055-1056). The limiter instance is
// shared by the model and never part of a cache key (test_rate_limiting.py:
// 212-224).
func WithRateLimiter(limiter ratelimiters.RateLimiter) Option {
	return func(cfg *Config) {
		cfg.RateLimiter = limiter
	}
}

// WithTiktokenModelName overrides the model name used to pick the token
// encoding, mirroring Python ChatOpenAI(tiktoken_model_name=...).
func WithTiktokenModelName(name string) Option {
	return func(cfg *Config) {
		cfg.TiktokenModelName = name
	}
}

// WithExtra stores a provider-specific option.
func WithExtra(name string, value any) Option {
	return func(cfg *Config) {
		if cfg.Extra == nil {
			cfg.Extra = map[string]any{}
		}
		cfg.Extra[name] = value
	}
}

// Clone returns a defensive copy with independent maps and scalar pointers.
// Nil Headers and Extra maps become writable empty maps. The RateLimiter is
// carried over by value (interface copy) and stays shared with the original,
// mirroring Python, where serialization drops the limiter but the runtime
// instance is reused across copies.
func (cfg Config) Clone() Config {
	out := cfg
	out.Headers = make(map[string]string, len(cfg.Headers))
	maps.Copy(out.Headers, cfg.Headers)
	out.Extra = make(map[string]any, len(cfg.Extra))
	maps.Copy(out.Extra, cfg.Extra)
	if cfg.Temperature != nil {
		out.Temperature = new(*cfg.Temperature)
	}
	if cfg.MaxTokens != nil {
		out.MaxTokens = new(*cfg.MaxTokens)
	}
	return out
}
