package chatmodels

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/ratelimiters"
)

// factoryConfigOptionsKey is the opts-map key under which Resolve stores the
// []modelconfig.Option it derived from ChatModelSpec kwargs. The key is
// intentionally unexported: partner factories read the slice through
// FactoryConfigOptions, never by string literal, so the wire format between
// Resolve and factories stays owned by this package.
const factoryConfigOptionsKey = "chatmodels_config_options"

// FactoryConfigOptions extracts the []modelconfig.Option that Resolve derived
// from a ChatModelSpec's kwargs and stored in the opts map it hands to a
// ProviderFactory. ok is false when the factory was invoked without kwargs
// (Resolve passes a nil opts map in that case) or when the map carries no
// mapped options.
//
// Partner factories apply the returned options AFTER their own defaults so an
// explicitly supplied kwarg (Python's init_chat_model(temperature=...))
// overrides provider defaults, and BEFORE partner-package defaults that
// NewChatModel fills in for empty config fields.
func FactoryConfigOptions(opts map[string]any) ([]modelconfig.Option, bool) {
	if len(opts) == 0 {
		return nil, false
	}
	value, ok := opts[factoryConfigOptionsKey].([]modelconfig.Option)
	if !ok {
		return nil, false
	}
	return value, true
}

// supportedKwargKeys lists the well-known init_chat_model kwargs (Python,
// langchain/chat_models/base.py **kwargs docstring) that Go can map onto
// modelconfig.Options. It drives the error message for everything else.
var supportedKwargKeys = []string{
	"api_key",
	"base_url",
	"max_retries",
	"max_tokens",
	"rate_limiter",
	"temperature",
	"timeout",
}

// rejectedKwargReasons carries per-key explanations for well-known Python
// kwargs that Go must refuse rather than map. Anything not in this map and
// not in supportedKwargKeys is rejected with a generic provider-specific
// reason (see kwargsToConfigOptions).
var rejectedKwargReasons = map[string]string{
	"model": "the model is passed positionally to the provider factory; " +
		"Python raises TypeError ('got multiple values for argument model') " +
		"when the fixed-model path also receives a model kwarg",
	"configurable_fields": "configurable models are out of scope for the Go " +
		"port (InitChatModel accepts string models only)",
	"config_prefix": "configurable models are out of scope for the Go " +
		"port (InitChatModel accepts string models only)",
}

// UnsupportedKwargError is returned by Resolve (and by InitChatModel callers
// via Resolve) when a ChatModelSpec kwarg cannot be forwarded to the provider
// factory. It mirrors Python's construction-time failure for kwargs the
// provider class does not understand, moved to resolve time because Go's
// generic ProviderFactory contract cannot express provider-specific kwargs.
// Callers can errors.As against *UnsupportedKwargError to inspect the
// offending key.
type UnsupportedKwargError struct {
	// Key is the kwarg name as passed in (e.g. "temperature").
	Key string
	// Reason explains why the key is not forwardable.
	Reason string
}

// Error renders the key and the reason it was rejected.
func (e *UnsupportedKwargError) Error() string {
	if e == nil {
		return "chatmodels: unsupported kwarg"
	}
	return fmt.Sprintf("chatmodels: unsupported kwarg %q: %s", e.Key, e.Reason)
}

// kwargsToConfigOptions maps Python init_chat_model-style kwargs onto
// modelconfig.Options, mirroring Python's forwarding of **kwargs into the
// provider constructor (langchain/chat_models/base.py:
// _init_chat_model_helper -> creator_func(model=model, **kwargs)).
//
// Mapping table (Python kwarg -> modelconfig.Option):
//
//	temperature  -> WithTemperature  (number)
//	max_tokens   -> WithMaxTokens   (integer; a float must be integral)
//	timeout      -> WithTimeout     (number of SECONDS, Python semantics; or
//	                                 a Go time.Duration passed through as-is)
//	max_retries  -> WithMaxRetries  (integer; a float must be integral)
//	base_url     -> WithBaseURL     (string)
//	api_key      -> WithAPIKey      (string)
//	rate_limiter -> WithRateLimiter (a ratelimiters.RateLimiter value)
//
// Keys Go cannot express are REJECTED with a typed *UnsupportedKwargError
// instead of being silently dropped:
//
//   - "model" (Python raises TypeError for the duplicate in the fixed-model
//     path; the Go model travels positionally as the factory's first
//     argument), "configurable_fields" and "config_prefix" (configurable
//     models are out of scope);
//   - provider-specific kwargs (e.g. "reasoning_effort"): Python forwards
//     them to the provider constructor, which pydantic-validates; the Go
//     generic ProviderFactory contract has no channel for provider-specific
//     kwargs, so the strict failure surfaces the gap instead of dropping the
//     value. Callers should construct the partner model directly with its
//     typed options for such parameters.
//
// Keys are visited in sorted order so error reporting is deterministic
// regardless of Go's randomized map iteration.
func kwargsToConfigOptions(kwargs map[string]any) ([]modelconfig.Option, error) {
	options := make([]modelconfig.Option, 0, len(kwargs))
	for _, key := range slices.Sorted(maps.Keys(kwargs)) {
		value := kwargs[key]
		switch key {
		case "temperature":
			temperature, err := kwargFloat(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithTemperature(temperature))
		case "max_tokens":
			maxTokens, err := kwargInt(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithMaxTokens(maxTokens))
		case "max_retries":
			maxRetries, err := kwargInt(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithMaxRetries(maxRetries))
		case "timeout":
			timeout, err := kwargDuration(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithTimeout(timeout))
		case "base_url":
			baseURL, err := kwargString(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithBaseURL(baseURL))
		case "api_key":
			apiKey, err := kwargString(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithAPIKey(apiKey))
		case "rate_limiter":
			limiter, ok := value.(ratelimiters.RateLimiter)
			if !ok {
				return nil, &UnsupportedKwargError{
					Key:    key,
					Reason: fmt.Sprintf("want a ratelimiters.RateLimiter (e.g. ratelimiters.NewInMemory(...)), got %T", value),
				}
			}
			options = append(options, modelconfig.WithRateLimiter(limiter))
		default:
			reason, ok := rejectedKwargReasons[key]
			if !ok {
				reason = "Go can only map the well-known kwargs (" +
					strings.Join(supportedKwargKeys, ", ") +
					"); provider-specific kwargs are not expressible in the " +
					"generic ProviderFactory contract, so construct the " +
					"partner model directly with typed options instead"
			}
			return nil, &UnsupportedKwargError{Key: key, Reason: reason}
		}
	}
	return options, nil
}

// kwargFloat converts a numeric kwarg to float64 (Python's temperature and
// friends are plain numbers).
func kwargFloat(key string, value any) (float64, error) {
	switch typed := value.(type) {
	case float64:
		return typed, nil
	case float32:
		return float64(typed), nil
	case int:
		return float64(typed), nil
	case int32:
		return float64(typed), nil
	case int64:
		return float64(typed), nil
	default:
		return 0, &UnsupportedKwargError{
			Key:    key,
			Reason: fmt.Sprintf("want a number, got %T", value),
		}
	}
}

// kwargInt converts an integral kwarg to int. A float is accepted only when
// it holds an exact integer, matching how JSON decoders deliver integers.
func kwargInt(key string, value any) (int, error) {
	switch typed := value.(type) {
	case int:
		return typed, nil
	case int32:
		return int(typed), nil
	case int64:
		return int(typed), nil
	case float64:
		if typed != math.Trunc(typed) {
			return 0, &UnsupportedKwargError{
				Key:    key,
				Reason: fmt.Sprintf("want an integer, got %v", typed),
			}
		}
		return int(typed), nil
	case float32:
		if float64(typed) != math.Trunc(float64(typed)) {
			return 0, &UnsupportedKwargError{
				Key:    key,
				Reason: fmt.Sprintf("want an integer, got %v", typed),
			}
		}
		return int(typed), nil
	default:
		return 0, &UnsupportedKwargError{
			Key:    key,
			Reason: fmt.Sprintf("want an integer, got %T", value),
		}
	}
}

// kwargDuration converts a timeout kwarg to time.Duration. A bare number is
// interpreted as SECONDS, matching Python's documented "timeout: Maximum time
// (in seconds)" (langchain/chat_models/base.py **kwargs docstring); a
// time.Duration passes through unchanged as the Go-native spelling.
func kwargDuration(key string, value any) (time.Duration, error) {
	switch typed := value.(type) {
	case time.Duration:
		return typed, nil
	case int:
		return time.Duration(typed) * time.Second, nil
	case int64:
		return time.Duration(typed) * time.Second, nil
	case float64:
		return time.Duration(typed * float64(time.Second)), nil
	case float32:
		return time.Duration(float64(typed) * float64(time.Second)), nil
	default:
		return 0, &UnsupportedKwargError{
			Key:    key,
			Reason: fmt.Sprintf("want a number of seconds or a time.Duration, got %T", value),
		}
	}
}

// kwargString converts a string kwarg, Python's spelling for base_url and
// api_key.
func kwargString(key string, value any) (string, error) {
	typed, ok := value.(string)
	if !ok {
		return "", &UnsupportedKwargError{
			Key:    key,
			Reason: fmt.Sprintf("want a string, got %T", value),
		}
	}
	return typed, nil
}
