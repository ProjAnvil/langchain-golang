package embeddings

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// supportedKwargKeys lists the well-known init_embeddings kwargs that Go can
// map onto modelconfig.Options. Embedding models do not sample, so the table
// is deliberately narrower than chatmodels': no temperature/max_tokens. It
// drives the error message for everything else.
var supportedKwargKeys = []string{
	"api_key",
	"base_url",
	"max_retries",
	"timeout",
}

// rejectedKwargReasons carries per-key explanations for well-known Python
// kwargs that Go must refuse rather than map. Anything not in this map and
// not in supportedKwargKeys is rejected with a generic provider-specific
// reason (see kwargsToConfigOptions).
var rejectedKwargReasons = map[string]string{
	"model": "the model is passed positionally to the provider factory; " +
		"Python raises TypeError ('got multiple values for argument model') " +
		"when init_embeddings also receives a model kwarg",
	"temperature": "embedding models do not sample; Python rejects the " +
		"unknown field at construction (pydantic) and Go rejects it at " +
		"resolve time",
	"max_tokens": "embedding models do not generate tokens; Python rejects " +
		"the unknown field at construction (pydantic) and Go rejects it at " +
		"resolve time",
}

// UnsupportedKwargError is returned by ResolveEmbeddings when an
// EmbeddingsSpec kwarg cannot be forwarded to the provider factory. It mirrors
// Python's construction-time failure for kwargs the provider class does not
// understand (pydantic unknown-field error), moved to resolve time because
// Go's generic EmbeddingsProviderFactory contract cannot express
// provider-specific kwargs. Callers can errors.As against
// *UnsupportedKwargError to inspect the offending key.
type UnsupportedKwargError struct {
	// Key is the kwarg name as passed in (e.g. "api_key").
	Key string
	// Reason explains why the key is not forwardable.
	Reason string
}

// Error renders the key and the reason it was rejected.
func (e *UnsupportedKwargError) Error() string {
	if e == nil {
		return "embeddings: unsupported kwarg"
	}
	return fmt.Sprintf("embeddings: unsupported kwarg %q: %s", e.Key, e.Reason)
}

// kwargsToConfigOptions maps init_embeddings-style kwargs onto
// modelconfig.Options, mirroring Python's forwarding of **kwargs into the
// provider embeddings class (langchain/embeddings/base.py:
// _get_embeddings_class_creator(provider)(model=model_name, **kwargs)).
//
// Mapping table (Python kwarg -> modelconfig.Option):
//
//	api_key     -> WithAPIKey     (string)
//	base_url    -> WithBaseURL    (string)
//	timeout     -> WithTimeout    (number of SECONDS, Python semantics; or a
//	                               Go time.Duration passed through as-is)
//	max_retries -> WithMaxRetries (integer; a float must be integral)
//
// Keys Go cannot express are REJECTED with a typed *UnsupportedKwargError
// instead of being silently dropped:
//
//   - "model" (the model travels positionally as the factory's first
//     argument), "temperature"/"max_tokens" (embedding models do not sample or
//     generate; Python rejects them as unknown pydantic fields);
//   - provider-specific embedding kwargs (e.g. "dimensions",
//     "chunk_size"): Python forwards them to the provider class, which
//     pydantic-validates; the Go generic EmbeddingsProviderFactory contract
//     has no channel for provider-specific kwargs, so the strict failure
//     surfaces the gap instead of dropping the value. Callers should resolve
//     first and then use the partner package's typed options (e.g.
//     openai.WithEmbeddingDimensions) for such parameters.
//
// Keys are visited in sorted order so error reporting is deterministic
// regardless of Go's randomized map iteration.
func kwargsToConfigOptions(kwargs map[string]any) ([]modelconfig.Option, error) {
	options := make([]modelconfig.Option, 0, len(kwargs))
	for _, key := range slices.Sorted(maps.Keys(kwargs)) {
		value := kwargs[key]
		switch key {
		case "api_key":
			apiKey, err := kwargString(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithAPIKey(apiKey))
		case "base_url":
			baseURL, err := kwargString(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithBaseURL(baseURL))
		case "timeout":
			timeout, err := kwargDuration(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithTimeout(timeout))
		case "max_retries":
			maxRetries, err := kwargInt(key, value)
			if err != nil {
				return nil, err
			}
			options = append(options, modelconfig.WithMaxRetries(maxRetries))
		default:
			reason, ok := rejectedKwargReasons[key]
			if !ok {
				reason = "Go can only map the well-known kwargs (" +
					strings.Join(supportedKwargKeys, ", ") +
					"); provider-specific embedding kwargs are not expressible " +
					"in the generic EmbeddingsProviderFactory contract, so use " +
					"the partner package's typed options after resolving instead"
			}
			return nil, &UnsupportedKwargError{Key: key, Reason: reason}
		}
	}
	return options, nil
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
		if float64(typed) != math.Trunc(float64(typed)) {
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
// interpreted as SECONDS, matching Python's timeout semantics (float seconds
// handed to the provider client); a time.Duration passes through unchanged as
// the Go-native spelling.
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
