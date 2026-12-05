package cli

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
)

var cacheTTLPattern = regexp.MustCompile(`^[0-9]+(ms|s|m|h|d)$`)

// NormalizeCache validates experimental cache metadata defensively, mirroring
// langchain_model_profiles._cache._normalize_cache. It returns (value, kept)
// where kept is false when the field must be omitted. Invalid details are
// dropped and reported through warn; unknown support mechanisms are kept as
// booleans so newer provider data does not turn into a schema error.
func NormalizeCache(value any, modelID string, warn func(string)) (any, bool) {
	if value == nil || value == false {
		return value, false
	}
	cache, ok := value.(map[string]any)
	if !ok {
		warn(fmt.Sprintf("ignoring invalid or unknown cache metadata for %s: cache", modelID))
		return nil, false
	}
	var ignored []string
	normalized := map[string]any{}
	mechanisms := sortedKeys(cache)
	for _, mechanism := range mechanisms {
		options := cache[mechanism]
		if mechanism != "implicit" && mechanism != "explicit" {
			ignored = append(ignored, "cache."+mechanism)
			continue
		}
		if flag, isBool := options.(bool); isBool {
			normalized[mechanism] = flag
			continue
		}
		details, isMap := options.(map[string]any)
		if !isMap {
			ignored = append(ignored, "cache."+mechanism)
			continue
		}
		clean, rejected := normalizeCacheOptions(mechanism, details)
		normalized[mechanism] = clean
		for _, key := range rejected {
			ignored = append(ignored, "cache."+mechanism+"."+key)
		}
	}
	if len(ignored) > 0 {
		warn(fmt.Sprintf("ignoring invalid or unknown cache metadata for %s: %s",
			modelID, strings.Join(ignored, ", ")))
	}
	if len(normalized) == 0 {
		return nil, false
	}
	return normalized, true
}

func normalizeCacheOptions(mechanism string, options map[string]any) (map[string]any, []string) {
	allowed := map[string]bool{"ttl": true, "min_tokens": true}
	if mechanism == "explicit" {
		allowed["targets"] = true
		allowed["max_breakpoints"] = true
	}
	clean := map[string]any{}
	var rejected []string
	for _, key := range sortedKeys(options) {
		value := options[key]
		if allowed[key] && validCacheOption(key, value) {
			// encoding/json decodes numbers as float64; Python keeps ints.
			if key == "min_tokens" || key == "max_breakpoints" {
				n, _ := cacheInt(value)
				clean[key] = n
			} else {
				clean[key] = value
			}
			continue
		}
		rejected = append(rejected, key)
	}
	return clean, rejected
}

func validCacheOption(key string, value any) bool {
	if key == "min_tokens" || key == "max_breakpoints" {
		n, ok := cacheInt(value)
		if !ok {
			return false
		}
		if key == "max_breakpoints" {
			return n >= 1
		}
		return n >= 0
	}
	list, ok := value.([]any)
	if !ok {
		return false
	}
	for _, item := range list {
		if _, ok := item.(string); !ok {
			return false
		}
	}
	if key == "ttl" {
		for _, item := range list {
			if !cacheTTLPattern.MatchString(item.(string)) {
				return false
			}
		}
		return true
	}
	return key == "targets"
}

func sortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	return keys
}

// cacheInt accepts both Go ints and JSON-decoded integral float64 values.
func cacheInt(value any) (int, bool) {
	switch n := value.(type) {
	case int:
		return n, true
	case float64:
		if math.Trunc(n) == n && n >= math.MinInt && n <= math.MaxInt {
			return int(n), true
		}
	}
	return 0, false
}
