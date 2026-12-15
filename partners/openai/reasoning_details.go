package openai

import (
	"reflect"
	"strings"
)

// Outbound reasoning replay helpers for OpenAI-compatible providers whose
// Python packages serialize per-message reasoning kwargs back onto the wire
// (langchain_openrouter._convert_message_to_dict, chat_models.py:1257-1371,
// issue-#2 follow-up). Python's `_merge_reasoning_details` /
// `_strip_ephemeral_reasoning_ids` are ported here faithfully; they are only
// exercised on the Chat Completions request path when WithReasoningReplay is
// set (openaicompat's openrouter factory).

// mergeReasoningDetails ports langchain_openrouter._merge_reasoning_details
// (chat_models.py:1230-1282): it merges fragmented `reasoning_details`
// entries produced by streaming chunk concatenation before the next API
// turn, undoing the fragmentation that would otherwise make OpenRouter
// reject the malformed thinking block with `Invalid signature`
// (BadRequestResponseError).
//
// Consecutive entries sharing (type, index) group into one; entries without
// an `index` (or any non-dict item) pass through unchanged, since
// non-streaming responses legitimately carry multiple distinct entries and
// without an index fragments cannot be told apart from them. A list with
// zero or one items passes through unchanged.
func mergeReasoningDetails(details []any) []any {
	if len(details) <= 1 {
		return details
	}
	merged := make([]any, 0, len(details))
	i := 0
	for i < len(details) {
		entry, ok := details[i].(map[string]any)
		// Without an index we cannot distinguish streaming fragments from
		// distinct non-streaming entries, so leave them alone. Same for any
		// non-dict items that may have slipped in upstream.
		if !ok || entry["index"] == nil {
			merged = append(merged, details[i])
			i++
			continue
		}
		entryType := reasoningTypeOf(entry)
		run := []map[string]any{entry}
		i++
		for i < len(details) {
			nxt, ok := details[i].(map[string]any)
			if !ok || !reasoningValueEqual(reasoningTypeOf(nxt), entryType) ||
				!reasoningValueEqual(nxt["index"], entry["index"]) {
				break
			}
			run = append(run, nxt)
			i++
		}
		// A run of one stays byte-identical (the run-merge would drop
		// null-valued keys; Python appends the original entry instead).
		if len(run) == 1 {
			merged = append(merged, entry)
			continue
		}
		merged = append(merged, mergeReasoningRun(run))
	}
	return merged
}

// mergeReasoningRun ports langchain_openrouter._merge_reasoning_run
// (chat_models.py:1187-1203): within one consecutive same-(type, index) run
// `text` values concatenate in order (truthy values only, mirroring Python's
// `if v:`) while every other key takes last-non-None-wins semantics —
// Anthropic-style reasoning streams emit a single signature-bearing fragment
// at the end of the block, so repeated strings are not concatenated.
func mergeReasoningRun(run []map[string]any) map[string]any {
	merged := map[string]any{}
	var textParts []string
	hasText := false
	for _, frag := range run {
		for k, v := range frag {
			if k == "text" {
				hasText = true
				if s, ok := v.(string); ok && s != "" {
					textParts = append(textParts, s)
				}
				continue
			}
			if v != nil {
				merged[k] = v
			}
		}
	}
	if hasText {
		merged["text"] = strings.Join(textParts, "")
	}
	return merged
}

// reasoningTypeOf reads entry["type"] with Python's .get("type", "") default
// so entries lacking the key compare equal to each other.
func reasoningTypeOf(entry map[string]any) any {
	if v, ok := entry["type"]; ok {
		return v
	}
	return ""
}

// reasoningValueEqual compares two wire-decoded values the way Python's `==`
// does for the types OpenRouter reasoning_details carry: numbers compare
// across Go's numeric widths (JSON decoding yields float64, but callers may
// hand-build kwargs with ints — Python 0 == 0.0), everything else uses deep
// equality.
func reasoningValueEqual(a, b any) bool {
	return reflect.DeepEqual(normalizeReasoningNumber(a), normalizeReasoningNumber(b))
}

// normalizeReasoningNumber coerces Go numeric widths to float64 (the JSON
// decode type) so int and float64 indexes of the same value compare equal.
func normalizeReasoningNumber(v any) any {
	switch n := v.(type) {
	case int:
		return float64(n)
	case int8:
		return float64(n)
	case int16:
		return float64(n)
	case int32:
		return float64(n)
	case int64:
		return float64(n)
	case uint:
		return float64(n)
	case uint8:
		return float64(n)
	case uint16:
		return float64(n)
	case uint32:
		return float64(n)
	case uint64:
		return float64(n)
	case float32:
		return float64(n)
	default:
		return v
	}
}

// stripEphemeralReasoningIDs ports
// langchain_openrouter._strip_ephemeral_reasoning_ids
// (chat_models.py:1206-1218): it recursively rebuilds lists and dicts,
// dropping any "id" key whose string value starts with "rs_" — OpenAI
// Responses reasoning item IDs that the upstream API rejects on replay.
// Everything else passes through; the input is never mutated.
func stripEphemeralReasoningIDs(value any) any {
	switch v := value.(type) {
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = stripEphemeralReasoningIDs(item)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(v))
		for key, item := range v {
			if key == "id" {
				if s, ok := item.(string); ok && strings.HasPrefix(s, "rs_") {
					continue
				}
			}
			out[key] = stripEphemeralReasoningIDs(item)
		}
		return out
	default:
		return value
	}
}
