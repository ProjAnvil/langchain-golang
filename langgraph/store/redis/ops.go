package redis

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/langgraph/store"
)

// The helpers below mirror the unexported helpers of langgraph/store
// (memory.go/store.go) line for line: the Redis store must satisfy the same
// contract suite (storetest.Run/RunSemantic) as the in-memory store, and the
// Go store contract — not the Python store's FT-query semantics — defines
// filtering, ranking, and validation here. Keep the copies in sync with
// langgraph/store/memory.go.

// validateNamespace mirrors store.validateNamespace (Python's
// _validate_namespace) and is applied on Put: labels must be non-empty and
// free of "." and NUL, and the reserved "langgraph" root is rejected.
func validateNamespace(namespace []string) error {
	if len(namespace) == 0 {
		return fmt.Errorf("%w: namespace cannot be empty", store.ErrInvalidNamespace)
	}
	if err := validateNamespaceLabels(namespace); err != nil {
		return err
	}
	if namespace[0] == "langgraph" {
		return fmt.Errorf("%w: root label cannot be %q", store.ErrInvalidNamespace, "langgraph")
	}
	return nil
}

// validateNamespaceLabels mirrors store.validateNamespaceLabels (Python's
// _validate_namespace_labels, #9383) and is applied to EVERY entry point —
// Get, Delete, Search prefixes, and ListNamespaces prefix/suffix, like the
// in-memory store — not just Put. The NUL rejection is load-bearing on read
// paths too: without it Get(["a\x00b"]) would read — and Delete destroy —
// the item of ["a","b"] through a colliding key.
func validateNamespaceLabels(namespace []string) error {
	for _, label := range namespace {
		if label == "" {
			return fmt.Errorf("%w: namespace labels cannot be empty strings; got %v", store.ErrInvalidNamespace, namespace)
		}
		if strings.Contains(label, ".") {
			return fmt.Errorf("%w: namespace label %q cannot contain periods", store.ErrInvalidNamespace, label)
		}
		if strings.ContainsRune(label, '\x00') {
			return fmt.Errorf("%w: namespace label %q cannot contain NUL bytes", store.ErrInvalidNamespace, label)
		}
	}
	return nil
}

// joinNS renders a namespace slice as a stable sort key: labels joined by a
// NUL byte, exactly like store.joinNS. Unambiguous because every entry point
// rejects labels containing NUL (validateNamespaceLabels). Used ONLY for
// ordering and dedupe — prefix matching always compares the decoded []string
// element-wise.
func joinNS(namespace []string) string {
	return strings.Join(namespace, "\x00")
}

// namespaceHasPrefix reports whether ns starts with prefix element-wise.
func namespaceHasPrefix(ns, prefix []string) bool {
	if len(ns) < len(prefix) {
		return false
	}
	for i, p := range prefix {
		if ns[i] != p {
			return false
		}
	}
	return true
}

// namespaceHasSuffix reports whether ns ends with suffix element-wise.
func namespaceHasSuffix(ns, suffix []string) bool {
	if len(ns) < len(suffix) {
		return false
	}
	off := len(ns) - len(suffix)
	for i, s := range suffix {
		if ns[off+i] != s {
			return false
		}
	}
	return true
}

// candidate pairs a filtered item with its field vectors (empty for the
// non-semantic path, or for items whose fields were never embedded).
type candidate struct {
	item *store.Item
	vecs [][]float64
}

// searchUnranked implements the non-semantic Search path: deterministic
// (namespace, key) order, then offset/limit pagination. All scores are zero.
// Mirrors the in-memory store's searchUnranked.
func searchUnranked(picks []candidate, offset, limit int) []store.SearchItem {
	slices.SortFunc(picks, func(a, b candidate) int {
		return cmp.Or(
			strings.Compare(joinNS(a.item.Namespace), joinNS(b.item.Namespace)),
			cmp.Compare(a.item.Key, b.item.Key),
		)
	})
	if offset >= len(picks) {
		return []store.SearchItem{}
	}
	picks = picks[offset:]
	if limit < len(picks) {
		picks = picks[:limit]
	}
	out := make([]store.SearchItem, len(picks))
	for i, p := range picks {
		out[i] = store.SearchItem{Item: *p.item}
	}
	return out
}

// searchRanked implements the semantic Search path, mirroring Python's
// _batch_search through the in-memory store's searchRanked: cosine-score
// every candidate that has vectors (max-pooling across its fields), sort
// descending with a deterministic (namespace, key) tie-break, slice
// [offset, offset+limit), then pad with unembedded candidates (score 0)
// whenever the window is shorter than limit — including the corner case of
// padding after a large offset.
func searchRanked(picks []candidate, queryVec []float64, offset, limit int) []store.SearchItem {
	type scored struct {
		score float64
		item  *store.Item
	}
	var ranked []scored
	var scoreless []*store.Item
	for _, p := range picks {
		if len(p.vecs) == 0 {
			scoreless = append(scoreless, p.item)
			continue
		}
		best := math.Inf(-1)
		for _, v := range p.vecs {
			if s := cosineSimilarity(queryVec, v); s > best {
				best = s
			}
		}
		ranked = append(ranked, scored{score: best, item: p.item})
	}
	slices.SortFunc(ranked, func(a, b scored) int {
		return cmp.Or(
			cmp.Compare(b.score, a.score),
			strings.Compare(joinNS(a.item.Namespace), joinNS(b.item.Namespace)),
			cmp.Compare(a.item.Key, b.item.Key),
		)
	})

	var kept []scored
	if offset < len(ranked) {
		window := ranked[offset:]
		if limit < len(window) {
			window = window[:limit]
		}
		kept = append(kept, window...)
	}
	if len(kept) < limit && len(scoreless) > 0 {
		slices.SortFunc(scoreless, func(a, b *store.Item) int {
			return cmp.Or(
				strings.Compare(joinNS(a.Namespace), joinNS(b.Namespace)),
				cmp.Compare(a.Key, b.Key),
			)
		})
		n := min(limit-len(kept), len(scoreless))
		for _, item := range scoreless[:n] {
			kept = append(kept, scored{score: 0, item: item})
		}
	}

	out := make([]store.SearchItem, len(kept))
	for i, p := range kept {
		out[i] = store.SearchItem{Item: *p.item, Score: p.score}
	}
	return out
}

// cosineSimilarity computes the cosine similarity of a and b with the
// in-memory store's exact semantics: the dot product truncates at the
// shorter vector while the norms use the full vectors, and a zero-norm
// vector scores 0 instead of dividing by zero.
func cosineSimilarity(a, b []float64) float64 {
	n := min(len(b), len(a))
	var dot, normA, normB float64
	for i := range n {
		dot += a[i] * b[i]
	}
	for _, x := range a {
		normA += x * x
	}
	for _, x := range b {
		normB += x * x
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// compareValues mirrors the in-memory store's _compare_values equivalent: a
// map filter whose keys all start with "$" applies comparison operators; a
// map filter otherwise matches a nested map recursively; a slice filter
// matches a slice element-wise; anything else is deep equality.
func compareValues(itemValue, filterValue any) bool {
	switch fv := filterValue.(type) {
	case map[string]any:
		hasOp := false
		for k := range fv {
			if strings.HasPrefix(k, "$") {
				hasOp = true
				break
			}
		}
		if hasOp {
			for opKey, opVal := range fv {
				if !applyOperator(itemValue, opKey, opVal) {
					return false
				}
			}
			return true
		}
		iv, ok := itemValue.(map[string]any)
		if !ok {
			return false
		}
		for k, v := range fv {
			if !compareValues(iv[k], v) {
				return false
			}
		}
		return true
	case []any:
		iv, ok := itemValue.([]any)
		if !ok || len(iv) != len(fv) {
			return false
		}
		for i, v := range fv {
			if !compareValues(iv[i], v) {
				return false
			}
		}
		return true
	default:
		return reflect.DeepEqual(itemValue, filterValue)
	}
}

// applyOperator mirrors the in-memory store's operator table. Range
// operators ($gt/$gte/$lt/$lte) coerce both operands to float64; a
// non-numeric operand makes the comparison false (Python raises ValueError
// and fails the whole batch; Go treats it as no-match so a bad filter
// narrows to zero results rather than erroring the Search).
func applyOperator(value any, operator string, opValue any) bool {
	switch operator {
	case "$eq":
		return reflect.DeepEqual(value, opValue)
	case "$ne":
		return !reflect.DeepEqual(value, opValue)
	case "$gt":
		a, ok1 := toFloat64(value)
		b, ok2 := toFloat64(opValue)
		return ok1 && ok2 && a > b
	case "$gte":
		a, ok1 := toFloat64(value)
		b, ok2 := toFloat64(opValue)
		return ok1 && ok2 && a >= b
	case "$lt":
		a, ok1 := toFloat64(value)
		b, ok2 := toFloat64(opValue)
		return ok1 && ok2 && a < b
	case "$lte":
		a, ok1 := toFloat64(value)
		b, ok2 := toFloat64(opValue)
		return ok1 && ok2 && a <= b
	default:
		return false
	}
}

// toFloat64 coerces Go numeric kinds to float64. Returns (0, false) for
// non-numeric values.
func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case int:
		return float64(x), true
	case int8:
		return float64(x), true
	case int16:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint:
		return float64(x), true
	case uint8:
		return float64(x), true
	case uint16:
		return float64(x), true
	case uint32:
		return float64(x), true
	case uint64:
		return float64(x), true
	case float32:
		return float64(x), true
	case float64:
		return x, true
	default:
		return 0, false
	}
}

// embedFields embeds the given index fields of value, mirroring the
// in-memory store's embedFields (Python's _extract_texts → embed_documents
// pipeline for a single Put). It returns a fresh field→vector map (nil when
// no field yields text).
func embedFields(ctx context.Context, embed embeddings.Embeddings, value map[string]any, fields []string) (map[string][]float64, error) {
	var texts, used []string
	for _, field := range fields {
		text, ok, err := textAtField(value, field)
		if err != nil {
			return nil, fmt.Errorf("render index field %q: %w", field, err)
		}
		if !ok {
			continue
		}
		texts = append(texts, text)
		used = append(used, field)
	}
	if len(texts) == 0 {
		return nil, nil
	}
	vectors, err := embed.EmbedDocuments(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embed fields %v: %w", used, err)
	}
	if len(vectors) != len(texts) {
		return nil, fmt.Errorf("embedder returned %d vectors for %d texts", len(vectors), len(texts))
	}
	out := make(map[string][]float64, len(used))
	for i, field := range used {
		out[field] = append([]float64(nil), vectors[i]...)
	}
	return out, nil
}

// textAtField renders the text Python's get_text_at_path would embed for a
// simple index field: "$" encodes the whole value as sorted-key JSON; a
// named field embeds a string as-is, a map or slice as sorted-key JSON, and
// any other scalar via scalarText. A missing or nil field yields no text.
func textAtField(value map[string]any, field string) (string, bool, error) {
	var v any = value
	if field != "$" {
		raw, ok := value[field]
		if !ok || raw == nil {
			return "", false, nil
		}
		v = raw
	}
	switch x := v.(type) {
	case string:
		return x, true, nil
	case map[string]any, []any:
		encoded, err := json.Marshal(x)
		if err != nil {
			return "", false, err
		}
		return string(encoded), true, nil
	default:
		return scalarText(v), true, nil
	}
}

// scalarText approximates Python's str() for non-string scalars (see the
// in-memory store's scalarText for the documented formatting divergences).
func scalarText(v any) string {
	switch x := v.(type) {
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int:
		return strconv.FormatInt(int64(x), 10)
	case int8:
		return strconv.FormatInt(int64(x), 10)
	case int16:
		return strconv.FormatInt(int64(x), 10)
	case int32:
		return strconv.FormatInt(int64(x), 10)
	case int64:
		return strconv.FormatInt(x, 10)
	case uint:
		return strconv.FormatUint(uint64(x), 10)
	case uint8:
		return strconv.FormatUint(uint64(x), 10)
	case uint16:
		return strconv.FormatUint(uint64(x), 10)
	case uint32:
		return strconv.FormatUint(uint64(x), 10)
	case uint64:
		return strconv.FormatUint(x, 10)
	case float32:
		return strconv.FormatFloat(float64(x), 'g', -1, 32)
	case float64:
		return strconv.FormatFloat(x, 'g', -1, 64)
	default:
		return fmt.Sprint(v)
	}
}
