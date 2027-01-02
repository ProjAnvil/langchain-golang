package redis

import "strings"

// Key layout. Every item is one hash under a single prefix, mirroring
// Python's STORE_PREFIX ("store"):
//
//	store:{ns}:{key}   HASH   one item (see doc.go for the fields)
//
// Keys are write-only constructs: reads build keys from validated namespace
// slices and enumerate with SCAN, and every hash carries its namespace and
// key verbatim, so no code ever parses a key back into components — the
// escaping below exists only to keep constructed keys unambiguous and SCAN
// patterns literal. The scheme is the same one langgraph/checkpoint/redis/
// keys.go uses (escape the two characters that would be mistaken for
// structure, then glob-escape for SCAN MATCH).
const (
	itemPrefix = "store:"
	// readBatchSize is how many hashes one pipeline loads, the size of
	// Python's FILTER_READ_SIZE (base.py).
	readBatchSize = 100
)

// Hash field names.
const (
	fieldNamespace = "ns"
	fieldKey       = "key"
	fieldValueType = "value_type"
	fieldValue     = "value"
	fieldCreatedAt = "created_at"
	fieldUpdatedAt = "updated_at"
	fieldVectors   = "vectors"
)

// keyEscaper escapes the two characters that would make a component
// ambiguous inside a colon-joined key: ":" (the separator) and "\" (the
// escape character itself). Unlike Python's TokenEscaper this needs no
// query-syntax awareness — nothing downstream builds an FT query from these
// strings.
var keyEscaper = strings.NewReplacer(`\`, `\\`, `:`, `\:`)

// globEscaper escapes Redis glob metacharacters so a key-escaped component
// can be embedded literally in a SCAN MATCH pattern.
var globEscaper = strings.NewReplacer(
	`\`, `\\`,
	`*`, `\*`,
	`?`, `\?`,
	`[`, `\[`,
	`]`, `\]`,
)

// escapeKeyComponent makes one key component safe for colon-joining.
func escapeKeyComponent(s string) string { return keyEscaper.Replace(s) }

// globComponent renders one key component literal inside a SCAN MATCH
// pattern: key-escaped first, then glob-escaped.
func globComponent(s string) string { return globEscaper.Replace(escapeKeyComponent(s)) }

// itemKey is the hash key for one store item: the namespace labels and the
// key, each escaped, joined with ":".
func itemKey(namespace []string, key string) string {
	parts := make([]string, 0, len(namespace)+1)
	for _, label := range namespace {
		parts = append(parts, escapeKeyComponent(label))
	}
	parts = append(parts, escapeKeyComponent(key))
	return itemPrefix + strings.Join(parts, ":")
}

// itemScanPattern pre-filters the SCAN for a namespace prefix. It is a
// superset filter only: the authoritative match is the element-wise
// namespace comparison on the decoded hash (namespaceHasPrefix), because a
// joined-prefix pattern cannot distinguish escaped separators inside one
// label from real label boundaries. An empty prefix matches every item.
func itemScanPattern(prefix []string) string {
	if len(prefix) == 0 {
		return itemPrefix + "*"
	}
	parts := make([]string, len(prefix))
	for i, label := range prefix {
		parts[i] = globComponent(label)
	}
	return itemPrefix + strings.Join(parts, ":") + ":*"
}
