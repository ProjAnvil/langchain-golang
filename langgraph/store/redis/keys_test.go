package redis

import "testing"

// TestItemKey pins the colon-joined key layout and the structural escaping:
// ":" and "\" inside components are backslash-escaped so a label holding a
// separator can never alias a multi-segment namespace.
func TestItemKey(t *testing.T) {
	cases := []struct {
		namespace []string
		key       string
		want      string
	}{
		{[]string{"a"}, "k", "store:a:k"},
		{[]string{"a", "b", "c"}, "k", "store:a:b:c:k"},
		// A label with a separator is escaped, so it cannot collide with
		// the joined form of a different namespace.
		{[]string{"a:b"}, "k", `store:a\:b:k`},
		{[]string{"a"}, "k:1", `store:a:k\:1`},
		{[]string{`a\b`}, "k", `store:a\\b:k`},
		// Empty components are legal on read paths' key construction (the
		// validation layer rejects them where the store contract says so).
		{[]string{""}, "", "store::"},
	}
	for _, c := range cases {
		if got := itemKey(c.namespace, c.key); got != c.want {
			t.Errorf("itemKey(%q, %q) = %q, want %q", c.namespace, c.key, got, c.want)
		}
	}
}

// TestItemScanPattern pins the SCAN MATCH pre-filter patterns: glob-escaped
// components joined with literal separators, and the catch-all for an empty
// prefix.
func TestItemScanPattern(t *testing.T) {
	cases := []struct {
		prefix []string
		want   string
	}{
		{nil, "store:*"},
		{[]string{}, "store:*"},
		{[]string{"a"}, "store:a:*"},
		{[]string{"a", "b"}, "store:a:b:*"},
		// Glob metacharacters in labels must match literally.
		{[]string{"w*d"}, `store:w\*d:*`},
		{[]string{"w?d"}, `store:w\?d:*`},
		{[]string{"a[b"}, `store:a\[b:*`},
		// The key-level escape rides along under the glob escape.
		{[]string{"a:b"}, `store:a\\:b:*`},
	}
	for _, c := range cases {
		if got := itemScanPattern(c.prefix); got != c.want {
			t.Errorf("itemScanPattern(%q) = %q, want %q", c.prefix, got, c.want)
		}
	}
}
