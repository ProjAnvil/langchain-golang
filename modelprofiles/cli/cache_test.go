package cli

import (
	"fmt"
	"strings"
	"testing"
)

// Mirrors libs/model-profiles/tests/unit_tests/test_cache.py (#42204).
func TestNormalizeCache(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value any
		want  any
		keep  bool
		warns bool
	}{
		{"nil", nil, nil, false, false},
		{"false", false, false, false, false},
		{"true", true, nil, false, true},
		{"string", "unsupported", nil, false, true},
		{"empty", map[string]any{}, nil, false, false},
		{"flags", map[string]any{"implicit": false, "explicit": true}, map[string]any{"implicit": false, "explicit": true}, true, false},
		{"bad implicit", map[string]any{"implicit": []any{}}, nil, false, true},
		{"unknown mechanism", map[string]any{"future_mechanism": true}, nil, false, true},
		{"implicit details", map[string]any{"implicit": map[string]any{"ttl": []any{"5m", "1h", "30s", "10ms", "1d"}, "min_tokens": 0}}, map[string]any{"implicit": map[string]any{"ttl": []any{"5m", "1h", "30s", "10ms", "1d"}, "min_tokens": 0}}, true, false},
		{"explicit details", map[string]any{"explicit": map[string]any{"targets": []any{"tool_results"}, "max_breakpoints": 4}}, map[string]any{"explicit": map[string]any{"targets": []any{"tool_results"}, "max_breakpoints": 4}}, true, false},
		{"mixed bad", map[string]any{"explicit": map[string]any{"ttl": []any{"5m", "forever"}, "targets": []any{1}, "min_tokens": true, "max_breakpoints": 0}}, map[string]any{"explicit": map[string]any{}}, true, true},
		{"implicit bad", map[string]any{"implicit": map[string]any{"ttl": "5m", "min_tokens": -1, "targets": []any{"tools"}, "future": true}}, map[string]any{"implicit": map[string]any{}}, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			warnings := 0
			got, keep := NormalizeCache(tc.value, "test-model", func(msg string) {
				warnings++
				if !contains(msg, "test-model") {
					t.Errorf("warning %q lacks model id", msg)
				}
			})
			if keep != tc.keep || !deepEqual(got, tc.want) {
				t.Fatalf("NormalizeCache() = (%#v, %t), want (%#v, %t)", got, keep, tc.want, tc.keep)
			}
			if (warnings > 0) != tc.warns {
				t.Fatalf("warnings = %d, want warns=%t", warnings, tc.warns)
			}
		})
	}
}

func deepEqual(a, b any) bool {
	return fmtSprint(a) == fmtSprint(b)
}

func fmtSprint(v any) string { return fmt.Sprintf("%#v", v) }

func contains(s, sub string) bool { return strings.Contains(s, sub) }
