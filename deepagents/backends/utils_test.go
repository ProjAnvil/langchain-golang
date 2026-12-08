package backends

import (
	"errors"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestNormalizePath(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    string
		wantErr bool
	}{
		{"relative becomes rooted", "x/y", "/x/y", false},
		{"dotdot component rejected even within root", "/a/../b", "", true},
		{"trailing dotdot rejected", "a/..", "", true},
		{"dotdot via backslashes rejected", "a\\..\\b", "", true},
		{"dotdot escaping root rejected", "a/../../x", "", true},
		{"double slash collapses", "//a", "/a", false},
		{"leading dotdot rejected", "../etc/passwd", "", true},
		{"root stays root", "/", "/", false},
		{"dot segments and duplicate slashes", "/./foo//bar", "/foo/bar", false},
		{"backslashes become slashes", "a\\b\\c", "/a/b/c", false},
		{"mixed separators", "foo/bar\\baz/qux", "/foo/bar/baz/qux", false},
		{"empty normalizes like upstream", "", "/.", false},
		{"dot normalizes like upstream", ".", "/.", false},
		{"dotdot substring in filename kept", "foo..bar.txt", "/foo..bar.txt", false},
		{"tilde prefix rejected", "~/secret.txt", "", true},
		{"windows drive rejected", "D:/data/file.txt", "", true},
		{"windows drive with backslashes rejected", "C:\\Users\\file.txt", "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := NormalizePath(tt.in)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("NormalizePath(%q) = %q, want error", tt.in, got)
				}
				var opErr *Error
				if !errors.As(err, &opErr) {
					t.Fatalf("NormalizePath(%q) error %v is not *backends.Error", tt.in, err)
				}
				if opErr.Code != ErrInvalidPath {
					t.Errorf("error code = %q, want %q", opErr.Code, ErrInvalidPath)
				}
				if !strings.Contains(err.Error(), ErrInvalidPath) {
					t.Errorf("error %q does not contain literal %q", err, ErrInvalidPath)
				}
				return
			}
			if err != nil {
				t.Fatalf("NormalizePath(%q) unexpected error: %v", tt.in, err)
			}
			if got != tt.want {
				t.Errorf("NormalizePath(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}

func TestNormalizeReadBounds(t *testing.T) {
	tests := []struct {
		name      string
		offset    int
		limit     int
		wantStart int
		wantCount int
	}{
		{"passthrough", 5, 10, 5, 10},
		{"negative offset clamps to zero", -3, 10, 0, 10},
		{"zero limit is empty window", 5, 0, 5, 0},
		{"negative limit is empty window", 5, -2, 5, 0},
		{"both invalid clamp", -1, -1, 0, 0},
		{"zero offset and positive limit", 0, 3, 0, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			start, count := NormalizeReadBounds(tt.offset, tt.limit)
			if start != tt.wantStart || count != tt.wantCount {
				t.Errorf("NormalizeReadBounds(%d, %d) = (%d, %d), want (%d, %d)",
					tt.offset, tt.limit, start, count, tt.wantStart, tt.wantCount)
			}
		})
	}
}

// WTF-8 byte sequences encoding UTF-16 surrogates, as JavaScript strings
// can hold. Python's str stores these as lone surrogates; Go stores them as
// invalid UTF-8 bytes. See _encodable_text in deepagents/backends/utils.py
// (#7972).
const (
	wtf8HighD83D = "\xed\xa0\xbd" // U+D83D, high half of U+1F600
	wtf8LowDE00  = "\xed\xb8\x80" // U+DE00, low half of U+1F600
	wtf8LoneD800 = "\xed\xa0\x80" // U+D800, lone high surrogate
)

// TestEncodableText mirrors
// test_state_backend_stores_lone_surrogates_as_replacement_characters in
// deepagents/tests/unit_tests/backends/test_state_backend.py (#7972): split
// surrogate pairs rejoin, lone surrogates become U+FFFD, and the result is
// always valid UTF-8.
func TestEncodableText(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"ascii is unchanged", "hello world", "hello world"},
		{"valid UTF-8 is unchanged", "\U0001f600 café", "\U0001f600 café"},
		{"valid U+FFFD is unchanged", "a\ufffdb", "a\ufffdb"},
		{"surrogate pair rejoined", wtf8HighD83D + wtf8LowDE00, "\U0001f600"},
		{"lone low surrogate replaced", wtf8LowDE00 + " hi", "\ufffd hi"},
		{"lone high surrogate replaced", wtf8LoneD800 + " hi", "\ufffd hi"},
		{"pair plus lone surrogate", wtf8HighD83D + wtf8LowDE00 + " " + wtf8LoneD800, "\U0001f600 \ufffd"},
		{"reversed pair gives two replacements", wtf8LowDE00 + wtf8HighD83D, "\ufffd\ufffd"},
		{"invalid byte run collapses to one replacement", "a\xff\xfeb", "a\ufffdb"},
		{"invalid bytes around a lone surrogate", "\xff" + wtf8LoneD800 + "\xff", "\ufffd\ufffd\ufffd"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := EncodableText(tt.in)
			if got != tt.want {
				t.Errorf("EncodableText(%q) = %q, want %q", tt.in, got, tt.want)
			}
			if !utf8.ValidString(got) {
				t.Errorf("EncodableText(%q) = %q is not valid UTF-8", tt.in, got)
			}
		})
	}
}
