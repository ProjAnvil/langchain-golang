package backends

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseGitignoreLineEdges(t *testing.T) {
	cases := []struct {
		line     string
		wantNil  bool
		negated  bool
		dirOnly  bool
		segments []string
	}{
		{line: "# comment", wantNil: true},
		{line: "", wantNil: true},
		{line: `\#literal`, segments: []string{"**", "#literal"}},
		{line: `\!literal`, segments: []string{"**", "!literal"}},
		{line: "!keep.log", negated: true, segments: []string{"**", "keep.log"}},
		{line: "build/", dirOnly: true, segments: []string{"**", "build"}},
		{line: "/", wantNil: true},  // dir marker with nothing left
		{line: "//", wantNil: true}, // separators only, no segments
		{line: "/top/", dirOnly: true, segments: []string{"top"}},
		{line: "a/**/b", segments: []string{"a", "**", "b"}},
	}
	for _, tc := range cases {
		rule := parseGitignoreLine(tc.line)
		if tc.wantNil {
			if rule != nil {
				t.Fatalf("parseGitignoreLine(%q) = %+v, want nil", tc.line, rule)
			}
			continue
		}
		if rule == nil {
			t.Fatalf("parseGitignoreLine(%q) = nil, want a rule", tc.line)
		}
		if rule.negated != tc.negated || rule.dirOnly != tc.dirOnly ||
			strings.Join(rule.segments, "/") != strings.Join(tc.segments, "/") {
			t.Fatalf("parseGitignoreLine(%q) = %+v, want negated=%v dirOnly=%v segments=%v",
				tc.line, rule, tc.negated, tc.dirOnly, tc.segments)
		}
	}
}

func TestStripTrailingSpaces(t *testing.T) {
	cases := []struct{ in, want string }{
		{"plain", "plain"},
		{"trailing   ", "trailing"},
		{"trailing\t\t", "trailing"},
		{"kept\\ ", "kept "},
		{"kept\\  ", "kept "}, // one escaped space kept, the unescaped one stripped
		{"a\\ b c  ", "a\\ b c"},
	}
	for _, tc := range cases {
		if got := stripTrailingSpaces(tc.in); got != tc.want {
			t.Fatalf("stripTrailingSpaces(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestIgnoreCascadeLayerScopesToItsSubtree(t *testing.T) {
	// A layer anchored at "sub" must not govern paths outside it: the walk
	// below "sub" carries the layer, and a sibling path skips it (the
	// prefix-continue branch in ignoreCascade.ignored).
	cascade := ignoreCascade{layers: []ignoreLayer{
		{relSlash: "sub", rules: []gitignoreRule{
			{segments: []string{"**", "*.log"}},
		}},
	}}
	if !cascade.ignored("sub/a.log", false) {
		t.Fatal("a.log under sub should be ignored")
	}
	if cascade.ignored("elsewhere/a.log", false) {
		t.Fatal("a.log outside the layer's subtree must not match its rules")
	}
}

func TestWalkIgnoreSkipsNonRegularFiles(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "real.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(dir, "real.txt"), filepath.Join(dir, "link.txt")); err != nil {
		t.Skipf("symlink: %v", err)
	}
	var files []string
	if err := walkIgnore(t.Context(), dir, "", &ignoreCascade{}, &files); err != nil {
		t.Fatalf("walkIgnore: %v", err)
	}
	if len(files) != 1 || filepath.Base(files[0]) != "real.txt" {
		t.Fatalf("files = %v, want only real.txt (symlinks are never listed)", files)
	}
}

func TestUserExcludesFilePathPrefersXDG(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", "/custom-xdg")
	if got := userExcludesFilePath(); got != filepath.Join("/custom-xdg", "git", "ignore") {
		t.Fatalf("userExcludesFilePath() = %q, want the XDG path", got)
	}
}
