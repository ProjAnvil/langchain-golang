package backends

import "testing"

func TestMatchGlob(t *testing.T) {
	tests := []struct {
		name    string
		pattern string
		path    string
		want    bool
	}{
		{"single segment wildcard matches", "a/*.go", "a/b.go", true},
		{"single segment wildcard does not span slash", "a/*.go", "a/b/c.go", false},
		{"double star spans directories", "a/**/*.go", "a/b/c.go", true},
		{"double star matches zero directories", "a/**/*.go", "a/c.go", true},
		{"double star alone matches everything", "**", "a/b/c.go", true},
		{"question mark matches one char", "a?c/go.mod", "abc/go.mod", true},
		{"question mark requires a char", "a?c/go.mod", "ac/go.mod", false},
		{"character class matches member", "[abc]/x.txt", "b/x.txt", true},
		{"character class rejects non member", "[abc]/x.txt", "d/x.txt", false},
		{"braces match literally", "a.{x,y}", "a.{x,y}", true},
		{"no brace expansion", "a.{x,y}", "a.x", false},
		{"full path must match", "a/*.go", "b/b.go", false},
		{"rooted pattern matches rooted path", "/a/*.go", "/a/b.go", true},
		{"rooted pattern rejects unrooted path", "/a/*.go", "a/b.go", false},

		// Dotfile semantics (wcmatch without DOTMATCH, UP utils.py:271-274):
		// a name segment starting with '.' matches only pattern segments
		// that also start with '.'.
		{"star does not match dotfile basename", "*.py", ".hidden.py", false},
		{"doublestar alone skips dotfile", "**", ".git", false},
		{"doublestar does not descend into dotdir", "**/config", ".git/config", false},
		{"doublestar glob skips dotdir contents", "**/*.yml", ".github/workflows/ci.yml", false},
		{"pattern with explicit dot matches dotdir", ".github/**/*.yml", ".github/workflows/ci.yml", true},
		{"dot wildcard matches dotfile", ".*", ".git", true},
		{"literal dot segment matches", ".git/config", ".git/config", true},
		{"dot rule applies at any depth", "a/*.py", "a/.b.py", false},
		{"dot inside a name is not a dotfile", "*.py", "a..py", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := MatchGlob(tt.pattern, tt.path); got != tt.want {
				t.Errorf("MatchGlob(%q, %q) = %v, want %v", tt.pattern, tt.path, got, tt.want)
			}
		})
	}
}

// TestMatchPermissionGlob mirrors TestHiddenPathPermissions in
// deepagents/tests/unit_tests/test_permissions.py (#8066). Permission rules
// use wcmatch with DOTGLOB, so '*' and '**' cover hidden path components.
func TestMatchPermissionGlob(t *testing.T) {
	tests := []struct {
		name    string
		pattern string
		path    string
		want    bool
	}{
		{"globstar covers hidden root file", "/**", "/.hidden.txt", true},
		{"globstar covers hidden nested file", "/**", "/secrets/.env", true},
		{"globstar covers hidden directory", "/**", "/.private/key.txt", true},
		{"globstar covers dot segments at depth", "/**", "/a/.b/.c/d.txt", true},
		{"star matches hidden basename", "/*", "/.env", true},
		{"star matches hidden basename in subdir", "/secrets/*", "/secrets/.env", true},
		{"globstar descends into dot directory", "/secrets/**", "/secrets/.ssh/id_rsa", true},
		{"globstar plus suffix matches hidden dir", "/**/*.txt", "/.private/key.txt", true},
		{"globstar plus literal matches hidden dir", "/**/key.txt", "/.private/key.txt", true},
		{"hidden path outside rule does not match", "/secrets/**", "/workspace/.env", false},
		{"explicit dot pattern still matches", ".github/**/*.yml", ".github/workflows/ci.yml", true},
		{"literal path unchanged", "/a/b.txt", "/a/b.txt", true},
		{"braces remain literal", "/a.{x,y}", "/a.x", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := MatchPermissionGlob(tt.pattern, tt.path); got != tt.want {
				t.Errorf("MatchPermissionGlob(%q, %q) = %v, want %v", tt.pattern, tt.path, got, tt.want)
			}
		})
	}
}

// TestMatchGlobVsPermissionGlobDotfiles pins the deliberate two-mode split:
// discovery globs keep wcmatch's no-DOTMATCH behavior while permission rules
// use DOTGLOB, so hidden paths cannot slip past a wildcard deny rule.
func TestMatchGlobVsPermissionGlobDotfiles(t *testing.T) {
	cases := [][2]string{
		{"/**", "/.env"},
		{"/secrets/*", "/secrets/.env"},
		{"/**/*.txt", "/.private/key.txt"},
	}
	for _, c := range cases {
		if MatchGlob(c[0], c[1]) {
			t.Errorf("MatchGlob(%q, %q) = true; discovery globs must skip dotfiles", c[0], c[1])
		}
		if !MatchPermissionGlob(c[0], c[1]) {
			t.Errorf("MatchPermissionGlob(%q, %q) = false; DOTGLOB rules must cover dotfiles", c[0], c[1])
		}
	}
}

func TestGrepLines(t *testing.T) {
	content := "abc\nnope\na.c\nxa.cy\nanother a.c line"
	tests := []struct {
		name     string
		pattern  string
		maxCount int
		want     []GrepLine
	}{
		{
			name:     "literal substring is not regex",
			pattern:  "a.c",
			maxCount: 0,
			want: []GrepLine{
				{LineNumber: 3, Text: "a.c"},
				{LineNumber: 4, Text: "xa.cy"},
				{LineNumber: 5, Text: "another a.c line"},
			},
		},
		{
			name:     "maxCount limits results",
			pattern:  "a.c",
			maxCount: 1,
			want:     []GrepLine{{LineNumber: 3, Text: "a.c"}},
		},
		{
			name:     "negative maxCount is unlimited",
			pattern:  "a.c",
			maxCount: -1,
			want: []GrepLine{
				{LineNumber: 3, Text: "a.c"},
				{LineNumber: 4, Text: "xa.cy"},
				{LineNumber: 5, Text: "another a.c line"},
			},
		},
		{
			name:     "no matches returns empty",
			pattern:  "zzz",
			maxCount: 0,
			want:     nil,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := GrepLines(content, tt.pattern, tt.maxCount)
			if len(got) != len(tt.want) {
				t.Fatalf("GrepLines(%q) returned %d lines, want %d: %+v", tt.pattern, len(got), len(tt.want), got)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("GrepLines(%q)[%d] = %+v, want %+v", tt.pattern, i, got[i], tt.want[i])
				}
			}
		})
	}
}
