package backends

import (
	"path"
	"strings"
)

// MatchGlob reports whether the full path name matches the glob pattern.
//
// Supported syntax:
//   - '*' matches any sequence of non-separator characters within one path
//     segment
//   - '?' matches exactly one non-separator character
//   - '[...]' matches a character class, as in path.Match
//   - '**' as a complete segment matches zero or more whole segments,
//     so "a/**/*.go" matches both "a/c.go" and "a/b/c.go"
//   - braces have no special meaning; "a.{x,y}" matches only the literal
//     string "a.{x,y}"
//
// Dotfiles: a name segment beginning with '.' matches only pattern segments
// that themselves begin with '.', and '**' never descends into dot
// directories, so "**" does not match ".git/config" and "**/*.yml" does not
// match ".github/workflows/ci.yml" while "*.yml" does match "ci.yml". This
// mirrors wcmatch without DOTMATCH as used by compile_grep_include_glob in
// the Python reference, deepagents/backends/utils.py. Permission rules use
// MatchPermissionGlob instead, which enables DOTGLOB.
//
// Pattern and name are both split on '/', so wildcards never span a slash
// unless they are a standalone "**" segment. A malformed character class in
// the pattern never matches. This mirrors the glob contract implemented by
// _glob_search_files in the Python reference, deepagents/backends/utils.py.
func MatchGlob(pattern, name string) bool {
	return matchSegments(strings.Split(pattern, "/"), strings.Split(name, "/"), false)
}

// MatchPermissionGlob reports whether a filesystem permission rule's path
// pattern matches name. It mirrors _FS_WCMATCH_FLAGS with DOTGLOB enabled,
// deepagents/middleware/filesystem.py:165 (#8066): '*' and '**' match
// leading-dot segments, so a "/**" deny rule also covers "/.env" and
// "/secrets/.ssh/key". Hidden paths must not slip past a wildcard deny or
// interrupt rule. Discovery semantics are deliberately broader here than in
// the glob tool: MatchGlob keeps wcmatch's no-DOTMATCH behavior, which skips
// dotfiles unless the pattern names them.
func MatchPermissionGlob(pattern, name string) bool {
	return matchSegments(strings.Split(pattern, "/"), strings.Split(name, "/"), true)
}

// matchSegments matches name segments against pattern segments recursively.
// A "**" pattern segment consumes zero or more name segments; every other
// segment is matched with path.Match, which keeps '*', '?', and '[...]'
// confined to a single segment. When dotGlob is false (discovery globs,
// wcmatch without DOTMATCH, deepagents/backends/utils.py:271-274 in the
// Python reference), a name segment beginning with '.' only matches pattern
// segments that also begin with '.' and '**' never descends into a dot
// segment. When dotGlob is true (permission rules, wcmatch with DOTGLOB),
// both restrictions are lifted so wildcards cover hidden paths.
func matchSegments(pattern, name []string, dotGlob bool) bool {
	if len(pattern) == 0 {
		return len(name) == 0
	}
	if pattern[0] == "**" {
		for i := 0; i <= len(name); i++ {
			if matchSegments(pattern[1:], name[i:], dotGlob) {
				return true
			}
			if !dotGlob && i < len(name) && strings.HasPrefix(name[i], ".") {
				break // '**' never descends into a dot segment
			}
		}
		return false
	}
	if len(name) == 0 {
		return false
	}
	if !dotGlob && strings.HasPrefix(name[0], ".") && !strings.HasPrefix(pattern[0], ".") {
		return false
	}
	ok, err := path.Match(pattern[0], name[0])
	if err != nil || !ok {
		return false
	}
	return matchSegments(pattern[1:], name[1:], dotGlob)
}

// GrepLine is a single grep match: a 1-based line number and the full text
// of the matched line.
type GrepLine struct {
	LineNumber int
	Text       string
}

// GrepLines returns the lines of content that contain pattern as a literal
// substring, in order, with 1-based line numbers. The match is plain
// substring containment, not a regular expression, so a pattern like "a.c"
// does not match the line "abc". A maxCount of zero or less is treated as
// unlimited; a positive maxCount stops the scan after that many matches.
func GrepLines(content, pattern string, maxCount int) []GrepLine {
	return grepLinesFold(content, pattern, maxCount, false)
}

// grepLinesFold is GrepLines with the ignore_case switch of
// grep_matches_from_files in the Python reference, deepagents/backends/
// utils.py:1228-1235 (127004a5f): with ignoreCase both the pattern and every
// scanned line fold case before the containment check. Folding lowers both
// sides with Go's Unicode simple mapping — the same simple-folding family
// upstream's ripgrep engine uses, which (unlike Python's str.casefold) does
// not expand characters such as ß to ss; the divergence is the one upstream
// already tolerates between its two engines (deepagents/backends/
// filesystem.py:741-743).
func grepLinesFold(content, pattern string, maxCount int, ignoreCase bool) []GrepLine {
	needle := pattern
	if ignoreCase {
		needle = strings.ToLower(pattern)
	}
	var matches []GrepLine
	for i, line := range strings.Split(content, "\n") {
		haystack := line
		if ignoreCase {
			haystack = strings.ToLower(line)
		}
		if !strings.Contains(haystack, needle) {
			continue
		}
		matches = append(matches, GrepLine{LineNumber: i + 1, Text: line})
		if maxCount > 0 && len(matches) >= maxCount {
			break
		}
	}
	return matches
}
