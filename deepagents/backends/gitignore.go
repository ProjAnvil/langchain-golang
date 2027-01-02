package backends

import (
	"context"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Ignore-file awareness for the local search walk.
//
// The Python reference's primary grep engine is ripgrep run with --hidden
// --no-require-git (12d8e47ab, 0.7.54; deepagents/backends/filesystem.py:
// 1048-1054), which applies ignore files whether or not the directory is a
// git repository. This port has no ripgrep integration (a declared
// divergence), so FilesystemBackend.Grep walks the tree itself and applies
// the same ignore surface:
//
//   - a .gitignore in every directory it descends into (anchored at that
//     directory), inside or outside a git repository
//   - a .git/info/exclude for every directory holding a .git directory
//     (that directory is the repository root), outranked by the same
//     directory's .gitignore
//   - the user-level default excludes file, $XDG_CONFIG_HOME/git/ignore or
//     $HOME/.config/git/ignore, as the lowest-priority layer
//   - the version-control bookkeeping directories ripgrep excludes upstream
//     (_RIPGREP_EXCLUDED_DIRS, deepagents/backends/filesystem.py:68):
//     .git, .hg, .svn, .jj — never descended into, never listed
//
// Pattern language is the gitignore standard subset: '#' comments, blank
// lines, leading '!' negation, trailing '/' directory-only patterns,
// backslash escapes of '!'/'#'/space, and anchoring — a pattern containing a
// '/' before a trailing one is relative to its ignore file's directory,
// otherwise it matches at any depth below it. '*' and '?' never cross a
// '/', '[...]' classes behave as in path.Match, and '**' as a whole segment
// matches zero or more whole segments (so trailing "/**" also matches the
// directory itself, a mild over-match git does not have). Escaping a
// wildcard ('\*') is not supported in this subset. Cascading follows git:
// within one file the last matching line decides; deeper .gitignore files
// outrank shallower ones, which outrank .git/info/exclude, which outranks
// the user excludes file. A directory decided ignored is pruned: as in git,
// no negation can re-include a file below it.

// gitignoreExcludedDirs are the version-control bookkeeping directories the
// search walk never descends into, mirroring _RIPGREP_EXCLUDED_DIRS in the
// Python reference, deepagents/backends/filesystem.py:68.
var gitignoreExcludedDirs = map[string]bool{
	".git": true,
	".hg":  true,
	".svn": true,
	".jj":  true,
}

// gitignoreRule is one parsed ignore-file line: a slash-split segment
// pattern relative to its ignore file's directory (unanchored patterns carry
// a leading "**" segment so they match at any depth), whether it only
// matches directories, and whether it re-includes (negates).
type gitignoreRule struct {
	segments []string
	dirOnly  bool
	negated  bool
}

// matches reports whether the rule matches relSlash, the matched path in
// slash form relative to the rule's ignore file directory. Matching reuses
// the package glob engine with dot-glob enabled: gitignore wildcards match
// leading-dot names freely.
func (r *gitignoreRule) matches(relSlash string, isDir bool) bool {
	if r.dirOnly && !isDir {
		return false
	}
	return matchSegments(r.segments, strings.Split(relSlash, "/"), true)
}

// parseGitignoreLine compiles one ignore-file line, returning nil for blank
// lines and comments, mirroring gitignore(5) for the supported subset.
func parseGitignoreLine(line string) *gitignoreRule {
	line = stripTrailingSpaces(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return nil
	}
	rule := gitignoreRule{}
	if strings.HasPrefix(line, `\#`) || strings.HasPrefix(line, `\!`) {
		line = line[1:]
	} else if strings.HasPrefix(line, "!") {
		rule.negated = true
		line = line[1:]
	}
	if strings.HasSuffix(line, "/") {
		rule.dirOnly = true
		line = strings.TrimSuffix(line, "/")
	}
	if line == "" {
		return nil
	}
	anchored := strings.Contains(line, "/")
	var segments []string
	for _, seg := range strings.Split(line, "/") {
		if seg == "" {
			continue // a leading '/' anchor, or redundant separators
		}
		segments = append(segments, seg)
	}
	if len(segments) == 0 {
		return nil
	}
	if !anchored {
		segments = append([]string{"**"}, segments...)
	}
	rule.segments = segments
	return &rule
}

// stripTrailingSpaces strips unescaped trailing whitespace (git strips
// trailing spaces and tabs unless the space is backslash-escaped), mirroring
// gitignore(5). One escaped trailing space is kept and its escape dropped;
// a further unescaped trailing run is still stripped. Corner case left
// approximate: a trailing `\\ ` (escaped backslash, then space) treats the
// space as escaped, where git would strip it.
func stripTrailingSpaces(line string) string {
	trimmed := strings.TrimRight(line, " \t")
	if trimmed == line {
		return line
	}
	if strings.HasSuffix(trimmed, `\`) {
		return trimmed[:len(trimmed)-1] + " "
	}
	return trimmed
}

// parseGitignoreFile reads and compiles an ignore file, returning nil (not
// an error) when it is missing or unreadable: an unreadable ignore file
// contributes no rules rather than failing the search.
func parseGitignoreFile(path string) []gitignoreRule {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var rules []gitignoreRule
	for _, line := range strings.Split(normalizeLineEndings(string(data)), "\n") {
		if rule := parseGitignoreLine(line); rule != nil {
			rules = append(rules, *rule)
		}
	}
	return rules
}

// ignoreLayer is one ignore file's rules anchored at a directory of the
// walk: dir is the layer directory in OS form, relSlash its slash-form path
// relative to the walk base ("" for the base itself).
type ignoreLayer struct {
	dir      string
	relSlash string
	rules    []gitignoreRule
}

// ignoreCascade accumulates the ignore layers in effect as the walk
// descends. Layers are appended outermost-first, so matching scans from the
// end (deepest first) — the git precedence in which the deepest matching
// ignore file, and within it the last matching line, decides.
type ignoreCascade struct {
	layers []ignoreLayer
}

// ignored decides relSlash (slash form, relative to the walk base) against
// the accumulated layers, deepest-first, last-rule-first within a layer.
func (c *ignoreCascade) ignored(relSlash string, isDir bool) bool {
	for i := len(c.layers) - 1; i >= 0; i-- {
		layer := &c.layers[i]
		sub := relSlash
		if layer.relSlash != "" {
			prefix := layer.relSlash + "/"
			if !strings.HasPrefix(relSlash, prefix) {
				continue // the layer only governs paths below its directory
			}
			sub = relSlash[len(prefix):]
		}
		for j := len(layer.rules) - 1; j >= 0; j-- {
			if layer.rules[j].matches(sub, isDir) {
				return !layer.rules[j].negated
			}
		}
	}
	return false
}

// pushDir appends the ignore layers that live directly in dirPath: the
// repository exclude file (.git/info/exclude, outranked by .gitignore) and
// the directory's own .gitignore.
func (c *ignoreCascade) pushDir(dirPath, relSlash string) {
	if rules := parseGitignoreFile(filepath.Join(dirPath, ".git", "info", "exclude")); rules != nil {
		c.layers = append(c.layers, ignoreLayer{dir: dirPath, relSlash: relSlash, rules: rules})
	}
	if rules := parseGitignoreFile(filepath.Join(dirPath, ".gitignore")); rules != nil {
		c.layers = append(c.layers, ignoreLayer{dir: dirPath, relSlash: relSlash, rules: rules})
	}
}

// userExcludesFilePath returns git's default global excludes file location:
// $XDG_CONFIG_HOME/git/ignore, falling back to $HOME/.config/git/ignore
// (gitignore(5); the core.excludesFile config lookup itself is outside this
// port's minimal global surface).
func userExcludesFilePath() string {
	if xdg := os.Getenv("XDG_CONFIG_HOME"); xdg != "" {
		return filepath.Join(xdg, "git", "ignore")
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ""
	}
	return filepath.Join(home, ".config", "git", "ignore")
}

// listSearchableFiles walks baseDir depth-first in lexical order — the same
// order filepath.WalkDir produced before the ignore cascade existed — and
// returns every regular file that survives it. Ignored directories are
// pruned whole (their files neither listed nor descended), and the
// version-control directories in gitignoreExcludedDirs are skipped
// unconditionally. A read error inside the tree aborts the walk with the
// error, like WalkDir did; cancellation via ctx aborts it too.
func listSearchableFiles(ctx context.Context, baseDir string) ([]string, error) {
	cascade := &ignoreCascade{}
	if p := userExcludesFilePath(); p != "" {
		if rules := parseGitignoreFile(p); rules != nil {
			cascade.layers = append(cascade.layers, ignoreLayer{dir: baseDir, rules: rules})
		}
	}
	var files []string
	err := walkIgnore(ctx, baseDir, "", cascade, &files)
	if err != nil {
		return nil, err
	}
	return files, nil
}

// walkIgnore is the recursive body of listSearchableFiles. relSlash is the
// directory being visited, in slash form relative to the base.
func walkIgnore(ctx context.Context, dirPath, relSlash string, cascade *ignoreCascade, files *[]string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	entries, err := os.ReadDir(dirPath)
	if err != nil {
		return err
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name() < entries[j].Name() })

	base := len(cascade.layers)
	cascade.pushDir(dirPath, relSlash)
	defer func() { cascade.layers = cascade.layers[:base] }()

	for _, entry := range entries {
		name := entry.Name()
		childRel := name
		if relSlash != "" {
			childRel = relSlash + "/" + name
		}
		if entry.IsDir() {
			if gitignoreExcludedDirs[name] {
				continue
			}
			if cascade.ignored(childRel, true) {
				continue // pruned: no descendant can be re-included, as in git
			}
			if err := walkIgnore(ctx, filepath.Join(dirPath, name), childRel, cascade, files); err != nil {
				return err
			}
			continue
		}
		// Only real regular files are searched, matching the WalkDir
		// filter this walk replaced: symlinks are never followed or listed.
		if !entry.Type().IsRegular() {
			continue
		}
		if cascade.ignored(childRel, false) {
			continue
		}
		*files = append(*files, filepath.Join(dirPath, name))
	}
	return nil
}
