package backends

import (
	"fmt"
	"path"
	"strings"
	"unicode/utf8"
)

// NormalizePath validates and normalizes a virtual filesystem path and
// returns a canonical path starting with '/' and using forward slashes. It
// mirrors validate_path in the Python reference, deepagents/backends/utils.py:
//
//   - backslashes are rewritten to forward slashes (to_posix_path)
//   - a leading '~' is rejected as path traversal
//   - any path containing '..' as a whole path component is rejected as path
//     traversal, even when it would resolve inside the root (so "/a/../b" is
//     rejected, not resolved to "/b") — matching the upstream security
//     semantics; substrings like the ".." in "foo..bar.txt" are fine
//   - a path containing a NUL character is rejected (2d5ed5e74, 0.7.54:
//     upstream's os calls would raise "embedded null character" mid-run
//     otherwise)
//   - Windows absolute paths such as "C:/..." or "C:\\..." are rejected
//   - '.' and duplicate-slash segments are resolved, and relative results
//     are rooted with a leading '/' (so "." and "" normalize to "/.")
//
// Divergence from the Python reference, intentional: the reference's
// os.path.normpath preserves exactly two leading slashes ("//a" stays "//a"),
// while this port collapses duplicate leading slashes ("//a" -> "/a"), which
// is more robust against malformed tool input. Errors carry the upstream
// invalid_path code and the upstream ValueError wording, except that the
// NUL-case renders the offending path with Go's %q (double quotes) instead
// of Python's repr (single quotes).
func NormalizePath(p string) (string, error) {
	if strings.IndexByte(p, 0) >= 0 {
		return "", &Error{
			Code:    ErrInvalidPath,
			Message: fmt.Sprintf("Path contains a null character: %q", p),
		}
	}
	posix := strings.ReplaceAll(p, "\\", "/")
	if strings.HasPrefix(p, "~") || hasDotDotComponent(posix) {
		return "", &Error{
			Code:    ErrInvalidPath,
			Message: fmt.Sprintf("Path traversal not allowed: %s", p),
		}
	}
	if len(p) >= 2 && p[1] == ':' && isAlpha(p[0]) {
		return "", &Error{
			Code: ErrInvalidPath,
			Message: fmt.Sprintf(
				"Windows absolute paths are not supported: %s. Please use virtual paths starting with / (e.g., /workspace/file.txt)",
				p,
			),
		}
	}
	cleaned := path.Clean(posix)
	if !strings.HasPrefix(cleaned, "/") {
		cleaned = "/" + cleaned
	}
	return cleaned, nil
}

// hasDotDotComponent reports whether any whole path component of the
// slash-separated path is "..", mirroring the PurePosixPath(...).parts check
// in validate_path, deepagents/backends/utils.py. Only traversal as a whole
// component is rejected, so filenames like "foo..bar.txt" pass.
func hasDotDotComponent(posix string) bool {
	for _, part := range strings.Split(posix, "/") {
		if part == ".." {
			return true
		}
	}
	return false
}

// isAlpha reports whether c is an ASCII letter, matching the [a-zA-Z] class
// of the Windows-drive regex in validate_path, deepagents/backends/utils.py.
func isAlpha(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

// NormalizeReadBounds clamps a read window for file reads. A negative offset
// is clamped to 0, and a limit of zero or less becomes an empty window
// (count 0). Non-negative offsets and positive limits pass through
// unchanged.
func NormalizeReadBounds(offset, limit int) (start, count int) {
	if offset < 0 {
		offset = 0
	}
	if limit <= 0 {
		limit = 0
	}
	return offset, limit
}

// EncodableText returns content as text that a UTF-8 writer can encode
// without loss. It mirrors _encodable_text in the Python reference,
// deepagents/backends/utils.py (#7972): JavaScript strings can carry lone
// UTF-16 surrogates, which Python cannot encode as UTF-8 and which reach Go
// as WTF-8 byte sequences. Valid UTF-8 passes through unchanged. A WTF-8
// high surrogate immediately followed by a low surrogate is rejoined into
// the supplementary code point; every other invalid sequence, including a
// lone surrogate, becomes a single U+FFFD, as strings.ToValidUTF8 does.
// Callers store the result for utf-8-encoded files; base64 content is left
// untouched by the reference and by this port.
func EncodableText(content string) string {
	if utf8.ValidString(content) {
		return content
	}
	var b strings.Builder
	b.Grow(len(content))
	for i := 0; i < len(content); {
		r, size := utf8.DecodeRuneInString(content[i:])
		if r != utf8.RuneError || size != 1 {
			b.WriteString(content[i : i+size])
			i += size
			continue
		}
		if hi, hiSize := wtf8Surrogate(content[i:]); hiSize != 0 {
			if lo, loSize := wtf8Surrogate(content[i+hiSize:]); loSize != 0 &&
				hi >= 0xD800 && hi <= 0xDBFF && lo >= 0xDC00 && lo <= 0xDFFF {
				b.WriteRune(0x10000 + (hi-0xD800)<<10 + (lo - 0xDC00))
				i += hiSize + loSize
				continue
			}
			b.WriteRune(utf8.RuneError)
			i += hiSize
			continue
		}
		// A run of invalid bytes collapses to one replacement, matching
		// strings.ToValidUTF8. Stop at the next valid rune or WTF-8
		// surrogate so the outer loop can handle it.
		b.WriteRune(utf8.RuneError)
		i++
		for i < len(content) {
			r, size = utf8.DecodeRuneInString(content[i:])
			if r != utf8.RuneError || size != 1 {
				break
			}
			if _, n := wtf8Surrogate(content[i:]); n != 0 {
				break
			}
			i++
		}
	}
	return b.String()
}

// wtf8Surrogate decodes one WTF-8 encoded UTF-16 surrogate from the start of
// s, returning the code point and its byte length (3), or (0, 0) when s does
// not begin with one. The bytes are ED A0..BF 80..BF, i.e. U+D800..U+DFFF.
func wtf8Surrogate(s string) (rune, int) {
	if len(s) < 3 || s[0] != 0xED || s[1] < 0xA0 || s[1] > 0xBF || s[2] < 0x80 || s[2] > 0xBF {
		return 0, 0
	}
	return rune(s[0]&0x0F)<<12 | rune(s[1]&0x3F)<<6 | rune(s[2]&0x3F), 3
}
