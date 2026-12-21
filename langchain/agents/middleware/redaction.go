package middleware

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net"
	"net/url"
	"regexp"
	"slices"
	"strings"
)

// RedactionStrategy selects how detected PII is handled when a rule fires
// (Python langchain/agents/middleware/_redaction.py strategies).
type RedactionStrategy string

const (
	// RedactionBlock raises PIIDetectionError instead of producing content.
	RedactionBlock RedactionStrategy = "block"
	// RedactionRedact replaces matches with "[REDACTED_<TYPE>]".
	RedactionRedact RedactionStrategy = "redact"
	// RedactionMask replaces matched characters with "*".
	RedactionMask RedactionStrategy = "mask"
	// RedactionHash replaces matches with an 8-hex-char SHA-256 prefix.
	RedactionHash RedactionStrategy = "hash"
)

// PIIMatch is one detected PII occurrence: its type key, the matched text,
// and its byte span in the content.
type PIIMatch struct {
	Type  string
	Value string
	Start int
	End   int
}

// PIIDetectionError is raised by the "block" strategy when PII is detected,
// carrying the type and matches that triggered it (langchain PR #41580).
type PIIDetectionError struct {
	PIIType string
	Matches []PIIMatch
}

// Error reports the number of instances and the PII type detected.
func (e PIIDetectionError) Error() string {
	return fmt.Sprintf("Detected %d instance(s) of %s in text content", len(e.Matches), e.PIIType)
}

// IsModelRetryable reports false (langchain PR #41580): a blocked result is
// not a failed call, so retrying it does not help — Python made
// PIIDetectionError a ModelError with `is_retryable = False`. The value
// receiver (PIIDetectionError is raised as a value by
// ApplyRedactionStrategy) makes both the value and pointer forms satisfy the
// IsModelRetryable() bool shape DefaultRetryOn matches with errors.As, so
// ModelRetryMiddleware/ToolRetryMiddleware stop retrying a PII block and a
// fallback middleware listed before PIIMiddleware sees the raise.
func (e PIIDetectionError) IsModelRetryable() bool { return false }

// Detector scans content and returns the PII matches it finds; used by
// RedactionRule and PIIMiddleware (Python's detector callables).
type Detector func(string) []PIIMatch

// BuiltinDetectors maps the built-in PII type keys to their detectors
// (Python's PIIType enum entries in _redaction.py). Rules may reference any
// of these keys without providing their own Detector.
var BuiltinDetectors = map[string]Detector{
	"email":       DetectEmail,
	"credit_card": DetectCreditCard,
	"ip":          DetectIP,
	"mac_address": DetectMACAddress,
	"url":         DetectURL,
}

// DetectEmail finds email addresses in content.
func DetectEmail(content string) []PIIMatch {
	return regexMatches("email", `\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b`, content)
}

// DetectCreditCard finds 13-19 digit card numbers (optionally separated by
// spaces or dashes) that pass a Luhn checksum, mirroring Python's
// credit_card detector.
func DetectCreditCard(content string) []PIIMatch {
	matches := regexMatches("credit_card", `\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b`, content)
	out := matches[:0]
	for _, match := range matches {
		if passesLuhn(match.Value) {
			out = append(out, match)
		}
	}
	return out
}

// ipv4Pattern matches dotted-quad IPv4 candidates (Python's ipv4_pattern,
// _redaction.py:113). Each candidate is validated afterwards with net.ParseIP
// — Python's ipaddress.ip_address, which also rejects leading-zero octets
// ("010.001.001.001"); net.ParseIP rejects those too.
const ipv4Pattern = `\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b`

// DetectIP finds IPv4 and IPv6 addresses in content (langchain PR #42521
// added IPv6 detection; the `ip` built-in detector docstring — "IPv4 and
// IPv6 addresses, validated with the standard library").
//
// Python matches both families with one combined regex,
//
//	ipv6_pattern | ipv4_pattern
//
// scanned left to right: at each position the IPv6 alternative is tried
// first, the winning match is consumed, and scanning resumes at its end — so
// an IPv4 candidate inside a consumed IPv6 match (the "192.0.2.1" inside
// "::ffff:192.0.2.1") never surfaces as a second match. DetectIP reproduces
// that single-pass consumption by merging the two candidate streams in
// position order and dropping any candidate that starts inside an already
// consumed span. Every surviving candidate is validated with net.ParseIP
// (Python's ipaddress.ip_address), so malformed shapes the pattern lets
// through ("12:34:56", "2001:db8:::1") yield no matches.
func DetectIP(content string) []PIIMatch {
	ipv4 := regexMatches("ip", ipv4Pattern, content)
	ipv6 := detectIPv6Candidates(content)
	// Merge the two ascending candidate streams in position order (stable
	// sort keeps the IPv6-before-IPv4 tie order, though equal starts are
	// impossible: an IPv6 match at p requires a colon reachable from p while
	// an IPv4 match at p requires a dot after the first digit group).
	candidates := make([]PIIMatch, 0, len(ipv4)+len(ipv6))
	i4, i6 := 0, 0
	for i4 < len(ipv4) || i6 < len(ipv6) {
		if i6 >= len(ipv6) || (i4 < len(ipv4) && ipv4[i4].Start <= ipv6[i6].Start) {
			candidates = append(candidates, ipv4[i4])
			i4++
		} else {
			candidates = append(candidates, ipv6[i6])
			i6++
		}
	}
	out := []PIIMatch{}
	consumed := 0
	for _, candidate := range candidates {
		if candidate.Start < consumed {
			// Python consumed this region with an earlier match (finditer is
			// non-overlapping), so this candidate never reached the detector.
			continue
		}
		consumed = candidate.End
		if parsed := net.ParseIP(candidate.Value); parsed != nil {
			out = append(out, candidate)
		}
	}
	return out
}

// isIPWordByte reports whether the byte is part of a Python `\w` run for the
// IP boundary guards — ASCII letters, digits, or underscore, plus the colon
// the IPv6 lookbehind/lookahead also exclude. Byte-level ASCII matches the
// semantics of Go's regexp `\b` (used by ipv4Pattern in this same function);
// Python's `\w`/`\b` are Unicode-aware, a divergence inherited from the rest
// of this port's regex surfaces.
func isIPWordByte(b byte) bool {
	return b == '_' || b == ':' || ('0' <= b && b <= '9') || ('a' <= b && b <= 'z') || ('A' <= b && b <= 'Z')
}

func isIPHexByte(b byte) bool {
	return ('0' <= b && b <= '9') || ('a' <= b && b <= 'f') || ('A' <= b && b <= 'F')
}

// detectIPv6Candidates finds IPv6 candidate spans, reproducing Python's
// IPv6 candidate regex (langchain PR #42521, _redaction.py:116-118):
//
//	(?<![\w:])[0-9A-Fa-f]*:[0-9A-Fa-f]*:[0-9A-Fa-f:]*(?:\.[0-9]{1,3}){0,3}
//	(?![\w:]|\.\w)
//
// Go's RE2 engine has no lookbehind or lookahead, so the pattern is
// implemented as a byte scanner that is exact for this pattern, because two
// properties collapse its backtracking behavior:
//
//  1. P and Q ([0-9A-Fa-f]*) must each be immediately followed by a literal
//     ':', and neither class contains one, so each has exactly one viable
//     length — its full greedy run.
//  2. R ([0-9A-Fa-f:]*) and S ((?:\.[0-9]{1,3}){0,3}) prefer longer matches,
//     and every shorter alternative ends right before a hex digit, a colon,
//     or a '.' followed by a digit — each of which the lookahead
//     (?![\w:]|\.\w) rejects. So the full greedy run is the ONLY shape that
//     can satisfy the end guard, and a failed guard means no match at that
//     position (never a shorter one).
//
// The leading guard excludes starts preceded by a word char or colon; the
// trailing guard excludes ends followed by a word char, a colon, or a
// '.' + word-char pair ("2001:db8::1g" and "fe80::1.2.3.4.5" match nowhere,
// while "fe80::1." at end-of-string matches "fe80::1"). The returned spans
// never overlap and are in ascending position order.
func detectIPv6Candidates(content string) []PIIMatch {
	out := []PIIMatch{}
	n := len(content)
	for p := 0; p < n; p++ {
		// Lookbehind (?<![\w:]): start-of-string, or a non-word non-colon
		// byte immediately before p.
		if p > 0 && isIPWordByte(content[p-1]) {
			continue
		}
		end, ok := matchIPv6At(content, p)
		if ok {
			out = append(out, PIIMatch{Type: "ip", Value: content[p:end], Start: p, End: end})
		}
	}
	return out
}

// matchIPv6At attempts the IPv6 candidate shape at position p; the caller has
// already checked the leading guard. Returns the exclusive end offset.
func matchIPv6At(content string, p int) (int, bool) {
	n := len(content)
	// P = [0-9A-Fa-f]* followed by a literal ':'.
	c1 := p
	for c1 < n && isIPHexByte(content[c1]) {
		c1++
	}
	if c1 >= n || content[c1] != ':' {
		return 0, false
	}
	// Q = [0-9A-Fa-f]* followed by a literal ':'.
	c2 := c1 + 1
	for c2 < n && isIPHexByte(content[c2]) {
		c2++
	}
	if c2 >= n || content[c2] != ':' {
		return 0, false
	}
	// R = [0-9A-Fa-f:]* (greedy; may end on trailing colons — "::" and
	// "2001:db8::" are valid addresses).
	end := c2 + 1
	for end < n && (isIPHexByte(content[end]) || content[end] == ':') {
		end++
	}
	// S = (?:\.[0-9]{1,3}){0,3} (greedy, up to three dot-digit groups — the
	// IPv4-mapped tail, e.g. "::ffff:192.0.2.1").
	for group := 0; group < 3; group++ {
		if end < n && content[end] == '.' {
			d := end + 1
			digits := 0
			for d < n && digits < 3 && '0' <= content[d] && content[d] <= '9' {
				d++
				digits++
			}
			if digits > 0 {
				end = d
				continue
			}
		}
		break
	}
	// Lookahead (?![\w:]|\.\w).
	if end < n {
		b := content[end]
		if isIPWordByte(b) {
			return 0, false
		}
		if b == '.' && end+1 < n && isIPWordByte(content[end+1]) {
			return 0, false
		}
	}
	return end, true
}

// DetectMACAddress finds colon- or hyphen-separated MAC addresses in content.
func DetectMACAddress(content string) []PIIMatch {
	return regexMatches("mac_address", `\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b`, content)
}

// DetectURL finds http(s) URLs and bare domains starting with "www." or
// containing a path, validating each candidate with url.Parse and skipping
// ranges already consumed by an earlier match.
func DetectURL(content string) []PIIMatch {
	out := []PIIMatch{}
	for _, match := range regexMatches("url", `https?://[^\s<>"{}|\\^`+"`"+`\[\]]+`, content) {
		parsed, err := url.Parse(match.Value)
		if err == nil && (parsed.Scheme == "http" || parsed.Scheme == "https") && parsed.Host != "" {
			out = append(out, match)
		}
	}
	bare := regexMatches("url", `\b(?:www\.)?[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+(?:/[^\s]*)?`, content)
	for _, match := range bare {
		if overlapsAny(match, out) {
			continue
		}
		if !strings.HasPrefix(match.Value, "www.") && !strings.Contains(match.Value, "/") {
			continue
		}
		parsed, err := url.Parse("http://" + match.Value)
		if err == nil && parsed.Host != "" && strings.Contains(parsed.Host, ".") {
			out = append(out, match)
		}
	}
	slices.SortFunc(out, func(a, b PIIMatch) int { return cmp.Compare(a.Start, b.Start) })
	return out
}

// ApplyRedactionStrategy rewrites content by removing every match per
// strategy; the "block" strategy produces no content and returns a
// PIIDetectionError instead.
func ApplyRedactionStrategy(content string, matches []PIIMatch, strategy RedactionStrategy) (string, error) {
	if len(matches) == 0 {
		return content, nil
	}
	switch strategy {
	case RedactionRedact:
		return replaceMatches(content, matches, func(match PIIMatch) string {
			return "[REDACTED_" + strings.ToUpper(match.Type) + "]"
		}), nil
	case RedactionMask:
		return replaceMatches(content, matches, maskMatch), nil
	case RedactionHash:
		return replaceMatches(content, matches, func(match PIIMatch) string {
			sum := sha256.Sum256([]byte(match.Value))
			return fmt.Sprintf("<%s_hash:%s>", match.Type, hex.EncodeToString(sum[:])[:8])
		}), nil
	case RedactionBlock:
		return "", PIIDetectionError{PIIType: matches[0].Type, Matches: matches}
	default:
		return "", fmt.Errorf("unknown redaction strategy: %s", strategy)
	}
}

// RedactionRule declares one PII rule: a type key, the strategy to apply, and
// how to detect matches — an explicit Detector, a regex Pattern, or (with
// both empty) the built-in detector registered for PIIType. Resolve turns it
// into a runnable ResolvedRedactionRule.
type RedactionRule struct {
	PIIType  string
	Strategy RedactionStrategy
	Detector Detector
	Pattern  string
}

// ResolvedRedactionRule is a RedactionRule with defaults filled in and its
// detector chosen, ready to run against content.
type ResolvedRedactionRule struct {
	PIIType  string
	Strategy RedactionStrategy
	Detector Detector
}

// Resolve fills the rule's defaults: an empty strategy becomes
// RedactionRedact, and the detector comes from Detector, the compiled
// Pattern, or BuiltinDetectors[PIIType] (an error when none applies).
func (r RedactionRule) Resolve() (ResolvedRedactionRule, error) {
	strategy := r.Strategy
	if strategy == "" {
		strategy = RedactionRedact
	}
	detector := r.Detector
	if detector == nil && r.Pattern != "" {
		compiled, err := regexp.Compile(r.Pattern)
		if err != nil {
			return ResolvedRedactionRule{}, err
		}
		detector = func(content string) []PIIMatch {
			out := []PIIMatch{}
			for _, loc := range compiled.FindAllStringIndex(content, -1) {
				out = append(out, PIIMatch{Type: r.PIIType, Value: content[loc[0]:loc[1]], Start: loc[0], End: loc[1]})
			}
			return out
		}
	}
	if detector == nil {
		var ok bool
		detector, ok = BuiltinDetectors[r.PIIType]
		if !ok {
			return ResolvedRedactionRule{}, fmt.Errorf("unknown PII type: %s", r.PIIType)
		}
	}
	return ResolvedRedactionRule{PIIType: r.PIIType, Strategy: strategy, Detector: detector}, nil
}

// Apply detects matches in content and applies the rule's strategy, returning
// the rewritten content and the matches (empty when nothing was detected).
func (r ResolvedRedactionRule) Apply(content string) (string, []PIIMatch, error) {
	matches := r.Detector(content)
	if len(matches) == 0 {
		return content, nil, nil
	}
	updated, err := ApplyRedactionStrategy(content, matches, r.Strategy)
	return updated, matches, err
}

func regexMatches(kind, pattern, content string) []PIIMatch {
	re := regexp.MustCompile(pattern)
	out := []PIIMatch{}
	for _, loc := range re.FindAllStringIndex(content, -1) {
		out = append(out, PIIMatch{Type: kind, Value: content[loc[0]:loc[1]], Start: loc[0], End: loc[1]})
	}
	return out
}

func passesLuhn(cardNumber string) bool {
	digits := []int{}
	for _, r := range cardNumber {
		if r >= '0' && r <= '9' {
			digits = append(digits, int(r-'0'))
		}
	}
	if len(digits) < 13 || len(digits) > 19 {
		return false
	}
	checksum := 0
	for i, value := range slices.Backward(digits) {

		if (len(digits)-1-i)%2 == 1 {
			value *= 2
			if value > 9 {
				value -= 9
			}
		}
		checksum += value
	}
	return checksum%10 == 0
}

func replaceMatches(content string, matches []PIIMatch, replacement func(PIIMatch) string) string {
	slices.SortFunc(matches, func(a, b PIIMatch) int { return cmp.Compare(b.Start, a.Start) })
	out := content
	for _, match := range matches {
		out = out[:match.Start] + replacement(match) + out[match.End:]
	}
	return out
}

func maskMatch(match PIIMatch) string {
	switch match.Type {
	case "email":
		parts := strings.Split(match.Value, "@")
		if len(parts) == 2 {
			domainParts := strings.Split(parts[1], ".")
			if len(domainParts) > 1 {
				return parts[0] + "@****." + domainParts[len(domainParts)-1]
			}
			return parts[0] + "@****"
		}
	case "credit_card":
		digits := onlyDigits(match.Value)
		sep := ""
		if strings.Contains(match.Value, "-") {
			sep = "-"
		} else if strings.Contains(match.Value, " ") {
			sep = " "
		}
		last := lastN(digits, 4)
		if sep != "" {
			return "****" + sep + "****" + sep + "****" + sep + last
		}
		return "************" + last
	case "ip":
		// Python (_apply_mask_strategy, _redaction.py:287-291): an IPv4
		// address keeps its last octet visible ("*.*.*.100"); anything with a
		// colon (IPv6, langchain PR #42521) masks wholesale to "****".
		if strings.Contains(match.Value, ":") {
			return "****"
		}
		parts := strings.Split(match.Value, ".")
		if len(parts) == 4 {
			return "*.*.*." + parts[3]
		}
	case "mac_address":
		sep := ":"
		if strings.Contains(match.Value, "-") {
			sep = "-"
		}
		return "**" + sep + "**" + sep + "**" + sep + "**" + sep + "**" + sep + lastN(match.Value, 2)
	case "url":
		return "[MASKED_URL]"
	}
	if len(match.Value) > 4 {
		return "****" + lastN(match.Value, 4)
	}
	return "****"
}

func onlyDigits(value string) string {
	var b strings.Builder
	for _, r := range value {
		if r >= '0' && r <= '9' {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func lastN(value string, n int) string {
	if len(value) <= n {
		return value
	}
	return value[len(value)-n:]
}

func overlapsAny(match PIIMatch, matches []PIIMatch) bool {
	for _, existing := range matches {
		if (existing.Start <= match.Start && match.Start < existing.End) ||
			(existing.Start < match.End && match.End <= existing.End) {
			return true
		}
	}
	return false
}
