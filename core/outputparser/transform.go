package outputparser

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
)

// JSONPatchOperation is the JSON Patch-shaped diff operation emitted by
// cumulative JSON streaming.
type JSONPatchOperation struct {
	Op    string `json:"op"`
	Path  string `json:"path"`
	Value any    `json:"value,omitempty"`
}

// Transform parses independent text chunks with a parser.
func Transform[T any](ctx context.Context, parser Parser[T], chunks []string) ([]T, error) {
	out := make([]T, 0, len(chunks))
	for _, chunk := range chunks {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		parsed, err := parser.Parse(ctx, chunk)
		if err != nil {
			return nil, err
		}
		out = append(out, parsed)
	}
	return out, nil
}

// CumulativeJSONParser parses accumulated JSON chunks. It emits a new value
// only when the partial JSON parses and differs from the previous value.
type CumulativeJSONParser struct {
	Diff bool
}

// Transform parses text chunks cumulatively. When Diff is false it returns the
// parsed values; when Diff is true it returns []JSONPatchOperation values.
func (p CumulativeJSONParser) Transform(ctx context.Context, chunks []string) ([]any, error) {
	var previous any
	var acc strings.Builder
	out := []any{}
	for _, chunk := range chunks {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		acc.WriteString(chunk)
		parsed, ok, err := ParsePartialJSON(acc.String())
		if err != nil {
			return nil, err
		}
		if !ok || reflect.DeepEqual(parsed, previous) {
			continue
		}
		if p.Diff {
			out = append(out, MakeJSONPatch(previous, parsed))
		} else {
			out = append(out, parsed)
		}
		previous = cloneJSONValue(parsed)
	}
	return out, nil
}

// decodeJSONLoads is the single decode entry ParsePartialJSON runs through,
// exposed as a package-level variable so tests can wrap it with a counting
// decorator — the Go stand-in for Python tests monkeypatching
// langchain_core.utils.json.json.loads (test_json.py:284-292), which Go
// cannot do to encoding/json. Production always uses the default; tests swap
// it serially and restore it.
var decodeJSONLoads = decodeJSONStrict

// ParsePartialJSON parses valid JSON or a best-effort partial JSON value. It
// is a port of Python's parse_partial_json
// (langchain_core/utils/json.py:60-149):
//
//  1. the text is decoded as-is (Python json.loads);
//  2. on failure the text is repaired — raw control characters inside strings
//     are escaped, an unterminated trailing escape is dropped, an open string
//     is closed, and the missing closing delimiters are appended — and
//     decoding is retried, each time truncating the candidate at the
//     decoder's error position and dropping the remainder, until a candidate
//     parses or the characters run out (json.py:128-145).
//
// Documented Go/Python divergences (language-level, per the porting rules):
//   - Python's json.loads(strict=False) accepts raw control characters inside
//     strings on the first attempt; Go's encoding/json never does. The repair
//     pass therefore escapes every raw control character (< 0x20) — \n, \r, \t
//     with their short escapes, the rest as \uXXXX — which decodes to the
//     exact same values. Only \n is replaced in Python (json.py:88-91) because
//     the others are already legal there.
//   - Python's json.loads also accepts NaN/Infinity literals; Go does not
//     (encoding/json has no non-strict mode), so such texts report ok=false.
//   - Python's final `return json.loads(s, strict=strict)` (json.py:150)
//     re-raises JSONDecodeError to the caller; the Go signature carries the
//     outcome directly and reports (nil, false, nil) instead.
//   - CPython's json decoder raises JSONDecodeError with an error position
//     even for truncated input ("Unterminated string starting at: char N"
//     pointing at the opening quote), which the truncation jump
//     (json.py:135-145) bisects with. Go's decoder reports io.ErrUnexpectedEOF
//     without any position for the same input, so the repair loop
//     reconstructs the Python-equivalent position from the repair scan's
//     string state (see the truncation loop below) and keeps the same
//     one-step skip instead of degrading to one decode attempt per character.
//
// Unlike parse_json_markdown (json.py:153-177), this function does NOT strip
// Markdown code fences — Python's fence tolerance lives in that wrapper, and
// the Go counterpart is extractJSONMarkdown (applied by JSONParser.Parse and
// CumulativeParser, mirroring JsonOutputParser.parse_result routing through
// parse_json_markdown, output_parsers/json.py:85-95).
func ParsePartialJSON(text string) (any, bool, error) {
	// Attempt to parse the string as-is (json.py:70-74).
	if value, _, err := decodeJSONLoads(text); err == nil {
		return value, true, nil
	}

	// Repair pass (json.py:77-118).
	newChars := make([]string, 0, len(text))
	// Per-element decoder state used to reconstruct the error position
	// CPython's json decoder reports on truncated input (see the truncation
	// loop below): inStringAtEnd[i] tells whether the repaired text is inside
	// an open string after element i, openQuote[i] is the element index of
	// that string's opening quote.
	inStringAtEnd := make([]bool, 0, len(text))
	openQuote := make([]int, 0, len(text))
	openQuoteEl := 0
	var stack []rune
	inString := false
	escaped := false
	for _, char := range text {
		newChar := string(char)
		if inString {
			switch {
			case char == '"' && !escaped:
				inString = false
			case char < 0x20 && !escaped:
				newChar = escapeJSONControl(char)
			case char == '\\':
				escaped = !escaped
			default:
				escaped = false
			}
		} else {
			switch char {
			case '"':
				inString = true
				escaped = false
				openQuoteEl = len(newChars)
			case '{':
				stack = append(stack, '}')
			case '[':
				stack = append(stack, ']')
			case '}', ']':
				if len(stack) > 0 && stack[len(stack)-1] == char {
					stack = stack[:len(stack)-1]
				} else {
					// Mismatched closing character; the input is malformed
					// (json.py:103-108 returns None).
					return nil, false, nil
				}
			}
		}
		newChars = append(newChars, newChar)
		inStringAtEnd = append(inStringAtEnd, inString)
		openQuote = append(openQuote, openQuoteEl)
	}
	if inString {
		if escaped {
			// Remove unterminated escape character (json.py:115-117).
			last := len(newChars) - 1
			newChars = newChars[:last]
			inStringAtEnd = inStringAtEnd[:last]
			openQuote = openQuote[:last]
		}
		newChars = append(newChars, `"`)
		// The appended quote closes the string, so candidates ending at this
		// element are not truncated mid-string.
		inStringAtEnd = append(inStringAtEnd, false)
		openQuote = append(openQuote, openQuoteEl)
	}
	// Reverse the stack to get the closing characters (json.py:120-121).
	for i, j := 0, len(stack)-1; i < j; i, j = i+1, j-1 {
		stack[i], stack[j] = stack[j], stack[i]
	}

	// Byte offset at which each element of newChars ends. Elements are not
	// all one byte long (an escaped control char becomes two), so a decoder
	// error offset has to be mapped back to a list index (json.py:123-126).
	ends := make([]int64, len(newChars))
	var total int64
	for i, s := range newChars {
		total += int64(len(s))
		ends[i] = total
	}
	closers := string(stack)

	// Try to parse truncations of the string until we succeed or run out of
	// characters (json.py:128-145).
	for len(newChars) > 0 {
		value, pos, err := decodeJSONLoads(strings.Join(newChars, "") + closers)
		if err == nil {
			return value, true, nil
		}
		if pos == math.MaxInt64 {
			// Truncated input: Go's decoder reports no position
			// (io.ErrUnexpectedEOF), while CPython's json decoder raises
			// JSONDecodeError with one — "Unterminated string starting at:
			// char N" pointing at the opening quote when the text ends inside
			// a string, end-of-input otherwise. Reconstruct that position so
			// the jump below skips the rejected region in one step
			// (json.py:135-145) exactly as Python's e.pos does, instead of
			// popping one element per decode attempt.
			last := len(newChars) - 1
			if inStringAtEnd[last] {
				pos = 0
				if openQuote[last] > 0 {
					pos = ends[openQuote[last]-1]
				}
			} else {
				// Python's "Expecting ..." errors sit at end-of-input, which
				// bisects past every element: pop one (json.py:143-145).
				pos = ends[last]
			}
		}
		idx := bisectRight(ends, pos)
		if idx < len(newChars) {
			newChars = newChars[:idx]
			ends = ends[:idx]
			inStringAtEnd = inStringAtEnd[:idx]
			openQuote = openQuote[:idx]
		} else {
			newChars = newChars[:len(newChars)-1]
			ends = ends[:len(ends)-1]
			inStringAtEnd = inStringAtEnd[:len(inStringAtEnd)-1]
			openQuote = openQuote[:len(openQuote)-1]
		}
	}
	// Ran out of characters: Python re-raises json.loads(s) here (json.py:150);
	// Go reports the tri-state (see the divergences above).
	return nil, false, nil
}

// escapeJSONControl renders a raw control character as its JSON escape
// sequence so encoding/json accepts it. Python's json.loads(strict=False)
// admits the raw character; both spellings decode to the same rune.
func escapeJSONControl(char rune) string {
	switch char {
	case '\n':
		return `\n`
	case '\r':
		return `\r`
	case '\t':
		return `\t`
	case '\b':
		return `\b`
	case '\f':
		return `\f`
	default:
		return fmt.Sprintf(`\u%04x`, char)
	}
}

// decodeJSONStrict decodes exactly one JSON value with json.Number numerics,
// rejecting trailing data the way Python's json.loads does (Go's Decoder.Decode
// alone would silently ignore everything after the first value). On failure it
// returns the 0-based byte position the retry loop should truncate from,
// mirroring Python's JSONDecodeError.pos: Go's json.SyntaxError.Offset is
// 1-based (the offending byte's index + 1), so it maps to Offset-1; position
// -less errors (io.ErrUnexpectedEOF on truncated input, io.EOF on empty
// input) come back as MaxInt64 and are mapped to the Python-equivalent
// truncation point by the caller.
func decodeJSONStrict(text string) (any, int64, error) {
	decoder := json.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	var out any
	if err := decoder.Decode(&out); err != nil {
		var syntax *json.SyntaxError
		if errors.As(err, &syntax) && syntax.Offset > 0 {
			return nil, syntax.Offset - 1, err
		}
		return nil, math.MaxInt64, err
	}
	consumed := decoder.InputOffset()
	rest := text[consumed:]
	trimmed := strings.TrimLeft(rest, " \t\r\n")
	if trimmed != "" {
		return nil, consumed + int64(len(rest)-len(trimmed)), fmt.Errorf(
			"invalid character %q after top-level value", trimmed[0])
	}
	return out, 0, nil
}

// bisectRight returns the number of elements with end <= pos — Go's
// sort.Search equivalent of Python's bisect.bisect_right (json.py:139).
func bisectRight(ends []int64, pos int64) int {
	return sort.Search(len(ends), func(i int) bool { return ends[i] > pos })
}

// MakeJSONPatch builds JSON Patch-shaped add/replace/remove operations between
// two JSON-like values.
func MakeJSONPatch(previous any, next any) []JSONPatchOperation {
	ops := []JSONPatchOperation{}
	buildPatch(&ops, "", previous, next)
	return ops
}

func buildPatch(ops *[]JSONPatchOperation, path string, previous any, next any) {
	if previous == nil && next != nil {
		*ops = append(*ops, JSONPatchOperation{Op: "add", Path: patchPath(path), Value: next})
		return
	}
	if next == nil && previous != nil {
		*ops = append(*ops, JSONPatchOperation{Op: "remove", Path: patchPath(path)})
		return
	}
	prevMap, prevOK := previous.(map[string]any)
	nextMap, nextOK := next.(map[string]any)
	if prevOK && nextOK {
		for key, prevValue := range prevMap {
			if _, ok := nextMap[key]; !ok {
				*ops = append(*ops, JSONPatchOperation{Op: "remove", Path: patchPath(joinPatchPath(path, key))})
				continue
			}
			buildPatch(ops, joinPatchPath(path, key), prevValue, nextMap[key])
		}
		for key, nextValue := range nextMap {
			if _, ok := prevMap[key]; !ok {
				*ops = append(*ops, JSONPatchOperation{Op: "add", Path: patchPath(joinPatchPath(path, key)), Value: nextValue})
			}
		}
		return
	}
	if !reflect.DeepEqual(previous, next) {
		*ops = append(*ops, JSONPatchOperation{Op: "replace", Path: patchPath(path), Value: next})
	}
}

func patchPath(path string) string {
	if path == "" {
		return ""
	}
	return path
}

func joinPatchPath(base string, token string) string {
	escaped := strings.ReplaceAll(strings.ReplaceAll(token, "~", "~0"), "/", "~1")
	return base + "/" + escaped
}

func cloneJSONValue(value any) any {
	data, err := json.Marshal(value)
	if err != nil {
		return value
	}
	var out any
	decoder := json.NewDecoder(strings.NewReader(string(data)))
	decoder.UseNumber()
	if err := decoder.Decode(&out); err != nil {
		return value
	}
	return out
}

// CumulativeParser is the streaming structured-output parser: it accumulates
// message chunks and emits the partial JSON value whenever it changes. It is
// the Go counterpart of Python's cumulative transform parsers wired under
// with_structured_output — BaseCumulativeTransformOutputParser._transform
// (output_parsers/transform.py:126-148) accumulating chunks, checking each
// chunk for refusal first (openai base.py:4732-4739 _check_refusal applied
// chunk-by-chunk so streamed structured output still streams), then parsing
// the accumulated text partially (JsonOutputParser's partial branch routing
// through parse_json_markdown, output_parsers/json.py:85-89).
//
// There is deliberately NO finish signal and NO strict final parse: the
// stream ends when the input does (transform.py:127-148 loops until the
// chunk iterator is exhausted), and a trailing malformed fragment is simply
// never emitted. Empty input produces zero outputs on both sides.
//
// Partial values are only decoded, never schema-validated — Python's partial
// branch parses without validation (json.py:85-89), so the first emission of
// a half-received object is the empty object, not a validation error. The
// struct/any conversion happens via the same T split the invoke path uses:
// direct assertion for any/map/slice, JSON round-trip for structs.
type CumulativeParser[T any] struct {
	// Diff emits MakeJSONPatch(previous, current) instead of the current
	// value, mirroring BaseCumulativeTransformOutputParser.diff=True
	// (transform.py:107-123; Python's _diff uses jsonpatch.make_patch —
	// MakeJSONPatch is the Go counterpart, with a documented op-shape
	// difference: nil→value emits "add" at the root where jsonpatch
	// emits "replace").
	Diff bool
	// TextSelector projects the accumulated message to the text handed to
	// ParsePartialJSON. nil uses messages.Text. Partners with multi-block
	// text layouts (e.g. Anthropic thinking + text) inject a selector that
	// re-picks the intended block on every chunk, the Go stand-in for
	// Python's _last_text_block_only projection
	// (partners output_parsers.py:134-150).
	TextSelector func(messages.Message) string

	acc        messages.Message
	started    bool
	partial    any
	hasValue   bool
	emitted    any
	hasEmitted bool
}

// AddChunk folds one streamed message chunk into the accumulation and
// re-parses the partial text. A refusal block terminates with an error
// (ModelRefusalError), matching _check_refusal raising per chunk before the
// parser sees it (openai base.py:4666-4671, applied at base.py:4738).
func (p *CumulativeParser[T]) AddChunk(chunk messages.Message) error {
	if err := RaiseIfRefused(chunk); err != nil {
		return err
	}
	if !p.started {
		p.acc = messages.Clone(chunk)
		p.started = true
	} else {
		p.acc = messages.MergeChunk(p.acc, chunk)
	}
	selector := p.TextSelector
	if selector == nil {
		selector = messages.Text
	}
	parsed, ok, err := ParsePartialJSON(extractJSONMarkdown(selector(p.acc)))
	if err != nil {
		return err
	}
	p.partial, p.hasValue = parsed, ok
	return nil
}

// Accumulated returns a copy of the accumulated message so far, for callers
// building include_raw-style envelopes alongside the partial values.
func (p *CumulativeParser[T]) Accumulated() messages.Message {
	return messages.Clone(p.acc)
}

// Next emits the latest partial value when it changed since the previous
// emission (emit-on-change, transform.py:143's `parsed != prev_parsed`). The
// boolean is false when there is nothing new to emit; conversion failures
// surface as errors.
func (p *CumulativeParser[T]) Next() (T, bool, error) {
	var zero T
	if !p.hasValue || p.partial == nil {
		return zero, false, nil
	}
	if p.hasEmitted && deepEqualJSON(p.emitted, p.partial) {
		return zero, false, nil
	}
	value := p.partial
	if p.Diff {
		var previous any
		if p.hasEmitted {
			previous = p.emitted
		}
		value = MakeJSONPatch(previous, p.partial)
	}
	converted, err := convertPartial[T](value)
	if err != nil {
		return zero, false, err
	}
	p.emitted, p.hasEmitted = p.partial, true
	return converted, true, nil
}

// deepEqualJSON compares two decoded-JSON values with the semantics of
// Python's `parsed != prev_parsed` (transform.py:143): numbers compare
// numerically, not representationally. When both sides are json.Number and
// both parse as int64 they compare exactly as integers — Python ints keep
// full precision, so integer values beyond 2^53 never collide. Every other
// numeric pairing (json.Number vs float, two floats) normalizes to float64,
// Python float equality; this is the documented trade-off: a comparison
// involving a non-integer (or a mixed representation) beyond 2^53 loses
// precision and may report equal for values that differ in low bits.
func deepEqualJSON(left, right any) bool {
	if left == nil || right == nil {
		return left == nil && right == nil
	}
	switch l := left.(type) {
	case json.Number:
		if r, ok := right.(json.Number); ok {
			li, liErr := l.Int64()
			ri, riErr := r.Int64()
			if liErr == nil && riErr == nil {
				return li == ri
			}
			lf, _ := l.Float64()
			rf, _ := r.Float64()
			return lf == rf
		}
		lf, lok := numberFloat(l)
		rf, rok := numberFloat(right)
		return lok && rok && lf == rf
	case map[string]any:
		r, ok := right.(map[string]any)
		if !ok || len(l) != len(r) {
			return false
		}
		for key, lv := range l {
			rv, present := r[key]
			if !present || !deepEqualJSON(lv, rv) {
				return false
			}
		}
		return true
	case []any:
		r, ok := right.([]any)
		if !ok || len(l) != len(r) {
			return false
		}
		for i := range l {
			if !deepEqualJSON(l[i], r[i]) {
				return false
			}
		}
		return true
	default:
		if lf, lok := numberFloat(left); lok {
			rf, rok := numberFloat(right)
			return rok && lf == rf
		}
		return reflect.DeepEqual(left, right)
	}
}

// convertPartial converts a decoded partial JSON value into T. any,
// map[string]any and []any assert directly; every other shape (structs,
// typed slices, scalars) goes through a JSON round-trip, which is also how
// the invoke path decodes typed values. Numbers inside any-typed results
// stay json.Number, matching Python's int/float distinction.
func convertPartial[T any](value any) (T, error) {
	var zero T
	target := reflect.TypeFor[T]()
	if target == reflect.TypeFor[any]() ||
		target == reflect.TypeFor[map[string]any]() ||
		target == reflect.TypeFor[[]any]() {
		if converted, ok := value.(T); ok {
			return converted, nil
		}
	}
	data, err := json.Marshal(value)
	if err != nil {
		return zero, err
	}
	var out T
	decoder := json.NewDecoder(strings.NewReader(string(data)))
	decoder.UseNumber()
	if err := decoder.Decode(&out); err != nil {
		return zero, err
	}
	return out, nil
}
