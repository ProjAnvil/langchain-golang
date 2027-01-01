package outputparser

import (
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
)

// Ported from langchain_core tests/unit_tests/output_parsers/test_json.py:247-262
// (TEST_CASES_PARTIAL) plus the two raw-control-character cases that the old
// Go implementation failed (raw newline inside a string, unterminated escape):
// expected values verified against the reference venv's parse_partial_json.
func TestParsePartialJSONParametrized(t *testing.T) {
	cases := []struct {
		caseText string
		expected string
	}{
		{`{"foo": "bar", "bar": "foo"}`, `{"foo": "bar", "bar": "foo"}`},
		{`{"foo": "bar", "bar": "foo`, `{"foo": "bar", "bar": "foo"}`},
		{`{"foo": "bar", "bar": "foo}`, `{"foo": "bar", "bar": "foo}"}`},
		{`{"foo": "bar", "bar": "foo[`, `{"foo": "bar", "bar": "foo["}`},
		{`{"foo": "bar", "bar": "foo\"`, `{"foo": "bar", "bar": "foo\""}`},
		{`{"foo": "bar", "bar":`, `{"foo": "bar"}`},
		{`{"foo": "bar", "bar"`, `{"foo": "bar"}`},
		{`{"foo": "bar", `, `{"foo": "bar"}`},
		{`{"foo":"bar\`, `{"foo": "bar"}`},
		{`{"foo": "bar"} Here is why.`, `{"foo": "bar"}`},
		{`{"foo": [1, 2, oops`, `{"foo": [1, 2]}`},
		{`{"foo": 1.`, `{"foo": 1}`},
		// Raw newline inside a string: the repair pass escapes it, so the
		// parsed value keeps the newline (previously ok=false in Go).
		{"{\"a\": \"line1\nline2\"", "{\"a\": \"line1\\nline2\"}"},
		// Unterminated escape at end of string is dropped (previously ok=false).
		{`{"a": "esc`, `{"a": "esc"}`},
	}
	for _, tc := range cases {
		parsed, ok, err := ParsePartialJSON(tc.caseText)
		if err != nil {
			t.Fatalf("parse %q: %v", tc.caseText, err)
		}
		if !ok {
			t.Fatalf("parse %q: expected a parse", tc.caseText)
		}
		expected, _, err := decodeJSONStrict(tc.expected)
		if err != nil {
			t.Fatalf("fixture %q: %v", tc.expected, err)
		}
		if !deepEqualJSON(parsed, expected) {
			t.Fatalf("parse %q: got %#v want %#v", tc.caseText, parsed, expected)
		}
	}
}

// Ported from test_json.py:270-294 (test_parse_partial_json_long_invalid_tail):
// a long unparseable tail must still parse (via the error-position
// truncation) instead of degrading one character at a time. Like Python's
// monkeypatch of langchain_core.utils.json.json.loads (test_json.py:284-292),
// the decode entry is wrapped to count calls and bound them (< 10 per parse,
// test_json.py:294) — the counting seam here is the decodeJSONLoads variable.
func TestParsePartialJSONLongInvalidTail(t *testing.T) {
	proseTail := `{"foo": "bar"} ` + strings.Repeat("Here is why. ", 2_000)
	arrayTail := `{"foo": [1, 2, ` + strings.Repeat("x", 20_000)
	newlineTail := `{"foo": "` + strings.Repeat("x\n", 5_000) + `"}` + strings.Repeat("junk ", 2_000)

	for _, tc := range []struct {
		name     string
		caseText string
		expected string
	}{
		{"prose tail", proseTail, `{"foo": "bar"}`},
		{"array tail", arrayTail, `{"foo": [1, 2]}`},
		{"escaped newline tail", newlineTail, "{\"foo\": \"" + strings.Repeat("x\\n", 5_000) + "\"}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			previous := decodeJSONLoads
			decodeJSONLoads = func(text string) (any, int64, error) {
				calls++
				return previous(text)
			}
			defer func() { decodeJSONLoads = previous }()

			parsed, ok, err := ParsePartialJSON(tc.caseText)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			if !ok {
				// Python asserts `parse_partial_json(case) is not None`
				// (test_json.py:293).
				t.Fatalf("expected a parse for the %s case", tc.name)
			}
			// Python asserts `calls < 10` (test_json.py:294): one decode
			// attempt per character would be tens of thousands here.
			if calls >= 10 {
				t.Fatalf("%s: %d decode attempts for one parse, want < 10", tc.name, calls)
			}
			// Fixtures decode through decodeJSONStrict directly so the swap
			// does not count them.
			expected, _, err := decodeJSONStrict(tc.expected)
			if err != nil {
				t.Fatalf("fixture: %v", err)
			}
			if !deepEqualJSON(parsed, expected) {
				t.Fatalf("%s: got %#v", tc.name, parsed)
			}
		})
	}
}

// The truncation loop must also stay bounded for a long unterminated string:
// Go's decoder reports io.ErrUnexpectedEOF without a position there, and the
// loop reconstructs the opening-quote position CPython's JSONDecodeError
// carries ("Unterminated string starting at: char N", json.py:135-145's
// bisect input) so the whole partial string is skipped in one step. Without
// that mapping the decode attempts grow linearly with the string — Python,
// verified against the reference venv, needs 2.
func TestParsePartialJSONLongUnterminatedStringBounded(t *testing.T) {
	caseText := `{"a": "` + strings.Repeat("x", 1000)
	calls := 0
	previous := decodeJSONLoads
	decodeJSONLoads = func(text string) (any, int64, error) {
		calls++
		return previous(text)
	}
	defer func() { decodeJSONLoads = previous }()

	parsed, ok, err := ParsePartialJSON(caseText)
	if err != nil || !ok {
		t.Fatalf("parse: ok=%v err=%v", ok, err)
	}
	if calls >= 10 {
		t.Fatalf("%d decode attempts for a 1000-char unterminated string, want < 10", calls)
	}
	expected, _, err := decodeJSONStrict(`{"a": "` + strings.Repeat("x", 1000) + `"}`)
	if err != nil {
		t.Fatalf("fixture: %v", err)
	}
	if !deepEqualJSON(parsed, expected) {
		t.Fatalf("parsed value: %#v", parsed)
	}
}

// streamedTokensFixture mirrors STREAMED_TOKENS
// (test_json.py:297-351): a JSON object streamed one whitespace-separated
// token per chunk, including the empty lines the Python literal's splitlines
// produces.
func streamedTokensFixture() []string {
	return strings.Split(strings.TrimSuffix(`
{

 "
setup
":
 "
Why
 did
 the
 bears
 start
 a
 band
 called
 Bears
 Bears
 Bears
 ?
"
,
 "
punchline
":
 "
Because
 they
 wanted
 to
 play
 bear
 -y
 good
 music
 !
"
,
 "
audience
":
 [
"
Haha
"
,
 "
So
 funny
"
]

}
`, "\n"), "\n")
}

// expectedStreamedJSONFixture mirrors EXPECTED_STREAMED_JSON
// (test_json.py:352-442): every partial value the token stream emits, built
// programmatically from the same progressions.
func expectedStreamedJSONFixture() []any {
	out := []any{map[string]any{}}

	setupStages := []string{
		"", "Why", "Why did", "Why did the", "Why did the bears",
		"Why did the bears start", "Why did the bears start a",
		"Why did the bears start a band", "Why did the bears start a band called",
		"Why did the bears start a band called Bears",
		"Why did the bears start a band called Bears Bears",
		"Why did the bears start a band called Bears Bears Bears",
		"Why did the bears start a band called Bears Bears Bears ?",
	}
	for _, stage := range setupStages {
		out = append(out, map[string]any{"setup": stage})
	}

	setup := setupStages[len(setupStages)-1]
	punchlineStages := []string{
		"", "Because", "Because they", "Because they wanted",
		"Because they wanted to", "Because they wanted to play",
		"Because they wanted to play bear", "Because they wanted to play bear -y",
		"Because they wanted to play bear -y good",
		"Because they wanted to play bear -y good music",
		"Because they wanted to play bear -y good music !",
	}
	for _, stage := range punchlineStages {
		out = append(out, map[string]any{"setup": setup, "punchline": stage})
	}

	punchline := punchlineStages[len(punchlineStages)-1]
	audienceStages := [][]any{
		{},
		{""},
		{"Haha"},
		{"Haha", ""},
		{"Haha", "So"},
		{"Haha", "So funny"},
	}
	for _, stage := range audienceStages {
		out = append(out, map[string]any{"setup": setup, "punchline": punchline, "audience": stage})
	}
	return out
}

// Ported from test_json.py:538-544 (test_partial_text_json_output_parser):
// streaming the token fixture emits every changed partial value. Extends the
// Python test with the decode-attempt dimension of
// test_parse_partial_json_long_invalid_tail (test_json.py:284-294): every
// incremental re-parse of the accumulated text must stay a bounded number of
// decode attempts (< 10 per chunk), never one attempt per character.
func TestCumulativeParserPartialProgression(t *testing.T) {
	calls := 0
	previous := decodeJSONLoads
	decodeJSONLoads = func(text string) (any, int64, error) {
		calls++
		return previous(text)
	}
	defer func() { decodeJSONLoads = previous }()

	parser := &CumulativeParser[any]{}
	var got []any
	for _, token := range streamedTokensFixture() {
		before := calls
		if err := parser.AddChunk(messages.AI(token)); err != nil {
			t.Fatalf("add chunk %q: %v", token, err)
		}
		if chunkCalls := calls - before; chunkCalls >= 10 {
			t.Fatalf("add chunk %q: %d decode attempts, want < 10", token, chunkCalls)
		}
		for {
			value, emitted, err := parser.Next()
			if err != nil {
				t.Fatalf("next: %v", err)
			}
			if !emitted {
				break
			}
			got = append(got, value)
		}
	}

	expected := expectedStreamedJSONFixture()
	if len(got) != len(expected) {
		t.Fatalf("emission count: got %d want %d", len(got), len(expected))
	}
	for i := range expected {
		if !deepEqualJSON(got[i], expected[i]) {
			t.Fatalf("emission %d: got %#v want %#v", i, got[i], expected[i])
		}
	}
}

// Ported from test_json.py:546-554
// (test_partial_text_json_output_parser_diff), reduced to a three-value
// progression: Diff emits MakeJSONPatch(prev, next) instead of next. Divergence
// from Python's jsonpatch.make_patch: the root nil→value op is "add" here
// where Python's first expected diff shows "replace" at path "".
func TestCumulativeParserDiff(t *testing.T) {
	parser := &CumulativeParser[any]{Diff: true}
	var got [][]JSONPatchOperation
	for _, token := range []string{`{"x": 1,`, ` "y": 2}`} {
		if err := parser.AddChunk(messages.AI(token)); err != nil {
			t.Fatalf("add chunk %q: %v", token, err)
		}
		for {
			value, emitted, err := parser.Next()
			if err != nil {
				t.Fatalf("next: %v", err)
			}
			if !emitted {
				break
			}
			got = append(got, value.([]JSONPatchOperation))
		}
	}
	// '{"x": 1,' repairs straight to {"x": 1} (the trailing comma is
	// truncated), so the progression is {"x":1} → {"x":1,"y":2}: two diffs.
	if len(got) != 2 {
		t.Fatalf("emissions: %#v", got)
	}
	if len(got[0]) != 1 || got[0][0].Op != "add" || got[0][0].Path != "" {
		t.Fatalf("root diff: %#v", got[0])
	}
	if len(got[1]) != 1 || got[1][0].Op != "add" || got[1][0].Path != "/y" {
		t.Fatalf("y diff: %#v", got[1])
	}
}

// A refusal chunk terminates AddChunk with ModelRefusalError, per chunk, before
// any parsing (openai base.py:4732-4739).
func TestCumulativeParserRefusal(t *testing.T) {
	parser := &CumulativeParser[any]{}
	if err := parser.AddChunk(messages.AI(`{"a": 1`)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	refused := messages.AI("Sorry, I can't help with that.")
	refused.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: "no"}}
	err := parser.AddChunk(refused)
	if err == nil {
		t.Fatal("expected refusal error from AddChunk")
	}
}

// emit-on-change must not collapse integer values beyond 2^53: both sides
// being exact int64 json.Numbers compares exactly (Python int precision).
func TestDeepEqualJSONBigInteger(t *testing.T) {
	big1 := mustNumber(t, "9007199254740993") // 2^53 + 1
	big2 := mustNumber(t, "9007199254740992") // 2^53
	if deepEqualJSON(big1, big2) {
		t.Fatal("2^53+1 and 2^53 must differ under int64 comparison")
	}
	if !deepEqualJSON(big1, mustNumber(t, "9007199254740993")) {
		t.Fatal("identical big integers must be equal")
	}
	// Mixed representations normalize through float64 (Python float equality);
	// 1 vs 1.0 is equal, and beyond 2^53 the trade-off documented on
	// deepEqualJSON applies.
	if !deepEqualJSON(mustNumber(t, "1"), float64(1)) {
		t.Fatal("json.Number 1 and float 1 must be equal")
	}
	if deepEqualJSON(map[string]any{"n": big1}, map[string]any{"n": big2}) {
		t.Fatal("nested big integers must compare exactly")
	}
	if !deepEqualJSON([]any{"a", big1}, []any{"a", mustNumber(t, "9007199254740993")}) {
		t.Fatal("slice elements must compare recursively")
	}
}

func mustNumber(t *testing.T, text string) jsonNumber {
	t.Helper()
	value, _, err := ParsePartialJSON(text)
	if err != nil {
		t.Fatalf("parse %q: %v", text, err)
	}
	number, ok := value.(jsonNumber)
	if !ok {
		t.Fatalf("parse %q: got %#v", text, value)
	}
	return number
}

// Streaming a value whose tail never completes: partial emissions happen and
// the stream ends without a final strict parse (transform.py:127-148).
func TestCumulativeParserEndsAfterExhaustion(t *testing.T) {
	parser := &CumulativeParser[any]{}
	emitted := 0
	for _, token := range []string{`{"a": 1}`, `tail that never parses`} {
		if err := parser.AddChunk(messages.AI(token)); err != nil {
			t.Fatalf("add chunk: %v", err)
		}
		for {
			_, ok, err := parser.Next()
			if err != nil {
				t.Fatalf("next: %v", err)
			}
			if !ok {
				break
			}
			emitted++
		}
	}
	if emitted != 1 {
		t.Fatalf("expected a single emission, got %d", emitted)
	}
}
