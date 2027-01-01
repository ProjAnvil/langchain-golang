package outputparser

// Edge-path tests for the branches the main fixtures do not reach: control
// character escapes, patch remove/replace ops, parser Diff modes and context
// cancellation, XML stream token skips (PI/comment/CDATA/DOCTYPE) inside a
// root, list-stream custom patterns and drains, openai parser error shapes,
// and pydantic validation gates.

import (
	"context"
	"errors"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/utils"
)

// cancelOnCallN cancels after the Nth Err() query, so a caller whose first
// check passes and second fails (feed's entry check vs process's loop check)
// can be exercised deterministically.
type cancelOnCallN struct {
	context.Context
	calls *int
	n     int
}

func (c cancelOnCallN) Err() error {
	*c.calls++
	if *c.calls > c.n {
		return context.Canceled
	}
	return nil
}

func TestParsePartialJSONRawControlCharacters(t *testing.T) {
	// Python's json.loads(strict=False) admits raw control characters inside
	// strings; the repair pass escapes each one (escapeJSONControl) so both
	// spellings decode to the same runes. One case per branch, plus the
	// default \u escape for characters with no named sequence.
	text := "{\"a\": \"x\ny\rz\tw\bv\fui\x07j\"}"
	parsed, ok, err := ParsePartialJSON(text)
	if err != nil || !ok {
		t.Fatalf("parse: ok=%v err=%v", ok, err)
	}
	obj, ok := parsed.(map[string]any)
	if !ok {
		t.Fatalf("parsed = %T, want object", parsed)
	}
	want := "x\ny\rz\tw\bv\fui\x07j"
	if obj["a"] != want {
		t.Fatalf("a = %q, want %q", obj["a"], want)
	}
}

func TestMakeJSONPatchRemoveAndReplace(t *testing.T) {
	// A key present before and absent after removes (nested too); an
	// equal-path value change replaces; a differing array replaces whole.
	patch := MakeJSONPatch(
		map[string]any{"keep": numFixture("1"), "gone": numFixture("2"), "nested": map[string]any{"deep": "x"}},
		map[string]any{"keep": numFixture("3"), "nested": map[string]any{}},
	)
	ops := map[string]string{}
	for _, op := range patch {
		ops[op.Op+" "+op.Path] = op.Path
	}
	for _, want := range []string{"remove /gone", "remove /nested/deep", "replace /keep"} {
		if _, has := ops[want]; !has {
			t.Fatalf("patch missing %q: %#v", want, patch)
		}
	}
	if len(patch) != 3 {
		t.Fatalf("patch ops = %d, want exactly 3: %#v", len(patch), patch)
	}
}

func numFixture(s string) any {
	parsed, ok, err := ParsePartialJSON(s)
	if err != nil || !ok {
		panic("fixture " + s + " is not a JSON literal")
	}
	return parsed
}

func TestCumulativeJSONParserDiffAndCancel(t *testing.T) {
	parser := CumulativeJSONParser{Diff: true}
	// The first emission patches nil→value (add), the second patches the
	// previous value (replace).
	out, err := parser.Transform(t.Context(), []string{`{"a":`, `1}`, ``, `{"a":2}`})
	if err != nil {
		t.Fatalf("transform: %v", err)
	}
	if len(out) != 2 {
		t.Fatalf("emissions = %d, want one add and one replace patch set", len(out))
	}
	if _, ok := out[0].([]JSONPatchOperation); !ok {
		t.Fatalf("diff emission = %T, want []JSONPatchOperation", out[0])
	}

	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err = parser.Transform(cancelled, []string{`{`}); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func TestCumulativeParserDiffEmitsPatchesWithPrevious(t *testing.T) {
	// Chunks are fragments of ONE document: the first emission patches
	// nil→{"a":1} (add), the completed {"a":12} patches against the previous
	// value (replace).
	parser := &CumulativeParser[any]{Diff: true}
	if err := parser.AddChunk(messages.AI(`{"a":1`)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	first, emitted, err := parser.Next()
	if err != nil || !emitted {
		t.Fatalf("first next: emitted=%v err=%v", emitted, err)
	}
	firstPatch, ok := first.([]JSONPatchOperation)
	if !ok || len(firstPatch) == 0 || firstPatch[0].Op != "add" {
		t.Fatalf("first patch = %#v, want an add at the root", first)
	}
	if err := parser.AddChunk(messages.AI(`2}`)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	second, emitted, err := parser.Next()
	if err != nil || !emitted {
		t.Fatalf("second next: emitted=%v err=%v", emitted, err)
	}
	secondPatch, ok := second.([]JSONPatchOperation)
	if !ok || len(secondPatch) == 0 || secondPatch[0].Op != "replace" {
		t.Fatalf("second patch = %#v, want a replace against the previous value", second)
	}
}

func TestCumulativeParserAccumulatedAndDrain(t *testing.T) {
	parser := &CumulativeParser[map[string]any]{}
	if err := parser.AddChunk(messages.AI(`{"name": "Ada"}`)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	if _, emitted, err := parser.Next(); err != nil || !emitted {
		t.Fatalf("first next: emitted=%v err=%v", emitted, err)
	}
	acc := parser.Accumulated()
	if acc.Content != `{"name": "Ada"}` {
		t.Fatalf("accumulated content = %q", acc.Content)
	}
	// A Next with nothing new to emit stays clean (emit-on-change).
	if _, emitted, err := parser.Next(); err != nil || emitted {
		t.Fatalf("drain next: emitted=%v err=%v", emitted, err)
	}
}

func TestDeepEqualJSONNilAndShapeMismatches(t *testing.T) {
	if !deepEqualJSON(nil, nil) {
		t.Fatal("nil == nil")
	}
	if deepEqualJSON(nil, map[string]any{}) || deepEqualJSON(map[string]any{}, nil) {
		t.Fatal("nil differs from any value")
	}
	if deepEqualJSON(map[string]any{"a": 1}, map[string]any{"a": 1, "b": 2}) {
		t.Fatal("different map sizes differ")
	}
	if deepEqualJSON([]any{1}, []any{1, 2}) {
		t.Fatal("different slice sizes differ")
	}
}

func TestConvertPartialFastPaths(t *testing.T) {
	parser := &CumulativeParser[[]any]{}
	if err := parser.AddChunk(messages.AI(`[1, `)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	if err := parser.AddChunk(messages.AI(`2]`)); err != nil {
		t.Fatalf("add chunk: %v", err)
	}
	value, emitted, err := parser.Next()
	if err != nil || !emitted {
		t.Fatalf("next: emitted=%v err=%v", emitted, err)
	}
	if !reflect.DeepEqual(value, []any{numFixture("1"), numFixture("2")}) {
		t.Fatalf("value = %#v", value)
	}
}

func TestXMLStreamSkipsInRootMarkup(t *testing.T) {
	// Processing instructions, comments, and declarations are Python's
	// skipped tokens; inside a root they must not reach the text of any
	// element. The streaming fixture only covers them BEFORE the first tag,
	// where the start-tag regex trims them wholesale.
	parser := NewStreamingXMLParser()
	got, err := parser.Transform(t.Context(), []string{
		"<root><?xml version=\"2\"?><!-- c --><?pi d?><!DOCTYPE x [ <!ENTITY y> ]><leaf>ok</leaf></root>",
	})
	if err != nil {
		t.Fatalf("transform: %v", err)
	}
	if want := `[{"root":[{"leaf":"ok"}]}]`; xmlJSON(t, got) != want {
		t.Fatalf("got %s want %s (leaf is nested under root)", xmlJSON(t, got), want)
	}
}

func TestXMLStreamIncompleteSkipsInsideRoot(t *testing.T) {
	// The same tokens split across chunk boundaries take the incomplete
	// branch and resume on the next chunk.
	parser := NewStreamingXMLParser()
	got, err := parser.Transform(t.Context(), []string{
		"<root><?pi", " x?><!-- c", " --><![CDATA[ra", "w]]><leaf>ok</leaf></root>",
	})
	if err != nil {
		t.Fatalf("transform: %v", err)
	}
	// The CDATA text lands in the root frame's buffer (root has children, so
	// it is never emitted); the leaf is emitted nested under it.
	if want := `[{"root":[{"leaf":"ok"}]}]`; xmlJSON(t, got) != want {
		t.Fatalf("got %s want %s", xmlJSON(t, got), want)
	}
}

func TestXMLStreamExactBoundaryAndDeclarationOnly(t *testing.T) {
	// A buffer consumed exactly to the tag boundary loops with an empty
	// buffer (the incomplete short-circuit), and a DOCTYPE whose internal
	// subset quotes '>' characters closes only at the real end.
	parser := NewStreamingXMLParser()
	got, err := parser.Transform(t.Context(), []string{"<foo><bar>", "x</bar></foo>"})
	if err != nil {
		t.Fatalf("transform: %v", err)
	}
	if want := `[{"foo":[{"bar":"x"}]}]`; xmlJSON(t, got) != want {
		t.Fatalf("got %s want %s", xmlJSON(t, got), want)
	}

	parser = NewStreamingXMLParser()
	got, err = parser.Transform(t.Context(), []string{`<!DOCTYPE r [ <!ENTITY q ">"> ]><r>1</r>`})
	if err != nil {
		t.Fatalf("transform doctype: %v", err)
	}
	if want := `[{"r":"1"}]`; xmlJSON(t, got) != want {
		t.Fatalf("doctype got %s want %s", xmlJSON(t, got), want)
	}
}

func TestXMLStreamCancelMidFeed(t *testing.T) {
	// The context dies between feed's entry check and process's loop check
	// (and, for Transform, after the first chunk's feed succeeded) — the two
	// interior cancellation returns the pre-cancel tests cannot reach.
	calls := 0
	ctx := cancelOnCallN{Context: t.Context(), calls: &calls, n: 1}
	parser := NewStreamingXMLParser()
	if _, err := parser.Parse(ctx, "<foo>bar</foo>"); !errors.Is(err, context.Canceled) {
		t.Fatalf("parse err = %v, want context.Canceled", err)
	}

	calls = 0
	parser = NewStreamingXMLParser()
	if _, err := parser.Transform(cancelOnCallN{Context: t.Context(), calls: &calls, n: 1}, []string{"<foo>bar</foo>"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("transform err = %v, want context.Canceled", err)
	}
}

func TestDropLastNIteratorDrainAfterClose(t *testing.T) {
	iter := DropLastN(utils.NewSliceIterator([]int{1, 2, 3}), 1)
	for {
		_, ok, err := iter.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}
	// Closed iterators stay exhausted (no re-read of the source).
	if _, ok, err := iter.Next(t.Context()); ok || err != nil {
		t.Fatalf("next after close: ok=%v err=%v", ok, err)
	}
}

func TestDropLastNChannelCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	source := make(chan int)
	close(source)
	out := DropLastNChannel[int](ctx, source, 1)
	for range out { // the goroutine exits via ctx.Done without sending
	}
	// A sender blocked on out unblocks through ctx.Done: cancel mid-drain.
	ctx2, cancel2 := context.WithCancel(t.Context())
	defer cancel2()
	source2 := make(chan int)
	go func() {
		source2 <- 1
		source2 <- 2
		close(source2)
	}()
	out2 := DropLastNChannel[int](ctx2, source2, 0)
	count := 0
	for range out2 {
		count++
		if count == 1 {
			cancel2()
		}
	}
}

func TestListStreamCustomPatternField(t *testing.T) {
	stream := &MarkdownListParserStream{Pattern: regexp.MustCompile(`(?m)^- (.+)$`)}
	var buffer string
	items, err := feedListStream(t.Context(), &buffer, stream.pattern(), "- a\n- b")
	if err != nil {
		t.Fatalf("feed: %v", err)
	}
	// The last match is withheld mid-stream.
	if len(items) != 1 || items[0] != "a" {
		t.Fatalf("items = %#v, want [a]", items)
	}
}

func TestListStreamCancelPaths(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var buffer string
	if _, err := feedListStream(ctx, &buffer, markdownListStreamPattern, "- a"); !errors.Is(err, context.Canceled) {
		t.Fatalf("feedListStream err = %v", err)
	}
	stream := &MarkdownListParserStream{}
	if _, err := transformListStream(ctx, stream, []string{"- a"}); !errors.Is(err, context.Canceled) {
		t.Fatalf("transformListStream err = %v", err)
	}
}

func TestOutputFunctionsParserErrorsAndPartialNil(t *testing.T) {
	// A message with no function call at all fails the parse.
	if _, err := (JSONOutputFunctionsParser{}).ParseMessage(messages.AI("plain")); err == nil {
		t.Fatal("want the missing-function-call error")
	}
	// Partial mode with unparseable arguments yields nil, and the key
	// wrapper passes nil through (Python's None result).
	msg := messages.AI("")
	msg.AdditionalKwargs = map[string]any{
		"function_call": map[string]any{"name": "search", "arguments": "nope"},
	}
	key := JSONKeyOutputFunctionsParser{KeyName: "answer", Partial: true}
	value, err := key.ParseMessage(msg)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if value != nil {
		t.Fatalf("value = %#v, want nil", value)
	}
}

func TestJSONOutputKeyToolsParserRefusal(t *testing.T) {
	parser := JSONOutputKeyToolsParser{KeyName: "tool"}
	if _, err := parser.ParseMessage(refusalMessage()); err == nil {
		t.Fatal("want the refusal error")
	}
}

func TestFunctionCallFromMessageUnmarshalError(t *testing.T) {
	msg := messages.AI("")
	msg.AdditionalKwargs = map[string]any{
		"function_call": map[string]any{"name": "f", "arguments": 42},
	}
	if _, err := (JSONOutputFunctionsParser{}).ParseMessage(msg); err == nil {
		t.Fatal("want the unmarshal error for non-string arguments")
	}
}

func TestToolCallsFromMessagePartialSkipsEmptyArgs(t *testing.T) {
	msg := messages.AI("")
	msg.AdditionalKwargs = map[string]any{
		"tool_calls": []any{
			map[string]any{"id": "c1", "type": "function", "function": map[string]any{"name": "t", "arguments": ""}},
		},
	}
	parser := JSONOutputKeyToolsParser{KeyName: "t", Partial: true}
	value, err := parser.ParseMessage(msg)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	// Empty args keep the call with an empty args object (the existing
	// partial fixture's shape: a partial call is included, not dropped).
	calls, ok := value.([]map[string]any)
	if !ok || len(calls) != 1 || len(calls[0]) != 0 {
		t.Fatalf("value = %#v, want one call with empty args", value)
	}
}

func TestJSONParserEmptyResultAndInstructions(t *testing.T) {
	parser := NewJSONParser[map[string]any]("")
	if _, _, err := parser.ParseResult(t.Context(), nil, false); err == nil {
		t.Fatal("want the empty-result error")
	}
	if got := JSONFormatInstructions(schema.Schema(nil)); got != "Return a JSON object." {
		t.Fatalf("instructions = %q", got)
	}
}

func TestXMLParserMalformedXMLErrors(t *testing.T) {
	if _, err := (XMLParser{}).Parse(t.Context(), "<foo></bar>"); err == nil {
		t.Fatal("want the mismatched-tag error")
	}
}

func TestBooleanParserCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := (BooleanOutputParser{}).Parse(ctx, "YES"); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

func TestPydanticValidationGates(t *testing.T) {
	// An unsupported type kind fails loudly naming the path.
	bad := NewPydanticParser[map[string]any](schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"x": map[string]any{"type": "quantum"},
		},
	})
	_, err := bad.Parse(t.Context(), `{"x": 1}`)
	if err == nil || !strings.Contains(err.Error(), "unsupported schema type") {
		t.Fatalf("err = %v, want the unsupported-type error", err)
	}

	// A non-object against an object schema fails with the value type.
	objParser := NewPydanticParser[map[string]any](schema.Schema{"type": "object"})
	if _, err = objParser.Parse(t.Context(), `[1]`); err == nil || !strings.Contains(err.Error(), "expected object") {
		t.Fatalf("err = %v, want the expected-object error", err)
	}

	// An object schema without properties validates the required keys only.
	schemaless := NewPydanticParser[map[string]any](schema.Schema{
		"type":     "object",
		"required": []string{"a"},
	})
	if _, err = schemaless.Parse(t.Context(), `{"a": 1}`); err != nil {
		t.Fatalf("schemaless parse: %v", err)
	}

	// A property spec that is not a schema is skipped, not fatal.
	loose := NewPydanticParser[map[string]any](schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"a": true,
		},
	})
	if _, err = loose.Parse(t.Context(), `{"a": 1}`); err != nil {
		t.Fatalf("loose parse: %v", err)
	}

	// exclusiveMinimum is strict.
	exclusive := NewPydanticParser[map[string]any](schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"n": map[string]any{"type": "number", "exclusiveMinimum": 0},
		},
		"required": []string{"n"},
	})
	if _, err = exclusive.Parse(t.Context(), `{"n": 0}`); err == nil || !strings.Contains(err.Error(), "greater than") {
		t.Fatalf("err = %v, want the exclusiveMinimum error", err)
	}
	if _, err = exclusive.Parse(t.Context(), `{"n": 1}`); err != nil {
		t.Fatalf("exclusive ok parse: %v", err)
	}

	// The schema-violation failure carries lcerrors.ErrSchemaValidation.
	missing := NewPydanticParser[map[string]any](schema.Schema{
		"type":     "object",
		"required": []string{"a"},
	})
	_, err = missing.Parse(t.Context(), `{}`)
	if !errors.Is(err, lcerrors.ErrSchemaValidation) {
		t.Fatalf("err = %v, want ErrSchemaValidation", err)
	}
}

func TestPydanticInstructionsWithDefaultsStylePath(t *testing.T) {
	// A non-zero options struct with the default style picks up the
	// top-level title/type removal.
	opts := PydanticInstructionOptions{IncludeSchema: true}
	resolved := opts.withDefaults()
	if !resolved.RemoveTopLevelTypeTitle {
		t.Fatal("default style must set RemoveTopLevelTypeTitle")
	}
}
