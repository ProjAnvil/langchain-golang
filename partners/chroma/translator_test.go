package chroma

// translator_test.go pins the ChromaTranslator renderings against Python's
// ChromaTranslator (query_constructors/chroma.py): comparisons render the
// where-dict shape and/or render the nested boolean lists; disallowed
// operators and comparators fail via the constrained allow-lists.

import (
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/structuredquery"
)

func translateSelfQuery(t *testing.T, filter structuredquery.FilterDirective) map[string]any {
	t.Helper()
	raw, err := structuredquery.ToFilter(
		structuredquery.NewStructuredQuery("q", filter, 0), NewChromaTranslator())
	if err != nil {
		t.Fatalf("ToFilter: %v", err)
	}
	m, ok := raw.(map[string]any)
	if !ok {
		t.Fatalf("result = %T, want map", raw)
	}
	return m
}

func TestChromaTranslatorComparison(t *testing.T) {
	got := translateSelfQuery(t, structuredquery.NewComparison(
		structuredquery.ComparatorGte, "rating", 8.5))
	want := map[string]any{"rating": map[string]any{"$gte": 8.5}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, want %#v", got, want)
	}
}

func TestChromaTranslatorAndOr(t *testing.T) {
	got := translateSelfQuery(t, structuredquery.NewOperation(structuredquery.OperatorAnd,
		structuredquery.NewComparison(structuredquery.ComparatorEq, "author", "ted"),
		structuredquery.NewComparison(structuredquery.ComparatorGt, "pages", 300)))
	want := map[string]any{"$and": []any{
		map[string]any{"author": map[string]any{"$eq": "ted"}},
		map[string]any{"pages": map[string]any{"$gt": 300}},
	}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, want %#v", got, want)
	}

	got = translateSelfQuery(t, structuredquery.NewOperation(structuredquery.OperatorOr,
		structuredquery.NewComparison(structuredquery.ComparatorEq, "author", "a"),
		structuredquery.NewComparison(structuredquery.ComparatorEq, "author", "b")))
	if _, ok := got["$or"]; !ok {
		t.Errorf("or rendered %#v, want an $or list", got)
	}
}

func TestChromaTranslatorRejectsNotOperator(t *testing.T) {
	_, err := structuredquery.ToFilter(
		structuredquery.NewStructuredQuery("q", structuredquery.NewOperation(
			structuredquery.OperatorNot,
			structuredquery.NewComparison(structuredquery.ComparatorEq, "a", 1)), 0),
		NewChromaTranslator())
	if err == nil {
		t.Error("chroma grammar has no $not; expected rejection")
	}
}

func TestChromaSelfQueryTranslatorWiring(t *testing.T) {
	if NewSelfQueryTranslator() == nil {
		t.Fatal("nil translator")
	}
}
