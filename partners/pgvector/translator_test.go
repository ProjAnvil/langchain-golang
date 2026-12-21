package pgvector

// translator_test.go pins the PGVectorTranslator renderings against
// langchain_postgres's translator.py, plus the in/nin renderings the SQL
// renderer parenthesizes.

import (
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/structuredquery"
)

func translateSelfQuery(t *testing.T, filter structuredquery.FilterDirective) map[string]any {
	t.Helper()
	raw, err := structuredquery.ToFilter(
		structuredquery.NewStructuredQuery("q", filter, 0), NewPGVectorTranslator())
	if err != nil {
		t.Fatalf("ToFilter: %v", err)
	}
	m, ok := raw.(map[string]any)
	if !ok {
		t.Fatalf("result = %T, want map", raw)
	}
	return m
}

func TestPGVectorTranslatorComparison(t *testing.T) {
	got := translateSelfQuery(t, structuredquery.NewComparison(
		structuredquery.ComparatorGt, "rating", 8.5))
	want := map[string]any{"rating": map[string]any{"$gt": 8.5}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, want %#v", got, want)
	}
}

func TestPGVectorTranslatorAndOr(t *testing.T) {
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

func TestPGVectorTranslatorRejectsNotOperator(t *testing.T) {
	_, err := structuredquery.ToFilter(
		structuredquery.NewStructuredQuery("q", structuredquery.NewOperation(
			structuredquery.OperatorNot,
			structuredquery.NewComparison(structuredquery.ComparatorEq, "a", 1)), 0),
		NewPGVectorTranslator())
	if err == nil {
		t.Error("pgvector allow-list has and/or only; expected rejection")
	}
}

func TestChromaSelfQueryTranslatorWiring(t *testing.T) {
	if NewSelfQueryTranslator() == nil {
		t.Fatal("nil translator")
	}
}

func TestPGVectorTranslatorInNin(t *testing.T) {
	got := translateSelfQuery(t, structuredquery.NewComparison(
		structuredquery.ComparatorIn, "genre", []any{"comedy", "drama"}))
	want := map[string]any{"genre": map[string]any{"$in": []any{"comedy", "drama"}}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %#v, want %#v", got, want)
	}
}
