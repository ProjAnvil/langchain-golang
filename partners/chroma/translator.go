package chroma

// translator.go ports langchain_community's ChromaTranslator
// (query_constructors/chroma.py): the structured-query visitor rendering
// self-query IR into chroma where-clauses. Comparison renders the shared
// vectorstores DSL ({attribute: {$op: value}}); and/or render the nested
// {$and: [...]}/{$or: [...]} shapes the chroma filter translator accepts.

import (
	"fmt"

	"github.com/projanvil/langchain-golang/core/retrievers"
	"github.com/projanvil/langchain-golang/core/structuredquery"
)

// ChromaTranslator renders structured queries as chroma filter dicts
// (Python langchain_community.query_constructors.chroma.ChromaTranslator).
type ChromaTranslator struct{}

// NewChromaTranslator returns the chroma visitor.
func NewChromaTranslator() *ChromaTranslator { return &ChromaTranslator{} }

// AllowedOperators implements structuredquery.ConstrainedVisitor: chroma
// supports and/or (Python's subset).
func (ChromaTranslator) AllowedOperators() []structuredquery.Operator {
	return []structuredquery.Operator{structuredquery.OperatorAnd, structuredquery.OperatorOr}
}

// AllowedComparators implements structuredquery.ConstrainedVisitor: the six
// comparisons chroma's where grammar carries.
func (ChromaTranslator) AllowedComparators() []structuredquery.Comparator {
	return []structuredquery.Comparator{
		structuredquery.ComparatorEq, structuredquery.ComparatorNe,
		structuredquery.ComparatorGt, structuredquery.ComparatorGte,
		structuredquery.ComparatorLt, structuredquery.ComparatorLte,
	}
}

// VisitComparison renders {attribute: {$comparator: value}}.
func (ChromaTranslator) VisitComparison(c *structuredquery.Comparison) (any, error) {
	if c == nil {
		return nil, fmt.Errorf("chroma: comparison is nil")
	}
	op, ok := comparatorToFilterOp(c.Comparator)
	if !ok {
		return nil, fmt.Errorf("chroma: comparator %q has no filter DSL rendering", c.Comparator)
	}
	return map[string]any{c.Attribute: map[string]any{op: c.Value}}, nil
}

// VisitOperation renders {$and: [...]} / {$or: [...]} over the accepted
// arguments — the nested boolean shapes Python emits verbatim.
func (ChromaTranslator) VisitOperation(o *structuredquery.Operation) (any, error) {
	if o == nil {
		return nil, fmt.Errorf("chroma: operation is nil")
	}
	args := make([]any, 0, len(o.Arguments))
	for i, arg := range o.Arguments {
		result, err := arg.Accept(ChromaTranslator{})
		if err != nil {
			return nil, fmt.Errorf("chroma: operation argument %d: %w", i, err)
		}
		args = append(args, result)
	}
	switch o.Operator {
	case structuredquery.OperatorAnd:
		return map[string]any{"$and": args}, nil
	case structuredquery.OperatorOr:
		return map[string]any{"$or": args}, nil
	default:
		return nil, fmt.Errorf("chroma: operator %q is not allowed", o.Operator)
	}
}

// VisitStructuredQuery renders the query's filter (empty map without one).
func (ChromaTranslator) VisitStructuredQuery(q *structuredquery.StructuredQuery) (any, error) {
	if q == nil {
		return nil, fmt.Errorf("chroma: query is nil")
	}
	if q.Filter == nil {
		return map[string]any{}, nil
	}
	return q.Filter.Accept(ChromaTranslator{})
}

// comparatorToFilterOp maps a comparator to the shared filter DSL operator
// (the public spelling of core's internal mapping for translator packages).
func comparatorToFilterOp(cmp structuredquery.Comparator) (string, bool) {
	switch cmp {
	case structuredquery.ComparatorEq:
		return "$eq", true
	case structuredquery.ComparatorNe:
		return "$ne", true
	case structuredquery.ComparatorGt:
		return "$gt", true
	case structuredquery.ComparatorGte:
		return "$gte", true
	case structuredquery.ComparatorLt:
		return "$lt", true
	case structuredquery.ComparatorLte:
		return "$lte", true
	case structuredquery.ComparatorIn:
		return "$in", true
	case structuredquery.ComparatorNin:
		return "$nin", true
	case structuredquery.ComparatorLike:
		return "$like", true
	default:
		return "", false
	}
}

// NewSelfQueryTranslator wires the chroma visitor into the retriever's
// translator contract.
func NewSelfQueryTranslator() retrievers.StructuredQueryTranslator {
	return retrievers.NewStructuredQueryTranslator(NewChromaTranslator())
}
