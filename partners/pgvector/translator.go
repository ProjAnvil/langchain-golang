package pgvector

// translator.go ports langchain_postgres's PGVectorTranslator
// (translator.py): the structured-query visitor rendering self-query IR into
// the shared filter DSL the pgvector SQL renderer consumes. Python's allow
// lists: operators and/or; comparators eq, ne, gt, lt, in, nin, contain,
// like. CONTAIN has no filter-DSL rendering in Go (documented divergence);
// LIKE renders $like which the SQL renderer supports.

import (
	"fmt"

	"github.com/projanvil/langchain-golang/core/retrievers"
	"github.com/projanvil/langchain-golang/core/structuredquery"
)

// PGVectorTranslator renders structured queries as filter dicts for the
// pgvector SQL renderer (Python langchain_postgres.translator.PGVectorTranslator).
type PGVectorTranslator struct{}

// NewPGVectorTranslator returns the pgvector visitor.
func NewPGVectorTranslator() *PGVectorTranslator { return &PGVectorTranslator{} }

// AllowedOperators implements structuredquery.ConstrainedVisitor.
func (PGVectorTranslator) AllowedOperators() []structuredquery.Operator {
	return []structuredquery.Operator{structuredquery.OperatorAnd, structuredquery.OperatorOr}
}

// AllowedComparators implements structuredquery.ConstrainedVisitor
// (Python's subset; ComparatorContain is listed there but has no Go filter-DSL
// rendering and errors loudly here).
func (PGVectorTranslator) AllowedComparators() []structuredquery.Comparator {
	return []structuredquery.Comparator{
		structuredquery.ComparatorEq, structuredquery.ComparatorNe,
		structuredquery.ComparatorGt, structuredquery.ComparatorLt,
		structuredquery.ComparatorIn, structuredquery.ComparatorNin,
		structuredquery.ComparatorContain, structuredquery.ComparatorLike,
	}
}

// VisitComparison renders {attribute: {$comparator: value}}.
func (PGVectorTranslator) VisitComparison(c *structuredquery.Comparison) (any, error) {
	if c == nil {
		return nil, fmt.Errorf("pgvector: comparison is nil")
	}
	op, ok := comparatorToFilterOp(c.Comparator)
	if !ok {
		return nil, fmt.Errorf("pgvector: comparator %q has no filter DSL rendering (CONTAIN has no Go equivalent)", c.Comparator)
	}
	return map[string]any{c.Attribute: map[string]any{op: c.Value}}, nil
}

// VisitOperation renders {$and: [...]} / {$or: [...]} — the nested shapes
// the SQL renderer parenthesizes.
func (PGVectorTranslator) VisitOperation(o *structuredquery.Operation) (any, error) {
	if o == nil {
		return nil, fmt.Errorf("pgvector: operation is nil")
	}
	args := make([]any, 0, len(o.Arguments))
	for i, arg := range o.Arguments {
		result, err := arg.Accept(PGVectorTranslator{})
		if err != nil {
			return nil, fmt.Errorf("pgvector: operation argument %d: %w", i, err)
		}
		args = append(args, result)
	}
	switch o.Operator {
	case structuredquery.OperatorAnd:
		return map[string]any{"$and": args}, nil
	case structuredquery.OperatorOr:
		return map[string]any{"$or": args}, nil
	default:
		return nil, fmt.Errorf("pgvector: operator %q is not allowed", o.Operator)
	}
}

// VisitStructuredQuery renders the query's filter (empty map without one).
func (PGVectorTranslator) VisitStructuredQuery(q *structuredquery.StructuredQuery) (any, error) {
	if q == nil {
		return nil, fmt.Errorf("pgvector: query is nil")
	}
	if q.Filter == nil {
		return map[string]any{}, nil
	}
	return q.Filter.Accept(PGVectorTranslator{})
}

// comparatorToFilterOp maps a comparator to the shared filter DSL operator.
func comparatorToFilterOp(cmp structuredquery.Comparator) (string, bool) {
	switch cmp {
	case structuredquery.ComparatorEq:
		return "$eq", true
	case structuredquery.ComparatorNe:
		return "$ne", true
	case structuredquery.ComparatorGt:
		return "$gt", true
	case structuredquery.ComparatorLt:
		return "$lt", true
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

// NewSelfQueryTranslator wires the pgvector visitor into the retriever's
// translator contract.
func NewSelfQueryTranslator() retrievers.StructuredQueryTranslator {
	return retrievers.NewStructuredQueryTranslator(NewPGVectorTranslator())
}
