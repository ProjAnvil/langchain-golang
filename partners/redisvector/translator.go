package redisvector

// translator.go ports langchain_community's RedisTranslator
// (query_constructors/redis.py): the structured-query visitor rendering
// self-query IR into the shared filter DSL the redisvector query renderer
// consumes. Python's allow list also carries CONTAIN and LIKE; the Go
// renderer rejects $like outright and CONTAIN has no DSL op, so both are
// narrowed out here and fail loudly rather than mis-filtering
// (redisvector's documented unsupported-operator list).

import (
	"fmt"

	"github.com/projanvil/langchain-golang/core/retrievers"
	"github.com/projanvil/langchain-golang/core/structuredquery"
)

// RedisTranslator renders structured queries as filter dicts for the
// redisvector SQL renderer (Python langchain_postgres.translator.RedisTranslator).
type RedisTranslator struct{}

// NewRedisTranslator returns the redisvector visitor.
func NewRedisTranslator() *RedisTranslator { return &RedisTranslator{} }

// AllowedOperators implements structuredquery.ConstrainedVisitor.
func (RedisTranslator) AllowedOperators() []structuredquery.Operator {
	return []structuredquery.Operator{structuredquery.OperatorAnd, structuredquery.OperatorOr}
}

// AllowedComparators implements structuredquery.ConstrainedVisitor
// (Python's subset narrowed to what the Go RediSearch renderer supports).
func (RedisTranslator) AllowedComparators() []structuredquery.Comparator {
	return []structuredquery.Comparator{
		structuredquery.ComparatorEq, structuredquery.ComparatorNe,
		structuredquery.ComparatorGt, structuredquery.ComparatorLt,
		structuredquery.ComparatorGte, structuredquery.ComparatorLte,
	}
}

// VisitComparison renders {attribute: {$comparator: value}}.
func (RedisTranslator) VisitComparison(c *structuredquery.Comparison) (any, error) {
	if c == nil {
		return nil, fmt.Errorf("redisvector: comparison is nil")
	}
	op, ok := comparatorToFilterOp(c.Comparator)
	if !ok {
		return nil, fmt.Errorf("redisvector: comparator %q has no filter DSL rendering (CONTAIN has no Go equivalent)", c.Comparator)
	}
	return map[string]any{c.Attribute: map[string]any{op: c.Value}}, nil
}

// VisitOperation renders {$and: [...]} / {$or: [...]} — the nested shapes
// the SQL renderer parenthesizes.
func (RedisTranslator) VisitOperation(o *structuredquery.Operation) (any, error) {
	if o == nil {
		return nil, fmt.Errorf("redisvector: operation is nil")
	}
	args := make([]any, 0, len(o.Arguments))
	for i, arg := range o.Arguments {
		result, err := arg.Accept(RedisTranslator{})
		if err != nil {
			return nil, fmt.Errorf("redisvector: operation argument %d: %w", i, err)
		}
		args = append(args, result)
	}
	switch o.Operator {
	case structuredquery.OperatorAnd:
		return map[string]any{"$and": args}, nil
	case structuredquery.OperatorOr:
		return map[string]any{"$or": args}, nil
	default:
		return nil, fmt.Errorf("redisvector: operator %q is not allowed", o.Operator)
	}
}

// VisitStructuredQuery renders the query's filter (empty map without one).
func (RedisTranslator) VisitStructuredQuery(q *structuredquery.StructuredQuery) (any, error) {
	if q == nil {
		return nil, fmt.Errorf("redisvector: query is nil")
	}
	if q.Filter == nil {
		return map[string]any{}, nil
	}
	return q.Filter.Accept(RedisTranslator{})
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
	case structuredquery.ComparatorGte:
		return "$gte", true
	case structuredquery.ComparatorLte:
		return "$lte", true
	default:
		return "", false
	}
}

// NewSelfQueryTranslator wires the redisvector visitor into the retriever's
// translator contract.
func NewSelfQueryTranslator() retrievers.StructuredQueryTranslator {
	return retrievers.NewStructuredQueryTranslator(NewRedisTranslator())
}
