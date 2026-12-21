package vectorstores

import (
	"fmt"
	"maps"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/documents"
)

// Filter operator names of the declarative metadata filter DSL. The operator
// set and semantics follow langchain-postgres SearchArgs.filter
// (langchain_postgres/vectorstores.py), which is the baseline for all vector
// store integrations in this repo.
const (
	// FilterEq matches documents whose field equals the operand.
	FilterEq = "$eq"
	// FilterNe matches documents whose field differs from the operand. A
	// missing field never matches (langchain-postgres parity: jsonb_path_match
	// yields NULL for absent keys).
	FilterNe = "$ne"
	// FilterGt matches documents whose field is greater than the operand.
	FilterGt = "$gt"
	// FilterGte matches documents whose field is greater than or equal to the
	// operand.
	FilterGte = "$gte"
	// FilterLt matches documents whose field is less than the operand.
	FilterLt = "$lt"
	// FilterLte matches documents whose field is less than or equal to the
	// operand.
	FilterLte = "$lte"
	// FilterIn matches documents whose field equals any list element.
	FilterIn = "$in"
	// FilterNin matches documents whose field equals no list element. A
	// missing field never matches (langchain-postgres parity).
	FilterNin = "$nin"
	// FilterBetween matches documents whose field lies within the inclusive
	// two-element range [low, high] (langchain-postgres: >= low AND <= high).
	FilterBetween = "$between"
	// FilterExists matches documents where the field is present (true) or
	// absent (false).
	FilterExists = "$exists"
	// FilterLike matches string fields against a case-sensitive SQL LIKE
	// pattern where "%" matches any sequence and "_" matches one character.
	FilterLike = "$like"
	// FilterAnd combines nested filter conditions with logical AND. Its
	// operand is a non-empty list of filter dictionaries.
	FilterAnd = "$and"
	// FilterOr combines nested filter conditions with logical OR. Its operand
	// is a non-empty list of filter dictionaries.
	FilterOr = "$or"
	// FilterNot negates nested filter conditions. Its operand is either a
	// single filter dictionary (negated) or a non-empty list of filter
	// dictionaries (each negated, then AND-combined). Both shapes follow
	// langchain-postgres, which renders a list under $not as the conjunction
	// of the negated conditions.
	FilterNot = "$not"
)

// filterLogicalOperators are the boolean operators accepted at condition
// position. They may only appear as the single key of a filter dictionary
// (langchain-postgres _create_filter_clause); a field condition must use one
// of supportedFilterOperators instead.
var filterLogicalOperators = []string{FilterAnd, FilterOr, FilterNot}

// maxFilterDepth bounds $and/$or/$not recursion so a pathologically (or
// maliciously) nested filter fails validation instead of exhausting the
// stack. Python has no explicit bound; this is a Go-side safety measure.
const maxFilterDepth = 20

func isLogicalFilterOperator(op string) bool {
	return slices.Contains(filterLogicalOperators, op)
}

// IsLogicalFilterOperator reports whether op is one of the nested boolean
// filter operators ($and, $or, $not).
func IsLogicalFilterOperator(op string) bool {
	return isLogicalFilterOperator(op)
}

// LogicalFilterOperands validates the list operand of a nested $and/$or/$not
// key: a non-empty []any of filter dictionaries (or []map[string]any) and
// returns its elements. Store translators use it when rendering the nested
// boolean operators natively.
func LogicalFilterOperands(op string, operand any) ([]map[string]any, error) {
	return logicalFilterOperands(op, operand)
}

// supportedFilterOperators lists every value operator accepted by
// ValidateFilter for field conditions.
var supportedFilterOperators = []string{
	FilterEq, FilterNe, FilterGt, FilterGte, FilterLt, FilterLte,
	FilterIn, FilterNin, FilterBetween, FilterExists, FilterLike,
}

// ValidateFilter reports whether filter is a well-formed declarative filter.
//
// A filter maps field names to either a literal value (equality shorthand) or
// a single-entry map of operator to operand:
//
//	{"group": "a", "page": {"$gt": 2}, "name": {"$like": "%al%"}}
//
// Top-level fields are ANDed. One operator per condition (langchain-postgres
// rejects multi-operator conditions as well). Field names must be non-empty
// and must not start with "$" (that prefix is reserved for operators).
//
// Boolean nesting follows the langchain-postgres filter DSL: a filter whose
// single key is "$and" or "$or" combines a non-empty list of nested filter
// dictionaries with that connective, and "$not" negates either a single
// filter dictionary or a non-empty list of them (the list form is the
// conjunction of the negated entries). Nested dictionaries follow the same
// grammar recursively; a multi-key dictionary may only contain field names:
//
//	{"$or": [
//	  {"group": "a", "page": {"$gt": 2}},
//	  {"$not": {"group": {"$eq": "b"}}},
//	]}
//
// ValidateFilter returns an error for structurally invalid filters so stores
// can fail loudly before executing a search; use MatchFilter for evaluation.
// Nesting deeper than maxFilterDepth is rejected as a recursion guard.
func ValidateFilter(filter map[string]any) error {
	return validateFilter(filter, 1)
}

func validateFilter(filter map[string]any, depth int) error {
	if depth > maxFilterDepth {
		return fmt.Errorf(
			"invalid filter: nesting exceeds the maximum depth of %d", maxFilterDepth,
		)
	}
	for _, field := range slices.Sorted(maps.Keys(filter)) {
		if field == "" {
			return fmt.Errorf("invalid filter: field name must not be empty")
		}
		if strings.HasPrefix(field, "$") {
			// Only $and/$or/$not are accepted at condition position, and only
			// as the single key of a filter dictionary (langchain-postgres
			// _create_filter_clause).
			if len(filter) == 1 && isLogicalFilterOperator(field) {
				if err := validateLogicalFilter(field, filter[field], depth); err != nil {
					return err
				}
				continue
			}
			return fmt.Errorf(
				"invalid filter condition. Expected a field but got an operator: %s",
				field,
			)
		}
		if err := validateCondition(field, filter[field]); err != nil {
			return err
		}
	}
	return nil
}

// validateLogicalFilter validates the operand of a nested $and/$or/$not key,
// mirroring langchain-postgres: $and/$or require a non-empty list of filter
// dictionaries; $not requires either a non-empty filter dictionary or a
// non-empty list of them.
func validateLogicalFilter(op string, operand any, depth int) error {
	switch op {
	case FilterAnd, FilterOr:
		conditions, err := logicalFilterOperands(op, operand)
		if err != nil {
			return err
		}
		for _, condition := range conditions {
			if err := validateFilter(condition, depth+1); err != nil {
				return err
			}
		}
	case FilterNot:
		if sub, isMap := operand.(map[string]any); isMap {
			if len(sub) == 0 {
				return fmt.Errorf(
					"invalid filter condition for %s: expected a non-empty filter dictionary", op,
				)
			}
			return validateFilter(sub, depth+1)
		}
		conditions, err := logicalFilterOperands(op, operand)
		if err != nil {
			return err
		}
		for _, condition := range conditions {
			if err := validateFilter(condition, depth+1); err != nil {
				return err
			}
		}
	}
	return nil
}

// logicalFilterOperands checks that operand is a non-empty list of filter
// dictionaries ([]any of map[string]any, or []map[string]any) and returns the
// elements. It is the shared operand contract of $and/$or and the list form
// of $not.
func logicalFilterOperands(op string, operand any) ([]map[string]any, error) {
	invalid := func(reason string) ([]map[string]any, error) {
		return nil, fmt.Errorf("invalid filter condition for %s: %s", op, reason)
	}
	switch typed := operand.(type) {
	case []any:
		if len(typed) == 0 {
			return invalid("expected a non-empty list of filter conditions")
		}
		conditions := make([]map[string]any, 0, len(typed))
		for _, item := range typed {
			sub, isMap := item.(map[string]any)
			if !isMap {
				return invalid(fmt.Sprintf(
					"each condition must be a filter dictionary, got %T", item,
				))
			}
			if len(sub) == 0 {
				return invalid("conditions must not be empty dictionaries")
			}
			conditions = append(conditions, sub)
		}
		return conditions, nil
	case []map[string]any:
		if len(typed) == 0 {
			return invalid("expected a non-empty list of filter conditions")
		}
		for _, sub := range typed {
			if len(sub) == 0 {
				return invalid("conditions must not be empty dictionaries")
			}
		}
		return typed, nil
	default:
		return invalid(fmt.Sprintf("expected a list of filter conditions, got %T", operand))
	}
}

func validateCondition(field string, condition any) error {
	op, operand, err := splitCondition(condition)
	if err != nil {
		return fmt.Errorf("invalid filter condition for field %q: %w", field, err)
	}
	switch op {
	case FilterEq, FilterNe:
		if !isScalarValue(operand) {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s requires a scalar operand, use %s for membership",
				field, op, FilterIn,
			)
		}
	case FilterGt, FilterGte, FilterLt, FilterLte:
		if _, ok := numericValue(operand); !ok {
			if _, isString := operand.(string); !isString {
				return fmt.Errorf(
					"invalid filter condition for field %q: %s requires a string or numeric operand, got %T",
					field, op, operand,
				)
			}
		}
	case FilterIn, FilterNin:
		items, err := operandList(operand)
		if err != nil {
			return fmt.Errorf("invalid filter condition for field %q: %s: %w", field, op, err)
		}
		for _, item := range items {
			// langchain-postgres only allows str/int/float in $in/$nin.
			if _, isNumeric := numericValue(item); !isNumeric {
				if _, isString := item.(string); !isString {
					return fmt.Errorf(
						"invalid filter condition for field %q: %s only supports string and numeric elements, got %T",
						field, op, item,
					)
				}
			}
		}
	case FilterBetween:
		items, err := operandList(operand)
		if err != nil {
			return fmt.Errorf("invalid filter condition for field %q: %s: %w", field, op, err)
		}
		if len(items) != 2 {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s requires exactly two bounds [low, high], got %d",
				field, op, len(items),
			)
		}
		_, lowIsNumeric := numericValue(items[0])
		_, highIsNumeric := numericValue(items[1])
		if lowIsNumeric != highIsNumeric {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s bounds must both be numeric or both be strings",
				field, op,
			)
		}
		if !lowIsNumeric &&
			(!isStringOrNumeric(items[0]) || !isStringOrNumeric(items[1])) {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s bounds must both be numeric or both be strings",
				field, op,
			)
		}
	case FilterExists:
		if _, isBool := operand.(bool); !isBool {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s requires a boolean operand, got %T",
				field, op, operand,
			)
		}
	case FilterLike:
		if _, isString := operand.(string); !isString {
			return fmt.Errorf(
				"invalid filter condition for field %q: %s requires a string pattern operand, got %T",
				field, op, operand,
			)
		}
	default:
		return fmt.Errorf(
			"invalid operator: %s. Expected one of %s",
			op, strings.Join(supportedFilterOperators, ", "),
		)
	}
	return nil
}

// splitCondition normalizes a condition into an operator and its operand. A
// non-map condition is the equality shorthand.
func splitCondition(condition any) (string, any, error) {
	switch typed := condition.(type) {
	case map[string]any:
		if len(typed) != 1 {
			return "", nil, fmt.Errorf(
				"expected a value which is a dictionary with a single key that corresponds to an operator but got %d keys",
				len(typed),
			)
		}
		op := slices.Sorted(maps.Keys(typed))[0]
		if !slices.Contains(supportedFilterOperators, op) {
			return op, typed[op], fmt.Errorf(
				"invalid operator: %s. Expected one of %s",
				op, strings.Join(supportedFilterOperators, ", "),
			)
		}
		return op, typed[op], nil
	default:
		if !isScalarValue(condition) {
			return "", nil, fmt.Errorf(
				"expected a scalar value or a single-operator dictionary, got %T",
				condition,
			)
		}
		return FilterEq, condition, nil
	}
}

// matchState is a three-valued match outcome mirroring the SQL NULL
// propagation of the langchain-postgres jsonb translation: a condition on an
// absent field (or a comparison with an incompatible type) evaluates to
// unknown rather than false, exactly as jsonb_path_match yields NULL there.
// Under plain AND/OR unknown behaves like false (the document does not
// match), and only $not distinguishes the two: NOT(false) matches, while
// NOT(NULL) does not.
type matchState int

const (
	matchFalse matchState = iota
	matchTrue
	matchUnknown
)

// invertState is SQL three-valued negation: NOT(true)=false, NOT(false)=true,
// NOT(unknown)=unknown.
func invertState(state matchState) matchState {
	switch state {
	case matchTrue:
		return matchFalse
	case matchFalse:
		return matchTrue
	default:
		return matchUnknown
	}
}

// MatchFilter reports whether doc satisfies the declarative filter. All
// top-level field conditions must hold (logical AND), and nested $and/$or/
// $not keys combine their nested filter dictionaries with that boolean.
// Structurally invalid filters (unknown operators, wrong operand shapes,
// operators mixed with fields) never match; call ValidateFilter first to
// surface such mistakes with explicit errors.
//
// Semantics follow langchain-postgres SQL translation: every operator except
// $exists evaluates to false when the metadata field is absent (or nil),
// including $ne and $nin. Type mismatches between the stored value and the
// operand also evaluate to false rather than erroring.
//
// Nested $not applies SQL three-valued negation: it matches when the nested
// condition definitively fails, so a $not over a condition whose field is
// absent (unknown, i.e. the SQL NULL outcome) does not match. $and/$or
// collapse unknown to "no match" exactly as the flat AND does. Two flat
// behaviors are kept as-is: a non-string field never matches $like, and
// $exists is always definitively true or false.
func MatchFilter(doc documents.Document, filter map[string]any) bool {
	state, ok := matchFilterNode(doc, filter, 1)
	return ok && state == matchTrue
}

// matchFilterNode evaluates one filter dictionary (a flat field map, or a
// single $and/$or/$not key) and reports ok=false for structurally invalid
// filters, which never match.
func matchFilterNode(doc documents.Document, filter map[string]any, depth int) (matchState, bool) {
	if depth > maxFilterDepth {
		return matchFalse, false
	}
	result := matchTrue
	for field, condition := range filter {
		// Field names rejected by ValidateFilter never match here either.
		if field == "" {
			return matchFalse, false
		}
		if strings.HasPrefix(field, "$") {
			// Logical operators are only valid as the single key of a filter
			// dictionary; anything else is structurally invalid.
			if len(filter) == 1 && isLogicalFilterOperator(field) {
				return matchLogicalNode(doc, field, condition, depth)
			}
			return matchFalse, false
		}
		value, present := doc.Metadata[field]
		state, ok := matchFieldCondition(condition, value, present)
		if !ok {
			return matchFalse, false
		}
		if state == matchFalse {
			return matchFalse, true
		}
		if state == matchUnknown {
			result = matchUnknown
		}
	}
	return result, true
}

// matchLogicalNode evaluates a nested $and/$or/$not operand with the same
// three-valued logic as the SQL translation ($not list form is the
// conjunction of the negated entries).
func matchLogicalNode(doc documents.Document, op string, operand any, depth int) (matchState, bool) {
	switch op {
	case FilterAnd, FilterOr:
		conditions, err := logicalFilterOperands(op, operand)
		if err != nil {
			return matchFalse, false
		}
		// AND starts at its identity (all must hold); OR starts at its
		// identity (none holds).
		result := matchFalse
		if op == FilterAnd {
			result = matchTrue
		}
		for _, condition := range conditions {
			state, ok := matchFilterNode(doc, condition, depth+1)
			if !ok {
				return matchFalse, false
			}
			if op == FilterOr {
				if state == matchTrue {
					return matchTrue, true
				}
				if state == matchUnknown {
					result = matchUnknown
				}
			} else {
				if state == matchFalse {
					return matchFalse, true
				}
				if state == matchUnknown {
					result = matchUnknown
				}
			}
		}
		return result, true
	case FilterNot:
		if sub, isMap := operand.(map[string]any); isMap {
			if len(sub) == 0 {
				return matchFalse, false
			}
			state, ok := matchFilterNode(doc, sub, depth+1)
			if !ok {
				return matchFalse, false
			}
			return invertState(state), true
		}
		conditions, err := logicalFilterOperands(op, operand)
		if err != nil {
			return matchFalse, false
		}
		result := matchTrue
		for _, condition := range conditions {
			state, ok := matchFilterNode(doc, condition, depth+1)
			if !ok {
				return matchFalse, false
			}
			switch invertState(state) {
			case matchFalse:
				return matchFalse, true
			case matchUnknown:
				result = matchUnknown
			}
		}
		return result, true
	}
	return matchFalse, false
}

// matchCondition mirrors splitCondition for evaluation: it returns ok=false
// for structurally invalid conditions.
func matchCondition(condition any) (op string, operand any, ok bool) {
	switch typed := condition.(type) {
	case map[string]any:
		if len(typed) != 1 {
			return "", nil, false
		}
		for key, value := range typed {
			if !slices.Contains(supportedFilterOperators, key) {
				return "", nil, false
			}
			return key, value, true
		}
		return "", nil, false
	default:
		if !isScalarValue(condition) {
			return "", nil, false
		}
		return FilterEq, condition, true
	}
}

// matchFieldCondition parses a field condition and evaluates it against the
// stored value; ok=false marks a structurally invalid condition (never
// matches).
func matchFieldCondition(condition any, value any, present bool) (matchState, bool) {
	op, operand, ok := matchCondition(condition)
	if !ok {
		return matchFalse, false
	}
	return matchOperator(op, operand, value, present)
}

// matchOperator evaluates one field operator with SQL NULL semantics:
// absent (or nil) fields and type-incompatible comparisons yield
// matchUnknown. ok=false marks operand shapes rejected by ValidateFilter;
// such filters never match. Flat filters observe only the true/false
// distinction (AND over top-level conditions collapses unknown to no-match),
// so the outcome for every flat filter is unchanged.
func matchOperator(op string, operand, value any, present bool) (matchState, bool) {
	switch op {
	case FilterEq:
		if !present || value == nil {
			return matchUnknown, true
		}
		if valuesEqual(value, operand) {
			return matchTrue, true
		}
		return matchFalse, true
	case FilterNe:
		if !present || value == nil {
			return matchUnknown, true
		}
		if valuesEqual(value, operand) {
			return matchFalse, true
		}
		return matchTrue, true
	case FilterGt, FilterGte, FilterLt, FilterLte:
		if !present || value == nil {
			return matchUnknown, true
		}
		order, ok := compareValues(value, operand)
		if !ok {
			return matchUnknown, true
		}
		if switchOrder(op, order) {
			return matchTrue, true
		}
		return matchFalse, true
	case FilterIn:
		if !present || value == nil {
			return matchUnknown, true
		}
		items, ok := toAnySlice(operand)
		if !ok {
			return matchFalse, false
		}
		for _, item := range items {
			if !isStringOrNumeric(item) {
				continue
			}
			if valuesEqual(value, item) {
				return matchTrue, true
			}
		}
		return matchFalse, true
	case FilterNin:
		if !present || value == nil {
			return matchUnknown, true
		}
		items, ok := toAnySlice(operand)
		if !ok {
			return matchFalse, false
		}
		for _, item := range items {
			if !isStringOrNumeric(item) {
				continue
			}
			if valuesEqual(value, item) {
				return matchFalse, true
			}
		}
		return matchTrue, true
	case FilterBetween:
		if !present || value == nil {
			return matchUnknown, true
		}
		items, ok := toAnySlice(operand)
		if !ok || len(items) != 2 {
			return matchFalse, false
		}
		lowOrder, ok := compareValues(value, items[0])
		if !ok {
			return matchUnknown, true
		}
		highOrder, ok := compareValues(value, items[1])
		if !ok {
			return matchUnknown, true
		}
		if lowOrder >= 0 && highOrder <= 0 {
			return matchTrue, true
		}
		return matchFalse, true
	case FilterExists:
		want, isBool := operand.(bool)
		if !isBool {
			return matchFalse, false
		}
		if want == present {
			return matchTrue, true
		}
		return matchFalse, true
	case FilterLike:
		pattern, isString := operand.(string)
		if !isString {
			return matchFalse, false
		}
		if !present || value == nil {
			return matchUnknown, true
		}
		text, isString := value.(string)
		if !isString {
			// Flat parity: a non-string field never matches LIKE.
			return matchFalse, true
		}
		if likeMatch(pattern, text) {
			return matchTrue, true
		}
		return matchFalse, true
	default:
		return matchFalse, false
	}
}

func switchOrder(op string, order int) bool {
	switch op {
	case FilterGt:
		return order > 0
	case FilterGte:
		return order >= 0
	case FilterLt:
		return order < 0
	case FilterLte:
		return order <= 0
	default:
		return false
	}
}

// valuesEqual compares scalar metadata values with numeric normalization so
// that int 5, int64 5, and float64 5 compare equal regardless of which side
// they appear on.
func valuesEqual(a, b any) bool {
	if aNumeric, ok := numericValue(a); ok {
		bNumeric, ok := numericValue(b)
		return ok && aNumeric == bNumeric
	}
	aString, aIsString := a.(string)
	bString, bIsString := b.(string)
	if aIsString && bIsString {
		return aString == bString
	}
	aBool, aIsBool := a.(bool)
	bBool, bIsBool := b.(bool)
	return aIsBool && bIsBool && aBool == bBool
}

// compareValues returns -1/0/+1 when both values are numbers or both are
// strings, and ok=false otherwise.
func compareValues(a, b any) (int, bool) {
	if aNumeric, ok := numericValue(a); ok {
		bNumeric, ok := numericValue(b)
		if !ok {
			return 0, false
		}
		switch {
		case aNumeric < bNumeric:
			return -1, true
		case aNumeric > bNumeric:
			return 1, true
		default:
			return 0, true
		}
	}
	aString, aIsString := a.(string)
	bString, bIsString := b.(string)
	if aIsString && bIsString {
		return strings.Compare(aString, bString), true
	}
	return 0, false
}

func numericValue(value any) (float64, bool) {
	switch typed := value.(type) {
	case int:
		return float64(typed), true
	case int8:
		return float64(typed), true
	case int16:
		return float64(typed), true
	case int32:
		return float64(typed), true
	case int64:
		return float64(typed), true
	case uint:
		return float64(typed), true
	case uint8:
		return float64(typed), true
	case uint16:
		return float64(typed), true
	case uint32:
		return float64(typed), true
	case uint64:
		return float64(typed), true
	case float32:
		return float64(typed), true
	case float64:
		return typed, true
	default:
		return 0, false
	}
}

// isScalarValue reports whether value is a valid $eq operand: string, number,
// bool, or nil.
func isScalarValue(value any) bool {
	switch value.(type) {
	case string, bool, nil:
		return true
	default:
		_, isNumeric := numericValue(value)
		return isNumeric
	}
}

// operandList converts list operands ($in/$nin/$between) to []any. It accepts
// []any plus typed scalar slices so callers can write natural Go literals.
func operandList(operand any) ([]any, error) {
	items, ok := toAnySlice(operand)
	if !ok {
		return nil, fmt.Errorf("requires a list operand, got %T", operand)
	}
	return items, nil
}

func isStringOrNumeric(value any) bool {
	if _, isString := value.(string); isString {
		return true
	}
	_, isNumeric := numericValue(value)
	return isNumeric
}

func toAnySlice(value any) ([]any, bool) {
	switch typed := value.(type) {
	case []any:
		return typed, true
	case []string, []int, []int32, []int64, []float32, []float64, []uint:
		reflected := reflect.ValueOf(typed)
		out := make([]any, reflected.Len())
		for i := range out {
			out[i] = reflected.Index(i).Interface()
		}
		return out, true
	default:
		return nil, false
	}
}

// likeMatch implements case-sensitive SQL LIKE matching where "%" matches any
// sequence (including empty) and "_" matches exactly one character, mirroring
// the SQL LIKE translation used by langchain-postgres for $like.
func likeMatch(pattern, text string) bool {
	var builder strings.Builder
	builder.WriteString("^")
	for _, char := range pattern {
		switch char {
		case '%':
			builder.WriteString(".*")
		case '_':
			builder.WriteString(".")
		default:
			builder.WriteString(regexp.QuoteMeta(string(char)))
		}
	}
	builder.WriteString("$")
	matched, err := regexp.MatchString(builder.String(), text)
	return err == nil && matched
}
