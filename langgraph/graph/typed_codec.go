package graph

// typed_codec.go implements the state conversion layer of the typed
// StateGraph façade — the Go analog of Python's pydantic state handling
// (graph/state.py): `_coerce_state(schema, dict)` materializes a typed state
// object at the node-input boundary, and `_state_items(obj)`
// (pregel/_messages.py:50-63) flattens a returned model into channel updates
// over ALL declared fields (no exclude_unset/None filtering — a typed node
// return overwrites every declared key).
//
// The codec is reflection-based rather than a JSON round-trip because an
// in-memory state map carries Go-native values (messages.Message slices,
// typed channels) that a JSON cycle would re-materialize in their wire shape.
// Field names follow the struct's json tags (the Go spelling of pydantic
// field names); untagged fields use their Go name; unknown map keys are
// ignored (pydantic's default extra behavior) and missing keys decode to the
// field's zero value (pydantic's default-tolerant fields — strict-required
// semantics are not expressible on a Go struct; supply a custom Codec to
// enforce them).

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"sync"
	"time"
)

// Codec converts between a typed state object and the dynamic channel map at
// the typed façade's boundaries. The default reflection codec covers struct
// states with json tags; custom codecs (e.g. strict validators) plug in via
// TypedStateGraph.WithCodec.
type Codec interface {
	// DecodeState materializes a typed state from the channel map. Missing
	// keys decode to zero values; unknown keys are ignored.
	DecodeState(state map[string]any, out any) error
	// EncodeUpdate flattens a typed node return into channel updates. Every
	// declared field is written (zero values overwrite) — Python's
	// `_state_items` model-return semantics.
	EncodeUpdate(v any) (map[string]any, error)
}

// ReflectCodec is the default Codec: struct states keyed by json tags. The
// zero value copies slices and maps at the decode boundary (the pydantic
// model-construction posture). Set Shared to skip the copies — the
// TypedDict posture, where the decoded state aliases the channel-owned
// values and the node MUST treat it as read-only; mutation then corrupts
// the state other consumers (checkpoints, streams, sibling nodes) see.
// Read-heavy agent states with large message histories pay the copy per
// node boundary otherwise (issue #6).
type ReflectCodec struct {
	Shared bool
}

// DecodeState implements Codec.
func (c ReflectCodec) DecodeState(state map[string]any, out any) error {
	rv := reflect.ValueOf(out)
	if rv.Kind() != reflect.Pointer || rv.IsNil() {
		return fmt.Errorf("graph: DecodeState needs a non-nil pointer, got %T", out)
	}
	if state == nil {
		return nil
	}
	// Unwrap pointer chains onto the struct target, allocating nil pointers
	// so &ptr (a **T receiver holding nil) decodes into a fresh T.
	target := rv.Elem()
	for target.Kind() == reflect.Pointer {
		if target.IsNil() {
			target.Set(reflect.New(target.Type().Elem()))
		}
		target = target.Elem()
	}
	if target.Kind() != reflect.Struct {
		return fmt.Errorf("graph: DecodeState needs a struct target, got %T", out)
	}
	if err := c.decodeStruct(target, state, ""); err != nil {
		return err
	}
	return nil
}

// EncodeUpdate implements Codec.
func (ReflectCodec) EncodeUpdate(v any) (map[string]any, error) {
	if v == nil {
		return map[string]any{}, nil
	}
	rv := reflect.ValueOf(v)
	for rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return map[string]any{}, nil
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return nil, fmt.Errorf("graph: EncodeUpdate needs a struct state, got %T", v)
	}
	return encodeStruct(rv)
}

// layoutField is one participating field of a cached struct layout.
type layoutField struct {
	key  string       // state key
	typ  reflect.Type // field type
	path []int        // full field path from the struct root (issue #6: precomputed at layout time, never allocated in the decode/encode hot path)
}

// structLayout is a struct type's field plan, computed once and cached per
// reflect.Type (the amortization stdlib encoding/json applies internally):
// decode and encode walk this plan instead of re-deriving field keys from
// struct tags on every call. Field order follows declaration order, so
// encode emits the same key set as before.
type structLayout struct {
	fields []layoutField
}

var layoutCache sync.Map // reflect.Type -> *structLayout

// layoutOf returns the cached layout for a struct type, deriving it on first
// use. Nested structs encountered during conversion go through the same
// cache, so a deep state pays derivation once per distinct type.
func layoutOf(t reflect.Type) *structLayout {
	if cached, ok := layoutCache.Load(t); ok {
		return cached.(*structLayout)
	}
	// Pass 1: the type's own fields. Pass 2: an untagged embedded struct
	// (or *struct) flattens its promoted fields into the plan — the
	// encoding/json and Python class-inheritance behavior — so inherited
	// state keys keep their channel names. On a key conflict the shallower
	// declaration wins (encoding/json's rule).
	fields := make([]layoutField, 0, t.NumField())
	ownKeys := map[string]bool{}
	for i := range t.NumField() {
		f := t.Field(i)
		// An untagged embedded struct is not a field of its own; its inner
		// fields join the plan in pass 2 (embedded non-structs stay named
		// fields, matching encoding/json).
		embedded := f.Type
		if embedded.Kind() == reflect.Pointer {
			embedded = embedded.Elem()
		}
		if f.Anonymous && embedded.Kind() == reflect.Struct && !hasJSONTag(f) {
			continue
		}
		key, ok := fieldKey(f)
		if !ok {
			continue
		}
		ownKeys[key] = true
		fields = append(fields, layoutField{key: key, typ: f.Type, path: []int{i}})
	}
	for i := range t.NumField() {
		f := t.Field(i)
		embedded := f.Type
		if embedded.Kind() == reflect.Pointer {
			embedded = embedded.Elem()
		}
		if !f.Anonymous || embedded.Kind() != reflect.Struct || hasJSONTag(f) {
			continue
		}
		for _, inner := range layoutOf(embedded).fields {
			if ownKeys[inner.key] {
				continue
			}
			ownKeys[inner.key] = true
			// Chain the promoted field's path behind the embedding index.
			fields = append(fields, layoutField{
				key:  inner.key,
				typ:  inner.typ,
				path: append([]int{i}, inner.path...),
			})
		}
	}
	layout := &structLayout{fields: fields}
	actual, _ := layoutCache.LoadOrStore(t, layout)
	return actual.(*structLayout)
}

// hasJSONTag reports whether the field carries any json tag (a tagged
// embedded struct stays a regular named field, as in encoding/json).
func hasJSONTag(f reflect.StructField) bool {
	_, ok := f.Tag.Lookup("json")
	return ok
}

// fieldByIndexChainAlloc resolves a (possibly embedded) field path on the
// decode side, allocating nil embedded pointers so a promoted field's value
// has somewhere to land. Nil pointers yield an invalid Value.
func fieldByIndexChainAlloc(v reflect.Value, chain []int) reflect.Value {
	for _, i := range chain {
		for v.Kind() == reflect.Pointer {
			if v.IsNil() {
				v.Set(reflect.New(v.Type().Elem()))
			}
			v = v.Elem()
		}
		v = v.Field(i)
	}
	return v
}

// fieldKey resolves a struct field's state key: the json tag name when
// tagged (","-options stripped), else the Go field name. Unexported and
// json:"-" fields never participate.
func fieldKey(f reflect.StructField) (string, bool) {
	if f.PkgPath != "" {
		return "", false
	}
	tag := f.Tag.Get("json")
	if tag == "-" {
		return "", false
	}
	if name, _, _ := strings.Cut(tag, ","); name != "" {
		return name, true
	}
	return f.Name, true
}

func (c ReflectCodec) decodeStruct(dst reflect.Value, src map[string]any, path string) error {
	for _, f := range layoutOf(dst.Type()).fields {
		value, present := src[f.key]
		if !present {
			continue
		}
		fieldPath := f.key
		if path != "" {
			fieldPath = path + "." + f.key
		}
		converted, err := c.convertValue(reflect.ValueOf(value), f.typ, fieldPath)
		if err != nil {
			return err
		}
		if len(f.path) == 1 { // hot path: a plain field, no embedding chain
			dst.Field(f.path[0]).Set(converted)
		} else {
			fieldByIndexChainAlloc(dst, f.path).Set(converted)
		}
	}
	return nil
}

// convertValue adapts a dynamic map value to the target field type. The
// accepted shapes: exact-type values (the in-memory case — a
// []messages.Message channel assigns straight through), JSON-decoded shapes
// (nested map[string]any, []any, float64 numbers), and nil into nilable
// targets.
func (c ReflectCodec) convertValue(src reflect.Value, target reflect.Type, path string) (reflect.Value, error) {
	if !src.IsValid() || (src.Kind() == reflect.Interface && src.IsNil()) {
		// nil only converts into nilable targets (pydantic rejects None on
		// scalar fields); anything else fails loudly.
		if nilable(target) {
			return reflect.Zero(target), nil
		}
		return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert nil into %s", path, target)
	}

	switch {
	case src.Type() == target:
		if c.Shared {
			return src, nil
		}
		return detach(src), nil
	case target.Kind() == reflect.Interface && target.NumMethod() == 0:
		// An empty-interface field keeps whatever the state carries.
		return src, nil
	case target.Kind() == reflect.Interface && src.Type().Implements(target):
		// A concrete value satisfying a non-empty interface field.
		return src, nil
	case target.Kind() == reflect.Pointer:
		elem, err := c.convertValue(src, target.Elem(), path)
		if err != nil {
			return reflect.Value{}, err
		}
		out := reflect.New(target.Elem())
		out.Elem().Set(elem)
		return out, nil
	case src.Kind() == reflect.Interface:
		return c.convertValue(src.Elem(), target, path)
	case src.Kind() == reflect.Map:
		switch {
		case target.Kind() == reflect.Struct:
			if !src.Type().AssignableTo(mapStringAnyType) {
				return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert %s to %s", path, src.Type(), target)
			}
			out := reflect.New(target).Elem()
			dynamic := make(map[string]any, src.Len())
			for _, k := range src.MapKeys() {
				dynamic[k.String()] = src.MapIndex(k).Interface()
			}
			if err := c.decodeStruct(out, dynamic, path); err != nil {
				return reflect.Value{}, err
			}
			return out, nil
		case target.Kind() == reflect.Map && target.Key().Kind() == reflect.String:
			// Typed map fields decode element-wise (a JSON-rehydrated
			// {"scores": {"a": 3}} lands in map[string]int).
			if src.Type().Key().Kind() != reflect.String {
				return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert %s to %s", path, src.Type(), target)
			}
			out := reflect.MakeMapWithSize(target, src.Len())
			for _, k := range src.MapKeys() {
				elem, err := c.convertValue(src.MapIndex(k), target.Elem(), fmt.Sprintf("%s[%s]", path, k))
				if err != nil {
					return reflect.Value{}, err
				}
				out.SetMapIndex(reflect.ValueOf(k.String()).Convert(target.Key()), elem)
			}
			return out, nil
		case target == mapStringAnyType:
			if c.Shared {
				return src, nil
			}
			return detach(src), nil
		}
		return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert map to %s", path, target)
	case src.Kind() == reflect.Slice:
		if target.Kind() != reflect.Slice {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert slice to %s", path, target)
		}
		out := reflect.MakeSlice(target, src.Len(), src.Len())
		for i := range src.Len() {
			elem, err := c.convertValue(src.Index(i), target.Elem(), fmt.Sprintf("%s[%d]", path, i))
			if err != nil {
				return reflect.Value{}, err
			}
			out.Index(i).Set(elem)
		}
		return out, nil
	case src.Kind() == reflect.Float64:
		switch target.Kind() {
		case reflect.Float64, reflect.Float32:
			return src.Convert(target), nil
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
			reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			iv := int64(src.Float())
			if float64(iv) != src.Float() {
				return reflect.Value{}, fmt.Errorf("graph: state key %s: %v is not an integer", path, src.Float())
			}
			return convertInteger(reflect.ValueOf(iv), target, path)
		}
	case src.Kind() == reflect.String && target.Kind() == reflect.String:
		return src.Convert(target), nil
	case src.Kind() == reflect.String && target == timeType:
		// A JSON-rehydrated RFC3339 timestamp (encoding/json parses these
		// for time.Time fields).
		parsed, err := time.Parse(time.RFC3339, src.String())
		if err != nil {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: %q is not an RFC3339 time", path, src.String())
		}
		return reflect.ValueOf(parsed), nil
	case src.Kind() == reflect.Bool && target.Kind() == reflect.Bool:
		return src.Convert(target), nil
	}
	if src.Type().ConvertibleTo(target) && srcCanConvert(src, target) {
		if isIntegerKind(src.Kind()) && isIntegerKind(target.Kind()) {
			// Range-checked integer widening/narrowing: pydantic rejects
			// out-of-range targets instead of wrapping.
			return convertInteger(src, target, path)
		}
		return src.Convert(target), nil
	}
	return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert %s to %s", path, src.Type(), target)
}

// convertInteger converts the integer src into the integer target with an
// overflow check (both signed→unsigned and range narrowing).
func convertInteger(src reflect.Value, target reflect.Type, path string) (reflect.Value, error) {
	if src.Type() == target {
		return src, nil
	}
	var asInt int64
	if src.Type().Bits() == 64 && isUnsignedKind(src.Kind()) {
		u := src.Uint()
		if u > math.MaxInt64 {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: %d overflows %s", path, u, target)
		}
		asInt = int64(u)
	} else if isUnsignedKind(src.Kind()) {
		asInt = int64(src.Uint())
	} else {
		asInt = src.Int()
	}
	// reflect's OverflowInt/OverflowUint check against the target bounds.
	probe := reflect.New(target).Elem()
	if isUnsignedKind(target.Kind()) {
		if asInt < 0 {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: %d overflows %s", path, asInt, target)
		}
		if probe.OverflowUint(uint64(asInt)) {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: %d overflows %s", path, asInt, target)
		}
		return reflect.ValueOf(uint64(asInt)).Convert(target), nil
	}
	if probe.OverflowInt(asInt) {
		return reflect.Value{}, fmt.Errorf("graph: state key %s: %d overflows %s", path, asInt, target)
	}
	return reflect.ValueOf(asInt).Convert(target), nil
}

// isIntegerKind reports whether k is one of Go's integer kinds.
func isIntegerKind(k reflect.Kind) bool {
	switch k {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return true
	}
	return false
}

// isUnsignedKind reports whether k is one of Go's unsigned integer kinds.
func isUnsignedKind(k reflect.Kind) bool {
	switch k {
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return true
	}
	return false
}

// nilable reports whether a nil state value can decode into the target
// (pointers, interfaces, maps, slices, chans, funcs).
func nilable(target reflect.Type) bool {
	switch target.Kind() {
	case reflect.Pointer, reflect.Interface, reflect.Map, reflect.Slice, reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return true
	}
	return false
}

// detach shallow-copies slices and maps crossing the boundary so a typed
// node mutating its decoded state cannot alias channel-owned values (the
// pydantic model-construction copy, one level deep; nested containers still
// alias — documented in DIVERGENCES).
func detach(src reflect.Value) reflect.Value {
	switch src.Kind() {
	case reflect.Slice:
		if src.IsNil() {
			return src
		}
		out := reflect.MakeSlice(src.Type(), src.Len(), src.Len())
		reflect.Copy(out, src)
		return out
	case reflect.Map:
		if src.IsNil() {
			return src
		}
		out := reflect.MakeMapWithSize(src.Type(), src.Len())
		for _, k := range src.MapKeys() {
			out.SetMapIndex(k, src.MapIndex(k))
		}
		return out
	}
	return src
}

var timeType = reflect.TypeOf(time.Time{})

// srcCanConvert guards the ConvertibleTo fallback against the lossy
// string↔number conversions reflect allows.
func srcCanConvert(src reflect.Value, target reflect.Type) bool {
	bothNumeric := func(k reflect.Kind) bool {
		switch k {
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
			reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
			reflect.Float32, reflect.Float64:
			return true
		}
		return false
	}
	if bothNumeric(src.Kind()) && bothNumeric(target.Kind()) {
		return true
	}
	if src.Kind() == target.Kind() {
		return true
	}
	return false
}

func encodeStruct(src reflect.Value) (map[string]any, error) {
	layout := layoutOf(src.Type())
	out := make(map[string]any, len(layout.fields))
	for _, f := range layout.fields {
		field := src.Field(f.path[0]) // hot path
		for _, i := range f.path[1:] {
			for field.Kind() == reflect.Pointer {
				if field.IsNil() {
					field = reflect.Value{}
					break
				}
				field = field.Elem()
			}
			if !field.IsValid() {
				break
			}
			field = field.Field(i)
		}
		if !field.IsValid() {
			continue // nil pointer inside an embedded chain
		}
		out[f.key] = field.Interface()
	}
	return out, nil
}

var mapStringAnyType = reflect.TypeOf(map[string]any{})

// encodePartialUpdate flattens a typed partial update: nil POINTER fields
// are skipped (the field was not written this call); every other declared
// field writes through, non-nil pointers included. This is the encode side
// of TypedUpdate — the Go spelling of Python's partial-dict node return
// (issue #7), where the dict's key set is dynamic per call and the struct's
// pointer-nil-ness carries the same "not written" information statically.
func encodePartialUpdate(v any) (map[string]any, error) {
	if v == nil {
		return map[string]any{}, nil
	}
	rv := reflect.ValueOf(v)
	for rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return map[string]any{}, nil
		}
		rv = rv.Elem()
	}
	if rv.Kind() != reflect.Struct {
		return nil, fmt.Errorf("graph: encodePartialUpdate needs a struct update, got %T", v)
	}
	out := map[string]any{}
	for _, f := range layoutOf(rv.Type()).fields {
		// Non-allocating walk: a nil pointer inside an embedded chain skips
		// the promoted fields instead of materializing them (encode must
		// never mutate the caller's struct).
		field := rv.Field(f.path[0])
		for _, i := range f.path[1:] {
			for field.Kind() == reflect.Pointer {
				if field.IsNil() {
					field = reflect.Value{}
					break
				}
				field = field.Elem()
			}
			if !field.IsValid() {
				break
			}
			field = field.Field(i)
		}
		if !field.IsValid() {
			continue
		}
		if field.Kind() == reflect.Pointer {
			if field.IsNil() {
				continue
			}
			// Write the pointed-to value, not the pointer: channels hold
			// values (a *int in an int channel breaks the next decode).
			out[f.key] = field.Elem().Interface()
			continue
		}
		out[f.key] = field.Interface()
	}
	return out, nil
}
