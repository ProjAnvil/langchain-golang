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
	"reflect"
	"strings"
	"sync"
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

// ReflectCodec is the default Codec: struct states keyed by json tags.
type ReflectCodec struct{}

// DecodeState implements Codec.
func (ReflectCodec) DecodeState(state map[string]any, out any) error {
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
	if err := decodeStruct(target, state, ""); err != nil {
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
	index int          // struct field index
	key   string       // state key
	typ   reflect.Type // field type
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
	fields := make([]layoutField, 0, t.NumField())
	for i := range t.NumField() {
		f := t.Field(i)
		key, ok := fieldKey(f)
		if !ok {
			continue
		}
		fields = append(fields, layoutField{index: i, key: key, typ: f.Type})
	}
	layout := &structLayout{fields: fields}
	actual, _ := layoutCache.LoadOrStore(t, layout)
	return actual.(*structLayout)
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

func decodeStruct(dst reflect.Value, src map[string]any, path string) error {
	for _, f := range layoutOf(dst.Type()).fields {
		value, present := src[f.key]
		if !present {
			continue
		}
		fieldPath := f.key
		if path != "" {
			fieldPath = path + "." + f.key
		}
		converted, err := convertValue(reflect.ValueOf(value), f.typ, fieldPath)
		if err != nil {
			return err
		}
		dst.Field(f.index).Set(converted)
	}
	return nil
}

// convertValue adapts a dynamic map value to the target field type. The
// accepted shapes: exact-type values (the in-memory case — a
// []messages.Message channel assigns straight through), JSON-decoded shapes
// (nested map[string]any, []any, float64 numbers), and nil into nilable
// targets.
func convertValue(src reflect.Value, target reflect.Type, path string) (reflect.Value, error) {
	if !src.IsValid() {
		return reflect.Zero(target), nil
	}
	// A nil source only converts into nilable kinds.
	if src.IsZero() && src.Kind() == reflect.Interface && src.IsNil() {
		return reflect.Zero(target), nil
	}

	switch {
	case src.Type() == target:
		return src, nil
	case target.Kind() == reflect.Interface && target.NumMethod() == 0:
		// An empty-interface field keeps whatever the state carries.
		return src, nil
	case target.Kind() == reflect.Pointer:
		elem, err := convertValue(src, target.Elem(), path)
		if err != nil {
			return reflect.Value{}, err
		}
		out := reflect.New(target.Elem())
		out.Elem().Set(elem)
		return out, nil
	case src.Kind() == reflect.Interface:
		return convertValue(src.Elem(), target, path)
	case src.Kind() == reflect.Map && src.Type().AssignableTo(mapStringAnyType):
		if target.Kind() != reflect.Struct {
			// A dynamic map keeps map[string]any when the field says so.
			if target == mapStringAnyType {
				return src, nil
			}
			return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert map to %s", path, target)
		}
		out := reflect.New(target).Elem()
		dynamic := make(map[string]any, src.Len())
		for _, k := range src.MapKeys() {
			dynamic[k.String()] = src.MapIndex(k).Interface()
		}
		if err := decodeStruct(out, dynamic, path); err != nil {
			return reflect.Value{}, err
		}
		return out, nil
	case src.Kind() == reflect.Slice:
		if target.Kind() != reflect.Slice {
			return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert slice to %s", path, target)
		}
		out := reflect.MakeSlice(target, src.Len(), src.Len())
		for i := range src.Len() {
			elem, err := convertValue(src.Index(i), target.Elem(), fmt.Sprintf("%s[%d]", path, i))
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
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			iv := int64(src.Float())
			if float64(iv) != src.Float() {
				return reflect.Value{}, fmt.Errorf("graph: state key %s: %v is not an integer", path, src.Float())
			}
			return reflect.ValueOf(iv).Convert(target), nil
		}
	case src.Kind() == reflect.String && target.Kind() == reflect.String:
		return src.Convert(target), nil
	case src.Kind() == reflect.Bool && target.Kind() == reflect.Bool:
		return src.Convert(target), nil
	}
	if src.Type().ConvertibleTo(target) && srcCanConvert(src, target) {
		return src.Convert(target), nil
	}
	return reflect.Value{}, fmt.Errorf("graph: state key %s: cannot convert %s to %s", path, src.Type(), target)
}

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
		out[f.key] = src.Field(f.index).Interface()
	}
	return out, nil
}

var mapStringAnyType = reflect.TypeOf(map[string]any{})
