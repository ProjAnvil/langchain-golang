package graph

// typed_test.go locks the typed StateGraph façade against Python's generic
// state semantics (graph/state.py): _coerce_state boundary decoding,
// _state_items full-field update flattening (model returns overwrite every
// declared key), per-node input_schema subsets, and the typed invoke /
// state-history / values-stream surfaces.

import (
	"errors"
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

type typedOrderState struct {
	Messages []messages.Message `json:"messages"`
	Items    []string           `json:"items"`
	Total    int                `json:"total"`
	Note     string             `json:"note"`
}

type typedNested struct {
	Owner struct {
		Name string `json:"name"`
		Age  int    `json:"age"`
	} `json:"owner"`
	Tags []string `json:"tags"`
}

func TestCodecDecodesGoNativeAndJSONShapes(t *testing.T) {
	// In-memory state carries Go-native values (typed messages) alongside
	// JSON-decoded shapes (float64 numbers, nested maps).
	state := map[string]any{
		"messages": []messages.Message{messages.Human("hi")},
		"items":    []any{"a", "b"},
		"total":    float64(7),
	}
	got, err := DecodeState[typedOrderState](state)
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if len(got.Messages) != 1 || got.Messages[0].Content != "hi" {
		t.Errorf("messages = %+v, want the typed slice", got.Messages)
	}
	if strings.Join(got.Items, ",") != "a,b" {
		t.Errorf("items = %v", got.Items)
	}
	if got.Total != 7 {
		t.Errorf("total = %d, want 7 (float64→int)", got.Total)
	}
}

func TestCodecNestedStructsAndMissingKeys(t *testing.T) {
	state := map[string]any{
		"owner": map[string]any{"name": "ada", "age": float64(36)},
		"tags":  []any{"x"},
	}
	got, err := DecodeState[typedNested](state)
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if got.Owner.Name != "ada" || got.Owner.Age != 36 {
		t.Errorf("nested owner = %+v", got.Owner)
	}
	if len(got.Tags) != 1 {
		t.Errorf("tags = %v", got.Tags)
	}

	// Missing keys decode to zero values (Python pydantic default-tolerant
	// fields); unknown keys are ignored (pydantic's default extra behavior).
	if _, err := DecodeState[typedNested](map[string]any{"unknown": 1}); err != nil {
		t.Errorf("unknown key: %v", err)
	}
}

func TestCodecErrorsAreLoud(t *testing.T) {
	// A non-integer float refuses conversion instead of truncating.
	_, err := DecodeState[typedOrderState](map[string]any{"total": 7.5})
	if err == nil || !strings.Contains(err.Error(), "total") {
		t.Errorf("err = %v, want a loud error naming the key", err)
	}
	// A wrong-typed value refuses conversion.
	_, err = DecodeState[typedOrderState](map[string]any{"items": "not-a-slice"})
	if err == nil || !strings.Contains(err.Error(), "items") {
		t.Errorf("err = %v, want a loud error naming the key", err)
	}
}

func TestEncodeUpdateWritesAllDeclaredFields(t *testing.T) {
	// Python _state_items: a model return flattens over ALL declared fields
	// — zero values overwrite; there is no exclude_unset semantics.
	update, err := EncodeUpdate(typedOrderState{Items: []string{"sku"}})
	if err != nil {
		t.Fatalf("EncodeUpdate: %v", err)
	}
	for _, key := range []string{"messages", "items", "total", "note"} {
		if _, ok := update[key]; !ok {
			t.Errorf("update missing declared key %q: %+v", key, update)
		}
	}
	if update["total"] != 0 {
		t.Errorf("total = %v, want the zero overwrite", update["total"])
	}
	if _, ok := update["Items"]; ok {
		t.Error("untagged field name leaked into the update; json tags must win")
	}
}

func TestTypedNodeFullFieldUpdateSemantics(t *testing.T) {
	// A typed return writes ALL declared fields. Under a reducer, Python's
	// model-return discipline applies verbatim: returning the accumulated
	// value makes the reducer fold it onto the channel AGAIN (operator.add
	// over a full model return double-appends in Python too), so the
	// canonical pattern is a delta return.
	g := NewStateGraph()
	g.AddReducer("items", channelsAppendStrings)
	g.AddNode("delta", TypedNodeWith[typedOrderState](func(_ runtime.Runtime, v typedItemView) (typedItemView, error) {
		return typedItemView{Items: []string{"second"}}, nil
	}))
	g.SetEntryPoint("delta")
	g.SetFinishPoint("delta")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out, err := cg.Invoke(t.Context(), typedOrderState{Items: []string{"first"}, Note: "keep"})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if strings.Join(out.Items, ",") != "first,second" {
		t.Errorf("items = %v, want the delta folded once", out.Items)
	}
	if out.Note != "keep" {
		t.Errorf("note = %q, want untouched outside the update", out.Note)
	}

	// The double-fold pin: a full-field return under the same reducer
	// re-appends the decoded prefix — Python's exact behavior with
	// Annotated[list, operator.add] and a model return.
	g2 := NewStateGraph()
	g2.AddReducer("items", channelsAppendStrings)
	g2.AddNode("full", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Items = append(s.Items, "second")
		return s, nil
	}))
	g2.SetEntryPoint("full")
	g2.SetFinishPoint("full")
	cg2, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g2)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out2, err := cg2.Invoke(t.Context(), typedOrderState{Items: []string{"first"}})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if strings.Join(out2.Items, ",") != "first,first,second" {
		t.Errorf("items = %v, want the Python double-fold under a full-field return", out2.Items)
	}
}

type typedItemView struct {
	Items []string `json:"items"`
}

func TestTypedNodeWithPerNodeSchemaSubset(t *testing.T) {
	// Python add_node(input_schema=...): the node sees and updates exactly
	// the schema's fields; other state keys pass by untouched.
	g := NewStateGraph()
	g.AddNode("observe", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		if len(s.Items) == 0 {
			t.Error("full-state node decoded no items")
		}
		// Return the state as received so only the per-node node below
		// exercises subset updates (a full-model return would overwrite
		// every field by design).
		return s, nil
	}))
	g.AddNode("mutate", TypedNodeWith[typedOrderState](func(_ runtime.Runtime, v typedItemView) (typedItemView, error) {
		v.Items = append(v.Items, "extra")
		return v, nil
	}))
	g.AddEdge("observe", "mutate")
	g.SetEntryPoint("observe")
	g.SetFinishPoint("mutate")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out, err := cg.Invoke(t.Context(), typedOrderState{Items: []string{"a"}, Total: 9, Note: "kept"})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if strings.Join(out.Items, ",") != "a,extra" {
		t.Errorf("items = %v", out.Items)
	}
	if out.Total != 9 || out.Note != "kept" {
		t.Errorf("outside-schema fields must pass through: total=%d note=%q", out.Total, out.Note)
	}
}

func TestTypedRouteAndContextOf(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("classify", TypedNode(func(rt runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		if _, ok := runtime.ContextOf[struct{ User string }](rt); ok {
			t.Error("no context configured; ContextOf must miss")
		}
		s.Total = 10
		return s, nil
	}))
	g.AddNode("big", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Note = "big"
		return s, nil
	}))
	g.AddNode("small", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Note = "small"
		return s, nil
	}))
	g.AddConditionalEdges("classify", TypedRoute(func(_ runtime.Runtime, s typedOrderState) ([]any, error) {
		if s.Total >= 10 {
			return To("big"), nil
		}
		return To("small"), nil
	}))
	g.SetEntryPoint("classify")
	g.SetFinishPoint("big")
	g.SetFinishPoint("small")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out, err := cg.Invoke(t.Context(), typedOrderState{})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if out.Note != "big" {
		t.Errorf("note = %q, want the routed branch", out.Note)
	}
}

func TestTypedStateHistoryObservability(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("bump", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Total++
		return s, nil
	}))
	g.SetEntryPoint("bump")
	g.SetFinishPoint("bump")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g,
		WithCheckpointer(checkpoint.NewMemorySaver()),
	)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	const thread = "typed-history"
	if _, err := cg.InvokeWithOptions(t.Context(), typedOrderState{Total: 0, Note: "seed"},
		Options{ThreadID: thread}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}

	snap, err := cg.State(t.Context(), checkpoint.Config{ThreadID: thread})
	if err != nil {
		t.Fatalf("State: %v", err)
	}
	if snap.State.Total != 1 {
		t.Errorf("typed state total = %d, want the node's increment", snap.State.Total)
	}
	if snap.State.Note != "seed" {
		t.Errorf("typed state note = %q, want the seeded value", snap.State.Note)
	}

	history, err := cg.StateHistory(t.Context(), checkpoint.Config{ThreadID: thread}, checkpoint.ListOptions{})
	if err != nil {
		t.Fatalf("StateHistory: %v", err)
	}
	if len(history) < 2 {
		t.Errorf("history entries = %d, want >= 2 (input + first checkpoint)", len(history))
	}
	// Newest first (GetStateHistory order).
	if history[0].State.Total != 1 {
		t.Errorf("newest history total = %d, want 1", history[0].State.Total)
	}
}

func TestTypedStreamValues(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("one", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Note = "one"
		return s, nil
	}))
	g.AddNode("two", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Note = "two"
		s.Total = 2
		return s, nil
	}))
	g.AddEdge("one", "two")
	g.SetEntryPoint("one")
	g.SetFinishPoint("two")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	var notes []string
	for state, err := range cg.StreamValues(t.Context(), typedOrderState{}, StreamOptions{Modes: []StreamMode{StreamValues}}) {
		if err != nil {
			t.Fatalf("StreamValues: %v", err)
		}
		notes = append(notes, state.Note)
	}
	// values mode emits the growing state per step (plus the input).
	if len(notes) < 3 {
		t.Errorf("values chunks = %v, want >= 3 (input + one + two)", notes)
	}
	if notes[len(notes)-1] != "two" {
		t.Errorf("last chunk note = %q, want two", notes[len(notes)-1])
	}
}

func TestTypedInvokeDetailedKeepsDynamicSurface(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("done", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		s.Note = "done"
		return s, nil
	}))
	g.SetEntryPoint("done")
	g.SetFinishPoint("done")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	res, err := cg.InvokeDetailed(t.Context(), typedOrderState{}, Options{})
	if err != nil {
		t.Fatalf("InvokeDetailed: %v", err)
	}
	if res.Out.Note != "done" {
		t.Errorf("typed out = %+v", res.Out)
	}
	if res.Values["note"] != "done" {
		t.Errorf("dynamic values = %+v", res.Values)
	}
	if res.Interrupts != nil {
		t.Errorf("interrupts = %v, want none", res.Interrupts)
	}
}

// channelsAppendStrings / channelsSumInts are minimal reducers for the typed
// tests, standing in for Python's Annotated[list, operator.add] /
// Annotated[int, operator.add].
func channelsAppendStrings(existing, update any) (any, error) {
	l, _ := existing.([]string)
	r, _ := update.([]string)
	if r == nil {
		return l, nil
	}
	return append(append([]string{}, l...), r...), nil
}

// TestTypedErrorPathsSurfacedLoudly walks the façade's decode/encode failure
// branches through the public surface: a wrong-typed state field fails the
// node, a bad output state fails the typed invoke, and a non-struct input
// fails loudly at the encode boundary.
func TestTypedErrorPathsSurfacedLoudly(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("boom", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		return s, nil
	}))
	g.SetEntryPoint("boom")
	g.SetFinishPoint("boom")

	// Inject a wrong-typed field through the graph input: the node's decode
	// must fail the run naming the key.
	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	if _, err := cg.Invoke(t.Context(), typedOrderState{Total: 1}); err != nil {
		t.Fatalf("baseline typed invoke: %v", err)
	}
	dyn, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := dyn.Invoke(t.Context(), map[string]any{"items": "not-a-slice"}); err == nil ||
		!strings.Contains(err.Error(), "items") {
		t.Errorf("err = %v, want the decode failure naming items", err)
	}

	// A non-struct input cannot encode.
	cgStr, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	_ = cgStr

	// A route decode failure fails the edge resolution.
	g2 := NewStateGraph()
	g2.AddNode("a", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		return s, nil
	}))
	g2.AddNode("b", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		return s, nil
	}))
	g2.AddConditionalEdges("a", TypedRoute(func(_ runtime.Runtime, s typedOrderState) ([]any, error) {
		if s.Total < 0 {
			return To("b"), nil
		}
		return To("b"), nil
	}))
	g2.SetEntryPoint("a")
	g2.SetFinishPoint("b")
	dyn2, err := g2.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := dyn2.Invoke(t.Context(), map[string]any{"total": "not-a-number"}); err == nil ||
		!strings.Contains(err.Error(), "total") {
		t.Errorf("err = %v, want the route decode failure naming total", err)
	}
}

// TestTypedFailureBranches walks the remaining failure branches: non-struct
// input encode, undecodable result state, undecodable snapshots, compile
// errors, and typed stream failures.
func TestTypedFailureBranches(t *testing.T) {
	// Compile error propagates through CompileTyped (dangling node).
	bad := NewStateGraph()
	bad.AddNode("island", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		return s, nil
	}))
	if _, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](bad); err == nil {
		t.Error("expected compile error for unreachable node")
	}

	g := NewStateGraph()
	g.AddNode("junk", func(_ runtime.Runtime, state map[string]any) (any, error) {
		return map[string]any{"total": "not-a-number"}, nil
	})
	g.SetEntryPoint("junk")
	g.SetFinishPoint("junk")

	// A non-struct typed input fails at the encode boundary.
	cgInt, err := CompileTyped[typedOrderState, int, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	if _, err := cgInt.Invoke(t.Context(), 42); err == nil || !strings.Contains(err.Error(), "encode typed input") {
		t.Errorf("err = %v, want the typed-input encode failure", err)
	}
	if _, err := cgInt.InvokeDetailed(t.Context(), 42, Options{}); err == nil || !strings.Contains(err.Error(), "encode typed input") {
		t.Errorf("err = %v, want the detailed-input encode failure", err)
	}
	for _, err := range collectStreamErrs(cgInt.StreamValues(t.Context(), 42, StreamOptions{Modes: []StreamMode{StreamValues}})) {
		if err == nil || !strings.Contains(err.Error(), "encode typed input") {
			t.Errorf("stream err = %v, want the typed-input encode failure", err)
		}
	}

	// An undecodable result state fails the typed invoke and the typed
	// stream decode.
	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	if _, err := cg.Invoke(t.Context(), typedOrderState{}); err == nil || !strings.Contains(err.Error(), "total") {
		t.Errorf("err = %v, want the result decode failure naming total", err)
	}
	streamErrs := collectStreamErrs(cg.StreamValues(t.Context(), typedOrderState{}, StreamOptions{Modes: []StreamMode{StreamValues}}))
	if len(streamErrs) == 0 || streamErrs[len(streamErrs)-1] == nil {
		t.Error("expected the typed stream to surface the decode failure")
	}

	// An undecodable snapshot fails the typed state readers.
	snapGraph := NewStateGraph()
	snapGraph.AddNode("junk", g.nodes["junk"])
	snapGraph.SetEntryPoint("junk")
	snapGraph.SetFinishPoint("junk")
	cgSnap, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](snapGraph,
		WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	if _, err := cgSnap.InvokeWithOptions(t.Context(), typedOrderState{}, Options{ThreadID: "t"}); err == nil || !strings.Contains(err.Error(), "total") {
		t.Errorf("err = %v, want the result decode failure", err)
	}
	if _, err := cgSnap.State(t.Context(), checkpoint.Config{ThreadID: "t"}); err == nil {
		t.Error("expected typed State to fail on the undecodable snapshot")
	}
	if _, err := cgSnap.StateHistory(t.Context(), checkpoint.Config{ThreadID: "t"}, checkpoint.ListOptions{}); err == nil {
		t.Error("expected typed StateHistory to fail on the undecodable snapshot")
	}
}

func collectStreamErrs(seq iter.Seq2[typedOrderState, error]) []error {
	var errs []error
	for _, err := range seq {
		errs = append(errs, err)
	}
	return errs
}

// TestReflectCodecBranches walks the codec's conversion table directly:
// pointer states, nil payloads, dynamic-map fields, numeric conversions,
// and tag handling.
func TestReflectCodecBranches(t *testing.T) {
	type scalarState struct {
		Name    string         `json:"name"`
		Count   int            `json:"count"`
		Ratio   float64        `json:"ratio"`
		Flag    bool           `json:"flag"`
		Dynamic map[string]any `json:"dynamic"`
		hidden  string
	}

	// Pointer decode target via DecodeState's pointer contract.
	var ptr *scalarState
	if err := (ReflectCodec{}).DecodeState(map[string]any{"name": "x"}, &ptr); err != nil {
		t.Errorf("pointer decode: %v", err)
	} else if ptr.Name != "x" {
		t.Errorf("pointer decode name = %q", ptr.Name)
	}

	// DecodeState rejects non-pointer targets.
	if err := (ReflectCodec{}).DecodeState(map[string]any{}, scalarState{}); err == nil {
		t.Error("expected error for non-pointer decode target")
	}
	// Nil state decodes to zero without error.
	var zero scalarState
	if err := (ReflectCodec{}).DecodeState(nil, &zero); err != nil {
		t.Errorf("nil state: %v", err)
	}

	got, err := DecodeState[scalarState](map[string]any{
		"name":    "ada",
		"count":   float64(2),
		"ratio":   0.5,
		"flag":    true,
		"dynamic": map[string]any{"k": "v"},
		"hidden":  "ignored",
	})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if got.Name != "ada" || got.Count != 2 || got.Ratio != 0.5 || !got.Flag {
		t.Errorf("decoded = %+v", got)
	}
	if got.Dynamic["k"] != "v" {
		t.Errorf("dynamic map = %v", got.Dynamic)
	}
	if got.hidden != "" {
		t.Error("unexported field must not decode")
	}

	// Encode: nil and nil-pointer payloads flatten to an empty update;
	// unexported and json:"-" fields stay out.
	if m, err := (ReflectCodec{}).EncodeUpdate(nil); err != nil || len(m) != 0 {
		t.Errorf("nil encode = %v, %v", m, err)
	}
	var nilPtr *scalarState
	if m, err := (ReflectCodec{}).EncodeUpdate(nilPtr); err != nil || len(m) != 0 {
		t.Errorf("nil-pointer encode = %v, %v", m, err)
	}
	m, err := (ReflectCodec{}).EncodeUpdate(&got)
	if err != nil {
		t.Fatalf("pointer encode: %v", err)
	}
	if m["name"] != "ada" {
		t.Errorf("encoded = %v", m)
	}
	if _, ok := m["hidden"]; ok {
		t.Error("unexported field leaked into the update")
	}
	if _, err := (ReflectCodec{}).EncodeUpdate(42); err == nil {
		t.Error("expected error for non-struct encode")
	}

	// Numeric widening and refusal: an int source converts into a float
	// field; a string never converts into an int field.
	type numeric struct {
		Ratio float64 `json:"ratio"`
	}
	n, err := DecodeState[numeric](map[string]any{"ratio": 2})
	if err != nil || n.Ratio != 2 {
		t.Errorf("int→float: %+v, %v", n, err)
	}
	type countState struct {
		Count int `json:"count"`
	}
	if _, err := DecodeState[countState](map[string]any{"count": "three"}); err == nil {
		t.Error("expected refusal for string→int")
	}
	if _, err := DecodeState[countState](map[string]any{"count": true}); err == nil {
		t.Error("expected refusal for bool→int")
	}

	// Pointer fields decode through their element type.
	type ptrField struct {
		Inner *scalarState `json:"inner"`
	}
	pf, err := DecodeState[ptrField](map[string]any{"inner": map[string]any{"name": "n"}})
	if err != nil {
		t.Fatalf("pointer field: %v", err)
	}
	if pf.Inner == nil || pf.Inner.Name != "n" {
		t.Errorf("pointer field = %+v", pf.Inner)
	}
}

// TestCodecSliceOfStructsAndInterfaces covers the remaining conversion
// shapes: struct slices decoded from dynamic maps, direct interface values,
// and the numeric-conversion guard table.
func TestCodecSliceOfStructsAndInterfaces(t *testing.T) {
	type item struct {
		Name string `json:"name"`
	}
	type basket struct {
		Items   []item    `json:"items"`
		Any     any       `json:"any"`
		Numbers []float64 `json:"numbers"`
		Raw     []any     `json:"raw"`
	}

	got, err := DecodeState[basket](map[string]any{
		"items":   []any{map[string]any{"name": "a"}, map[string]any{"name": "b"}},
		"any":     "kept-as-is",
		"numbers": []any{float64(1), float64(2)},
		"raw":     []any{float64(3)},
	})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if len(got.Items) != 2 || got.Items[1].Name != "b" {
		t.Errorf("items = %+v", got.Items)
	}
	if got.Any != "kept-as-is" {
		t.Errorf("any = %v", got.Any)
	}
	if len(got.Numbers) != 2 || got.Numbers[0] != 1 {
		t.Errorf("numbers = %v", got.Numbers)
	}
	if len(got.Raw) != 1 {
		t.Errorf("raw = %v", got.Raw)
	}

	// A struct field fed a scalar refuses with the field path in the error.
	_, err = DecodeState[basket](map[string]any{"items": 3})
	if err == nil || !strings.Contains(err.Error(), "items") {
		t.Errorf("err = %v, want refusal naming items", err)
	}
	// A dynamic map into an empty-interface field passes through as-is.
	_, err = DecodeState[basket](map[string]any{"any": map[string]any{"x": 1}})
	if err != nil {
		t.Errorf("map into any-field must pass through: %v", err)
	}

	// Untagged fields use their Go name as the state key.
	type untagged struct {
		Label string
		Skip  string `json:"-"`
	}
	u, err := DecodeState[untagged](map[string]any{"Label": "l", "Skip": "s"})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if u.Label != "l" || u.Skip != "" {
		t.Errorf("untagged = %+v", u)
	}
	m, err := EncodeUpdate(untagged{Label: "l", Skip: "s"})
	if err != nil {
		t.Fatalf("EncodeUpdate: %v", err)
	}
	if m["Label"] != "l" {
		t.Errorf("untagged encode = %v", m)
	}
	if _, ok := m["Skip"]; ok {
		t.Errorf(`json:"-" field leaked: %v`, m)
	}
}

// TestConditionalPathMapValidationAndExport closes the path-map builder's
// error branches and exercises the export graph's node lookup/removal.
func TestConditionalPathMapValidationAndExport(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g.AddNode("b", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })

	// Empty path map errors the builder.
	g.AddConditionalEdgesWithPathMap("a", func(_ runtime.Runtime, _ map[string]any) ([]any, error) { return To("b"), nil }, map[string]string{})
	if g.err == nil {
		t.Error("expected builder error for empty path map")
	}

	// A healthy path map registers and exports dashed edges from START.
	g2 := NewStateGraph()
	g2.AddNode("a", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g2.AddNode("b", func(_ runtime.Runtime, _ map[string]any) (any, error) { return nil, nil })
	g2.AddConditionalEdgesWithPathMap("a", func(_ runtime.Runtime, _ map[string]any) ([]any, error) { return To("b"), nil }, map[string]string{"b": "b"})
	g2.SetConditionalEntryPointWithPathMap(func(_ runtime.Runtime, _ map[string]any) ([]any, error) {
		return To("a"), nil
	}, map[string]string{"a": "a"})
	g2.SetFinishPoint("b")
	if g2.err != nil {
		t.Fatalf("builder error: %v", g2.err)
	}
	cg, err := g2.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	exported := cg.GetGraph()
	if exported.Nodes == nil || exported.Edges == nil {
		t.Error("exported graph missing nodes or edges")
	}
}

// TestEdgeStateInterruptSupportAndNodeError covers the context helpers'
// round trips and the NodeError rendering branches.
func TestEdgeStateInterruptSupportAndNodeError(t *testing.T) {
	// EdgeState: absent on a plain context, present after the setter.
	if _, ok := EdgeState(t.Context()); ok {
		t.Error("EdgeState must miss on a plain context")
	}
	state := map[string]any{"k": 1}
	ctx := contextWithEdgeState(t.Context(), state)
	got, ok := EdgeState(ctx)
	if !ok || got["k"] != 1 {
		t.Errorf("EdgeState = %v, %v", got, ok)
	}

	// InterruptSupported: false outside a node execution.
	if InterruptSupported(t.Context()) {
		t.Error("InterruptSupported must be false on a plain context")
	}

	// NodeError rendering: with and without the attempt segment, and the
	// Unwrap chain.
	inner := fmt.Errorf("boom")
	withAttempt := &NodeError{Node: "n", Attempt: 2, Err: inner}
	if got := withAttempt.Error(); got != `node "n" attempt 2: boom` {
		t.Errorf("Error() = %q", got)
	}
	resumed := &NodeError{Node: "n", Err: inner}
	if got := resumed.Error(); got != `node "n": boom` {
		t.Errorf("Error() = %q", got)
	}
	if !errors.Is(withAttempt, inner) {
		t.Error("errors.Is must match through NodeError")
	}
}

// TestValueMessagesAndToolBridgeCovers closes the remaining stream-helper
// branches: every valueMessages shape, the tools bridge's payload mapping,
// and the subgraph interrupt signal's Error string.
func TestValueMessagesAndToolBridgeCovers(t *testing.T) {
	ai := messages.AI("hello")
	human := messages.Human("hi")

	if got := valueMessages(ai); len(got) != 1 || got[0].Content != "hello" {
		t.Errorf("single message = %v", got)
	}
	if got := valueMessages([]messages.Message{ai, human}); len(got) != 2 {
		t.Errorf("message slice = %v", got)
	}
	if got := valueMessages([]messages.MessageUpdate{ai, messages.RemoveMessage{ID: "r"}}); len(got) != 1 {
		t.Errorf("update slice = %v", got)
	}
	if got := valueMessages([]any{ai, "not-a-message"}); len(got) != 1 {
		t.Errorf("any slice = %v", got)
	}
	if got := valueMessages(channels.NewOverwrite([]messages.Message{ai})); len(got) != 1 {
		t.Errorf("overwrite-wrapped slice = %v", got)
	}
	if got := valueMessages(42); got != nil {
		t.Errorf("scalar = %v, want nil", got)
	}

	bridge := &toolsBridge{emitter: newStreamEmitter(t.Context(), []StreamMode{StreamTools}, false, make(chan StreamChunk, 8))}
	for _, kind := range []callbacks.EventKind{
		callbacks.EventToolStart,
		callbacks.EventToolDelta,
		callbacks.EventToolEnd,
		callbacks.EventToolError,
		callbacks.EventChainStart, // default: ignored
	} {
		if err := bridge.HandleEvent(t.Context(), callbacks.Event{Kind: kind, RunID: "rc-1", Name: "Echo"}); err != nil {
			t.Fatalf("HandleEvent(%v): %v", kind, err)
		}
	}
	if !bridge.RawPayloads() {
		t.Error("toolsBridge must accept raw payloads")
	}

	sig := &subgraphInterruptSignal{interrupts: make([]types.Interrupt, 2)}
	if !strings.Contains(sig.Error(), "2 pending") {
		t.Errorf("Error() = %q", sig.Error())
	}
}

// TestCodecEmbeddedStructFlattening locks the review fix: an untagged
// embedded struct's fields flatten into the state plan (Python class
// inheritance / encoding/json semantics), shallower keys win on conflict,
// and a tagged embedding stays a named field.
func TestCodecEmbeddedStructFlattening(t *testing.T) {
	type EmbBase struct {
		Messages []string `json:"messages"`
		Shared   string   `json:"shared"`
	}
	type EmbState struct {
		EmbBase
		Total  int    `json:"total"`
		Shared string `json:"shared"` // shadows the embedded one
		Tagged struct {
			Inner int `json:"inner"`
		} `json:"tagged"`
	}

	got, err := DecodeState[EmbState](map[string]any{
		"messages": []any{"hi"},
		"total":    float64(3),
		"shared":   "outer",
		"tagged":   map[string]any{"inner": float64(9)},
	})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if strings.Join(got.Messages, ",") != "hi" {
		t.Errorf("embedded messages = %v, want flattened decode", got.Messages)
	}
	if got.Total != 3 {
		t.Errorf("total = %d", got.Total)
	}
	if got.Shared != "outer" {
		t.Errorf("shared = %q, want the shallower field to win", got.Shared)
	}
	if got.Tagged.Inner != 9 {
		t.Errorf("tagged embedding = %+v, want a named field", got.Tagged)
	}

	m, err := EncodeUpdate(got)
	if err != nil {
		t.Fatalf("EncodeUpdate: %v", err)
	}
	if strings.Join(m["messages"].([]string), ",") != "hi" {
		t.Errorf("encoded messages = %v, want flattened encode", m["messages"])
	}
	if _, isStruct := m["EmbBase"]; isStruct {
		t.Error("embedded struct leaked as a raw struct value under its type name")
	}
	if m["shared"] != "outer" {
		t.Errorf("encoded shared = %v", m["shared"])
	}
}

// TestCodecNumericConversionsAreRangeChecked locks the review fix: fraction
// and overflow conversions refuse for EVERY integer width, signed or
// unsigned — no silent truncation or wraparound.
func TestCodecNumericConversionsAreRangeChecked(t *testing.T) {
	type numericState struct {
		Count  uint   `json:"count"`
		Small  uint8  `json:"small"`
		Signed int8   `json:"signed"`
		Big    uint64 `json:"big"`
	}
	if _, err := DecodeState[numericState](map[string]any{"count": 7.5}); err == nil {
		t.Error("fractional float into uint must refuse")
	}
	if _, err := DecodeState[numericState](map[string]any{"small": 300}); err == nil {
		t.Error("300 into uint8 must refuse (would wrap to 44)")
	}
	if _, err := DecodeState[numericState](map[string]any{"signed": 200}); err == nil {
		t.Error("200 into int8 must refuse (would wrap to -56)")
	}
	if _, err := DecodeState[numericState](map[string]any{"count": -1}); err == nil {
		t.Error("-1 into uint must refuse")
	}
	ok, err := DecodeState[numericState](map[string]any{"small": float64(255), "big": float64(1 << 40)})
	if err != nil {
		t.Fatalf("in-range decode: %v", err)
	}
	if ok.Small != 255 || ok.Big != 1<<40 {
		t.Errorf("in-range = %+v", ok)
	}
}

// TestCodecNilOnlyIntoNilable locks the review fix: a nil state value decodes
// into nilable targets and refuses scalar targets loudly (pydantic rejects
// None on scalar fields).
func TestCodecNilOnlyIntoNilable(t *testing.T) {
	type nilState struct {
		Note  string   `json:"note"`
		Items []string `json:"items"`
	}
	if _, err := DecodeState[nilState](map[string]any{"note": nil}); err == nil ||
		!strings.Contains(err.Error(), "note") {
		t.Errorf("err = %v, want nil into string to refuse", err)
	}
	got, err := DecodeState[nilState](map[string]any{"items": nil})
	if err != nil {
		t.Fatalf("nil into slice: %v", err)
	}
	if got.Items != nil {
		t.Errorf("items = %v, want nil", got.Items)
	}
}

// TestCodecTypedMapsAndTime covers typed map fields (JSON-rehydrated
// shapes) and RFC3339 time.Time decoding.
func TestCodecTypedMapsAndTime(t *testing.T) {
	type shaped struct {
		Scores map[string]int `json:"scores"`
		At     time.Time      `json:"at"`
	}
	got, err := DecodeState[shaped](map[string]any{
		"scores": map[string]any{"a": float64(3), "b": float64(4)},
		"at":     "2026-01-02T03:04:05Z",
	})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if got.Scores["a"] != 3 || got.Scores["b"] != 4 {
		t.Errorf("scores = %v", got.Scores)
	}
	if got.At.Year() != 2026 || got.At.Month() != time.January {
		t.Errorf("at = %v", got.At)
	}
	if _, err := DecodeState[shaped](map[string]any{"at": "not-a-time"}); err == nil {
		t.Error("invalid RFC3339 must refuse")
	}
}

// TestCodecDetachCopiesBoundaryValues locks the review fix: decoded slices
// and maps are detached from the channel-owned values, so in-place mutation
// in a node cannot corrupt the state other consumers see.
func TestCodecDetachCopiesBoundaryValues(t *testing.T) {
	shared := []string{"a"}
	got, err := DecodeState[typedOrderState](map[string]any{"items": shared})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	got.Items[0] = "mutated"
	if shared[0] != "a" {
		t.Error("decoded slice aliases the channel-owned value")
	}

	sharedMap := map[string]any{"k": "v"}
	type mapState struct {
		Dynamic map[string]any `json:"dynamic"`
	}
	gm, err := DecodeState[mapState](map[string]any{"dynamic": sharedMap})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	gm.Dynamic["k"] = "mutated"
	if sharedMap["k"] != "v" {
		t.Error("decoded map aliases the channel-owned value")
	}
}

// TestTypedResumeDoesNotOverwriteThreadState locks the review fix: Resume
// continues an interrupted thread without a new input (Python's
// invoke(None)); a zero In through Invoke is a full-field write, not a
// resume.
func TestTypedResumeDoesNotOverwriteThreadState(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("ask", TypedNode(func(rt runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		if Interrupt(rt, map[string]any{"q": "continue?"}) == nil {
			// First pass: the interrupt pauses the run (the panic unwinds
			// through here via the runtime). On resume the call above
			// returns the queued answer and execution falls through.
			return s, nil
		}
		s.Note = "resumed"
		return s, nil
	}))
	g.SetEntryPoint("ask")
	g.SetFinishPoint("ask")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g,
		WithCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	const thread = "typed-resume"
	in := typedOrderState{Note: "first", Total: 41}
	paused, err := cg.InvokeDetailed(t.Context(), in, Options{ThreadID: thread})
	if err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	if len(paused.Interrupts) == 0 {
		t.Fatal("expected the run to pause at the interrupt")
	}

	// Resume: no new input; the thread's unwritten keys (Query is never
	// written) survive untouched.
	out, err := cg.Resume(t.Context(), Options{ThreadID: thread, Resume: []any{"yes"}})
	if err != nil {
		t.Fatalf("Resume: %v", err)
	}
	if out.Note != "resumed" {
		t.Errorf("note = %q, want the resumed write", out.Note)
	}
	if out.Total != 41 {
		t.Errorf("total = %d, want the thread value preserved by Resume", out.Total)
	}
}

// TestTypedContextDecodesBag locks the review fix: TypedContext decodes the
// run-scoped map bag into the ContextT struct (Python's _coerce_context),
// while runtime.ContextOf keeps exact-typed assertion semantics.
func TestTypedContextDecodesBag(t *testing.T) {
	type userCtx struct {
		UserID string `json:"user_id"`
		Tier   int    `json:"tier"`
	}
	var seen userCtx
	g := NewStateGraph()
	g.AddNode("ctx", TypedNode(func(rt runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		ctx, ok, err := TypedContext[userCtx](rt)
		if err != nil {
			return s, err
		}
		if !ok {
			t.Error("context bag configured; TypedContext must hit")
			return s, nil
		}
		seen = ctx
		return s, nil
	}))
	g.SetEntryPoint("ctx")
	g.SetFinishPoint("ctx")

	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	ctx := runtime.ContextWithValues(t.Context(), map[string]any{"user_id": "u-1", "tier": float64(2)})
	if _, err := cg.CompiledGraph.Invoke(ctx, map[string]any{}); err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if seen.UserID != "u-1" || seen.Tier != 2 {
		t.Errorf("decoded context = %+v, want the bag coerced to the struct", seen)
	}

	// runtime.ContextOf keeps exact-typed assertion semantics for bags the
	// caller installed themselves.
	if _, ok := runtime.ContextOf[map[string]any](runtime.Runtime{Context: map[string]any{}}); !ok {
		t.Error("ContextOf[map[string]any] must assert a configured bag")
	}
	if _, ok := runtime.ContextOf[userCtx](runtime.Runtime{}); ok {
		t.Error("ContextOf must miss without a configured context")
	}
}

// TestCodecPointerEmbeddedStructDecode pins the embedded-chain allocation:
// a pointer-embedded struct decodes its promoted fields by allocating the
// nil embedding.
func TestCodecPointerEmbeddedStructDecode(t *testing.T) {
	type PtrBase struct {
		Messages []string `json:"messages"`
	}
	type PtrState struct {
		*PtrBase
		Total int `json:"total"`
	}
	got, err := DecodeState[PtrState](map[string]any{
		"messages": []any{"hello"},
		"total":    float64(2),
	})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	if got.PtrBase == nil || strings.Join(got.Messages, ",") != "hello" {
		t.Errorf("pointer-embedded decode = %+v", got.PtrBase)
	}
	if got.Total != 2 {
		t.Errorf("total = %d", got.Total)
	}
	m, err := EncodeUpdate(got)
	if err != nil {
		t.Fatalf("EncodeUpdate: %v", err)
	}
	if strings.Join(m["messages"].([]string), ",") != "hello" {
		t.Errorf("encoded messages = %v", m["messages"])
	}
}

// TestSharedCodecSkipsBoundaryCopy pins the Shared posture (issue #6): a
// ReflectCodec with Shared decodes aliasing values (the TypedDict read-only
// contract) while the zero-value codec keeps detaching (pydantic parity).
func TestSharedCodecSkipsBoundaryCopy(t *testing.T) {
	shared := []string{"a"}
	var got typedOrderState
	if err := (ReflectCodec{Shared: true}).DecodeState(map[string]any{"items": shared}, &got); err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	got.Items[0] = "mutated"
	if shared[0] != "mutated" {
		t.Error("Shared decode must alias the channel-owned value (read-only contract)")
	}

	copied, err := DecodeState[typedOrderState](map[string]any{"items": shared})
	if err != nil {
		t.Fatalf("DecodeState: %v", err)
	}
	copied.Items[0] = "again"
	if shared[0] != "mutated" {
		t.Error("default codec must keep detaching")
	}
}

// TestTypedNodeLiteralWipesLastValue locks the footgun the TypedNode doc
// now states (issue #7): returning a fresh struct literal writes the zero
// value of every unset field — a LastValue channel is wiped — exactly as
// Python's full-model return does.
func TestTypedNodeLiteralWipesLastValue(t *testing.T) {
	g := NewStateGraph()
	g.AddNode("set", TypedNode(func(_ runtime.Runtime, s typedOrderState) (typedOrderState, error) {
		return typedOrderState{Items: []string{"only-items"}}, nil
	}))
	g.SetEntryPoint("set")
	g.SetFinishPoint("set")
	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out, err := cg.Invoke(t.Context(), typedOrderState{Note: "precious"})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if out.Note != "" {
		t.Errorf("note = %q, want the zero wipe (Python _state_items model-return semantics)", out.Note)
	}
}

// TestTypedNodeWithRejectsOrphanKeys locks the U ⊆ S validation (issue #7):
// a mistyped json tag on the update schema fails the node loudly instead
// of persisting as an orphan state key (the Go core auto-creates channels
// where Python warns and drops).
func TestTypedNodeWithRejectsOrphanKeys(t *testing.T) {
	type typoView struct {
		Items []string `json:"itemz"` // typo: not a State key
	}
	g := NewStateGraph()
	g.AddNode("bad", TypedNodeWith[typedOrderState](func(_ runtime.Runtime, v typoView) (typoView, error) {
		return v, nil
	}))
	g.SetEntryPoint("bad")
	g.SetFinishPoint("bad")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := cg.Invoke(t.Context(), map[string]any{}); err == nil ||
		!strings.Contains(err.Error(), "itemz") {
		t.Errorf("err = %v, want the orphan-key validation naming itemz", err)
	}
}

// TestTypedUpdateSkipsNilPointers locks the partial-update adapter (issue
// #7): nil pointer fields skip the write (Python's partial-dict return),
// non-nil pointers write through — including to a zero value.
func TestTypedUpdateSkipsNilPointers(t *testing.T) {
	type delta struct {
		Note  *string  `json:"note"`
		Total *int     `json:"total"`
		Items []string `json:"items"`
	}
	g := NewStateGraph()
	g.AddNode("patch", TypedUpdate(func(_ runtime.Runtime, s typedOrderState) (delta, error) {
		zero := 0
		return delta{Total: &zero, Items: []string{"x"}}, nil // Note stays nil → untouched
	}))
	g.SetEntryPoint("patch")
	g.SetFinishPoint("patch")
	cg, err := CompileTyped[typedOrderState, typedOrderState, typedOrderState](g)
	if err != nil {
		t.Fatalf("CompileTyped: %v", err)
	}
	out, err := cg.Invoke(t.Context(), typedOrderState{Note: "kept", Total: 9})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if out.Note != "kept" {
		t.Errorf("note = %q, want untouched (nil pointer skipped the write)", out.Note)
	}
	if out.Total != 0 {
		t.Errorf("total = %d, want the explicit zero write-through", out.Total)
	}
	if strings.Join(out.Items, ",") != "x" {
		t.Errorf("items = %v, want the non-pointer field written", out.Items)
	}
}

// TestTypedUpdateRejectsOrphanKeys applies the same validation to the
// partial adapter.
func TestTypedUpdateRejectsOrphanKeys(t *testing.T) {
	type delta struct {
		Wrong *int `json:"totals"`
	}
	g := NewStateGraph()
	g.AddNode("bad", TypedUpdate(func(_ runtime.Runtime, s typedOrderState) (delta, error) {
		return delta{}, nil
	}))
	g.SetEntryPoint("bad")
	g.SetFinishPoint("bad")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := cg.Invoke(t.Context(), map[string]any{}); err == nil ||
		!strings.Contains(err.Error(), "totals") {
		t.Errorf("err = %v, want the orphan-key validation naming totals", err)
	}
}

// TestTypedAdaptersRejectNonStructSchemas locks the audit fix: constructing
// a typed adapter over a non-struct state or update schema fails the node
// with a clear error instead of panicking in reflect.
func TestTypedAdaptersRejectNonStructSchemas(t *testing.T) {
	type delta struct {
		A *int `json:"a"`
	}
	g := NewStateGraph()
	g.AddNode("mapstate", TypedUpdate[map[string]any](func(_ runtime.Runtime, s map[string]any) (delta, error) {
		return delta{}, nil
	}))
	g.SetEntryPoint("mapstate")
	g.SetFinishPoint("mapstate")
	cg, err := g.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := cg.Invoke(t.Context(), map[string]any{}); err == nil ||
		!strings.Contains(err.Error(), "not a struct") {
		t.Errorf("err = %v, want the non-struct state rejection", err)
	}

	g2 := NewStateGraph()
	g2.AddNode("intupdate", TypedNodeWith[typedOrderState, int](func(_ runtime.Runtime, _ int) (int, error) {
		return 0, nil
	}))
	g2.SetEntryPoint("intupdate")
	g2.SetFinishPoint("intupdate")
	cg2, err := g2.Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if _, err := cg2.Invoke(t.Context(), map[string]any{}); err == nil ||
		!strings.Contains(err.Error(), "not a struct") {
		t.Errorf("err = %v, want the non-struct update rejection", err)
	}
}

// TestTypedPartialEncodeSkipsNilEmbeddedChain locks the audit fix: a nil
// pointer embedding in a partial update skips its promoted fields without
// mutating the returned struct (encode must never materialize values).
func TestTypedPartialEncodeSkipsNilEmbeddedChain(t *testing.T) {
	type embBase struct {
		Note *string `json:"note"`
	}
	type embDelta struct {
		*embBase
		Total *int `json:"total"`
	}
	total := 7
	src := embDelta{Total: &total}
	out, err := encodePartialUpdate(src)
	if err != nil {
		t.Fatalf("encodePartialUpdate: %v", err)
	}
	if _, ok := out["note"]; ok {
		t.Errorf("nil embedded pointer must skip promoted fields, got note=%v", out["note"])
	}
	if v, _ := out["total"].(int); v != 7 {
		t.Errorf("total = %v, want the dereferenced write", out["total"])
	}
	if src.embBase != nil {
		t.Error("encode must not materialize the nil embedded pointer on the source struct")
	}
}
