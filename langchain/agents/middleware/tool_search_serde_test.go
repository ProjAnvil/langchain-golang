package middleware

// Serde and wrapper-internals coverage for the client-side tool search suite.
// These tests pin the checkpoint-decoded shapes (Python round-trips state and
// response metadata through JSON, so the Go readers must tolerate []any /
// map[string]any shapes) and the interface-satisfaction wrappers that agent
// flows only touch through specific registration paths.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/projanvil/langchain-golang/core/documents"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/core/vectorstores"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// ---- loaded-tool record serde (ToolSearchLoadedStateKey through a
// checkpoint: JSON decodes records into []any of maps) ----

func TestLoadedRecordsRoundTripThroughCheckpointJSON(t *testing.T) {
	// PR #42055: Python persists tool_search_loaded (a dict[str, str]); the Go
	// record list must survive a JSON marshal/unmarshal round-trip, which is
	// what a checkpointer does to committed state.
	committed := []LoadedToolRecord{
		{Name: "refund_order", ToolCallID: "s1"},
		{Name: "get_compensation", ToolCallID: "s2"},
	}
	encoded, err := json.Marshal(committed)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var decoded any
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	records := loadedRecordList(decoded)
	if len(records) != 2 || records[0].Name != "refund_order" || records[0].ToolCallID != "s1" ||
		records[1].Name != "get_compensation" || records[1].ToolCallID != "s2" {
		t.Fatalf("checkpoint round-trip mismatch: %#v", records)
	}

	// The same payload decoded into the typed slice form (in-memory state).
	if got := loadedRecordList(committed); !reflectRecords(got, committed) {
		t.Fatalf("typed slice mismatch: %#v", got)
	}

	// Legacy dict form (Python-shaped payload: {name: anchor}).
	legacy, err := json.Marshal(map[string]string{"refund_order": "s1", "get_compensation": "s2"})
	if err != nil {
		t.Fatalf("marshal legacy: %v", err)
	}
	var legacyAny any
	if err := json.Unmarshal(legacy, &legacyAny); err != nil {
		t.Fatalf("unmarshal legacy: %v", err)
	}
	if got := loadedRecordList(legacyAny); len(got) != 2 {
		t.Fatalf("legacy dict payload must load 2 records, got %#v", got)
	}
	if got := loadedRecordList(map[string]string{"a": "s1"}); len(got) != 1 || got[0].Name != "a" {
		t.Fatalf("map[string]string payload mismatch: %#v", got)
	}
}

// reflectRecords compares record slices element-wise (LoadedToolRecord is
// comparable, but slices are not).
func reflectRecords(got, want []LoadedToolRecord) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

func TestLoadedRecordsTolerateUnknownShapes(t *testing.T) {
	// Unknown shapes degrade to empty, the same way Python's dict(state.get(...))
	// tolerance does: a malformed record never fails the model call.
	cases := []struct {
		name  string
		value any
	}{
		{"nil", nil},
		{"int", 42},
		{"string", "junk"},
		{"map of junk", map[string]any{"a": 1}},
		{"slice of junk", []any{42, "junk", true}},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if got := loadedRecordList(tt.value); len(got) != 0 {
				t.Fatalf("expected no records, got %#v", got)
			}
		})
	}
	// A mixed slice keeps only the well-formed entries.
	mixed := loadedRecordList([]any{
		LoadedToolRecord{Name: "kept", ToolCallID: "s1"},
		42,
		map[string]any{"name": "from_map", "tool_call_id": "s2"},
		map[string]any{"name": 7}, // non-string fields coerce to zero values
	})
	if len(mixed) != 3 {
		t.Fatalf("expected 3 tolerated records, got %#v", mixed)
	}
	if mixed[0] != (LoadedToolRecord{Name: "kept", ToolCallID: "s1"}) ||
		mixed[1] != (LoadedToolRecord{Name: "from_map", ToolCallID: "s2"}) ||
		mixed[2].Name != "" {
		t.Fatalf("mixed-shape records mismatch: %#v", mixed)
	}

	// nil state and absent keys read as no records.
	if got := loadedRecords(nil); got != nil {
		t.Fatalf("nil state must read as no records, got %#v", got)
	}
	if got := loadedRecords(map[string]any{}); got != nil {
		t.Fatalf("absent key must read as no records, got %#v", got)
	}
}

func TestKeepFirstReducerAcceptsDecodedShapes(t *testing.T) {
	// The reducer merges a checkpoint-decoded []any update into typed existing
	// records (PR #42055's _keep_first tolerance).
	existing := []LoadedToolRecord{{Name: "a", ToolCallID: "s1"}}
	update := []any{
		map[string]any{"name": "a", "tool_call_id": "s9"}, // dropped: keep-first
		map[string]any{"name": "b", "tool_call_id": "s9"},
	}
	merged, err := ToolSearchKeepFirst(existing, update)
	if err != nil {
		t.Fatalf("reducer: %v", err)
	}
	got := loadedRecordList(merged)
	if len(got) != 2 || got[0] != (LoadedToolRecord{Name: "a", ToolCallID: "s1"}) ||
		got[1] != (LoadedToolRecord{Name: "b", ToolCallID: "s9"}) {
		t.Fatalf("decoded-shape merge mismatch: %#v", got)
	}
}

// ---- dispatch replay metadata serde (response_metadata through a
// checkpointer) ----

func TestDispatchMetadataListDecodedShapes(t *testing.T) {
	// PR #42057: dispatched call IDs live in response_metadata; a checkpointer
	// decodes the JSON list into []any.
	if got := dispatchMetadataList([]any{"a", 2, "b", nil}); len(got) != 2 || got[0] != "a" || got[1] != "b" {
		t.Fatalf("decoded list mismatch: %#v", got)
	}
	if got := dispatchMetadataList([]string{"a"}); len(got) != 1 || got[0] != "a" {
		t.Fatalf("typed list mismatch: %#v", got)
	}
	for name, value := range map[string]any{"int": 42, "nil": nil, "map": map[string]any{}} {
		if got := dispatchMetadataList(value); got != nil {
			t.Fatalf("%s payload must read as no ids, got %#v", name, got)
		}
	}
}

func TestRecordedDispatchProblemDecodedShapes(t *testing.T) {
	// PR #42057: recorded dispatch errors live on the assistant message;
	// both the live map[string]string and the checkpoint-decoded
	// map[string]any shapes must surface the recorded problem.
	ai := func(metadata map[string]any) messages.Message {
		message := messages.AI("")
		message.ToolCalls = []messages.ToolCall{{ID: "c1", Name: "call_tool"}}
		message.ResponseMetadata = metadata
		return message
	}
	history := []messages.Message{messages.Human("hi"), ai(map[string]any{
		dispatchErrorsMetadataKey: map[string]string{"c1": "No tool named 'x'."},
	})}
	if problem, ok := recordedDispatchProblem(history, "c1"); !ok || problem != "No tool named 'x'." {
		t.Fatalf("string-map problem mismatch: %q %v", problem, ok)
	}
	// A different call id finds nothing; an empty recorded string is skipped.
	if _, ok := recordedDispatchProblem(history, "c2"); ok {
		t.Fatal("unrecorded call id must report no problem")
	}
	history[1].ResponseMetadata[dispatchErrorsMetadataKey] = map[string]any{
		"c1": "decoded problem", "c2": 42,
	}
	if problem, ok := recordedDispatchProblem(history, "c1"); !ok || problem != "decoded problem" {
		t.Fatalf("decoded-map problem mismatch: %q %v", problem, ok)
	}
	if _, ok := recordedDispatchProblem(history, "c2"); ok {
		t.Fatal("non-string decoded problem must be skipped")
	}
	// Missing metadata entirely (and a history with no matching assistant
	// message) degrade to no problem.
	if _, ok := recordedDispatchProblem(nil, "c1"); ok {
		t.Fatal("empty history must report no problem")
	}
	if _, ok := recordedDispatchProblem([]messages.Message{messages.Human("hi")}, "c1"); ok {
		t.Fatal("history without the calling message must report no problem")
	}
	if got := callingMessageMetadata(nil, "c1"); len(got) != 0 {
		t.Fatalf("calling-message lookup on empty history must be empty, got %#v", got)
	}
}

// ---- dispatch arguments serde (Python's _as_object, tool_search.py:923-930) ----

func TestAsJSONObjectShapes(t *testing.T) {
	if got := asJSONObject(nil); !reflectDeepEqual(got, map[string]any{}) {
		t.Fatalf("nil must become an empty object, got %#v", got)
	}
	if got := asJSONObject(""); !reflectDeepEqual(got, map[string]any{}) {
		t.Fatalf("empty string must become an empty object, got %#v", got)
	}
	parsed := asJSONObject(`{"order_id": "42"}`)
	object, ok := parsed.(map[string]any)
	if !ok || object["order_id"] != "42" {
		t.Fatalf("JSON object string must parse, got %#v", parsed)
	}
	if got := asJSONObject(`[1,2]`); !reflectDeepEqual(got, []any{float64(1), float64(2)}) {
		t.Fatalf("JSON array string must parse, got %#v", got)
	}
	if got := asJSONObject("not json"); got != "not json" {
		t.Fatalf("invalid JSON must pass through unchanged, got %#v", got)
	}
	if got := asJSONObject(42); !reflectDeepEqual(got, 42) {
		t.Fatalf("non-string arguments must pass through, got %#v", got)
	}
	if got := asJSONObject(map[string]any{"a": 1}); !reflectDeepEqual(got, map[string]any{"a": 1}) {
		t.Fatalf("object arguments must pass through, got %#v", got)
	}
}

func reflectDeepEqual(got, want any) bool {
	return fmt.Sprintf("%#v", got) == fmt.Sprintf("%#v", want)
}

// ---- schema tolerance on dict-form tools (checkpoint-decoded required lists) ----

func TestSchemaProblemToleratesDecodedRequiredList(t *testing.T) {
	// PR #42057 (_schema_problem, tool_search.py:933-948): a JSON-schema tool
	// restored from a checkpoint may carry "required" as []any.
	tool := newTestTool(t, "lookup_ticket", "Look up a ticket.",
		map[string]schema.Schema{"ticket_id": schema.String("")}, nil, nil)
	sch := schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"ticket_id": map[string]any{"type": "string"},
		},
		"required": []any{"ticket_id"},
	}
	decoded := &decodedSchemaTool{schema: sch, name: tool.Name()}

	problem, rejected := schemaProblem(decoded, map[string]any{"id": "7"})
	if !rejected || !containsString2(problem, "Missing required argument(s) for lookup_ticket: ticket_id") {
		t.Fatalf("decoded required list must be enforced, got %q %v", problem, rejected)
	}
	if problem, rejected := schemaProblem(decoded, map[string]any{"ticket_id": "7"}); rejected {
		t.Fatalf("satisfied required list must pass, got %q", problem)
	}
	// The []string form stays enforced (typed tools).
	typed := &decodedSchemaTool{schema: tool.ArgsSchema(), name: tool.Name()}
	if problem, rejected := schemaProblem(typed, map[string]any{}); !rejected {
		t.Fatalf("typed required list must be enforced, got %q %v", problem, rejected)
	}
	// An empty schema checks nothing.
	if _, rejected := schemaProblem(&decodedSchemaTool{schema: nil}, map[string]any{}); rejected {
		t.Fatal("nil schema must check nothing")
	}
	// additionalProperties: false rejects unknown keys (sorted for determinism).
	strict := &decodedSchemaTool{schema: schema.Schema{
		"type":                 "object",
		"properties":           map[string]any{},
		"additionalProperties": false,
	}, name: "strict"}
	problem, rejected = schemaProblem(strict, map[string]any{"zz": 1, "aa": 2})
	if !rejected || !containsString2(problem, "Unknown argument(s) for strict: aa, zz.") {
		t.Fatalf("unknown-argument rejection mismatch: %q %v", problem, rejected)
	}
}

func containsString2(haystack, needle string) bool {
	return len(haystack) >= len(needle) && (haystack == needle ||
		len(needle) == 0 || indexOf(haystack, needle) >= 0)
}

func indexOf(haystack, needle string) int {
	for i := 0; i+len(needle) <= len(haystack); i++ {
		if haystack[i:i+len(needle)] == needle {
			return i
		}
	}
	return -1
}

// decodedSchemaTool is a bare tools.Tool with a raw schema map, standing in
// for a JSON-schema tool (Python's StructuredTool(args_schema=dict)).
type decodedSchemaTool struct {
	schema schema.Schema
	name   string
}

func (d *decodedSchemaTool) Name() string              { return d.name }
func (d *decodedSchemaTool) Description() string       { return "json-schema tool" }
func (d *decodedSchemaTool) ArgsSchema() schema.Schema { return d.schema }
func (d *decodedSchemaTool) Invoke(context.Context, map[string]any) (tools.Result, error) {
	return tools.Result{}, nil
}

// ---- interface-satisfaction wrappers ----

func TestServerToolSearchSpecSurface(t *testing.T) {
	// ServerToolSearchSpec implements tools.Tool so the descriptor can ride a
	// model request (PR #42057 native mode); integrations serialize Spec.
	spec := ServerToolSearchSpec{Spec: map[string]any{
		"type": "tool_search", "name": "tool_search_tool_bm25",
	}}
	if spec.Name() != "tool_search_tool_bm25" {
		t.Fatalf("name mismatch: %q", spec.Name())
	}
	if spec.Description() == "" {
		t.Fatal("description must not be empty")
	}
	if spec.ArgsSchema() == nil || spec.ArgsSchema()["type"] != "object" {
		t.Fatalf("args schema mismatch: %#v", spec.ArgsSchema())
	}
	if _, err := spec.Invoke(t.Context(), nil); err == nil {
		t.Fatal("provider-native search must refuse local execution")
	}
	// The name falls back to the default descriptor name.
	if (ServerToolSearchSpec{}).Name() != "tool_search" {
		t.Fatal("nil spec must fall back to the default name")
	}
}

func TestFailingToolPlaceholderSurface(t *testing.T) {
	// failingTool is the defensive placeholder returned when a shell tool
	// fails to construct (unreachable with the fixed schemas); its surface
	// stays a valid tools.Tool.
	boom := errors.New("boom")
	tool := failingTool{err: boom}
	if tool.Name() != "invalid" || tool.Description() != "" || tool.ArgsSchema() != nil {
		t.Fatalf("placeholder surface mismatch: %q %q %#v", tool.Name(), tool.Description(), tool.ArgsSchema())
	}
	if _, err := tool.Invoke(t.Context(), nil); !errors.Is(err, boom) {
		t.Fatalf("placeholder must return its error, got %v", err)
	}
}

// bareTool wraps a tool WITHOUT implementing tools.ToolExtrer, exercising the
// extrasToolView fallback of toolWithExtras (PR #42048's metadata stamping on
// arbitrary tools).
type bareTool struct{ inner tools.Tool }

func (b bareTool) Name() string              { return b.inner.Name() }
func (b bareTool) Description() string       { return b.inner.Description() }
func (b bareTool) ArgsSchema() schema.Schema { return b.inner.ArgsSchema() }
func (b bareTool) Invoke(ctx context.Context, input map[string]any) (tools.Result, error) {
	return b.inner.Invoke(ctx, input)
}

func TestToolWithExtrasBranches(t *testing.T) {
	inner := newTestTool(t, "tool", "a tool", map[string]schema.Schema{"x": schema.String("")}, nil, nil)

	// Func branch: copy-on-configure.
	funcResult := toolWithExtras(inner.Func, map[string]any{"k": "v"})
	if fn, ok := funcResult.(tools.Func); !ok || fn.Extras()["k"] != "v" {
		t.Fatalf("func branch mismatch: %#v", funcResult)
	}
	// DeferredTool branch: rebuilt carrying exactly the given extras (the
	// callers pre-merge — markDispatch and WithoutDefer compute the map).
	deferred := NewDeferredTool(inner)
	merged := toolWithExtras(deferred, map[string]any{"k": "v"})
	asDeferred, ok := merged.(DeferredTool)
	if !ok || !reflectDeepEqual(asDeferred.ToolExtras, map[string]any{"k": "v"}) {
		t.Fatalf("deferred branch mismatch: %#v", merged)
	}
	// Default branch: extrasToolView carrying the extras.
	view := toolWithExtras(bareTool{inner: inner}, map[string]any{"ls_dispatched_via": "call_tool"})
	asView, ok := view.(extrasToolView)
	if !ok {
		t.Fatalf("default branch must wrap in extrasToolView, got %T", view)
	}
	if asView.Name() != "tool" || asView.Description() != "a tool" {
		t.Fatalf("view delegation mismatch: %q %q", asView.Name(), asView.Description())
	}
	if asView.ArgsSchema() == nil {
		t.Fatal("view must forward the args schema")
	}
	result, err := asView.Invoke(t.Context(), map[string]any{"x": "1"})
	if err != nil || result.Content != "ok" {
		t.Fatalf("view invoke mismatch: %#v %v", result, err)
	}
	if asView.Extras()["ls_dispatched_via"] != "call_tool" {
		t.Fatalf("view extras mismatch: %#v", asView.Extras())
	}
}

func TestWithoutDeferShapes(t *testing.T) {
	// PR #42048 (_without_defer, tool_search.py:1000-1005): defer_loading is
	// stripped, other extras preserved, across all tool shapes.
	plain := newTestTool(t, "t", "d", nil, nil, nil)
	if WithoutDefer(plain) != tools.Tool(plain) {
		t.Fatal("a tool without the flag must be returned unchanged")
	}
	if WithoutDefer(nil) != nil {
		t.Fatal("nil must stay nil")
	}
	flagged := newTestTool(t, "t", "d", nil, map[string]any{"defer_loading": true, "keep": "x"}, nil)
	stripped := WithoutDefer(flagged)
	extras := tools.ExtrasOf(stripped)
	if _, has := extras["defer_loading"]; has || extras["keep"] != "x" {
		t.Fatalf("func strip mismatch: %#v", extras)
	}
	deferred := NewDeferredTool(newTestTool(t, "t", "d", nil, map[string]any{"keep": "x"}, nil))
	strippedDeferred := WithoutDefer(deferred)
	asDeferred, ok := strippedDeferred.(DeferredTool)
	if !ok {
		t.Fatalf("deferred strip must stay a DeferredTool, got %T", strippedDeferred)
	}
	if _, has := asDeferred.ToolExtras["defer_loading"]; has || asDeferred.ToolExtras["keep"] != "x" {
		t.Fatalf("deferred strip mismatch: %#v", asDeferred.ToolExtras)
	}
	// A wrapped bare tool strips through the extras view.
	viewed := toolWithExtras(bareTool{inner: flagged}, map[string]any{"defer_loading": true})
	strippedView := WithoutDefer(viewed)
	if _, has := tools.ExtrasOf(strippedView)["defer_loading"]; has {
		t.Fatalf("view strip mismatch: %#v", tools.ExtrasOf(strippedView))
	}
}

func TestDeferToolIfNeededAndIsDeferredShapes(t *testing.T) {
	// PR #42048 (_is_deferred_tool/_defer_tool_if_needed,
	// provider_tool_search.py:205-230): dict-form entries pass through; only
	// a boolean true flag counts.
	dict := map[string]any{"type": "web_search"}
	if got := DeferToolIfNeeded(dict, map[string]bool{"web_search": true}); !reflectDeepEqual(got, dict) {
		t.Fatalf("dict entries must pass through, got %#v", got)
	}
	if IsDeferredTool(dict, nil) {
		t.Fatal("dict entries are never deferred")
	}
	tool := newTestTool(t, "t", "d", nil, map[string]any{"defer_loading": "yes"}, nil)
	if IsDeferredTool(tool, nil) {
		t.Fatal("a non-boolean flag must not count as deferred")
	}
	if !IsDeferredTool(tool, map[string]bool{"t": true}) {
		t.Fatal("name membership defers regardless of the flag")
	}
}

// ---- catalog and metadata helpers ----

func TestNewToolSearchCatalogSkipsNilEntries(t *testing.T) {
	tool := newTestTool(t, "t", "d", nil, nil, nil)
	catalog := newToolSearchCatalog([]tools.Tool{nil, tool, tool})
	if catalog.Len() != 1 {
		t.Fatalf("nil entries must be skipped and duplicates deduped: %#v", catalog.Names())
	}
	if _, ok := catalog.Get("t"); !ok {
		t.Fatal("catalog lookup mismatch")
	}
	if catalog.Names()[0] != "t" || len(catalog.Tools()) != 1 {
		t.Fatalf("catalog order mismatch: %#v", catalog)
	}
}

func TestArtifactNamesToleratesShapes(t *testing.T) {
	if got := artifactNames(map[string]any{"a": 1}); got != nil {
		t.Fatalf("non-list artifacts read as no names, got %#v", got)
	}
	if got := artifactNames([]any{1, "a", nil}); len(got) != 1 || got[0] != "a" {
		t.Fatalf("decoded lists keep only strings, got %#v", got)
	}
}

// ---- middleware-level error and branch coverage ----

func TestShellToolConstructionErrorsSurfaceFailingTool(t *testing.T) {
	// PR #42055: a blank custom search tool name cannot build a shell; the
	// constructor rejects it before registration, so the internal builders'
	// error branches are the only path to failingTool.
	middleware, err := NewToolSearchMiddleware(WithSearchToolName("search_tools"))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	middleware.SearchToolName = ""
	if _, err := middleware.newSearchTool(); err == nil {
		t.Fatal("blank search name must fail construction")
	}
	middleware.SearchToolName = "search_tools"
	if _, err := middleware.newSearchTool(); err != nil {
		t.Fatalf("valid name must construct: %v", err)
	}
}

func TestWrapModelCallPropagatesCallableErrors(t *testing.T) {
	// PR #42048: an error from the searchable-tools callable fails the model
	// call (Python's TypeError for an unusable callable).
	boom := errors.New("catalog unavailable")
	middleware, err := NewToolSearchMiddleware(WithSearchableToolsFunc(func(map[string]any, any) ([]tools.Tool, error) {
		return nil, boom
	}))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	request, err := NewModelRequest(ModelRequest{Tools: []any{}})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	_, err = middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
		t.Fatal("handler must not run when the callable fails")
		return ModelResponse{}, nil
	})
	if !errors.Is(err, boom) {
		t.Fatalf("expected the callable error, got %v", err)
	}
}

func TestSearchToolBindingPropagatesRetrieverAndCatalogErrors(t *testing.T) {
	// PR #42055: a retriever failure or a catalog configuration failure
	// (unknown static name) escapes the search tool so the run fails, instead
	// of degrading into an error ToolMessage.
	boom := errors.New("retriever boom")
	middleware, err := NewToolSearchMiddleware(WithToolSearchRetriever(&boomRetriever{err: boom}))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	observeRequest(t, middleware)
	var formatted any
	bound := middleware.bindSearchTool(ToolCallRequest{State: map[string]any{}}, &formatted)
	_, invokeErr := bound.Invoke(t.Context(), map[string]any{"query": "x"})
	var unhandled *agenttools.UnhandledToolError
	if !errors.As(invokeErr, &unhandled) || !errors.Is(unhandled.Err, boom) {
		t.Fatalf("retriever errors must escape as run failures, got %v", invokeErr)
	}

	ghost, err := NewToolSearchMiddleware(WithSearchableTools("ghost"))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	observeRequest(t, ghost)
	bound = ghost.bindSearchTool(ToolCallRequest{State: map[string]any{}}, &formatted)
	_, invokeErr = bound.Invoke(t.Context(), map[string]any{"query": "x"})
	if !errors.As(invokeErr, &unhandled) || !containsString2(invokeErr.Error(), "ghost") {
		t.Fatalf("unknown static names must escape the search tool, got %v", invokeErr)
	}
}

func TestRunSearchCallPassesHandlerErrorsThrough(t *testing.T) {
	// PR #42055: a failing inner handler propagates untouched (the content
	// restoration only applies on success).
	middleware, err := NewToolSearchMiddleware()
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	boom := errors.New("handler boom")
	_, err = middleware.runSearchCall(t.Context(), ToolCallRequest{
		ToolCall: ToolCall{Name: middleware.SearchToolName, ID: "s1"},
		State:    map[string]any{},
	}, func(context.Context, ToolCallRequest) (messages.Message, error) {
		return messages.Message{}, boom
	})
	if !errors.Is(err, boom) {
		t.Fatalf("handler errors must pass through, got %v", err)
	}
}

// boomRetriever always fails.
type boomRetriever struct{ err error }

func (r *boomRetriever) Retrieve(context.Context, string, []tools.Tool, any) ([]SearchHit, error) {
	return nil, r.err
}

func observeRequest(t *testing.T, middleware *ToolSearchMiddleware) {
	t.Helper()
	request, err := NewModelRequest(ModelRequest{
		Model: "anthropic:claude",
		Tools: []any{newTestTool(t, "weather", "d", nil, nil, nil)},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	middleware.observe(request)
}

// ---- BM25 and embedding retriever branch coverage ----

func TestBM25RetrieverEmptyCatalogAndZeroK(t *testing.T) {
	retriever := NewBM25ToolRetriever()
	hits, err := retriever.Retrieve(t.Context(), "query", nil, nil)
	if err != nil || len(hits) != 0 {
		t.Fatalf("empty catalog must return no hits, got %#v %v", hits, err)
	}
	// K <= 0 falls back to the default limit of 5 (Python's k default).
	retriever.K = 0
	for i := range 6 {
		_ = i
	}
	catalog := []tools.Tool{}
	for i := 0; i < 6; i++ {
		catalog = append(catalog, newTestTool(t, fmt.Sprintf("tool_%d", i), "annual pay", nil, nil, nil))
	}
	hits, err = retriever.Retrieve(t.Context(), "annual pay", catalog, nil)
	if err != nil || len(hits) != 5 {
		t.Fatalf("zero K must fall back to the default limit, got %d hits %v", len(hits), err)
	}
}

func TestNewBm25IndexEmptyCorpus(t *testing.T) {
	index := newBm25Index(nil)
	if index.total != 0 {
		t.Fatalf("empty corpus must index zero documents, got %d", index.total)
	}
	if scores := index.scores([]string{"anything"}); len(scores) != 0 {
		t.Fatalf("empty corpus must score nothing, got %#v", scores)
	}
	// Unknown terms score zero across a non-empty corpus.
	index = newBm25Index([][]string{{"a"}, {"b"}})
	if scores := index.scores([]string{"zzz"}); len(scores) != 2 || scores[0] != 0 || scores[1] != 0 {
		t.Fatalf("unknown terms must score zero, got %#v", scores)
	}
}

// emptySearchStore answers lookups but returns no search results, driving the
// fetch-widening exhaustion branch (scored < fetch).
type emptySearchStore struct {
	*vectorstores.InMemory
}

func (s emptySearchStore) SimilaritySearchWithScore(context.Context, string, int) ([]vectorstores.SearchResult, error) {
	return nil, nil
}

// failingLookupStore fails ID lookups, driving the knownIndexed error path.
type failingLookupStore struct {
	*vectorstores.InMemory
}

func (s failingLookupStore) GetByIDs(context.Context, []string) ([]documents.Document, error) {
	return nil, errors.New("lookup boom")
}

func TestEmbeddingRetrieverExhaustionAndLookupError(t *testing.T) {
	// PR #42056 (tool_search.py:289-293): a store returning fewer results than
	// requested is exhausted, so the widening loop stops without results.
	store := emptySearchStore{InMemory: vectorstores.NewInMemory(newConceptEmbeddings())}
	retriever, err := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store), WithEmbeddingScoreThreshold(0.5))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	hits, err := retriever.Retrieve(t.Context(), "pay", []tools.Tool{refundTool(t)}, nil)
	if err != nil || len(hits) != 0 {
		t.Fatalf("an exhausted store must return no hits, got %#v %v", hits, err)
	}

	// PR #42056 (tool_search.py:305-309): lookup failures surface as errors.
	failing := failingLookupStore{InMemory: vectorstores.NewInMemory(newConceptEmbeddings())}
	retriever, err = NewEmbeddingToolRetriever(WithEmbeddingVectorStore(failing))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if _, err := retriever.Retrieve(t.Context(), "pay", []tools.Tool{refundTool(t)}, nil); err == nil {
		t.Fatal("lookup failures must surface")
	}
}

func TestEmbeddingDocumentsDeduplicatesIdenticalText(t *testing.T) {
	// tool_search.py:356-369: documents are keyed by content hash, so two
	// identical tools collapse into one document (the later value wins the
	// by-id mapping, the first position is kept).
	a := newTestTool(t, "same", "Same description.", nil, nil, nil)
	b := newTestTool(t, "same", "Same description.", nil, nil, nil)
	byID, docs, order := embeddingDocuments([]tools.Tool{a, b})
	if len(order) != 1 || len(docs) != 1 {
		t.Fatalf("identical texts must dedupe to one document, got %d", len(docs))
	}
	if byID[order[0]] != tools.Tool(b) {
		t.Fatalf("the later tool must win the id mapping, got %#v", byID[order[0]])
	}
	// The MCP server name prefixes the indexed text (tool_search.py:361-365).
	plain := newTestTool(t, "mcpd", "desc", nil, map[string]any{
		"mcp": "not-a-map", // non-map mcp extras fall back to the string form
	}, nil)
	if name := toolServerName(plain); name != "not-a-map" {
		t.Fatalf("string-form mcp server must be read, got %q", name)
	}
	none := newTestTool(t, "mcpn", "desc", nil, nil, nil)
	if name := toolServerName(none); name != "" {
		t.Fatalf("no mcp extras must read as empty, got %q", name)
	}
}

func TestBM25ScoresMissingTermLengths(t *testing.T) {
	// Okapi BM25 branch coverage (tool_search.py:165-178): a term present in
	// only some documents scores only those documents.
	index := newBm25Index([][]string{{"pay"}, {"refund"}})
	scores := index.scores([]string{"pay", "missing"})
	if scores[0] <= 0 || scores[1] != 0 {
		t.Fatalf("partial-term scoring mismatch: %#v", scores)
	}
}

// ---- result formatter branches ----

func TestFormatContentStringProjection(t *testing.T) {
	// PR #42057: custom formatters returning block lists project to plain text
	// for the node-derived ToolMessage content. formatContentString projects
	// the ALREADY-FORMATTED value — the formatter itself is not re-invoked.
	blockList := func([]SearchHit, string) (any, error) {
		return []any{"head ", messages.TextBlock{Text: "mid"}, 42}, nil
	}
	middleware, err := NewToolSearchMiddleware(WithToolSearchFormatResults(blockList))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if got := middleware.formatContentString([]any{"head ", messages.TextBlock{Text: "mid"}, 42}); got != "head mid42" {
		t.Fatalf("block projection mismatch: %q", got)
	}
	// Non-string, non-block results stringify.
	numeric, err := NewToolSearchMiddleware(WithToolSearchFormatResults(func([]SearchHit, string) (any, error) {
		return 7, nil
	}))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if got := numeric.formatContentString(7); got != "7" {
		t.Fatalf("default projection mismatch: %q", got)
	}
}

func TestDefaultFormatInvalidSpecFailsSearch(t *testing.T) {
	// Python's default formatter lets convert_to_openai_tool RAISE on an
	// unconvertible tool (tool_search.py:389), so the error escapes the search
	// tool and fails the call; Go propagates the error instead of silently
	// truncating the result list the model sees (PR #42057).
	unnamed := &decodedSchemaTool{name: ""}
	hits := []SearchHit{{Tool: unnamed, Score: 1, HasScore: true}}
	got, err := DefaultFormatToolSearchResults(hits, "")
	if err == nil {
		t.Fatalf("an unconvertible hit must fail the format, got %#v", got)
	}
	if got != nil {
		t.Fatalf("a failed format must not carry content, got %#v", got)
	}
}

// ---- BM25 LRU index cache (tool_search.py:200,
// functools.lru_cache(maxsize=_INDEXES_KEPT)) ----

func TestBM25IndexCacheLRUEviction(t *testing.T) {
	// PR #42057: one index per tool set, bounded at bm25IndexesKept with true
	// LRU recency: touching a cached set keeps it, and the least-recently-used
	// set is the one evicted (and rebuilt on its next retrieval).
	retriever := NewBM25ToolRetriever()
	builds := 0
	retriever.newBm25 = func(docs [][]string) *bm25Index {
		builds++
		return newBm25Index(docs)
	}
	catalog := func(i int) []tools.Tool {
		return []tools.Tool{newTestTool(t, fmt.Sprintf("tool_%02d", i), "description", nil, nil, nil)}
	}

	// Fill the cache to its bound: one build per distinct set.
	for i := 0; i < bm25IndexesKept; i++ {
		if _, err := retriever.Retrieve(t.Context(), "query", catalog(i), nil); err != nil {
			t.Fatalf("retrieve %d: %v", i, err)
		}
	}
	if builds != bm25IndexesKept {
		t.Fatalf("expected %d builds, got %d", bm25IndexesKept, builds)
	}
	retriever.mu.Lock()
	cacheLen := len(retriever.cache)
	retriever.mu.Unlock()
	if cacheLen != bm25IndexesKept {
		t.Fatalf("cache must hold exactly %d entries, got %d", bm25IndexesKept, cacheLen)
	}

	// Touch the oldest set: a cache hit, no rebuild, recency refreshed.
	if _, err := retriever.Retrieve(t.Context(), "query", catalog(0), nil); err != nil {
		t.Fatalf("touch: %v", err)
	}
	if builds != bm25IndexesKept {
		t.Fatalf("a cache hit must not rebuild, got %d builds", builds)
	}

	// Overflow by one: the least-recently-used set (1, since 0 was just
	// touched) is evicted to make room.
	if _, err := retriever.Retrieve(t.Context(), "query", catalog(bm25IndexesKept), nil); err != nil {
		t.Fatalf("overflow: %v", err)
	}
	if builds != bm25IndexesKept+1 {
		t.Fatalf("overflow must build exactly one new index, got %d builds", builds)
	}

	// The touched set is still cached (no rebuild); the evicted set rebuilds.
	if _, err := retriever.Retrieve(t.Context(), "query", catalog(0), nil); err != nil {
		t.Fatalf("touch again: %v", err)
	}
	if builds != bm25IndexesKept+1 {
		t.Fatalf("the touched set must stay cached, got %d builds", builds)
	}
	if _, err := retriever.Retrieve(t.Context(), "query", catalog(1), nil); err != nil {
		t.Fatalf("evicted set: %v", err)
	}
	if builds != bm25IndexesKept+2 {
		t.Fatalf("the evicted set must rebuild, got %d builds", builds)
	}
}

func TestBM25IndexCacheInitializesWithoutConstructor(t *testing.T) {
	// PR #42055: a zero-value retriever (no NewBM25ToolRetriever) lazily
	// initializes its cache instead of panicking.
	retriever := &BM25ToolRetriever{}
	hits, err := retriever.Retrieve(t.Context(), "refund", []tools.Tool{refundTool(t)}, nil)
	if err != nil || len(hits) == 0 {
		t.Fatalf("zero-value retriever must build and use its cache, got %#v %v", hits, err)
	}
	// The second retrieval is a cache hit on the lazily initialized cache.
	builds := 0
	retriever.newBm25 = func(docs [][]string) *bm25Index {
		builds++
		return newBm25Index(docs)
	}
	if _, err := retriever.Retrieve(t.Context(), "refund", []tools.Tool{refundTool(t)}, nil); err != nil {
		t.Fatalf("cached retrieve: %v", err)
	}
	if builds != 0 {
		t.Fatalf("the warmed cache must serve the second retrieval, got %d builds", builds)
	}
}

// ---- dispatch replay rewriting and dispatch-tool binding branches ----

func TestRewriteToolCallsMirrorsContentBlocks(t *testing.T) {
	// PR #42057 (_with_call_block, tool_search.py:969-982): a rewritten tool
	// call is mirrored into its provider/standard content block; blocks with
	// other IDs and non-call blocks stay untouched, and calls without IDs
	// rewrite without block mirroring.
	ai := messages.AI("")
	ai.ToolCalls = []messages.ToolCall{
		{ID: "c1", Name: "call_tool", Args: map[string]any{}},
		{ID: "c2", Name: "call_tool", Args: map[string]any{}},
	}
	ai.ContentBlocks = []messages.ContentBlock{
		messages.TextBlock{Text: "thinking"},
		messages.ToolCallBlock{ID: "c1", Name: "call_tool", Args: map[string]any{}},
		messages.ToolCallBlock{ID: "other", Name: "call_tool", Args: map[string]any{}},
	}
	rewritten := rewriteToolCalls(ai, func(call messages.ToolCall) (messages.ToolCall, bool) {
		if call.ID != "c1" {
			return call, false
		}
		return messages.ToolCall{ID: "c1", Name: "refund_order", Args: map[string]any{"order_id": "42"}}, true
	})
	if rewritten.ToolCalls[0].Name != "refund_order" || rewritten.ToolCalls[1].Name != "call_tool" {
		t.Fatalf("tool call rewrite mismatch: %#v", rewritten.ToolCalls)
	}
	block, ok := rewritten.ContentBlocks[1].(messages.ToolCallBlock)
	if !ok || block.Name != "refund_order" || block.Args["order_id"] != "42" {
		t.Fatalf("matching block must mirror the rewrite: %#v", rewritten.ContentBlocks[1])
	}
	if untouched, ok := rewritten.ContentBlocks[2].(messages.ToolCallBlock); !ok || untouched.Name != "call_tool" {
		t.Fatalf("other blocks must stay untouched: %#v", rewritten.ContentBlocks[2])
	}
	if _, ok := rewritten.ContentBlocks[0].(messages.TextBlock); !ok {
		t.Fatalf("non-call blocks must stay untouched: %#v", rewritten.ContentBlocks[0])
	}
	// No changes means the message is returned untouched.
	untouched := rewriteToolCalls(ai, func(call messages.ToolCall) (messages.ToolCall, bool) {
		return call, false
	})
	if untouched.ToolCalls[0].Name != "call_tool" {
		t.Fatalf("unchanged calls must not alter the message: %#v", untouched.ToolCalls)
	}
	// A call without an ID cannot be mirrored (Python's _with_calls only
	// records rewrites whose call has an ID), so the message is returned
	// unchanged — mirrored verbatim from tool_search.py:951-966.
	noID := messages.AI("")
	noID.ToolCalls = []messages.ToolCall{{Name: "call_tool"}}
	renamed := rewriteToolCalls(noID, func(call messages.ToolCall) (messages.ToolCall, bool) {
		if call.Name != "call_tool" {
			return call, false
		}
		return messages.ToolCall{Name: "refund_order"}, true
	})
	if renamed.ToolCalls[0].Name != "call_tool" {
		t.Fatalf("an ID-less rewrite must leave the message unchanged: %#v", renamed.ToolCalls)
	}
	// Messages without tool calls are returned untouched.
	plain := rewriteToolCalls(messages.AI("hi"), func(messages.ToolCall) (messages.ToolCall, bool) {
		return messages.ToolCall{}, true
	})
	if plain.Content != "hi" {
		t.Fatalf("call-less messages must be untouched: %#v", plain)
	}
}

func TestBindDispatchToolErrorBranches(t *testing.T) {
	// PR #42057: the bound call_tool surfaces recorded problems, recomputed
	// problems, and escapes catalog configuration failures so the run fails
	// (mirroring Python's ValueError vs ToolException split).
	ghost, err := NewToolSearchMiddleware(
		WithToolSearchLoading(ToolSearchLoadingDispatch),
		WithSearchableTools("ghost"),
	)
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	observeRequest(t, ghost)
	bound := ghost.bindDispatchTool(ToolCallRequest{State: map[string]any{}})
	_, invokeErr := bound.Invoke(t.Context(), map[string]any{"name": "x"})
	var unhandled *agenttools.UnhandledToolError
	if !errors.As(invokeErr, &unhandled) || !containsString2(invokeErr.Error(), "ghost") {
		t.Fatalf("catalog failures must escape the dispatch tool, got %v", invokeErr)
	}

	// A valid catalog with an unrecorded, invalid call surfaces the recomputed
	// problem; a recorded problem wins over the recomputation.
	middleware, err := NewToolSearchMiddleware(WithToolSearchLoading(ToolSearchLoadingDispatch))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	observeRequest(t, middleware)
	ai := messages.AI("")
	ai.ToolCalls = []messages.ToolCall{{ID: "c1", Name: "call_tool"}}
	ai.ResponseMetadata = map[string]any{
		dispatchErrorsMetadataKey: map[string]string{"c1": "recorded problem"},
	}
	state := map[string]any{"messages": []messages.Message{messages.Human("hi"), ai}}
	bound = middleware.bindDispatchTool(ToolCallRequest{
		ToolCall: ToolCall{ID: "c1", Name: DispatchToolName}, State: state,
	})
	_, invokeErr = bound.Invoke(t.Context(), map[string]any{"name": "ghost_tool"})
	if invokeErr == nil || invokeErr.Error() != "recorded problem" {
		t.Fatalf("a recorded problem must win, got %v", invokeErr)
	}
	// Without any recorded problem, the recomputed rejection surfaces.
	state2 := map[string]any{"messages": []messages.Message{messages.Human("hi")}}
	bound = middleware.bindDispatchTool(ToolCallRequest{
		ToolCall: ToolCall{ID: "c2", Name: DispatchToolName}, State: state2,
	})
	_, invokeErr = bound.Invoke(t.Context(), map[string]any{"name": "no_such_tool"})
	if invokeErr == nil || !containsString2(invokeErr.Error(), "No tool named 'no_such_tool'") {
		t.Fatalf("recomputed rejection mismatch: %v", invokeErr)
	}
}

// ---- remaining provider-detection and middleware branches ----

func TestDeferToolIfNeededPassesNonDeferredThrough(t *testing.T) {
	// provider_tool_search.py:217-230: a tool with no flag and no name match
	// is returned unchanged.
	tool := newTestTool(t, "t", "d", nil, nil, nil)
	if got := DeferToolIfNeeded(tool, map[string]bool{"other": true}); got != tools.Tool(tool) {
		t.Fatalf("non-deferred tools must pass through, got %#v", got)
	}
}

func TestGetModelProviderRemainingBranches(t *testing.T) {
	// provider_tool_search.py:233-267: a nil model finds nothing; a config-map
	// model can also carry ls_provider.
	if got := GetModelProvider(nil, nil); got != "" {
		t.Fatalf("nil model must detect nothing, got %q", got)
	}
	if got := GetModelProvider(map[string]any{"ls_provider": "Anthropic"}, nil); got != "anthropic" {
		t.Fatalf("map ls_provider must normalize, got %q", got)
	}
	if got := providerFromParams(map[string]any{}); got != "" {
		t.Fatalf("an empty param map must detect nothing, got %q", got)
	}
}

func TestLoadedRecordMapShapes(t *testing.T) {
	if got := loadedRecordMap(nil); len(got) != 0 {
		t.Fatalf("nil payload must map to nothing, got %#v", got)
	}
	got := loadedRecordMap(map[string]string{"a": "s1"})
	if len(got) != 1 || got["a"].ToolCallID != "s1" {
		t.Fatalf("map payload mismatch: %#v", got)
	}
}

func TestCatalogCallableShadowNameFailsEveryPath(t *testing.T) {
	// PR #42048 (tool_search.py:740-750): a callable catalog that shadows a
	// reserved name fails the model call, the search-side catalog, and the
	// callable lookup at search time — Python raises ValueError in each.
	shadow := newTestTool(t, "tool_search", "shadows the reserved name", nil, nil, nil)
	middleware, err := NewToolSearchMiddleware(WithSearchableToolsFunc(func(map[string]any, any) ([]tools.Tool, error) {
		return []tools.Tool{shadow}, nil
	}))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	request, err := NewModelRequest(ModelRequest{Tools: []any{}})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	_, err = middleware.WrapModelCall(t.Context(), request, func(context.Context, ModelRequest) (ModelResponse, error) {
		t.Fatal("handler must not run behind a shadowed name")
		return ModelResponse{}, nil
	})
	if err == nil || !containsString2(err.Error(), "reserves the tool name") {
		t.Fatalf("wrap_model_call must reject the shadow, got %v", err)
	}
	if _, err := middleware.searchCatalog(map[string]any{}); err == nil {
		t.Fatal("the search-side catalog must reject the shadow too")
	}
	if _, err := middleware.stepCatalog([]any{}, []tools.Tool{shadow}); err == nil {
		t.Fatal("stepCatalog must reject the shadow")
	}
}

func TestPrepareClientAndNativeRejectShadowNames(t *testing.T) {
	// PR #42048 (tool_search.py:752-757, 786): request tools shadowing a
	// reserved name fail both preparation paths.
	middleware, err := NewToolSearchMiddleware()
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	shadow := newTestTool(t, "tool_search", "shadows", nil, nil, nil)
	request, err := NewModelRequest(ModelRequest{Tools: []any{shadow}})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	if _, err := middleware.prepareClient(request, ToolSearchCatalog{}); err == nil {
		t.Fatal("prepareClient must reject the shadow")
	}
	// Native mode registers no client tools (no reserved names), so its
	// validation is vacuous — Python's _prepare_native iterates the same
	// empty self.tools (tool_search.py:496-498, 786).
	native, err := NewToolSearchMiddleware(WithToolSearchLoading(ToolSearchLoadingNative))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if _, err := native.prepareNative(request, ToolSearchCatalog{}); err != nil {
		t.Fatalf("native mode reserves no names: %v", err)
	}
}

func TestRegisteredSearchShellRefusesDirectInvocation(t *testing.T) {
	// PR #42055: the registered shell tool errors when executed outside the
	// WrapToolCall binding chain (Python injects ToolRuntime; the Go shell is
	// swapped per call).
	middleware, err := NewToolSearchMiddleware()
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if _, err := middleware.Tools[0].Invoke(t.Context(), map[string]any{"query": "x"}); err == nil {
		t.Fatal("the unbound shell must refuse execution")
	}
}

func TestWithoutSearchMetadataPassthrough(t *testing.T) {
	// PR #42057 (tool_search.py:913-920): tool messages and assistant messages
	// without private keys pass through unchanged.
	tool := messages.Tool("c1", "ok")
	if withoutSearchMetadata(tool).Content != "ok" {
		t.Fatal("tool messages must pass through")
	}
	ai := messages.AI("fine")
	if withoutSearchMetadata(ai).Content != "fine" {
		t.Fatal("clean assistant messages must pass through")
	}
	stripped := withoutSearchMetadata(func() messages.Message {
		message := messages.AI("x")
		message.ResponseMetadata = map[string]any{
			dispatchMetadataKey:       []string{"c1"},
			"provider_key":            "kept",
			dispatchErrorsMetadataKey: map[string]string{},
		}
		return message
	}())
	if _, has := stripped.ResponseMetadata[dispatchMetadataKey]; has {
		t.Fatalf("dispatch keys must be stripped: %#v", stripped.ResponseMetadata)
	}
	if stripped.ResponseMetadata["provider_key"] != "kept" {
		t.Fatalf("other metadata must survive: %#v", stripped.ResponseMetadata)
	}
}

func TestDispatchProblemObjectArguments(t *testing.T) {
	// PR #42057 (tool_search.py:618-632): a JSON-string arguments payload that
	// fails to parse (or decodes to a non-object) is rejected as a non-object.
	catalog := newToolSearchCatalog([]tools.Tool{
		newTestTool(t, "refund_order", "Refund an order.",
			map[string]schema.Schema{"order_id": schema.String("")}, nil, nil),
	})
	middleware, err := NewToolSearchMiddleware()
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if problem, rejected := middleware.dispatchProblem("refund_order", "not json", catalog); !rejected ||
		!containsString2(problem, "`arguments` must be an object") {
		t.Fatalf("unparseable arguments must be rejected, got %q %v", problem, rejected)
	}
	if problem, rejected := middleware.dispatchProblem("refund_order", 7, catalog); !rejected ||
		!containsString2(problem, "`arguments` must be an object") {
		t.Fatalf("non-object arguments must be rejected, got %q %v", problem, rejected)
	}
}

func TestBM25ExactNameIncludedWithZeroScore(t *testing.T) {
	// PR #42055 (tool_search.py:213-217): an exact name match is included even
	// when the tokenizer yields no scoreable tokens for it (a punctuation-only
	// name scores zero but is still the only hit).
	punctuated := newTestTool(t, "---", "No words here.", nil, nil, nil)
	hits, err := NewBM25ToolRetriever().Retrieve(t.Context(), "---", []tools.Tool{punctuated}, nil)
	if err != nil || len(hits) != 1 || hits[0].Tool.Name() != "---" {
		t.Fatalf("exact name must be included at zero score, got %#v %v", hits, err)
	}
}

// failingAddStore fails document writes, driving the pending-indexing error
// path of the embedding retriever.
type failingAddStore struct {
	*vectorstores.InMemory
}

func (s failingAddStore) AddDocuments(context.Context, []documents.Document) ([]string, error) {
	return nil, errors.New("add boom")
}

func TestEmbeddingRetrieverIndexingErrorSurfaces(t *testing.T) {
	// PR #42056: a store failing AddDocuments surfaces the error instead of
	// silently returning no hits.
	store := failingAddStore{InMemory: vectorstores.NewInMemory(newConceptEmbeddings())}
	retriever, err := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store))
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	if _, err := retriever.Retrieve(t.Context(), "pay", []tools.Tool{refundTool(t)}, nil); err == nil {
		t.Fatal("indexing failures must surface")
	}
}
