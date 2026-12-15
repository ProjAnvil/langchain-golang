// Client-side tool search: the model searches a catalog and loads what it
// finds. Port of upstream
// libs/langchain_v1/langchain/agents/middleware/tool_search.py (langchain
// 1.6.0, PRs #42055 #42056 #42057 #42208 #42213 #42248).

package middleware

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// Loading modes for ToolSearchMiddleware (Python's `loading` literal).
const (
	// ToolSearchLoadingBind appends loaded tools to the request as ordinary
	// tools (Python's loading="bind").
	ToolSearchLoadingBind = "bind"
	// ToolSearchLoadingDispatch keeps the tool list fixed and runs found
	// tools through call_tool (Python's loading="dispatch").
	ToolSearchLoadingDispatch = "dispatch"
	// ToolSearchLoadingNative uses provider server-side search
	// (Python's loading="native").
	ToolSearchLoadingNative = "native"
)

// ToolSearchDefaultName is the default name the model calls to search
// (Python's SEARCH_TOOL_NAME, tool_search.py:66-67).
const ToolSearchDefaultName = "tool_search"

// DispatchToolName is the fixed dispatcher tool of dispatch mode (Python's
// DISPATCH_TOOL_NAME, tool_search.py:69).
const DispatchToolName = "call_tool"

// ToolSearchLoadedStateKey is the agent-state key holding the loaded-tool
// record (Python's ToolSearchState.tool_search_loaded, tool_search.py:130-134).
const ToolSearchLoadedStateKey = "tool_search_loaded"

const (
	// dispatchMetadataKey records, per assistant message, the tool-call IDs it
	// dispatched (Python's _DISPATCH_KEY, tool_search.py:70-71). The keys are
	// stripped from what the model sees.
	dispatchMetadataKey = "langchain_tool_search_dispatched"
	// dispatchErrorsMetadataKey records why each rejected dispatch call could
	// not run (Python's _DISPATCH_ERRORS_KEY).
	dispatchErrorsMetadataKey = "langchain_tool_search_dispatch_errors"

	// searchAgainTail is the shared search-again tail of the default result
	// format (Python's _SEARCH_AGAIN, tool_search.py:74-77).
	searchAgainTail = "\n\nIf none of these does what you need, search again with different words " +
		"instead of using a near match."
)

// LoadedToolRecord is one entry of the loaded-tool record: the tool name and
// the tool_call_id of the search that first loaded it (Python's
// dict[str, str]). Go persists a list of records instead of an object so the
// found order survives deterministically (Go maps have no insertion order);
// the reducer below keeps Python's keep-first merge semantics.
type LoadedToolRecord struct {
	Name       string `json:"name"`
	ToolCallID string `json:"tool_call_id"`
}

// ToolSearchKeepFirst merges loaded-tool records so a tool keeps the search
// that first loaded it (Python's _keep_first, tool_search.py:122-127). It is
// the reducer of ToolSearchLoadedStateKey, declared via StateSchema. Existing
// entries keep their position; new ones append in update order, so the record
// stays in found order (Python's dict insertion order).
//
// Visibility divergence (documented): Python declares tool_search_loaded a
// PrivateStateAttr, invisible to the model prompt and to callers; Go's
// StateField has no visibility metadata (see agents/state_schema.go), so the
// key is an ordinary state field. Nothing writes it except this middleware.
func ToolSearchKeepFirst(existing, update any) (any, error) {
	merged := loadedRecordList(existing)
	seen := make(map[string]bool, len(merged))
	for _, record := range merged {
		seen[record.Name] = true
	}
	for _, record := range loadedRecordList(update) {
		if !seen[record.Name] {
			seen[record.Name] = true
			merged = append(merged, record)
		}
	}
	return merged, nil
}

// loadedRecordList converts a state value into records, accepting the slice
// form this middleware writes and tolerating checkpoint-decoded shapes.
func loadedRecordList(value any) []LoadedToolRecord {
	switch typed := value.(type) {
	case []LoadedToolRecord:
		return typed
	case []any:
		var out []LoadedToolRecord
		for _, item := range typed {
			if record, ok := item.(LoadedToolRecord); ok {
				out = append(out, record)
				continue
			}
			if m, ok := item.(map[string]any); ok {
				name, _ := m["name"].(string)
				anchor, _ := m["tool_call_id"].(string)
				out = append(out, LoadedToolRecord{Name: name, ToolCallID: anchor})
			}
		}
		return out
	case map[string]string:
		return decodedRecordMap(typed)
	case map[string]any:
		// A legacy Python-shaped payload ({name: anchor}) decoded from a
		// checkpoint; dict iteration has no order, so names sort for
		// determinism.
		decoded := map[string]string{}
		for name, anchor := range typed {
			if text, ok := anchor.(string); ok {
				decoded[name] = text
			}
		}
		return decodedRecordMap(decoded)
	default:
		return nil
	}
}

// decodedRecordMap converts a name→anchor map into records, names sorted for
// deterministic iteration.
func decodedRecordMap(typed map[string]string) []LoadedToolRecord {
	names := make([]string, 0, len(typed))
	for name := range typed {
		names = append(names, name)
	}
	slices.Sort(names)
	out := make([]LoadedToolRecord, 0, len(names))
	for _, name := range names {
		out = append(out, LoadedToolRecord{Name: name, ToolCallID: typed[name]})
	}
	return out
}

func loadedRecordMap(value any) map[string]LoadedToolRecord {
	out := map[string]LoadedToolRecord{}
	for _, record := range loadedRecordList(value) {
		out[record.Name] = record
	}
	return out
}

// loadedRecords returns the loaded-tool record from state, in found order
// (Python's _loaded, tool_search.py:995-997).
func loadedRecords(state map[string]any) []LoadedToolRecord {
	if state == nil {
		return nil
	}
	return loadedRecordList(state[ToolSearchLoadedStateKey])
}

// loadedNames returns just the loaded tool names, in found order.
func loadedNames(state map[string]any) []string {
	var names []string
	for _, record := range loadedRecords(state) {
		names = append(names, record.Name)
	}
	return names
}

// foundInHistory returns each tool the search results in messages found, with
// the first search that did (Python's _found_in, tool_search.py:985-992).
func foundInHistory(history []messages.Message, searchToolName string) []LoadedToolRecord {
	var found []LoadedToolRecord
	seen := map[string]bool{}
	for _, message := range history {
		if message.Role != messages.RoleTool || message.Name != searchToolName {
			continue
		}
		for _, name := range artifactNames(message.Artifact) {
			if seen[name] {
				continue
			}
			seen[name] = true
			found = append(found, LoadedToolRecord{Name: name, ToolCallID: message.ToolCallID})
		}
	}
	return found
}

// artifactNames reads a ToolMessage artifact list of tool names, tolerating
// in-memory []string and checkpoint-decoded []any shapes.
func artifactNames(artifact any) []string {
	switch typed := artifact.(type) {
	case []string:
		return typed
	case []any:
		var names []string
		for _, item := range typed {
			if name, ok := item.(string); ok {
				names = append(names, name)
			}
		}
		return names
	default:
		return nil
	}
}

// SearchableToolsFn is the per-call lookup defining the ENTIRE searchable
// catalog (Python's SearchableToolsFn, tool_search.py:85-89). Its result
// replaces deferral flags and static entries; it may return tools not
// registered on the agent. Go has a single synchronous agent API, so there is
// no sync/async callable split (and no "async callable under the sync API"
// TypeError to raise — the Python tests exercising that have no analog here).
type SearchableToolsFn func(state map[string]any, runtime any) ([]tools.Tool, error)

// ToolSearchFormatFunc customizes model-visible search content from the ranked
// hits and loading mode (Python's `format_results`). Returning a string sets
// the ToolMessage content; returning a []any builds content blocks (strings
// become text blocks, maps become blocks). Returning an error fails the search
// tool call — Python's default formatter lets convert_to_openai_tool raise on
// an unconvertible tool (tool_search.py:389), which escapes the tool and fails
// the run; Go propagates the error the same way instead of silently truncating
// the result list.
type ToolSearchFormatFunc func(hits []SearchHit, loading string) (any, error)

// ToolSearchCatalog is one step's searchable tools by name, kept in catalog
// order (Python's dict preserves insertion order; Go needs the explicit
// order slice for deterministic native-mode appends and iteration).
type ToolSearchCatalog struct {
	names  []string
	byName map[string]tools.Tool
}

func newToolSearchCatalog(entries []tools.Tool) ToolSearchCatalog {
	catalog := ToolSearchCatalog{byName: map[string]tools.Tool{}}
	for _, tool := range entries {
		if tool == nil {
			continue
		}
		if _, exists := catalog.byName[tool.Name()]; !exists {
			catalog.names = append(catalog.names, tool.Name())
		}
		catalog.byName[tool.Name()] = tool
	}
	return catalog
}

// Names returns the catalog names in catalog order.
func (c ToolSearchCatalog) Names() []string {
	return slices.Clone(c.names)
}

// Tools returns the catalog tools in catalog order.
func (c ToolSearchCatalog) Tools() []tools.Tool {
	out := make([]tools.Tool, 0, len(c.names))
	for _, name := range c.names {
		out = append(out, c.byName[name])
	}
	return out
}

// Len returns the catalog size.
func (c ToolSearchCatalog) Len() int { return len(c.names) }

// Get looks a catalog tool up by name.
func (c ToolSearchCatalog) Get(name string) (tools.Tool, bool) {
	tool, ok := c.byName[name]
	return tool, ok
}

// Has reports whether name is in the catalog.
func (c ToolSearchCatalog) Has(name string) bool {
	_, ok := c.byName[name]
	return ok
}

// ToolSearchMiddleware lets the model search a tool catalog and load only the
// tools it finds (Python's ToolSearchMiddleware, tool_search.py:394-901).
// Searchable tools are hidden from the model until a search call returns them;
// loaded tools are never unloaded.
//
// With ToolSearchLoadingBind, loaded tools become ordinary tools appended to
// the tool list. With ToolSearchLoadingDispatch, the tool list never changes;
// the search result carries each found tool's schema and the model runs one
// through call_tool(name, arguments) — the call is recorded in state under the
// tool's own name, so approval, limits and tracing treat it as a direct call.
// With loading "" (search-only), the middleware only searches: no state
// writes, no call_tool. With ToolSearchLoadingNative, the provider searches on
// the server and no client search tools are registered.
//
// Experimental: the retriever signature may change (Python marks the suite
// @beta; the Go port warns via warnBetaMiddleware).
type ToolSearchMiddleware struct {
	// Loading is the resolved mode: "bind", "dispatch", "native", or ""
	// (search-only).
	Loading string
	// SearchToolName is the name the model calls to search.
	SearchToolName string
	// Retriever ranks searchable tools for client-side search (nil for
	// native mode).
	Retriever ToolRetriever
	// Tools are the client-mode tools this middleware registers (the search
	// tool plus call_tool in dispatch mode; empty for native).
	Tools []tools.Tool

	// PrepareRequestFn, when set, replaces the built-in request shaping for
	// BOTH modes — the Go form of overriding Python's prepare_request
	// (tool_search.py:805-827). It receives the request before tool search
	// changes it, this step's catalog, and the built-in implementation to
	// delegate to (Python's `super().prepare_request(...)`); an empty catalog
	// hides nothing and, for native, adds no provider search tool.
	PrepareRequestFn func(request ModelRequest, catalog ToolSearchCatalog, builtin func(ModelRequest, ToolSearchCatalog) (ModelRequest, error)) (ModelRequest, error)

	formatResults     ToolSearchFormatFunc
	searchDescription string // custom; empty selects the built-in per-mode description
	lookup            SearchableToolsFn
	staticNames       map[string]bool

	// observe* capture the wrapping request's tools and runtime for the
	// search-tool path. Python's search tool reads the agent registration via
	// ToolRuntime.tools and the graph runtime via get_runtime(); Go's tool
	// execution path (ToolCallRequest) carries neither, so the closest analog
	// is the latest model call's pre-filter tool list and its runtime value.
	mu              sync.Mutex
	registeredTools []tools.Tool
	lastRuntime     any
}

// ToolSearchOption configures NewToolSearchMiddleware.
type ToolSearchOption func(*toolSearchOptions)

type toolSearchOptions struct {
	retriever         ToolRetriever
	static            []any
	lookup            SearchableToolsFn
	loading           string
	loadingSet        bool
	searchOnly        bool
	formatResults     ToolSearchFormatFunc
	searchName        string
	searchDescription string
}

// WithToolSearchRetriever sets the retriever ranking searchable tools for
// client-side search. Defaults to a BM25ToolRetriever. Do not set for native
// mode.
func WithToolSearchRetriever(retriever ToolRetriever) ToolSearchOption {
	return func(o *toolSearchOptions) { o.retriever = retriever }
}

// WithSearchableTools names registered tools to make searchable (strings or
// tool values, Python's `searchable_tools` sequence form), in addition to
// tools whose extras set defer_loading.
func WithSearchableTools(entries ...any) ToolSearchOption {
	return func(o *toolSearchOptions) { o.static = append(o.static, entries...) }
}

// WithSearchableToolsFunc installs the per-call callable defining the ENTIRE
// catalog, ignoring deferral flags and static entries (Python's
// `searchable_tools` callable form, tool_search.py:425-428: the callable wins
// the precedence).
func WithSearchableToolsFunc(fn SearchableToolsFn) ToolSearchOption {
	return func(o *toolSearchOptions) { o.lookup = fn }
}

// WithToolSearchLoading sets the mode: "bind", "dispatch" or "native".
func WithToolSearchLoading(loading string) ToolSearchOption {
	return func(o *toolSearchOptions) { o.loading = loading; o.loadingSet = true }
}

// WithSearchOnly selects loading=None: only the search tool registers, the
// tool list never changes and nothing is written to state.
func WithSearchOnly() ToolSearchOption {
	return func(o *toolSearchOptions) { o.searchOnly = true }
}

// WithToolSearchFormatResults customizes model-visible search content.
func WithToolSearchFormatResults(fn ToolSearchFormatFunc) ToolSearchOption {
	return func(o *toolSearchOptions) { o.formatResults = fn }
}

// WithSearchToolName sets the name the model calls to search (Python's
// `search_tool_name`).
func WithSearchToolName(name string) ToolSearchOption {
	return func(o *toolSearchOptions) { o.searchName = name }
}

// WithSearchToolDescription sets the description shown to the model; unset
// selects the built-in description for the loading mode.
func WithSearchToolDescription(description string) ToolSearchOption {
	return func(o *toolSearchOptions) { o.searchDescription = description }
}

// NewToolSearchMiddleware builds the middleware. Validation mirrors Python's
// __init__ (tool_search.py:479-486): a retriever cannot combine with native
// mode, and the search tool cannot be named call_tool in dispatch mode.
func NewToolSearchMiddleware(opts ...ToolSearchOption) (*ToolSearchMiddleware, error) {
	options := toolSearchOptions{loading: ToolSearchLoadingBind}
	for _, opt := range opts {
		opt(&options)
	}
	if options.searchOnly {
		options.loading = ""
	}

	if options.loading == ToolSearchLoadingNative && options.retriever != nil {
		return nil, fmt.Errorf("A retriever cannot be specified with loading=%q; search is server-side.", ToolSearchLoadingNative) //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:480-482)
	}
	searchName := options.searchName
	if searchName == "" {
		searchName = ToolSearchDefaultName
	}
	if options.loading == ToolSearchLoadingDispatch && searchName == DispatchToolName {
		return nil, fmt.Errorf("search_tool_name cannot be '%s' in dispatch mode.", DispatchToolName) //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:483-485)
	}

	m := &ToolSearchMiddleware{
		Loading:           options.loading,
		SearchToolName:    searchName,
		formatResults:     options.formatResults,
		searchDescription: options.searchDescription,
		lookup:            options.lookup,
		staticNames:       map[string]bool{},
	}
	for _, entry := range options.static {
		if name, ok := entry.(string); ok {
			m.staticNames[name] = true
			continue
		}
		if tool, ok := asTool(entry); ok {
			m.staticNames[tool.Name()] = true
		}
	}

	if options.loading != ToolSearchLoadingNative {
		if options.retriever != nil {
			m.Retriever = options.retriever
		} else {
			m.Retriever = NewBM25ToolRetriever()
		}
		search, err := m.newSearchTool()
		if err != nil {
			return nil, err
		}
		m.Tools = append(m.Tools, search)
		if options.loading == ToolSearchLoadingDispatch {
			dispatch, err := m.newDispatchTool()
			if err != nil {
				return nil, err
			}
			m.Tools = append(m.Tools, dispatch)
		}
	}

	warnBetaMiddleware("ToolSearchMiddleware")
	return m, nil
}

// ProvidedTools implements ToolProvider: the search (and dispatch) tools are
// registered with the agent's ToolNode automatically (factory.py:1005).
func (m *ToolSearchMiddleware) ProvidedTools() []tools.Tool {
	return m.Tools
}

// StateSchema implements StateSchemaContributor: the loaded-tool record
// (Python's ToolSearchState.tool_search_loaded, a PrivateStateAttr with a
// keep-first reducer — see ToolSearchKeepFirst for the visibility divergence).
// Native mode declares nothing, mirroring Python's state_schema cast to
// AgentState for native (tool_search.py:496-498).
func (m *ToolSearchMiddleware) StateSchema() []StateField {
	if m.Loading == ToolSearchLoadingNative {
		return nil
	}
	return []StateField{{Name: ToolSearchLoadedStateKey, Reducer: ToolSearchKeepFirst}}
}

// ownToolShell wraps a middleware-owned tool so isOwnSearchTool can recognize
// it (Python marks its tools with metadata[_OWN_TOOL]; Go uses wrapper type
// identity so the marker never leaks into provider-forwarded extras).
type ownToolShell struct {
	tools.Func
}

func isOwnSearchTool(entry any) bool {
	_, ok := entry.(ownToolShell)
	return ok
}

// newSearchTool builds the registered search-tool shell. The real work runs
// through WrapToolCall's per-call binding (Go tools receive no runtime, so the
// middleware injects request state/IDs there — Python injects ToolRuntime).
func (m *ToolSearchMiddleware) newSearchTool() (tools.Tool, error) {
	shellFn := func(context.Context, map[string]any) (tools.Result, error) {
		return tools.Result{}, errors.New(m.SearchToolName + " must run inside an agent configured with ToolSearchMiddleware")
	}
	shellSchema := schema.Object(map[string]schema.Schema{
		"query": schema.String("Search query describing the capability you need."),
	}, "query")
	shell, err := tools.NewFunc(m.SearchToolName, m.searchToolDescription(), shellSchema, shellFn)
	if err != nil {
		return nil, err
	}
	return ownToolShell{Func: shell}, nil
}

// searchToolDescription resolves the model-visible description (Python
// tool_search.py:604-615).
func (m *ToolSearchMiddleware) searchToolDescription() string {
	if m.searchDescription != "" {
		return m.searchDescription
	}
	base := "Search for more tools by describing the capability you need. "
	switch m.Loading {
	case "":
		return base + "The result gives each found tool's name and input schema."
	case ToolSearchLoadingDispatch:
		return base + fmt.Sprintf("Run the tools it finds with %s(name, arguments).", DispatchToolName)
	default:
		return base + "Tools it finds become available on your next turn."
	}
}

// newDispatchTool builds the call_tool shell (Python's _dispatch_tool,
// tool_search.py:634-674). Valid dispatch calls are rewritten to direct calls
// before execution, so this tool only ever runs to reject a bad call; it
// surfaces the recorded problem as a tool error.
func (m *ToolSearchMiddleware) newDispatchTool() (tools.Tool, error) {
	shellFn := func(context.Context, map[string]any) (tools.Result, error) {
		return tools.Result{}, errors.New("The call could not be dispatched.") //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:645)
	}
	shellSchema := schema.Object(map[string]schema.Schema{
		"name": schema.String("Name of the tool to run, as " + m.SearchToolName + " returned it."),
		"arguments": schema.Schema{
			"type":        "object",
			"description": "The tool's arguments as an object.",
		},
	}, "name")
	shell, err := tools.NewFunc(DispatchToolName, m.dispatchDescription(), shellSchema, shellFn)
	if err != nil {
		return nil, err
	}
	return ownToolShell{Func: shell}, nil
}

func (m *ToolSearchMiddleware) dispatchDescription() string {
	return fmt.Sprintf("Run a tool found by %s. Pass the tool's name and its arguments as an object.", m.SearchToolName)
}

// observe captures the wrapping request's tools and runtime as the analog of
// Python's ToolRuntime.tools / get_runtime() for the search-tool path (see
// the field comments on ToolSearchMiddleware).
func (m *ToolSearchMiddleware) observe(request ModelRequest) {
	toolsList := make([]tools.Tool, 0, len(request.Tools))
	for _, entry := range request.Tools {
		if tool, ok := asTool(entry); ok && !isOwnSearchTool(entry) {
			toolsList = append(toolsList, tool)
		}
	}
	m.mu.Lock()
	m.registeredTools = toolsList
	m.lastRuntime = request.Runtime
	m.mu.Unlock()
}

func (m *ToolSearchMiddleware) registeredSnapshot() []tools.Tool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.registeredTools
}

// runtimeSnapshot returns the graph runtime value carried by the latest model
// request (Python's get_runtime(); the Go tool path has no runtime, so the
// wrapping model request supplies it).
func (m *ToolSearchMiddleware) runtimeSnapshot() any {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.lastRuntime
}

// suppliedTools returns the tools the searchable-tools callable gives for this
// step (Python's _supplied/_asupplied, tool_search.py:505-527).
func (m *ToolSearchMiddleware) suppliedTools(state map[string]any, runtime any) ([]tools.Tool, error) {
	if m.lookup == nil {
		return nil, nil
	}
	return m.lookup(state, runtime)
}

// stepCatalog returns the searchable tools for one step, by name (Python's
// _catalog, tool_search.py:529-549). With a callable, the catalog is exactly
// the supplied tools; without one, the entries matching a static name or
// carrying the defer_loading extras flag.
func (m *ToolSearchMiddleware) stepCatalog(entries []any, supplied []tools.Tool) (ToolSearchCatalog, error) {
	if m.lookup != nil {
		if err := m.validateOwnNamesTools(supplied); err != nil {
			return ToolSearchCatalog{}, err
		}
		return newToolSearchCatalog(supplied), nil
	}
	var found []tools.Tool
	for _, entry := range entries {
		tool, ok := asTool(entry)
		if !ok || isOwnSearchTool(entry) {
			continue
		}
		if !m.staticNames[tool.Name()] && !hasDeferExtra(tool) {
			continue
		}
		found = append(found, tool)
	}
	return newToolSearchCatalog(found), nil
}

// searchCatalog is the search-tool side of _tool_catalog (Python
// tool_search.py:551-562): static names must exist on the agent (the captured
// registration), and the catalog is computed from the registration or, with a
// callable, from the supplied tools for this step.
func (m *ToolSearchMiddleware) searchCatalog(state map[string]any) (ToolSearchCatalog, error) {
	registered := m.registeredSnapshot()
	if m.lookup != nil {
		supplied, err := m.lookup(state, m.runtimeSnapshot())
		if err != nil {
			return ToolSearchCatalog{}, err
		}
		if err := m.validateOwnNamesTools(supplied); err != nil {
			return ToolSearchCatalog{}, err
		}
		return newToolSearchCatalog(supplied), nil
	}
	var unknown []string
	for name := range m.staticNames {
		known := slices.ContainsFunc(registered, func(tool tools.Tool) bool { return tool.Name() == name })
		if !known {
			unknown = append(unknown, name)
		}
	}
	if len(unknown) > 0 {
		slices.Sort(unknown)
		return ToolSearchCatalog{}, fmt.Errorf(
			"ToolSearchMiddleware: searchable_tools references tool(s) the agent doesn't have: %s",
			strings.Join(unknown, ", "))
	}
	var found []tools.Tool
	for _, tool := range registered {
		if m.staticNames[tool.Name()] || hasDeferExtra(tool) {
			found = append(found, tool)
		}
	}
	return newToolSearchCatalog(found), nil
}

// hasDeferExtra reports whether the tool's extras set defer_loading true
// (Python: `(t.extras or {}).get(DEFER_LOADING) is True`).
func hasDeferExtra(tool tools.Tool) bool {
	flag, ok := tools.ExtrasOf(tool)[DeferLoadingExtra]
	return ok && flag == true
}

// validateOwnNames raises on a tool that shadows one of ours (Python's
// _validate, tool_search.py:740-750).
func (m *ToolSearchMiddleware) validateOwnNames(entries []any) error {
	return m.validateOwnNamesTools(toolValues(entries))
}

func (m *ToolSearchMiddleware) validateOwnNamesTools(candidates []tools.Tool) error {
	var shadowed []string
	for _, own := range m.Tools {
		for _, candidate := range candidates {
			if candidate.Name() == own.Name() && !isOwnSearchTool(candidate) {
				shadowed = append(shadowed, own.Name())
				break
			}
		}
	}
	if len(shadowed) == 0 {
		return nil
	}
	slices.Sort(shadowed)
	return fmt.Errorf("ToolSearchMiddleware reserves the tool name(s): %s", strings.Join(shadowed, ", "))
}

// toolValues extracts tool values from request entries (Python's
// `isinstance(t, BaseTool)` filters).
func toolValues(entries []any) []tools.Tool {
	var out []tools.Tool
	for _, entry := range entries {
		if tool, ok := asTool(entry); ok {
			out = append(out, tool)
		}
	}
	return out
}

// BeforeAgent reloads tools that earlier searches in the message history
// found (Python's before_agent, tool_search.py:829-847): a run that starts
// from copied messages, such as a forked subagent, has the search results but
// not the private record of what they loaded.
func (m *ToolSearchMiddleware) BeforeAgent(_ context.Context, state map[string]any) (map[string]any, error) {
	if m.Loading != ToolSearchLoadingBind && m.Loading != ToolSearchLoadingDispatch {
		return nil, nil
	}
	history, _ := state["messages"].([]messages.Message)
	loaded := loadedRecordMap(state[ToolSearchLoadedStateKey])
	var missing []LoadedToolRecord
	for _, record := range foundInHistory(history, m.SearchToolName) {
		if _, has := loaded[record.Name]; !has {
			missing = append(missing, record)
		}
	}
	if len(missing) == 0 {
		return nil, nil
	}
	return map[string]any{ToolSearchLoadedStateKey: missing}, nil
}

// BeforeModel rebuilds the loaded-tool record from the message history before
// every model call in bind/dispatch modes. Python writes the record from the
// search tool's Command in the same superstep; the Go tools node folds
// concurrent tool Commands last-write-wins on non-"messages" keys, so parallel
// searches would clobber each other's records there. Rebuilding from the
// committed search ToolMessages (each carrying its found names as the
// artifact) before the next request is shaped merges through the keep-first
// reducer instead, and doubles as the copied-history reload (BeforeAgent).
//
// Observable equivalence with Python: after N parallel tool_search calls in
// one superstep, the committed loaded set equals the UNION of the calls'
// found names, each name anchored to the FIRST search (in tool-result order,
// which is call order) that returned it — the same set Python's _keep_first
// reducer produces by setdefault-merging the per-call updates across the
// superstep, since tool results commit in call order. This pins the union
// across disjoint hits (TestParallelSearchesBothLoad) and per-name
// first-search-wins anchors on overlapping hits
// (TestParallelSearchesKeepFirstAnchorPerName).
func (m *ToolSearchMiddleware) BeforeModel(_ context.Context, state map[string]any) (map[string]any, error) {
	if m.Loading != ToolSearchLoadingBind && m.Loading != ToolSearchLoadingDispatch {
		return nil, nil
	}
	history, _ := state["messages"].([]messages.Message)
	loaded := loadedRecordList(state[ToolSearchLoadedStateKey])
	seen := make(map[string]bool, len(loaded))
	for _, record := range loaded {
		seen[record.Name] = true
	}
	merged := loaded
	var added bool
	for _, record := range foundInHistory(history, m.SearchToolName) {
		if !seen[record.Name] {
			seen[record.Name] = true
			merged = append(merged, record)
			added = true
		}
	}
	if !added {
		return nil, nil
	}
	// The FULL merged record is written (not just the missing slice — Python's
	// before_agent shape) because the model node applies BeforeModel updates to
	// its local request state by replacement, bypassing the registered reducer;
	// the reducer still guards the committed write.
	return map[string]any{ToolSearchLoadedStateKey: merged}, nil
}

// WrapModelCall hides unloaded searchable tools and shows loaded ones
// (Python's wrap_model_call, tool_search.py:849-860). Native mode passes the
// handler response through unchanged.
func (m *ToolSearchMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	m.observe(request)
	supplied, err := m.suppliedTools(request.State, request.Runtime)
	if err != nil {
		return ModelResponse{}, err
	}
	catalog, err := m.stepCatalog(request.Tools, supplied)
	if err != nil {
		return ModelResponse{}, err
	}
	prepared, err := m.PrepareRequest(request, catalog)
	if err != nil {
		return ModelResponse{}, err
	}
	response, err := handler(ctx, prepared)
	if err != nil {
		return ModelResponse{}, err
	}
	if m.Loading == ToolSearchLoadingNative {
		return response, nil
	}
	return m.recordDispatch(response, catalog), nil
}

// PrepareRequest shapes a model request for this step's searchable catalog
// (Python's public prepare_request hook, tool_search.py:805-827). Assign
// PrepareRequestFn to adjust the request or catalog before tool search shapes
// the request, then call the built-in (an empty catalog hides nothing and, for
// native, adds no provider search tool — the kill switch).
func (m *ToolSearchMiddleware) PrepareRequest(request ModelRequest, catalog ToolSearchCatalog) (ModelRequest, error) {
	if m.PrepareRequestFn != nil {
		builtin := func(req ModelRequest, cat ToolSearchCatalog) (ModelRequest, error) {
			if m.Loading == ToolSearchLoadingNative {
				return m.prepareNative(req, cat)
			}
			return m.prepareClient(req, cat)
		}
		return m.PrepareRequestFn(request, catalog, builtin)
	}
	if m.Loading == ToolSearchLoadingNative {
		return m.prepareNative(request, catalog)
	}
	return m.prepareClient(request, catalog)
}

// prepareClient hides catalog tools from the request and, in bind mode,
// re-appends loaded tools AFTER the remaining tools in found order with
// defer_loading stripped (Python's _prepare, tool_search.py:752-765).
func (m *ToolSearchMiddleware) prepareClient(request ModelRequest, catalog ToolSearchCatalog) (ModelRequest, error) {
	if err := m.validateOwnNamesTools(append(toolValues(request.Tools), catalog.Tools()...)); err != nil {
		return ModelRequest{}, err
	}
	kept := make([]any, 0, len(request.Tools))
	for _, entry := range request.Tools {
		tool, ok := asTool(entry)
		if !ok {
			kept = append(kept, entry)
			continue
		}
		if catalog.Has(tool.Name()) {
			continue
		}
		kept = append(kept, WithoutDefer(tool))
	}
	if m.Loading == ToolSearchLoadingBind {
		for _, name := range loadedNames(request.State) {
			if tool, ok := catalog.Get(name); ok {
				kept = append(kept, WithoutDefer(tool))
			}
		}
	}
	return request.Override(WithTools(kept), WithMessages(m.modelMessages(request.Messages)))
}

// prepareNative defers catalog tools and appends the provider search spec
// (Python's _prepare_native, tool_search.py:783-803). Catalog tools present on
// the request get defer_loading merged; non-catalog tools get it stripped;
// catalog tools absent from the request are appended deferred; the provider
// search spec is appended only when the catalog is non-empty (an empty catalog
// is the kill switch that passes through on any provider).
func (m *ToolSearchMiddleware) prepareNative(request ModelRequest, catalog ToolSearchCatalog) (ModelRequest, error) {
	if err := m.validateOwnNames(request.Tools); err != nil {
		return ModelRequest{}, err
	}
	nameSet := map[string]bool{}
	for _, name := range catalog.Names() {
		nameSet[name] = true
	}
	present := map[string]bool{}
	nextTools := make([]any, 0, len(request.Tools)+catalog.Len()+1)
	for _, entry := range request.Tools {
		tool, ok := asTool(entry)
		if !ok {
			nextTools = append(nextTools, entry)
			continue
		}
		if isOwnSearchTool(entry) {
			continue
		}
		present[tool.Name()] = true
		if catalog.Has(tool.Name()) {
			nextTools = append(nextTools, DeferToolIfNeeded(tool, nameSet))
			continue
		}
		nextTools = append(nextTools, WithoutDefer(tool))
	}
	for _, tool := range catalog.Tools() {
		if !present[tool.Name()] {
			nextTools = append(nextTools, DeferToolIfNeeded(tool, nameSet))
		}
	}
	if catalog.Len() > 0 {
		spec, err := m.nativeSpec(request)
		if err != nil {
			return ModelRequest{}, err
		}
		nextTools = append(nextTools, ServerToolSearchSpec{Spec: cloneAnyMap(spec)})
	}
	return request.Override(WithTools(nextTools), WithMessages(m.modelMessages(request.Messages)))
}

// ServerToolSearchSpec carries a provider-native tool search descriptor on a
// model request (Python appends the raw dict _SERVER_TOOL_SEARCH_TOOLS[provider];
// the Go model node requires core/tools.Tool values on a request, so the
// descriptor wraps one — integrations serialize Spec onto the wire).
type ServerToolSearchSpec struct {
	Spec map[string]any
}

// Name returns the descriptor's name field, or the default descriptor name.
func (s ServerToolSearchSpec) Name() string {
	if name, ok := s.Spec["name"].(string); ok {
		return name
	}
	return "tool_search"
}

// Description describes the descriptor for text renderings.
func (s ServerToolSearchSpec) Description() string {
	return "Provider-native tool search descriptor (executed server-side)."
}

// ArgsSchema returns an empty object schema (the descriptor is not callable).
func (s ServerToolSearchSpec) ArgsSchema() schema.Schema { return schema.Object(nil) }

// Invoke always errors: a provider-native search tool never executes locally.
func (s ServerToolSearchSpec) Invoke(context.Context, map[string]any) (tools.Result, error) {
	return tools.Result{}, fmt.Errorf("provider-native tool search is executed by the provider")
}

// nativeSpec resolves the provider search descriptor (Python's
// _native_provider, tool_search.py:772-781). Unsupported providers error only
// when called — the caller guarantees a non-empty catalog.
func (m *ToolSearchMiddleware) nativeSpec(request ModelRequest) (map[string]any, error) {
	provider := GetModelProvider(request.Model, request.Runtime)
	spec, ok := ServerToolSearchTools[provider]
	if !ok {
		supported := make([]string, 0, len(ServerToolSearchTools))
		for name := range ServerToolSearchTools {
			supported = append(supported, name)
		}
		slices.Sort(supported)
		return nil, fmt.Errorf( //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:776-780)
			"ToolSearchMiddleware requires a provider with server-side tool search for loading=%q; got %q. Supported providers: %s.",
			ToolSearchLoadingNative, provider, strings.Join(supported, ", "))
	}
	return spec, nil
}

// modelMessages strips the dispatch bookkeeping from what the model sees and,
// in dispatch mode, shows past direct calls as their original call_tool form
// (Python's _model_messages, tool_search.py:767-770).
func (m *ToolSearchMiddleware) modelMessages(history []messages.Message) []messages.Message {
	if m.Loading == ToolSearchLoadingDispatch {
		history = toDispatchCalls(history)
	}
	out := make([]messages.Message, len(history))
	for i, message := range history {
		out[i] = withoutSearchMetadata(message)
	}
	return out
}

// dispatchMetadataList reads a metadata list of tool-call IDs, tolerating
// checkpoint-decoded []any.
func dispatchMetadataList(value any) []string {
	switch typed := value.(type) {
	case []string:
		return typed
	case []any:
		var out []string
		for _, item := range typed {
			if id, ok := item.(string); ok {
				out = append(out, id)
			}
		}
		return out
	default:
		return nil
	}
}

// toDispatchCalls shows the model only its original dispatch calls as
// call_tool calls (Python's _to_dispatch_calls, tool_search.py:719-738):
// past direct calls whose IDs were dispatched are rewritten, matching
// ToolMessages renamed.
func toDispatchCalls(history []messages.Message) []messages.Message {
	restored := make([]messages.Message, len(history))
	dispatched := map[string]bool{}
	for i, message := range history {
		if message.Role == messages.RoleAI {
			for _, id := range dispatchMetadataList(message.ResponseMetadata[dispatchMetadataKey]) {
				dispatched[id] = true
			}
			restored[i] = rewriteToolCalls(message, func(call messages.ToolCall) (messages.ToolCall, bool) {
				if !dispatched[call.ID] {
					return call, false
				}
				args := map[string]any{"name": call.Name, "arguments": call.Args}
				return messages.ToolCall{ID: call.ID, Name: DispatchToolName, Args: args}, true
			})
			continue
		}
		if message.Role == messages.RoleTool && dispatched[message.ToolCallID] {
			message.Name = DispatchToolName
		}
		restored[i] = message
	}
	return restored
}

// withoutSearchMetadata drops the dispatch bookkeeping keys from an assistant
// message (Python's _without_search_metadata, tool_search.py:913-920).
func withoutSearchMetadata(message messages.Message) messages.Message {
	if message.Role != messages.RoleAI {
		return message
	}
	_, hasDispatched := message.ResponseMetadata[dispatchMetadataKey]
	_, hasErrors := message.ResponseMetadata[dispatchErrorsMetadataKey]
	if !hasDispatched && !hasErrors {
		return message
	}
	stripped := map[string]any{}
	for key, value := range message.ResponseMetadata {
		if key != dispatchMetadataKey && key != dispatchErrorsMetadataKey {
			stripped[key] = value
		}
	}
	message.ResponseMetadata = stripped
	return message
}

// rewrittenCall is one dispatch translation to mirror into content blocks.
type rewrittenCall struct {
	name string
	args map[string]any
}

// rewriteToolCalls applies change to a message's tool calls and mirrors the
// rewrites into tool-call content blocks (Python's _with_calls +
// _with_call_block, tool_search.py:951-982).
func rewriteToolCalls(message messages.Message, change func(messages.ToolCall) (messages.ToolCall, bool)) messages.Message {
	if len(message.ToolCalls) == 0 {
		return message
	}
	calls := append([]messages.ToolCall(nil), message.ToolCalls...)
	changed := map[string]rewrittenCall{}
	for i, call := range calls {
		next, rewritten := change(call)
		if !rewritten {
			continue
		}
		calls[i] = next
		if call.ID != "" {
			changed[call.ID] = rewrittenCall{name: next.Name, args: next.Args}
		}
	}
	if len(changed) == 0 {
		return message
	}
	if len(message.ContentBlocks) > 0 {
		blocks := append([]messages.ContentBlock(nil), message.ContentBlocks...)
		for i, block := range blocks {
			callBlock, ok := block.(messages.ToolCallBlock)
			if !ok {
				continue
			}
			if update, match := changed[callBlock.ID]; match {
				callBlock.Name = update.name
				callBlock.Args = update.args
				blocks[i] = callBlock
			}
		}
		message.ContentBlocks = blocks
	}
	message.ToolCalls = calls
	return message
}

// recordDispatch translates dispatch calls in the model response and keeps the
// IDs needed to replay them (Python's _record_calls, tool_search.py:676-717).
func (m *ToolSearchMiddleware) recordDispatch(response ModelResponse, catalog ToolSearchCatalog) ModelResponse {
	result := append([]messages.Message(nil), response.Result...)
	for i, message := range result {
		if message.Role != messages.RoleAI || m.Loading != ToolSearchLoadingDispatch {
			continue
		}
		metadata := cloneAnyMap(message.ResponseMetadata)
		var dispatched []string
		errorsMap := map[string]string{}
		changed := map[string]rewrittenCall{}

		for _, call := range message.ToolCalls {
			if call.Name != DispatchToolName || call.ID == "" {
				continue
			}
			var name any
			if call.Args != nil {
				name = call.Args["name"]
			}
			arguments := asJSONObject(call.Args["arguments"])
			problem, rejected := m.dispatchProblem(name, arguments, catalog)
			if rejected {
				errorsMap[call.ID] = problem
				continue
			}
			nameString, _ := name.(string)
			args, _ := arguments.(map[string]any)
			dispatched = append(dispatched, call.ID)
			changed[call.ID] = rewrittenCall{name: nameString, args: args}
		}
		if len(changed) > 0 {
			message = rewriteToolCalls(message, func(c messages.ToolCall) (messages.ToolCall, bool) {
				update, match := changed[c.ID]
				if !match || c.Name != DispatchToolName {
					return c, false
				}
				return messages.ToolCall{ID: c.ID, Name: update.name, Args: update.args}, true
			})
		}
		if len(dispatched) > 0 {
			metadata[dispatchMetadataKey] = dispatched
		}
		if len(errorsMap) > 0 {
			metadata[dispatchErrorsMetadataKey] = errorsMap
		}
		if len(dispatched) > 0 || len(errorsMap) > 0 {
			message.ResponseMetadata = metadata
		}
		result[i] = message
	}
	response.Result = result
	return response
}

// dispatchProblem returns why call_tool(name, arguments) can't run, or false
// if it can (Python's _dispatch_problem, tool_search.py:618-632). Any
// searchable tool can run, found or not: the model may have learned its name
// and schema elsewhere, and hiding a tool does not block it.
func (m *ToolSearchMiddleware) dispatchProblem(name, arguments any, catalog ToolSearchCatalog) (string, bool) {
	nameString, ok := name.(string)
	if !ok || strings.TrimSpace(nameString) == "" {
		return fmt.Sprintf("Pass the exact `name` %s returned.", m.SearchToolName), true
	}
	if !catalog.Has(nameString) {
		return fmt.Sprintf("No tool named '%s'. Use %s to find tools.", nameString, m.SearchToolName), true
	}
	args, ok := arguments.(map[string]any)
	if !ok {
		return "`arguments` must be an object of the tool's arguments.", true
	}
	tool, _ := catalog.Get(nameString)
	return schemaProblem(tool, args)
}

// schemaProblem checks arguments against a JSON-schema tool, which the tool
// node doesn't validate (Python's _schema_problem, tool_search.py:933-948).
func schemaProblem(tool tools.Tool, args map[string]any) (string, bool) {
	sch := tool.ArgsSchema()
	if len(sch) == 0 {
		return "", false
	}
	var missing []string
	switch required := sch["required"].(type) {
	case []string:
		for _, key := range required {
			if _, present := args[key]; !present {
				missing = append(missing, key)
			}
		}
	case []any:
		for _, item := range required {
			key, _ := item.(string)
			if _, present := args[key]; !present && key != "" {
				missing = append(missing, key)
			}
		}
	}
	if len(missing) > 0 {
		parameters, _ := json.Marshal(sch)
		return fmt.Sprintf("Missing required argument(s) for %s: %s. Its parameters: %s",
			tool.Name(), strings.Join(missing, ", "), string(parameters)), true
	}
	properties, _ := sch["properties"].(map[string]any)
	var unknown []string
	for key := range args {
		if _, known := properties[key]; !known {
			unknown = append(unknown, key)
		}
	}
	if len(unknown) > 0 && sch["additionalProperties"] == false {
		slices.Sort(unknown)
		return fmt.Sprintf("Unknown argument(s) for %s: %s.", tool.Name(), strings.Join(unknown, ", ")), true
	}
	return "", false
}

// asJSONObject parses arguments when a model sent the object as a JSON string
// (Python's _as_object, tool_search.py:923-930).
func asJSONObject(arguments any) any {
	switch typed := arguments.(type) {
	case nil:
		return map[string]any{}
	case string:
		if typed == "" {
			return map[string]any{}
		}
		var parsed any
		if err := json.Unmarshal([]byte(typed), &parsed); err == nil {
			return parsed
		}
		return typed
	default:
		return arguments
	}
}

// callingMessageMetadata finds the response metadata of the assistant message
// containing the given tool call (Python's _calling_message_metadata,
// tool_search.py:904-910).
func callingMessageMetadata(history []messages.Message, toolCallID string) map[string]any {
	for i := len(history) - 1; i >= 0; i-- {
		message := history[i]
		if message.Role != messages.RoleAI {
			continue
		}
		if slices.ContainsFunc(message.ToolCalls, func(call messages.ToolCall) bool { return call.ID == toolCallID }) {
			return message.ResponseMetadata
		}
	}
	return map[string]any{}
}

// WrapToolCall binds the per-call search/dispatch tools (Go's form of Python's
// ToolRuntime injection) and marks the executed tool's trace when the call
// came through dispatch (Python's wrap_tool_call, tool_search.py:887-901).
func (m *ToolSearchMiddleware) WrapToolCall(ctx context.Context, request ToolCallRequest, handler ToolHandler) (messages.Message, error) {
	switch {
	case request.ToolCall.Name == m.SearchToolName:
		return m.runSearchCall(ctx, request, handler)
	case m.Loading == ToolSearchLoadingDispatch && request.ToolCall.Name == DispatchToolName:
		return handler(ctx, request.Override(WithTool(m.bindDispatchTool(request))))
	default:
		return handler(ctx, m.markDispatch(request))
	}
}

// runSearchCall binds the state/ID-aware search tool and restores any
// block-form content onto the node-derived message (Python's Command carries
// a ToolMessage whose content may be a block list; the Go Command channel
// cannot carry messages, so the wrapper re-attaches the blocks). The artifact
// rides the tool Result directly.
func (m *ToolSearchMiddleware) runSearchCall(ctx context.Context, request ToolCallRequest, handler ToolHandler) (messages.Message, error) {
	var formatted any
	bound := m.bindSearchTool(request, &formatted)
	message, err := handler(ctx, request.Override(WithTool(bound)))
	if err != nil {
		return message, err
	}
	switch content := formatted.(type) {
	case string:
		message.Content = content
	case []any:
		blocks := make([]messages.ContentBlock, 0, len(content))
		for _, item := range content {
			switch block := item.(type) {
			case string:
				blocks = append(blocks, messages.TextBlock{Text: block})
			case messages.ContentBlock:
				blocks = append(blocks, block)
			case map[string]any:
				if text, ok := block["text"].(string); ok && block["type"] == "text" {
					blocks = append(blocks, messages.TextBlock{Text: text})
					continue
				}
				blocks = append(blocks, messages.NonStandardContentBlock{
					Type:  fmt.Sprintf("%v", block["type"]),
					Value: block,
				})
			}
		}
		message.ContentBlocks = blocks
	}
	return message, nil
}

// bindSearchTool builds the search tool for one call, closing over the
// request's state, call ID and the captured graph runtime. The found names
// ride the Result artifact (the node attaches them to the ToolMessage); the
// loaded-record state write happens in BeforeModel (see below), so parallel
// searches merge through the reducer instead of competing Command writes.
func (m *ToolSearchMiddleware) bindSearchTool(request ToolCallRequest, formatted *any) tools.Tool {
	state := request.State
	fn := func(ctx context.Context, input map[string]any) (tools.Result, error) {
		query, _ := input["query"].(string)
		catalog, err := m.searchCatalog(state)
		if err != nil {
			// A catalog error is a configuration failure, not a model error:
			// propagate so the run fails (Python's ValueError from the search
			// tool escapes the tool node).
			return tools.Result{}, &agenttools.UnhandledToolError{Err: err}
		}
		hits, err := m.Retriever.Retrieve(ctx, query, catalog.Tools(), m.runtimeSnapshot())
		if err != nil {
			return tools.Result{}, &agenttools.UnhandledToolError{Err: err}
		}
		names := make([]string, 0, len(hits))
		for _, hit := range hits {
			names = append(names, hit.Tool.Name())
		}
		// The formatter runs EXACTLY ONCE per search call (Python invokes
		// self._format_results once, tool_search.py:570-576): both the
		// block-form content attached by runSearchCall and the plain-string
		// ToolMessage content project from this single result, so an impure
		// (e.g. stateful) formatter cannot make Content diverge from
		// ContentBlocks.
		formattedContent, ferr := m.formatContent(hits)
		if ferr != nil {
			return tools.Result{}, &agenttools.UnhandledToolError{Err: ferr}
		}
		*formatted = formattedContent
		return tools.Result{Content: m.formatContentString(formattedContent), Artifact: names}, nil
	}
	fnSchema := schema.Object(map[string]schema.Schema{
		"query": schema.String("Search query describing the capability you need."),
	}, "query")
	fnTool, err := tools.NewFunc(m.SearchToolName, m.searchToolDescription(), fnSchema, fn)
	if err != nil {
		return failingTool{err: err}
	}
	return fnTool
}

// bindDispatchTool builds call_tool for one call: it surfaces the recorded
// problem (or a recomputed one) as a tool error (Python's reject(),
// tool_search.py:635-646: `errors.get(tool_call_id) or _dispatch_problem(...)`).
func (m *ToolSearchMiddleware) bindDispatchTool(request ToolCallRequest) tools.Tool {
	state := request.State
	callID := request.ToolCall.ID
	fn := func(ctx context.Context, input map[string]any) (tools.Result, error) {
		catalog, err := m.searchCatalog(state)
		if err != nil {
			return tools.Result{}, &agenttools.UnhandledToolError{Err: err}
		}
		history, _ := state["messages"].([]messages.Message)
		problem, rejected := recordedDispatchProblem(history, callID)
		if !rejected {
			problem, rejected = m.dispatchProblem(input["name"], asJSONObject(input["arguments"]), catalog)
		}
		if !rejected {
			problem = "The call could not be dispatched."
		}
		return tools.Result{}, errors.New(problem)
	}
	fnSchema := schema.Object(map[string]schema.Schema{
		"name": schema.String("Name of the tool to run, as " + m.SearchToolName + " returned it."),
		"arguments": schema.Schema{
			"type":        "object",
			"description": "The tool's arguments as an object.",
		},
	}, "name")
	fnTool, err := tools.NewFunc(DispatchToolName, m.dispatchDescription(), fnSchema, fn)
	if err != nil {
		return failingTool{err: err}
	}
	return fnTool
}

// recordedDispatchProblem reads the problem recorded for a rejected dispatch
// call on its assistant message (Python's
// `_calling_message_metadata(runtime).get(_DISPATCH_ERRORS_KEY, {})`,
// tolerating checkpoint-decoded map shapes).
func recordedDispatchProblem(history []messages.Message, callID string) (string, bool) {
	recorded := callingMessageMetadata(history, callID)[dispatchErrorsMetadataKey]
	switch typed := recorded.(type) {
	case map[string]string:
		if problem, ok := typed[callID]; ok && problem != "" {
			return problem, true
		}
	case map[string]any:
		if problem, ok := typed[callID].(string); ok && problem != "" {
			return problem, true
		}
	}
	return "", false
}

// failingTool is a placeholder for a tool that failed to construct; it always
// errors (unreachable with the fixed schemas above).
type failingTool struct{ err error }

func (t failingTool) Name() string              { return "invalid" }
func (t failingTool) Description() string       { return "" }
func (t failingTool) ArgsSchema() schema.Schema { return nil }
func (t failingTool) Invoke(context.Context, map[string]any) (tools.Result, error) {
	return tools.Result{}, t.err
}

// markDispatch stamps ls_dispatched_via onto the executed tool when the call
// came through dispatch (Python's _mark_dispatch, tool_search.py:875-885,
// which checks the calling assistant message's recorded dispatched IDs).
// Python stamps tool.metadata; Go carries the stamp in the tool's passthrough
// extras via a view, merging with existing keys.
func (m *ToolSearchMiddleware) markDispatch(request ToolCallRequest) ToolCallRequest {
	if m.Loading != ToolSearchLoadingDispatch || request.Tool == nil {
		return request
	}
	history, _ := request.State["messages"].([]messages.Message)
	dispatched := dispatchMetadataList(callingMessageMetadata(history, request.ToolCall.ID)[dispatchMetadataKey])
	if !slices.Contains(dispatched, request.ToolCall.ID) {
		return request
	}
	extras := map[string]any{}
	for key, value := range tools.ExtrasOf(request.Tool) {
		extras[key] = value
	}
	extras["ls_dispatched_via"] = DispatchToolName
	return request.Override(WithTool(toolWithExtras(request.Tool, extras)))
}

// formatContent formats search results for the model (Python's
// _format_tool_search_results via the format_results hook): a string or a
// content-block list. An error from the formatter propagates (Python's
// convert_to_openai_tool raises inside the default formatter).
func (m *ToolSearchMiddleware) formatContent(hits []SearchHit) (any, error) {
	formatter := m.formatResults
	if formatter == nil {
		formatter = DefaultFormatToolSearchResults
	}
	return formatter(hits, m.Loading)
}

// formatContentString projects an ALREADY-FORMATTED search result (the single
// formatContent call's value — the formatter itself is never re-invoked here)
// to the plain-text form the tools node derives its ToolMessage content from.
func (m *ToolSearchMiddleware) formatContentString(formatted any) string {
	switch typed := formatted.(type) {
	case string:
		return typed
	case []any:
		var parts []string
		for _, item := range typed {
			switch block := item.(type) {
			case string:
				parts = append(parts, block)
			case messages.TextBlock:
				parts = append(parts, block.Text)
			default:
				parts = append(parts, fmt.Sprintf("%v", item))
			}
		}
		return strings.Join(parts, "")
	default:
		return fmt.Sprintf("%v", formatted)
	}
}

// DefaultFormatToolSearchResults is the default tool search layout (Python's
// _format_tool_search_results, tool_search.py:372-391). A custom
// ToolSearchFormatFunc can build on it. An unconvertible hit fails the format
// (and thereby the search call): Python's convert_to_openai_tool raises on
// such a tool (tool_search.py:389), so the error propagates instead of
// silently truncating the result list the model sees.
func DefaultFormatToolSearchResults(hits []SearchHit, loading string) (any, error) {
	if len(hits) == 0 {
		return "No matching tools. Try other words.", nil
	}
	if loading == ToolSearchLoadingBind {
		lines := make([]string, 0, len(hits))
		for _, hit := range hits {
			lines = append(lines, fmt.Sprintf("- %s: %s", hit.Tool.Name(), hit.Tool.Description()))
		}
		return "Found tools, now available to call:\n" + strings.Join(lines, "\n") + searchAgainTail, nil
	}
	specs := make([]map[string]any, 0, len(hits))
	for _, hit := range hits {
		fn, err := tools.ToFunctionSpec(hit.Tool)
		if err != nil {
			return nil, fmt.Errorf("tool_search: formatting result for tool %q: %w", hit.Tool.Name(), err)
		}
		specs = append(specs, map[string]any{
			"name":        fn.Name,
			"description": fn.Description,
			"parameters":  map[string]any(fn.Parameters),
		})
	}
	run := ""
	if loading == ToolSearchLoadingDispatch {
		run = fmt.Sprintf(". Run one with %s(name, arguments)", DispatchToolName)
	}
	encoded, err := json.MarshalIndent(specs, "", " ")
	if err != nil {
		encoded = []byte("[]")
	}
	return fmt.Sprintf("Found tools%s:\n", run) + string(encoded) + searchAgainTail, nil
}
