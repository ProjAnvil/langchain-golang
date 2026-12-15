package middleware_test

// Agent-level integration tests for client-side tool search, ported from
// libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/
// test_tool_search.py (langchain 1.6.0, PRs #42055 #42056 #42057 #42208
// #42213 #42248). Lives in package middleware_test so it can import
// langchain/agents (an internal package middleware test importing agents
// would cycle). Async-API variants of upstream tests are descoped: the Go
// port exposes a single synchronous agent API.

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
	"github.com/projanvil/langchain-golang/langgraph/runtime"
)

// ---- Fixtures (test_tool_search.py:55-121) ----

// newCatalogTool builds a typed test tool.
func newCatalogTool(t *testing.T, name, description string, argName string, extras map[string]any, run func(map[string]any) string) coretools.Func {
	t.Helper()
	tool, err := coretools.NewFunc(name, description,
		schema.Object(map[string]schema.Schema{argName: schema.String("")}, argName),
		func(_ context.Context, input map[string]any) (coretools.Result, error) {
			return coretools.Result{Content: run(input)}, nil
		})
	if err != nil {
		t.Fatalf("new tool %s: %v", name, err)
	}
	if extras != nil {
		tool = tool.WithExtras(extras)
	}
	return tool
}

func tsWeather(t *testing.T) coretools.Tool {
	t.Helper()
	return newCatalogTool(t, "get_weather", "Get the weather for a city.", "city", nil,
		func(input map[string]any) string { return "Sunny in " + input["city"].(string) })
}

func tsRefund(t *testing.T) coretools.Func {
	t.Helper()
	return newCatalogTool(t, "refund_order", "Refund a customer's order.", "order_id",
		map[string]any{"defer_loading": true},
		func(input map[string]any) string { return "Refunded " + input["order_id"].(string) })
}

func tsCompensation(t *testing.T) coretools.Tool {
	t.Helper()
	return newCatalogTool(t, "get_compensation", "Return an employee's annual pay.", "employee_id",
		map[string]any{"defer_loading": true},
		func(input map[string]any) string { return "Pay for " + input["employee_id"].(string) })
}

func tsInvoices(t *testing.T) coretools.Tool {
	t.Helper()
	return newCatalogTool(t, "list_invoices", "List invoices for a customer.", "customer_id", nil,
		func(input map[string]any) string { return "Invoices for " + input["customer_id"].(string) })
}

func tsTimeOff(t *testing.T) coretools.Tool {
	t.Helper()
	return newCatalogTool(t, "book_time_off", "Book paid time off.", "days",
		map[string]any{"defer_loading": true},
		func(input map[string]any) string { return fmt.Sprintf("Booked %v days", input["days"]) })
}

// ---- Fake model (Python's FakeToolCallingModel) ----

// sequenceModel consumes one response per model call, in order, WITHOUT the
// per-bind copy that language.FakeChatModel makes (every bind would restart
// the sequence at zero). Modeled on the agents package test fake. The
// trailing empty turn ends the loop like Python's
// `FakeToolCallingModel(tool_calls=[*calls, []])`.
type sequenceModel struct {
	mu          sync.Mutex
	responses   []messages.Message
	idx         int
	invocations [][]messages.Message
}

func (m *sequenceModel) Invoke(ctx context.Context, input []messages.Message, _ ...runnables.Option) (messages.Message, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.invocations = append(m.invocations, append([]messages.Message(nil), input...))
	// Python's FakeToolCallingModel cycles its response list
	// (tests/unit_tests/agents/model.py:46); the trailing empty turn ends the
	// agent loop before a cycle completes.
	if len(m.responses) == 0 {
		return messages.AI(""), nil
	}
	resp := m.responses[m.idx%len(m.responses)]
	m.idx++
	return resp, nil
}

func (m *sequenceModel) Batch(ctx context.Context, inputs [][]messages.Message, opts ...runnables.Option) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i, in := range inputs {
		var err error
		out[i], err = m.Invoke(ctx, in, opts...)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *sequenceModel) Stream(context.Context, []messages.Message, ...runnables.Option) (runnables.Stream[messages.Message], error) {
	return nil, fmt.Errorf("sequenceModel: streaming not supported")
}

func (m *sequenceModel) InputSchema() schema.Schema { return schema.Object(map[string]schema.Schema{}) }
func (m *sequenceModel) OutputSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{})
}

func (m *sequenceModel) BindTools(boundTools []coretools.Tool) (language.ChatModel, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m, nil
}

func (m *sequenceModel) Capabilities() language.ChatModelCapabilities {
	return language.ChatModelCapabilities{ToolCalling: true}
}

// newFakeModel returns a tool-calling fake consuming one response per model
// call (Python's FakeToolCallingModel).
func newFakeModel(turns ...[]messages.ToolCall) *sequenceModel {
	responses := make([]messages.Message, 0, len(turns))
	for _, turn := range turns {
		responses = append(responses, messages.Message{
			Role:      messages.RoleAI,
			ToolCalls: turn,
		})
	}
	return &sequenceModel{responses: responses}
}

func searchCall(name, id, query string) messages.ToolCall {
	return messages.ToolCall{ID: id, Name: name, Args: map[string]any{"query": query}}
}

func toolCall(name, id string, args map[string]any) messages.ToolCall {
	return messages.ToolCall{ID: id, Name: name, Args: args}
}

func dispatchCall(name, id string, args map[string]any) messages.ToolCall {
	return messages.ToolCall{ID: id, Name: "call_tool", Args: map[string]any{"name": name, "arguments": args}}
}

// ---- Spy middleware ----

// toolsSeen records the tool names each model call is sent, innermost in the
// stack (Python's ToolsSeen, test_tool_search.py:79-103).
type toolsSeen struct {
	mu         sync.Mutex
	calls      [][]string
	boundTools [][]coretools.Tool
}

func (m *toolsSeen) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	m.mu.Lock()
	var names []string
	var bound []coretools.Tool
	for _, entry := range request.Tools {
		if tool, ok := entry.(coretools.Tool); ok {
			names = append(names, tool.Name())
			bound = append(bound, tool)
		}
	}
	m.calls = append(m.calls, names)
	m.boundTools = append(m.boundTools, bound)
	m.mu.Unlock()
	return handler(ctx, request)
}

// messagesSeen records the tools, tool-call names and tool-result names each
// model call is sent, innermost (Python's MessagesSeen, test_tool_search.py:510-528).
type messagesSeen struct {
	calls     [][]string
	results   [][]string
	toolNames [][]string
}

func (m *messagesSeen) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	var names, callNames, resultNames []string
	for _, entry := range request.Tools {
		if tool, ok := entry.(coretools.Tool); ok {
			names = append(names, tool.Name())
		}
	}
	for _, message := range request.Messages {
		if message.Role == messages.RoleAI {
			for _, call := range message.ToolCalls {
				callNames = append(callNames, call.Name)
			}
		}
		if message.Role == messages.RoleTool {
			resultNames = append(resultNames, message.Name)
		}
	}
	m.toolNames = append(m.toolNames, names)
	m.calls = append(m.calls, callNames)
	m.results = append(m.results, resultNames)
	return handler(ctx, request)
}

// requestsSeen records every model request (Python's RequestsSeen,
// test_tool_search.py:1248-1263).
type requestsSeen struct {
	mu       sync.Mutex
	requests []middleware.ModelRequest
}

func (m *requestsSeen) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	m.mu.Lock()
	m.requests = append(m.requests, request)
	m.mu.Unlock()
	return handler(ctx, request)
}

// dropTool drops a named tool from every request it sees (Python's
// DropInvoices/DropRefunds helpers). The Go port places it AFTER (inside) the
// search middleware: Go captures the agent registration at the search
// middleware's wrap layer (Python reads the registration via ToolRuntime.tools,
// which outer-middleware filtering cannot touch), so dropping INSIDE preserves
// the upstream semantics that a static searchable tool missing from one
// request is tolerated and still searchable.
type dropTool struct{ name string }

func (m *dropTool) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	var kept []any
	for _, entry := range request.Tools {
		if tool, ok := entry.(coretools.Tool); ok && tool.Name() == m.name {
			continue
		}
		kept = append(kept, entry)
	}
	next, err := request.Override(middleware.WithTools(kept))
	if err != nil {
		return middleware.ModelResponse{}, err
	}
	return handler(ctx, next)
}

// ---- State helpers ----

func stateMessages(values map[string]any) []messages.Message {
	msgs, _ := values["messages"].([]messages.Message)
	return msgs
}

func toolReplies(values map[string]any) map[string]messages.Message {
	replies := map[string]messages.Message{}
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleTool {
			replies[message.Name] = message
		}
	}
	return replies
}

// ---- bind mode ----

// TestSearchableToolsStayHiddenUntilFound ports
// test_searchable_tools_stay_hidden_until_found (PR #42055).
func TestSearchableToolsStayHiddenUntilFound(t *testing.T) {
	seen := &toolsSeen{}
	search, err := middleware.NewToolSearchMiddleware(middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()))
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{toolCall("refund_order", "c1", map[string]any{"order_id": "42"})},
		[]messages.ToolCall{toolCall("get_weather", "c2", map[string]any{"city": "Paris"})},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	first, afterSearch, later, last := seen.calls[0], seen.calls[1], seen.calls[2], seen.calls[3]
	if containsString(first, "refund_order") || containsString(first, "get_compensation") {
		t.Fatalf("searchable tools must stay hidden on the first call: %v", first)
	}
	if !containsString(first, "tool_search") {
		t.Fatalf("expected tool_search on the first call: %v", first)
	}
	if !containsString(afterSearch, "refund_order") {
		t.Fatalf("expected refund_order loaded after the search: %v", afterSearch)
	}
	if containsString(afterSearch, "get_compensation") {
		t.Fatalf("get_compensation must stay hidden: %v", afterSearch)
	}
	// A turn that finds nothing new sends the same tool list as the turn before.
	if !reflect.DeepEqual(later, afterSearch) || !reflect.DeepEqual(last, afterSearch) {
		t.Fatalf("later calls must match: %v %v %v", afterSearch, later, last)
	}
	found := false
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleTool && message.Content == "Refunded 42" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected the refund to run, got %#v", stateMessages(values))
	}
}

// TestLoadedToolsAreSentWithoutDeferLoading ports
// test_loaded_tools_are_sent_without_defer_loading (PR #42055).
func TestLoadedToolsAreSentWithoutDeferLoading(t *testing.T) {
	var mu sync.Mutex
	var sent []map[string]any
	extrasSpy := spyMiddleware(func(request middleware.ModelRequest) {
		for _, entry := range request.Tools {
			if tool, ok := entry.(coretools.Tool); ok && tool.Name() == "refund_order" {
				mu.Lock()
				sent = append(sent, map[string]any{"name": tool.Name(), "extras": coretools.ExtrasOf(tool)})
				mu.Unlock()
			}
		}
	})
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsRefund(t)},
		agents.WithAgentMiddleware(search, extrasSpy))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(sent) != 1 {
		t.Fatalf("expected one recorded refund_order binding, got %#v", sent)
	}
	extras, _ := sent[0]["extras"].(map[string]any)
	if len(extras) != 0 {
		t.Fatalf("loaded tools must be sent without defer_loading, got %#v", sent[0])
	}
}

// spyMiddleware adapts an observer into a WrapModelCall middleware.
func spyMiddleware(observe func(middleware.ModelRequest)) interface {
	WrapModelCall(context.Context, middleware.ModelRequest, middleware.ModelHandler) (middleware.ModelResponse, error)
} {
	return observerMiddleware{observe: observe}
}

type observerMiddleware struct{ observe func(middleware.ModelRequest) }

func (m observerMiddleware) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	m.observe(request)
	return handler(ctx, request)
}

// TestParallelSearchesBothLoad ports test_parallel_searches_both_load
// (PR #42055).
func TestParallelSearchesBothLoad(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{
			searchCall("tool_search", "s1", "refund order"),
			searchCall("tool_search", "s2", "annual pay"),
		},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("two things")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	second := seen.calls[1]
	if !containsString(second, "refund_order") || !containsString(second, "get_compensation") {
		t.Fatalf("both parallel searches must load: %v", second)
	}
}

// TestParallelSearchesKeepFirstAnchorPerName pins the per-name precedence of
// parallel searches (Python's _keep_first, tool_search.py:122-127, merged
// across one superstep's per-call updates): when two parallel searches BOTH
// return a tool, its anchor stays the first search's tool_call_id, and the
// loaded set is the union of both calls' hits in found order. Go commits the
// same set via the BeforeModel rebuild — see the BeforeModel comment for the
// observable-equivalence claim.
func TestParallelSearchesKeepFirstAnchorPerName(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{
			searchCall("tool_search", "s1", "refund"),
			searchCall("tool_search", "s2", "annual pay refund"),
		},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("two things")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	// s1 "refund" hits only refund_order; s2 also hits it via its name plus
	// get_compensation via its description — an overlapping union.
	if !containsString(seen.calls[1], "refund_order") || !containsString(seen.calls[1], "get_compensation") {
		t.Fatalf("the union of both parallel searches must load: %v", seen.calls[1])
	}

	// Per-name anchors: refund_order keeps s1 (the first search that returned
	// it), get_compensation anchors to s2; records stay in found order.
	raw, ok := values[middleware.ToolSearchLoadedStateKey]
	if !ok {
		t.Fatalf("expected a committed loaded record, got %#v", values)
	}
	records, ok := raw.([]middleware.LoadedToolRecord)
	if !ok {
		t.Fatalf("loaded record type mismatch: %T", raw)
	}
	want := []middleware.LoadedToolRecord{
		{Name: "refund_order", ToolCallID: "s1"},
		{Name: "get_compensation", ToolCallID: "s2"},
	}
	if !reflect.DeepEqual(records, want) {
		t.Fatalf("first-search-wins anchors mismatch: %#v", records)
	}
}

// TestSearchableToolsByName ports test_searchable_tools_by_name (PR #42055).
func TestSearchableToolsByName(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchableTools("list_invoices"))
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if containsString(seen.calls[0], "list_invoices") {
		t.Fatalf("named searchable tool must be hidden: %v", seen.calls[0])
	}
	if !containsString(seen.calls[0], "get_weather") {
		t.Fatalf("unregistered tools must stay visible: %v", seen.calls[0])
	}
}

// TestNoMatchSaysSo ports test_no_match_says_so (PR #42055).
func TestNoMatchSaysSo(t *testing.T) {
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "zzzz")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("x")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply, ok := toolReplies(values)["tool_search"]
	if !ok || !strings.HasPrefix(reply.Content, "No matching tools") {
		t.Fatalf("expected no-match message, got %#v", reply)
	}
}

// TestToolsFoundInCopiedHistoryAreLoaded ports
// test_tools_found_in_copied_history_are_loaded (PR #42055): BeforeAgent
// rebuilds the loaded set from history ToolMessages so a forked thread keeps
// its tools.
func TestToolsFoundInCopiedHistoryAreLoaded(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	ai := messages.AI("")
	ai.ToolCalls = []messages.ToolCall{searchCall("tool_search", "s1", "refund")}
	history := []messages.Message{
		messages.Human("refund 42"),
		ai,
		foundToolMessage(t, "s1", "tool_search", []any{"refund_order"}),
		messages.Human("go on"),
	}
	if _, err := agent.InvokeWithState(t.Context(), history); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !containsString(seen.calls[0], "refund_order") {
		t.Fatalf("history-found tool must be loaded: %v", seen.calls[0])
	}
	if containsString(seen.calls[0], "get_compensation") {
		t.Fatalf("unfound tools must stay hidden: %v", seen.calls[0])
	}
}

// foundToolMessage builds a search ToolMessage carrying an artifact name list.
func foundToolMessage(t *testing.T, callID, name string, artifact any) messages.Message {
	t.Helper()
	message := messages.Tool(callID, "Found tools")
	message.Name = name
	message.Artifact = artifact
	return message
}

// TestLoadedToolsAreAppendedInTheOrderFound ports
// test_loaded_tools_are_appended_in_the_order_found (PR #42055).
func TestLoadedToolsAreAppendedInTheOrderFound(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "annual pay")},
		[]messages.ToolCall{searchCall("tool_search", "s2", "refund_order")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("pay, then refund")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	alwaysOn := seen.calls[0]
	if !reflect.DeepEqual(seen.calls[1], append(append([]string{}, alwaysOn...), "get_compensation")) {
		t.Fatalf("first load must append exactly one tool: %v vs %v", seen.calls[1], alwaysOn)
	}
	if !reflect.DeepEqual(seen.calls[2][:len(seen.calls[1])], seen.calls[1]) {
		t.Fatalf("loaded tools must keep their position: %v vs %v", seen.calls[2], seen.calls[1])
	}
	if !containsString(seen.calls[2][len(seen.calls[1]):], "refund_order") {
		t.Fatalf("second load must append after the first: %v", seen.calls[2])
	}
}

// TestAToolNamedLikeTheSearchToolIsRejected ports
// test_a_tool_named_like_the_search_tool_is_rejected (PR #42055).
func TestAToolNamedLikeTheSearchToolIsRejected(t *testing.T) {
	shadow := newCatalogTool(t, "tool_search", "A user tool that reuses the reserved name.", "query", nil,
		func(input map[string]any) string { return input["query"].(string) })
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), shadow},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	_, err = agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "reserves the tool name") {
		t.Fatalf("expected reserved-name error, got %v", err)
	}
}

// TestUnknownSearchableToolNameIsRejected ports
// test_unknown_searchable_tool_name_is_rejected (PR #42055): a static name
// missing from the agent fails the search loudly.
func TestUnknownSearchableToolNameIsRejected(t *testing.T) {
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchableTools("no_such_tool"))
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	_, err = agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "no_such_tool") {
		t.Fatalf("expected unknown-tool error, got %v", err)
	}
}

// TestASearchableToolRemovedFromOneRequestIsNotAnError ports
// test_a_searchable_tool_removed_from_one_request_is_not_an_error (PR
// #42055). The Go drop helper sits INSIDE the search middleware (see dropTool).
func TestASearchableToolRemovedFromOneRequestIsNotAnError(t *testing.T) {
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchableTools("list_invoices"))
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, &dropTool{name: "list_invoices"}))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	msgs := stateMessages(values)
	if len(msgs) == 0 || msgs[len(msgs)-1].Role != messages.RoleAI {
		t.Fatalf("expected a clean AI finish, got %#v", msgs)
	}
}

// TestAStaticToolRemovedFromTheRequestIsNotBound ports
// test_a_static_tool_removed_from_the_request_is_not_bound (PR #42048),
// parametrized over the name and object entry forms.
func TestAStaticToolRemovedFromTheRequestIsNotBound(t *testing.T) {
	for _, entry := range []any{"refund_order", tsRefund(t)} {
		t.Run(fmt.Sprintf("entry_%T", entry), func(t *testing.T) {
			seen := &toolsSeen{}
			search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchableTools(entry))
			agent, err := agents.CreateAgent(newFakeModel(
				[]messages.ToolCall{searchCall("tool_search", "s1", "refund order")},
				[]messages.ToolCall{},
			), []coretools.Tool{tsWeather(t), tsRefund(t)},
				agents.WithAgentMiddleware(search, &dropTool{name: "refund_order"}, seen))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}
			if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")}); err != nil {
				t.Fatalf("invoke: %v", err)
			}
			want := []string{"tool_search", "get_weather"}
			if len(seen.calls) != 2 || !reflect.DeepEqual(seen.calls[0], want) || !reflect.DeepEqual(seen.calls[1], want) {
				t.Fatalf("expected %v on both calls, got %#v", want, seen.calls)
			}
		})
	}
}

// TestRequestOnlyDeferFlagHidesToolWithoutMakingItSearchable ports
// test_request_only_defer_flag_hides_tool_without_making_it_searchable (PR
// #42048). Go adaptation note: Python injects extras["defer_loading"] from an
// OUTER middleware, and the search-side catalog reads the unflagged agent
// registration (ToolRuntime.tools), so the flag hides without making the tool
// searchable. Go captures the registration at the search middleware's wrap
// layer and cannot distinguish a request-injected flag from a registered one,
// so the helper below sits INSIDE the search middleware: it flags AND drops
// the tool from the post-search request, which is the model-visible effect of
// the request-only flag, while the search-side catalog stays clean — both
// upstream assertions (hidden on every call; not searchable) hold.
func TestRequestOnlyDeferFlagHidesToolWithoutMakingItSearchable(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware()
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "invoices")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsInvoices(t)},
		agents.WithAgentMiddleware(search, &deferFlagMiddleware{}, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("invoices")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	for i, names := range seen.calls {
		if containsString(names, "list_invoices") {
			t.Fatalf("defer-flagged tool must be hidden (call %d): %v", i, names)
		}
	}
	reply := toolReplies(values)["tool_search"]
	if names := artifactNamesOf(reply); len(names) != 0 {
		t.Fatalf("a request-only flag must not make the tool searchable, got %#v", names)
	}
}

// deferFlagMiddleware stands in for Python's DeferInvoices helper: it injects
// extras["defer_loading"] onto list_invoices for the model request and hides
// the tool from the post-search request (see the test comment for the Go
// placement rationale).
type deferFlagMiddleware struct{}

func (m *deferFlagMiddleware) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	var tools []any
	for _, entry := range request.Tools {
		if tool, ok := entry.(coretools.Tool); ok && tool.Name() == "list_invoices" {
			if fn, isFunc := tool.(coretools.Func); isFunc {
				tool = fn.WithExtras(map[string]any{"defer_loading": true})
			}
			continue // the flagged tool is not sent to the model
		}
		tools = append(tools, entry)
	}
	next, err := request.Override(middleware.WithTools(tools))
	if err != nil {
		return middleware.ModelResponse{}, err
	}
	return handler(ctx, next)
}

func artifactNamesOf(message messages.Message) []string {
	switch typed := message.Artifact.(type) {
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

// TestAgentSearchesWithEmbeddings ports test_agent_searches_with_embeddings
// (PR #42056): an EmbeddingToolRetriever powers an agent search end to end.
func TestAgentSearchesWithEmbeddings(t *testing.T) {
	seen := &toolsSeen{}
	retriever, err := middleware.NewEmbeddingToolRetriever(
		middleware.WithEmbeddingModel(newAgentConceptEmbeddings()), middleware.WithEmbeddingK(1))
	if err != nil {
		t.Fatalf("new retriever: %v", err)
	}
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithToolSearchRetriever(retriever))
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "what does Jane earn")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("Jane's pay")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !containsString(seen.calls[1], "get_compensation") {
		t.Fatalf("embedding search must load get_compensation: %v", seen.calls[1])
	}
	if containsString(seen.calls[1], "refund_order") {
		t.Fatalf("refund_order must stay hidden: %v", seen.calls[1])
	}
	// The artifact keeps the found tool NAMES on the embedding retrieval path
	// (Python's aretrieve test pins reply.artifact == [names], and BeforeModel's
	// history reload reads exactly this artifact).
	reply := toolReplies(values)["tool_search"]
	if names := artifactNamesOf(reply); len(names) != 1 || names[0] != "get_compensation" {
		t.Fatalf("artifact must keep tool names, got %#v", names)
	}
}

// agentConceptEmbeddings mirrors the internal conceptEmbeddings fixture for
// the external test package (Python's ConceptEmbeddings): concept-count
// vectors so paraphrases land near each other.
type agentConceptEmbeddings struct {
	concepts [][]string
}

func newAgentConceptEmbeddings() *agentConceptEmbeddings {
	return &agentConceptEmbeddings{concepts: [][]string{
		{"pay", "salary", "earn", "compensation"},
		{"refund", "money back", "return"},
		{"weather", "rain", "sunny"},
		{"invoice", "bill"},
	}}
}

func (e *agentConceptEmbeddings) vector(text string) []float64 {
	lowered := strings.ToLower(text)
	out := make([]float64, len(e.concepts))
	for i, words := range e.concepts {
		for _, word := range words {
			if strings.Contains(lowered, word) {
				out[i]++
			}
		}
		out[i] += 0.01
	}
	return out
}

func (e *agentConceptEmbeddings) EmbedDocuments(_ context.Context, texts []string) ([][]float64, error) {
	vectors := make([][]float64, 0, len(texts))
	for _, text := range texts {
		vectors = append(vectors, e.vector(text))
	}
	return vectors, nil
}

func (e *agentConceptEmbeddings) EmbedQuery(_ context.Context, text string) ([]float64, error) {
	return e.vector(text), nil
}

// ---- dispatch mode ----

// newDispatchAgent ports the _dispatch_agent fixture (test_tool_search.py:536-547).
func newDispatchAgent(t *testing.T, turns [][]messages.ToolCall, extra ...any) (*agents.Agent, *messagesSeen) {
	t.Helper()
	seen := &messagesSeen{}
	search, err := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
	)
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	mws := append(append([]any{}, extra...), search, seen)
	agent, err := agents.CreateAgent(newFakeModel(append(turns, []messages.ToolCall{})...),
		[]coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(mws...))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	return agent, seen
}

// TestDispatchRunsAFoundToolWithAFixedToolList ports
// test_dispatch_runs_a_found_tool_with_a_fixed_tool_list (PR #42057).
func TestDispatchRunsAFoundToolWithAFixedToolList(t *testing.T) {
	agent, seen := newDispatchAgent(t, [][]messages.ToolCall{
		{searchCall("tool_search", "s1", "refund")},
		{dispatchCall("refund_order", "c1", map[string]any{"order_id": "42"})},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !reflect.DeepEqual(seen.toolNames[0], seen.toolNames[1]) || !reflect.DeepEqual(seen.toolNames[1], seen.toolNames[2]) {
		t.Fatalf("the tool list must never change: %#v", seen.toolNames)
	}
	if containsString(seen.toolNames[2], "refund_order") {
		t.Fatalf("dispatch mode must not bind the found tool: %v", seen.toolNames[2])
	}
	if !containsString(seen.toolNames[0], "call_tool") {
		t.Fatalf("expected call_tool on the first call: %v", seen.toolNames[0])
	}
	// State records the call under the tool's own name.
	refund, ok := toolReplies(values)["refund_order"]
	if !ok || refund.Content != "Refunded 42" {
		t.Fatalf("expected refund_order reply, got %#v", toolReplies(values))
	}
	var stateCalls []string
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleAI {
			for _, call := range message.ToolCalls {
				stateCalls = append(stateCalls, call.Name)
			}
		}
	}
	if !reflect.DeepEqual(stateCalls, []string{"tool_search", "refund_order"}) {
		t.Fatalf("state must record the real tool call: %v", stateCalls)
	}
	// The model is shown its own call as it made it.
	if !reflect.DeepEqual(seen.calls[2], []string{"tool_search", "call_tool"}) {
		t.Fatalf("history must replay call_tool: %v", seen.calls[2])
	}
	if !reflect.DeepEqual(seen.results[2], []string{"tool_search", "call_tool"}) {
		t.Fatalf("tool results must be renamed for the model: %v", seen.results[2])
	}
}

// TestDispatchSearchResultCarriesSchemas ports
// test_dispatch_search_result_carries_schemas (PR #42057).
func TestDispatchSearchResultCarriesSchemas(t *testing.T) {
	agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
		{searchCall("tool_search", "s1", "refund")},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply, ok := toolReplies(values)["tool_search"]
	if !ok {
		t.Fatalf("expected a search reply, got %#v", toolReplies(values))
	}
	if !strings.Contains(reply.Content, `"order_id"`) || !strings.Contains(reply.Content, "call_tool(name, arguments)") {
		t.Fatalf("expected schemas and the run hint, got %q", reply.Content)
	}
}

// TestDispatchRunsASearchableToolTheModelLearnedOfWithoutASearch ports
// test_dispatch_runs_a_searchable_tool_the_model_learned_of_without_a_search
// (PR #42057).
func TestDispatchRunsASearchableToolTheModelLearnedOfWithoutASearch(t *testing.T) {
	agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
		{dispatchCall("refund_order", "c1", map[string]any{"order_id": "42"})},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply, ok := toolReplies(values)["refund_order"]
	if !ok || reply.Content != "Refunded 42" {
		t.Fatalf("expected a direct refund, got %#v", toolReplies(values))
	}
}

// TestDispatchChecksArgumentsOfAToolNoSearchReturned ports
// test_dispatch_checks_arguments_of_a_tool_no_search_returned (PR #42057).
func TestDispatchChecksArgumentsOfAToolNoSearchReturned(t *testing.T) {
	agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
		{dispatchCall("refund_order", "c1", map[string]any{"wrong": "42"})},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply, ok := toolReplies(values)["call_tool"]
	if !ok || !isErrorToolMessage(reply) || !strings.Contains(reply.Content, "order_id") {
		t.Fatalf("expected an argument error naming order_id, got %#v", toolReplies(values))
	}
}

// TestDispatchRejectsAnUnknownTool ports test_dispatch_rejects_an_unknown_tool
// (PR #42057).
func TestDispatchRejectsAnUnknownTool(t *testing.T) {
	agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
		{dispatchCall("delete_everything", "c1", nil)},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("x")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply, ok := toolReplies(values)["call_tool"]
	if !ok || !isErrorToolMessage(reply) || !strings.Contains(reply.Content, "No tool named 'delete_everything'") {
		t.Fatalf("expected unknown-tool rejection, got %#v", toolReplies(values))
	}
}

// isErrorToolMessage reads the Go carrier of Python's ToolMessage(status="error").
func isErrorToolMessage(message messages.Message) bool {
	status, _ := message.ResponseMetadata["status"].(string)
	return status == "error"
}

// TestDispatchRequiresAToolName ports test_dispatch_requires_a_tool_name
// (PR #42057), adapted to the Go validation messages: an absent name fails
// the schema check in the tool node ("Field required" upstream), a nil name
// fails the dispatcher's exact-name check (pydantic's "valid string" upstream),
// and blank names fail the exact-name check.
func TestDispatchRequiresAToolName(t *testing.T) {
	cases := []struct {
		name     string
		args     map[string]any
		contains string
	}{
		{"missing", map[string]any{}, "missing required field"},
		{"nil", map[string]any{"name": nil}, "Pass the exact `name`"},
		{"empty", map[string]any{"name": ""}, "tool_search returned"},
		{"blank", map[string]any{"name": "  "}, "tool_search returned"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
				{messages.ToolCall{ID: "c1", Name: "call_tool", Args: tt.args}},
			})
			values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("x")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			reply, ok := toolReplies(values)["call_tool"]
			if !ok || !isErrorToolMessage(reply) || !strings.Contains(reply.Content, tt.contains) {
				t.Fatalf("expected %q error, got %#v", tt.contains, toolReplies(values))
			}
		})
	}
}

// TestDispatchChecksJSONSchemaTools ports test_dispatch_checks_json_schema_tools
// (PR #42057): dict-schema tools are checked against required keys and
// additionalProperties at dispatch time.
func TestDispatchChecksJSONSchemaTools(t *testing.T) {
	lookupSchema := schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"ticket_id": map[string]any{"type": "string"},
		},
		"required":             []string{"ticket_id"},
		"additionalProperties": false,
	}
	lookupRaw, err := coretools.NewFunc("lookup_ticket", "Look up a support ticket.", lookupSchema,
		func(_ context.Context, input map[string]any) (coretools.Result, error) {
			return coretools.Result{Content: fmt.Sprintf("got %v", input)}, nil
		})
	if err != nil {
		t.Fatalf("new lookup tool: %v", err)
	}
	lookup := lookupRaw.WithExtras(map[string]any{"defer_loading": true})

	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
	)
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "support ticket")},
		[]messages.ToolCall{dispatchCall("lookup_ticket", "c1", map[string]any{"id": "7"})},
		[]messages.ToolCall{dispatchCall("lookup_ticket", "c2", map[string]any{"ticket_id": "7"})},
		[]messages.ToolCall{},
	), []coretools.Tool{lookup},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("ticket 7")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	var replies []messages.Message
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleTool {
			replies = append(replies, message)
		}
	}
	if len(replies) != 3 {
		t.Fatalf("expected 3 tool replies, got %#v", replies)
	}
	if !strings.Contains(replies[1].Content, "Missing required argument(s) for lookup_ticket: ticket_id") {
		t.Fatalf("expected missing-required rejection, got %q", replies[1].Content)
	}
	parameters := strings.SplitN(replies[1].Content, "Its parameters: ", 2)[1]
	// The tools node wraps tool errors as "Error: <problem>\n Please fix your
	// mistakes." — strip the suffix before parsing the JSON parameters.
	parameters = strings.TrimSuffix(parameters, "\n Please fix your mistakes.")
	var decoded map[string]any
	if err := json.Unmarshal([]byte(parameters), &decoded); err != nil {
		t.Fatalf("parameters json: %v", err)
	}
	// The marshaled parameters round-trip to the tool's schema.
	wantRequired, _ := lookupSchema["required"].([]string)
	decodedRequired := []string{}
	for _, item := range decoded["required"].([]any) {
		decodedRequired = append(decodedRequired, item.(string))
	}
	if !reflect.DeepEqual(decodedRequired, wantRequired) {
		t.Fatalf("schema round-trip mismatch: %#v", decoded)
	}
	if !strings.Contains(replies[2].Content, "ticket_id") || replies[2].Content == "" {
		t.Fatalf("expected the valid dispatch to run, got %q", replies[2].Content)
	}
}

// TestDispatchReportsBadArgumentsFromTypedTools ports
// test_dispatch_reports_bad_arguments_from_typed_tools (PR #42057).
func TestDispatchReportsBadArgumentsFromTypedTools(t *testing.T) {
	agent, _ := newDispatchAgent(t, [][]messages.ToolCall{
		{searchCall("tool_search", "s1", "refund")},
		{dispatchCall("refund_order", "c1", map[string]any{"wrong": "42"})},
	})
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund 42")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	var replies []messages.Message
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleTool {
			replies = append(replies, message)
		}
	}
	if len(replies) < 2 || !isErrorToolMessage(replies[1]) || !strings.Contains(replies[1].Content, "order_id") {
		t.Fatalf("expected a typed-argument error, got %#v", replies)
	}
}

// TestDispatchCallTriggersApprovalForTheRealTool ports
// test_dispatch_call_triggers_approval_for_the_real_tool (PR #42057): HITL
// sees the rewritten direct call, not call_tool.
func TestDispatchCallTriggersApprovalForTheRealTool(t *testing.T) {
	seen := &messagesSeen{}
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
	)
	hitl := middleware.NewInterruptHumanInTheLoopMiddleware(map[string]middleware.InterruptConfig{
		"refund_order": {AllowedDecisions: []middleware.DecisionType{middleware.DecisionApprove}},
	})
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{dispatchCall("refund_order", "c1", map[string]any{"order_id": "42"})},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(hitl, search, seen),
		agents.WithAgentCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, interrupts, err := agent.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("refund 42")}, graphpkg.Options{ThreadID: "t"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(interrupts) != 1 {
		t.Fatalf("expected exactly one pending interrupt, got %+v", interrupts)
	}
	request, err := middleware.HITLRequestFromInterrupt(interrupts[0])
	if err != nil {
		t.Fatalf("decode interrupt: %v", err)
	}
	if len(request.ActionRequests) != 1 || request.ActionRequests[0].Name != "refund_order" {
		t.Fatalf("approval must name the real tool: %#v", request.ActionRequests)
	}
	if !reflect.DeepEqual(request.ActionRequests[0].Args, map[string]any{"order_id": "42"}) {
		t.Fatalf("approval args mismatch: %#v", request.ActionRequests[0].Args)
	}
	for _, message := range stateMessages(values) {
		if message.Role == messages.RoleTool && message.Name == "refund_order" {
			t.Fatalf("the tool must not run before approval: %#v", stateMessages(values))
		}
	}
}

// TestSearchOnlyNeverChangesTheToolList ports
// test_search_only_never_changes_the_tool_list (PR #42057).
func TestSearchOnlyNeverChangesTheToolList(t *testing.T) {
	seen := &messagesSeen{}
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchOnly(),
	)
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{searchCall("tool_search", "s2", "annual pay")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(search, seen),
		agents.WithAgentCheckpointer(checkpoint.NewMemorySaver()))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	config := graphpkg.Options{ThreadID: "t"}
	if _, _, err := agent.InvokeWithStateOptions(t.Context(), []messages.Message{messages.Human("refund 42")}, config); err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	// A second run on the thread starts from history that holds search results.
	if _, _, err := agent.InvokeWithStateOptions(t.Context(), []messages.Message{messages.Human("and again")}, config); err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	first := seen.toolNames[0]
	for _, names := range seen.toolNames {
		if !reflect.DeepEqual(names, first) {
			t.Fatalf("search-only must never change the tool list: %#v", seen.toolNames)
		}
	}
	if len(first) != 2 || !containsString(first, "get_weather") || !containsString(first, "tool_search") {
		t.Fatalf("expected [get_weather tool_search] plus ordering-independent equality, got %v", first)
	}
	// No state is written in search-only mode.
	values, _, err := agent.InvokeWithStateOptions(t.Context(), []messages.Message{messages.Human("again")}, config)
	if err != nil {
		t.Fatalf("state invoke: %v", err)
	}
	if _, has := values[middleware.ToolSearchLoadedStateKey]; has {
		t.Fatalf("search-only must not write state, got %#v", values[middleware.ToolSearchLoadedStateKey])
	}
}

// TestSearchOnlyResultCarriesSchemasAndNoWayToRunThem ports
// test_search_only_result_carries_schemas_and_no_way_to_run_them (PR #42057).
func TestSearchOnlyResultCarriesSchemasAndNoWayToRunThem(t *testing.T) {
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchOnly(),
	)
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply := toolReplies(values)["tool_search"]
	if !strings.Contains(reply.Content, `"name": "refund_order"`) || !strings.Contains(reply.Content, `"order_id"`) {
		t.Fatalf("expected full schemas, got %q", reply.Content)
	}
	if strings.Contains(reply.Content, "call_tool") {
		t.Fatalf("search-only must not hint at call_tool, got %q", reply.Content)
	}
}

// ---- per-user catalogs ----

// userContext is the per-user context (Python's User dataclass,
// test_tool_search.py:765-768).
type userContext struct {
	tools   []coretools.Tool
	blocked map[string]bool
}

// userToolsCatalog defines the entire catalog from the run context (Python's
// user_tools, test_tool_search.py:771-773).
func userToolsCatalog(_ map[string]any, rt any) ([]coretools.Tool, error) {
	graphRuntime, ok := rt.(runtime.Runtime)
	if !ok {
		return nil, fmt.Errorf("expected the graph runtime, got %T", rt)
	}
	value, _ := runtime.ValueFromRuntime(graphRuntime, "user")
	user, ok := value.(*userContext)
	if !ok {
		return nil, fmt.Errorf("expected user context, got %#v", value)
	}
	var out []coretools.Tool
	for _, tool := range user.tools {
		if !user.blocked[tool.Name()] {
			out = append(out, tool)
		}
	}
	return out, nil
}

// userToolsMiddleware gates model requests and runs nonregistered tools for
// the current user (Python's UserTools, test_tool_search.py:776-811). The Go
// tool-call path carries no runtime, so the middleware captures it from the
// last model call of the run (single-threaded per run; a documented harness
// simplification).
type userToolsMiddleware struct {
	mu      sync.Mutex
	runtime any
}

func (m *userToolsMiddleware) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	m.mu.Lock()
	m.runtime = request.Runtime
	m.mu.Unlock()
	next, err := request.Override(middleware.WithTools(m.visibleTools(request)))
	if err != nil {
		return middleware.ModelResponse{}, err
	}
	return handler(ctx, next)
}

func (m *userToolsMiddleware) visibleTools(request middleware.ModelRequest) []any {
	user := m.user()
	if user == nil {
		return request.Tools
	}
	var kept []any
	for _, entry := range request.Tools {
		if tool, ok := entry.(coretools.Tool); ok && user.blocked[tool.Name()] {
			continue
		}
		kept = append(kept, entry)
	}
	return kept
}

func (m *userToolsMiddleware) user() *userContext {
	m.mu.Lock()
	rt := m.runtime
	m.mu.Unlock()
	graphRuntime, ok := rt.(runtime.Runtime)
	if !ok {
		return nil
	}
	value, _ := runtime.ValueFromRuntime(graphRuntime, "user")
	user, _ := value.(*userContext)
	return user
}

func (m *userToolsMiddleware) WrapToolCall(ctx context.Context, request middleware.ToolCallRequest, handler middleware.ToolHandler) (messages.Message, error) {
	user := m.user()
	if user != nil {
		for _, tool := range user.tools {
			if !user.blocked[tool.Name()] && tool.Name() == request.ToolCall.Name {
				request = request.Override(middleware.WithTool(tool))
				break
			}
		}
	}
	return handler(ctx, request)
}

// TestSearchFindsAndRunsAToolTheUserHas ports
// test_search_finds_and_runs_a_tool_the_user_has (PR #42048), parametrized
// over bind, dispatch and search-only.
func TestSearchFindsAndRunsAToolTheUserHas(t *testing.T) {
	for _, loading := range []string{middleware.ToolSearchLoadingBind, middleware.ToolSearchLoadingDispatch, ""} {
		t.Run(loadingOr(loading), func(t *testing.T) {
			seen := &toolsSeen{}
			opts := []middleware.ToolSearchOption{
				middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
				middleware.WithSearchableToolsFunc(userToolsCatalog),
			}
			if loading == "" {
				opts = append(opts, middleware.WithSearchOnly())
			} else {
				opts = append(opts, middleware.WithToolSearchLoading(loading))
			}
			search, err := middleware.NewToolSearchMiddleware(opts...)
			if err != nil {
				t.Fatalf("new search: %v", err)
			}
			// Python appends " employee annual pay" to the search query so BM25
			// ranks book_time_off over the deferred refund tool.
			firstTurn := []messages.ToolCall{searchCall("tool_search", "s1", "time off refund order employee annual pay")}
			dispatch := loading == middleware.ToolSearchLoadingDispatch
			var secondTurn []messages.ToolCall
			if dispatch {
				secondTurn = []messages.ToolCall{dispatchCall("book_time_off", "c1", map[string]any{"days": 2})}
			} else {
				secondTurn = []messages.ToolCall{toolCall("book_time_off", "c1", map[string]any{"days": 2})}
			}
			users := &userToolsMiddleware{}
			agent, err := agents.CreateAgent(newFakeModel(firstTurn, secondTurn, []messages.ToolCall{}),
				[]coretools.Tool{tsRefund(t), tsTimeOff(t), tsCompensation(t)},
				agents.WithAgentMiddleware(users, search, seen),
				agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}
			ctx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{
				tools:   []coretools.Tool{tsTimeOff(t), tsRefund(t)},
				blocked: map[string]bool{"refund_order": true},
			}})
			values, err := agent.InvokeWithState(ctx, []messages.Message{messages.Human("two days off")})
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}

			replies := toolReplies(values)
			searchReply, ok := replies["tool_search"]
			if !ok {
				t.Fatalf("expected a search reply, got %#v", replies)
			}
			if names := artifactNamesOf(searchReply); len(names) != 1 || names[0] != "book_time_off" {
				t.Fatalf("expected book_time_off artifact, got %#v", names)
			}
			if reply := replies["book_time_off"]; reply.Content != "Booked 2 days" {
				t.Fatalf("expected the booked tool to run, got %#v", replies)
			}
			for i, names := range seen.calls {
				if containsString(names, "refund_order") {
					t.Fatalf("blocked tools must never be bound (call %d): %v", i, names)
				}
			}
			if containsString(seen.calls[0], "book_time_off") {
				t.Fatalf("the gated tool must be hidden on the first call: %v", seen.calls[0])
			}
			if loading == middleware.ToolSearchLoadingBind && !containsString(seen.calls[1], "book_time_off") {
				t.Fatalf("bind must bind the found tool: %v", seen.calls[1])
			}
			if loading != middleware.ToolSearchLoadingBind && containsString(seen.calls[1], "book_time_off") {
				t.Fatalf("non-bind modes must not bind the found tool: %v", seen.calls[1])
			}
			var compensation coretools.Tool
			for _, bound := range seen.boundTools[0] {
				if bound.Name() == "get_compensation" {
					compensation = bound
				}
			}
			if compensation == nil {
				t.Fatalf("get_compensation must stay visible: %#v", seen.boundTools[0])
			}
			if _, has := coretools.ExtrasOf(compensation)["defer_loading"]; has {
				t.Fatalf("non-catalog tools must have defer_loading stripped: %#v", coretools.ExtrasOf(compensation))
			}
		})
	}
}

func loadingOr(loading string) string {
	if loading == "" {
		return "search_only"
	}
	return loading
}

// TestSearchNeverReturnsAnotherUsersTool ports
// test_search_never_returns_another_users_tool (PR #42048): one middleware,
// two users, disjoint catalogs.
func TestSearchNeverReturnsAnotherUsersTool(t *testing.T) {
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchableToolsFunc(userToolsCatalog),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
	)
	turns := [][]messages.ToolCall{
		{searchCall("tool_search", "s1", "time off refund order")},
		{dispatchCall("book_time_off", "c1", map[string]any{"days": 2})},
		[]messages.ToolCall{},
	}
	build := func(t *testing.T) (*agents.Agent, *messagesSeen) {
		t.Helper()
		seen := &messagesSeen{}
		agent, err := agents.CreateAgent(newFakeModel(turns...),
			[]coretools.Tool{tsWeather(t)},
			agents.WithAgentMiddleware(&userToolsMiddleware{}, search, seen),
			agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		return agent, seen
	}

	aliceCtx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{
		tools: []coretools.Tool{tsTimeOff(t)},
	}})
	alice, _ := build(t)
	aliceValues, err := alice.InvokeWithState(aliceCtx, []messages.Message{messages.Human("two days off")})
	if err != nil {
		t.Fatalf("alice invoke: %v", err)
	}
	if reply := toolReplies(aliceValues)["book_time_off"]; reply.Content != "Booked 2 days" {
		t.Fatalf("alice must find and run her tool, got %#v", toolReplies(aliceValues))
	}

	bobCtx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{}})
	bob, bobSeen := build(t)
	bobValues, err := bob.InvokeWithState(bobCtx, []messages.Message{messages.Human("two days off")})
	if err != nil {
		t.Fatalf("bob invoke: %v", err)
	}
	if reply := toolReplies(bobValues)["tool_search"]; !strings.Contains(reply.Content, "No matching tools") {
		t.Fatalf("bob must find nothing, got %#v", toolReplies(bobValues))
	}
	rejection := toolReplies(bobValues)["call_tool"]
	if !isErrorToolMessage(rejection) || !strings.Contains(rejection.Content, "No tool named 'book_time_off'") {
		t.Fatalf("bob's dispatch must be rejected, got %#v", toolReplies(bobValues))
	}
	_ = bobSeen
}

// TestAnUnregisteredToolIsSearchableThroughACallable ports
// test_an_unregistered_tool_is_searchable_through_a_callable (PR #42048).
func TestAnUnregisteredToolIsSearchableThroughACallable(t *testing.T) {
	plain := newCatalogTool(t, "list_payslips", "List payslips.", "employee_id", nil,
		func(input map[string]any) string { return "Payslips for " + input["employee_id"].(string) })
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchableToolsFunc(func(map[string]any, any) ([]coretools.Tool, error) {
			return []coretools.Tool{plain}, nil
		}),
	)
	users := &userToolsMiddleware{}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "payslips")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t)},
		agents.WithAgentMiddleware(users, search),
		agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	ctx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{}})
	values, err := agent.InvokeWithState(ctx, []messages.Message{messages.Human("payslips")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if reply := toolReplies(values)["tool_search"]; !strings.Contains(reply.Content, "list_payslips") {
		t.Fatalf("expected the unregistered tool in the results, got %q", reply.Content)
	}
}

// dispatchSpanObserver records the executed tool's extras per call ID — the
// Go stand-in for Python's run-collector span metadata assertions (PR
// #42048's ls_dispatched_via stamping; Go carries it in tool extras).
type dispatchSpanObserver struct {
	mu    sync.Mutex
	spans map[string]map[string]any
}

func (m *dispatchSpanObserver) WrapToolCall(ctx context.Context, request middleware.ToolCallRequest, handler middleware.ToolHandler) (messages.Message, error) {
	m.mu.Lock()
	if m.spans == nil {
		m.spans = map[string]map[string]any{}
	}
	var extras map[string]any
	if request.Tool != nil {
		extras = coretools.ExtrasOf(request.Tool)
	}
	m.spans[request.ToolCall.ID] = extras
	m.mu.Unlock()
	return handler(ctx, request)
}

// TestDispatchMarksOnlyTheDispatchedToolSpan ports
// test_dispatch_marks_only_the_dispatched_tool_span (PR #42048): only the
// call that went through call_tool is stamped; a direct call of the same tool
// is not.
func TestDispatchMarksOnlyTheDispatchedToolSpan(t *testing.T) {
	for _, dynamic := range []bool{false, true} {
		t.Run(map[bool]string{false: "registered", true: "dynamic"}[dynamic], func(t *testing.T) {
			var tool coretools.Tool = tsRefund(t).WithExtras(map[string]any{"existing": "kept", "defer_loading": true})
			collector := &dispatchSpanObserver{}
			search, _ := middleware.NewToolSearchMiddleware(
				middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
				middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
				middleware.WithSearchableToolsFunc(userToolsCatalog),
			)
			turns := [][]messages.ToolCall{
				{
					dispatchCall("refund_order", "dispatched", map[string]any{"order_id": "1"}),
					toolCall("refund_order", "direct", map[string]any{"order_id": "2"}),
				},
				[]messages.ToolCall{},
			}
			var mws []any
			var agentTools []coretools.Tool
			if dynamic {
				mws = []any{&userToolsMiddleware{}, search, collector}
			} else {
				mws = []any{search, collector}
				agentTools = []coretools.Tool{tool}
			}
			agent, err := agents.CreateAgent(newFakeModel(turns...), agentTools,
				agents.WithAgentMiddleware(mws...),
				agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
			if err != nil {
				t.Fatalf("create agent: %v", err)
			}
			ctx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{
				tools: []coretools.Tool{tool},
			}})
			if _, err := agent.InvokeWithState(ctx, []messages.Message{messages.Human("refund both orders")}); err != nil {
				t.Fatalf("invoke: %v", err)
			}
			dispatched := collector.spans["dispatched"]
			direct := collector.spans["direct"]
			if dispatched["ls_dispatched_via"] != "call_tool" {
				t.Fatalf("dispatched span must be stamped, got %#v", dispatched)
			}
			if _, stamped := direct["ls_dispatched_via"]; stamped {
				t.Fatalf("direct span must not be stamped, got %#v", direct)
			}
			if dispatched["existing"] != "kept" || direct["existing"] != "kept" {
				t.Fatalf("existing extras must survive on both spans: %#v %#v", dispatched, direct)
			}
		})
	}
}

// ---- history replay edge ----

// TestOnlyDispatchedIDsAreReplayedEvenWhenTheToolLeavesTheCatalog ports
// test_only_dispatched_ids_are_replayed_even_when_the_tool_leaves_the_catalog
// (PR #42048).
func TestOnlyDispatchedIDsAreReplayedEvenWhenTheToolLeavesTheCatalog(t *testing.T) {
	// After the first tool message exists, strip refund_order's defer flag, so
	// the tool leaves the searchable catalog (Python's UndeferAfterFirstCall).
	undefer := &undeferAfterFirstCall{}
	agent, seen := newDispatchAgent(t, [][]messages.ToolCall{
		{dispatchCall("refund_order", "dispatched", map[string]any{"order_id": "42"})},
		{toolCall("refund_order", "direct", map[string]any{"order_id": "54"})},
	}, undefer)
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !containsString(seen.toolNames[len(seen.toolNames)-1], "refund_order") {
		t.Fatalf("the undeferred tool must be visible again: %v", seen.toolNames)
	}
	if !reflect.DeepEqual(seen.calls[len(seen.calls)-1], []string{"call_tool", "refund_order"}) {
		t.Fatalf("only the dispatched id replays: %v", seen.calls[len(seen.calls)-1])
	}
	if !reflect.DeepEqual(seen.results[len(seen.results)-1], []string{"call_tool", "refund_order"}) {
		t.Fatalf("only the dispatched result renames: %v", seen.results[len(seen.results)-1])
	}

	// A fork starting from the full history replays the same way.
	fork, forkSeen := newDispatchAgent(t, [][]messages.ToolCall{[]messages.ToolCall{}})
	if _, err := fork.InvokeWithState(t.Context(), stateMessages(values)); err != nil {
		t.Fatalf("fork invoke: %v", err)
	}
	if !reflect.DeepEqual(forkSeen.calls[0], []string{"call_tool", "refund_order"}) {
		t.Fatalf("fork must replay the dispatched id: %v", forkSeen.calls[0])
	}
	if !reflect.DeepEqual(forkSeen.results[0], []string{"call_tool", "refund_order"}) {
		t.Fatalf("fork must rename the dispatched result: %v", forkSeen.results[0])
	}
}

// undeferAfterFirstCall strips refund_order's defer extras once any tool
// message exists (Python's UndeferAfterFirstCall, test_tool_search.py:1063-1075).
type undeferAfterFirstCall struct{}

func (m *undeferAfterFirstCall) WrapModelCall(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
	hasToolResult := false
	for _, message := range request.Messages {
		if message.Role == messages.RoleTool {
			hasToolResult = true
			break
		}
	}
	tools := request.Tools
	if hasToolResult {
		var stripped []any
		for _, entry := range request.Tools {
			if tool, ok := entry.(coretools.Tool); ok && tool.Name() == "refund_order" {
				entry = middleware.WithoutDefer(tool)
			}
			stripped = append(stripped, entry)
		}
		tools = stripped
	}
	next, err := request.Override(middleware.WithTools(tools))
	if err != nil {
		return middleware.ModelResponse{}, err
	}
	return handler(ctx, next)
}

// ---- runtime threading ----

// TestSearchAndDispatchCallbacksReceiveGraphRuntime ports
// test_search_and_dispatch_callbacks_receive_graph_runtime (PR #42048): the
// catalog callable and the retriever receive the graph runtime. The async
// variant is descoped (single synchronous API).
func TestSearchAndDispatchCallbacksReceiveGraphRuntime(t *testing.T) {
	var catalogRuntime any
	catalog := func(state map[string]any, rt any) ([]coretools.Tool, error) {
		catalogRuntime = rt
		return userToolsCatalog(state, rt)
	}
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchableToolsFunc(catalog),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
	)
	users := &userToolsMiddleware{}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "time off")},
		[]messages.ToolCall{dispatchCall("missing", "c1", nil)},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t)},
		agents.WithAgentMiddleware(users, search),
		agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	ctx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{
		tools: []coretools.Tool{tsTimeOff(t)},
	}})
	values, err := agent.InvokeWithState(ctx, []messages.Message{messages.Human("two days off")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	replies := toolReplies(values)
	if names := artifactNamesOf(replies["tool_search"]); len(names) != 1 || names[0] != "book_time_off" {
		t.Fatalf("expected the search to find the user's tool, got %#v", replies)
	}
	if rejection := replies["call_tool"]; !isErrorToolMessage(rejection) || !strings.Contains(rejection.Content, "No tool named 'missing'") {
		t.Fatalf("expected the unknown dispatch to be rejected, got %#v", replies)
	}
	if _, ok := catalogRuntime.(runtime.Runtime); !ok {
		t.Fatalf("catalog callable must receive the graph runtime, got %T", catalogRuntime)
	}
}

// TestCustomRetrieverReceivesQueryAndCatalog ports
// test_async_search_prefers_aretrieve_and_keeps_tool_names_in_artifact (PR
// #42048), adapted: the Go retriever interface has no aretrieve split, so the
// sync Retrieve is exercised; the artifact keeps the tool names.
func TestCustomRetrieverReceivesQueryAndCatalog(t *testing.T) {
	retriever := &cannedRetriever{query: "refund"}
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithToolSearchRetriever(retriever))
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("tool_search", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsRefund(t)},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if retriever.querySeen != "refund" {
		t.Fatalf("retriever must receive the query, got %q", retriever.querySeen)
	}
	if len(retriever.catalogSeen) != 1 || retriever.catalogSeen[0].Name() != "refund_order" {
		t.Fatalf("retriever must receive the catalog, got %#v", retriever.catalogSeen)
	}
	if _, ok := retriever.runtimeSeen.(runtime.Runtime); !ok {
		t.Fatalf("retriever must receive the graph runtime, got %T", retriever.runtimeSeen)
	}
	reply := toolReplies(values)["tool_search"]
	if names := artifactNamesOf(reply); len(names) != 1 || names[0] != "refund_order" {
		t.Fatalf("artifact must keep tool names, got %#v", names)
	}
}

// cannedRetriever returns the first catalog tool for its expected query,
// capturing the runtime it receives (the Go analog of Python's aretrieve test
// asserting the retriever receives the graph runtime; Go threads the runtime
// value, not the per-call tool-call ID — documented divergence).
type cannedRetriever struct {
	query       string
	querySeen   string
	catalogSeen []coretools.Tool
	runtimeSeen any
}

func (r *cannedRetriever) Retrieve(_ context.Context, query string, catalog []coretools.Tool, runtime any) ([]middleware.SearchHit, error) {
	r.querySeen = query
	r.catalogSeen = catalog
	r.runtimeSeen = runtime
	return []middleware.SearchHit{{Tool: catalog[0]}}, nil
}

// ---- custom name/description/format ----

// TestCustomSearchNameDescriptionAndResultFormat ports
// test_custom_search_name_description_and_result_format (PR #42057).
func TestCustomSearchNameDescriptionAndResultFormat(t *testing.T) {
	formatter := func(hits []middleware.SearchHit, mode string) (any, error) {
		if !hits[0].HasScore {
			t.Errorf("formatter must receive scores")
		}
		if mode != middleware.ToolSearchLoadingBind {
			t.Errorf("formatter mode mismatch: %q", mode)
		}
		defaultLayout, err := middleware.DefaultFormatToolSearchResults(hits, mode)
		if err != nil {
			return nil, err
		}
		return "tools.refundOrder\n" + defaultLayout.(string), nil
	}
	search, err := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithToolSearchFormatResults(formatter),
		middleware.WithSearchToolName("search_tools"),
		middleware.WithSearchToolDescription("Look up a capability."),
	)
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	if search.Tools[0].Description() != "Look up a capability." {
		t.Fatalf("custom description mismatch: %q", search.Tools[0].Description())
	}
	seen := &toolsSeen{}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("search_tools", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if containsString(seen.calls[0], "tool_search") {
		t.Fatalf("default name must not be bound: %v", seen.calls[0])
	}
	reply := toolReplies(values)["search_tools"]
	if reply.Name != "search_tools" {
		t.Fatalf("reply name mismatch: %#v", reply)
	}
	if names := artifactNamesOf(reply); len(names) != 1 || names[0] != "refund_order" {
		t.Fatalf("artifact mismatch: %#v", names)
	}
	if !strings.HasPrefix(reply.Content, "tools.refundOrder") {
		t.Fatalf("formatted content mismatch: %q", reply.Content)
	}

	// A fork from the formatted history reloads the found tool (the custom
	// name drives the history scan).
	forkSeen := &toolsSeen{}
	forkSearch, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchToolName("search_tools"))
	fork, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(forkSearch, forkSeen))
	if err != nil {
		t.Fatalf("create fork: %v", err)
	}
	if _, err := fork.InvokeWithState(t.Context(), stateMessages(values)); err != nil {
		t.Fatalf("fork invoke: %v", err)
	}
	if !containsString(forkSeen.calls[0], "refund_order") {
		t.Fatalf("fork must reload from the custom-named history: %v", forkSeen.calls[0])
	}
}

// TestCustomSearchNameInDispatchMode ports
// test_custom_search_name_in_dispatch_mode (PR #42057).
func TestCustomSearchNameInDispatchMode(t *testing.T) {
	formatter := func(hits []middleware.SearchHit, mode string) (any, error) {
		if mode != middleware.ToolSearchLoadingDispatch {
			t.Errorf("formatter mode mismatch: %q", mode)
		}
		return middleware.DefaultFormatToolSearchResults(hits, mode)
	}
	seen := &toolsSeen{}
	search, err := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingDispatch),
		middleware.WithToolSearchFormatResults(formatter),
		middleware.WithSearchToolName("search_tools"),
	)
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("search_tools", "s1", "refund")},
		[]messages.ToolCall{dispatchCall("missing", "c1", nil)},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	replies := toolReplies(values)
	if !strings.Contains(replies["search_tools"].Content, "Run one with call_tool") {
		t.Fatalf("dispatch results must name call_tool, got %q", replies["search_tools"].Content)
	}
	if !strings.Contains(replies["call_tool"].Content, "Use search_tools") {
		t.Fatalf("rejection must point at the custom search name, got %q", replies["call_tool"].Content)
	}
	if !reflect.DeepEqual(seen.calls[0], seen.calls[1]) {
		t.Fatalf("the tool list must stay fixed: %#v", seen.calls)
	}
}

// TestCustomSearchToolNameIsReservedShadow ports the agent half of
// test_custom_search_tool_name_is_reserved (PR #42057); the constructor half
// is covered by TestToolSearchConstructorValidation.
func TestCustomSearchToolNameIsReservedShadow(t *testing.T) {
	shadow := newCatalogTool(t, "search_tools", "Shadows the custom search name.", "query", nil,
		func(input map[string]any) string { return input["query"].(string) })
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchToolName("search_tools"))
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{shadow},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	_, err = agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "reserves the tool name") {
		t.Fatalf("expected reserved-name error, got %v", err)
	}
}

// TestCustomSearchFormatsSearchOnlyContentBlocks ports
// test_custom_search_formats_search_only_content_blocks (PR #42057): a
// formatter returning a block list builds message content blocks.
func TestCustomSearchFormatsSearchOnlyContentBlocks(t *testing.T) {
	formatter := func(hits []middleware.SearchHit, mode string) (any, error) {
		if mode != "" {
			t.Errorf("search-only formatter mode mismatch: %q", mode)
		}
		defaultLayout, err := middleware.DefaultFormatToolSearchResults(hits, mode)
		if err != nil {
			return nil, err
		}
		return []any{
			map[string]any{"type": "text", "text": "tools.refundOrder"},
			defaultLayout,
		}, nil
	}
	search, err := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchRetriever(middleware.NewBM25ToolRetriever()),
		middleware.WithSearchOnly(),
		middleware.WithToolSearchFormatResults(formatter),
		middleware.WithSearchToolName("search_tools"),
	)
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	agent, err := agents.CreateAgent(newFakeModel(
		[]messages.ToolCall{searchCall("search_tools", "s1", "refund")},
		[]messages.ToolCall{},
	), []coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t), tsInvoices(t)},
		agents.WithAgentMiddleware(search))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	values, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	reply := toolReplies(values)["search_tools"]
	if names := artifactNamesOf(reply); len(names) != 1 || names[0] != "refund_order" {
		t.Fatalf("artifact mismatch: %#v", names)
	}
	if len(reply.ContentBlocks) == 0 {
		t.Fatalf("expected content blocks, got %#v", reply)
	}
	first, ok := reply.ContentBlocks[0].(messages.TextBlock)
	if !ok || first.Text != "tools.refundOrder" {
		t.Fatalf("first block mismatch: %#v", reply.ContentBlocks[0])
	}
}

// ---- native mode ----

// providerFakeModel reports its provider through LSParams (Python's
// ProviderModel, test_tool_search.py:1239-1245).
type providerFakeModel struct {
	*sequenceModel
	provider string
}

func newProviderModel(provider string, turns ...[]messages.ToolCall) *providerFakeModel {
	return &providerFakeModel{sequenceModel: newFakeModel(turns...), provider: provider}
}

func (m *providerFakeModel) LSParams() map[string]any {
	return map[string]any{"ls_provider": m.provider}
}

// TestNativeSearchBindsDeferredAndUnregisteredTools ports
// test_native_search_binds_deferred_and_unregistered_tools (PR #42057).
func TestNativeSearchBindsDeferredAndUnregisteredTools(t *testing.T) {
	seen := &requestsSeen{}
	search, err := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingNative),
		middleware.WithSearchableToolsFunc(userToolsCatalog),
	)
	if err != nil {
		t.Fatalf("new search: %v", err)
	}
	timeOff := newCatalogTool(t, "book_time_off", "Book paid time off.", "days",
		map[string]any{"defer_loading": true, "category": "hr"},
		func(input map[string]any) string { return fmt.Sprintf("Booked %v days", input["days"]) })
	users := &userToolsMiddleware{}
	agent, err := agents.CreateAgent(
		newProviderModel("openai",
			[]messages.ToolCall{toolCall("book_time_off", "c1", map[string]any{"days": 2})},
			[]messages.ToolCall{},
		),
		[]coretools.Tool{tsWeather(t), tsRefund(t), tsCompensation(t)},
		agents.WithAgentMiddleware(users, search, seen),
		agents.WithAgentContextSchema(agents.ContextField{Name: "user"}))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	ctx := agents.WithContextValues(t.Context(), map[string]any{"user": &userContext{
		tools:   []coretools.Tool{timeOff, tsCompensation(t)},
		blocked: map[string]bool{"get_compensation": true},
	}})
	values, err := agent.InvokeWithState(ctx, []messages.Message{messages.Human("two days off")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(search.Tools) != 0 {
		t.Fatalf("native mode registers no client tools: %#v", search.Tools)
	}
	bound := seen.requests[0].Tools
	byName := map[string]coretools.Tool{}
	for _, entry := range bound {
		if _, isSpec := entry.(middleware.ServerToolSearchSpec); isSpec {
			continue
		}
		if tool, ok := entry.(coretools.Tool); ok {
			byName[tool.Name()] = tool
		}
	}
	wantNames := []string{"get_weather", "refund_order", "book_time_off"}
	if len(byName) != len(wantNames) {
		t.Fatalf("bound tools mismatch: %#v", bound)
	}
	for _, name := range wantNames {
		if _, ok := byName[name]; !ok {
			t.Fatalf("missing bound tool %s: %#v", name, bound)
		}
	}
	timeOffExtras := coretools.ExtrasOf(byName["book_time_off"])
	if !reflect.DeepEqual(timeOffExtras, map[string]any{"defer_loading": true, "category": "hr"}) {
		t.Fatalf("defer must merge with existing extras, got %#v", timeOffExtras)
	}
	if _, has := coretools.ExtrasOf(byName["refund_order"])["defer_loading"]; has {
		t.Fatalf("non-catalog tools must have defer_loading stripped: %#v", coretools.ExtrasOf(byName["refund_order"]))
	}
	spec, ok := bound[len(bound)-1].(middleware.ServerToolSearchSpec)
	if !ok || spec.Spec["type"] != "tool_search" {
		t.Fatalf("provider search spec must be appended last, got %#v", bound[len(bound)-1])
	}
	if reply := toolReplies(values)["book_time_off"]; reply.Content != "Booked 2 days" {
		t.Fatalf("expected the unregistered tool to run, got %#v", toolReplies(values))
	}
	if _, has := values[middleware.ToolSearchLoadedStateKey]; has {
		t.Fatalf("native mode must not write state, got %#v", values[middleware.ToolSearchLoadedStateKey])
	}
}

// TestPrepareRequestOverrideCanTurnNativeSearchOff ports
// test_prepare_request_override_can_turn_native_search_off (PR #42057): an
// empty catalog is the kill switch — no provider spec, no deferral. The async
// variant is descoped (single synchronous API).
func TestPrepareRequestOverrideCanTurnNativeSearchOff(t *testing.T) {
	seen := &requestsSeen{}
	search, _ := middleware.NewToolSearchMiddleware(
		middleware.WithToolSearchLoading(middleware.ToolSearchLoadingNative),
		middleware.WithSearchableTools("refund_order"),
	)
	enabled := false
	var prepared []middleware.ModelRequest
	var catalogs [][]string
	search.PrepareRequestFn = func(request middleware.ModelRequest, catalog middleware.ToolSearchCatalog, builtin func(middleware.ModelRequest, middleware.ToolSearchCatalog) (middleware.ModelRequest, error)) (middleware.ModelRequest, error) {
		prepared = append(prepared, request)
		catalogs = append(catalogs, catalog.Names())
		if enabled {
			return builtin(request, catalog)
		}
		return builtin(request, middleware.ToolSearchCatalog{})
	}
	agent, err := agents.CreateAgent(
		newProviderModel("anthropic", []messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsRefund(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("refund order 7")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(prepared) != 1 {
		t.Fatalf("expected exactly one prepared request, got %d", len(prepared))
	}
	bound := seen.requests[0].Tools
	var names []string
	for _, entry := range bound {
		tool, ok := entry.(coretools.Tool)
		if !ok {
			t.Fatalf("kill switch must leave only tools, got %#v", entry)
		}
		names = append(names, tool.Name())
		if _, has := coretools.ExtrasOf(tool)["defer_loading"]; has {
			t.Fatalf("defer must be stripped under the kill switch: %#v", entry)
		}
	}
	if !reflect.DeepEqual(names, []string{"get_weather", "refund_order"}) {
		t.Fatalf("all tools stay visible: %v", names)
	}
}

// TestPrepareRequestReceivesTheStepCatalog ports
// test_prepare_request_receives_the_step_catalog (PR #42057).
func TestPrepareRequestReceivesTheStepCatalog(t *testing.T) {
	seen := &toolsSeen{}
	search, _ := middleware.NewToolSearchMiddleware(middleware.WithSearchableTools("refund_order"))
	var prepared []middleware.ModelRequest
	var catalogs [][]string
	search.PrepareRequestFn = func(request middleware.ModelRequest, catalog middleware.ToolSearchCatalog, builtin func(middleware.ModelRequest, middleware.ToolSearchCatalog) (middleware.ModelRequest, error)) (middleware.ModelRequest, error) {
		prepared = append(prepared, request)
		catalogs = append(catalogs, catalog.Names())
		return builtin(request, catalog)
	}
	agent, err := agents.CreateAgent(newFakeModel([]messages.ToolCall{}),
		[]coretools.Tool{tsWeather(t), tsRefund(t)},
		agents.WithAgentMiddleware(search, seen))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	if _, err := agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(catalogs) != 1 || !reflect.DeepEqual(catalogs[0], []string{"refund_order"}) {
		t.Fatalf("catalog mismatch: %#v", catalogs)
	}
	var names []string
	for _, entry := range prepared[0].Tools {
		if tool, ok := entry.(coretools.Tool); ok {
			names = append(names, tool.Name())
		}
	}
	if !containsString(names, "refund_order") {
		t.Fatalf("prepare must receive the pre-shape request: %v", names)
	}
	if !reflect.DeepEqual(seen.calls[0], []string{"tool_search", "get_weather"}) {
		t.Fatalf("the catalog tool must be hidden from the model: %v", seen.calls[0])
	}
}

func containsString(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}
