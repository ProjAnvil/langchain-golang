package middleware

// Unit tests for the client-side tool search suite, ported from
// libs/langchain_v1/tests/unit_tests/agents/middleware/implementations/
// test_tool_search.py (the retriever, constructor and formatting sections).
// Agent-level integration tests live in tool_search_agent_test.go
// (package middleware_test, which may import langchain/agents without a cycle).

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/core/vectorstores"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// testTool wraps a Func in a pointer so tests can assert tool identity the way
// Python's `hit.tool is get_compensation` does (tools.Func carries a map, so
// its values are not comparable).
type testTool struct {
	tools.Func
}

// newTestTool builds a typed test tool (Python's @tool helpers).
func newTestTool(t *testing.T, name, description string, props map[string]schema.Schema, extras map[string]any, fn func(context.Context, map[string]any) (tools.Result, error)) *testTool {
	t.Helper()
	if fn == nil {
		fn = func(context.Context, map[string]any) (tools.Result, error) { return tools.Result{Content: "ok"}, nil }
	}
	allProps := map[string]schema.Schema{}
	for name, prop := range props {
		allProps[name] = prop
	}
	required := make([]string, 0, len(allProps))
	for name := range allProps {
		required = append(required, name)
	}
	tool, err := tools.NewFunc(name, description, schema.Object(allProps, required...), fn)
	if err != nil {
		t.Fatalf("new tool %s: %v", name, err)
	}
	if extras != nil {
		tool = tool.WithExtras(extras)
	}
	return &testTool{Func: tool}
}

// The shared catalog of test_tool_search.py:55-76.
func weatherTool(t *testing.T) *testTool {
	t.Helper()
	return newTestTool(t, "get_weather", "Get the weather for a city.",
		map[string]schema.Schema{"city": schema.String("")}, nil,
		func(_ context.Context, input map[string]any) (tools.Result, error) {
			return tools.Result{Content: "Sunny in " + input["city"].(string)}, nil
		})
}

func refundTool(t *testing.T) *testTool {
	t.Helper()
	return newTestTool(t, "refund_order", "Refund a customer's order.",
		map[string]schema.Schema{"order_id": schema.String("")},
		map[string]any{DeferLoadingExtra: true},
		func(_ context.Context, input map[string]any) (tools.Result, error) {
			return tools.Result{Content: "Refunded " + input["order_id"].(string)}, nil
		})
}

func compensationTool(t *testing.T) *testTool {
	t.Helper()
	return newTestTool(t, "get_compensation", "Return an employee's annual pay.",
		map[string]schema.Schema{"employee_id": schema.String("")},
		map[string]any{DeferLoadingExtra: true},
		func(_ context.Context, input map[string]any) (tools.Result, error) {
			return tools.Result{Content: "Pay for " + input["employee_id"].(string)}, nil
		})
}

func invoicesTool(t *testing.T) *testTool {
	t.Helper()
	return newTestTool(t, "list_invoices", "List invoices for a customer.",
		map[string]schema.Schema{"customer_id": schema.String("")}, nil, nil)
}

func timeOffTool(t *testing.T) *testTool {
	t.Helper()
	return newTestTool(t, "book_time_off", "Book paid time off.",
		map[string]schema.Schema{"days": schema.Integer("")},
		map[string]any{DeferLoadingExtra: true}, nil)
}

func itoa(i int) string { return strconv.Itoa(i) }

// conceptEmbeddings embeds text as counts of a few concepts, so paraphrases
// land near each other (Python's ConceptEmbeddings, test_tool_search.py:338-360).
type conceptEmbeddings struct {
	concepts [][]string
	embedded []string
}

func newConceptEmbeddings() *conceptEmbeddings {
	return &conceptEmbeddings{concepts: [][]string{
		{"pay", "salary", "earn", "compensation"},
		{"refund", "money back", "return"},
		{"weather", "rain", "sunny"},
		{"invoice", "bill"},
	}}
}

func (e *conceptEmbeddings) vector(text string) []float64 {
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

func (e *conceptEmbeddings) EmbedDocuments(_ context.Context, texts []string) ([][]float64, error) {
	e.embedded = append(e.embedded, texts...)
	vectors := make([][]float64, 0, len(texts))
	for _, text := range texts {
		vectors = append(vectors, e.vector(text))
	}
	return vectors, nil
}

func (e *conceptEmbeddings) EmbedQuery(_ context.Context, text string) ([]float64, error) {
	return e.vector(text), nil
}

// countingStore wraps a vectorstore counting similarity searches, standing in
// for Python's mocker.spy(store, "similarity_search_with_score").
type countingStore struct {
	vectorstores.VectorStore
	searches int
}

func (s *countingStore) SimilaritySearchWithScore(ctx context.Context, query string, k int) ([]vectorstores.SearchResult, error) {
	s.searches++
	return s.VectorStore.SimilaritySearchWithScore(ctx, query, k)
}

func TestBM25ReindexesWhenADescriptionChanges(t *testing.T) {
	// test_bm25_reindexes_when_a_description_changes (PR #42055): the index
	// cache is keyed on the tool set, so a changed description rebuilds.
	retriever := NewBM25ToolRetriever()

	make := func(description string) tools.Tool {
		return newTestTool(t, "helper", description, nil, nil, nil)
	}

	hits, err := retriever.Retrieve(t.Context(), "refund", []tools.Tool{make("Refund an order.")}, nil)
	if err != nil || len(hits) == 0 {
		t.Fatalf("expected a hit, got %v %v", hits, err)
	}
	hits, err = retriever.Retrieve(t.Context(), "refund", []tools.Tool{make("Weather forecast.")}, nil)
	if err != nil || len(hits) != 0 {
		t.Fatalf("expected no hits after the description change, got %v %v", hits, err)
	}
}

func TestBM25RanksExactNameThenBestMatch(t *testing.T) {
	// test_bm25_ranks_exact_name_then_best_match (PR #42055).
	refund := refundTool(t)
	compensation := compensationTool(t)
	invoices := invoicesTool(t)
	weather := weatherTool(t)
	catalog := []tools.Tool{refund, compensation, invoices, weather}
	retriever := NewBM25ToolRetriever()

	hits, _ := retriever.Retrieve(t.Context(), "list_invoices", catalog, nil)
	if len(hits) == 0 || hits[0].Tool != tools.Tool(invoices) {
		t.Fatalf("expected exact name first, got %#v", hits)
	}
	// Split names: "compensation" matches get_compensation by name.
	hits, _ = retriever.Retrieve(t.Context(), "compensation", catalog, nil)
	if len(hits) == 0 || hits[0].Tool != tools.Tool(compensation) {
		t.Fatalf("expected name match first, got %#v", hits)
	}
	// Description words find a tool whose name doesn't contain them.
	hits, _ = retriever.Retrieve(t.Context(), "annual pay", catalog, nil)
	if len(hits) == 0 || hits[0].Tool != tools.Tool(compensation) {
		t.Fatalf("expected description match first, got %#v", hits)
	}
	if !hits[0].HasScore || hits[0].Score <= 0 {
		t.Fatalf("expected a positive score, got %#v", hits[0])
	}
	hits, _ = retriever.Retrieve(t.Context(), "nothing relevant here", catalog, nil)
	if len(hits) != 0 {
		t.Fatalf("expected no hits, got %#v", hits)
	}
}

func TestBM25NameMatchOnAFillerWordDoesNotOutrankTheDescription(t *testing.T) {
	// test_bm25_name_match_on_a_filler_word_does_not_outrank_the_description
	// (PR #42055): "about" matches the query's filler word by name but loses
	// to the description terms of issue_refund.
	about := newTestTool(t, "about", "API version.", nil, nil, nil)
	refund := newTestTool(t, "issue_refund", "Return a payment for a purchase.", nil, nil, nil)

	hits, err := NewBM25ToolRetriever().Retrieve(t.Context(),
		"tell me about getting my payment back for a purchase",
		[]tools.Tool{about, refund}, nil)
	if err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	if len(hits) == 0 || hits[0].Tool != tools.Tool(refund) {
		t.Fatalf("expected issue_refund first, got %#v", hits)
	}
}

func TestBM25IndexesMCPServerName(t *testing.T) {
	// test_bm25_indexes_mcp_server_name (PR #42056): the MCP server name is
	// part of the indexed document.
	props := map[string]schema.Schema{"period": schema.String("")}
	getInsights := newTestTool(t, "get_insights", "Get insights for a period.", props,
		map[string]any{"mcp": map[string]any{"server": map[string]any{"name": "hr-payroll"}}}, nil)
	getInsightsAds := newTestTool(t, "get_insights_ads", "Get insights for a period.", props,
		map[string]any{"mcp": map[string]any{"server": map[string]any{"name": "ads-manager"}}}, nil)

	hits, err := NewBM25ToolRetriever().Retrieve(t.Context(), "payroll insights",
		[]tools.Tool{getInsightsAds, getInsights}, nil)
	if err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	if len(hits) == 0 || hits[0].Tool != tools.Tool(getInsights) {
		t.Fatalf("expected the hr-payroll tool first, got %#v", hits)
	}
}

func TestBM25KeepsOneIndexPerToolSet(t *testing.T) {
	// test_bm25_keeps_one_index_per_tool_set (PR #42057): the LRU keeps one
	// index per tool set, so alternating catalogs build exactly two indexes.
	built := 0
	retriever := NewBM25ToolRetriever()
	retriever.newBm25 = func(documents [][]string) *bm25Index {
		built++
		return newBm25Index(documents)
	}
	alice := []tools.Tool{refundTool(t), timeOffTool(t)}
	bob := []tools.Tool{refundTool(t), compensationTool(t)}
	for range 3 {
		hits, _ := retriever.Retrieve(t.Context(), "time off", alice, nil)
		if len(hits) == 0 {
			t.Fatal("expected alice hits")
		}
		hits, _ = retriever.Retrieve(t.Context(), "time off", bob, nil)
		if len(hits) != 0 {
			t.Fatalf("expected no bob hits for a time-off query, got %#v", hits)
		}
	}
	if built != 2 {
		t.Fatalf("expected 2 index builds across 3 rounds, got %d", built)
	}
}

func TestSearchTokensMatchPythonWordRegex(t *testing.T) {
	// The hand-rolled splitter must reproduce Python's
	// [A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+ casefolded, including the
	// backtracking split of an uppercase run followed by lowercase.
	cases := []struct{ in, want string }{
		{"list_invoices", "list invoices"},
		{"get_compensation", "get compensation"},
		{"BM25ToolRetriever", "bm 25 tool retriever"},
		{"ABCdef", "ab cdef"},
		{"Abc", "abc"},
		{"gpt4o", "gpt 4 o"},
		{"o3", "o 3"},
		{"hr-payroll", "hr payroll"},
		{"API version.", "api version"},
	}
	for _, tt := range cases {
		if got := strings.Join(searchTokens(tt.in), " "); got != tt.want {
			t.Fatalf("searchTokens(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestEmbeddingRetrieverMatchesParaphrases(t *testing.T) {
	// test_embedding_retriever_matches_paraphrases (PR #42056).
	retriever, err := NewEmbeddingToolRetriever(WithEmbeddingModel(newConceptEmbeddings()), WithEmbeddingK(1))
	if err != nil {
		t.Fatalf("new retriever: %v", err)
	}
	catalog := []tools.Tool{refundTool(t), compensationTool(t), invoicesTool(t), weatherTool(t)}

	hit, _ := retriever.Retrieve(t.Context(), "how much does Jane earn", catalog, nil)
	if len(hit) != 1 || hit[0].Tool.Name() != "get_compensation" {
		t.Fatalf("expected get_compensation, got %#v", hit)
	}
	if !hit[0].HasScore || hit[0].Score <= 0.8 {
		t.Fatalf("expected score > 0.8, got %#v", hit[0])
	}
	hit, _ = retriever.Retrieve(t.Context(), "I want my money back", catalog, nil)
	if len(hit) != 1 || hit[0].Tool.Name() != "refund_order" {
		t.Fatalf("expected refund_order, got %#v", hit)
	}
	hit, _ = retriever.Retrieve(t.Context(), "pay this bill", catalog, nil)
	if len(hit) == 0 || (hit[0].Tool.Name() != "list_invoices" && hit[0].Tool.Name() != "get_compensation") {
		t.Fatalf("expected list_invoices or get_compensation, got %#v", hit)
	}
}

func TestEmbeddingRetrieverReturnsNothingBelowTheScoreThreshold(t *testing.T) {
	// test_embedding_retriever_returns_nothing_below_the_score_threshold
	// (PR #42056).
	catalog := []tools.Tool{refundTool(t), compensationTool(t), invoicesTool(t), weatherTool(t)}

	loose, _ := NewEmbeddingToolRetriever(WithEmbeddingModel(newConceptEmbeddings()), WithEmbeddingK(2))
	hits, _ := loose.Retrieve(t.Context(), "book a flight to Paris", catalog, nil)
	if len(hits) != 2 {
		t.Fatalf("loose retriever: expected 2 hits, got %#v", hits)
	}

	strict, _ := NewEmbeddingToolRetriever(WithEmbeddingModel(newConceptEmbeddings()), WithEmbeddingK(2), WithEmbeddingScoreThreshold(0.8))
	hits, _ = strict.Retrieve(t.Context(), "book a flight to Paris", catalog, nil)
	if len(hits) != 0 {
		t.Fatalf("strict retriever: expected no hits, got %#v", hits)
	}
	hits, _ = strict.Retrieve(t.Context(), "how much does Jane earn", catalog, nil)
	if len(hits) == 0 || hits[0].Tool.Name() != "get_compensation" {
		t.Fatalf("strict retriever: expected get_compensation, got %#v", hits)
	}
}

func TestEmbeddingRetrieverEmbedsEachToolOnce(t *testing.T) {
	// test_embedding_retriever_embeds_each_tool_once (PR #42057): lazy
	// indexing only embeds pending documents.
	embeddingsModel := newConceptEmbeddings()
	retriever, _ := NewEmbeddingToolRetriever(WithEmbeddingModel(embeddingsModel))
	catalog := []tools.Tool{refundTool(t), compensationTool(t)}
	if _, err := retriever.Retrieve(t.Context(), "refund", catalog, nil); err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	if _, err := retriever.Retrieve(t.Context(), "pay", catalog, nil); err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	if _, err := retriever.Retrieve(t.Context(), "pay", append(append([]tools.Tool{}, catalog...), weatherTool(t)), nil); err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	if len(embeddingsModel.embedded) != 3 {
		t.Fatalf("expected 3 embedded texts (2 + 1 new), got %d", len(embeddingsModel.embedded))
	}
}

func TestEmbeddingRetrieverIgnoresToolsOutsideTheCatalog(t *testing.T) {
	// test_embedding_retriever_ignores_tools_outside_the_catalog (PR #42057):
	// results are filtered to the current catalog on the client.
	retriever, _ := NewEmbeddingToolRetriever(WithEmbeddingModel(newConceptEmbeddings()))
	if _, err := retriever.Retrieve(t.Context(), "pay", []tools.Tool{compensationTool(t), refundTool(t)}, nil); err != nil {
		t.Fatalf("retrieve: %v", err)
	}
	hits, _ := retriever.Retrieve(t.Context(), "pay", []tools.Tool{refundTool(t)}, nil)
	if len(hits) == 0 || hits[0].Tool.Name() != "refund_order" {
		t.Fatalf("expected refund_order, got %#v", hits)
	}
}

func TestEmbeddingRetrieverRequiresExactlyOneBackend(t *testing.T) {
	// test_embedding_retriever_requires_exactly_one_backend (PR #42056). The
	// numpy-ImportError branch has no Go analog: the built-in store needs no
	// external dependency (documented divergence).
	if _, err := NewEmbeddingToolRetriever(); err == nil || !strings.Contains(err.Error(), "exactly one") {
		t.Fatalf("expected exactly-one error, got %v", err)
	}
	store := vectorstores.NewInMemory(newConceptEmbeddings())
	if _, err := NewEmbeddingToolRetriever(WithEmbeddingModel(newConceptEmbeddings()), WithEmbeddingVectorStore(store)); err == nil || !strings.Contains(err.Error(), "exactly one") {
		t.Fatalf("expected exactly-one error, got %v", err)
	}
	if _, err := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store)); err != nil {
		t.Fatalf("vectorstore-only should construct: %v", err)
	}
}

func TestEmbeddingSearchBelowTheThresholdStopsWidening(t *testing.T) {
	// test_embedding_search_below_the_threshold_stops_widening (PR #42057):
	// an exhausted (below-threshold) search doesn't grow the fetch window.
	store := vectorstores.NewInMemory(newConceptEmbeddings())
	var others []tools.Tool
	for i := range 8 {
		others = append(others, newTestTool(t, "forecast_"+itoa(i),
			"Rain forecast for region "+itoa(i)+".", nil, nil, nil))
	}
	seeder, _ := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store))
	if _, err := seeder.Retrieve(t.Context(), "rain", others, nil); err != nil {
		t.Fatalf("seed retrieve: %v", err)
	}

	counting := &countingStore{VectorStore: store}
	retriever, _ := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(counting), WithEmbeddingScoreThreshold(0.8))
	hits, err := retriever.Retrieve(t.Context(), "book a flight", []tools.Tool{refundTool(t)}, nil)
	if err != nil || len(hits) != 0 {
		t.Fatalf("expected no hits below threshold, got %#v %v", hits, err)
	}
	if counting.searches != 1 {
		t.Fatalf("expected exactly 1 search (widening stopped), got %d", counting.searches)
	}
	hits, err = retriever.Retrieve(t.Context(), "money back", []tools.Tool{refundTool(t)}, nil)
	if err != nil || len(hits) == 0 || hits[0].Tool.Name() != "refund_order" {
		t.Fatalf("expected refund_order on the matching query, got %#v %v", hits, err)
	}
}

func TestEmbeddingStoreReusesIDsAndFiltersSameNameTools(t *testing.T) {
	// test_embedding_store_reuses_ids_and_filters_same_name_tools (PR
	// #42057): content-hash IDs let same-named tools coexist and stay
	// distinguishable by their indexed text.
	embeddingsModel := newConceptEmbeddings()
	store := vectorstores.NewInMemory(embeddingsModel)
	// Same NAME, different description/content (Python's model_copy name swap).
	alice := newTestTool(t, "helper", "Refund a customer's order.",
		map[string]schema.Schema{"order_id": schema.String("")}, nil, nil)
	bob := newTestTool(t, "helper", "Get the weather for a city.",
		map[string]schema.Schema{"city": schema.String("")}, nil, nil)

	first, _ := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store), WithEmbeddingK(1))
	hits, _ := first.Retrieve(t.Context(), "rain", []tools.Tool{bob}, nil)
	if len(hits) != 1 || hits[0].Tool != tools.Tool(bob) {
		t.Fatalf("expected bob, got %#v", hits)
	}
	hits, _ = first.Retrieve(t.Context(), "refund", []tools.Tool{alice}, nil)
	if len(hits) != 1 || hits[0].Tool != tools.Tool(alice) {
		t.Fatalf("expected alice, got %#v", hits)
	}

	second, _ := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(store), WithEmbeddingK(1))
	hits, _ = second.Retrieve(t.Context(), "refund", []tools.Tool{bob}, nil)
	if len(hits) != 1 || hits[0].Tool != tools.Tool(bob) {
		t.Fatalf("expected bob via the shared store, got %#v", hits)
	}
	hits, _ = second.Retrieve(t.Context(), "rain", []tools.Tool{alice}, nil)
	if len(hits) != 1 || hits[0].Tool != tools.Tool(alice) {
		t.Fatalf("expected alice via the shared store, got %#v", hits)
	}
	if len(embeddingsModel.embedded) != 2 {
		t.Fatalf("expected only 2 embedded texts, got %d", len(embeddingsModel.embedded))
	}
	// Both documents are in the store under distinct content-hash IDs, all
	// metadata-named "helper".
	aliceID := embeddingID("helper (helper): Refund a customer's order.")
	bobID := embeddingID("helper (helper): Get the weather for a city.")
	docs, err := store.GetByIDs(t.Context(), []string{aliceID, bobID})
	if err != nil {
		t.Fatalf("get by ids: %v", err)
	}
	if len(docs) != 2 {
		t.Fatalf("expected both documents in the store, got %d", len(docs))
	}
	names := map[string]bool{}
	for _, doc := range docs {
		name, _ := doc.Metadata["name"].(string)
		names[name] = true
	}
	if len(names) != 1 || !names["helper"] {
		t.Fatalf("expected metadata name helper, got %#v", names)
	}
}

func TestEmbeddingDocumentsTextShape(t *testing.T) {
	// _embedding_documents (tool_search.py:356-369): "[{server}] {name}
	// ({tokens}): {description}" with a sha256 content ID and name metadata.
	tool := weatherTool(t)
	tool.Func = tool.Func.WithExtras(map[string]any{"mcp": map[string]any{"server": "ops"}})
	byID, docs, order := embeddingDocuments([]tools.Tool{tool})
	if len(order) != 1 {
		t.Fatalf("expected one document, got %d", len(order))
	}
	want := "[ops] get_weather (get weather): Get the weather for a city."
	if docs[0].PageContent != want {
		t.Fatalf("document text mismatch: %q", docs[0].PageContent)
	}
	if docs[0].ID != order[0] || byID[order[0]] == nil {
		t.Fatalf("id mismatch: %#v", docs[0])
	}
	if order[0] != embeddingID(want) {
		t.Fatalf("expected sha256 id, got %q", order[0])
	}
	if !reflect.DeepEqual(docs[0].Metadata, map[string]any{"name": "get_weather"}) {
		t.Fatalf("metadata mismatch: %#v", docs[0].Metadata)
	}
}

func TestToolSearchConstructorValidation(t *testing.T) {
	// Constructor validation from test_custom_search_tool_name_is_reserved and
	// test_native_search_rejects_a_retriever (PRs #42055 #42057).
	if _, err := NewToolSearchMiddleware(
		WithToolSearchLoading(ToolSearchLoadingDispatch),
		WithSearchToolName(DispatchToolName),
	); err == nil || !strings.Contains(err.Error(), "search_tool_name cannot be 'call_tool'") {
		t.Fatalf("expected reserved-name error, got %v", err)
	}
	if _, err := NewToolSearchMiddleware(
		WithToolSearchLoading(ToolSearchLoadingNative),
		WithToolSearchRetriever(NewBM25ToolRetriever()),
	); err == nil || !strings.Contains(err.Error(), "search is server-side") {
		t.Fatalf("expected native+retriever error, got %v", err)
	}
	native, err := NewToolSearchMiddleware(WithToolSearchLoading(ToolSearchLoadingNative))
	if err != nil {
		t.Fatalf("native construction: %v", err)
	}
	if len(native.Tools) != 0 || native.Retriever != nil {
		t.Fatalf("native mode registers no tools and no retriever: %#v", native)
	}
	if native.StateSchema() != nil {
		t.Fatal("native mode contributes no state field")
	}
	bind, err := NewToolSearchMiddleware()
	if err != nil {
		t.Fatalf("default construction: %v", err)
	}
	if bind.Loading != ToolSearchLoadingBind || bind.SearchToolName != ToolSearchDefaultName {
		t.Fatalf("defaults mismatch: %#v", bind)
	}
	fields := bind.StateSchema()
	if len(fields) != 1 || fields[0].Name != ToolSearchLoadedStateKey || fields[0].Reducer == nil {
		t.Fatalf("state schema mismatch: %#v", fields)
	}
}

func TestToolSearchToolDescriptions(t *testing.T) {
	// test_dispatch_search_description_names_call_tool (PR #42057).
	bind, _ := NewToolSearchMiddleware()
	dispatch, _ := NewToolSearchMiddleware(WithToolSearchLoading(ToolSearchLoadingDispatch))
	searchOnly, _ := NewToolSearchMiddleware(WithSearchOnly())
	bindDesc := bind.Tools[0].Description()
	dispatchDesc := dispatch.Tools[0].Description()
	if !strings.Contains(bindDesc, "next turn") {
		t.Fatalf("bind description mismatch: %q", bindDesc)
	}
	if !strings.Contains(dispatchDesc, "call_tool(name, arguments)") || strings.Contains(dispatchDesc, "next turn") {
		t.Fatalf("dispatch description mismatch: %q", dispatchDesc)
	}
	if !strings.Contains(searchOnly.Tools[0].Description(), "name and input schema") {
		t.Fatalf("search-only description mismatch: %q", searchOnly.Tools[0].Description())
	}
	var callTool tools.Tool
	for _, tool := range dispatch.ProvidedTools() {
		if tool.Name() == DispatchToolName {
			callTool = tool
		}
	}
	if callTool == nil || !strings.Contains(callTool.Description(), "Run a tool found by tool_search") {
		t.Fatalf("call_tool description mismatch: %#v", callTool)
	}
}

func TestDispatchToolSchemaRequiresAStringName(t *testing.T) {
	// test_dispatch_schema_requires_a_string_name (PR #42057): the converted
	// function spec requires a string `name`.
	middleware, _ := NewToolSearchMiddleware(WithToolSearchLoading(ToolSearchLoadingDispatch))
	var callTool tools.Tool
	for _, tool := range middleware.Tools {
		if tool.Name() == DispatchToolName {
			callTool = tool
		}
	}
	spec, err := tools.ToFunctionSpec(callTool)
	if err != nil {
		t.Fatalf("function spec: %v", err)
	}
	required, _ := spec.Parameters["required"].([]string)
	if !containsString(required, "name") {
		t.Fatalf("expected name in required, got %#v", spec.Parameters["required"])
	}
	props, _ := spec.Parameters["properties"].(map[string]any)
	nameProp, _ := props["name"].(schema.Schema)
	if nameProp["type"] != "string" {
		t.Fatalf("expected name type string, got %#v", nameProp)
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

func TestFormatToolSearchResultsLayout(t *testing.T) {
	// Default layout from _format_tool_search_results (tool_search.py:372-391):
	// miss message, bind list, dispatch/search-only schema JSON with the
	// shared search-again tail.
	hits := []SearchHit{{Tool: refundTool(t), Score: 1.5, HasScore: true}}

	if got, err := DefaultFormatToolSearchResults(nil, ToolSearchLoadingBind); err != nil || got != "No matching tools. Try other words." {
		t.Fatalf("miss message mismatch: %q, err %v", got, err)
	}
	bind, err := DefaultFormatToolSearchResults(hits, ToolSearchLoadingBind)
	if err != nil {
		t.Fatalf("bind format: %v", err)
	}
	if !strings.HasPrefix(bind.(string), "Found tools, now available to call:\n- refund_order: Refund a customer's order.") {
		t.Fatalf("bind layout mismatch: %q", bind)
	}
	if !strings.HasSuffix(bind.(string), "search again with different words instead of using a near match.") {
		t.Fatalf("bind tail mismatch: %q", bind)
	}
	dispatch, err := DefaultFormatToolSearchResults(hits, ToolSearchLoadingDispatch)
	if err != nil {
		t.Fatalf("dispatch format: %v", err)
	}
	if !strings.HasPrefix(dispatch.(string), "Found tools. Run one with call_tool(name, arguments):\n") {
		t.Fatalf("dispatch layout mismatch: %q", dispatch)
	}
	if !strings.Contains(dispatch.(string), `"order_id"`) {
		t.Fatalf("dispatch schema missing arguments: %q", dispatch)
	}
	searchOnly, err := DefaultFormatToolSearchResults(hits, "")
	if err != nil {
		t.Fatalf("search-only format: %v", err)
	}
	searchOnlyText := searchOnly.(string)
	if !strings.HasPrefix(searchOnlyText, "Found tools:\n") || strings.Contains(searchOnlyText, "call_tool") {
		t.Fatalf("search-only layout mismatch: %q", searchOnlyText)
	}
	// The marshaled spec parses back to the tool's function shape (the Go test
	// analog of Python's json.loads round-trip).
	specJSON := strings.TrimSuffix(strings.TrimPrefix(searchOnlyText, "Found tools:\n"), searchAgainTail)
	var specs []map[string]any
	if err := json.Unmarshal([]byte(specJSON), &specs); err != nil {
		t.Fatalf("spec json: %v", err)
	}
	if len(specs) != 1 || specs[0]["name"] != "refund_order" {
		t.Fatalf("spec mismatch: %#v", specs)
	}
}

// TestSearchCallInvokesFormatterOnce pins the single formatter invocation per
// search call (Python calls _format_results exactly once, tool_search.py:570-576):
// the block-form content runSearchCall re-attaches and the plain-string
// ToolMessage content both project from that ONE result, so a stateful (impure)
// formatter cannot make Content inconsistent with the attached ContentBlocks.
func TestSearchCallInvokesFormatterOnce(t *testing.T) {
	calls := 0
	middleware, err := NewToolSearchMiddleware(
		WithToolSearchFormatResults(func([]SearchHit, string) (any, error) {
			calls++
			// Stateful: every invocation returns DIFFERENT content, so a
			// second invocation would show up as Content derived from a
			// different formatted value than ContentBlocks.
			return []any{"head ", messages.TextBlock{Text: "body " + strconv.Itoa(calls)}}, nil
		}),
	)
	if err != nil {
		t.Fatalf("construct: %v", err)
	}
	request, err := NewModelRequest(ModelRequest{
		Tools: []any{newTestTool(t, "weather", "current conditions", nil,
			map[string]any{DeferLoadingExtra: true}, nil)},
	})
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	middleware.observe(request)

	handler := func(ctx context.Context, req ToolCallRequest) (messages.Message, error) {
		res, err := req.Tool.Invoke(ctx, map[string]any{"query": "weather"})
		if err != nil {
			return messages.Message{}, err
		}
		return messages.Tool("s1", res.Content), nil
	}
	message, err := middleware.runSearchCall(t.Context(), ToolCallRequest{
		ToolCall: ToolCall{Name: middleware.SearchToolName, ID: "s1"},
		State:    map[string]any{},
	}, handler)
	if err != nil {
		t.Fatalf("search call: %v", err)
	}
	if calls != 1 {
		t.Fatalf("formatter must run exactly once per search call, ran %d times", calls)
	}
	if message.Content != "head body 1" {
		t.Fatalf("Content must derive from the single formatted value, got %q", message.Content)
	}
	if len(message.ContentBlocks) != 2 {
		t.Fatalf("expected ContentBlocks from the same formatted value, got %#v", message.ContentBlocks)
	}
	block, ok := message.ContentBlocks[1].(messages.TextBlock)
	if !ok || block.Text != "body 1" {
		t.Fatalf("ContentBlocks must equal the single formatter result, got %#v", message.ContentBlocks)
	}
}

// TestSearchCallFailsOnUnconvertibleHit is the PR #42057 parity check: Python's
// convert_to_openai_tool RAISES on a tool whose schema cannot convert
// (tool_search.py:389), so the search CALL fails instead of the result list
// being silently truncated to the convertible hits.
func TestSearchCallFailsOnUnconvertibleHit(t *testing.T) {
	broken := &decodedSchemaTool{name: "broken", schema: schema.Schema{"type": "string"}}
	// Search-only mode (loading=None) is the layout branch that converts each
	// hit to a function spec (bind mode renders name/description lines and
	// never converts).
	middleware, err := NewToolSearchMiddleware(
		WithSearchOnly(),
		WithSearchableToolsFunc(func(map[string]any, any) ([]tools.Tool, error) {
			return []tools.Tool{broken}, nil
		}),
	)
	if err != nil {
		t.Fatalf("construct: %v", err)
	}

	handler := func(ctx context.Context, req ToolCallRequest) (messages.Message, error) {
		res, err := req.Tool.Invoke(ctx, map[string]any{"query": "broken"})
		if err != nil {
			return messages.Message{}, err
		}
		return messages.Tool("s1", res.Content), nil
	}
	message, err := middleware.runSearchCall(t.Context(), ToolCallRequest{
		ToolCall: ToolCall{Name: middleware.SearchToolName, ID: "s1"},
		State:    map[string]any{},
	}, handler)
	if err == nil {
		t.Fatalf("the search call must fail on an unconvertible hit, got message %#v", message)
	}
	var unhandled *agenttools.UnhandledToolError
	if !errors.As(err, &unhandled) {
		t.Fatalf("expected the run-failure sentinel, got %v", err)
	}
	if !strings.Contains(unhandled.Err.Error(), "object schema") {
		t.Fatalf("expected the function-spec conversion error, got %v", unhandled.Err)
	}
}

func TestToolSearchKeepFirstReducer(t *testing.T) {
	// Python's _keep_first (tool_search.py:122-127): a tool keeps the search
	// that first loaded it.
	merged, err := ToolSearchKeepFirst(
		[]LoadedToolRecord{{Name: "a", ToolCallID: "s1"}},
		[]LoadedToolRecord{{Name: "a", ToolCallID: "s2"}, {Name: "b", ToolCallID: "s2"}},
	)
	if err != nil {
		t.Fatalf("reducer: %v", err)
	}
	for _, record := range loadedRecordList(merged) {
		if record.Name == "a" && record.ToolCallID != "s1" {
			t.Fatalf("keep-first violated: %#v", loadedRecordList(merged))
		}
	}
	// A nil existing merges like a fresh record set.
	merged, err = ToolSearchKeepFirst(nil, []LoadedToolRecord{{Name: "x", ToolCallID: "s9"}})
	if err != nil || len(loadedRecordList(merged)) != 1 {
		t.Fatalf("nil-existing merge mismatch: %#v %v", merged, err)
	}
}

func TestFoundInHistoryReloadRecord(t *testing.T) {
	// _found_in (tool_search.py:985-992): each ToolMessage named tool_search
	// contributes its artifact names with the FIRST finding search's anchor.
	searchResult := func(callID string, names []string) messages.Message {
		message := messages.Tool(callID, "Found tools")
		message.Name = ToolSearchDefaultName
		message.Artifact = names
		return message
	}
	history := []messages.Message{
		searchResult("s1", []string{"refund_order"}),
		searchResult("s2", []string{"refund_order", "get_compensation"}),
	}
	found := foundInHistory(history, ToolSearchDefaultName)
	want := []LoadedToolRecord{
		{Name: "refund_order", ToolCallID: "s1"},
		{Name: "get_compensation", ToolCallID: "s2"},
	}
	if !reflect.DeepEqual(found, want) {
		t.Fatalf("found mismatch: %#v", found)
	}
}

// betaWarningCapture is a slog handler recording emitted messages, the test
// sink for warnBetaMiddleware's default-logger output.
type betaWarningCapture struct {
	mu       sync.Mutex
	messages []string
}

func (h *betaWarningCapture) Enabled(context.Context, slog.Level) bool { return true }

func (h *betaWarningCapture) Handle(_ context.Context, record slog.Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.messages = append(h.messages, record.Message)
	return nil
}

func (h *betaWarningCapture) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *betaWarningCapture) WithGroup(string) slog.Handler      { return h }

// TestBetaWarningsAreEmittedOnce ports test_beta_warnings_are_emitted_once
// (test_tool_search.py:1357-1368): each beta surface warns exactly once per
// fresh namespace across two construction rounds. Python reloads the module
// via runpy.run_path for a fresh warnings namespace; the Go analog resets the
// once-per-process map (test-only, sequential tests) and captures the default
// slog logger the warnings go through.
func TestBetaWarningsAreEmittedOnce(t *testing.T) {
	previous := slog.Default()
	captured := &betaWarningCapture{}
	slog.SetDefault(slog.New(captured))
	defer slog.SetDefault(previous)
	// Fresh once-per-process state (runpy analog). Sequential test binaries
	// only: no t.Parallel anywhere in this package.
	betaWarnings = sync.Map{}

	inMemory := vectorstores.NewInMemory(newConceptEmbeddings())
	for range 2 {
		search, err := NewToolSearchMiddleware(WithToolSearchRetriever(NewBM25ToolRetriever()))
		if err != nil {
			t.Fatalf("new middleware: %v", err)
		}
		_ = search
		retriever, err := NewEmbeddingToolRetriever(WithEmbeddingVectorStore(inMemory))
		if err != nil {
			t.Fatalf("new embedding retriever: %v", err)
		}
		_ = retriever
	}

	captured.mu.Lock()
	messages := append([]string(nil), captured.messages...)
	captured.mu.Unlock()

	warned := map[string]int{}
	for _, message := range messages {
		start := strings.Index(message, "`")
		end := strings.LastIndex(message, "`")
		if start < 0 || end <= start {
			continue
		}
		warned[message[start+1:end]]++
	}
	want := []string{"BM25ToolRetriever", "EmbeddingToolRetriever", "ToolSearchMiddleware"}
	if len(warned) != len(want) {
		t.Fatalf("expected exactly 3 warned names, got %#v", warned)
	}
	for _, name := range want {
		if warned[name] != 1 {
			t.Fatalf("%s must warn exactly once across two rounds, got %d", name, warned[name])
		}
	}
}
