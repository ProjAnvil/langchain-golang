// Retrievers for client-side tool search, porting upstream
// libs/langchain_v1/langchain/agents/middleware/tool_search.py:79-369
// (langchain 1.6.0, PRs #42055 #42056 #42057).

package middleware

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	"github.com/projanvil/langchain-golang/core/documents"
	"github.com/projanvil/langchain-golang/core/embeddings"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/core/vectorstores"
)

// SearchHit is a matched tool with an optional retriever-specific score
// (Python's frozen dataclass SearchHit, tool_search.py:92-97; the score is
// optional there — float | None — so Go carries HasScore alongside it).
type SearchHit struct {
	Tool     tools.Tool
	Score    float64
	HasScore bool
}

// ToolRetriever ranks searchable tools for a query (Python's ToolRetriever
// Protocol, tool_search.py:100-112). Thresholds, top-k and reranking belong
// in implementations, not in the middleware. runtime is whatever the wrapping
// hook carries (the graph runtime on the model path; see
// ToolSearchMiddleware.runtimeSnapshot for the search-tool path).
type ToolRetriever interface {
	Retrieve(ctx context.Context, query string, catalog []tools.Tool, runtime any) ([]SearchHit, error)
}

// toolServerName returns the MCP server a tool came from, or an empty string
// (Python's _server_name, tool_search.py:145-149, which reads
// tool.metadata["mcp"]["server"]). Go tools carry no metadata field, so the
// value is read from the tool's passthrough extras.
func toolServerName(tool tools.Tool) string {
	mcpRaw, _ := tools.ExtrasOf(tool)["mcp"]
	mcp, ok := mcpRaw.(map[string]any)
	if !ok {
		if server, ok := mcpRaw.(string); ok {
			return server
		}
		return ""
	}
	serverRaw := mcp["server"]
	if server, ok := serverRaw.(string); ok {
		return server
	}
	if server, ok := serverRaw.(map[string]any); ok {
		if name, ok := server["name"].(string); ok {
			return name
		}
	}
	return ""
}

// bm25IndexFields returns the single-document fields BM25 indexes for a tool:
// name, description, MCP server name and argument names (Python's
// _index_fields, tool_search.py:141-142).
func bm25IndexFields(tool tools.Tool) []string {
	fields := []string{tool.Name(), tool.Description(), toolServerName(tool)}
	if props, ok := tool.ArgsSchema()["properties"].(map[string]any); ok {
		names := make([]string, 0, len(props))
		for name := range props {
			names = append(names, name)
		}
		slices.Sort(names)
		fields = append(fields, names...)
	}
	return fields
}

// searchTokens tokenizes text the way Python's `_WORD.findall` +
// casefold does (tool_search.py:79, 137-138). The upstream regex
// `[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+` uses a negative lookahead, which Go's
// RE2 engine lacks, so the equivalent splitting is implemented by hand:
//
//   - a digit run is one token;
//   - a lowercase run is one token;
//   - an uppercase run NOT followed by a lowercase letter is one token
//     (acronym);
//   - an uppercase run followed by lowercase splits, via the regex's
//     backtracking equivalence, into (run minus its last letter) plus
//     (last letter + the lowercase run) — e.g. "ABCdef" → "ab", "cdef";
//     a single uppercase followed by lowercase ("Abc") is one token "abc".
//
// Every token is lowercased, matching Python's casefold for the ASCII-only
// tokens this splitter can produce.
func searchTokens(text string) []string {
	var out []string
	isDigit := func(c byte) bool { return c >= '0' && c <= '9' }
	isUpper := func(c byte) bool { return c >= 'A' && c <= 'Z' }
	isLower := func(c byte) bool { return c >= 'a' && c <= 'z' }
	n := len(text)
	for i := 0; i < n; {
		c := text[i]
		switch {
		case isDigit(c):
			j := i
			for j < n && isDigit(text[j]) {
				j++
			}
			out = append(out, strings.ToLower(text[i:j]))
			i = j
		case isUpper(c):
			j := i + 1
			for j < n && isUpper(text[j]) {
				j++
			}
			if j < n && isLower(text[j]) {
				// Uppercase run followed by lowercase: emit the acronym part
				// (all but the last uppercase letter, when there is more than
				// one) and then the last letter fused with the lowercase run.
				if j-i > 1 {
					out = append(out, strings.ToLower(text[i:j-1]))
				}
				k := j
				for k < n && isLower(text[k]) {
					k++
				}
				out = append(out, strings.ToLower(text[j-1:k]))
				i = k
			} else {
				out = append(out, strings.ToLower(text[i:j]))
				i = j
			}
		case isLower(c):
			j := i
			for j < n && isLower(text[j]) {
				j++
			}
			out = append(out, strings.ToLower(text[i:j]))
			i = j
		default:
			i++
		}
	}
	return out
}

// bm25Index is Okapi BM25 over pre-tokenized documents (Python's _Bm25,
// tool_search.py:152-177).
type bm25Index struct {
	counts  []map[string]int
	lengths []float64 // per-document length relative to the corpus average
	having  map[string]int
	total   int
	k1      float64
	b       float64
}

func newBm25Index(documents [][]string) *bm25Index {
	index := &bm25Index{k1: 1.2, b: 0.75, having: map[string]int{}}
	index.total = len(documents)
	average := 0.0
	if index.total > 0 {
		for _, document := range documents {
			average += float64(len(document))
		}
		average /= float64(index.total)
	}
	if average == 0 {
		average = 1 // Python: `average or 1`
	}
	for _, document := range documents {
		count := make(map[string]int, len(document))
		for _, term := range document {
			count[term]++
		}
		for term := range count {
			index.having[term]++
		}
		index.counts = append(index.counts, count)
		index.lengths = append(index.lengths, float64(len(document))/average)
	}
	return index
}

// scores returns one BM25 score per document for the tokenized query
// (Python's _Bm25.scores, tool_search.py:165-178).
func (ix *bm25Index) scores(query []string) []float64 {
	scores := make([]float64, ix.total)
	seen := map[string]bool{}
	for _, term := range query {
		if seen[term] {
			continue // Python iterates `set(query)`
		}
		seen[term] = true
		having := ix.having[term]
		if having == 0 {
			continue
		}
		idf := math.Log(1 + (float64(ix.total-having)+0.5)/(float64(having)+0.5))
		for doc, count := range ix.counts {
			frequency := count[term]
			if frequency == 0 {
				continue
			}
			norm := ix.k1 * (1 - ix.b + ix.b*ix.lengths[doc])
			scores[doc] += idf * float64(frequency) * (ix.k1 + 1) / (float64(frequency) + norm)
		}
	}
	return scores
}

// bm25IndexesKept is how many tool sets BM25ToolRetriever keeps indexed, such
// as one per user (Python's _INDEXES_KEPT, tool_search.py:81-82).
const bm25IndexesKept = 64

// BM25ToolRetriever is keyword search over tool names, descriptions, argument
// names and MCP server names (Python's BM25ToolRetriever,
// tool_search.py:185-218). All of a tool's text is scored as one document; an
// exact name match ranks first.
type BM25ToolRetriever struct {
	// K is the maximum number of tools to return (default 5).
	K int

	mu      sync.Mutex
	cache   map[string]*list.Element
	entries *list.List // LRU recency list; front = most recent
	// newBm25 builds an index from tokenized documents; a test seam standing
	// in for Python's monkeypatched _Bm25 constructor counter.
	newBm25 func(documents [][]string) *bm25Index
}

// NewBM25ToolRetriever creates the default keyword retriever.
func NewBM25ToolRetriever() *BM25ToolRetriever {
	warnBetaMiddleware("BM25ToolRetriever")
	return &BM25ToolRetriever{
		K:       5,
		cache:   map[string]*list.Element{},
		entries: list.New(),
		newBm25: newBm25Index,
	}
}

// Retrieve returns up to K tools matching query, best first
// (tool_search.py:202-218): include score>0 hits plus an exact name match,
// ranked by (exact name first, -score, name, index).
func (r *BM25ToolRetriever) Retrieve(_ context.Context, query string, catalog []tools.Tool, _ any) ([]SearchHit, error) {
	if len(catalog) == 0 {
		return nil, nil
	}
	documents := make([][]string, len(catalog))
	var keyParts []string
	for i, tool := range catalog {
		fields := bm25IndexFields(tool)
		documents[i] = searchTokens(strings.Join(fields, " "))
		keyParts = append(keyParts, strings.Join(fields, "\x1f"))
	}
	index := r.indexFor(strings.Join(keyParts, "\x1e"), documents)
	scores := index.scores(searchTokens(query))

	exact := strings.TrimSpace(query)
	type ranked struct {
		notExact bool
		score    float64
		name     string
		index    int
	}
	var hits []ranked
	for i, tool := range catalog {
		if scores[i] > 0 || tool.Name() == exact {
			hits = append(hits, ranked{tool.Name() != exact, scores[i], tool.Name(), i})
		}
	}
	slices.SortFunc(hits, func(a, b ranked) int {
		if a.notExact != b.notExact {
			if a.notExact {
				return 1
			}
			return -1
		}
		if a.score != b.score {
			if a.score < b.score {
				return 1 // -score ascending
			}
			return -1
		}
		if a.name != b.name {
			return strings.Compare(a.name, b.name)
		}
		return a.index - b.index
	})
	limit := r.k()
	if len(hits) > limit {
		hits = hits[:limit]
	}
	out := make([]SearchHit, 0, len(hits))
	for _, hit := range hits {
		out = append(out, SearchHit{Tool: catalog[hit.index], Score: scores[hit.index], HasScore: true})
	}
	return out, nil
}

func (r *BM25ToolRetriever) k() int {
	if r.K > 0 {
		return r.K
	}
	return 5
}

// indexFor returns the BM25 index for a tool-set key, building and caching one
// index per distinct tool set with an LRU bound of bm25IndexesKept (Python's
// functools.lru_cache(maxsize=_INDEXES_KEPT) around _bm25,
// tool_search.py:200), so per-user catalogs reindex independently.
func (r *BM25ToolRetriever) indexFor(key string, documents [][]string) *bm25Index {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.cache == nil {
		r.cache = map[string]*list.Element{}
		r.entries = list.New()
		r.newBm25 = newBm25Index
	}
	if element, ok := r.cache[key]; ok {
		r.entries.MoveToFront(element)
		return element.Value.(*bm25Index)
	}
	index := r.newBm25(documents)
	element := r.entries.PushFront(index)
	r.cache[key] = element
	if r.entries.Len() > bm25IndexesKept {
		if oldest := r.entries.Back(); oldest != nil {
			r.entries.Remove(oldest)
			for cached, element := range r.cache {
				if element == oldest {
					delete(r.cache, cached)
					break
				}
			}
		}
	}
	return index
}

// EmbeddingToolRetriever is semantic search over tool names and descriptions
// (Python's EmbeddingToolRetriever, tool_search.py:221-349). Tool text is
// indexed by content, so different tools with the same name can coexist.
// Results are filtered to the current catalog on the client.
type EmbeddingToolRetriever struct {
	// K is the maximum number of tools to return (default 5).
	K int
	// ScoreThreshold drops hits scoring below it; nil keeps everything.
	ScoreThreshold *float64

	store   vectorstores.VectorStore
	indexed map[string]bool // non-nil for the built-in store (Python's self._indexed)
	mu      sync.Mutex
}

// EmbeddingRetrieverOption configures NewEmbeddingToolRetriever.
type EmbeddingRetrieverOption func(*embeddingRetrieverOptions)

type embeddingRetrieverOptions struct {
	embeddings  embeddings.Embeddings
	vectorstore vectorstores.VectorStore
	k           int
	threshold   *float64
}

// WithEmbeddingModel uses a built-in in-memory store backed by embeddings
// (Python's positional `embeddings`). Provide exactly one of this or
// WithEmbeddingVectorStore.
func WithEmbeddingModel(model embeddings.Embeddings) EmbeddingRetrieverOption {
	return func(o *embeddingRetrieverOptions) { o.embeddings = model }
}

// WithEmbeddingVectorStore uses an external store configured to embed tool
// text and queries (Python's `vectorstore` kwarg).
func WithEmbeddingVectorStore(store vectorstores.VectorStore) EmbeddingRetrieverOption {
	return func(o *embeddingRetrieverOptions) { o.vectorstore = store }
}

// WithEmbeddingK sets the maximum number of tools to return (Python's `k`).
func WithEmbeddingK(k int) EmbeddingRetrieverOption {
	return func(o *embeddingRetrieverOptions) { o.k = k }
}

// WithEmbeddingScoreThreshold sets the minimum score to return a tool
// (Python's `score_threshold`).
func WithEmbeddingScoreThreshold(threshold float64) EmbeddingRetrieverOption {
	return func(o *embeddingRetrieverOptions) { o.threshold = &threshold }
}

// NewEmbeddingToolRetriever builds the semantic retriever. Exactly one of an
// embeddings model or a vectorstore must be provided (Python raises
// "Provide exactly one of embeddings or vectorstore.",
// tool_search.py:252-265). Python additionally refuses the built-in store
// without numpy; the Go in-memory store needs no external dependency, so that
// ImportError path has no analog here.
func NewEmbeddingToolRetriever(opts ...EmbeddingRetrieverOption) (*EmbeddingToolRetriever, error) {
	options := embeddingRetrieverOptions{k: 5}
	for _, opt := range opts {
		opt(&options)
	}
	if options.vectorstore == nil && options.embeddings == nil {
		return nil, fmt.Errorf("Provide exactly one of embeddings or vectorstore.") //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:253-254)
	}
	if options.vectorstore != nil && options.embeddings != nil {
		return nil, fmt.Errorf("Provide exactly one of embeddings or vectorstore.") //nolint:staticcheck // ST1005: verbatim upstream message (tool_search.py:263-265)
	}
	store := options.vectorstore
	var indexed map[string]bool
	if store == nil {
		store = vectorstores.NewInMemory(options.embeddings)
		indexed = map[string]bool{} // Python: self._indexed = set()
	}
	warnBetaMiddleware("EmbeddingToolRetriever")
	return &EmbeddingToolRetriever{
		K:              options.k,
		ScoreThreshold: options.threshold,
		store:          store,
		indexed:        indexed,
	}, nil
}

// embeddingID hashes the indexed text (Python's _embedding_id,
// tool_search.py:352-353): sha256 hex digest.
func embeddingID(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// embeddingDocuments returns, per tool, the document text
// "[{mcp_server}] {name} ({spaced name tokens}): {description}" keyed by its
// content hash (Python's _embedding_documents, tool_search.py:356-369).
func embeddingDocuments(catalog []tools.Tool) (map[string]tools.Tool, []documents.Document, []string) {
	byID := map[string]tools.Tool{}
	var docs []documents.Document
	var order []string
	position := map[string]int{}
	for _, tool := range catalog {
		server := toolServerName(tool)
		prefix := ""
		if server != "" {
			prefix = "[" + server + "] "
		}
		tokens := strings.Join(searchTokens(tool.Name()), " ")
		text := fmt.Sprintf("%s%s (%s): %s", prefix, tool.Name(), tokens, tool.Description())
		key := embeddingID(text)
		byID[key] = tool
		doc := documents.New(text, map[string]any{"name": tool.Name()})
		doc.ID = key // Python: Document(text, id=key)
		if at, dup := position[key]; dup {
			docs[at] = doc
			continue
		}
		position[key] = len(docs)
		docs = append(docs, doc)
		order = append(order, key)
	}
	return byID, docs, order
}

// knownIndexed reports which document IDs the store already holds: the
// internal store tracks its own set; an external store is probed by ID
// (Python tool_search.py:305-309).
func (r *EmbeddingToolRetriever) knownIndexed(ctx context.Context, ids []string) (map[string]bool, error) {
	if r.indexed != nil {
		return r.indexed, nil
	}
	found, err := r.store.GetByIDs(ctx, ids)
	if err != nil {
		return nil, err
	}
	indexed := make(map[string]bool, len(found))
	for _, doc := range found {
		indexed[doc.ID] = true
	}
	return indexed, nil
}

// fetchTarget is how many results the first search asks for (Python's _fetch,
// tool_search.py:282-287): the target widened by the indexed tools outside the
// current catalog, for the internal store only.
func (r *EmbeddingToolRetriever) fetchTarget(target, catalogSize, indexedCount int) int {
	if r.indexed == nil {
		return target
	}
	return target + max(0, indexedCount-catalogSize)
}

// exhausted reports whether a larger search can't add hits: the store ran out
// or fell below the threshold (Python's _exhausted, tool_search.py:289-293).
func (r *EmbeddingToolRetriever) exhausted(scored []vectorstores.SearchResult, fetch int) bool {
	if len(scored) < fetch {
		return true
	}
	return r.ScoreThreshold != nil && scored[len(scored)-1].Score < *r.ScoreThreshold
}

// ranked filters scored documents to catalog hits (Python's _ranked,
// tool_search.py:270-280): threshold drop, drop non-catalog documents, dedupe
// keeping the first, truncate to k.
func (r *EmbeddingToolRetriever) ranked(scored []vectorstores.SearchResult, byID map[string]tools.Tool) []SearchHit {
	seen := map[string]bool{}
	var hits []SearchHit
	for _, result := range scored {
		if r.ScoreThreshold != nil && result.Score < *r.ScoreThreshold {
			continue
		}
		key := embeddingID(result.Document.PageContent)
		tool, inCatalog := byID[key]
		if !inCatalog || seen[key] {
			continue
		}
		seen[key] = true
		hits = append(hits, SearchHit{Tool: tool, Score: result.Score, HasScore: true})
	}
	limit := r.k()
	if len(hits) > limit {
		hits = hits[:limit]
	}
	return hits
}

func (r *EmbeddingToolRetriever) k() int {
	if r.K > 0 {
		return r.K
	}
	return 5
}

// Retrieve returns up to k scored tools closest in meaning to query, best
// first (Python's EmbeddingToolRetriever.retrieve, tool_search.py:295-321).
// Lazy indexing of pending documents happens up front; the fetch-widening
// loop (fetch *= 2) only runs for external stores, until the target is met or
// the search is exhausted.
func (r *EmbeddingToolRetriever) Retrieve(ctx context.Context, query string, catalog []tools.Tool, _ any) ([]SearchHit, error) {
	if len(catalog) == 0 || r.k() <= 0 {
		return nil, nil
	}
	byID, docs, order := embeddingDocuments(catalog)
	indexed, err := r.knownIndexed(ctx, order)
	if err != nil {
		return nil, err
	}
	var pendingIDs []string
	var pendingDocs []documents.Document
	for i, id := range order {
		if !indexed[id] {
			pendingIDs = append(pendingIDs, id)
			pendingDocs = append(pendingDocs, docs[i])
		}
	}
	r.mu.Lock()
	if len(pendingIDs) > 0 {
		if _, err := r.store.AddDocuments(ctx, pendingDocs); err != nil {
			r.mu.Unlock()
			return nil, err
		}
		if r.indexed != nil {
			for _, id := range pendingIDs {
				r.indexed[id] = true
			}
		}
	}
	indexedCount := len(r.indexed)
	r.mu.Unlock()

	target := min(r.k(), len(byID))
	fetch := r.fetchTarget(target, len(byID), indexedCount)
	for {
		scored, err := r.store.SimilaritySearchWithScore(ctx, query, fetch)
		if err != nil {
			return nil, err
		}
		hits := r.ranked(scored, byID)
		if r.indexed != nil || len(hits) >= target || r.exhausted(scored, fetch) {
			return hits, nil
		}
		fetch *= 2
	}
}
