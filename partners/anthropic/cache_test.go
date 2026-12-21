package anthropic

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/caches"
	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// sequentialBodyServer replies to the n-th request with the n-th body (the
// Go stand-in for FakeListChatModel(responses=[...]) in Python's cache
// tests): a cache hit replays an earlier body, a miss consumes the next one.
func sequentialBodyServer(bodies ...string) (*httptest.Server, *atomic.Int64) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		n := int(calls.Add(1)) - 1
		if n >= len(bodies) {
			n = len(bodies) - 1
		}
		_, _ = fmt.Fprint(w, bodies[n])
	}))
	return server, &calls
}

func cacheTestModel(baseURL string) ChatModel {
	return NewChatModel(
		modelconfig.WithBaseURL(baseURL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
	)
}

func cacheTextBody(text string) string {
	return fmt.Sprintf(`{"id":"msg_%s","type":"message","role":"assistant","model":"claude-test","stop_reason":"end_turn","content":[{"type":"text","text":%q}],"usage":{"input_tokens":2,"output_tokens":1}}`, text, text)
}

// TestGlobalCacheHitSkipsRequestAndUpdateAfterMiss ports test_global_cache_sync
// (test_cache.py:108-131): with a global cache installed, the first invoke
// populates it, the second invoke with the same messages is served from the
// cache without a second request, and different messages produce a second
// entry and a second request.
func TestGlobalCacheHitSkipsRequestAndUpdateAfterMiss(t *testing.T) {
	server, calls := sequentialBodyServer(cacheTextBody("hello"), cacheTextBody("goodbye"))
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)

	first, err := model.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	if first.Content != "hello" {
		t.Fatalf("first content = %q, want hello", first.Content)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("requests after first invoke = %d, want 1", got)
	}
	if got := cache.Len(); got != 1 {
		t.Fatalf("cache entries after first invoke = %d, want 1 (update-after)", got)
	}

	// Same prompt: the cached reply replays and no request fires.
	second, err := model.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	if second.Content != "hello" {
		t.Fatalf("cached content = %q, want hello", second.Content)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("requests after cache hit = %d, want 1 (hit skips request)", got)
	}

	// A different prompt triggers the model again.
	third, err := model.Invoke(t.Context(), []messages.Message{messages.Human("nice")})
	if err != nil {
		t.Fatalf("third invoke: %v", err)
	}
	if third.Content != "goodbye" {
		t.Fatalf("third content = %q, want goodbye", third.Content)
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("requests after new prompt = %d, want 2", got)
	}
	if got := cache.Len(); got != 2 {
		t.Fatalf("cache entries = %d, want 2 (different messages differ)", got)
	}
}

// TestGlobalCacheKeyIgnoresMessageID ports test_cache_key_ignores_message_id_sync
// (test_cache.py:484-510): message ids are stripped from the prompt key
// (chat_models.py:2129-2137), so identical content under different ids — and
// no id at all — all hit the same entry.
func TestGlobalCacheKeyIgnoresMessageID(t *testing.T) {
	server, calls := sequentialBodyServer(cacheTextBody("hello"), cacheTextBody("goodbye"))
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)

	withID1 := messages.Human("How are you?")
	withID1.ID = "unique-id-1"
	first, err := model.Invoke(t.Context(), []messages.Message{withID1})
	if err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	if first.Content != "hello" {
		t.Fatalf("first content = %q, want hello", first.Content)
	}

	// Same content, different id: must hit the cache, not the model.
	withID2 := messages.Human("How are you?")
	withID2.ID = "unique-id-2"
	second, err := model.Invoke(t.Context(), []messages.Message{withID2})
	if err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	if second.Content != "hello" {
		t.Fatalf("cached content = %q, want hello (id must not leak into the key)", second.Content)
	}

	// No id at all: still the same entry.
	third, err := model.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("third invoke: %v", err)
	}
	if third.Content != "hello" {
		t.Fatalf("cached content = %q, want hello", third.Content)
	}

	if got := calls.Load(); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if got := cache.Len(); got != 1 {
		t.Fatalf("cache entries = %d, want 1", got)
	}
}

// TestGlobalCacheAbsentNoWrites ports test_no_cache_sync (test_cache.py:
// 160-174): with no global cache installed, every invoke reaches the model
// and nothing is stored.
func TestGlobalCacheAbsentNoWrites(t *testing.T) {
	server, calls := sequentialBodyServer(cacheTextBody("hello"), cacheTextBody("goodbye"))
	defer server.Close()
	caches.SetLLMCache(nil)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	for i, want := range []string{"hello", "goodbye"} {
		got, err := model.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
		if err != nil {
			t.Fatalf("invoke %d: %v", i, err)
		}
		if got.Content != want {
			t.Fatalf("invoke %d content = %q, want %q (no cache between calls)", i, got.Content, want)
		}
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("requests = %d, want 2", got)
	}
	if caches.GetLLMCache() != nil {
		t.Fatal("global cache should stay unset")
	}
}

// TestGlobalCacheSkipsRateLimiterOnHit ports test_rate_limit_skips_cache
// (test_rate_limiting.py:182-224): cache hits are not rate limited, and the
// limiter is not part of the cache key — a second model instance with a
// different limiter (and one with none) still gets the hit.
func TestGlobalCacheSkipsRateLimiterOnHit(t *testing.T) {
	server, calls := sequentialBodyServer(cacheTextBody("hello"))
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	var mu sync.Mutex
	var events []string
	limited := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("claude-test"),
		modelconfig.WithRateLimiter(&eventLimiter{events: &events}),
	)
	first, err := limited.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	if first.Content != "hello" {
		t.Fatalf("first content = %q", first.Content)
	}
	mu.Lock()
	acquiresAfterFirst := len(events)
	mu.Unlock()
	if acquiresAfterFirst != 1 {
		t.Fatalf("acquires after miss = %d, want 1", acquiresAfterFirst)
	}

	// Cache hit: served without acquiring the limiter again.
	tic := time.Now()
	second, err := limited.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	if elapsed := time.Since(tic); elapsed > 50*time.Millisecond {
		t.Fatalf("cache hit took %v, want prompt (not rate limited)", elapsed)
	}
	if second.Content != "hello" {
		t.Fatalf("cached content = %q", second.Content)
	}
	mu.Lock()
	acquiresAfterHit := len(events)
	mu.Unlock()
	if acquiresAfterHit != 1 {
		t.Fatalf("acquires after hit = %d, want 1 (cache lookups are not rate limited)", acquiresAfterHit)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}

	// The limiter is not part of the key (test_rate_limiting.py:212-224): a
	// limiter-less twin of the same model shares the entry.
	plain := cacheTestModel(server.URL)
	third, err := plain.Invoke(t.Context(), []messages.Message{messages.Human("How are you?")})
	if err != nil {
		t.Fatalf("third invoke: %v", err)
	}
	if third.Content != "hello" {
		t.Fatalf("twin cached content = %q, want hello (limiter must not change the key)", third.Content)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if got := cache.Len(); got != 1 {
		t.Fatalf("cache entries = %d, want a single key", got)
	}
}

// TestGlobalCacheStreamSkipped ports the pinned behavior behind the xfailed
// test_global_cache_stream (test_cache.py:256-272): streaming neither
// consults nor updates the global cache — every stream call reaches the
// provider and the cache stays empty.
func TestGlobalCacheStreamSkipped(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		for _, frame := range ratelimitMessagesStreamFrames {
			_, _ = fmt.Fprint(w, frame)
		}
	}))
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	for i := range 2 {
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("some input")})
		if err != nil {
			t.Fatalf("stream %d: %v", i, err)
		}
		for {
			_, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("stream %d next: %v", i, err)
			}
			if !ok {
				break
			}
		}
		if err := stream.Close(); err != nil {
			t.Fatalf("stream %d close: %v", i, err)
		}
	}

	if got := calls.Load(); got != 2 {
		t.Fatalf("requests = %d, want 2 (streaming never consults the cache)", got)
	}
	if got := cache.Len(); got != 0 {
		t.Fatalf("cache entries = %d, want 0 (streaming never updates the cache)", got)
	}
}

// TestGlobalCacheRestoresToolCalls pins the stored-generation replay path
// (Python caches full ChatGenerations, chat_models.py:2281-2282, and
// _convert_cached_generations replays the stored message, chat_models.py:
// 1576-1599): a cached tool_use reply comes back with its tool call intact.
func TestGlobalCacheRestoresToolCalls(t *testing.T) {
	server, calls := sequentialBodyServer(
		`{"id":"msg_tool","type":"message","role":"assistant","model":"claude-test","stop_reason":"tool_use","content":[{"type":"tool_use","id":"toolu_1","name":"search","input":{"q":"hi"}}],"usage":{"input_tokens":2,"output_tokens":5}}`,
	)
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	first, err := model.Invoke(t.Context(), []messages.Message{messages.Human("search the weather")})
	if err != nil {
		t.Fatalf("first invoke: %v", err)
	}
	if len(first.ToolCalls) != 1 {
		t.Fatalf("first tool calls = %+v, want 1", first.ToolCalls)
	}

	second, err := model.Invoke(t.Context(), []messages.Message{messages.Human("search the weather")})
	if err != nil {
		t.Fatalf("second invoke: %v", err)
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("requests = %d, want 1", got)
	}
	if len(second.ToolCalls) != 1 || second.ToolCalls[0].ID != "toolu_1" || second.ToolCalls[0].Name != "search" {
		t.Fatalf("cached tool calls = %+v, want the stored call replayed", second.ToolCalls)
	}
}

// TestGlobalCacheLookupErrorSurfaces exercises the error branch of the cache
// consult: a failing global cache aborts the invoke (Python propagates lookup
// errors out of _generate_with_cache as well).
func TestGlobalCacheLookupErrorSurfaces(t *testing.T) {
	server, calls := sequentialBodyServer(ratelimitMessagesBody)
	defer server.Close()
	caches.SetLLMCache(failingCache{})
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	_, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil || !strings.Contains(err.Error(), "cache lookup failed") {
		t.Fatalf("err = %v, want the cache lookup error", err)
	}
	if got := calls.Load(); got != 0 {
		t.Fatalf("requests = %d, want 0 (failed lookup must not fall through to the model)", got)
	}
}

// failingCache is a Cache whose Lookup always fails.
type failingCache struct{}

func (failingCache) Lookup(context.Context, string, string) ([]caches.Generation, bool, error) {
	return nil, false, fmt.Errorf("cache lookup failed")
}

func (failingCache) Update(context.Context, string, string, []caches.Generation) error {
	return fmt.Errorf("cache update failed")
}

func (failingCache) Clear(context.Context) error { return nil }

// TestLLMCacheKeyTracksRequestShapingConfig pins the llm_string shape of the
// global-cache key (Python's _get_llm_string, chat_models.py:1733-1745): two
// models collide only when the request-shaping configuration matches, and
// every shaping knob rotates the key.
func TestLLMCacheKeyTracksRequestShapingConfig(t *testing.T) {
	base := NewChatModel(modelconfig.WithModel("claude-test")).llmCacheKey()

	searchTool, err := tools.NewFunc(
		"search",
		"searches",
		schema.Object(map[string]schema.Schema{"q": schema.String("query")}, "q"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "ok"}, nil
		},
	)
	if err != nil {
		t.Fatalf("build tool: %v", err)
	}
	strictBound, err := NewChatModel(modelconfig.WithModel("claude-test")).BindToolsStrict([]tools.Tool{searchTool}, true)
	if err != nil {
		t.Fatalf("bind tools strict: %v", err)
	}
	parallel := true
	parallelBound, err := NewChatModel(modelconfig.WithModel("claude-test")).BindToolsWithOptions(
		[]tools.Tool{searchTool},
		language.BindToolsOptions{ParallelToolCalls: &parallel},
	)
	if err != nil {
		t.Fatalf("bind tools with options: %v", err)
	}
	choiceBound, err := NewChatModel(modelconfig.WithModel("claude-test")).BindToolsWithOptions(
		[]tools.Tool{searchTool},
		language.BindToolsOptions{ToolChoice: language.ToolChoiceAuto},
	)
	if err != nil {
		t.Fatalf("bind tools with choice: %v", err)
	}

	type named struct {
		name string
		key  string
	}
	variants := []named{
		{"temperature", NewChatModel(modelconfig.WithModel("claude-test"), modelconfig.WithTemperature(0.3)).llmCacheKey()},
		{"max tokens", NewChatModel(modelconfig.WithModel("claude-test"), modelconfig.WithMaxTokens(64)).llmCacheKey()},
		{"top p", NewChatModel(modelconfig.WithModel("claude-test"), WithTopP(0.5)).llmCacheKey()},
		{"top k", NewChatModel(modelconfig.WithModel("claude-test"), WithTopK(5)).llmCacheKey()},
		{"stop sequences", NewChatModel(modelconfig.WithModel("claude-test"), WithStopSequences([]string{"END"})).llmCacheKey()},
		{"stream usage", NewChatModel(modelconfig.WithModel("claude-test"), WithStreamUsage(false)).llmCacheKey()},
		{"finish signal", NewChatModel(modelconfig.WithModel("claude-test"), WithRequireFinishSignal(true)).llmCacheKey()},
		{"thinking", NewChatModel(modelconfig.WithModel("claude-test")).WithThinking(map[string]any{"type": "enabled", "budget_tokens": 1024}).llmCacheKey()},
		{"effort", NewChatModel(modelconfig.WithModel("claude-test")).WithEffort("low").llmCacheKey()},
		{"context management", NewChatModel(modelconfig.WithModel("claude-test")).WithContextManagement(map[string]any{"edits": []any{}}).llmCacheKey()},
		{"inference geo", NewChatModel(modelconfig.WithModel("claude-test")).WithInferenceGeo("us").llmCacheKey()},
		{"user profile id", NewChatModel(modelconfig.WithModel("claude-test")).WithUserProfileID("profile-1").llmCacheKey()},
		{"output config", NewChatModel(modelconfig.WithModel("claude-test")).WithOutputConfig(map[string]any{"effort": "low"}).llmCacheKey()},
		{"tool choice", choiceBound.(ChatModel).llmCacheKey()},
		{"tool strict", strictBound.llmCacheKey()},
		{"parallel tool calls", parallelBound.(ChatModel).llmCacheKey()},
	}
	toolsBound, err := NewChatModel(modelconfig.WithModel("claude-test")).BindTools([]tools.Tool{searchTool})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	variants = append(variants, named{"tools", toolsBound.(ChatModel).llmCacheKey()})

	seen := map[string]bool{base: true}
	for _, v := range variants {
		if v.key == base {
			t.Fatalf("%s variant collides with the base key", v.name)
		}
		if seen[v.key] {
			t.Fatalf("%s variant collides with an earlier variant", v.name)
		}
		seen[v.key] = true
	}

	// Identical configuration yields an identical key.
	same := NewChatModel(modelconfig.WithModel("claude-test"), modelconfig.WithTemperature(0.3)).llmCacheKey()
	if same != variants[0].key {
		t.Fatalf("identical configs produced different keys:\n%s\n%s", same, variants[0].key)
	}
}

// TestLLMCacheKeyFallbackOnUnencodableConfig covers the marshal-failure
// fallback of llmCacheKey: un-JSON-encodable passthrough config degrades to
// the model identity instead of failing the call over a cache key.
func TestLLMCacheKeyFallbackOnUnencodableConfig(t *testing.T) {
	model := NewChatModel(
		modelconfig.WithModel("claude-test"),
		modelconfig.WithExtra("broken", math.Inf(1)),
	)
	if got, want := model.llmCacheKey(), model.LLMType()+"---"+model.config.Model; got != want {
		t.Fatalf("fallback key = %q, want %q", got, want)
	}
}

// TestGlobalCachePromptSerializationErrorSurfaces ports Python's behavior for
// unserializable cache prompts: dumps() raises inside _generate_with_cache and
// the invoke fails (chat_models.py:2137). An artifact json.Marshal cannot
// encode triggers the same propagation.
func TestGlobalCachePromptSerializationErrorSurfaces(t *testing.T) {
	server, calls := sequentialBodyServer(ratelimitMessagesBody)
	defer server.Close()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	caches.SetLLMCache(cache)
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	bad := messages.Human("hi")
	bad.Artifact = math.Inf(1)
	_, err = model.Invoke(t.Context(), []messages.Message{bad})
	if err == nil || !strings.Contains(err.Error(), "cache prompt serialization") {
		t.Fatalf("err = %v, want the cache prompt serialization error", err)
	}
	if got := calls.Load(); got != 0 {
		t.Fatalf("requests = %d, want 0", got)
	}
}

// TestGlobalCacheStoreErrorSurfaces covers the update-time error branch: the
// cache is installed while the request is in flight, and an unencodable
// artifact then fails the update after a successful request (Python's
// llm_cache.update propagates out of _generate_with_cache the same way,
// chat_models.py:2281-2282).
func TestGlobalCacheStoreErrorSurfaces(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		// The cache appears mid-flight: the consult ran before it existed, the
		// update-after hits it with an unencodable prompt.
		caches.SetLLMCache(mustCache(t))
		_, _ = fmt.Fprint(w, ratelimitMessagesBody)
	}))
	defer server.Close()
	defer caches.SetLLMCache(nil)

	model := cacheTestModel(server.URL)
	bad := messages.Human("hi")
	bad.Artifact = math.Inf(1)
	_, err := model.Invoke(t.Context(), []messages.Message{bad})
	if err == nil || !strings.Contains(err.Error(), "cache prompt serialization") {
		t.Fatalf("err = %v, want the cache prompt serialization error from the update", err)
	}
}

func mustCache(t *testing.T) caches.Cache {
	t.Helper()
	cache, err := caches.NewInMemoryCache()
	if err != nil {
		t.Fatalf("cache: %v", err)
	}
	return cache
}
