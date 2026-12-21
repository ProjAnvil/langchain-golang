package caches

import (
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
)

func cacheItem(itemID string) (string, string, []Generation) {
	return "prompt" + itemID, "llm_string" + itemID, []Generation{{Text: "text" + itemID}}
}

func TestInMemoryCacheInitialization(t *testing.T) {
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}
	if cache.MaxSize() != 0 {
		t.Fatalf("expected unlimited max size, got %d", cache.MaxSize())
	}
	if cache.Len() != 0 {
		t.Fatalf("expected empty cache, got %d entries", cache.Len())
	}

	cacheWithMaxSize, err := NewInMemoryCache(WithMaxSize(2))
	if err != nil {
		t.Fatalf("new cache with max size: %v", err)
	}
	if cacheWithMaxSize.MaxSize() != 2 {
		t.Fatalf("max size mismatch: got %d", cacheWithMaxSize.MaxSize())
	}

	if _, err := NewInMemoryCache(WithMaxSize(0)); err == nil {
		t.Fatal("expected max size validation error")
	}
}

func TestInMemoryCacheLookup(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	prompt, llmString, generations := cacheItem("1")
	if err := cache.Update(ctx, prompt, llmString, generations); err != nil {
		t.Fatalf("update: %v", err)
	}

	got, ok, err := cache.Lookup(ctx, prompt, llmString)
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	if !reflect.DeepEqual(got, generations) {
		t.Fatalf("generations mismatch:\n got %#v\nwant %#v", got, generations)
	}

	_, ok, err = cache.Lookup(ctx, "prompt2", "llm_string2")
	if err != nil {
		t.Fatalf("lookup missing: %v", err)
	}
	if ok {
		t.Fatal("expected cache miss")
	}
}

func TestInMemoryCacheUpdateWithNoMaxSize(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	prompt, llmString, generations := cacheItem("1")
	if err := cache.Update(ctx, prompt, llmString, generations); err != nil {
		t.Fatalf("update: %v", err)
	}

	got, ok, err := cache.Lookup(ctx, prompt, llmString)
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok || !reflect.DeepEqual(got, generations) {
		t.Fatalf("lookup mismatch: ok=%v got=%#v want=%#v", ok, got, generations)
	}
}

func TestInMemoryCacheUpdateWithMaxSizeEvictsOldest(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache(WithMaxSize(2))
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	prompt1, llmString1, generations1 := cacheItem("1")
	prompt2, llmString2, generations2 := cacheItem("2")
	prompt3, llmString3, generations3 := cacheItem("3")

	if err := cache.Update(ctx, prompt1, llmString1, generations1); err != nil {
		t.Fatalf("update 1: %v", err)
	}
	if err := cache.Update(ctx, prompt2, llmString2, generations2); err != nil {
		t.Fatalf("update 2: %v", err)
	}
	if err := cache.Update(ctx, prompt3, llmString3, generations3); err != nil {
		t.Fatalf("update 3: %v", err)
	}

	if _, ok, err := cache.Lookup(ctx, prompt1, llmString1); err != nil {
		t.Fatalf("lookup evicted: %v", err)
	} else if ok {
		t.Fatal("expected oldest cache entry to be evicted")
	}
	assertCacheHit(t, cache, prompt2, llmString2, generations2)
	assertCacheHit(t, cache, prompt3, llmString3, generations3)
}

func TestInMemoryCacheClear(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	prompt, llmString, generations := cacheItem("1")
	if err := cache.Update(ctx, prompt, llmString, generations); err != nil {
		t.Fatalf("update: %v", err)
	}
	if err := cache.Clear(ctx); err != nil {
		t.Fatalf("clear: %v", err)
	}
	if _, ok, err := cache.Lookup(ctx, prompt, llmString); err != nil {
		t.Fatalf("lookup after clear: %v", err)
	} else if ok {
		t.Fatal("expected cache miss after clear")
	}
}

func TestInMemoryCacheLookupReturnsCopy(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	prompt, llmString, generations := cacheItem("1")
	if err := cache.Update(ctx, prompt, llmString, generations); err != nil {
		t.Fatalf("update: %v", err)
	}
	got, ok, err := cache.Lookup(ctx, prompt, llmString)
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	got[0].Text = "mutated"

	again, ok, err := cache.Lookup(ctx, prompt, llmString)
	if err != nil {
		t.Fatalf("lookup again: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	if again[0].Text != "text1" {
		t.Fatalf("cache exposed internal generation slice: got %q", again[0].Text)
	}
}

func TestInMemoryCacheUpdateWithEmptyGenerations(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	if err := cache.Update(ctx, "prompt", "llm_string", nil); err != nil {
		t.Fatalf("update: %v", err)
	}
	got, ok, err := cache.Lookup(ctx, "prompt", "llm_string")
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit for empty generations entry")
	}
	if got != nil {
		t.Fatalf("expected nil generations, got %#v", got)
	}
}

func TestInMemoryCacheLookupClonesGenerationInfo(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	generations := []Generation{{
		Text:           "text1",
		GenerationInfo: map[string]any{"finish_reason": "stop"},
	}}
	if err := cache.Update(ctx, "prompt", "llm_string", generations); err != nil {
		t.Fatalf("update: %v", err)
	}

	// Mutating the caller's map after Update must not affect the cached copy.
	generations[0].GenerationInfo["finish_reason"] = "mutated"

	got, ok, err := cache.Lookup(ctx, "prompt", "llm_string")
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	if got[0].GenerationInfo["finish_reason"] != "stop" {
		t.Fatalf("cache did not clone generation info on update: got %v", got[0].GenerationInfo["finish_reason"])
	}

	// Mutating the map returned by Lookup must not affect the cached copy.
	got[0].GenerationInfo["finish_reason"] = "mutated"
	again, ok, err := cache.Lookup(ctx, "prompt", "llm_string")
	if err != nil {
		t.Fatalf("lookup again: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	if again[0].GenerationInfo["finish_reason"] != "stop" {
		t.Fatalf("cache exposed internal generation info map: got %v", again[0].GenerationInfo["finish_reason"])
	}
}

func TestInMemoryCacheEmptyGenerationInfoBecomesNil(t *testing.T) {
	ctx := t.Context()
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}

	generations := []Generation{{
		Text:           "text1",
		GenerationInfo: map[string]any{},
	}}
	if err := cache.Update(ctx, "prompt", "llm_string", generations); err != nil {
		t.Fatalf("update: %v", err)
	}
	got, ok, err := cache.Lookup(ctx, "prompt", "llm_string")
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatal("expected cache hit")
	}
	if got[0].GenerationInfo != nil {
		t.Fatalf("expected nil generation info for empty map, got %#v", got[0].GenerationInfo)
	}
}

func TestInMemoryCacheEvictOldestWithEmptyOrder(t *testing.T) {
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}
	// evictOldest is a no-op when the eviction order is empty.
	cache.evictOldest()
	if cache.Len() != 0 {
		t.Fatalf("expected empty cache, got %d entries", cache.Len())
	}
}

func TestCacheKeyString(t *testing.T) {
	key := cacheKey{prompt: "hello", llmString: "gpt"}
	if got, want := key.String(), "hello/gpt"; got != want {
		t.Fatalf("String() = %q, want %q", got, want)
	}
}

func assertCacheHit(t *testing.T, cache *InMemoryCache, prompt string, llmString string, want []Generation) {
	t.Helper()
	got, ok, err := cache.Lookup(t.Context(), prompt, llmString)
	if err != nil {
		t.Fatalf("lookup: %v", err)
	}
	if !ok {
		t.Fatalf("expected cache hit for %q/%q", prompt, llmString)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("generations mismatch:\n got %#v\nwant %#v", got, want)
	}
}

// TestInMemoryCacheLookupClonesStoredMessage pins the stored-message
// isolation for chat-model caching (Python replays cached ChatGenerations
// through _convert_cached_generations, chat_models.py:1576-1599, with
// model_copy isolation on hits): a hit returns a deep copy of
// Generation.Message, so mutating the returned message never touches the
// cache and vice versa.
func TestInMemoryCacheLookupClonesStoredMessage(t *testing.T) {
	cache, err := NewInMemoryCache()
	if err != nil {
		t.Fatalf("new cache: %v", err)
	}
	stored := messages.AI("hello")
	stored.ID = "msg_1"
	stored.ToolCalls = []messages.ToolCall{{ID: "call_1", Name: "search"}}
	err = cache.Update(t.Context(), "prompt", "llm", []Generation{{Text: "hello", Message: &stored}})
	if err != nil {
		t.Fatalf("update: %v", err)
	}

	got, ok, err := cache.Lookup(t.Context(), "prompt", "llm")
	if err != nil || !ok {
		t.Fatalf("lookup: ok=%v err=%v", ok, err)
	}
	if got[0].Message == nil || got[0].Message.ID != "msg_1" || len(got[0].Message.ToolCalls) != 1 {
		t.Fatalf("stored message not replayed: %#v", got[0].Message)
	}

	// Mutating the returned copy leaves the cache untouched.
	got[0].Message.ID = "mutated"
	got[0].Message.ToolCalls[0].Name = "mutated"
	again, ok, err := cache.Lookup(t.Context(), "prompt", "llm")
	if err != nil || !ok {
		t.Fatalf("second lookup: ok=%v err=%v", ok, err)
	}
	if again[0].Message.ID != "msg_1" || again[0].Message.ToolCalls[0].Name != "search" {
		t.Fatalf("cache leaked mutable state: %#v", again[0].Message)
	}
}
