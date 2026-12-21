// Package caches provides the base-cache contract mirroring langchain_core.caches.
package caches

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sync"

	"github.com/projanvil/langchain-golang/core/messages"
)

// Generation is a single cached model output, mirroring
// langchain_core.outputs.Generation (the element type of BaseCache's
// RETURN_VAL_TYPE).
type Generation struct {
	Text           string         `json:"text"`
	GenerationInfo map[string]any `json:"generation_info,omitempty"`
	// Message optionally carries the full chat message behind the
	// generation, mirroring Python's ChatGeneration.message. BaseChatModel
	// caches full chat generations (_generate_with_cache stores
	// result.generations, chat_models.py:2281-2282), so the Go chat-model
	// adapters store the assistant message here and cache hits reconstruct
	// tool calls and response metadata losslessly — Python's
	// _convert_cached_generations (chat_models.py:1560-1599) replays the
	// stored message when present and only falls back to a plain AI text
	// message (built from Text, with GenerationInfo as response metadata)
	// for bare Generation entries. Nil keeps this a text-only generation,
	// exactly like the values the agent-level cache writes.
	Message *messages.Message `json:"message,omitempty"`
}

// Cache is the caching layer for LLMs and chat models, mirroring
// langchain_core.caches.BaseCache: look up, update, and clear values keyed
// by the (prompt, llmString) pair, where llmString serializes the model
// configuration.
type Cache interface {
	Lookup(ctx context.Context, prompt string, llmString string) ([]Generation, bool, error)
	Update(ctx context.Context, prompt string, llmString string, returnVal []Generation) error
	Clear(ctx context.Context) error
}

// The LLM cache global (Python's globals.get_llm_cache / set_llm_cache over
// a module-level _llm_cache). Python needs no lock; the Go port guards the
// package-level variable with an RWMutex so concurrent Set/Get is race-free.
var (
	llmCacheMu sync.RWMutex
	llmCache   Cache
)

// GetLLMCache returns the global LLM cache, or nil when none is set
// (Python's get_llm_cache).
func GetLLMCache() Cache {
	llmCacheMu.RLock()
	defer llmCacheMu.RUnlock()
	return llmCache
}

// SetLLMCache installs cache as the global LLM cache; a nil cache clears it
// (Python's set_llm_cache).
func SetLLMCache(cache Cache) {
	llmCacheMu.Lock()
	defer llmCacheMu.Unlock()
	llmCache = cache
}

// InMemoryCacheOption configures a new InMemoryCache; options are applied by
// NewInMemoryCache and may reject invalid settings with an error.
type InMemoryCacheOption func(*InMemoryCache) error

// WithMaxSize caps the cache at maxSize entries, evicting the oldest entries
// once full. Values <= 0 are rejected, mirroring the ValueError Python's
// InMemoryCache(maxsize=...) raises.
func WithMaxSize(maxSize int) InMemoryCacheOption {
	return func(cache *InMemoryCache) error {
		if maxSize <= 0 {
			return errors.New("maxsize must be greater than 0")
		}
		cache.maxSize = maxSize
		return nil
	}
}

// InMemoryCache stores generations in memory keyed by (prompt, llmString),
// mirroring Python's InMemoryCache. It is safe for concurrent use and
// returns deep-cloned generations so callers never share mutable state with
// the cache.
type InMemoryCache struct {
	mu      sync.RWMutex
	entries map[cacheKey][]Generation
	order   []cacheKey
	maxSize int
}

type cacheKey struct {
	prompt    string
	llmString string
}

// NewInMemoryCache creates an empty cache, applying opts in order; the first
// failing option aborts construction and is returned.
func NewInMemoryCache(opts ...InMemoryCacheOption) (*InMemoryCache, error) {
	cache := &InMemoryCache{
		entries: make(map[cacheKey][]Generation),
	}
	for _, opt := range opts {
		if err := opt(cache); err != nil {
			return nil, err
		}
	}
	return cache, nil
}

// Lookup returns a copy of the generations cached for the (prompt, llmString)
// pair and whether a hit was found (Python's lookup). A miss returns
// (nil, false, nil).
func (c *InMemoryCache) Lookup(_ context.Context, prompt string, llmString string) ([]Generation, bool, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()

	generations, ok := c.entries[cacheKey{prompt: prompt, llmString: llmString}]
	if !ok {
		return nil, false, nil
	}
	return cloneGenerations(generations), true, nil
}

// Update stores a copy of returnVal under the (prompt, llmString) pair
// (Python's update), evicting the oldest entry once the maxSize cap is
// reached. Repeated updates for the same key keep its original position.
func (c *InMemoryCache) Update(_ context.Context, prompt string, llmString string, returnVal []Generation) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	key := cacheKey{prompt: prompt, llmString: llmString}
	if _, exists := c.entries[key]; !exists {
		if c.maxSize > 0 && len(c.entries) == c.maxSize {
			c.evictOldest()
		}
		c.order = append(c.order, key)
	}
	c.entries[key] = cloneGenerations(returnVal)
	return nil
}

// Clear removes every cached entry (Python's clear).
func (c *InMemoryCache) Clear(context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.entries = make(map[cacheKey][]Generation)
	c.order = nil
	return nil
}

// Len reports the number of cached (prompt, llmString) entries.
func (c *InMemoryCache) Len() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.entries)
}

// MaxSize returns the configured entry cap, or 0 when the cache is
// unbounded.
func (c *InMemoryCache) MaxSize() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.maxSize
}

func (c *InMemoryCache) evictOldest() {
	if len(c.order) == 0 {
		return
	}
	oldest := c.order[0]
	c.order = c.order[1:]
	delete(c.entries, oldest)
}

func cloneGenerations(generations []Generation) []Generation {
	if len(generations) == 0 {
		return nil
	}
	cloned := make([]Generation, len(generations))
	for i, generation := range generations {
		cloned[i] = generation
		if generation.GenerationInfo != nil {
			cloned[i].GenerationInfo = cloneMap(generation.GenerationInfo)
		}
		if generation.Message != nil {
			// Deep-clone the stored message through the JSON codec (its wire
			// representation) so a cache hit never shares mutable state — the
			// same isolation Python's pydantic model_copy gives _convert_cached_
			// generations (chat_models.py:1590-1597).
			cloned[i].Message = cloneMessage(*generation.Message)
		}
	}
	return cloned
}

// cloneMessage deep-copies a message via its JSON codec, the same
// representation the cache persists. Marshal/unmarshal failures are not
// reachable for codec-shaped messages; the fallback shares the value rather
// than failing the cache operation.
func cloneMessage(msg messages.Message) *messages.Message {
	var out messages.Message
	encoded, err := json.Marshal(msg)
	if err != nil {
		out = msg
		return &out
	}
	if err := json.Unmarshal(encoded, &out); err != nil {
		out = msg
	}
	return &out
}

func cloneMap(input map[string]any) map[string]any {
	if len(input) == 0 {
		return nil
	}
	cloned := make(map[string]any, len(input))
	maps.Copy(cloned, input)
	return cloned
}

func (k cacheKey) String() string {
	return fmt.Sprintf("%s/%s", k.prompt, k.llmString)
}
