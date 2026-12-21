package stores

import (
	"context"
	"strings"
	"sync"
)

// KeyValue pairs a key with the value stored under it, the Go spelling of
// Python's (key, value) tuples passed to mset.
type KeyValue[V any] struct {
	Key   string
	Value V
}

// MaybeValue is one lookup result: Found distinguishes a stored zero value
// from a missing key, standing in for the value-vs-nil distinction of
// Python's mget.
type MaybeValue[V any] struct {
	Value V
	Found bool
}

// BaseStore is the abstract key-value store interface, mirroring
// langchain_core.stores.BaseStore. Methods accept batches only (never single
// keys) to encourage round-trip-efficient use, and YieldKeys lists keys with
// an optional prefix.
type BaseStore[V any] interface {
	MGet(ctx context.Context, keys []string) ([]MaybeValue[V], error)
	MSet(ctx context.Context, keyValuePairs []KeyValue[V]) error
	MDelete(ctx context.Context, keys []string) error
	YieldKeys(ctx context.Context, prefix string) ([]string, error)
}

// InMemoryStore is a dictionary-backed store for arbitrary value types,
// mirroring Python's InMemoryStore (via InMemoryBaseStore). It is safe for
// concurrent use.
type InMemoryStore[V any] struct {
	mu    sync.RWMutex
	store map[string]V
}

// NewInMemoryStore creates an empty store.
func NewInMemoryStore[V any]() *InMemoryStore[V] {
	return &InMemoryStore[V]{
		store: make(map[string]V),
	}
}

// MGet returns the values stored under keys, in key order; Found is false
// for missing keys (Python's mget).
func (s *InMemoryStore[V]) MGet(_ context.Context, keys []string) ([]MaybeValue[V], error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	values := make([]MaybeValue[V], len(keys))
	for i, key := range keys {
		value, ok := s.store[key]
		values[i] = MaybeValue[V]{Value: value, Found: ok}
	}
	return values, nil
}

// MSet stores each key-value pair, overwriting existing keys
// (Python's mset).
func (s *InMemoryStore[V]) MSet(_ context.Context, keyValuePairs []KeyValue[V]) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, pair := range keyValuePairs {
		s.store[pair.Key] = pair.Value
	}
	return nil
}

// MDelete removes the given keys; unknown keys are ignored
// (Python's mdelete).
func (s *InMemoryStore[V]) MDelete(_ context.Context, keys []string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, key := range keys {
		delete(s.store, key)
	}
	return nil
}

// YieldKeys returns the stored keys, filtered to those starting with prefix
// when prefix is non-empty (Python's yield_keys). The order is unspecified.
func (s *InMemoryStore[V]) YieldKeys(_ context.Context, prefix string) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	keys := make([]string, 0, len(s.store))
	for key := range s.store {
		if prefix == "" || strings.HasPrefix(key, prefix) {
			keys = append(keys, key)
		}
	}
	return keys, nil
}

// InMemoryByteStore is an in-memory store for byte values, mirroring
// Python's InMemoryByteStore. Stored and returned byte slices are cloned, so
// callers never share mutable state with the store, and it is safe for
// concurrent use.
type InMemoryByteStore struct {
	mu    sync.RWMutex
	store map[string][]byte
}

// NewInMemoryByteStore creates an empty byte store.
func NewInMemoryByteStore() *InMemoryByteStore {
	return &InMemoryByteStore{
		store: make(map[string][]byte),
	}
}

// MGet returns cloned byte values for keys, in key order; Found is false for
// missing keys (Python's mget).
func (s *InMemoryByteStore) MGet(_ context.Context, keys []string) ([]MaybeValue[[]byte], error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	values := make([]MaybeValue[[]byte], len(keys))
	for i, key := range keys {
		value, ok := s.store[key]
		values[i] = MaybeValue[[]byte]{Value: cloneBytes(value), Found: ok}
	}
	return values, nil
}

// MSet stores each key-value pair, overwriting existing keys and cloning the
// byte values (Python's mset).
func (s *InMemoryByteStore) MSet(_ context.Context, keyValuePairs []KeyValue[[]byte]) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, pair := range keyValuePairs {
		s.store[pair.Key] = cloneBytes(pair.Value)
	}
	return nil
}

// MDelete removes the given keys; unknown keys are ignored
// (Python's mdelete).
func (s *InMemoryByteStore) MDelete(_ context.Context, keys []string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, key := range keys {
		delete(s.store, key)
	}
	return nil
}

// YieldKeys returns the stored keys, filtered to those starting with prefix
// when prefix is non-empty (Python's yield_keys). The order is unspecified.
func (s *InMemoryByteStore) YieldKeys(_ context.Context, prefix string) ([]string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	keys := make([]string, 0, len(s.store))
	for key := range s.store {
		if prefix == "" || strings.HasPrefix(key, prefix) {
			keys = append(keys, key)
		}
	}
	return keys, nil
}

func cloneBytes(input []byte) []byte {
	if len(input) == 0 {
		return nil
	}
	cloned := make([]byte, len(input))
	copy(cloned, input)
	return cloned
}
