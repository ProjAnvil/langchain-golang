package redis_test

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	goredis "github.com/redis/go-redis/v9"

	"github.com/projanvil/langchain-golang/langgraph/store"
	"github.com/projanvil/langchain-golang/langgraph/store/redis"
	"github.com/projanvil/langchain-golang/langgraph/store/storetest"
)

// newStore starts a fresh miniredis server and returns a Store on it,
// registering cleanup for both.
func newStore(t *testing.T, opts ...redis.Option) (*redis.Store, *miniredis.Miniredis) {
	t.Helper()
	mr := miniredis.RunT(t)
	s := redis.New(goredis.NewClient(&goredis.Options{Addr: mr.Addr()}), opts...)
	return s, mr
}

// newIndexedStore is newStore with a semantic index over the given fields.
func newIndexedStore(t *testing.T, index store.IndexConfig, opts ...redis.Option) (*redis.Store, *miniredis.Miniredis) {
	t.Helper()
	mr := miniredis.RunT(t)
	s := redis.NewWithIndex(goredis.NewClient(&goredis.Options{Addr: mr.Addr()}), index, opts...)
	return s, mr
}

// TestStoreConformance runs the shared Store contract suite against a fresh
// miniredis server per subtest.
func TestStoreConformance(t *testing.T) {
	storetest.Run(t, func(t *testing.T) store.Store {
		s, _ := newStore(t)
		return s
	})
}

// TestNewPanics covers the constructors' programmer-error guards.
func TestNewPanics(t *testing.T) {
	mr := miniredis.RunT(t)
	client := goredis.NewClient(&goredis.Options{Addr: mr.Addr()})

	assertPanics := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic", name)
			}
		}()
		fn()
	}
	assertPanics("nil client", func() { redis.New(nil) })
	assertPanics("nil client with index", func() {
		redis.NewWithIndex(nil, store.IndexConfig{Embed: fakeEmbed{}})
	})
	assertPanics("nil embed", func() {
		redis.NewWithIndex(client, store.IndexConfig{})
	})
	assertPanics("nil embed from conn string", func() {
		_, _ = redis.NewWithIndexFromConnString(t.Context(), "redis://"+mr.Addr(), store.IndexConfig{})
	})
}

// TestNewFromConnString covers the URL constructor: a working server
// round-trips an item, Close (owning the client) breaks further calls, and
// both a malformed URL and an unreachable server fail at construction.
func TestNewFromConnString(t *testing.T) {
	ctx := t.Context()

	mr := miniredis.RunT(t)
	s, err := redis.NewFromConnString(ctx, "redis://"+mr.Addr())
	if err != nil {
		t.Fatalf("NewFromConnString: %v", err)
	}
	if err := s.Put(ctx, []string{"ns"}, "k", map[string]any{"v": 1}, nil); err != nil {
		t.Fatalf("Put: %v", err)
	}
	got, err := s.Get(ctx, []string{"ns"}, "k")
	if err != nil || got == nil {
		t.Fatalf("Get: item=%v err=%v", got, err)
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := s.Get(ctx, []string{"ns"}, "k"); err == nil {
		t.Fatal("Get after Close: expected error, got nil")
	}

	if _, err := redis.NewFromConnString(ctx, "://not a url"); err == nil {
		t.Fatal("NewFromConnString with malformed URL: expected error, got nil")
	}
	dead := miniredis.RunT(t)
	addr := dead.Addr()
	dead.Close()
	if _, err := redis.NewFromConnString(ctx, "redis://"+addr); err == nil {
		t.Fatal("NewFromConnString against a dead server: expected error, got nil")
	}
}

// fakeEmbed is the deterministic rune-bucket embedder shared by the
// semantic tests (see semantic_test.go).
type fakeEmbed struct{ dims int }

func (e fakeEmbed) EmbedDocuments(_ context.Context, texts []string) ([][]float64, error) {
	out := make([][]float64, len(texts))
	for i, text := range texts {
		out[i] = e.embed(text)
	}
	return out, nil
}

func (e fakeEmbed) EmbedQuery(_ context.Context, text string) ([]float64, error) {
	return e.embed(text), nil
}

func (e fakeEmbed) embed(text string) []float64 {
	dims := e.dims
	if dims <= 0 {
		dims = 8
	}
	v := make([]float64, dims)
	for _, r := range text {
		if r < 0 {
			r = -r
		}
		v[int(r)%dims]++
	}
	return v
}

// TestValueTypesRoundTrip pins the serde-fidelity requirement: typed values
// survive a Redis round trip exactly (no float64/[]any degradation), so
// exact-match filters behave like the in-memory store's.
func TestValueTypesRoundTrip(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	val := map[string]any{
		"i":       7,
		"f":       2.5,
		"s":       "x",
		"b":       true,
		"nested":  map[string]any{"deep": 3, "deeper": map[string]any{"n": 4}},
		"list":    []any{"a", 2, 3.5},
		"strings": []string{"p", "q"},
	}
	if err := s.Put(ctx, []string{"ns"}, "k", val, nil); err != nil {
		t.Fatalf("Put: %v", err)
	}
	got, err := s.Get(ctx, []string{"ns"}, "k")
	if err != nil || got == nil {
		t.Fatalf("Get: item=%v err=%v", got, err)
	}
	if !reflect.DeepEqual(got.Value, val) {
		t.Fatalf("Value round trip = %#v, want %#v", got.Value, val)
	}

	// An exact-match filter over a round-tripped int must hit (DeepEqual
	// semantics, as in the in-memory store).
	results, err := s.Search(ctx, []string{"ns"}, store.SearchOptions{
		Filter: map[string]any{"nested": map[string]any{"deep": 3}},
		Limit:  10,
	})
	if err != nil {
		t.Fatalf("Search filter: %v", err)
	}
	if len(results) != 1 || results[0].Key != "k" {
		t.Fatalf("Search filter = %+v, want [k]", results)
	}
}

// TestNilValueRoundTrip: a nil value is stored and reads back as a present
// item with a nil Value (the Go contract stores nil; only the Python batch
// surface treats PutOp(value=None) as a delete).
func TestNilValueRoundTrip(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	if err := s.Put(ctx, []string{"ns"}, "nilkey", nil, nil); err != nil {
		t.Fatalf("Put nil: %v", err)
	}
	got, err := s.Get(ctx, []string{"ns"}, "nilkey")
	if err != nil || got == nil {
		t.Fatalf("Get nil-valued item: item=%v err=%v, want an item", got, err)
	}
	if got.Value != nil {
		t.Fatalf("Value = %#v, want nil", got.Value)
	}
	if got.CreatedAt.IsZero() || got.UpdatedAt.IsZero() {
		t.Fatal("timestamps not set")
	}
	results, err := s.Search(ctx, []string{"ns"}, store.SearchOptions{})
	if err != nil || len(results) != 1 {
		t.Fatalf("Search = %+v err=%v, want the nil-valued item", results, err)
	}
}

// TestUnregisteredValueTypeRejected: a value the serde registry cannot
// encode fails the Put with a "no silent loss" error, and nothing is
// written.
func TestUnregisteredValueTypeRejected(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	type local struct{ X int }
	err := s.Put(ctx, []string{"ns"}, "k", map[string]any{"v": local{1}}, nil)
	if err == nil || !strings.Contains(err.Error(), "unregistered type") {
		t.Fatalf("Put unregistered type: err=%v, want an unregistered-type error", err)
	}
	got, err := s.Get(ctx, []string{"ns"}, "k")
	if err != nil || got != nil {
		t.Fatalf("Get after failed Put: item=%v err=%v, want nil,nil", got, err)
	}
}

// TestEscapedKeysAndGlobLabels pins the escaping boundary semantics: keys
// and labels with separators, backslashes, and glob metacharacters store,
// read, and search exactly (upstream cab1a1b/51288e5 handled these with
// query-escaping and rejections; the structural escape makes both needless).
func TestEscapedKeysAndGlobLabels(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	if err := s.Put(ctx, []string{"a:b"}, "k:1", map[string]any{"v": "colon-ns"}, nil); err != nil {
		t.Fatalf("Put colon label: %v", err)
	}
	if err := s.Put(ctx, []string{"a", "b"}, "k", map[string]any{"v": "split-ns"}, nil); err != nil {
		t.Fatalf("Put split ns: %v", err)
	}
	if err := s.Put(ctx, []string{"w*d"}, "x", map[string]any{"v": "glob-label"}, nil); err != nil {
		t.Fatalf("Put glob label: %v", err)
	}

	got, err := s.Get(ctx, []string{"a:b"}, "k:1")
	if err != nil || got == nil || got.Value["v"] != "colon-ns" {
		t.Fatalf("Get [a:b]/k:1 = (%+v, %v), want the colon-ns item", got, err)
	}
	got, err = s.Get(ctx, []string{"a:b"}, "k") // different key in that namespace
	if err != nil || got != nil {
		t.Fatalf("Get [a:b]/k = (%+v, %v), want nil,nil", got, err)
	}
	got, err = s.Get(ctx, []string{"a", "b"}, "k")
	if err != nil || got == nil || got.Value["v"] != "split-ns" {
		t.Fatalf("Get [a b]/k = (%+v, %v), want the split-ns item", got, err)
	}

	// The SCAN pre-filter must not leak the escaped-separator namespace into
	// the ["a"] prefix match: element-wise, ["a:b"] does not have prefix
	// ["a"].
	results, err := s.Search(ctx, []string{"a"}, store.SearchOptions{Limit: 100})
	if err != nil {
		t.Fatalf("Search [a]: %v", err)
	}
	if len(results) != 1 || results[0].Value["v"] != "split-ns" {
		t.Fatalf("Search [a] = %+v, want only the split-ns item", results)
	}
	// ...and the glob label is matched literally, not as a wildcard.
	results, err = s.Search(ctx, []string{"w*d"}, store.SearchOptions{Limit: 100})
	if err != nil {
		t.Fatalf("Search [w*d]: %v", err)
	}
	if len(results) != 1 || results[0].Value["v"] != "glob-label" {
		t.Fatalf("Search [w*d] = %+v, want the glob-label item", results)
	}
	results, err = s.Search(ctx, []string{"wzd"}, store.SearchOptions{Limit: 100})
	if err != nil || len(results) != 0 {
		t.Fatalf("Search [wzd] = %+v err=%v, want no match", results, err)
	}

	// Delete through the escaped key works too.
	if err := s.Delete(ctx, []string{"a:b"}, "k:1"); err != nil {
		t.Fatalf("Delete [a:b]/k:1: %v", err)
	}
	if got, _ := s.Get(ctx, []string{"a:b"}, "k:1"); got != nil {
		t.Fatalf("Get after Delete = %+v, want nil", got)
	}
}

// TestCaseSensitiveReads pins byte-exact matching (upstream 824ed8e): no
// case folding anywhere.
func TestCaseSensitiveReads(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	if err := s.Put(ctx, []string{"ABC"}, "Key", map[string]any{"v": 1}, nil); err != nil {
		t.Fatalf("Put ABC/Key: %v", err)
	}
	if err := s.Put(ctx, []string{"abc"}, "key", map[string]any{"v": 2}, nil); err != nil {
		t.Fatalf("Put abc/key: %v", err)
	}

	got, err := s.Get(ctx, []string{"ABC"}, "Key")
	if err != nil || got == nil || got.Value["v"] != 1 {
		t.Fatalf("Get ABC/Key = (%+v, %v)", got, err)
	}
	if got, err = s.Get(ctx, []string{"ABC"}, "key"); err != nil || got != nil {
		t.Fatalf("Get ABC/key = (%+v, %v), want nil,nil (case-sensitive)", got, err)
	}
	results, err := s.Search(ctx, []string{"ABC"}, store.SearchOptions{Limit: 10})
	if err != nil || len(results) != 1 || results[0].Value["v"] != 1 {
		t.Fatalf("Search [ABC] = %+v err=%v, want only the ABC item", results, err)
	}
	namespaces, err := s.ListNamespaces(ctx, store.ListNamespacesOptions{Prefix: []string{"ABC"}})
	if err != nil || len(namespaces) != 1 || !reflect.DeepEqual(namespaces[0], []string{"ABC"}) {
		t.Fatalf("ListNamespaces prefix ABC = %v err=%v, want [[ABC]]", namespaces, err)
	}
}

// TestTTLExpiry pins native-Redis TTL semantics: an expired item reads like
// a missing one, everywhere (upstream 148bbc8's expired-row behavior).
func TestTTLExpiry(t *testing.T) {
	ctx := t.Context()
	s, mr := newStore(t, redis.WithTTL(time.Second))

	if err := s.Put(ctx, []string{"t"}, "k", map[string]any{"v": 1}, nil); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if got, err := s.Get(ctx, []string{"t"}, "k"); err != nil || got == nil {
		t.Fatalf("Get before expiry = (%+v, %v)", got, err)
	}
	mr.FastForward(2 * time.Second)

	if got, err := s.Get(ctx, []string{"t"}, "k"); err != nil || got != nil {
		t.Fatalf("Get after expiry = (%+v, %v), want nil,nil", got, err)
	}
	results, err := s.Search(ctx, []string{"t"}, store.SearchOptions{})
	if err != nil || len(results) != 0 {
		t.Fatalf("Search after expiry = %+v err=%v, want empty", results, err)
	}
	namespaces, err := s.ListNamespaces(ctx, store.ListNamespacesOptions{})
	if err != nil || len(namespaces) != 0 {
		t.Fatalf("ListNamespaces after expiry = %v err=%v, want empty", namespaces, err)
	}
	// Re-putting an expired key works.
	if err := s.Put(ctx, []string{"t"}, "k", map[string]any{"v": 2}, nil); err != nil {
		t.Fatalf("re-Put: %v", err)
	}
	if got, _ := s.Get(ctx, []string{"t"}, "k"); got == nil || got.Value["v"] != 2 {
		t.Fatalf("Get after re-Put = %+v, want the new value", got)
	}
}

// TestRefreshOnRead pins WithRefreshOnRead: a hit re-arms the TTL so an item
// read near its expiry outlives it. (miniredis enforces a minimum TTL of
// 1s, so the timings use second granularity: a 2s TTL read at 1.5s.)
func TestRefreshOnRead(t *testing.T) {
	ctx := t.Context()
	s, mr := newStore(t, redis.WithTTL(2*time.Second), redis.WithRefreshOnRead(true))

	if err := s.Put(ctx, []string{"t"}, "k", map[string]any{"v": 1}, nil); err != nil {
		t.Fatalf("Put: %v", err)
	}
	// Advance to 1.5s of the 2s TTL, read (refresh to a fresh 2s), advance
	// another 1.5s: without the refresh the item would have expired at 2s.
	mr.FastForward(1500 * time.Millisecond)
	if got, _ := s.Get(ctx, []string{"t"}, "k"); got == nil {
		t.Fatal("Get before refresh window returned nil")
	}
	mr.FastForward(1500 * time.Millisecond)
	if got, err := s.Get(ctx, []string{"t"}, "k"); err != nil || got == nil {
		t.Fatalf("Get after refreshed window = (%+v, %v), want the item (refreshed)", got, err)
	}
	// Search hits refresh too.
	mr.FastForward(1500 * time.Millisecond)
	if results, err := s.Search(ctx, []string{"t"}, store.SearchOptions{}); err != nil || len(results) != 1 {
		t.Fatalf("Search = %+v err=%v, want the item", results, err)
	}
	mr.FastForward(1500 * time.Millisecond)
	if got, _ := s.Get(ctx, []string{"t"}, "k"); got == nil {
		t.Fatal("Get after search-refresh returned nil")
	}
	// Eventually it still expires.
	mr.FastForward(3 * time.Second)
	if got, err := s.Get(ctx, []string{"t"}, "k"); err != nil || got != nil {
		t.Fatalf("Get after final expiry = (%+v, %v), want nil,nil", got, err)
	}
}

// TestRefreshDoesNotArmUnttlKeys: refresh-on-read only re-arms keys that
// already carry a TTL — a persistent item written by a TTL-less store stays
// persistent even when read through a refreshing store.
func TestRefreshDoesNotArmUnttlKeys(t *testing.T) {
	ctx := t.Context()
	mr := miniredis.RunT(t)

	writer := redis.New(goredis.NewClient(&goredis.Options{Addr: mr.Addr()}))
	if err := writer.Put(ctx, []string{"t"}, "k", map[string]any{"v": 1}, nil); err != nil {
		t.Fatalf("Put: %v", err)
	}
	refresher := redis.New(goredis.NewClient(&goredis.Options{Addr: mr.Addr()}),
		redis.WithTTL(time.Minute), redis.WithRefreshOnRead(true))
	if _, err := refresher.Get(ctx, []string{"t"}, "k"); err != nil {
		t.Fatalf("Get via refresher: %v", err)
	}
	client := goredis.NewClient(&goredis.Options{Addr: mr.Addr()})
	ttl, err := client.PTTL(ctx, "store:t:k").Result()
	if err != nil {
		t.Fatalf("PTTL: %v", err)
	}
	if ttl != -1*time.Nanosecond {
		t.Fatalf("PTTL after refresh = %v, want -1 (still persistent)", ttl)
	}
}

// TestPutRejectsInvalidNamespaceLocal spot-checks the validation surface the
// conformance suite already covers exhaustively, at the constructor-visible
// boundary: the error must be recognizable as store.ErrInvalidNamespace.
func TestPutRejectsInvalidNamespaceLocal(t *testing.T) {
	ctx := t.Context()
	s, _ := newStore(t)

	if err := s.Put(ctx, []string{"langgraph", "x"}, "k", map[string]any{"v": 1}, nil); err == nil {
		t.Fatal("Put langgraph root: expected error")
	} else if !strings.Contains(err.Error(), "invalid namespace") {
		t.Fatalf("Put langgraph root error = %v, want an invalid-namespace error", err)
	}
}
