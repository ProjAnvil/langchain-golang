package redis

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	goredis "github.com/redis/go-redis/v9"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint/serde"
	"github.com/projanvil/langchain-golang/langgraph/store"
)

// Store is a Redis-backed store.Store, the Go port of Python's langgraph-redis
// RedisStore. It is safe for concurrent use (the go-redis client manages the
// connection pool; each item hash is written by one atomic HSET, so readers
// observe all-or-nothing records — see doc.go for why this store has no
// index-rebuild race).
//
// Unlike Python's store it needs no Setup call: the storage model uses only
// plain Redis commands (hashes plus SCAN), so there are no RediSearch indexes
// to create or rebuild.
type Store struct {
	client        goredis.UniversalClient
	serde         checkpoint.Serializer
	index         *store.IndexConfig
	ttl           time.Duration
	refreshOnRead bool
	ownsClient    bool
}

var _ store.Store = (*Store)(nil)

// Option configures a Store.
type Option func(*Store)

// WithTTL applies an expiration to every item the Store writes (EXPIRE on
// Put), the Go counterpart of Python's `ttl={"default_ttl": minutes}` config.
// A non-positive ttl (the default) disables TTL management. The Go Store
// interface has no per-put TTL face, so — unlike Python — the TTL is
// necessarily store-wide.
func WithTTL(ttl time.Duration) Option {
	return func(s *Store) { s.ttl = ttl }
}

// WithRefreshOnRead re-applies the configured TTL to an item whenever it is
// read (Get/Search hits), mirroring Python's `ttl={"refresh_on_read": True}`
// config. Only keys that currently carry a TTL are refreshed (a key without
// one is left alone); it is a no-op without WithTTL.
func WithRefreshOnRead(refresh bool) Option {
	return func(s *Store) { s.refreshOnRead = refresh }
}

// New returns a Store on client without a semantic index (Python's
// RedisStore(index=None)): Put does not embed anything and Search ignores
// SearchOptions.Query. New panics on a nil client (programmer error — Python's
// RedisStore likewise cannot function without a connection). The caller keeps
// ownership of client; Close does not close it.
func New(client goredis.UniversalClient, opts ...Option) *Store {
	if client == nil {
		panic("redis: New requires a non-nil redis.UniversalClient")
	}
	return newStore(client, nil, opts...)
}

// NewWithIndex returns a Store on client with semantic search enabled,
// mirroring Python's RedisStore(conn, index={...}): Put embeds each index
// field of the value and stores the vectors in the item hash, and Search with
// a non-empty SearchOptions.Query ranks results by cosine similarity,
// descending (brute force — see doc.go). It panics on a nil client and when
// index.Embed is nil, mirroring the ValueError Python's ensure_embeddings
// raises for embed=None.
func NewWithIndex(client goredis.UniversalClient, index store.IndexConfig, opts ...Option) *Store {
	if client == nil {
		panic("redis: NewWithIndex requires a non-nil redis.UniversalClient")
	}
	if index.Embed == nil {
		panic("redis: NewWithIndex: IndexConfig.Embed must be provided")
	}
	// Copy the fields (Python copies its index_config) and apply the same
	// default Python does: fields or ["$"] → embed the whole value.
	fields := append([]string(nil), index.Fields...)
	if len(fields) == 0 {
		fields = []string{"$"}
	}
	cfg := store.IndexConfig{Dims: index.Dims, Embed: index.Embed, Fields: fields}
	return newStore(client, &cfg, opts...)
}

// newStore assembles the Store behind the exported constructors.
func newStore(client goredis.UniversalClient, index *store.IndexConfig, opts ...Option) *Store {
	s := &Store{
		client: client,
		serde:  serde.NewJSONSerializer(),
		index:  index,
	}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// NewFromConnString parses connString as a Redis URL (`redis://`,
// `rediss://`), verifies connectivity, and returns a Store without a semantic
// index on the new client. The Store owns the client; Close closes it.
func NewFromConnString(ctx context.Context, connString string, opts ...Option) (*Store, error) {
	return newFromConnString(ctx, connString, nil, opts...)
}

// NewWithIndexFromConnString is NewFromConnString with a semantic index (see
// NewWithIndex).
func NewWithIndexFromConnString(ctx context.Context, connString string, index store.IndexConfig, opts ...Option) (*Store, error) {
	if index.Embed == nil {
		panic("redis: NewWithIndexFromConnString: IndexConfig.Embed must be provided")
	}
	return newFromConnString(ctx, connString, &index, opts...)
}

func newFromConnString(ctx context.Context, connString string, index *store.IndexConfig, opts ...Option) (*Store, error) {
	cfg, err := goredis.ParseURL(connString)
	if err != nil {
		return nil, fmt.Errorf("redis store: parse connection string: %w", err)
	}
	client := goredis.NewClient(cfg)
	if err := client.Ping(ctx).Err(); err != nil {
		_ = client.Close()
		return nil, fmt.Errorf("redis store: connect: %w", err)
	}
	s := newStore(client, index, opts...)
	s.ownsClient = true
	return s, nil
}

// Close closes the underlying client when the Store owns it
// (NewFromConnString); for caller-supplied clients it is a no-op.
func (s *Store) Close() error {
	if s.ownsClient {
		return s.client.Close()
	}
	return nil
}

// Get returns the item stored under (namespace, key), or (nil, nil) when no
// such item exists (a TTL-expired item reads exactly like a missing one).
// Mirrors Python's BaseStore.get; namespace labels are validated first, like
// the in-memory store (#9383).
func (s *Store) Get(ctx context.Context, namespace []string, key string) (*store.Item, error) {
	if err := validateNamespaceLabels(namespace); err != nil {
		return nil, err
	}
	fields, err := s.client.HGetAll(ctx, itemKey(namespace, key)).Result()
	if err != nil {
		return nil, fmt.Errorf("redis: get item: %w", err)
	}
	if len(fields) == 0 {
		return nil, nil
	}
	si, err := decodeStoredItem(s.serde, fields)
	if err != nil {
		return nil, fmt.Errorf("redis: get item %v/%q: %w", namespace, key, err)
	}
	if s.refreshOnRead {
		s.refreshTTL(ctx, []string{itemKey(namespace, key)})
	}
	return &si.item, nil
}

// Put stores value under (namespace, key), replacing any existing item (a
// fresh Item is created with both timestamps set to now — CreatedAt is NOT
// preserved across updates, mirroring Python's _apply_put_ops).
//
// When the store has an index (NewWithIndex), each index field of value is
// embedded BEFORE the item is written: an embedding or encoding error returns
// without touching the store, mirroring Python's embed-before-apply batch
// order and the in-memory store. The index argument overrides the configured
// fields for this call: nil uses them as configured; a non-nil slice embeds
// exactly those fields (an empty non-nil slice embeds nothing, standing in
// for Python's put(..., index=False)). On a store without an index, index is
// accepted but ignored. Returns ErrInvalidNamespace when namespace fails
// validation.
func (s *Store) Put(ctx context.Context, namespace []string, key string, value map[string]any, index []string) error {
	if err := validateNamespace(namespace); err != nil {
		return err
	}

	// Embed before encoding or writing: an embedding error must leave the
	// store untouched.
	var fieldVecs map[string][]float64
	if s.index != nil {
		fields := s.index.Fields
		if index != nil {
			fields = index
		}
		var err error
		fieldVecs, err = embedFields(ctx, s.index.Embed, value, fields)
		if err != nil {
			return fmt.Errorf("redis: put %v/%q: %w", namespace, key, err)
		}
	}

	// A nil map encodes as JSON "null" so Get distinguishes Put(nil) (Value
	// nil, matching the in-memory store's cloneValue(nil)) from Put({}) (an
	// empty map); passing the typed nil map straight through the serde would
	// marshal "{}" and lose the distinction.
	vtyp, data := "json", []byte("null")
	if value != nil {
		var err error
		vtyp, data, err = s.serde.DumpsTyped(value)
		if err != nil {
			return fmt.Errorf("redis: put %v/%q: encode value: %w", namespace, key, err)
		}
	}
	fields, err := encodeStoredItem(namespace, key, vtyp, data, time.Now().UTC(), fieldVecs)
	if err != nil {
		return fmt.Errorf("redis: put %v/%q: %w", namespace, key, err)
	}
	// One HSET writes item and vectors together — the atomicity that replaces
	// Python's index-rebuild lock (see doc.go).
	if err := s.client.HSet(ctx, itemKey(namespace, key), fields).Err(); err != nil {
		return fmt.Errorf("redis: put %v/%q: %w", namespace, key, err)
	}
	s.applyTTL(ctx, itemKey(namespace, key))
	return nil
}

// Delete removes the item stored under (namespace, key). It is NOT an error
// when no such item exists. Namespace labels are validated first (#9383): a
// label with an embedded NUL would otherwise delete through another
// namespace's key.
func (s *Store) Delete(ctx context.Context, namespace []string, key string) error {
	if err := validateNamespaceLabels(namespace); err != nil {
		return err
	}
	if err := s.client.Del(ctx, itemKey(namespace, key)).Err(); err != nil {
		return fmt.Errorf("redis: delete item: %w", err)
	}
	return nil
}

// Search returns items whose Namespace has namespacePrefix as a prefix
// (element-wise; an empty prefix matches every namespace), filtered by
// opts.Filter, then paginated by opts.Offset/opts.Limit (a zero/negative
// Limit defaults to 10, Python parity).
//
// The full candidate set under the prefix is read first (SCAN + pipelined
// HGETALL, items that vanish mid-read skipped), and filtering runs BEFORE
// ranking and pagination — the Go Store contract's filter-before-limit
// ordering, and the semantics upstream 97c4911/bb57f22 established for
// client-side filtering. Without a Query — or on a store without an index,
// which drops the query silently — results are ordered deterministically by
// (namespace, key); with an index and a non-empty Query the query is embedded
// and candidates are ranked by cosine similarity, descending, with scoreless
// items padding the tail (see doc.go).
func (s *Store) Search(ctx context.Context, namespacePrefix []string, opts store.SearchOptions) ([]store.SearchItem, error) {
	if err := validateNamespaceLabels(namespacePrefix); err != nil {
		return nil, err
	}
	limit := opts.Limit
	if limit <= 0 {
		limit = 10
	}
	offset := max(opts.Offset, 0)

	// The query is embedded up front, before any read, so an embedder error
	// surfaces even when nothing matches (Python embeds every search query in
	// _embed_search_queries the same way).
	semantic := s.index != nil && opts.Query != ""
	var queryVec []float64
	if semantic {
		var err error
		queryVec, err = s.index.Embed.EmbedQuery(ctx, opts.Query)
		if err != nil {
			return nil, fmt.Errorf("redis: embed query %q: %w", opts.Query, err)
		}
	}

	keys, err := s.scanKeys(ctx, itemScanPattern(namespacePrefix))
	if err != nil {
		return nil, fmt.Errorf("redis: search %v: %w", namespacePrefix, err)
	}
	items, err := s.loadItems(ctx, keys)
	if err != nil {
		return nil, fmt.Errorf("redis: search %v: %w", namespacePrefix, err)
	}

	picks := make([]candidate, 0, len(items))
	for i := range items {
		it := &items[i].item
		// The SCAN pattern is only a pre-filter; the decoded namespace decides.
		if !namespaceHasPrefix(it.Namespace, namespacePrefix) {
			continue
		}
		if opts.Filter != nil && !compareValues(it.Value, opts.Filter) {
			continue
		}
		var vecs [][]float64
		if semantic {
			for _, v := range items[i].vectors {
				vecs = append(vecs, v)
			}
		}
		picks = append(picks, candidate{item: it, vecs: vecs})
	}

	var out []store.SearchItem
	if semantic {
		out = searchRanked(picks, queryVec, offset, limit)
	} else {
		out = searchUnranked(picks, offset, limit)
	}
	if s.refreshOnRead && len(out) > 0 {
		hit := make([]string, len(out))
		for i := range out {
			hit[i] = itemKey(out[i].Namespace, out[i].Key)
		}
		s.refreshTTL(ctx, hit)
	}
	return out, nil
}

// ListNamespaces returns the distinct namespaces present in the store,
// filtered by opts.Prefix (element-wise prefix) and opts.Suffix
// (element-wise suffix), truncated to opts.MaxDepth when set (truncated
// duplicates are deduped), sorted lexicographically by namespace segments,
// then paginated by opts.Offset/opts.Limit (Limit defaults to 100 when
// zero/negative). Every namespace is read and matched in process — upstream
// 97c4911's read-everything-then-match — so prefix/suffix conditions always
// apply to whole labels, byte-exact.
func (s *Store) ListNamespaces(ctx context.Context, opts store.ListNamespacesOptions) ([][]string, error) {
	if err := validateNamespaceLabels(opts.Prefix); err != nil {
		return nil, err
	}
	if err := validateNamespaceLabels(opts.Suffix); err != nil {
		return nil, err
	}
	limit := opts.Limit
	if limit <= 0 {
		limit = 100
	}
	offset := max(opts.Offset, 0)

	keys, err := s.scanKeys(ctx, itemPrefix+"*")
	if err != nil {
		return nil, fmt.Errorf("redis: list namespaces: %w", err)
	}

	// Collect distinct namespaces (one per live item hash), applying the
	// prefix/suffix filters and MaxDepth truncation; a map keyed by the
	// (possibly truncated) joined namespace dedupes after truncation, matching
	// the in-memory store's set-based dedupe.
	unique := make(map[string][]string)
	for start := 0; start < len(keys); start += readBatchSize {
		batch := keys[start:min(start+readBatchSize, len(keys))]
		pipe := s.client.Pipeline()
		cmds := make([]*goredis.StringCmd, len(batch))
		for i, key := range batch {
			cmds[i] = pipe.HGet(ctx, key, fieldNamespace)
		}
		_, _ = pipe.Exec(ctx) // per-command errors checked below
		for i, cmd := range cmds {
			raw, err := cmd.Result()
			if errors.Is(err, goredis.Nil) {
				continue // vanished mid-scan (e.g. TTL expiry): skip
			}
			if err != nil {
				return nil, fmt.Errorf("redis: list namespaces: %w", err)
			}
			var ns []string
			if err := json.Unmarshal([]byte(raw), &ns); err != nil {
				return nil, fmt.Errorf("redis: list namespaces: decode namespace of %q: %w", batch[i], err)
			}
			if len(opts.Prefix) > 0 && !namespaceHasPrefix(ns, opts.Prefix) {
				continue
			}
			if len(opts.Suffix) > 0 && !namespaceHasSuffix(ns, opts.Suffix) {
				continue
			}
			id := ns
			if opts.MaxDepth != nil {
				d := max(*opts.MaxDepth, 0)
				if d < len(ns) {
					id = ns[:d]
				}
			}
			unique[joinNS(id)] = id
		}
	}

	namespaces := make([][]string, 0, len(unique))
	for _, ns := range unique {
		namespaces = append(namespaces, ns)
	}
	// Deterministic order: Python sorts the (truncated) namespace tuples
	// lexicographically; joinNS comparison reproduces that element-wise.
	slices.SortFunc(namespaces, func(a, b []string) int {
		return strings.Compare(joinNS(a), joinNS(b))
	})

	if offset >= len(namespaces) {
		return [][]string{}, nil
	}
	namespaces = namespaces[offset:]
	if limit < len(namespaces) {
		namespaces = namespaces[:limit]
	}
	out := make([][]string, len(namespaces))
	for i, ns := range namespaces {
		out[i] = slices.Clone(ns)
	}
	return out, nil
}

// scanKeys collects every key matching pattern with SCAN.
func (s *Store) scanKeys(ctx context.Context, pattern string) ([]string, error) {
	var keys []string
	var cursor uint64
	for {
		batch, next, err := s.client.Scan(ctx, cursor, pattern, readBatchSize).Result()
		if err != nil {
			return nil, err
		}
		keys = append(keys, batch...)
		cursor = next
		if cursor == 0 {
			return keys, nil
		}
	}
}

// loadItems reads the given item hashes in pipelined batches, decoding each
// into a storedItem. Hashes that vanished between SCAN and HGETALL (TTL
// expiry mid-query) are skipped — upstream 148bbc8's expired-row semantics;
// corrupt rows are reported as errors.
func (s *Store) loadItems(ctx context.Context, keys []string) ([]storedItem, error) {
	out := make([]storedItem, 0, len(keys))
	for start := 0; start < len(keys); start += readBatchSize {
		batch := keys[start:min(start+readBatchSize, len(keys))]
		pipe := s.client.Pipeline()
		cmds := make([]*goredis.MapStringStringCmd, len(batch))
		for i, key := range batch {
			cmds[i] = pipe.HGetAll(ctx, key)
		}
		_, _ = pipe.Exec(ctx) // per-command errors checked below
		for i, cmd := range cmds {
			fields, err := cmd.Result()
			if err != nil && !errors.Is(err, goredis.Nil) {
				return nil, err
			}
			if len(fields) == 0 {
				continue // missing or expired between SCAN and HGETALL
			}
			si, err := decodeStoredItem(s.serde, fields)
			if err != nil {
				return nil, fmt.Errorf("decode item %q: %w", batch[i], err)
			}
			out = append(out, *si)
		}
	}
	return out, nil
}

// applyTTL best-effort EXPIREs keys, mirroring Python's expire_with_retry
// semantics: TTL failures never fail the operation that wrote the keys.
func (s *Store) applyTTL(ctx context.Context, keys ...string) {
	if s.ttl <= 0 || len(keys) == 0 {
		return
	}
	pipe := s.client.Pipeline()
	for _, key := range keys {
		pipe.Expire(ctx, key, s.ttl)
	}
	_, _ = pipe.Exec(ctx) //nolint:errcheck // best-effort by design
}

// refreshTTL re-arms the configured TTL on keys that currently carry one,
// mirroring Python's refresh path (read the remaining TTL, then EXPIRE only
// if the key is expiring at all — a persistent key is never given a TTL by a
// read).
func (s *Store) refreshTTL(ctx context.Context, keys []string) {
	if s.ttl <= 0 || !s.refreshOnRead || len(keys) == 0 {
		return
	}
	pipe := s.client.Pipeline()
	pttls := make([]*goredis.DurationCmd, len(keys))
	for i, key := range keys {
		pttls[i] = pipe.PTTL(ctx, key)
	}
	_, _ = pipe.Exec(ctx) // per-command errors checked below
	var refresh []string
	for i, cmd := range pttls {
		d, err := cmd.Result()
		if err != nil || d <= 0 {
			continue // missing, erroring, or not expiring: leave alone
		}
		refresh = append(refresh, keys[i])
	}
	if len(refresh) == 0 {
		return
	}
	pipe = s.client.Pipeline()
	for _, key := range refresh {
		pipe.Expire(ctx, key, s.ttl)
	}
	_, _ = pipe.Exec(ctx) //nolint:errcheck // best-effort by design
}
