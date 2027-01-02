// Package redis implements store.Store on Redis, the Go port of Python's
// langgraph-redis RedisStore (langgraph/store/redis): durable hierarchical
// key-value items with optional semantic (vector) search in a Redis
// instance.
//
// This package is its own Go module (like the sibling checkpoint/redis
// saver). Consumers add it with:
//
//	go get github.com/projanvil/langchain-golang/langgraph/store/redis
//
// Run this module's tests from its own directory (`make test-store-redis`
// from the repo root does the same): the root module's `go test ./...` does
// not cross the nested-module boundary. The tests run fully offline against
// miniredis.
//
// # Storage model (no RediSearch / RedisJSON)
//
// Python's store keeps RedisJSON documents under FT.SEARCH indexes, pushes
// value filters into the query (FT numeric/tag clauses), ranks semantic
// search with a server-side FLAT vector index, and maintains namespace tag
// fields so queries stay case-sensitive and stopword-free. This port
// deliberately uses plain Redis commands only (the same divergence the
// checkpoint/redis saver established), so it works against any
// Redis-compatible server — including miniredis, which supports neither
// module:
//
//	store:{ns}:{key}   HASH
//	    ns          JSON []string — the authoritative, element-wise
//	                namespace (labels escaped, so no key parsing ever
//	                reconstructs it)
//	    key         the item key
//	    value_type  serde type tag ("json" or "json+envelope")
//	    value       serde data — Go-typed JSON envelopes (checkpoint/serde),
//	                so int / []string / nested scalars round-trip exactly
//	                instead of degrading to float64/[]any
//	    created_at  unix microseconds (set fresh on EVERY Put, mirroring
//	                Python's _apply_put_ops)
//	    updated_at  unix microseconds
//	    vectors     JSON map[index field]→[]float64, present only for items
//	                that embedded at least one field
//
// Keys are write-only constructs: namespace labels and the item key are
// backslash-escaped for the two characters that would make a component
// ambiguous inside a colon-joined key (`:` and `\`), and SCAN MATCH patterns
// additionally glob-escape. Keys are never parsed back into components.
//
// Reads enumerate with SCAN and load the matching hashes in pipelined
// batches of 100 (the size of Python's FILTER_READ_SIZE). A hash that
// vanishes between SCAN and HGETALL — e.g. TTL expiry mid-query — is
// skipped, mirroring upstream 148bbc8's expired-row semantics. Filter
// operators ($eq/$ne/$gt/$gte/$lt/$lte), the element-wise namespace-prefix
// match, and offset/limit pagination all run in process AFTER the full
// candidate read (upstream 97c4911's read-everything-then-match, and the Go
// Store contract's filter-before-limit ordering). There is no Setup call and
// no index schema at all.
//
// # Semantic search (brute force)
//
// Without an index (plain New), Put never embeds and Search silently ignores
// SearchOptions.Query, mirroring Python's index=None. With NewWithIndex
// (Python's index={...}), Put embeds the configured fields (the per-call
// index argument overrides them; an empty non-nil slice embeds nothing,
// standing in for put(..., index=False)) and stores the vectors inside the
// item's own hash; Search with a non-empty Query embeds the query, then
// loads every prefix-matching item, cosine-scores each item against the
// max-pool of its field vectors, sorts descending with a deterministic
// (namespace, key) tie-break, and applies offset/limit — scoreless items
// (never embedded) pad the tail at score 0, exactly like Python's
// _batch_search and the in-memory store.
//
// This is brute force by design: there is no server-side vector index, so
// every semantic Search is O(matching items) I/O plus in-process cosine.
// The practical bound is roughly 10^4–10^5 items under a namespace prefix;
// beyond that the upgrade path is a RediSearch-backed implementation of the
// same store.Store interface (FT.CREATE vector fields + KNN), not a tweak to
// this package. Because vectors live inside the item hash and are written by
// a single atomic HSET, there is no index-rebuild surface at all: Python's
// setup() drop-and-recreate under a lock (e6828d4, 93c1c68) and its
// keep-vectors-searchable backfill (0525f45) address a race class this model
// cannot have — a concurrent Search observes either the previous or the new
// complete record, never a torn one. Changing the index config does not
// invalidate stored vectors; they keep ranking under the new config until
// their item is re-Put.
//
// # TTL
//
// Expiration is native Redis EXPIRE only. WithTTL arms every written item
// and WithRefreshOnRead re-arms it on Get/Search hits (only keys that
// currently carry a TTL are refreshed). The Go Store interface has no
// per-put TTL face, so Python's per-op PutOp.ttl is not portable here;
// ttl_minutes/expires_at document fields, the sweeper API (a no-op upstream
// with native TTL), and minute-granularity config have no counterpart.
//
// # Documented divergences from Python
//
//   - No RediSearch/RedisJSON: no FT.* commands, no RedisJSON documents, no
//     setup(), no index schema, no namespace tag fields, no token escaper —
//     structural key escaping replaces all of it. See the storage model
//     above for what replaces each piece.
//   - Key/namespace query validation (upstream _check_key/_check_namespace,
//     51288e5/cab1a1b) exists upstream because RediSearch queries cannot
//     match keys holding control characters or whitespace-only tokens; plain
//     Redis keys store any string, so those rejections have no Go
//     counterpart — any key that passes the shared Go store rules (the same
//     namespace validation as the in-memory store) is storable and readable.
//   - Matching is byte-exact everywhere: case-sensitive reads (upstream
//     824ed8e) and exact element-wise namespace-prefix equality (upstream
//     ca5d796 needed STOPWORDS 0/NOSTEM to approximate this; there is no
//     tokenization here to disable).
//   - Semantic search is brute force (see above), cosine-only: Python's
//     distance_type=inner_product/l2 and vector_storage_type=hash options
//     have no Go face (store.IndexConfig carries dims/embed/fields only).
//   - TTL has no per-put face and no document fields (see TTL above).
//   - No batch/Op surface: the Go Store interface is the direct
//     get/put/delete/search/list_namespaces surface; Python's batch(),
//     abatch(), and op dedup (last-write-wins within a batch) have no
//     counterpart. No sync/async split (context.Context carries
//     cancellation).
//   - Cross-language database sharing is NOT possible: the storage layout
//     (HASH per item vs RedisJSON documents) and the serde byte formats (Go
//     typed envelopes vs JsonPlusRedisSerializer) differ, and Python's typed
//     reader compatibility layer (b77f1f2) is not ported.
//   - Cluster-specific code paths (per-key routing, cursor node pinning) are
//     not ported; the go-redis UniversalClient handles topology.
package redis
