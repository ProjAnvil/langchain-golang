package embeddings

// cache.go ports langchain_classic's CacheBackedEmbeddings (embeddings/cache.py):
// a wrapper that caches embeddings in a key-value store to avoid recomputing
// them for the same text. By default only document embeddings are cached; a
// query store opts queries into caching too. The from-bytes-store variant
// hashes keys under a namespace (segregating models) and stores JSON-encoded
// vectors, mirroring from_bytes_store with its key-encoder algorithms.

import (
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"

	"golang.org/x/crypto/blake2b"

	"github.com/google/uuid"
	"github.com/projanvil/langchain-golang/core/stores"
)

// CacheBackedEmbeddings caches another embedder's results in a store
// (Python langchain_classic.embeddings.cache.CacheBackedEmbeddings).
// Document embeddings always go through DocumentStore; EmbedQuery caches
// only when QueryStore is non-nil, matching Python's default of not caching
// queries.
type CacheBackedEmbeddings struct {
	// Underlying computes embeddings on cache misses.
	Underlying Embeddings
	// DocumentStore caches document embeddings keyed by the raw text.
	DocumentStore stores.BaseStore[[]float64]
	// QueryStore caches query embeddings when non-nil.
	QueryStore stores.BaseStore[[]float64]
	// BatchSize chunks miss computation and store updates; <= 0 embeds all
	// misses at once (Python's batch_iterate(None) behavior).
	BatchSize int
}

// CacheBackedEmbeddingsOption configures NewCacheBackedEmbeddings.
type CacheBackedEmbeddingsOption func(*CacheBackedEmbeddings)

// WithEmbeddingsBatchSize sets the number of missing documents embedded
// between store updates (Python's batch_size).
func WithEmbeddingsBatchSize(size int) CacheBackedEmbeddingsOption {
	return func(c *CacheBackedEmbeddings) { c.BatchSize = size }
}

// WithQueryEmbeddingStore enables query caching through the given store
// (Python's query_embedding_store; queries are uncached when unset).
func WithQueryEmbeddingStore(store stores.BaseStore[[]float64]) CacheBackedEmbeddingsOption {
	return func(c *CacheBackedEmbeddings) { c.QueryStore = store }
}

// NewCacheBackedEmbeddings wraps underlying with document caching through
// documentStore. A nil documentStore fails the first use loudly.
func NewCacheBackedEmbeddings(underlying Embeddings, documentStore stores.BaseStore[[]float64], opts ...CacheBackedEmbeddingsOption) *CacheBackedEmbeddings {
	c := &CacheBackedEmbeddings{
		Underlying:    underlying,
		DocumentStore: documentStore,
	}
	for _, opt := range opts {
		opt(c)
	}
	return c
}

// EmbedDocuments returns the cached embeddings for texts, computing and
// storing the missing ones through the underlying embedder in BatchSize
// chunks (Python embed_documents: mget → batched embed → mset).
func (c *CacheBackedEmbeddings) EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error) {
	if c.Underlying == nil {
		return nil, fmt.Errorf("embeddings: CacheBackedEmbeddings has no underlying embedder")
	}
	if c.DocumentStore == nil {
		return nil, fmt.Errorf("embeddings: CacheBackedEmbeddings has no document store")
	}
	cached, err := c.DocumentStore.MGet(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embeddings: document cache lookup: %w", err)
	}
	vectors := make([][]float64, len(texts))
	missing := make([]int, 0, len(texts))
	for i, maybe := range cached {
		if maybe.Found {
			vectors[i] = maybe.Value
			continue
		}
		missing = append(missing, i)
	}
	step := c.BatchSize
	if step <= 0 {
		step = len(missing) // all misses at once (Python batch_iterate(None))
	}
	for start := 0; start < len(missing); start += step {
		end := start + step
		if end > len(missing) {
			end = len(missing)
		}
		chunk := missing[start:end]
		chunkTexts := make([]string, len(chunk))
		for i, idx := range chunk {
			chunkTexts[i] = texts[idx]
		}
		computed, err := c.Underlying.EmbedDocuments(ctx, chunkTexts)
		if err != nil {
			return nil, fmt.Errorf("embeddings: underlying embed: %w", err)
		}
		if len(computed) != len(chunk) {
			return nil, fmt.Errorf("embeddings: underlying embedder returned %d vectors for %d texts", len(computed), len(chunk))
		}
		pairs := make([]stores.KeyValue[[]float64], len(chunk))
		for i, idx := range chunk {
			pairs[i] = stores.KeyValue[[]float64]{Key: texts[idx], Value: computed[i]}
			vectors[idx] = computed[i]
		}
		if err := c.DocumentStore.MSet(ctx, pairs); err != nil {
			return nil, fmt.Errorf("embeddings: document cache store: %w", err)
		}
	}
	return vectors, nil
}

// EmbedQuery passes through to the underlying embedder unless a query store
// is configured (Python embed_query).
func (c *CacheBackedEmbeddings) EmbedQuery(ctx context.Context, text string) ([]float64, error) {
	if c.QueryStore == nil {
		return c.Underlying.EmbedQuery(ctx, text)
	}
	cached, err := c.QueryStore.MGet(ctx, []string{text})
	if err != nil {
		return nil, fmt.Errorf("embeddings: query cache lookup: %w", err)
	}
	if len(cached) == 1 && cached[0].Found {
		return cached[0].Value, nil
	}
	vector, err := c.Underlying.EmbedQuery(ctx, text)
	if err != nil {
		return nil, err
	}
	if err := c.QueryStore.MSet(ctx, []stores.KeyValue[[]float64]{{Key: text, Value: vector}}); err != nil {
		return nil, fmt.Errorf("embeddings: query cache store: %w", err)
	}
	return vector, nil
}

// namespaceUUID mirrors Python's NAMESPACE_UUID = UUID(int=1985) — the
// uuid5 namespace the SHA-1 key encoder embeds its digest into.
var namespaceUUID = uuid.UUID{0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x7, 0xc1}

// sha1HashToUUID reproduces Python's _sha1_hash_to_uuid: SHA-1 (not
// collision-resistant — see the warning below) hex embedded in uuid5.
func sha1HashToUUID(text string) uuid.UUID {
	sum := sha1.Sum([]byte(text))
	return uuid.NewSHA1(namespaceUUID, []byte(hex.EncodeToString(sum[:])))
}

var warnedAboutSHA1 sync.Once

// warnAboutSHA1 mirrors Python's one-time UserWarning on the default key
// encoder (cache.py _warn_about_sha1_encoder).
func warnAboutSHA1() {
	warnedAboutSHA1.Do(func() {
		slog.Warn("using default key encoder: SHA-1 is not collision-resistant; supply a stronger algorithm (sha256/blake2b/sha512) if crafted-key collisions matter in your environment")
	})
}

// keyEncoder returns the namespace-prefixed hash of key for algorithm
// (Python _make_default_key_encoder). "sha1" is the Python default and warns
// once; sha256/blake2b/sha512 are collision-resistant alternatives.
func keyEncoder(namespace, algorithm string) (func(string) string, error) {
	switch algorithm {
	case "sha1":
		warnAboutSHA1()
		return func(key string) string {
			return namespace + sha1HashToUUID(key).String()
		}, nil
	case "sha256":
		return func(key string) string {
			sum := sha256.Sum256([]byte(key))
			return namespace + hex.EncodeToString(sum[:])
		}, nil
	case "sha512":
		return func(key string) string {
			sum := sha512.Sum512([]byte(key))
			return namespace + hex.EncodeToString(sum[:])
		}, nil
	case "blake2b":
		return func(key string) string {
			sum := blake2b.Sum256([]byte(key))
			return namespace + hex.EncodeToString(sum[:])
		}, nil
	default:
		return nil, fmt.Errorf("embeddings: unsupported key algorithm %q", algorithm)
	}
}

// serializeVector is Python's _value_serializer: the JSON encoding of the
// float vector.
func serializeVector(vector []float64) []byte {
	encoded, err := json.Marshal(vector)
	if err != nil {
		// Unreachable for float slices; degrade to a null payload rather
		// than failing the cache write over serialization.
		return []byte("null")
	}
	return encoded
}

// deserializeVector is Python's _value_deserializer.
func deserializeVector(payload []byte) ([]float64, error) {
	var vector []float64
	if err := json.Unmarshal(payload, &vector); err != nil {
		return nil, fmt.Errorf("embeddings: cache payload is not a JSON float vector: %w", err)
	}
	return vector, nil
}

// byteStoreBacked adapts a []byte store into a []float64 store through the
// JSON serializer (Python wraps a ByteStore rather than subclassing).
type byteStoreBacked struct {
	store  stores.BaseStore[[]byte]
	encode func(string) string
}

// MGet implements stores.Store.
func (b *byteStoreBacked) MGet(ctx context.Context, keys []string) ([]stores.MaybeValue[[]float64], error) {
	payloads, err := b.store.MGet(ctx, encodeKeys(b.encode, keys))
	if err != nil {
		return nil, err
	}
	out := make([]stores.MaybeValue[[]float64], len(payloads))
	for i, payload := range payloads {
		if !payload.Found {
			continue
		}
		vector, err := deserializeVector(payload.Value)
		if err != nil {
			return nil, err
		}
		out[i] = stores.MaybeValue[[]float64]{Value: vector, Found: true}
	}
	return out, nil
}

// MSet implements stores.Store.
func (b *byteStoreBacked) MSet(ctx context.Context, pairs []stores.KeyValue[[]float64]) error {
	encoded := make([]stores.KeyValue[[]byte], len(pairs))
	for i, pair := range pairs {
		encoded[i] = stores.KeyValue[[]byte]{
			Key:   b.encode(pair.Key),
			Value: serializeVector(pair.Value),
		}
	}
	return b.store.MSet(ctx, encoded)
}

// MDelete implements stores.BaseStore. Cache keys are opaque hashes, so
// Python exposes no delete surface either (EncoderBackedStore delegates it);
// deleting through the raw byte store is the caller's route.
func (b *byteStoreBacked) MDelete(ctx context.Context, keys []string) error {
	return b.store.MDelete(ctx, encodeKeys(b.encode, keys))
}

// YieldKeys implements stores.BaseStore. Cache keys are one-way hashes of
// the text, so the embeddings surface cannot enumerate decoded keys; it
// yields nothing (enumerate the raw byte store directly if needed).
func (b *byteStoreBacked) YieldKeys(_ context.Context, _ string) ([]string, error) {
	return nil, nil
}

func encodeKeys(encode func(string) string, keys []string) []string {
	out := make([]string, len(keys))
	for i, key := range keys {
		out[i] = encode(key)
	}
	return out
}

// FromBytesStoreOptions configures NewCacheBackedEmbeddingsFromBytes.
type FromBytesStoreOptions struct {
	// Namespace prefixes cache keys, segregating different embedding models
	// (Python's namespace; callers typically pass the model name).
	Namespace string
	// KeyAlgorithm selects the hash: "sha1" (Python default, warns),
	// "sha256", "blake2b", "sha512". Empty defaults to "sha1".
	KeyAlgorithm string
	// BatchSize chunks document miss computation; <= 0 embeds all at once.
	BatchSize int
	// QueryByteStore opts queries into caching through its own byte store.
	QueryByteStore stores.BaseStore[[]byte]
}

// NewCacheBackedEmbeddingsFromBytes wraps underlying with a byte-store-backed
// cache (Python CacheBackedEmbeddings.from_bytes_store): keys are
// namespace+hash encoded, vectors JSON-serialized.
func NewCacheBackedEmbeddingsFromBytes(underlying Embeddings, documentByteStore stores.BaseStore[[]byte], opts FromBytesStoreOptions) (*CacheBackedEmbeddings, error) {
	algorithm := opts.KeyAlgorithm
	if algorithm == "" {
		algorithm = "sha1"
	}
	encode, err := keyEncoder(opts.Namespace, algorithm)
	if err != nil {
		return nil, err
	}
	c := &CacheBackedEmbeddings{
		Underlying:    underlying,
		DocumentStore: &byteStoreBacked{store: documentByteStore, encode: encode},
		BatchSize:     opts.BatchSize,
	}
	if opts.QueryByteStore != nil {
		c.QueryStore = &byteStoreBacked{store: opts.QueryByteStore, encode: encode}
	}
	return c, nil
}
