package embeddings

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"hash/fnv"
	"math"
	mathrand "math/rand"
	"strings"
	"sync"
)

// Embeddings converts text into dense vectors.
type Embeddings interface {
	EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error)
	EmbedQuery(ctx context.Context, text string) ([]float64, error)
}

// FakeEmbeddings is a deterministic local embedding model for unit tests.
type FakeEmbeddings struct {
	dimensions int
}

// NewFake creates deterministic embeddings with the requested dimensionality.
func NewFake(dimensions int) FakeEmbeddings {
	if dimensions <= 0 {
		dimensions = 8
	}
	return FakeEmbeddings{dimensions: dimensions}
}

// Dimensions returns the vector size.
func (e FakeEmbeddings) Dimensions() int {
	return e.dimensions
}

// EmbedDocuments embeds all documents.
func (e FakeEmbeddings) EmbedDocuments(
	ctx context.Context,
	texts []string,
) ([][]float64, error) {
	vectors := make([][]float64, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vectors[i] = e.embed(text)
	}
	return vectors, nil
}

// EmbedQuery embeds one query.
func (e FakeEmbeddings) EmbedQuery(ctx context.Context, text string) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return e.embed(text), nil
}

func (e FakeEmbeddings) embed(text string) []float64 {
	vector := make([]float64, e.dimensions)
	for token := range strings.FieldsSeq(strings.ToLower(text)) {
		hash := fnv.New64a()
		_, _ = hash.Write([]byte(token))
		index := int(hash.Sum64() % uint64(e.dimensions))
		vector[index]++
	}
	normalize(vector)
	return vector
}

// DeterministicFakeEmbedding creates deterministic normally-distributed vectors
// using a seed derived from each input text, matching Python's testing fake in
// spirit without requiring numpy.
type DeterministicFakeEmbedding struct {
	size int
}

// NewDeterministicFake creates a DeterministicFakeEmbedding producing vectors
// of the given size (falling back to 8 when size <= 0), mirroring Python's
// DeterministicFakeEmbedding. Determinism contract: the vector for a text
// depends only on that text — the RNG is seeded from its SHA-256 hash — so
// identical inputs yield identical vectors across calls, instances, and
// processes, and tests may assert on exact values. Sampled coordinates are
// Go-specific and do not match numpy's numbers.
func NewDeterministicFake(size int) DeterministicFakeEmbedding {
	if size <= 0 {
		size = 8
	}
	return DeterministicFakeEmbedding{size: size}
}

// EmbedDocuments returns one deterministic vector per text, seeded from that
// text's hash: equal texts always produce equal vectors, run to run.
func (e DeterministicFakeEmbedding) EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error) {
	vectors := make([][]float64, len(texts))
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vectors[i] = seededNormalVector(text, e.size)
	}
	return vectors, nil
}

// EmbedQuery returns the deterministic vector for text, identical to the
// entry EmbedDocuments would produce for the same string.
func (e DeterministicFakeEmbedding) EmbedQuery(ctx context.Context, text string) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return seededNormalVector(text, e.size), nil
}

// RandomFakeEmbedding creates normally-distributed vectors for each call,
// matching Python's FakeEmbeddings test model behavior.
type RandomFakeEmbedding struct {
	size int
	mu   sync.Mutex
	rng  *mathrand.Rand
}

// NewRandomFake creates a RandomFakeEmbedding producing vectors of the given
// size (falling back to 8 when size <= 0), mirroring Python's FakeEmbeddings.
// Determinism contract: the RNG is seeded randomly at construction, so
// vectors are NOT reproducible across runs — use NewDeterministicFake when
// tests need exact values.
func NewRandomFake(size int) RandomFakeEmbedding {
	if size <= 0 {
		size = 8
	}
	return RandomFakeEmbedding{
		size: size,
		rng:  mathrand.New(mathrand.NewSource(randomSeed())),
	}
}

// EmbedDocuments returns one fresh normally-distributed vector per text;
// values are random per call and not reproducible across runs.
func (e *RandomFakeEmbedding) EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error) {
	vectors := make([][]float64, len(texts))
	for i := range texts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vectors[i] = e.nextNormalVector()
	}
	return vectors, nil
}

// EmbedQuery returns a fresh random vector of length size, ignoring the
// input text exactly as Python's FakeEmbeddings does.
func (e *RandomFakeEmbedding) EmbedQuery(ctx context.Context, _ string) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return e.nextNormalVector(), nil
}

func (e *RandomFakeEmbedding) nextNormalVector() []float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.rng == nil {
		e.rng = mathrand.New(mathrand.NewSource(randomSeed()))
	}
	vector := make([]float64, e.size)
	for i := range vector {
		vector[i] = e.rng.NormFloat64()
	}
	return vector
}

// Static returns configured vectors in order and is useful for error-free
// deterministic tests where exact vectors matter.
type Static struct {
	DocumentVectors [][]float64
	QueryVector     []float64
}

// EmbedDocuments returns copies of DocumentVectors in order; texts beyond
// the configured vectors yield nil entries.
func (e Static) EmbedDocuments(ctx context.Context, texts []string) ([][]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	vectors := make([][]float64, len(texts))
	for i := range texts {
		if i < len(e.DocumentVectors) {
			vectors[i] = append([]float64(nil), e.DocumentVectors[i]...)
		}
	}
	return vectors, nil
}

// EmbedQuery returns a copy of QueryVector regardless of the input text.
func (e Static) EmbedQuery(ctx context.Context, _ string) ([]float64, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return append([]float64(nil), e.QueryVector...), nil
}

func seededNormalVector(text string, size int) []float64 {
	sum := sha256.Sum256([]byte(text))
	seed := int64(binary.BigEndian.Uint64(sum[:8]))
	rng := mathrand.New(mathrand.NewSource(seed))
	vector := make([]float64, size)
	for i := range vector {
		vector[i] = rng.NormFloat64()
	}
	return vector
}

func randomSeed() int64 {
	var bytes [8]byte
	if _, err := rand.Read(bytes[:]); err == nil {
		return int64(binary.BigEndian.Uint64(bytes[:]))
	}
	return 1
}

func normalize(vector []float64) {
	var sum float64
	for _, value := range vector {
		sum += value * value
	}
	if sum == 0 {
		return
	}
	norm := math.Sqrt(sum)
	for i := range vector {
		vector[i] /= norm
	}
}
