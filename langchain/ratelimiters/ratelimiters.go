package ratelimiters

import core "github.com/projanvil/langchain-golang/core/ratelimiters"

// RateLimiter gates requests, re-exported from core/ratelimiters (Python's
// langchain.rate_limiters, backed by langchain_core.rate_limiters).
type RateLimiter = core.RateLimiter

// InMemoryRateLimiter is a thread-safe token-bucket limiter, re-exported
// from core/ratelimiters (Python's InMemoryRateLimiter; it coordinates only
// within one process).
type InMemoryRateLimiter = core.InMemoryRateLimiter

// NewInMemory builds an InMemoryRateLimiter, mirroring Python's
// InMemoryRateLimiter(requests_per_second=...) constructor.
var NewInMemory = core.NewInMemory
