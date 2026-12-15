// Package middleware implements the langchain create_agent middleware
// stack, mirroring langchain.agents.middleware.
//
// The client-side tool search suite (langchain 1.6.0, PRs #42055 #42056
// #42057 #42208 #42213 #42248) lives in tool_search.go and
// tool_search_retrievers.go, mirroring tool_search.py: ToolSearchMiddleware
// (bind / dispatch / search-only / native modes), the ToolRetriever
// abstraction with SearchHit, and the BM25ToolRetriever /
// EmbeddingToolRetriever implementations. The provider-side half
// (ProviderToolSearchMiddleware, provider_tool_search.go) mirrors
// provider_tool_search.py.
package middleware
