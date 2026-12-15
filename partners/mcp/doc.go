// Package mcp adapts Model Context Protocol servers into core/tools tools,
// mirroring the langchain `langchain.mcp` package (API surface locked to the
// langchain 1.4.0 docs snapshot; failure handling follows the langchain 1.7.0
// posture of #42249; later upstream drift is not tracked here).
//
// Two connection mechanisms exist, matching the upstream snapshot:
//
//   - MCPConfig: an aggregated multi-server fleet ("mcpServers" dict) built
//     by New. Every tool is prefixed with its config key, so duplicate tool
//     names across backends stay distinguishable. Upstream negotiates a
//     single protocol era across the fleet; the mcp-go clients underneath
//     each negotiate independently, so the Go port documents this as
//     per-connection negotiation instead.
//   - ClientGroup: prebuilt, independent mcp-go clients (own auth, own
//     handlers), routing each call back to the client that advertised the
//     tool. Tools are likewise namespaced {server}_{tool}.
//
// Both expose LoadTools (list_tools with a cache mode) and Close.
//
// Tool result mapping follows the upstream four quadrants: text becomes the
// model-visible content, image/audio/file content is preserved as
// standardized content blocks on the artifact, structured output attaches a
// *ToolArtifact (never folded into model-visible text), and isError=true
// maps to a *ToolError preserving the server's own detail (so
// langchain/tools HandleToolErrors renders the error ToolMessage).
//
// Failed calls reach the model (#42249, the langchain 1.7.0 posture): a call
// that times out against the client's request limit, loses its connection, is
// refused for bad credentials (HTTP 401/403), or draws a JSON-RPC error
// response comes back as a *callFailure — an error result whose text is all
// the model reads, naming only the timeout, the failure's type, the status,
// or the error code; the raw error text, which can carry URLs or tokens,
// never reaches the model. A stalled call also cannot hang the run: every
// client the Adapter builds gives up on each request after 300 seconds
// (Python's _DEFAULT_TIMEOUT_SECONDS), covering list_tools, and the abandoned
// call leaves the client usable for the next one. A URL elicitation request
// (only a human can complete it), a configuration error such as a missing
// stdio command, and anything unrecognized still raise. A client you build
// yourself (NewClientGroup) keeps the limits it was built with.
//
// Elicitation: modern multi-round-trip input requests (protocol 2026-07-28,
// the only form upstream supports) are bridged to LangGraph interrupts. The
// tool call must run inside a graph node with a checkpointer; resuming
// supplies answers keyed by the server's request key with accept/decline/
// cancel actions. Legacy handshake-session elicitation is bridged only for
// in-process connections; on remote transports mcp-go dispatches it outside
// the caller's goroutine, where a panic-based interrupt cannot unwind, so it
// fails with a descriptive error.
//
// Tool-level HITL gating: InterruptOnConfigs maps tools whose MCP
// annotations carry destructiveHint to HumanInTheLoopMiddleware InterruptOn
// entries (langchain/agents/human_in_the_loop.go).
package mcp
