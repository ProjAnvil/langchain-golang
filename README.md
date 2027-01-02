# langchain-golang

[![CI](https://github.com/ProjAnvil/langchain-golang/actions/workflows/ci.yml/badge.svg)](https://github.com/ProjAnvil/langchain-golang/actions/workflows/ci.yml)
[![Go Version](https://img.shields.io/badge/Go-1.26+-00ADD8?logo=go)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-5430%20passing-brightgreen)]()
[![Packages](https://img.shields.io/badge/packages-86-blue)]()

**Languages:** English | [简体中文](README.zh-CN.md)

A community **Go port** of [LangChain](https://github.com/langchain-ai/langchain) and [LangGraph](https://github.com/langchain-ai/langgraph) — build production-grade LLM agents and applications in pure Go.

> **Not affiliated with or endorsed by LangChain, Inc.** Preview quality; the public API may change before `v1.0.0`.

## What's New

**v0.22.0** — SDK catch-up (core 1.9.8, checkpoint-postgres 3.3.1, deepagents 0.7.58, langgraph-redis 0.7.0) plus a Redis store:

- **langgraph/store/redis**: a `store.Store` on plain Redis — one HASH per item, serde-typed values, SCAN plus in-process filtering and brute-force cosine semantic search; upstream 0.7.0 semantics absorbed (filter-before-limit, full-read matching, case-sensitive reads, TTL with refresh), no RedisJSON or FT.\* required.
- **Prune everywhere, delta-aware**: the dependency-closure algorithm now backs memory, sqlite and redis (not just postgres), and every saver gains `WithKeepLast(n)` — keep_last overrides strategy, 0 clears, empty thread lists error. sqlite/redis also persist `counters_since_delta_snapshot` (resume no longer restarts delta snapshot cadence).
- **core/messages**: message dicts keep their declared fields (upstream #42696) — a dumped AIMessage round-trips with its usage counts instead of losing them to dropped keys, with malformed values raising a typed `*FieldValidationError`.
- **deepagents** (→ 0.7.58): CRLF-faithful editing, grep `ignore_case` via the `OptionedGrep` capability interface, local search honoring `.gitignore`/`.git/info/exclude`/user-level ignore files, NUL-path rejection, and tool descriptions de-offloaded and aligned upstream.
- Judged N/A with evidence: `BaseTool.args` empty-properties default (Go access is nil-safe), httpx2 retry classification (Go's `DefaultRetryOn` is a documented divergence), model-profile refreshes (providers not carried). Twelve audited divergences registered in DIVERGENCES.md.

See the [CHANGELOG](CHANGELOG.md) for the full history. Earlier milestones: v0.21.0 streaming structured output, v0.20.0 Python SDK catch-up (Opus 5.6 / Sonnet 5.6, transcript search text), v0.19.0 mainstream patterns (rate limiting, global cache, cached embeddings, self-query translators), v0.18.0 typed `StateGraph` facade.

---

## Why langchain-golang?

| | langchain-golang | Python LangChain |
|---|---|---|
| **Language** | Go (statically typed, compiled) | Python |
| **Concurrency** | Goroutines (native) | asyncio / threading |
| **Deployment** | Single binary, no runtime deps | Python interpreter + venv |
| **Type safety** | Compile-time checked | Runtime (Pydantic) |
| **Checkpointer backends** | In-memory, SQLite, PostgreSQL, Redis | Same + MongoDB |

## Features

### 🤖 Agent Framework — `agents.CreateAgent`

The Go equivalent of Python's `create_agent`, built on the `langgraph/` runtime:

- **Model ↔ Tools loop** with streaming, interrupts, and checkpointing
- **17 middleware modules**: human-in-the-loop, context-editing (summarization), model/tool retry, fallback, call limits, PII redaction, shell execution, file search, TODO tracking, tool selection/emulation
- **Structured output**: tool strategy, provider-native strategy, or auto-detect
- **Cross-thread memory** via `store.Store` (semantic key-value with namespace hierarchy)
- **Model-response caching** with per-node `CachePolicy`
- **Interrupt / resume** round trips with versioned checkpoint history and time travel

### 🔄 Graph Runtime — `langgraph/`

A Pregel-style state graph executor mirroring Python's LangGraph 1.3.x:

- **StateGraph builder** with typed channels: `LastValue`, `Topic`, `BinaryOperator`, `Ephemeral`, `Barrier`, **`DeltaChannel`** (sentinel-only checkpoint storage with counter-based snapshot cadence), **`Overwrite`** reducer
- **Checkpointing**: in-memory, SQLite (`modernc.org/sqlite`, pure Go), PostgreSQL (`pgx/v5`), Redis (`go-redis/v9`) — all sharing a conformance suite
- **Durability modes**: `sync` (default), `async` (background goroutine writer), `exit` (deferred flush) via `checkpointSink`
- **Stream API**: `values` / `updates` / `debug` / `messages` / `custom` / `delta` modes
- **Functional API**: `@entrypoint` / `@task` equivalent (`langgraph/fn`)
- **Subgraphs**, join edges (`AddJoinEdge`), per-node retry/cache policies
- **TimeoutPolicy**: `run_timeout` / `idle_timeout` with heartbeat refresh

### 🧱 Core Abstractions — `core/`

34 packages porting `langchain_core`:

- **Messages**: unified `Message` struct, typed content blocks (text/image/audio/video/file/reasoning/citation/tool-call), tool calls, trimming, serialization
- **Runnable composition (LCEL)**: `Pipe` / `Parallel` / `Branch` / `Fallbacks` / `Retry` with JSON/ASCII/Mermaid graph export
- **Chat models**: `ChatModel` / `LLM` interfaces, streaming (`ChatModel.Stream`), rate limiting
- **Tools**: base tool, `FromFunc` reflection-based tool creation (the `@tool` equivalent), retriever-tool adapter
- **Prompts**: string, structured, and templated (`PromptTemplate`)
- **Output parsers**: all variants with format instructions
- **Vector stores**: in-memory with filtering, MMR, retriever adapters
- **Callbacks, tracers, document loaders, indexers, embeddings, retrievers, example selectors**

### 🔌 Partner Integrations

| Partner | Chat Model | Embeddings | Vector Store | Rerank | Decisions/Tools | Self-registered |
|---------|:---:|:---:|:---:|:---:|:---:|:---:|
| **OpenAI** | ✅ | ✅ | — | — | ✅ Decisions (`partners/openai/decisions`) + AutoMode/ModelRouter middleware | ✅ (`init()`) |
| **Anthropic** | ✅ | — | — | — | — | ✅ (`init()`) |
| **Google Gemini** | ✅ | — | — | — | — | ✅ (`init()`, via `partners/gemini` + the official genai SDK) |
| **Ollama** | ✅ | ✅ | — | — | — | ✅ (`init()`) |
| **Groq / Mistral / DeepSeek / xAI / OpenRouter / Fireworks / Perplexity** | ✅ | — | — | — | — | ✅ (`init()`, via `partners/openaicompat`) |
| **TypeSafe (Jev)** | — | — | — | — | ✅ classifier + AutoMode/ModelRouter middleware (`partners/typesafe`) | — |
| **Exa** | — | — | — | — | ✅ search / find-similar tools + retriever | — (`partners/exa`) |
| **Nomic** | — | ✅ | — | — | — | — (`partners/nomic`) |
| **Cohere** | — | — | — | ✅ | — | — (`partners/cohere`) |
| **Jina** | — | — | — | ✅ | — | — (`partners/jina`) |
| **Chroma** | — | — | ✅ | — | — | — |
| **pgvector** | — | — | ✅ | — | — | — (`partners/pgvector`, root module) |
| **Redis** | — | — | ✅ | — | — | — (`partners/redisvector`, root module) |
| **MCP servers** | — | — | — | — | — | — (tool access via `partners/mcp`) |

All eleven chat-model provider names self-register via `init()` (`partners/openai`, `partners/anthropic`, `partners/gemini`, `partners/ollama`, plus the seven OpenAI-compatible names in `partners/openaicompat`), so `WithAgentModel("openai:gpt-4o")` and `WithAgentModel("groq:openai/gpt-oss-20b")` resolve end-to-end once the package is blank-imported. Configure via environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `OLLAMA_HOST`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `COHERE_API_KEY`, `JINA_API_KEY`, `TYPESAFE_API_KEY`, `EXA_API_KEY`, `NOMIC_API_KEY`, `PGVECTOR_DSN`, ...).

---

## Installation

```bash
go get github.com/projanvil/langchain-golang
```

Requires **Go 1.26+** (v0.6.1 and earlier: Go 1.23+).

The module path above is the root module — it contains everything except the
checkpoint backends listed below, so `go get` once and import what you need:

| You are building... | Import these packages |
|---|---|
| An agent | `langchain/agents` + `core/messages` + a model from `core/language` or a `partners/*` provider |
| A graph by hand | `langgraph/graph` (+ `langgraph/types`, `langgraph/channels`) |
| Tools | `core/tools` (definitions; `FromFunc`/`NewSimple`) |
| Middleware (HITL, retry, PII...) | `langchain/agents/middleware` |
| An embedding or vector store | `core/embeddings`, `core/vectorstores` + the matching `partners/*` |
| A partner model (OpenAI, Anthropic, Gemini, Ollama...) | `partners/<name>` — each re-exports shared `modelconfig` options |

For checkpoint backends (separate nested modules — `go get` each one you
use, then import normally):

```bash
# SQLite (pure Go, no CGO)
go get github.com/projanvil/langchain-golang/langgraph/checkpoint/sqlite

# PostgreSQL
go get github.com/projanvil/langchain-golang/langgraph/checkpoint/postgres

# Redis
go get github.com/projanvil/langchain-golang/langgraph/checkpoint/redis
```

---

## Quick Start

```go check
package main

import (
	"context"
	"fmt"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langchain/agents"
)

func main() {
	// Use a fake model for this example; swap with a real provider for production:
	//   agents.WithAgentModel("openai:gpt-4o")
	model := language.NewFakeChatModel(
		language.WithResponses(messages.AI("It's sunny in Shanghai.")),
	)

	agent, err := agents.CreateAgent(model, nil,
		agents.WithAgentSystemPrompt("You are a helpful assistant."),
	)
	if err != nil {
		panic(err)
	}

	// Invoke:
	reply, _ := agent.Invoke(context.Background(), []messages.Message{
		messages.Human("What's the weather?"),
	})
	fmt.Println(reply[len(reply)-1].Content)

	// Stream:
	stream, _ := agent.StreamEvents(context.Background(), []messages.Message{
		messages.Human("Tell me a story."),
	})
	defer stream.Close()
	for {
		ev, ok, _ := stream.Next(context.Background())
		if !ok {
			break
		}
		if ev.Type == agents.StreamModelDelta && ev.Text != "" {
			fmt.Print(ev.Text)
		}
	}
}
```

### With Tools

```go check
import (
	"context"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents"
)

type getWeatherArgs struct {
	City string `json:"city"`
}

getWeather, err := coretools.FromFunc("get_weather",
	"Get the weather for a city",
	func(ctx context.Context, args getWeatherArgs) (coretools.Result, error) {
		return coretools.Result{Content: "Sunny, 25°C"}, nil
	})
if err != nil {
	panic(err)
}

// Continuing from the Quick Start: a FakeChatModel must declare the
// ToolCalling capability before an agent can bind tools to it (real partner
// models declare their own capabilities).
toolModel := language.NewFakeChatModel(
	language.WithCapabilities(language.ChatModelCapabilities{
		ToolCalling: true, Streaming: true,
	}),
	language.WithResponses(messages.AI("Sunny in Paris.")),
)

agent, err := agents.CreateAgent(toolModel, []coretools.Tool{getWeather},
	agents.WithAgentSystemPrompt("Use tools to answer questions."))
```

### With Checkpointing + Interrupts

```go check
import (
	"context"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents"
	checkpoint "github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
)

ctx := context.Background()
model := language.NewFakeChatModel(language.WithResponses(messages.AI("ok")))
tools := []coretools.Tool{}
msgs := []messages.Message{messages.Human("hi")}

saver := checkpoint.NewMemorySaver()
agent, _ := agents.CreateAgent(model, tools,
	agents.WithAgentCheckpointer(saver),
	agents.WithAgentInterruptBefore("tools"))

// First invoke pauses before tools — a pause is not an error: it returns
// the committed state plus the pending interrupts.
values, interrupts, _ := agent.InvokeWithStateOptions(ctx, msgs,
	graphpkg.Options{ThreadID: "t1"})
// len(interrupts) > 0

// Resume (nil input continues from the thread's latest checkpoint):
values, _, _ = agent.Resume(ctx, graphpkg.Options{ThreadID: "t1"})

// Inspect state at any time:
snapshot, _ := agent.Graph.GetState(ctx, checkpoint.Config{ThreadID: "t1"})
```

For in-tool human review (approve/edit/reject), see the HITL section of
[docs/usage/agents.md](docs/usage/agents.md).

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   agents.CreateAgent                   │
│         (model ↔ tools loop + middleware chain)        │
├──────────────────────────────────────────────────────┤
│                    langgraph/                          │
│  ┌──────────┐  ┌────────────┐  ┌───────────────────┐  │
│  │ StateGraph│  │ checkpoint │  │   channels         │  │
│  │  builder  │→ │ (mem/sql/  │  │ LastValue/Topic/  │  │
│  │  + Pregel │  │  pg/redis) │  │ BinOp/Delta/      │  │
│  │  executor │  │            │  │ Overwrite/Barrier │  │
│  └──────────┘  └────────────┘  └───────────────────┘  │
├──────────────────────────────────────────────────────┤
│                     core/                             │
│  messages · runnables · language · tools · prompts    │
│  outputparser · callbacks · vectorstores · tracers    │
├──────────────────────────────────────────────────────┤
│              partners/ (openai, anthropic, ...)        │
└──────────────────────────────────────────────────────┘
```

---

## Documentation

The full guide set is also published as a bilingual
[mkdocs-material site](https://projanvil.github.io/langchain-golang/) (built
from [`docs/mkdocs/`](docs/mkdocs) by [`docs.yml`](.github/workflows/docs.yml)).

| Guide | Description |
|-------|-------------|
| [Getting Started](docs/usage/getting-started.md) | Install, configure a provider, run your first agent |
| [Runnable Composition (LCEL)](docs/usage/composition.md) | `Pipe` / `Parallel` / `Branch` / `Fallbacks` — the Go LCEL |
| [Agents — CreateAgent](docs/usage/agents.md) | System prompts, tools, middleware, structured output, interrupts |
| [Streaming](docs/usage/streaming.md) | Per-token model deltas + tool/node lifecycle events |
| [Graph Runtime](docs/usage/langgraph.md) | Stream modes, DeltaChannel, checkpoint serde, SQLite/Postgres savers |
| [RAG Stack](docs/mkdocs/rag-stack.md) | Filter DSL, pgvector, Redis vector store, rerankers, advanced retrievers |
| [MCP Tools](docs/mkdocs/mcp.md) | MCP servers as agent tools, elicitation interrupts, HITL gating |
| [Google Gemini](docs/mkdocs/gemini.md) | Native Gemini chat model via the official genai SDK |
| [SQL Toolkit](docs/mkdocs/sql-toolkit.md) | Read-only SQL agent toolkit over `database/sql` |
| [Fault Tolerance & Trace Privacy](docs/mkdocs/fault-tolerance.md) | Retry policies, node error handlers, TracePolicy scrubbing |
| [Document Loaders](docs/mkdocs/loaders.md) | HTML, web, and PDF loaders |

Runnable examples live under [`examples/`](examples) — 86 standalone Go
modules, each with its own `go.mod`, `README.md`, and `go run .` entry point:

- [`examples/langchain/`](examples/langchain) — 8 LangChain-focused modules
- [`examples/deepagent/`](examples/deepagent) — 1 deepagent module
- [`examples/langgraph/`](examples/langgraph) — 77 LangGraph modules (4 native
  Go SDK examples + 73 Python notebook ports)

Run [`examples/validate.sh`](examples/validate.sh) to format, tidy, build, and
run all of them. Results are in [`examples/VALIDATION.md`](examples/VALIDATION.md).

API reference: [pkg.go.dev](https://pkg.go.dev/github.com/projanvil/langchain-golang)

---

## Repository Layout

```
langchain-golang/
├── core/                      # langchain_core port (34 packages)
├── langgraph/                 # langgraph port
│   ├── channels/              # LastValue, Topic, BinOp, Delta, Overwrite, Barrier, Ephemeral
│   ├── checkpoint/            # Saver interface + MemorySaver
│   │   ├── sqlite/            # nested module: pure-Go SQLite saver
│   │   ├── postgres/          # nested module: PostgreSQL saver (pgx/v5)
│   │   ├── redis/             # nested module: Redis saver (go-redis/v9)
│   │   ├── savertest/         # shared conformance suite
│   │   └── serde/             # JSON serializer + type registry
│   ├── graph/                 # StateGraph builder + Pregel executor + checkpointSink
│   ├── runtime/               # Runtime[ContextT] (context + store + heartbeat + stream)
│   ├── store/                 # cross-thread BaseStore (semantic KV + InMemoryStore)
│   ├── fn/                    # functional API (@entrypoint / @task)
│   ├── prebuilt/              # ToolNode graph adapter
│   └── types/                 # Send, Command, Interrupt, Durability, Overwrite
├── langchain/                 # langchain (v1) port
│   ├── agents/                # CreateAgent + 17 middleware modules
│   │   └── middleware/        # context-editing, summarization, retry, PII, shell, ...
│   ├── chatmodels/            # provider registry (Resolve / RegisterProvider)
│   ├── toolkits/              # SQL toolkit (read-only, database/sql)
│   ├── tools/                 # ToolNode (concurrent dispatch)
│   └── messages/              # langchain-level message helpers
├── partners/                  # openai, anthropic, gemini, ollama, openaicompat (7 providers),
│                              # chroma, pgvector, redisvector, cohere, jina, mcp
├── textsplitters/             # langchain_text_splitters port
├── standardtests/             # conformance suites
├── modelprofiles/             # model-profiles registry + CLI
├── cmd/langchain-profiles     # profiles refresh CLI
├── examples/                  # 86 standalone Go modules in three categories
│   ├── langchain/             # 8 LangChain-focused modules
│   ├── deepagent/            # 1 deepagent module
│   └── langgraph/             # 4 native + 73 Python notebook ports
├── docs/                      # bilingual usage guides (EN + zh-CN) + mkdocs site source
└── integration/               # integration tests
```

---

## Python Alignment

This is a **faithful port** — every design decision defaults to "what Python does." The codebase tracks:

- **langchain-core** 1.4.9
- **langchain** v1 1.3.13
- **langgraph** 1.2.11
- **langgraph-checkpoint** 4.2.0

### Key design decisions

| Area | Go approach | Python equivalent |
|------|------------|-------------------|
| Node function signature | `func(rt runtime.Runtime, state map[string]any) (any, error)` | `def node(state, runtime):` |
| Context passing | `runtime.Runtime` (satisfies `context.Context`) | `RunnableConfig` configurable |
| Streaming | `iter.Seq2[StreamChunk, error]` (explicit types) | async generator |
| Checkpoint serde | `Serializer` interface + JSON type registry | `JsonPlusSerializer` |
| Durability modes | `checkpointSink` (single worker goroutine) | `PregelLoop` futures |
| Content blocks | Sealed interface + concrete types | Pydantic union |

### Not ported (by design)

- `langchain_classic` (legacy chains/agents/memory) — replaced by `CreateAgent`
- langgraph CLI / SDK / Server
- `defer=True` nodes (`NamedBarrierValueAfterFinish`)
- Runtime dynamic provider import — `chatmodels.InitChatModel` / `ParseModelString` parse `"provider:model"` strings and `Resolve` builds the model from the `RegisterProvider` registry, but the partner package must be linked in (blank import); Go cannot import a package by string the way Python's `init_chat_model` does
- YAML / Jinja prompts (string + local JSON only; `lc://` Hub loading was removed upstream as well)

---

## Testing

```bash
# Full suite with race detector
go test -race ./...

# Checkpoint backends (each is its own nested module)
make test-sqlite       # pure-Go SQLite saver
make test-redis        # Redis saver (miniredis, offline)
make test-postgres     # embedded PostgreSQL saver
```

3111 tests across 65 packages, all passing with `-race`, enforced by [CI](.github/workflows/ci.yml) (go 1.26/1.27 matrix + golangci-lint).

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide — conventions, testing, and PR expectations. New partner integrations are especially welcome (AWS Bedrock, Pinecone, Weaviate, etc.).

**Python is authoritative**: when in doubt, check what the Python source does. Design decisions where this port deliberately diverges are documented in [DIVERGENCES.md](DIVERGENCES.md).

---

## Acknowledgments

This project is a Go port of [LangChain](https://github.com/langchain-ai/langchain) (MIT License, Copyright © LangChain, Inc.) and [LangGraph](https://github.com/langchain-ai/langgraph). All credit for the original design and abstractions belongs to the LangChain team.

## License

[MIT](LICENSE) — Copyright © 2026 ProjAnvil.
