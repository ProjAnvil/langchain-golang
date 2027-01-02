# Changelog

All notable changes to this project. Format follows [Keep a Changelog](https://keepachangelog.com/); versions follow semver.

## [Unreleased]

## [0.22.0] - 2027-01-02

The SDK catch-up wave: langchain-core 1.9.6 → 1.9.8, langgraph's
checkpoint-postgres 3.3.1, deepagents 0.7.45 → 0.7.58, and langgraph-redis
0.5.2 → 0.7.0. Each upstream delta was audited against this port and the
portable fixes and features landed; three changes were judged N/A with
evidence (the `BaseTool.args` empty-properties default — Go's property
access is comma-ok nil-safe with no `.args` accessor; the httpx2 retry
classification — Go's `DefaultRetryOn` is a documented retry-everything
divergence; the model-profile data refreshes — providers this port carries
no profile data for). Plus one new surface of this port's own: a Redis
store on the plain-Redis model. Twelve audited divergences registered.

### Added

- langgraph/store/redis: a `store.Store` implementation on plain Redis — one HASH per item (`store:{ns}:{key}`) with serde-typed values and per-field vectors, SCAN plus in-process filtering and ranking, no RedisJSON or FT.\* commands (runs on any Redis-compatible server, miniredis included). Upstream 0.7.0 semantics absorbed: filter operators apply before ranking and limit, list_namespaces and search read every candidate then match, matching is byte-exact and case-sensitive, TTL is native EXPIRE with refresh-on-read and rows expiring mid-scan are skipped, and semantic search brute-force cosine-ranks field vectors with scoreless items padding the tail (documented bound ~10⁴–10⁵ items per prefix; the upgrade path is a RediSearch-backed implementation of the same interface). Wired into the storetest conformance suites.
- langgraph/checkpoint: delta-aware prune with `keep_last` on every saver — a shared dependency-closure walk (the postgres reference algorithm from #10351) now backs memory, sqlite and redis instead of naive keep-latest-per-namespace, keeping each delta channel's rebuild chain back to its last snapshot, re-parenting kept checkpoints idempotently and stamping zero counters on the oldest kept for the next prune's name discovery. `Saver.Prune` gains a variadic `PruneOption` with `WithKeepLast(n)` on all four savers (upstream langgraph-redis only), following `_resolve_prune_keep_last`: keep_last overrides strategy, 0 clears, negative errors.
- deepagents: grep `ignore_case` (upstream 127004a5f) through the `OptionedGrep` capability interface — probed by type assertion like `Deleter`, both built-in backends implement it, and the tool schema exposes the parameter only when the backend supports it (older backends silently stay case-sensitive, as upstream's signature probe does); local search honors ignore files (12d8e47ab's `--no-require-git` semantics) through a self-built cascade — per-directory `.gitignore`, `.git/info/exclude`, the user-level ignore file, VCS directories skipped unconditionally, gitignore-standard pattern subset; `NormalizePath` rejects NUL bytes (2d5ed5e74).

### Fixed

- core/messages: message dicts keep their declared fields (upstream #42696, core 1.9.8). `messageFromDict` now routes the Message struct's declared fields (usage_metadata, invalid_tool_calls, artifact, provider_native_event, content_blocks) into the struct instead of silently dropping unknown keys — a dumped AIMessage round-trips with its usage counts. Everything else lands in additional_kwargs, merged with the dict's nested additional_kwargs without hoisting; developer dicts carry the `__openai_role__` marker; the unconsumed role/type key stays in additional_kwargs; malformed field values raise the new typed `*FieldValidationError` instead of zero-filling.
- langgraph/checkpoint/postgres: prune supports DeltaChannel threads (upstream #10351, checkpoint-postgres 3.3.1) — channel names come from the counters-since-delta-snapshot metadata keys and `__delta_snapshot__` blob markers, the retention window keeps what the head checkpoint reads back to each channel's last snapshot, kept checkpoints are re-parented idempotently and freed blobs collected. The saver also persists `Metadata.CountersSinceDeltaSnapshot`, which the resume path reads to restore cadence — previously dropped on both write and read. sqlite and redis gain the same persistence in this wave.
- deepagents: CRLF-faithful editing (upstream 2cb1fa67a) — `performStringReplacement` retries on LF-normalized text and writes inserted newlines back as CRLF for CRLF-only files, instead of rewriting the whole file LF; StateBackend grep normalizes stored content so line text no longer carries trailing `\r`.
- deepagents: tool descriptions no longer promise offload (read_file/grep dropped the large-tool-result sentences for the deferred offload face) and align to upstream wording — ls collapses to "Lists the entries in a directory.".

### Changed

- langgraph/checkpoint: prune validation follows upstream 0.7.0 — an empty thread_ids list or an unknown strategy now errors instead of silently no-op'ing, and cyclic checkpoint ancestry raises on memory/sqlite/redis (postgres keeps its upstream stop-at-the-cycle window; the shared contract pins the head-rebuild safety property either way).
- deepagents: the ignore-case folding uses `strings.ToLower` rather than `str.casefold` (matching the ripgrep engine upstream declares primary), and the ignore-file awareness is a self-built gitignore subset — both registered in DIVERGENCES.md with their boundaries.
- DIVERGENCES.md: twelve audited entries from this wave (ignore-case mechanism and folding, the gitignore subset, de-offloaded descriptions, NUL-path quoting, the unportable clip; the cyclic-ancestry split, the newly persisted counters field and its upgrade caveat, per-wire delta-name discovery, lexicographic `before=`, keep_last unified across four savers, transcripts left to DeleteThread; and the Redis store's plain-Redis model with nine pinned consequences).
- Makefile: `test-store-redis` runs the new store module; `check-dep-alignment` covers it.

## [0.21.0] - 2027-01-01

The streaming structured output wave. Python's `with_structured_output`
returns `llm | parser` where every parser subclasses
`BaseCumulativeTransformOutputParser`: stream accumulates message chunks,
parses partial JSON, and yields progressive values, with stop reasons
checked only at stream end. The Go port had invoke-only structured output
(a `StructuredCaller` interface with a lone `InvokeStructured`) across
every provider. This wave closes that gap end to end — core gains the
cumulative parsing foundation, all four structured-capable partners
stream both methods (`function_calling` and `json_schema`), and agents
parse structured output inside the `wrap_model_call` chain where
middleware can retry failures. The behavior was audited line-by-line
against the Python sources with probes run on both sides; seven audited
divergences (each language-forced or a measured contract choice) are
registered in DIVERGENCES.md.

### Added

- core/language: `StructuredStreamer` — `StreamStructured` streams progressive partial structured values, with `language.StreamStructured` as the dispatch point and a transparent fallback to `ChatModel.Stream` for models that do not implement it; `StrictStructuredCaller` and `DisabledParamsFilterer` optional interfaces plus `BindToolsOptions.Strict` carry the strict tri-state; invoke-face native validation is strengthened (decode, dual-form required keys, top-level arrays dispatched by schema type).
- core/messages: `MergeChunk`, the `AIMessageChunk.__add__` counterpart — merge_dicts (same-key string concat, nested dict merge, None handling), merge_lists (plain append; index-keyed dicts merge into the first matching entry, `type` stripped), integer ops (unequal sum, `created`/`timestamp` last-wins), usage add behind the both-empty gate, tool calls merged by id with a same-name fallback for empty ids. `ToolArgsFilter` is the wire-side key_name filter shared by the tool-args projections.
- core/outputparser: `ParsePartialJSON` — langchain_core.utils.json's partial-JSON repair (escape handling, unterminated-tail trimming, decode-error-position retries), with Go's positionless `io.ErrUnexpectedEOF` mapped through tracked open-quote positions so per-chunk decode counts match CPython's; and `CumulativeParser` — accumulate, partial parse, emit-on-change, per-chunk refusal check, stream-end stop checks. The counting test from test_json.py:270-294 is ported behind a `decodeJSONLoads` seam.
- core/structuredoutput: streamed assembly for the structured runnable — json_mode streams via `WithJSONMode().Stream` (schema off the wire), everything else via `StreamStructured`; the `RefusalRaiser` and `FunctionCallingBinder` partner hooks; the folded include_raw stream (exactly one final envelope, refusal-family errors land in `ParsingError` — the invoke-face contract extended to streaming; Python's stream face propagates them after the first `{raw}` fragment, see DIVERGENCES); invoke-face refusal and stop_reason checks; the strict tri-state; and `ls_structured_output_format` metadata on both faces.
- partners/anthropic: `WithStructuredOutput` gains the `json_schema` method (an `output_config` format binding); `StreamStructured` with tool-args projection, key_name filtering and stream-end finish checks; the thinking/forced-choice gate shared across the invoke, stream and bind faces (the seven rejection prefixes never receive a forced tool_choice); the last-text-block parse projection.
- partners/openai: `StreamStructured` — tool-args projection for function_calling (progressive partial JSON from tool-call argument deltas) and the `[None]` stand-in for schema-bound streams that call a tool instead (struct targets emit exactly one zero value, dict targets emit nothing, matching Python); per-chunk refusal checks; `OpenAIRefusalError` threaded through the core runnable layer (chat-completions `finish_reason=content_filter` and Responses `incomplete_details`), reported as the ParsingError subclass under include_raw; the strict tri-state with dual-marker serialization; response_format model-settings binding.
- partners/ollama: `WithJSONMode` (`format=json`), `StreamStructured` splitting on empty/non-empty schema, and the conformance suite wired to the include_raw and stream hooks.
- partners/gemini: `StreamStructured` via the `WithStructuredOutput` stream, sharing the invoke-side generate-content config; json_mode downgrades with a warning (capabilities JSONMode=false, StructuredOutput=true).
- langchain/agents: structured output parsing moved into the `wrap_model_call` chain — `structuredModelOutput` mirrors Python's `_handle_model_output` as the innermost model-call step on all five exits, so middleware can capture and retry ToolStrategy parse failures; test_structured_output_retry.py is ported in full (six variants plus the multiple-structured-calls middleware retry).
- standardtests: a `NewStreamRunnable` hook and a stream-emits-partial-json conformance subtest (progressive partials, complete final value).

### Fixed

- partners/openai: structured-output streaming over function_calling produced zero values — chat-completions tool deltas live in `ToolCallChunkBlock`, which the text projection never reads; the tool-args projection feeds the cumulative parser (14 progressive partials on the ported fixture, matching Python's `EXPECTED_STREAMED_JSON`).
- partners/anthropic: the with_structured_output invoke face forced tool_choice unconditionally, which the seven rejection-prefix models answer with a 400; the gate now covers invoke, stream and the bind face alike.
- partners/anthropic: thinking-enabled function_calling aligned on all three points — the wire carries no tool_choice, both upstream warnings fire verbatim (once per call), and a no-tool-call response raises Python's admonition as an `OutputParserException`.
- langchain/agents: a data race in the jump-to-tools tests (an unsynchronized shared tool-run log under ToolNode's parallel execution) made full-suite runs fail intermittently; the log is mutex-protected now.
- core/outputparser: per-chunk decode counts grew linearly with accumulated text on truncated JSON (Go's positionless unexpected-EOF forced character-by-character backoff); open-quote position tracking restores CPython's pos-based jumps.

### Changed

- partners/openai: `InvokeStructured`'s default strict drops from hardcoded true to explicit false (Python's default), configurable via the strict tri-state.
- Makefile: the coverage gate widens from 22 to 26 packages (core/structuredoutput, core/outputparser, langchain/agents, partners/ollama), all at or above the 95% floor, merged total 96.0%.
- DIVERGENCES.md: seven audited entries from this wave — the include_raw stream contract, the `[None]` stand-in, MergeChunk name retention, the tool-call merge key (id vs index), the key_name filter position (wire-side vs parse-side), per-call admonition warnings, and CPython-version-sensitive decode counts.

## [0.20.0] - 2026-12-26

The Python SDK catch-up wave: langchain 1.7.0 → 1.7.1, langchain-core
1.9.5 → 1.9.6, langchain-anthropic 1.9.1 → 1.9.3, and langgraph 1.3.3 →
1.3.6 (prebuilt 1.2.0, langgraph-checkpoint 4.4.2). The remaining
upstream changes in that span are Python-specific (Python 3.15 support,
pandas bump, a functools.cache on a reflectively derived tuple — Go's
equivalent is a static map) or already ported (merge_lists index lookup
and the ToolNode `lc_tool_call_id` metadata key shipped in v0.18.0);
fireworks 1.8.3 and openrouter 0.3.1 are model-profile refreshes for
providers this port does not carry profile data for.

### Added

- partners/anthropic: Claude Opus 5.6 and Sonnet 5.6 support (upstream #42592). Model profiles for both (max_tokens 128,000, reasoning_effort_levels with a documented "medium" default); the always-on-thinking family widens from fable/mythos to include both models — non-default sampling and `thinking={"type":"disabled"}` are rejected before the request is sent and the payload strips temperature/top_k/top_p; `InvokeStructured` skips the forced tool_choice on the seven prefixes that reject it (or when thinking is enabled/adaptive), warning with Python's admonition and raising it as an OutputParserException when the model returns no tool call; a `stop_reason="schema_enforcement_failed"` response is discarded — its tool input can still parse but does not match the requested schema — raising OutputParserException, with refusals still taking precedence.
- langgraph/channels: `TranscriptEntry.SearchText` and `NewTranscriptChannelWithSearchText` (upstream #10282) — each transcript entry carries the text thread search should match for its message: by default a human or AI message's text (tool output and tool-call arguments stay out), a custom per-entry picker, or nil to search nothing. The empty string is Python's `None`; savers that offer search store it as given.

### Fixed

- langchain/agents: native structured output parses from the last text block (upstream #42593). Some models (Claude Opus 5.6 and Sonnet 5.6 with server tools) write text or stale JSON in text blocks before the tool call, so the joined text is not the JSON to parse: `ProviderStrategyBinding.Parse` retries with the last non-empty text block when the joined text fails, and reports the original error when the fallback is absent, identical, or still invalid.
- langgraph/graph: a thread whose `messages` channel changes to or from TranscriptChannel keeps its messages (upstream #10221). DeltaChannel → TranscriptChannel replays the delta history and stays a plain list instead of loading empty or rewriting the whole history into a transcript; TranscriptChannel → DeltaChannel or a plain reducer restores from the transcript's entry values instead of crashing on the raw pointer, including when the ancestor walk reaches a transcript pointer; an empty first write on a new thread makes no version, so loads have no history to replay and the first non-empty write still starts a transcript.

### Changed

- core/tracers: end-of-run LangSmith patches drop inputs by default (upstream #42570) — they were already sent when the run was posted, and reserializing them doubled the work on the calling thread for agents with long chat histories. Outputs and errors still ride the patch. Set `LANGSMITH_EXCLUDE_INPUTS_ON_PATCH=false` to restore the old resend behavior. (Go's inputs are the immutable snapshot taken at run start, so the replaced-after-start case Python resends cannot occur.)

## [0.19.2] - 2026-12-22

Fixes from issue #8 (the v0.19.1 fake-model id regression, both halves) and
the string-concatenation hardening sweep that followed it.

### Fixed

- core/language: provider-less fake replies carry a per-run uuid instead of the constant `lc_run--` (#8). The stream path's `newCallbackStream` and the invoke path's new `stampReplyRunID` both mint a fresh uuid when the runnables config carries no run id, mirroring Python's callback-manager run ids (chat_models.py:923 / _generate_with_cache): with no options every streamed or invoked scripted reply used to share one constant id, which add_messages-style reducers merge by (replace-on-match), collapsing multi-round scripted agent loops — round 2 overwrote round 1's turn. Explicit scripted reply ids are preserved (provider_id or run_id ordering); Python's invoke path stamps too, so the Go invoke path now matches instead of leaving cycling constructor-time auto ids to collide.
- langgraph/graph: `AddNode` rejects `/` and `:` in node names. Both characters build subgraph checkpoint namespaces and task ids, so a name like `a/b` silently corrupted NS parsing with a delayed failure at save/resume time. Python guards its own NS separators at add_node (state.py:809-813); the port now guards its own.

### Changed

- langgraph/checkpoint: the reserved channel for scheduled Sends now uses Python's exact `TASKS` literal, `__pregel_tasks` (was `__tasks__`). The sqlite and postgres savers rename the old spelling on load (`checkpoint.LegacyTasksKey`), so checkpoints written by earlier versions keep resuming their pending Sends.
- DIVERGENCES.md records the string-sweep findings: the checkpoint_ns separator (`/` vs Python's `|`), the ReservedTasks rename history, `Interrupt.NS` as a Go convenience field, content-block auto ids deferred, Send-task `langgraph_triggers` recording the node name instead of `__pregel_push`, and the unimplemented configurable-to-metadata propagation keys. The sweep itself verified 26 concatenation surfaces byte-identical (prefix family, reserved keys, task metadata keys, event names) — no further join-shaped regressions.

## [0.19.1] - 2026-12-22

The developer-experience wave, driven by three rounds of external-developer
evaluation (a Go veteran cold-starting, a Python langchain migrant porting an
agent; both compiling and running real code against the docs alone): scores
moved from 6.3/7.0 to 6.9/7.35, and the systematic root cause behind every
broken doc snippet — no compile gate for doc code blocks — is closed.

### Added

- langchain/agents: `Agent.StreamEventsWithOptions(ctx, msgs, graph.Options)` — per-run options for the streaming events surface, the counterpart of Python's `astream(input, config)` whose config carries `configurable.thread_id`. `Agent.StreamEvents` becomes the zero-options shorthand. A ThreadID-bearing streaming run with a checkpointer now checkpoints: a HITL interrupt pauses the stream with a terminal StreamEnd whose error says `resume with Agent.Resume on ThreadID "..."`, and `Agent.Resume` continues that thread (the streaming counterpart of `Command(resume=...)`). Without a ThreadID the pause is terminal and the error names the fix. Previously the options were hardcoded empty, so no thread could reach a streaming run at the agent layer.
- core/tools: `FromFunc` field descriptions — a `desc` struct tag on an arguments-struct field becomes the property's JSON-schema description, the counterpart of Python's `Field(description=...)` on an `args_schema` model (Go comments are not reflectable; the tag is the language-level carrier).
- cmd/doccheck + `make docs-validate`: a compile gate for self-contained doc snippets, symmetric to `examples-validate`. ` ```go check`-fenced blocks in README and docs/usage are extracted and compiled in scratch modules against this repository (package blocks verbatim; imports hoisted; balanced segments classified; display snippets' unused names blank-assigned). Six high-traffic blocks are gated: README Quick Start / With Tools / Checkpointing+Interrupts, the getting-started first agent, the langgraph minimal StateGraph example, and the custom-middleware guide example.
- docs: a "Writing your own middleware" guide (the `WrapModelCallHook` struct + `handler(ctx, request)` pass-through, the classic missed-ctx compile error, concurrency note, `agents.FuncWrapModelCall` adapter), a "Coming from Python" concept mapping table, the three-package tool split (core/tools definitions, langchain/tools execution, langgraph/prebuilt graph adapters), and an import-path table in README's Installation section.

### Fixed

- core/language: chat-model callback events honor a manager attached via `callbacks.ContextWithManager` when the runnables config carries none — the Go equivalent of Python's `config={"callbacks": ...}` RunnableConfig propagation. Previously an agent run silently dropped such managers (the model node invokes the model without options and nothing consumed the context manager): a Recorder saw zero events.
- core/language: `FakeChatModel.Stream` derives chunks from the scripted responses via the shared invoke cursor when `WithStreamChunks` is not set, mirroring `GenericFakeChatModel._stream` (delegates to `_generate`, whitespace-split content; tool-call / content-block turns emit a single chunk). `WithStreamChunks` remains a static replay. Previously Stream replayed a fixed chunk list on every call, so a multi-round agent loop with per-round streamed output could not be scripted without a hand-written 7-method double.
- core/language: `FakeChatModel` bound copies share the responses cursor instead of resetting it (mirroring `GenericFakeChatModel`'s bind_tools shallow copy holding the same messages iterator), so agents that re-bind tools every round consume the scripted sequence in order. The tool-calling capability error now names the fix and warns that `WithCapabilities` replaces the whole set.
- docs: every code snippet that failed to compile across the evaluation rounds is repaired — `messages.User` → `messages.Human` (README, getting-started, streaming, all language copies), the README FromFunc example rewritten to the documented contract, the Checkpointing+Interrupts snippet rewritten against the real `InvokeWithStateOptions` / `Resume` / `GetState` signatures, the langgraph ToolNode router taking `runtime.Runtime` (not `context.Context`), the minimal StateGraph example's missing imports, streaming.md's HITL-resume guidance, and eight godoc references to the internal `migration_plan/` documents (dead links on pkg.go.dev).
- examples/langchain/quickstart: the 58-line hand-written `scriptedModel` double and its stale "cursor never writes back" comment are gone — the example uses `NewFakeChatModel` directly (shared cursor makes it work) and produces identical output.

## [0.19.0] - 2026-12-21

The mainstream-pattern wave: every audited tier-one and tier-two gap closed.

### Added

- core/modelconfig, partners/openai, partners/anthropic: rate limiting wired to real models — `modelconfig.WithRateLimiter` acquires blocking after the cache lookup and before every request on invoke and stream-open (both OpenAI APIs and Anthropic Messages), with ctx cancellation aborting the wait; cache hits skip the acquire, matching langchain-core's placement (chat_models.py:2153-2157).
- core/caches, partners/openai, partners/anthropic: the global LLM cache is live — `caches.SetLLMCache` is consulted before and updated after every invoke (streams are never cached, pinned by Python's xfail); the key is Python's exact shape (messages dumped with ids stripped, plus the model repr and sorted stop params), including tools, structured output, response format, tool choice, and the API selector.
- langchain/embeddings: provider resolution mirrors chatmodels — `RegisterEmbeddingsProvider` + `ResolveEmbeddings` with self-registration for openai, ollama, and nomic (gemini/jina have no Go embeddings constructor; documented).
- langchain/chatmodels: `init_chat_model` kwargs passthrough — `WithKwargs` maps temperature/max_tokens/timeout/max_retries/base_url/api_key/rate_limiter onto modelconfig options and fails fast with a typed `UnsupportedKwargError` on anything else (provider-specific kwargs stay typed-constructor territory); `WithAgentModel` strings inherit via Resolve.
- langgraph/graph: `defer=True` deferred nodes — `NodePolicies.Defer` / `AddNodeWithDefer` hold the node until the superstep's writes trigger no regular node, then run all armed deferred nodes together next superstep (branch-arm `LastValueAfterFinish` channels, at-most-one execution, arms checkpointed through pauses and resumes; `Command.Goto` arms, `Send` bypasses — the port of langgraph's scheduling, state.py/_algo.py).
- langgraph/graph: `Options.Tags/Metadata` and `NodePolicies.Metadata` — run tags/metadata propagate onto every task's callback events and tracer runs, node metadata overlaying the run's (Python's merge order run < langgraph_* < node), inherited into subgraphs.
- core/vectorstores, partners/{pgvector,chroma,redisvector}: nested boolean filters — `$and`/`$or`/`$not` recurse in the shared DSL (depth-guarded) with tri-state `$not` matching SQL NULL propagation; pgvector renders parenthesized SQL, chroma passes native where-lists (and rejects `$not` its grammar lacks, loudly), redis composes `(...)|(...)`/`-(...)`. Flat filters render byte-identically.
- core/embeddings: `CacheBackedEmbeddings` — document embeddings cached through a `stores.BaseStore[[]float64]` with batched miss computation and opt-in query caching, plus the from-bytes-store variant (namespace-prefixed sha1/sha256/blake2b/sha512 key encoding, JSON-serialized vectors, one-time SHA-1 warning) — the port of langchain_classic's embeddings/cache.py.
- partners/{chroma,pgvector,redisvector}: self-query translators — `ChromaTranslator` / `PGVectorTranslator` / `RedisTranslator` visitors plus `NewSelfQueryTranslator()` wiring, rendering the structured-query IR into each store's filter DSL with Python's allow-lists (narrowings recorded in DIVERGENCES: PGVector CONTAIN and Redis CONTAIN/LIKE fail loudly).
- core/structuredoutput: `MethodJSONMode` — the unified structured-output switch gains Python's json_mode contract (response_format `json_object`, schema carried for parsing only when provided: Pydantic-style validation with a schema, JSON-decode without); models without the JSON-mode capability are rejected loudly (Anthropic's silent fallback documented as a divergence).


## [0.18.2] - 2026-12-21

Typed partial updates (issue #7) plus the API-documentation wave.

### Added

- langgraph/graph: `TypedUpdate[S, U]` — the typed spelling of Python's mainstream partial-update pattern (a node returning a dict of only the changed keys): nil pointer fields on U skip the write, non-nil pointers write through dereferenced (including to a zero value). `TypedNodeWith` and `TypedUpdate` validate U ⊆ S at construction and fail loudly on a mistyped json tag — the Go core auto-creates channels for unknown keys where Python warns and drops the write, so an orphan key would otherwise persist silently in state (issue #7). `TypedNode`'s doc comment now states the full boundary contract (all-fields overwrite, zero-value wipes, the delta discipline under reducers). A follow-up self-audit hardened both adapters: non-struct state/update schemas fail with a clear error instead of panicking at construction, and the partial encoder never mutates the returned struct through nil pointer embeddings.

### Changed

- Documentation: every exported symbol across all 33 shipped packages now carries a godoc comment (436 gaps closed — Python counterparts, determinism contracts on fakes, option defaults); the live usage site gains the typed StateGraph and update-semantics sections (previously only in the browsable copies), finish-signal semantics, MCP timeout/failure classification, retriever lifecycle events, and the prompt-caching middleware row (EN + zh-CN).

## [0.18.1] - 2026-12-21

Typed codec performance (issue #6).

### Added

- langgraph/graph: `ReflectCodec{Shared: true}` opts the typed façade's boundary out of the defensive slice/map copy (issue #6) — the TypedDict read-only posture, where the decoded state aliases the channel-owned values and the node must not mutate them. The zero-value codec keeps the pydantic-parity copy (the default is unchanged). Field paths are now precomputed at layout time instead of chained in the decode/encode hot path. Measured on the issue's agent-shaped state (1,000-message history): the shared posture holds a flat ~220ns / 464B / 4 allocs per node boundary regardless of history size, against ~1.5µs / 16.9KB scaling with the copy.

## [0.18.0] - 2026-12-21

Typed StateGraph façade plus the upstream rider wave (langchain 1.7.0→master, openai 1.8.11, langgraph 1.3.4-1.3.5).

### Added

- langgraph/graph: the typed StateGraph façade — the Go port of Python's generic graph surface (`StateGraph(Generic[StateT, ContextT, InputT, OutputT])`, graph/state.py). `TypedNode[S]` / `TypedNodeWith[S, U]` (per-node input_schema) / `TypedRoute[S]` adapt typed functions onto the unchanged dynamic core; `CompileTyped[S, In, Out]` types the invoke boundary (`InvokeDetailed` keeps the dynamic Result alongside the decode); `State` / `StateHistory` / `StreamValues` decode snapshots and values chunks for observability; `runtime.ContextOf[T]` is the `Runtime[ContextT]` analog. The reflection codec (json-tagged struct ↔ channel map) mirrors pydantic's boundary semantics — `_coerce_state` decoding and `_state_items` full-field model returns (zero values overwrite; under a reducer, return the delta exactly as Python's `operator.add` discipline) — with loud, key-naming conversion errors and a pluggable `Codec` for stricter validation. Interrupt payloads, `Command` updates, and checkpoint values stay dynamic, as in Python. Struct layouts are derived once per type and cached (the stdlib `encoding/json` amortization): the measured boundary cost is ~615ns per node for a five-field state; benchmarks ship in `typed_bench_test.go`.

### Fixed (upstream riders, langchain 1.7.0→master / openai 1.8.11 / langgraph 1.3.4-1.3.5)

- langchain/agents/middleware: `PIIMiddleware` input redaction scans every user message with per-message fingerprinting in a private state key — new or edited messages re-scan, unchanged ones skip (#42519) — and `DetectIP` recognizes IPv6 (including IPv4-mapped spans, net.ParseIP validation, wholesale masking) where the Python lookaround regex becomes an exact byte scanner for RE2 (#42521).
- partners/openai: Responses custom tool calls stream incrementally — `output_item.added` opens the `{"__arg1": ...}` wrapper, each `custom_tool_call_input.delta` emits a raw slice, and the done events append unstreamed input, close the wrapper, and surface first-known item fields exactly once (#42388; the no-added shape keeps Python's behavior of never opening the wrapper).
- partners/openai: persistent reasoning output items (`reasoning_deadline`, `current_time_reminder`, `clock_call`, `clock_call_output`) replay from input history verbatim (ungated by store) and stream as content blocks (#42490).
- langchain/tools: `ToolNode` names each tool call in the runs it traces — `lc_tool_call_id` rides the call's callback manager metadata (#10192; Python's checkpoint-metadata half has no Go surface, recorded in DIVERGENCES).
- N/A with evidence (#42504 merge_lists scan, #10205 step_timeout, #10206 allowed_json_modules, fireworks gateway headers): Go has no counterpart surface — recorded in DIVERGENCES.

## [0.17.1] - 2026-12-16

Follow-up completions from the v0.17.0 parity wave's recorded gaps.

### Added

- core/retrievers: retriever lifecycle callbacks — `retrievers.Invoke` is the single emission boundary (one `retriever_start` plus one `retriever_end`/`retriever_error` carrying the query as input and the documents as output, mirroring Python `BaseRetriever.invoke`, retrievers.py:179-300); every composite (compressor, multiquery, ensemble, merger, parentdocument, multivector, rephrase, selfquery) routes member calls through it as tagged child runs, `retrievers.AsRunnable` drives chains and StreamEvents as a root run, and `create_retriever_tool`'s retrieval nests under the tool run (Python tools/retriever.py). The v2 `on_retriever_error` projection now has a producer (#41820's retriever leg).
- partners/openaicompat: the openrouter provider surfaces the response reasoning fields — `reasoning` and `reasoning_details` land in `additional_kwargs` on the non-stream message and on each stream chunk (details list-concatenate across chunks), and assistant messages replay them onto the wire as `reasoning` / `reasoning_details` with consecutive same-(type, index) fragments merged (text concatenated, other keys last-non-None) and `rs_`-prefixed ephemeral ids stripped recursively — the port of langchain_openrouter's multi-turn reasoning replay (chat_models.py:1190-1290, 1320-1329, 1366-1369, 1453-1456, issue #36400). Opt-ins live on `partners/openai.ChatModel` as `WithReasoningDetailsKwargs` / `WithReasoningReplay`; deepseek's text-only contract is unchanged.
- partners/openaicompat: the fireworks provider requires a finish signal by default regardless of base URL (#42352) — a truncated stream raises `IncompleteStreamError` with the partial reply preserved; the opt-out is `WithRequireFinishSignal(false)` on the returned model.

### Fixed

- core/streamevents: `on_retriever_error` events no longer lack a producer (see core/retrievers above).

## [0.17.0] - 2026-12-16

Upstream parity wave: Python langchain 1.5.2→1.7.0 / langchain-core 1.9.1→1.9.5 / langchain-openai 1.8.7→1.8.10 / langchain-anthropic 1.9.0→1.9.1, langgraph 1.2.25→1.3.3, and the models.dev profile refresh.

### Added

- langchain/agents/middleware: the client-side tool search suite (#42055, #42056, #42057, #42208, #42213, #42248) — `ToolSearchMiddleware` in all four loading modes (`bind` hides the catalog and re-appends found tools in found order behind a `tool_search` tool; `dispatch` keeps a fixed tool list and rewrites model responses/history around a `call_tool(name, arguments)` tool with per-message `langchain_tool_search_dispatched` replay metadata and `ls_dispatched_via` trace marking; `native` defers catalog tools and injects the provider's server-side search spec with an overridable `PrepareRequest` kill-switch; search-only hides without loading), driven by `ToolRetriever` implementations `BM25ToolRetriever` (Okapi BM25, exact-name-first ranking, one index per tool set) and `EmbeddingToolRetriever` (content-hashed ids, score threshold, external-store fetch widening). `searchable_tools` accepts static names/tools or a per-state callable that defines the whole catalog (per-user tools). Loaded tools ride the `tool_search_loaded` keep-first state field, rebuilt from history artifacts so copied threads keep them. `NewDeferredTool` now merges `defer_loading` into existing extras and `DeferredTool` exposes `Extras()`.
- core/lcerrors, core/streamevents, partners/openai, partners/anthropic: the finish-signal system (#42321, #42351, #42365, #42364) — `IncompleteStreamError` (retryable `ModelError` carrying the partial message), `HasFinishSignal` over the three finish fields, `WithRequireFinishSignal` tri-state on both partners, and `language.FinishSignalChecker` for third-party models. Defaults ON only against OpenAI's / Anthropic's own API endpoints (custom base URLs, custom clients, and Azure opt out); a truncated stream raises with the partial reply preserved, a `message_delta` stop reason or `response.completed` counts as the signal, and OpenAI-compatible servers are untouched.
- partners/openai/middleware: `OpenAIPromptCachingMiddleware` (#42415) — injects a caller-supplied `prompt_cache_key` (callable, str|None semantics) into every model call whose resolved endpoint is `api.openai.com` or `gateway.smith.langchain.com`, honoring explicit keys in model settings/extra; `WithPromptCacheKey` and the `ModelSettings` binder land on the ChatModel, and the fallback sanitizer strips the key for models that don't support it (#42349 companion).
- langchain/agents/middleware: `ModelFallbackMiddleware` gains `fallback_on` (#42349) — an error-type list or predicate filtering every attempt; non-matching errors propagate by identity and control-flow errors always pass.
- langgraph/channels, langgraph/graph: `TranscriptChannel` (#10089, #10097, #10106, #10109) — an append-only messages channel whose checkpoint holds a `(transcript_id, head)` pointer and stores each message once; edits/removes fork at the first difference, unchanged writes bump the version without storing, `after_put` marks entries at the checkpoint-version seam, and concurrent appends to one thread both finish by forking the loser onto a fresh chain (the in-memory saver implements transcript storage; other savers report not-supported). Beta, unexported from the default registries, mirroring Python.
- langgraph/graph: run-id-derived input message ids (#9991) — `InputMessageID(runID, key, index)` is the documented uuid5 contract, applied to id-less graph input on root runs only, with a saved-id veto that falls back to a random id (with a warning) when a derived id collides with the thread's history.
- core/runnables, core/language, partners: v2 `on_*_error` events carry the run's input (#41820) — every `chat_model_error` / `chain_error` / `llm_error` emission site (all four partners included) threads the start input into the error payload.
- core/tracers: cancelled chat-model runs classify as `cancelled` (#42294, #42312) — `RunStatusFromError` recognizes `context.Canceled` and cancel-cause `ExpectedCancellation` (deadline-shaped timeouts stay `error`, Python's `TimeoutError` posture); the openai Chat Completions stream's ctx-error early return now ends the run with an error event instead of dropping it, and error events carry the failing run's input. A native event producer that stops without `message-finish` dispatches a synthetic finish (assembled message, no finish fields) when no signal is required — Python's fallback for quiet producers.
- modelprofiles: `langchain-profiles refresh` reads effort entries from models.dev `reasoning_options` (#42476), warns when a default has no levels, and supports `[custom_models."<model>"]` tables (models models.dev doesn't list; orphaned overrides are skipped with a warning). The bundled profiles regenerate from the Python pin: `gpt-6.3-astra` (+healthcare) and the healthcare variants arrive with effort levels, `gpt-6.1-sol` gains levels + `medium` default, `claude-haiku-5-5` gains levels from models.dev, and the retired `gpt-5*` / `o3*` / `gpt-3.5-turbo` entries drop (#42467-era refreshes, #42473).

### Changed

- partners/openai: Responses API function tools send `strict: false` when strict is unset (#42311) — OpenAI's implicit strict mode no longer turns optional parameters required; explicit strict (both dict shapes) passes through verbatim and built-in tools are untouched.
- partners/mcp: adapter-built clients carry a 300s default request timeout (#42249) — a stalled `list_tools` or tool call is cut off and reaches the model as a classified, sanitized failure ToolMessage (`timed out`, `refused access (HTTP 401/403)`, `failed with JSON-RPC error <code>`, `failed with <Type>`) that never embeds raw error text; the client stays usable for the next call. URL-elicitation and configuration errors still raise.
- langchain/agents: a `jump_to="tools"` with nothing pending is a no-op (#41023) — the jump falls through to the default routing at all five consumption sites, so an always-jump middleware over a final answer ends the run instead of ping-ponging to the recursion limit, and stale `structured_response` state no longer ends a later turn.
- langchain/agents/middleware: `PIIMiddleware` redacts before anything streams or persists (#41580) — `apply_to_output` runs the model under the internal-call marker and redacts the response, `apply_to_tool_results` redacts results before the tools node writes them, and `PIIDetectionError` is now a non-retryable model error (model/tool retry stop on a block; `ToolRetryMiddleware` also stops retrying decline sentinels). With `apply_to_output`, model tokens no longer stream (the reply arrives whole), matching the documented upstream trade-off.
- langgraph/graph: a nested run without a checkpointer (or with exit durability) no longer stops at its own drain boundary (#10088) — it finishes and the parent drains at its own boundary, so a resume never re-runs finished subgraph steps; within one superstep interrupts now beat a concurrent drain, and real errors beat both.
- langgraph/graph: a failed async checkpoint save stops the run before the next superstep's nodes execute (#10139) — the recorded worker error is raised at the top of the loop instead of surfacing at the next save.

### Fixed

- core/streamevents: `HasFinishSignal` applies full Python truthiness — zero numbers and empty containers do not count as a finish signal.
- modelprofiles: per-provider bundles match the regenerated top-level registry.

## [0.16.2] - 2026-12-10

Cold-instance resume hardening (issue #3).

### Fixed

- langgraph/graph: an unscoped scalar `Options.Resume` now rides a run-level NULL-task `__resume__` pending write persisted against the resumed checkpoint before the run ticks, and the first task whose `Interrupt` call exhausts its resume queue consumes it exactly once — the port of Python's delivery path (`map_command`, `_io.py:74-75; _loop.py:1089-1103; get_null_resume(True)`, `types.py:1104-1110`). Delivery no longer depends on pending-write/task-id matching, so resuming from a fresh `CompiledGraph` (or process) over a durable saver binds on the first call instead of re-raising the pause once. Map resumes keep the per-interrupt NS/ID queue matching, and graphNS-scoped resumes keep the queue-append delivery (a Go extension).

## [0.16.1] - 2026-12-10

Upstream parity wave: Python deepagents 0.7.39-0.7.45 against the Go `deepagents/` MVP port of 0.7.38, plus the deepseek reasoning_content surfacing fix.

### Added

- partners/openaicompat: the deepseek factory surfaces the non-standard Chat Completions reasoning fields, mirroring langchain_deepseek.ChatDeepSeek's subclass overrides (chat_models.py:435-448, 470-487) — each stream chunk carries its reasoning delta slice and the non-stream message carries the full text in `additional_kwargs["reasoning_content"]` (stream-end aggregates concatenate), with OpenRouter's `reasoning` spelling as fallback (issue #2). The opt-in is `partners/openai.ChatModel.WithReasoningContentKwargs`, the composition stand-in for Python's provider-specific BaseChatOpenAI subclasses; the generic ChatOpenAI path keeps dropping these fields per langchain_openai's module docstring (base.py:7-11).
- deepagents/backends: `EncodableText` stores UTF-8-encodable file text — split WTF-8 surrogate pairs rejoin into the supplementary code point and lone surrogates become `U+FFFD` (#7972). `StateBackend.Write`/`Edit` and `FilesystemBackend.Write`/`Edit` apply it.
- deepagents/backends: `MatchPermissionGlob` evaluates permission rule paths with wcmatch `DOTGLOB` semantics, so `/**` also covers `/.env` and `/secrets/.ssh/key` (#8066). Discovery globs keep the stricter `MatchGlob` no-DOTMATCH behavior.
- deepagents/middleware: `FilesystemMiddleware.WrapModelCallResult` recovers from media the provider rejects — on an invalid-request failure, every current-turn tool result carrying image/video/audio/file blocks is swapped for a text notice (non-media blocks kept) and the call retries once; the swap persists through a Command update so later turns stay clean (#6515, #8115).

### Changed

- deepagents/middleware: `NewFilesystemMiddleware` rejects invalid permission mode, empty operations, and unknown operation names with the upstream error literals (#8078). The Go zero-value mode remains the default `allow`.
- deepagents/middleware: `read_file` default window is 1000 lines, matching upstream 0.7.44 (#8081); the tool description states 1000 lines and `edit_file` drops the incorrect "this tool errors otherwise" claim (#7823).

### Fixed

- deepagents/middleware: permission deny/interrupt rules, delete-subtree overlap analysis, and grep/glob result post-filters now cover hidden paths (#8066).
- deepagents/middleware: `glob` re-raises a graph interrupt a custom backend surfaces as an error, so approval-style pauses reach LangGraph instead of answering the model with `Error: glob failed` (#7820).

## [0.16.0] - 2026-12-08

Python-parity waves: the issue #1 streaming overhaul, request and response semantics from the four-way parity audits, built-in (provider-executed) Responses API tools, and the AllowPartial trim.

### Added

- partners/openai: `BuiltinTool` binds provider-executed Responses API tools — `web_search`, `file_search`, `code_interpreter`, `image_generation`, `mcp`, `apply_patch`, `tool_search`, `namespace`, `computer_use_preview`, and dated `web_search_preview_*` spellings — as verbatim wire specs on both APIs; Chat-Completions-shaped function specs flatten for Responses. Streaming `image_generation` tools get `partial_images: 1` injected; a user-supplied value is rejected.
- core/tools: `Func.WithExtras` and the optional `ToolExtrer` interface (Python `BaseTool.extras`); the openai binding forwards `defer_loading` and `async` onto tool definitions.
- partners/openai: `WithStore` and `WithPreviousResponseID` Responses state controls — `store=false` replays statelessly (provider item ids stripped, only encrypted reasoning replayed) and the previous-response reference truncates input after the last `resp_` id.
- core/messages: `AllowPartial` and `TextSplitter` trim options — block pruning then a binary-searched text split, for both first and last strategies.
- core/messages: `AddUsage`, `MergeDicts`, and `PreferMessageChunkID` streaming helpers; `InvalidToolCall` carries the raw args string and the parse error; `Message.Artifact` carries tool artifacts through the loop.
- partners/openai: `WithVerbosity` (Responses `text.verbosity`), `WithStreamUsage`, and usage read from every stream event; response metadata gains the `model_name` / `token_usage` / `system_fingerprint` / `service_tier` / `logprobs` key family, including service-tier-prefixed usage detail keys.
- ChatModelEnd stream events carry an aggregated payload (content join, usage sum, metadata merge, tool assembly) across all three providers.

### Changed

- Streaming is slice-only everywhere: providers emit incremental `ToolCallChunkBlock` slices and never re-emit assembled tool calls; consumers derive `ToolCalls` from the slices (Python's contract, fixes double execution).
- Responses requests: tool results send `{type: "function_call_output", call_id, output}` items (a `role: "tool"` item was invalid wire and broke multi-turn tool conversations), assistant tool calls replay as `function_call` items, and system messages become typed message input items instead of `instructions`.
- anthropic requests: consecutive human/tool turns merge per `_merge_messages`, tool call ids normalize to the `toolu_` shape, text citations and tool_use caller fields replay, and `is_error` always serializes.
- Chat Completions requests send `max_completion_tokens` (not `max_tokens`), rewrite system to developer on o-series models, and force `strict: true` on tools when a response_format is bound.
- `Func.Invoke` validates call arguments against the schema before running; missing required and unknown keys error (Python pydantic parity) instead of silently executing.
- openai tool_choice resolution follows bind_tools precedence: a bound tool name forces that function, a well-known built-in type forces `{"type": name}`, and Chat-Completions-only sampling parameters forward on the Responses path.
- `ConvertToOpenAIMessages` synthesizes `tool_calls` from tool_use blocks, expands tool_result blocks into ToolMessages, and emits `content: null` for tool-call-only assistant messages.
- CustomTool serializes flat `{"type": "custom", ...}` on Chat Completions too (previously nested under `function`).
- The coverage gate widened from 15 to 21 packages, all at or above 95%.

### Fixed

- Streaming agents double-executed tool calls and hit duplicate `tool_call_id` 400s when text and tool calls shared a turn (issue #1); the same sweep fixed dropped anthropic signature deltas, reasoning chunks overwriting earlier text, Chat Completions `[DONE]` re-emitting assembled calls, refusal text re-sending, and JSON-decoded annotations silently disappearing from text blocks.
- AllowPartial trim: the last-strategy boundary search tested the suffix without its boundary (could return over-budget lists), splitter candidates stacked the joined text on top of content blocks (partials were never kept), and the last strategy now keeps the trailing pieces of a split.

## [0.15.0] - 2026-12-05

Upstream parity wave: Python langchain-core 1.8.4-1.9.1 / langchain-openai 1.8.5-1.8.7 / langchain-anthropic 1.7.12-1.9.0 and langgraph 1.2.20-1.2.25.

### Added

- core/messages: translator lookup falls back from hyphenated provider names to underscores, matching LangChain.js labels (#42225).
- modelprofiles: declared `cache` field, prompt-cache policies for 19 Anthropic and 56 OpenAI models, and a "prompt cache policy" diff label (#42204).
- core/modelconfig: `AuthToken` and `CredentialsProvider` options; partners/anthropic sends a Bearer token and no longer sends an empty `x-api-key` (#40338, #42101).
- langchain/agents/middleware: `AnthropicPauseTurnMiddleware` continues `pause_turn` responses up to a bound and surfaces every response when the bound is exceeded (#41639).
- langgraph/graph: message IDs are stamped on writes to `add_messages` channels as well as messages delta channels, so graph input and later removals share one stable ID (#9772).
- core/messages: constructors mint `lc_<uuid4>` ids; `IsAutoID`, `MessagesEqual`, and `MessagesEqualIgnoringIDs` mirror Python message equality (#42069, #42073).
- core/language: streamed chunks reuse the first provider message id and fall back to `lc_run--<run id>` (#42050).
- core/tools, langgraph/graph: `StreamTools` mode with tool start/delta/end/error payloads and `EmitOutputDelta` (#9778, #9779).
- core/callbacks, core/tracers: explicit run status `cancelled` / `interrupted` with `ExpectedCancellation` and `RunStatusFromError` (#41785).
- langgraph/graph: `GetSubgraphs` / `SubgraphAt` match whole namespace segments (#9615).
- modelprofiles/cli: models.dev v2 fetch and defensive cache normalization; Go data matches pinned Python profiles.
- langgraph/remote: new `RunsClient` for `create`, `wait`, and `stream` with an optional `StrictResume` field sent only when set (#9599).
- langchain/tools: `ToolCallRequest.Override` with `WithToolCall` / `WithState`, preserving the original request (#9730).
- langgraph/graph, langgraph/prebuilt: `EdgeState` carries the edge-derived state into Send-dispatched ToolNodes, so tools see the same state as an edge invocation (#9728).
- tests: Go SDK parity suite now covers every ported surface with package-level Go tests; the test audit found and fixed two behavioral gaps.

### Fixed

- core/utils: `$ref` resolution decodes URI escapes and JSON Pointer `~1` / `~0` escapes before lookup (#42189).
- partners/openai: stream creation is bounded by `stream_chunk_timeout`; a stall before the first chunk reports `StreamChunkTimeoutError` with `chunks_received=0` and releases the connection (#42252).
- core/messages: `MessagesEqual` clears auto-generated ids only; a given id still differs from an auto id.
- partners/openai: stream-open timeouts keep the structured `StreamChunkTimeoutError` through the public `Stream` API and still match `lcerrors.ErrTimeout`.

## [0.14.4] - 2026-11-22

Upstream parity wave: Python langchain 1.4.10-1.5.2 / langchain-core 1.7.7-1.8.4. Every line of the port was re-audited against the upstream sources by six independent audit passes; findings (invented keys, masked wire shapes, silent drops) are fixed and covered by tests on the real wire shapes.

### Added

- core/streamevents: finish-reason fields on `response_metadata` (`finish_reason`, `normalized_finish_reason`, `finish_state`) with the provider-agnostic refusal/tool-call corrections applied at message-finish (#41926). Chunk streams carry chunk metadata through the bridge to the finish event.
- partners/anthropic: stop_reason mapping onto the shared fields (non-stream, message_delta, terminal chunk — the chunk also carries `model_provider`), `pause_turn` → `other`/`suspended`.
- partners/openai: Chat Completions mapping (refusal wins over stop; a forced tool_choice stop with tool calls becomes `tool_call`) and Responses mapping (`finish_reason` = raw status; incomplete reasons); streamed in-band errors classify as retryable `StreamServerError` on transient codes (#41952); `response.failed` reads `response.error`; Chat Completions in-band errors classify instead of being dropped.
- core/decisions: decision models (#41765) — `DecisionModel` interface (chat-model-shaped `opts ...runnables.Option`), Noul/Choice/Score/Box questions and typed answers with upstream wire forms (explicit nulls, required-field and [0,1] validation, per-type marshal order), `ClassifierRequest`/`ClassifierResponse`, usage completion, filtered views.
- langchain/agents/middleware: generic `ModelRouterMiddleware` and `AutoModeMiddleware` driven by any `DecisionModel` (#41766) — classify once per run, route model calls; Noul risk gate at 0.5 with a 30-message window, fail-closed, verbatim upstream defaults.
- partners/typesafe, partners/openai/decisions: `AsDecisionModel` adapters with provider-identity run events (`ls_provider`/`ls_model_name`/`usage_metadata` through the `cfg.Callbacks` path); TypeSafe gains Box support (#41767); openai folds Noul criteria into instructions, converts non-string content to text, rebuilds score legends from the questions, fails refusals with `lcerrors.ModelRefusalError`, and enforces one answer per question.
- langchain/agents/middleware: beta warning for the router (upstream decorates only `ModelRouterMiddleware`); `lc_source` internal-call channel (`summarization`/`tool_emulation`/`tool_selection`).
- langchain/tools: graph interrupts raised inside the tool-call wrap chain pause the run correctly instead of crashing (ParallelMap worker panics now reach the graph executor's recover); locked by `TestToolNodeWrapInterruptPausesAndResumes`.
- messages: usage details gain `audio` on both sides, anthropic ephemeral TTL keys (`ephemeral_5m_input_tokens`/`ephemeral_1h_input_tokens`) with the generic cache-creation count zeroed per upstream, and openai `cache_write_tokens`/`audio_tokens`/`thinking_tokens` flow through.

### Fixed

- HITL: synthetic reject/respond tool messages carry `lc_source="hitl_interrupt_decision"` plus the decision type (#41928); approve/edit stay untagged.
- Summarizer/model-call bookkeeping tokens never leak into the `messages` stream projection (#41579); StreamEvents keeps internal calls visible like upstream 1.4.10.
- partners/openai: the Responses error event decodes the real top-level `code`/`message` wire shape (the previous nested decoding never matched the real API); `response.incomplete` is a terminal event like `completed`.
- partners/anthropic: an empty thinking start emits its chunk (#41907); a text start carrying opening text seeds the block, streams it, and folds it into the assembled message; a redacted-thinking start emits its chunk; reasoning blocks round-trip as thinking blocks on the request side (signature kept, explicit empty thinking when only a signature came back).
- messages: usage-detail JSON keys are the upstream LangChain keys (`cache_read`, `cache_creation`, `reasoning`), not provider wire names; `UsageMetadata` counts are always emitted; `Message.UsageMetadata` serializes zero values correctly.

### Changed (breaking)

- `SummarizerFunc`, `ToolEmulationFunc`, and `ToolSelectionFunc` take a `context.Context` first param; the context arrives marked as a middleware-internal call so summary/emulation/selection tokens stay off the messages stream.
- `core/decisions.DecisionModel.Invoke` takes `...runnables.Option`; the request/response types are named `ClassifierRequest`/`ClassifierResponse` (Python names).
- `messages.InputTokenDetails`/`OutputTokenDetails` field names follow the upstream keys (`CacheRead`, `CacheCreation`, `Reasoning`, `Audio`, ephemeral TTL fields).
- HITL `interrupt_mode="per_call"` remains unported (upstream surfaces every pending call in one pause; Go interrupts unwind the whole tools node, so a per-call pause would re-execute approved side-effecting tools) — recorded in DIVERGENCES.md along with the service_tier usage prefixes, stream usage merge semantics, and decisions media-part instructions.

### Changed

- 11 commits on `feat/py-1.5.2-parity`. Full suite green, `golangci-lint` 0 issues, `make coverage` 97.7% merged; `core/decisions` at 99.5% statement coverage.

## [0.14.3] - 2026-11-22

### Fixed

- lint: replace deprecated `reflect.Ptr` with `reflect.Pointer` in `core/mustache`, `core/prompts`, and `core/utils`; normalize error strings and error variable names; drop a redundant type declaration and exercise an unused test field.
- core/retrievers: add 25 table-driven tests for option functions, time-weighted metadata parsing, and error branches. Statement coverage rises from 91.4% to 99.0%, clearing the CI gate (>= 95%).

### Changed

- `golangci-lint run ./...` reports 0 issues. `go vet ./...` is clean. `go test ./...` passes 83 packages. `make coverage` reports 97.7% merged total.

## [0.14.2] - 2026-11-22

### Added

- core/retrievers: `MultiVectorRetriever` with `similarity`, `mmr`, and `similarity_score_threshold` search types, configurable `id_key` and `search_kwargs`; `MergerRetriever` (round-robin merge), `TimeWeightedVectorStoreRetriever` (time-decayed salience rescoring), `RePhraseQueryRetriever` (single LLM query rewrite), and `SelfQueryRetriever` with an injectable structured-query translator. Python's vendor-specific builtin translators are not ported.
- core/retrievers: pure-local document compressors — `LLMChainExtractor`, `LLMChainFilter`, `EmbeddingsFilter`, `CrossEncoderReranker` with a `CrossEncoder` interface, and `LLMListwiseRerank`. All satisfy `DocumentCompressor` and work with `ContextualCompressionRetriever` and `documents.CompressorPipeline`.
- core/structuredquery: structured-query AST (`Comparison`, `Operation`, `StructuredQuery`), visitor dispatch, allowed operator/comparator validation, and a default visitor that emits `core/vectorstores` filter maps.
- core/outputparser: `BooleanOutputParser`, `NoOutputParser`, incremental `StreamingXMLParser`, streaming numbered/markdown list parsers with `DropLastN`, `PydanticOutputFunctionsParser`, `PydanticAttrOutputFunctionsParser`, and `PydanticToolsParser` with strict tool-call error aggregation.
- core/mustache: standalone Mustache engine with sections, inverted sections, partials, delimiter changes, unescaped tags, standalone-tag whitespace handling, and HTML escaping.
- core/prompts: f-string, Mustache, and Jinja2 formatter mapping, template variable extraction and validation, `MustacheSchema`, `FormatDocument`, and `GetDocumentInfo`. The Jinja2 formatter implements a documented subset (variables, `if`/`else`, `for`, `lower`/`upper`/`default`) and returns an explicit error for unsupported constructs.
- core/exampleselectors: `MaxMarginalRelevanceExampleSelector` with `FromExamples`, `SortedValues`, and `ExampleToText`.
- core/indexing: deterministic `HashStringToUUID` (UUIDv5), `HashString`, `HashNestedDict`, `SourceIDAssigner`, and `Batch`.
- core/utils: `StrictFormatter`, `DictIntOp`, `StringifyDict`, `CommaList`, `SanitizeForPostgres`, ANSI text helpers, `GetFromDictOrEnv`, `EnvVarIsSet`, `ParseAndCheckJSONMarkdown`, `UUID7` (RFC 9562), thread-safe `Tee` / `Safetee` / `AsyncTee` / `BatchIterate`, Google-style docstring parsing, `ToolExampleToMessages`, and Go-idiomatic equivalents of `xor_args`, `mock_now`, `guard_import`, `check_package_version`, and Pydantic subset-model helpers.
- langchain/agents/middleware: process-level default trace policy with call-time resolution.

### Changed

- 66 new Go files and 305 new unit tests. `go test ./...`, `go vet ./...`, and `gofmt -l` are clean.

## [0.14.1] - 2026-11-18

### Added

- examples: add 73 Go ports of every Python `langgraph/examples` notebook, each in its own standalone Go module with `go.mod`, `go.sum`, `main.go`, and `README.md`.
- examples: add 4 native LangGraph Go SDK examples and reorganize all examples into `langchain/`, `langgraph/`, and top-level `deepagent/`.
- Makefile: add `examples-validate` / `examples/validate` and `examples-clean` / `examples/clean` targets.

### Changed

- examples: convert all 86 examples to independent Go modules; every example runs with `go run .` and is validated by `examples/validate.sh`.
- docs: update example paths across README files, guides, and source comments.

## [0.14.0] - 2026-11-15

### Added

- deepagents: MVP port of Python `deepagents` v0.7.38 (Tiers 1-4) — `deepagents/backends` (Backend interface, `FilesystemBackend`, state-backed `StateBackend` with the files `MapMergeReducer`), `deepagents/middleware` (FilesystemMiddleware with the seven file tools, permission evaluation, HITL interrupt derivation, the same-batch parallel-mutation guard, SubAgentSpec compilation, and the `task`-tool SubAgentMiddleware), and `deepagents.CreateDeepAgent` assembling the full stack over `agents.CreateAgent` (state filesystem default, general-purpose subagent auto-add carrying the parent's tools/middleware, model-backed default summarizer, recursion limit 9999, checkpointer/store/response-format/state-fields/context-schema passthrough). Divergence register in DIVERGENCES.md (D1-D15 + parked items); runnable example in `examples/deepagent` (groq via partners/openaicompat, skips without `GROQ_API_KEY`).
- langgraph/channels: `BinaryOperator` channels unwrap an `Overwrite` marker on a channel's first write, seeding with the inner value — required by replacement-semantics state channels (deepagents `files`); documented under the binop zero-seed parity divergence entry.

## [0.13.0] - 2026-11-08

### Added

- core: standardized `RefusalBlock` content block + `lcerrors.ModelRefusalError` + `outputparser.RaiseIfRefused`, wired into the tool-call output parsers and `language.InvokeStructured` (langchain-core 1.7.5, #41582).
- core: `ConvertToOpenAIMessages` emits non-empty refusal blocks and skips empty ones (#41582).
- openai: refusal blocks both directions (chat-completions + responses APIs), including stream aggregation and structured-output refusal errors (#41582).
- anthropic: `stop_reason="refusal"` produces a `RefusalBlock` with category/explanation extras; refusal blocks are dropped on input; structured output raises `ModelRefusalError` on refusal instead of a no-tool-call parse error (#41582, #41715).
- anthropic: replayed compaction blocks keep their content and never leak `index`; nested non-direct `caller` passes through on server tool blocks, verbatim on client `tool_use` (#41637, #41678).
- gemini: safety-blocked responses (SAFETY / PROHIBITED_CONTENT / BLOCKLIST finish reasons, prompt block feedback) produce refusal blocks (#41658).
- langchain: `middleware.ModelRefusalMiddleware` with omit-inputs trace policy (#41582, #41689).
- langgraph: opt-in strict resume mode (`Options.StrictResume`) raising `types.UnknownInterruptError` for stale/empty/ambiguous resumes before any write (#9574, #9590).

### Changed

- langchain/agents: ModelRetryMiddleware now propagates non-retryable errors immediately instead of routing them through on_failure ("continue" no longer swallows them into an AIMessage) — aligns with Python model_retry, where RetryOn=False bypasses on_failure.

### Fixed

- anthropic: streaming terminal chunk carrying stop_reason/stop_details is emitted regardless of the stream-usage gate (usage itself stays gated) (#41582 wave).
- langgraph: exit-durability flush no longer overwrites the pause checkpoint when a run fails before saving any checkpoint (strict-resume rejections and other early errors left `Next` cleared, silently breaking later resumes); mirrors Python's `_put_checkpoint` early return (#9574 wave).

## [0.12.5] - 2026-11-03

Nested Stream emitter regression — v0.12.0's #9458 strip also dropped a
nested Stream's OWN emitter, so a graph node that streamed a child graph
with its own ThreadID received zero chunks (the run ended cleanly with no
events). Found by woca's goal mode (outer goal graph node streaming the
inner agent graph per cycle). Fix: `CompiledGraph.run` takes Stream's
emitter as an `own` parameter and installs it after the #9458 strip, so
the strip only ever drops carriers inherited from an enclosing run.

### Fixed
- langgraph: a nested own-thread `Stream` delivers its own chunks again
  (v0.11.1 semantics); a nested same-thread `Stream` keeps shadowing the
  caller's emitter; the #9458 drop for nested own-thread Invoke/AddSubgraph
  behavior is unchanged. Pinned by TestNestedStreamOwnThreadStillYields and
  TestNestedStreamSameThreadShadowsCallerEmitter.

## [0.12.4] - 2026-11-03

tool_end payload fix — closes the v0.12.3 known issue where default-converted tool errors emitted a nil ToolResult.

### Fixed
- agents: `tool_end` StreamEvents are emitted from the tools node's ordered post-conversion outcomes instead of from inside the wrap chain (which only observes raw errors since the v0.12.3 layering move). Default-converted tool errors carry their converted content and `status=error` again; a declined error (`ToolErrorMiddleware` propagation path, run failing) emits no `tool_end`, matching Python's no-`on_tool_end`-for-failing-tools shape; and concurrent siblings' `tool_end`s follow the call order rather than the completion order (batched at the tools node). In a mixed batch where one sibling's error is declined, the completed siblings' `tool_end`s are suppressed with it. TDD: three reproduction tests plus two regression pins (lifecycle ordering, middleware-converted path).

## [0.12.3] - 2026-11-02

ToolErrorMiddleware port — Python's per-exception tool-error disclosure middleware (#38781) as a first-class agent middleware, plus the ToolNode error-path layering it needs to observe raw tool errors. Plan: `docs/superpowers/plans/2026-11-02-tool-error-middleware.md`.

### Added
- agents: `middleware.ToolErrorMiddleware` — `OnError` receives each tool-execution error with its `ToolCallRequest`; returning content (string or content blocks) converts it into an error `ToolMessage` (status=error, tool name, call id), declining propagates the original error and fails the run (`tools.UnhandledToolError` sentinel bypasses the default conversion). Tool filter (`WithToolErrorToolInstances`), constructor validation, control-flow signals never reach the handler, and the ToolRetryMiddleware composition ordering (retry inner / error-format outer) is documented and pinned. Upstream's async-only split (`aon_error`) has no Go analog — single execution path.
- tools: `UnhandledToolError` — the decline marker `ToolErrorMiddleware` wraps propagated errors in; `ToolNode` strips it (all direct layers) at the conversion point and re-raises the original unconverted.

### Changed
- tools: `ToolNode` applies `handleToolErrors` at the runOne level, OUTSIDE the wrap chain, mirroring langgraph's `_run_one` — wrap middleware now observe raw tool errors instead of pre-converted messages. With no wrap chain the observable behavior is unchanged; one intended flip for existing `ToolRetryMiddleware` users inside create_agent's always-installed chain: retries now actually fire on tool failures (previously the in-chain conversion hid them, so the retry path was dead) and "continue"-mode failures carry the retry-formatted text. Wrapper-thrown errors (e.g. an HITL edit naming an unregistered tool) are now default-converted where they previously failed the run — matching Python's `handle_tool_errors=True` mode.

### Known issues
- With create_agent's always-installed wrap chain, `tool_end` stream events for default-converted tool errors carry a nil ToolResult (previously the converted text). Python emits no `on_tool_end` at all for failing tools (only `on_tool_error`), so neither shape has an upstream analog; see DIVERGENCES.md.

## [0.12.2] - 2026-11-02

Divergence-backlog round — four portable divergences paid down against the wave-4 references (upstream refresh check: no releases past langchain-core 1.7.3 / langchain 1.4.7 / langgraph 1.2.19 / langgraph-redis 0.5.2). Plan: `docs/superpowers/plans/2026-11-02-v0.12.2-backlog-divergences.md`.

### Fixed
- anthropic: `claude-fable-5*`/`claude-sonnet-5-5*` reject `top_k` and non-default (`!= 1`) `top_p`/`temperature` during request validation with Python's verbatim messages (#40106, #40882), and fable-5 payloads drop `temperature`/`top_k`/`top_p` at build — ordered after the adaptive-thinking constraint injection so the pops win. The Go model exposes no call-time sampling channel, so constructor values are validated (Python's per-request-kwargs half is unreachable in Go).
- anthropic: a leading system message's tool-change blocks forward unconditionally (Python `preserve_tool_changes=True`, #40758) instead of being gated on the profile's `mid_conversation_tools`; the in-place mid-conversation gate remains a documented divergence (Python forwards unconditionally there too; the Go gate is a client-side guard for the sonnet-5 server rejection the upstream profile data flags).
- langgraph: pinned (time-travel) resumes from an exit-mode anchor checkpoint no longer double-apply an already-hydrated task's write — stale synthetic-id anchored writes are excluded from the resume hydration seed and their delta channels sealed, mirroring Python's forced-snapshot protection for addressed resumes where reapply is disabled (#8548). The wave-4 invariant holds: the resumed task still re-executes, and a failed final save still does not make it look done.
- openai: chat-completions stream assembly keeps the first-seen tool-call id/name per index (sticky first-wins, Python `_merge_chunk_into_store`, #36834); args concatenation and per-slice forwarding are unchanged.

## [0.12.1] - 2026-11-02

Residuals wave — the review-owed debts of parity wave 4: openai streaming tool-call assembly, anthropic system-block narrowing / thinking validations / betas, and the langgraph pause-repair and interrupt_after persistence gaps, plus a mechanical gofmt gate. Spec/plan: `docs/superpowers/{specs,plans}/2026-11-02-v0.12.1-residuals*`.

### Fixed
- openai: chat-completions stream assembly keeps sparse-index tool calls — the final chunk iterated a dense 0..n-1 range over a streamed-index map, silently dropping any call whose index left gaps below the highest streamed index (Python `_merge_chunk_into_store` iterates the present indices in sorted order); dense index sets are unchanged.
- anthropic: unrecognized non-text/non-tool-change system blocks are dropped with the Python-shaped warning on the hoist path too (previously only in-place turns narrowed; the hoist kept the first block and failed); manual thinking config is rejected on the thinking-pinned model families (`claude-fable-5*`/`claude-sonnet-5-5*` reject any manual thinking, `claude-opus-5*` rejects enabled) with Python's verbatim remedies, effort-independently.
- langgraph: the #9235 injected-failure pause-repair family is uniform across durability modes — repair payloads keep snapshot-suppressed channels blob-free (a suppressed pause checkpoint cannot be re-materialized by its own repair), the exit-mode pause checkpoint gets the same failure repair its sibling write paths perform, and interrupt_after pause checkpoints persist the triggering superstep's below-cadence delta writes instead of deferring them until the run resumes.

### Added
- anthropic: the remaining #41180/#41536 request surfaces — thinking `display: updates` and `user_profile_id` auto-append their betas (task_budget → thinking-display → tool-change → user-profiles order), `WithUserProfileID` sets the constructor field, and `WithOutputConfig(map[string]any)` emits the constructor `output_config` (effort/format/task_budget, dict-then-`WithEffort` merge, `task_budget` auto-append).
- CI: gofmt gate — the `gofmt` formatter in golangci-lint (root module) plus a `make fmt-check` step; gofmt is module-blind so one `gofmt -l .` walk covers the nested checkpoint modules too, which `golangci-lint run ./...` cannot reach.

### Testing
- langgraph: dedicated unit test pinning the nil-ChannelValues decode guard (a tuple with no channel values must decode to a non-nil assignable map).

## [0.12.0] - 2026-11-01

Parity wave 4 — the late-October 2026 upstream releases (langchain-core 1.7.3 · langchain 1.4.7 · langgraph 1.2.19 · checkpoint 4.3.1 · prebuilt 1.1.1): the second DeltaChannel-correctness wave, the core 1.7.0 tool-call stream protocol, and partner catch-up. Spec/plan: `docs/superpowers/{specs,plans}/2026-11-01-parity-wave4*`; gap analysis: `reports/14-latest-release-port-gap.md`.

### Added
- langgraph: delta-channel persistence correctness (#8544/#9114) — every write carries its dispatch-position task path and sqlite/postgres/redis replay pending writes in live dispatch order; resumed sends dispatch above restored tasks, resumed siblings' delta writes apply exactly once, and resumed exit runs replay in live order.
- langgraph: exit-durability runs against a superseded checkpoint snapshot onto their own fork instead of contaminating the newer branch (#9269), covering the new-turn and pinned-at-latest cases.
- langgraph: every message written to a messages delta channel is stamped with a stable ID before apply/persist (#9275), so RemoveMessage targeting and ID dedupe survive persisted writes.
- langgraph: cooperative draining (#9281) — `Options.Control`/`Runtime.Control` RunControl requests stop the run at the next superstep boundary (breakpoints still win) with the requesting superstep committed, returning `*types.GraphDrainedError`; subgraphs and nested invokes inherit the caller's control (see DIVERGENCES.md).
- langgraph: messages streaming emits node-returned values (#9463); nested invokes with their own thread/checkpoint drop inherited stream carriers (#9458); graph export lists a ToolNode's tool names as `__tools` metadata via `AddNodeWithBound`/`prebuilt.AddToolNode` (#9449).
- langgraph: a delta channel's value survives its field changing to a plain reducer (#9302); a failed delta write repairs its checkpoint instead of stranding it (#9235); store namespace labels (incl. NUL bytes) are validated on every entry point (#9383); redis `GetTuple` returns pending writes, locked by test (langgraph-redis #220).
- core/partners: tool-call args stream as `tool-call-delta` protocol slices (#41257) — `content-block-start` skeleton carrying id/name, per-slice args deltas without repetition — emitted incrementally by openai (Responses and Chat Completions) and anthropic and assembled by `ChatModelStream.Dispatch` alongside the legacy shape; gemini/ollama stay whole-block (see DIVERGENCES.md).
- core: notification metadata helpers (#41540) — `lc_source`/`lc_data` add/get on messages, deep-merged across `MergeRuns`; LangSmith tracer accepts `address` (#41006); llm-cache global accessors.
- anthropic: `WithEffort`/`reasoning_effort` — `output_config` emission, profile-gated adaptive-thinking default, and the opus-5 thinking/effort conflict validation (#41536); mid-conversation system messages and tool changes gated on the model's profile with tool-change beta auto-append and beta-endpoint routing (#41180).
- modelprofiles: `mid_conversation_*` profile keys plus refreshed materialized data (#41180).

### Fixed
- langgraph: `trace_policy` scopes to tracers only (#9486) — usage aggregation, the messages bridge, and StreamEvents observe real payloads again (`callbacks.RawPayloadHandler` opt-out; language-forced scoping difference in DIVERGENCES.md).
- langgraph: a new turn's exit input write no longer lands on a paused thread's collision slot (#9114); pause checkpoints no longer strand sibling writes beside anchored snapshots (#9235 review).
- openai: Responses stream items land on the content block they started on after `output_index` drift (#41121); both chunk bridges keep wire indices collision-free.
- core: Mermaid export escapes node labels and drops nested containers from metadata labels (#41512); notification `lc_data` deep-merges instead of overwriting (#41540).

### Changed
- langgraph: **delta snapshot cadence defaults to 100 updates** (was 1000, #9420) — tighter replay-latency bound, more frequent full snapshots; pass an explicit `snapshotFrequency` to `NewDeltaChannel`/`NewMessagesDeltaChannel` to keep the old spacing.
- core/partners: **tool-call streaming uses the `tool-call-delta` protocol** (#41257) — consumers of content-block events see a start skeleton plus id/name-free args slices instead of repeated self-describing chunks; the assembled final chunk is unchanged.
- anthropic: requests requiring beta flags (in-place tool-change system blocks) automatically append the tool-change betas and post to `/messages?beta=true` (#41180).
- Publish checkpoint/sqlite and checkpoint/postgres v0.3.9 with the root module pinned to v0.12.0.

## [0.11.1] - 2026-10-24

### Fixed
- langgraph: reserve exit-durability delta anchor IDs before loop checkpoint IDs so an anchor created across a millisecond boundary cannot shadow the final checkpoint as the latest state or lose the next turn's delta input.
- runnables: make batch lifecycle tests verify independent per-run start/end pairs under controlled concurrency instead of assuming globally serial callback events.
- checkpoint/sqlite and checkpoint/postgres: preserve operation errors together with unexpected close/rollback failures instead of discarding cleanup errors; already-finished transactions remain a normal cleanup outcome.

### Changed
- Modernize Go 1.26 collection, iteration, pointer, and worker-pool idioms across modules while preserving public APIs, JSON formats, copy semantics, and nil/empty container behavior.
- Publish checkpoint/sqlite and checkpoint/postgres v0.3.8 with the root module pinned to v0.11.1.

### Testing
- Add deterministic checkpoint clock-boundary and concurrent batch lifecycle regressions, cleanup-error fault injection, and stable-ranking coverage.
- Validate the root and nested checkpoint modules with build, vet, race, and lint checks, plus offline integration type checks and the existing per-package coverage gate.

## [0.11.0] - 2026-10-13

Parity wave 3 — upstream releases of 2026-10-08 (langchain-core 1.6.9 · langchain 1.4.4 · openai 1.7.0) plus the TypeSafe/Jev partner and provider catch-up. Spec/plan: `docs/superpowers/{specs,plans}/2026-10-12-parity-wave3*`; gap analysis: `reports/13-latest-release-port-gap.md`.

### Added
- partners/typesafe: TypeSafe classifier for the Jev decision model (#40542/#40570/#40659) — Noul/Choice/Score questions with probability/confidence answers, recursive state serialization (messages anywhere inside JSON), `/v1/systemone` client with Bearer auth, and a typed `APIError` layer embedding `lcerrors.ProviderError` (safe `Error()` that never leaks body/headers; `errors.Is` sentinels and `errors.As` both work); retry-after-ms/-after/HTTP-date parsing.
- partners/typesafe/middleware: experimental `AutoModeMiddleware` (Noul risk gate, fail-closed, threshold 0.5, verbatim blocked notices) and `ModelRouterMiddleware` (Choice-based per-run model routing, JSON-native `model_route` state).
- partners/openai/decisions: OpenAI Decisions API client (#41125) — Predicate/Choice/Score questions, OpenAI-shape message mapping, string/Human-sequence/JSON input assembly, `POST /decisions` with lcerrors mapping and answer normalization.
- partners/openai/middleware: `AutoMode` (Decisions risk gate with with-images/text-only variants, 400/413 downgrade, verbatim notices) and `ModelRouter` (Choice routing with per-call model override via `WithModel`, omit-payload trace policy).
- partners/exa: `exa_search_results_json` / `exa_find_similar_results_json` tools and `SearchRetriever`, REST-direct (exa 1.1.0 parameter surface).
- partners/nomic: text embeddings via the Atlas API (nomic 1.0.1) — method-driven task_type defaults, explicit four-value validation, optional Matryoshka dimensionality.

### Fixed
- core/security: SSRF — IPv4-compatible (`::/96`, int>1) addresses now unwrap onto the IPv4 check path (`::127.0.0.1`, `::10.0.0.5`, `::169.254.169.254` previously bypassed loopback/private/metadata rules); NAT64 discovery prefix `64:ff9b:1::/48` joins the blocked ranges (langchain core #41151).
- summarization: the summary step retries once on `ErrModelContextOverflow` with the middle of the history cut out (half the measured tokens, capped at 40% of `max_input_tokens`) (#41159).

## [0.10.0] - 2026-10-06

Core-semantics parity with the October 2026 upstream releases (langchain-core 1.6.6 · langchain 1.4.3 · langgraph 1.2.13). Audited by an independent review pass before release; audit-driven hardening folded in (durable-serde safety for new state, Python-exact notice text, wired internal-call filtering).

### Added
- core/lcerrors: standard model error kinds (#39538) — `ModelErrorKind` classification (auth/permission/invalid-request/not-found/rate-limit/server/connection/timeout/context-overflow with 400-body sniffing), fine-grained `ErrModel*` sentinels (subsumed by `ErrProvider` for compatibility), `ProviderError.IsModelRetryable()` following Python's `is_retryable` defaults, and transport connection-refused/reset classification.
- agents: `DefaultRetryOn` predicate (Python `default_retry_on`, #39538) is now the default `RetryOn` for ModelRetryMiddleware and ToolRetryMiddleware — classified model errors retry only when retryable; unclassified errors retry.
- gemini: genai `APIError`s map onto the standard model error kinds (`errors.Is`-able sentinels, original error preserved in the chain).
- langgraph: `Interrupt.ResponseSchema` + `graph.InterruptWithSchema` (#8886) — surfaced interrupts carry the JSON Schema of the expected resume value, round-tripping through the durable checkpoint serde (resume values themselves are not validated against the schema; see DIVERGENCES.md).
- agents/middleware (HITL): edit decisions keep the model's original call on the AIMessage, record the reviewer's action in the `hitl_edited_tool_calls` state key (JSON-native, durable-saver serializable; rewritten every review round so stale edits cannot leak), substitute it at execution time via `WrapToolCall` (tool re-resolution included; an edited name binding no tool fails loudly), and prepend the edit notice naming the executed action (Python #40463 text; `WithEditNotice("")` disables). After-tools return-direct routing resolves executed tool names from client-tool messages, falling back to the model's recorded name.
- callbacks/langgraph: `callbacks.WithInternalCall`/`IsInternalCall` context marking filters middleware-internal model calls out of messages-mode projections and StreamEvents chat-model events (#39252; mechanism divergence, see DIVERGENCES.md); wired into the tool-selection and tool-emulator middleware model calls.

### Fixed
- agents: invalid tool calls are answered with error ToolMessages so the model receives corrective feedback (#40530); custom HITL rejection reasons are framed as user rejections (#39773).
- langgraph: delta channels are hydrated from the ancestor history on the run/resume/new-turn/UpdateState paths, so resumed runs continue accumulated values and update checkpoints include ancestor state (#8548, #9170, #9165, #9142); never-written delta channels short-circuit the history walk via ChannelVersions (#9141); delta counters advance over registered-but-never-materialized protos and exit-durability flush no longer double-advances.

## [0.9.2] - 2026-09-17

### Added
- Test coverage gate: unit tests for all parity catch-up packages brought to ≥95% statement coverage each (merged 98.3%) — pgvector 99.8%, redisvector 99.2%, MCP 98.6%, Gemini 100%, SQL toolkit 97.7%, Cohere/Jina rerank 98.1%, vectorstores 99.4%.
- `make coverage` / `make coverage-html` targets with a 95% red line over the tracked package list; a CI coverage job reports the per-package table to the job summary and fails below the threshold.
- CONTRIBUTING: documented the coverage gate, tracked packages, and the exemption process.

### Testing
- Error-injection coverage across the new partners (driver/rows errors, HTTP 5xx and mid-stream failures, malformed responses, elicitation failure branches, SQL guard lexer token paths) — all offline via fakes and mocks; env-gated e2e suites unchanged.

**Full Changelog**: https://github.com/ProjAnvil/langchain-golang/compare/v0.9.1...v0.9.2

## [0.9.1] - 2026-09-17

Full parity catch-up release: the complete RAG stack, MCP tool integration, a native Gemini provider, document loaders, the SQL toolkit, runnable examples, and a bilingual docs site. (Milestones M1–M3 of the parity catch-up program, released together.)

### Added — RAG stack
- vectorstores: declarative filter capability interface — `SearchOptions` + optional `OptionSearcher` (zero changes to the base interface), an 11-operator `$eq/$ne/$gt/$gte/$lt/$lte/$in/$nin/$between/$exists/$like` DSL matching Python's `SearchArgs.filter`, retriever kwargs pass-through, and in-memory/chroma adapters (af1b2af)
- partners/pgvector: pgx/v5 vector store — per-collection tables with auto DDL + HNSW/IVFFlat indexes, cosine/L2/IP distances, jsonb filter SQL (fully parameterized), pgxmock unit tests + env-gated conformance (c6fb101)
- partners/redisvector: RediSearch store — FT.CREATE vector schema, KNN search, declared-metadata JSON filtering, RESP2/RESP3 reply parsing, env-gated conformance against Redis Stack (933bd11)
- retrievers: `DocumentCompressor` abstraction + `ContextualCompressionRetriever`; `MultiQueryRetriever` (model-generated query variants), `ParentDocumentRetriever` (child retrieval → parent reassembly via a BaseStore docstore), `EnsembleRetriever` (RRF fusion, Python rank semantics) (9af9be2, 1906b50)
- partners/cohere & partners/jina: hosted rerank adapters (hand-written REST, zero SDK deps) (f118582)

### Added — models & tools
- partners/mcp: MCP adapter following langchain 1.4.0's `langchain.mcp` blueprint (mcp-go) — MCPConfig + ClientGroup connection models with namespaced tools, discovery cache modes, the four-quadrant result mapping (content blocks / structured artifact / error ToolMessage / transport raise), **elicitation bridged to LangGraph interrupts** (transport-independent, accept/decline/cancel), and destructiveHint-based HITL gating (f7d3e77)
- langgraph: `graph.InterruptSupported` context probe for partner adapters (34b42bd)
- partners/gemini: native Gemini chat model on the official genai SDK — tool calling + tool-choice mapping, structured output (responseJsonSchema), SSE streaming with terminal usage, multimodal inputs, provider self-registration; passes all five standardtests chat-model conformance layers (7b6533b)
- documentloaders: HTML (goquery), Web (http + HTML extraction, Python-aligned headers/metadata), and PDF (ledongthuc/pdf) loaders with golden-file tests (8a6b385)

### Added — toolkit, examples, docs
- langchain/toolkits/sqltoolkit: the four SQL tools (query / list_tables / schema / checker) over database/sql with **read-only guardrails** (single SELECT/WITH only, comment-stripped lexical analysis, write keywords rejected; guardrails verified against real bypass attempts) and sqlite/postgres introspection (917c7a3)
- examples/: 12 runnable examples — quickstart, HITL, streaming, subgraph resume, fault tolerance (retry + error handler), TracePolicy scrubbing, full RAG chain, MCP tools, Gemini agent, SQL agent, middleware suite, advanced retrievers (25ce7c3)
- docs site: mkdocs-material bilingual site with six new bilingual guides (RAG stack, MCP, Gemini, SQL toolkit, fault tolerance, loaders) and a GitHub Pages workflow (5381a38)
- CI: dependency pin alignment check keeping root and nested module pgx/go-redis versions in lockstep (8758bec)

### Fixed
- RRF rank base corrected to Python's 1-based semantics; Gemini stream double-Close panic and ctx registration leak; MCP adapter connection cleanup on partial startup failure; bounded waits on elicitation cancel; `$between` mixed-type validation; MMR double-embedding in pgvector/redisvector (audit fixes e70c9b7, 2d599a7, 12b9eae)

**Full Changelog**: https://github.com/ProjAnvil/langchain-golang/compare/v0.8.1...v0.9.1

## [0.8.1] - 2026-09-17

### Added
- langgraph: node-level error handlers (`NodePolicies.ErrorHandler`, mirroring langgraph 1.2.0 `error_handler=`): handlers receive the state snapshot and a typed `NodeError` after retries are exhausted and may return a plain update or a `Command`; the task error is persisted as a checkpoint ERROR write before the handler runs, so a crash mid-handler resumes into a handler re-run instead of the node.
- langgraph: per-node `TracePolicy` (`NodePolicies.Trace`, mirroring langgraph 1.2.11) — emit-side payload transforms applied before any tracer observes chain events; `OmitPayload` helper included. Processor panics fail closed (deliberate divergence, see DIVERGENCES.md).
- agents: middleware `TracePolicyProvider` hook (mirroring langchain 1.3.15) for per-middleware payload scrubbing.

## [0.8.0] - 2026-09-16

### Added
- CI (GitHub Actions): root module tests on a go 1.26/1.27 matrix, nested checkpoint module suites (sqlite, redis via miniredis, postgres via embedded binaries), golangci-lint v2.13.2 gate.
- openai: `parallel_tool_calls` serialization on both the Responses and Chat Completions paths via `BindToolsOptions.ParallelToolCalls`.
- anthropic: `ParallelToolCalls` now synthesizes `tool_choice.disable_parallel_tool_use`, defaulting tool_choice to `{"type":"auto"}` when unset.
- Community files: CONTRIBUTING, DIVERGENCES, SECURITY, and this CHANGELOG.
- Package-level godoc comments for all core/langchain/modelprofiles packages.

### Changed
- Error strings lowercased to Go convention across agents/embeddings/middleware (ST1005); lint findings cleared (86 → 0).

## [0.7.1] - 2026-09-16

### Changed
- Modernized to Go 1.26 idioms throughout (3a24fdf).

### Chore
- Pin langchain-golang v0.7.1 in nested checkpoint modules (29cacb1).

## [0.7.0] - 2026-09-12

### Breaking
- Graph-level default retry: `DefaultRetryOn` now retries all errors unless a custom `RetryOn` is set (Python parity).
- Subgraph checkpoint namespaces changed to NS-routed values; interrupted subgraphs pause the parent and resume via the new namespace scheme.
- Anthropic streaming now yields a terminal usage-only chunk on `message_delta` (aligns usage accounting with invoke).

### Added
- langgraph: interrupted-subgraph pause/resume across processes; durable pause writes (async/exit); per-run durability override and per-task subgraph checkpoints; graph-level default retry policy; semantic search for InMemoryStore (`index=` parity).
- runnables/callbacks: StreamEvents (Runnable-level `astream_events`, v2 projection); chain lifecycle events across all combinators; Bind/Pick/Each/BatchAsCompleted and fallback error filtering.
- agents: interrupt-based human-in-the-loop with cross-process approval; middleware tool/state auto-collection; tool-returned Commands and agent-hook jumps; `write_todos` state; per-call response_format/tool_choice/model_settings overrides; apply update-only Commands from `wrap_model_call` middleware.
- tracers: LangSmith run-tree tracing with a batched background client.
- partners/openaicompat: OpenAI-compatible provider registry (groq, mistralai, deepseek, xai, openrouter, fireworks, perplexity).
- partners/openai: multimodal inputs, Responses reasoning effort, streaming usage, sampling params (top_p/stop/seed/penalties/logit_bias/n/logprobs), honest capability declarations.
- partners/anthropic: usage cache token details, stop_sequences, explicit errors for non-base64 data URIs.
- language/agents: bind_tools options with tool_choice (ToolStrategy forces "any").
- standardtests: layered chat-model conformance suites (tool calling/choice, structured output, multimodal, streaming) wired to openai/anthropic/ollama.
- prompts: Partial and FewShotChatMessagePromptTemplate.
- core/language: real GPT-2 BPE (r50k_base) fallback token counting; messages usage-metadata scaling.

### Fixed
- openai: Chat Completions path serializes structured-output response_format; ToolStrategy narrowing override filters bindings and request tools.
- Durable pause writes, run-id tree, minted message ids, tracer payload ownership (final-review fixes).

## [0.6.5] - 2026-09-03
create_agent parity: return_direct, structured-output retry, routing, 9999 recursion default, dynamic model; nested module pin refresh.

## [0.6.4] - 2026-09-01
Graph visualization parity: `get_graph`, Mermaid options, xray, router probing, box-drawing ASCII.

## [0.6.3] - 2026-08-27
Streaming robustness, bounded batch concurrency, constructor error returns (rectification batch).

## [0.6.2] - 2026-08-26
tiktoken-go/tokenizer v0.8.1; Go floor raised to 1.26.

## [0.6.1] - 2026-08-26
tiktoken-based token counting (tokenizer v0.7.0, go 1.23 floor); anthropic count_tokens API-backed message counting.

## [0.6.0] - 2026-08-25
Initial public parity line: agents, graphs, checkpoint savers, partners (openai/anthropic/ollama/chroma), textsplitters, standardtests.

## [0.5.x] - 2026-08
Early development line preceding the parity baseline.

[Unreleased]: https://github.com/ProjAnvil/langchain-golang/compare/v0.20.0...HEAD
[0.20.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.19.2...v0.20.0
[0.19.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.18.2...v0.19.0
[0.18.2]: https://github.com/ProjAnvil/langchain-golang/compare/v0.18.1...v0.18.2
[0.18.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.17.1...v0.18.0
[0.17.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.16.2...v0.17.0
[0.16.2]: https://github.com/ProjAnvil/langchain-golang/compare/v0.16.1...v0.16.2
[0.16.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.14.4...v0.15.0
[0.12.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.9.2...v0.10.0
[0.9.2]: https://github.com/ProjAnvil/langchain-golang/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.8.1...v0.9.1
[0.8.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/ProjAnvil/langchain-golang/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/ProjAnvil/langchain-golang/compare/v0.6.5...v0.7.0
