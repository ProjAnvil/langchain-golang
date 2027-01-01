package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"net/url"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/caches"
	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/partners/internal/providerutil"
)

const defaultBaseURL = "https://api.openai.com/v1"

// ChatModel adapts LangChain chat calls to OpenAI's APIs. By default it uses
// the Responses API; WithChatCompletions switches it to the Chat Completions
// API (the classic `/chat/completions` endpoint, Python's default).
type ChatModel struct {
	config             modelconfig.Config
	boundTools         []tools.Tool
	structuredOutput   *structuredoutput.JSONSchema
	chatCompletions    bool
	reasoningEffort    string
	toolChoice         *ToolChoice
	parallelToolCalls  *bool
	responseFormat     map[string]any
	streamChunkTimeout time.Duration
	// verbosity mirrors Python ChatOpenAI(verbosity=...) (base.py:1036):
	// it rides on text.verbosity for the Responses API.
	verbosity string
	// store mirrors Python's store field: nil = provider default; false =
	// stateless replay (item ids drop, only encrypted reasoning replays).
	store *bool
	// usePreviousResponseID mirrors Python's flag (base.py:2119-2127): the
	// input truncates after the last AI message carrying a resp_ id, and that
	// id rides as previous_response_id.
	usePreviousResponseID bool
	// promptCacheKey mirrors Python's prompt_cache_key field
	// (base.py:3842-3885): a stable, non-sensitive key OpenAI uses for cache
	// routing (and the LangSmith Gateway uses to opt Anthropic models in to
	// automatic caching). It is a top-level request field on both APIs. Set
	// via WithPromptCacheKey or the modelconfig Extra passthrough
	// ("prompt_cache_key", the model_kwargs analog); nil = unset.
	promptCacheKey *string
	// streamUsage mirrors Python's stream_usage (base.py:936): nil defers to
	// the default resolution in shouldStreamUsage; WithStreamUsage pins it.
	streamUsage *bool
	// requireFinishSignal mirrors Python's require_finish_signal tri-state
	// (base.py, #42351): nil defers to the own-API default resolved in
	// RequiresFinishSignal; WithRequireFinishSignal pins it either way.
	requireFinishSignal *bool
	// reasoningContentKwargs opts the Chat Completions paths into surfacing
	// the non-standard reasoning fields (delta/message reasoning_content,
	// OpenRouter's reasoning spelling as fallback) in
	// additional_kwargs["reasoning_content"]. This is the Go stand-in for
	// Python's provider-specific BaseChatOpenAI subclasses
	// (langchain_deepseek.ChatDeepSeek); the generic ChatOpenAI never does
	// this (base.py:7-11 module docstring delegates non-standard fields to
	// provider packages).
	reasoningContentKwargs bool
	// reasoningDetailsKwargs opts the Chat Completions paths into additionally
	// capturing the OpenRouter `reasoning_details` arrays (response message
	// field and stream deltas) in additional_kwargs["reasoning_details"],
	// list-concatenating across chunks like Python's AIMessageChunk.__add__
	// (merge_lists). This is the Go stand-in for
	// langchain_openrouter._convert_dict_to_message/_convert_chunk_to_message_chunk
	// (chat_models.py:1366-1369, 1453-1456). It is deliberately separate from
	// reasoningContentKwargs so deepseek's wire contract stays unchanged —
	// langchain_deepseek does NOT capture reasoning_details (chat_models.py:
	// 435-487 captures only the reasoning text).
	reasoningDetailsKwargs bool
	// reasoningReplay opts the Chat Completions request builder into
	// serializing assistant-message reasoning kwargs back onto the wire:
	// additional_kwargs["reasoning_content"] becomes the `reasoning` field and
	// additional_kwargs["reasoning_details"] the `reasoning_details` field
	// (merged with the faithful port of _merge_reasoning_details and with
	// `rs_`-prefixed ephemeral ids stripped, mirroring
	// langchain_openrouter._convert_message_to_dict, chat_models.py:1366-1369).
	// Required for multi-turn tool loops against OpenRouter, which rejects
	// fragmented details with BadRequestResponseError otherwise.
	reasoningReplay bool
	// Sampling knobs mirroring Python BaseChatOpenAI's optional fields
	// (chat_models/base.py:753-781, 963). All are sent on the Chat
	// Completions API; only top_p also applies to the Responses API
	// (stop is dropped there, chat_models/base.py:4284-4286).
	topP             *float64
	stop             []string
	seed             *int
	presencePenalty  *float64
	frequencyPenalty *float64
	logitBias        map[int]int
	n                *int
	logprobs         *bool
	topLogprobs      *int
	// toolStrict carries the strict tri-state received through
	// BindToolsWithOptions (Python bind_tools' strict kwarg, base.py:2673-
	// 2677): nil leaves the tool definition's strict unset on the Chat
	// Completions path and to the #42311 default on the Responses path; a
	// non-nil value serializes explicitly on both request builders.
	toolStrict *bool
	// disabledParams mirrors Python's disabled_params field (base.py:1263-
	// 1274): {"param": nil | []any} — a nil value disables the parameter
	// entirely, a list disables the listed values. Consumed by
	// FilterDisabledParams at the structured-output assembly site
	// (base.py:2964, applied by core's function_calling bind).
	disabledParams map[string]any
}

// Compile-time guard: ChatModel (value receiver) satisfies
// language.StructuredCaller so the agent's ProviderStrategy native path
// (agents.invokeModel → language.InvokeStructured) can use it. A future
// refactor that drops InvokeStructured fails here.
var _ language.StructuredCaller = ChatModel{}

// Compile-time guard: ChatModel satisfies the optional language.ToolBinder
// capability so agent code can thread bind_tools tool_choice
// (agents.bindModelTools → BindToolsWithOptions).
var _ language.ToolBinder = ChatModel{}

// Compile-time guard: ChatModel satisfies the optional
// language.FinishSignalChecker capability so core's StreamEvents projection
// consults the same require_finish_signal resolution the adapter applies at
// its own stream ends (#42351).
var _ language.FinishSignalChecker = ChatModel{}

// Compile-time guards for the structured-output capability interfaces:
// language.StructuredStreamer (core's StreamStructured native route),
// language.StrictStructuredCaller (the agents ProviderStrategy strict=True
// channel, factory.py:1470-1473), structuredoutput.StrictConfigurer (the
// with_structured_output strict tri-state, base.py:2840-2852), and
// language.DisabledParamsFilterer (base.py:3055-3068).
var (
	_ language.StructuredStreamer                  = ChatModel{}
	_ language.StrictStructuredCaller              = ChatModel{}
	_ structuredoutput.StrictConfigurer[ChatModel] = ChatModel{}
	_ language.DisabledParamsFilterer              = ChatModel{}
)

// NewChatModel creates an OpenAI chat model adapter.
func NewChatModel(opts ...modelconfig.Option) ChatModel {
	cfg := modelconfig.New(opts...)
	if cfg.BaseURL == "" {
		cfg.BaseURL = defaultBaseURL
	}
	if cfg.Model == "" {
		cfg.Model = "gpt-4.1"
	}
	if cfg.Timeout == 0 {
		cfg.Timeout = 60 * time.Second
	}
	return ChatModel{config: cfg, streamChunkTimeout: resolveStreamChunkTimeout()}
}

// Invoke calls the OpenAI Responses API.
func (m ChatModel) Invoke(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (messages.Message, error) {
	cfg := runnables.NewConfig(opts...)
	if err := emit(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return messages.Message{}, err
	}

	// Global LLM cache consult-before-request (Python _generate_with_cache,
	// chat_models.py:2121-2146): the Go adapter carries no per-model cache,
	// so the resolved cache is the global one (llm_cache = get_llm_cache(),
	// the `self.cache is None` branch). A hit replays the cached message
	// through chat_model_end and never reaches the provider — and therefore
	// never acquires the rate limiter, which is applied only after the cache
	// check (chat_models.py:2153-2157: "we usually don't want to rate limit
	// cache lookups, but we do want to rate limit API requests").
	if message, hit, err := m.lookupGlobalCache(ctx, input); err != nil {
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return messages.Message{}, err
	} else if hit {
		if err := emit(ctx, cfg, callbacks.EventChatModelEnd, nil, message, nil); err != nil {
			return messages.Message{}, err
		}
		return message, nil
	}

	// Rate limiter acquire (Python chat_models.py:2156-2157): blocking until
	// a token is available, before the request; ctx cancellation aborts the
	// wait (the Go analog of Python's blocking acquire).
	if err := m.acquireRateLimit(ctx); err != nil {
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return messages.Message{}, err
	}

	response, err := m.createResponse(ctx, input)
	if err != nil {
		// chat_model_error carries the model input (#41820, Python
		// _send_error) and the original error (#42294) so tracers can
		// classify a cancelled run.
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return messages.Message{}, err
	}

	message := response.toMessage()
	// Global LLM cache update-after (Python chat_models.py:2281-2282): the
	// generation is stored only after a successful request, so a failed call
	// never poisons the cache.
	if err := m.storeGlobalCache(ctx, input, message); err != nil {
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return messages.Message{}, err
	}
	if err := emit(ctx, cfg, callbacks.EventChatModelEnd, nil, message, nil); err != nil {
		return messages.Message{}, err
	}
	return message, nil
}

// Batch invokes the model for each input while preserving order.
func (m ChatModel) Batch(
	ctx context.Context,
	inputs [][]messages.Message,
	opts ...runnables.Option,
) ([]messages.Message, error) {
	runnable := runnables.NewFunc(m.Invoke, m.InputSchema(), m.OutputSchema())
	return runnable.Batch(ctx, inputs, opts...)
}

// Stream calls the OpenAI Responses API with stream enabled.
func (m ChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	if err := emit(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return nil, err
	}
	// Rate limiter acquire before the stream request is opened, on both the
	// Responses and Chat Completions APIs (Python stream(), chat_models.py:
	// 918-919: acquire blocking right after on_chat_model_start, before the
	// first event is pumped). Streaming skips the global cache entirely: the
	// Python stream path drives self._stream directly, without the
	// consult-before/update-after of _generate_with_cache — the caching
	// abstraction does not support streaming (the xfailed
	// test_global_cache_stream, test_cache.py:256-272).
	if err := m.acquireRateLimit(ctx); err != nil {
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return nil, err
	}
	var stream runnables.Stream[messages.Message]
	var err error
	if m.chatCompletions {
		stream, err = m.createChatCompletionsStream(ctx, input, cfg)
	} else {
		stream, err = m.createResponseStream(ctx, input, cfg)
	}
	if err != nil {
		// chat_model_error carries the model input (#41820, Python
		// _send_error) and the original error (#42294) so tracers can
		// classify a cancelled run.
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return nil, err
	}
	return stream, nil
}

// InputSchema returns the chat input schema.
func (m ChatModel) InputSchema() schema.Schema {
	return schema.Schema{
		"type":        "array",
		"description": "chat messages",
	}
}

// OutputSchema returns the chat output schema.
func (m ChatModel) OutputSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"role":    schema.String("message role"),
		"content": schema.String("message content"),
	})
}

// BindTools returns a copy of the model with function tools bound.
// It is equivalent to BindToolsWithOptions(tools, language.BindToolsOptions{}).
func (m ChatModel) BindTools(boundTools []tools.Tool) (language.ChatModel, error) {
	next := m
	next.boundTools = append([]tools.Tool(nil), boundTools...)
	return next, nil
}

// BindToolsWithOptions implements language.ToolBinder, mapping the core
// ToolChoice modes onto this adapter's serialization: "auto"→"auto",
// "none"→"none", "any"→"required" (Python bind_tools' "any"/True mapping),
// and any other non-empty string to the named function tool
// ({"type":"function","function":{"name":X}}, flattened for the Responses
// API by the existing request builders). A zero-value ToolChoice keeps any
// constructor-level WithToolChoice value. ParallelToolCalls serializes as
// `parallel_tool_calls` on both the Responses and Chat Completions paths
// (Python BaseChatOpenAI default_params, chat_models/base.py:1340-1350
// exclude_if_none family); nil keeps the provider default (field omitted).
//
// Strict mirrors Python bind_tools' strict kwarg (base.py:2673-2677 →
// convert_to_openai_tool(tool, strict=strict), function_calling.py:480-488):
// nil writes no strict into the tool definition — Chat Completions omits the
// field and the Responses path falls to its #42311 strict:false default
// (Go's stand-in for Python's _LEAVE_STRICT_UNSET_KWARG channel, base.py:
// 2976-2977, which leaves the Responses tool to the API's implicit mode; the
// pinned Go default differs by design, see defaultResponsesStrictOff); a
// non-nil value serializes explicitly on both request builders. This method
// does NOT apply disabled_params filtering — Python's bind_tools does not
// filter either (only with_structured_output's assembly does, base.py:2964).
func (m ChatModel) BindToolsWithOptions(boundTools []tools.Tool, opts language.BindToolsOptions) (language.ChatModel, error) {
	next := m
	next.boundTools = append([]tools.Tool(nil), boundTools...)
	if opts.ToolChoice != "" {
		next.toolChoice = new(toolChoiceFromCore(opts.ToolChoice, boundTools))
	}
	if opts.ParallelToolCalls != nil {
		next.parallelToolCalls = opts.ParallelToolCalls
	}
	next.toolStrict = opts.Strict
	return next, nil
}

// toolChoiceFromCore translates a language.ToolChoice into this package's
// ToolChoice value, reusing the provider mapping Python's bind_tools applies
// to string choices (base.py:2679-2694): a name matching a bound tool (any
// tool with a name — functions, custom tools, named builtins) forces that
// function; otherwise a well-known builtin type forces the builtin itself
// ({"type": name}); anything else stays a named function choice.
func toolChoiceFromCore(choice language.ToolChoice, boundTools []tools.Tool) ToolChoice {
	switch choice {
	case language.ToolChoiceAuto:
		return ToolChoiceAuto()
	case language.ToolChoiceNone:
		return ToolChoiceNone()
	case language.ToolChoiceAny:
		return ToolChoiceRequired()
	default:
		for _, tool := range boundTools {
			if tool.Name() == string(choice) {
				return ToolChoiceFunction(string(choice))
			}
		}
		if wellKnownToolChoiceTypes[string(choice)] {
			return ToolChoiceRaw(map[string]any{"type": string(choice)})
		}
		// Any other string names the specific tool to force.
		return ToolChoiceFunction(string(choice))
	}
}

// WithChatCompletions returns a copy of the model that targets the Chat
// Completions API (`/chat/completions`) instead of the Responses API.
func (m ChatModel) WithChatCompletions() ChatModel {
	next := m
	next.chatCompletions = true
	return next
}

// WithReasoningEffort returns a copy of the model that requests a reasoning
// effort (low|medium|high), steering how hard reasoning models (OpenAI o-series
// / gpt-5 family) think before answering. Chat Completions requests carry it
// as the reasoning_effort scalar; Responses requests carry it as
// reasoning: {"effort": ...} (base.py). Non-reasoning models and gateways that
// don't know the field ignore it.
func (m ChatModel) WithReasoningEffort(effort string) ChatModel {
	next := m
	next.reasoningEffort = effort
	return next
}

// WithReasoningContentKwargs returns a copy of the model that surfaces the
// non-standard Chat Completions reasoning fields on the Chat Completions
// paths: each stream chunk carries its delta's reasoning slice and the
// non-stream response message carries the full text, both in
// additional_kwargs["reasoning_content"]. delta.reasoning_content wins when
// the key rides the wire (any value, empty string included); otherwise
// OpenRouter's "reasoning" spelling — presence-based in streams, truthy-based
// on the non-stream fallback, exactly like langchain_deepseek.ChatDeepSeek's
// subclass overrides (chat_models.py:435-448, 470-487). The default (unset)
// keeps generic ChatOpenAI's documented drop (langchain_openai's module
// docstring, base.py:7-11, delegates non-standard fields to provider
// packages); openaicompat's deepseek factory opts in here.
func (m ChatModel) WithReasoningContentKwargs() ChatModel {
	next := m
	next.reasoningContentKwargs = true
	return next
}

// WithReasoningDetailsKwargs returns a copy of the model that additionally
// captures OpenRouter's `reasoning_details` arrays on the Chat Completions
// paths: the non-stream message carries the response's details whole and each
// stream chunk carries its delta's slice, both in
// additional_kwargs["reasoning_details"] (truthy-gated like Python's
// `if reasoning_details := ...` — an empty array does not surface). Mirrors
// langchain_openrouter._convert_dict_to_message / _convert_chunk_to_message_chunk
// (chat_models.py:1366-1369, 1453-1456). Independent from
// WithReasoningContentKwargs so providers that must not capture details
// (deepseek) keep their exact wire contract; OpenRouter composes both
// options. The stream-end aggregate list-concatenates the slices like
// Python's chunk __add__ (merge_lists).
func (m ChatModel) WithReasoningDetailsKwargs() ChatModel {
	next := m
	next.reasoningDetailsKwargs = true
	return next
}

// WithReasoningReplay returns a copy of the model that serializes
// assistant-message reasoning kwargs back onto the Chat Completions wire:
// additional_kwargs["reasoning_content"] rides the `reasoning` field and
// additional_kwargs["reasoning_details"] the `reasoning_details` field, the
// latter merged (consecutive same-(type, index) fragments collapsed, text
// concatenated, other keys last-non-None-wins) and stripped of `rs_`-prefixed
// ephemeral ids. This is the Go stand-in for
// langchain_openrouter._convert_message_to_dict's assistant branch
// (chat_models.py:1320-1329), which is required for multi-turn conversations:
// the fragmented details streaming produced are rejected by the provider with
// BadRequestResponseError (`Invalid signature`) when replayed unmerged.
func (m ChatModel) WithReasoningReplay() ChatModel {
	next := m
	next.reasoningReplay = true
	return next
}

// WithToolChoice returns a copy of the model that sends tool_choice on both
// the Responses and Chat Completions APIs, mirroring Python
// bind_tools(tool_choice=...).
func (m ChatModel) WithToolChoice(choice ToolChoice) ChatModel {
	next := m
	next.toolChoice = &choice
	return next
}

// WithTopP returns a copy of the model that samples from the top-p
// probability mass, mirroring Python ChatOpenAI(top_p=...)
// (chat_models/base.py:781). Sent on both the Responses and Chat Completions
// APIs (chat_models/base.py:1343).
func (m ChatModel) WithTopP(topP float64) ChatModel {
	next := m
	next.topP = &topP
	return next
}

// WithStop returns a copy of the model with default stop sequences, mirroring
// Python ChatOpenAI(stop=...) (chat_models/base.py:963). Sent on the Chat
// Completions API only: Python drops stop from Responses payloads because the
// Responses API has no stop parameter (chat_models/base.py:4284-4286).
func (m ChatModel) WithStop(stop ...string) ChatModel {
	next := m
	next.stop = append([]string(nil), stop...)
	return next
}

// WithSeed returns a copy of the model with a generation seed, mirroring
// Python ChatOpenAI(seed=...) (chat_models/base.py:759). Chat Completions
// only.
func (m ChatModel) WithSeed(seed int) ChatModel {
	next := m
	next.seed = &seed
	return next
}

// WithPresencePenalty returns a copy of the model that penalizes repeated
// tokens, mirroring Python ChatOpenAI(presence_penalty=...)
// (chat_models/base.py:753). Chat Completions only.
func (m ChatModel) WithPresencePenalty(penalty float64) ChatModel {
	next := m
	next.presencePenalty = &penalty
	return next
}

// WithFrequencyPenalty returns a copy of the model that penalizes repeated
// tokens according to frequency, mirroring Python
// ChatOpenAI(frequency_penalty=...) (chat_models/base.py:756). Chat
// Completions only.
func (m ChatModel) WithFrequencyPenalty(penalty float64) ChatModel {
	next := m
	next.frequencyPenalty = &penalty
	return next
}

// WithLogitBias returns a copy of the model that biases the likelihood of
// specific token IDs, mirroring Python ChatOpenAI(logit_bias=...)
// (chat_models/base.py:772). Chat Completions only. JSON keys are the token
// IDs as strings, per the OpenAI API shape.
func (m ChatModel) WithLogitBias(bias map[int]int) ChatModel {
	next := m
	next.logitBias = bias
	return next
}

// WithN returns a copy of the model that requests N chat completions per
// prompt, mirroring Python ChatOpenAI(n=...) (chat_models/base.py:778). Chat
// Completions only. Like the rest of this adapter, only the first choice is
// surfaced.
func (m ChatModel) WithN(n int) ChatModel {
	next := m
	next.n = &n
	return next
}

// WithLogprobs returns a copy of the model that requests log probabilities,
// mirroring Python ChatOpenAI(logprobs=...) (chat_models/base.py:762). Chat
// Completions only. The returned logprobs live in the raw response, which
// this adapter does not yet surface on the message.
func (m ChatModel) WithLogprobs(enabled bool) ChatModel {
	next := m
	next.logprobs = &enabled
	return next
}

// WithTopLogprobs returns a copy of the model that requests the K most likely
// tokens per position, mirroring Python ChatOpenAI(top_logprobs=...)
// (chat_models/base.py:765); logprobs must be enabled for it to take effect.
// Chat Completions only.
func (m ChatModel) WithTopLogprobs(k int) ChatModel {
	next := m
	next.topLogprobs = &k
	return next
}

// WithStreamChunkTimeout returns a copy of the model with a per-chunk
// wall-clock timeout on streaming, mirroring Python
// ChatOpenAI(stream_chunk_timeout=...). 0 disables; negative values are
// rejected and fall back to the env/default with a WARNING (Python's field
// validator), matching the env-var path.
func (m ChatModel) WithStreamChunkTimeout(d time.Duration) ChatModel {
	next := m
	if d < 0 {
		fallback := resolveStreamChunkTimeout()
		slog.Warn("openai: invalid negative stream_chunk_timeout; falling back (pass 0 to disable)",
			slog.String("value", d.String()),
			slog.String("fallback", fallback.String()))
		next.streamChunkTimeout = fallback
		return next
	}
	next.streamChunkTimeout = d
	return next
}

// WithStore returns a copy of the model with the Responses API store flag
// pinned: false makes every request stateless — item ids never forward and
// only encrypted reasoning replays into the next request.
func (m ChatModel) WithStore(enabled bool) ChatModel {
	next := m
	next.store = &enabled
	return next
}

// WithPreviousResponseID returns a copy of the model that references the
// previous response by id instead of replaying the whole history: the input
// truncates to the messages after the last AI message carrying a resp_ id
// (base.py:2119-2127, _get_last_messages 4230-4260).
func (m ChatModel) WithPreviousResponseID() ChatModel {
	next := m
	next.usePreviousResponseID = true
	return next
}

// WithPromptCacheKey returns a copy of the model that sends prompt_cache_key
// as a top-level request field on both APIs, mirroring Python
// ChatOpenAI(prompt_cache_key=...) (base.py:3842-3885). An explicit
// model-level key takes precedence over the OpenAIPromptCachingMiddleware's
// injected default (middleware/prompt_caching.py, #42415). The
// modelconfig WithExtra("prompt_cache_key", ...) passthrough (the
// model_kwargs analog) is honored as an explicit key too.
func (m ChatModel) WithPromptCacheKey(key string) ChatModel {
	next := m
	next.promptCacheKey = &key
	return next
}

// PromptCacheKey reports the model-level explicit prompt_cache_key: the
// WithPromptCacheKey field, or the modelconfig Extra passthrough
// ("prompt_cache_key" string — the Go stand-in for Python's model_kwargs /
// extra_body precedence checks in
// middleware/prompt_caching.py:_with_cache_key, #42415). ok=false when unset.
func (m ChatModel) PromptCacheKey() (string, bool) {
	if m.promptCacheKey != nil {
		return *m.promptCacheKey, true
	}
	if value, ok := m.config.Extra["prompt_cache_key"]; ok {
		if key, isString := value.(string); isString {
			return key, true
		}
	}
	return "", false
}

// promptCacheKeyHosts mirrors Python's _PROMPT_CACHE_HOSTS
// (middleware/prompt_caching.py, #42415): the only endpoints the
// OpenAIPromptCachingMiddleware annotates. gateway.smith.langchain.com counts
// even though the Go port has no full gateway concept — the host allowlist is
// matched explicitly, exactly like Python's.
var promptCacheKeyHosts = map[string]bool{
	"api.openai.com":              true,
	"gateway.smith.langchain.com": true,
}

// SupportsPromptCacheKey reports whether the model's resolved endpoint host
// accepts a prompt_cache_key, mirroring Python's
// _supports_prompt_cache_key (middleware/prompt_caching.py, #42415), which
// checks the resolved SDK client base URL against the https host allowlist.
// Like Python's check this looks at the base URL only — a custom HTTP client
// does not disqualify (unlike usesOpenAIAPI, which keys the finish-signal
// default on the absence of one).
func (m ChatModel) SupportsPromptCacheKey() bool {
	parsed, err := url.Parse(strings.TrimRight(m.config.BaseURL, "/"))
	if err != nil || parsed.Scheme != "https" {
		return false
	}
	return promptCacheKeyHosts[parsed.Hostname()]
}

// BindModelSettings carries per-call bind kwargs onto a copy of the model —
// the structural equivalent of the agents package's ModelSettingsBinder
// capability (the model node passes the merged bind kwargs — effective
// provider kwargs overlaid by middleware model_settings — on every call,
// streaming included; factory.py:1361). This adapter consumes
// "prompt_cache_key" (PR #42415: the OpenAIPromptCachingMiddleware supplies
// it via model_settings) and "response_format" (a ProviderStrategy's schema
// reaching the model, the Go stand-in for bind_tools' response_format kwarg
// → _convert_to_openai_response_format, base.py:2766-2779 and 4595-4611);
// other keys degrade silently, matching the capability's documented
// degradation for settings without a Go option equivalent.
func (m ChatModel) BindModelSettings(settings map[string]any) (language.ChatModel, error) {
	next := m
	if key, ok := settings["prompt_cache_key"].(string); ok {
		next.promptCacheKey = &key
	}
	if raw, ok := settings["response_format"].(map[string]any); ok && len(raw) > 0 {
		name, sch, strict := responseFormatSettings(raw)
		next = next.WithStructuredOutputStrict(name, sch, strict)
	}
	return next, nil
}

// responseFormatSettings derives the structured-output binding from a
// "response_format" model setting, mirroring the two shapes Python's
// bind_tools accepts (base.py:2766-2779): the OpenAI-style wrapper
// {"type":"json_schema","json_schema":{name,schema,strict?}} (what the agents
// ProviderStrategy's to_model_kwargs produces, unwrapped with its strict
// read) or a bare JSON-schema dict (Python's response_format overload, named
// from its "title"). strict resolves per _convert_to_openai_response_format
// (base.py:4604-4611): an explicit bool wins (the wrapper's "strict" or the
// schema's own), otherwise nil — Python strict=None, which serializes as an
// explicit false.
func responseFormatSettings(raw map[string]any) (string, schema.Schema, *bool) {
	src := raw
	if nested, ok := raw["json_schema"].(map[string]any); ok &&
		raw["type"] == "json_schema" {
		if _, hasSchema := nested["schema"]; hasSchema {
			src = nested
		}
	}
	sch, _ := src["schema"].(map[string]any)
	if sch == nil {
		// Bare JSON-schema dict: the whole map is the schema.
		sch = raw
	}
	name, _ := src["name"].(string)
	if name == "" {
		if title, ok := sch["title"].(string); ok {
			name = title
		}
	}
	var strict *bool
	if value, ok := src["strict"].(bool); ok {
		strict = &value
	} else if value, ok := sch["strict"].(bool); ok {
		strict = &value
	}
	return name, schema.Schema(sch), strict
}

// ModelName reports the configured model identifier — the Go stand-in for
// Python's model_name field, read by BindStructuredOutput's incompatible-
// model check (base.py:2935-2945).
func (m ChatModel) ModelName() string { return m.config.Model }

// WithDisabledParams returns a copy of the model with parameters of the
// OpenAI client / chat.completions endpoint disabled, mirroring Python
// ChatOpenAI(disabled_params=...) (base.py:1263-1274): the map is shaped
// {"param": nil | ["val1", "val2"]} — nil disables the parameter entirely, a
// list disables the listed values. The filter is applied where Python
// applies it: the structured-output function_calling assembly
// (language.DisabledParamsFilterer, consumed by core's
// bindStructuredSchemaTool, base.py:2964 + 3055-3068), not bind_tools
// itself.
func (m ChatModel) WithDisabledParams(params map[string]any) ChatModel {
	next := m
	next.disabledParams = params
	return next
}

// FilterDisabledParams implements language.DisabledParamsFilterer, porting
// BaseChatOpenAI._filter_disabled_params (base.py:3055-3068): a parameter
// named in disabledParams is dropped when its configured value is nil (never
// use it) or when the value list contains the pending value. Go applies it
// to the two bind options with payload semantics — ToolChoice (the pending
// value is the choice string, Python's tool_choice) and ParallelToolCalls
// (the pending value is the bool, Python's parallel_tool_calls=False).
func (m ChatModel) FilterDisabledParams(opts language.BindToolsOptions) language.BindToolsOptions {
	if len(m.disabledParams) == 0 {
		return opts
	}
	if disabledParam(m.disabledParams, "tool_choice", string(opts.ToolChoice)) && opts.ToolChoice != "" {
		opts.ToolChoice = ""
	}
	if opts.ParallelToolCalls != nil &&
		disabledParamBool(m.disabledParams, "parallel_tool_calls", *opts.ParallelToolCalls) {
		opts.ParallelToolCalls = nil
	}
	return opts
}

// disabledParam reports whether a string-valued parameter is disabled: the
// configured value is nil (disable entirely) or a list containing value
// (Python's `self.disabled_params[k] is None or v in self.disabled_params[k]`,
// base.py:3063-3065).
func disabledParam(params map[string]any, key, value string) bool {
	configured, ok := params[key]
	if !ok {
		return false
	}
	if configured == nil {
		return true
	}
	values, ok := configured.([]any)
	if !ok {
		return false
	}
	for _, member := range values {
		if member == value {
			return true
		}
	}
	return false
}

// disabledParamBool is disabledParam for bool-valued parameters
// (parallel_tool_calls): the value set matches on bool equality so a
// {"parallel_tool_calls": [false]} configuration drops the false the
// structured-output assembly passes.
func disabledParamBool(params map[string]any, key string, value bool) bool {
	configured, ok := params[key]
	if !ok {
		return false
	}
	if configured == nil {
		return true
	}
	values, ok := configured.([]any)
	if !ok {
		return false
	}
	for _, member := range values {
		if member == value {
			return true
		}
	}
	return false
}

// WithVerbosity returns a copy of the model with the verbosity field set,
// mirroring Python ChatOpenAI(verbosity=...): the value rides on
// text.verbosity for the Responses API (base.py:4966-4971).
func (m ChatModel) WithVerbosity(v string) ChatModel {
	next := m
	next.verbosity = v
	return next
}

// WithStreamUsage returns a copy of the model with stream_usage pinned,
// mirroring Python ChatOpenAI(stream_usage=...): when true the Chat
// Completions stream sends stream_options.include_usage; when false it never
// does. Unset (the default) defers to shouldStreamUsage's resolution.
func (m ChatModel) WithStreamUsage(enabled bool) ChatModel {
	next := m
	next.streamUsage = &enabled
	return next
}

// WithRequireFinishSignal returns a copy of the model with
// require_finish_signal pinned, mirroring Python
// ChatOpenAI(require_finish_signal=...) (#42351): when true a stream that
// ends without any chunk carrying a finish reason raises
// lcerrors.IncompleteStreamError; when false it never does. Unset (the
// default) defers to RequiresFinishSignal's own-API resolution.
func (m ChatModel) WithRequireFinishSignal(enabled bool) ChatModel {
	next := m
	next.requireFinishSignal = &enabled
	return next
}

// shouldStreamUsage resolves the stream_usage default for the Chat
// Completions stream. Python defaults it on only when no custom base URL or
// client is configured (base.py:1489-1508); an unset value then still opts
// in for Azure endpoints (base.py:1917-1934). Go cannot distinguish an
// explicitly-set default URL from an unset one, so a URL equal to the SDK
// default counts as default-eligible.
func (m ChatModel) shouldStreamUsage() bool {
	if m.streamUsage != nil {
		return *m.streamUsage
	}
	base := strings.TrimRight(m.config.BaseURL, "/")
	if strings.Contains(base, "azure.com") {
		return true
	}
	return m.config.HTTPClient == nil && base == defaultBaseURL
}

// usesOpenAIAPI reports whether requests go to OpenAI's own API with the
// default client (Python's _openai_api_default, base.py:1065-1067 computed at
// base.py:1489-1508): no custom HTTP client is configured and the base URL is
// unset-or-default. Go cannot distinguish an explicitly-set default URL from
// an unset one — the same documented divergence as shouldStreamUsage — so a
// URL equal to the SDK default counts as default-eligible. Python's
// LangSmith-gateway clause has no Go counterpart (the port has no gateway
// concept), and Azure endpoints are never own-API here: Python's
// AzureChatOpenAI always sets openai_api_base, so _openai_api_default is
// False; the AzureChatModel wrapper overrides the resolution the same way.
func (m ChatModel) usesOpenAIAPI() bool {
	base := strings.TrimRight(m.config.BaseURL, "/")
	return m.config.HTTPClient == nil && base == defaultBaseURL
}

// RequiresFinishSignal resolves the finish-signal requirement for this model
// (Python BaseChatOpenAI._requires_finish_signal, base.py:2091-2100, #42351):
// an explicit require_finish_signal wins; the default is on only for OpenAI's
// own API, whose streams always end with a finish_reason (Chat Completions)
// or a response.completed / response.incomplete event (Responses API).
// OpenAI-compatible servers behind a custom base_url or client may not.
// Implements language.FinishSignalChecker so core's StreamEvents projection
// consults the same resolution.
func (m ChatModel) RequiresFinishSignal() bool {
	if m.requireFinishSignal != nil {
		return *m.requireFinishSignal
	}
	return m.usesOpenAIAPI()
}

// WithStructuredOutput returns a copy of the model configured for provider-native
// JSON-schema output.
func (m ChatModel) WithStructuredOutput(
	name string,
	outputSchema schema.Schema,
	strict bool,
) ChatModel {
	next := m
	cfg := structuredoutput.NewJSONSchema(name, outputSchema, strict)
	next.structuredOutput = &cfg
	return next
}

// WithStructuredOutputStrict implements structuredoutput.StrictConfigurer,
// the tri-state channel for Python's with_structured_output(strict=...)
// (base.py:2840-2852): nil is Python's strict=None, a non-nil pointer an
// explicit hint. The request builders serialize the tri-state per API — see
// buildChatCompletionsRequest (Chat Completions) and buildRequest (Responses):
// through this channel every state reaches the wire explicitly (None →
// strict:false on both paths, base.py:4604-4611), while the legacy
// WithStructuredOutput(bool) path keeps its previous shapes unchanged.
func (m ChatModel) WithStructuredOutputStrict(
	name string,
	outputSchema schema.Schema,
	strict *bool,
) ChatModel {
	next := m
	cfg := structuredoutput.NewJSONSchemaStrict(name, outputSchema, strict)
	next.structuredOutput = &cfg
	return next
}

// InvokeStructured implements language.StructuredCaller, producing a message
// whose text is JSON conforming to sch via OpenAI's native json_schema
// response_format. Used by the agent's ProviderStrategy native path
// (agents.invokeModel → language.InvokeStructured). It configures the model
// for structured output (deriving a name from sch's "title" if present, else
// "response_format") and delegates to InvokeStructuredStrict with a nil hint
// — Python's with_structured_output default (strict=None → serialized as an
// explicit strict:false, base.py:4604-4611), replacing the former hardcoded
// strict=true.
func (m ChatModel) InvokeStructured(
	ctx context.Context,
	input []messages.Message,
	sch schema.Schema,
) (messages.Message, error) {
	return m.InvokeStructuredStrict(ctx, input, sch, nil)
}

// InvokeStructuredStrict implements language.StrictStructuredCaller: the
// strict tri-state hint rides alongside the schema the way Python's agents
// ProviderStrategy passes bind strict=True for OpenAI-compatible Chat
// Completions models (factory.py:1470-1473). The gate mirrors Python's
// `isinstance(request.model, ChatOpenAI) and not use_responses_api`:
//
//   - Chat Completions path: the hint is honored verbatim — agents passing
//     &true serializes wire strict:true, matching Python's strict=True bind.
//   - Responses path: the hint is ignored and downgraded to nil (Python's
//     Responses OpenAI never receives the agents' strict=True; the
//     json_schema response_format's own default resolves None → False,
//     base.py:4604-4611), so the wire carries an explicit strict:false.
//
// Refusals and content-filter stops raise OpenAIRefusalError (see
// raiseOnRefusal); the parse itself stays the caller's job.
func (m ChatModel) InvokeStructuredStrict(
	ctx context.Context,
	input []messages.Message,
	sch schema.Schema,
	strict *bool,
) (messages.Message, error) {
	name := "response_format"
	if title, ok := sch["title"].(string); ok && title != "" {
		name = title
	}
	if !m.chatCompletions {
		// Responses OpenAI does not receive the agents' strict hint —
		// Python's factory.py:1470-1473 gates it on the CC API — so the
		// json_schema binding resolves strict=None → explicit false.
		strict = nil
	}
	msg, err := m.WithStructuredOutputStrict(name, sch, strict).Invoke(ctx, input)
	if err != nil {
		return messages.Message{}, err
	}
	if err := raiseOnRefusal(msg); err != nil {
		return messages.Message{}, err
	}
	return msg, nil
}

// StreamStructured implements language.StructuredStreamer: the json_schema
// response_format is already bound on the receiver (WithStructuredOutput /
// WithStructuredOutputStrict configure it) and Stream shares the request
// construction on both APIs (chatmodel.go Stream → createChatCompletionsStream
// / createResponseStream), so the model's own stream is forwarded verbatim.
//
// json_schema + tools, model calls a tool instead: the wrapper aborts the
// structured stream with a single zero-value chunk and then ends normally —
// no error (the Go stand-in for Python's RunnableLambda streaming
// degradation, whose _oai_structured_outputs_parser returns None on
// tool_calls and streams as [None], base.py:4637-4638). Once any chunk shows
// tool-call evidence the wrapper stops forwarding model chunks and, at the
// stream end, emits one zero-value messages.Message. A refusal or a
// content_filter finish surfaces as OpenAIRefusalError per chunk, matching
// _RefusalCheckedParser.transform's per-chunk check (base.py:4732-4745).
//
// A receiver without a structuredOutput binding is the function_calling
// shape (the schema is bound as a tool — Python's bind_tools route): tool
// calls there are the EXPECTED output, not a deviation. Python parses them
// progressively out of the accumulated AIMessageChunk.tool_calls
// (JsonOutputKeyToolsParser / PydanticToolsParser over
// BaseCumulativeTransformOutputParser, openai_tools.py:141, 230-303), so the
// stream is projected to the tool-args text only (toolArgsProjectionStream
// below): the Chat Completions and Responses streams carry the args as
// ToolCallChunkBlock partial-JSON slices while the message text stays empty,
// so forwarding the chunks plainly would leave core's cumulative parser with
// nothing to parse.
func (m ChatModel) StreamStructured(
	ctx context.Context,
	input []messages.Message,
	_ schema.Schema,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	upstream, err := m.Stream(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	if m.structuredOutput == nil {
		return &toolArgsProjectionStream{
			upstream: upstream,
			filter:   messages.NewToolArgsFilter(m.structuredToolName()),
		}, nil
	}
	return &toolCallAbortStream{upstream: upstream}, nil
}

// structuredToolName names the schema tool the function_calling bind put on
// the wire — Python derives the same name from the schema
// (convert_to_openai_tool(schema)["function"]["name"], chat_models.py:2804-2807)
// and hands it to JsonOutputKeyToolsParser(key_name=...) as the filter
// (openai_tools.py:305-312). Core's resolver binds exactly one tool for this
// face (bindStructuredSchemaTool), so its Name is the expected tool; the
// forced tool-choice name is the fallback shape of the same bind. Neither
// resolvable → "" disables the filter (every slice projects).
func (m ChatModel) structuredToolName() string {
	if len(m.boundTools) == 1 {
		return m.boundTools[0].Name()
	}
	if tc, ok := toolChoiceToolName(m.toolChoice); ok {
		return tc
	}
	return ""
}

// toolArgsProjectionStream is the streamed function_calling face: it
// consumes the model's chunks and forwards ONLY the structured tool's
// tool-call argument text — the partial-JSON slices in ToolCallChunkBlock —
// as fresh messages.AI(argsDelta) chunks, so core's cumulative parser
// accumulates the same progressive args Python's tools parsers extract from
// AIMessageChunk.tool_calls (openai_tools.py:230-303). The ToolArgsFilter
// applies Python's key_name filter on the wire (openai_tools.py:305-312):
// slices of any OTHER tool call are skipped, where Python's key_name filter
// drops them at parse. Plain text deltas are dropped: the tools parsers read
// tool_calls only, and mixed-in text would corrupt the accumulated JSON. A
// refusal block or a content_filter finish surfaces as OpenAIRefusalError
// per chunk, matching _RefusalCheckedParser.transform's per-chunk check
// (base.py:4732-4745). The stream ends cleanly when no matching tool call
// arrived: Python's JsonOutputKeyToolsParser returns None for a
// no-tool-call (or wrong-tool-only) message and the cumulative transform
// never yields None (transform.py:143-148).
type toolArgsProjectionStream struct {
	upstream runnables.Stream[messages.Message]
	filter   *messages.ToolArgsFilter
	ended    bool
}

func (s *toolArgsProjectionStream) Next(
	ctx context.Context,
) (messages.Message, bool, error) {
	for {
		if s.ended {
			return messages.Message{}, false, nil
		}
		chunk, ok, err := s.upstream.Next(ctx)
		if err != nil {
			s.ended = true
			return messages.Message{}, false, err
		}
		if !ok {
			s.ended = true
			return messages.Message{}, false, nil
		}
		if err := raiseOnRefusal(chunk); err != nil {
			s.ended = true
			return messages.Message{}, false, err
		}
		delta, _ := s.filter.Delta(chunk)
		if delta == "" {
			continue
		}
		return messages.AI(delta), true, nil
	}
}

func (s *toolArgsProjectionStream) Close() error {
	return s.upstream.Close()
}

// toolCallAbortStream wraps a message stream for structured output: chunks
// pass through while no tool call has been seen; the first tool-call
// evidence flips the wrapper into its aborted state, suppressing the
// remaining model chunks; at the end an aborted wrapper emits exactly one
// zero-value messages.Message chunk and closes normally.
type toolCallAbortStream struct {
	upstream runnables.Stream[messages.Message]
	aborted  bool
	ended    bool
}

// Next forwards the upstream chunk unless the model switched to tool calls.
func (s *toolCallAbortStream) Next(ctx context.Context) (messages.Message, bool, error) {
	if s.ended {
		return messages.Message{}, false, nil
	}
	for {
		chunk, ok, err := s.upstream.Next(ctx)
		if err != nil {
			s.ended = true
			return messages.Message{}, false, err
		}
		if !ok {
			s.ended = true
			if s.aborted {
				// Python streams the parser's None result as [None]; Go has
				// no nil chunk at the message layer, so the zero value is
				// the T-agnostic stand-in (base.py:4637-4638).
				return messages.Message{}, true, nil
			}
			return messages.Message{}, false, nil
		}
		if err := raiseOnRefusal(chunk); err != nil {
			s.ended = true
			return messages.Message{}, false, err
		}
		if chunkHasToolCalls(chunk) {
			s.aborted = true
			continue
		}
		if s.aborted {
			continue
		}
		return chunk, true, nil
	}
}

func (s *toolCallAbortStream) Close() error {
	return s.upstream.Close()
}

// chunkHasToolCalls reports whether a streamed chunk carries tool-call
// evidence: parsed ToolCalls/InvalidToolCalls (the non-stream and
// already-assembled shapes) or ToolCallChunkBlock content blocks (the
// wire-delta shape both API streams emit for function calls). The Go
// accumulation layer does not fold chunk blocks into ToolCalls (messages
// chunk.go divergence note), so both shapes must be recognized.
func chunkHasToolCalls(chunk messages.Message) bool {
	if len(chunk.ToolCalls) > 0 || len(chunk.InvalidToolCalls) > 0 {
		return true
	}
	for _, block := range chunk.ContentBlocks {
		if _, ok := block.(messages.ToolCallChunkBlock); ok {
			return true
		}
	}
	return false
}

// Capabilities returns the adapter capability declaration. Every flag is
// exercised by both API paths (Responses and Chat Completions) in Invoke and
// Stream alike: image/url/audio inputs serialize through the shared request
// builders, usage metadata is extracted on invoke and on the final stream
// chunks (stream_options.include_usage / response.completed), and streaming
// is fully implemented for both APIs.
func (m ChatModel) Capabilities() language.ChatModelCapabilities {
	return language.ChatModelCapabilities{
		ToolCalling:      true,
		ToolChoice:       true,
		StructuredOutput: true,
		JSONMode:         true,
		ImageInputs:      true,
		ImageURLs:        true,
		AudioInputs:      true,
		UsageMetadata:    true,
		Streaming:        true,
	}
}

// LLMType reports the model's Python "_llm_type" identifier, used by
// middleware (e.g. SummarizationMiddleware) to tune provider-specific
// behavior. Mirrors Python's `BaseChatModel._llm_type` attribute.
func (m ChatModel) LLMType() string { return "openai-chat" }

// acquireRateLimit blocks until the configured limiter (modelconfig
// WithRateLimiter) admits the request, mirroring Python BaseChatModel's
// rate_limiter.acquire(blocking=True) call sites: after the cache lookup and
// before the provider request in _generate_with_cache (chat_models.py:
// 2153-2157), and before the stream request is opened in stream()
// (chat_models.py:918-919). Python's blocking loop polls until tokens are
// available and cannot be interrupted; the Go port threads ctx so a cancelled
// call aborts the wait with the context error instead of waiting out the
// token window.
func (m ChatModel) acquireRateLimit(ctx context.Context) error {
	if m.config.RateLimiter == nil {
		return nil
	}
	if _, err := m.config.RateLimiter.Acquire(ctx, true); err != nil {
		return fmt.Errorf("openai %s: rate limiter acquire: %w", m.config.Model, err)
	}
	return nil
}

// lookupGlobalCache consults the global LLM cache (core/caches.SetLLMCache /
// GetLLMCache) before a request, mirroring the global-cache branch of
// _generate_with_cache (chat_models.py:2121-2146): the model carries no
// per-model cache, so the resolved cache is the global one and caching is
// always on (Python's check_cache = self.cache is not False with no explicit
// False). The key is (prompt, llmString); a hit converts the stored
// generations back into the message Python's _convert_cached_generations
// would replay (chat_models.py:1560-1599): the stored chat generation's
// message, or a plain AI text message built from Text with generation_info
// as response metadata for text-only entries.
func (m ChatModel) lookupGlobalCache(
	ctx context.Context,
	input []messages.Message,
) (messages.Message, bool, error) {
	cache := caches.GetLLMCache()
	if cache == nil {
		return messages.Message{}, false, nil
	}
	prompt, err := cachePromptKey(input)
	if err != nil {
		return messages.Message{}, false, err
	}
	generations, ok, err := cache.Lookup(ctx, prompt, m.llmCacheKey())
	if err != nil || !ok || len(generations) == 0 {
		return messages.Message{}, false, err
	}
	generation := generations[0]
	if generation.Message != nil {
		return *generation.Message, true, nil
	}
	msg := messages.AI(generation.Text)
	if generation.GenerationInfo != nil {
		msg.ResponseMetadata = maps.Clone(generation.GenerationInfo)
	}
	return msg, true, nil
}

// storeGlobalCache updates the global LLM cache after a successful invoke,
// mirroring Python's update-after (chat_models.py:2281-2282). The assistant
// message rides Generation.Message (Python's ChatGeneration.message) so hits
// reconstruct tool calls and metadata; Text keeps the plain content for
// text-only consumers.
func (m ChatModel) storeGlobalCache(
	ctx context.Context,
	input []messages.Message,
	message messages.Message,
) error {
	cache := caches.GetLLMCache()
	if cache == nil {
		return nil
	}
	prompt, err := cachePromptKey(input)
	if err != nil {
		return err
	}
	msg := message
	return cache.Update(ctx, prompt, m.llmCacheKey(), []caches.Generation{{
		Text:    msg.Content,
		Message: &msg,
	}})
}

// cachePromptKey serializes the input messages for the cache prompt, mirroring
// Python's prompt normalization (chat_models.py:2129-2137): each message id is
// stripped before encoding — dumps(normalized_messages) over
// msg.model_copy(update={"id": None}) — so functionally identical messages
// with different ids share one cache entry (test_cache.py:484-510). Go's
// analog of Python's dumps is the message JSON codec.
func cachePromptKey(input []messages.Message) (string, error) {
	normalized := make([]messages.Message, len(input))
	for i, msg := range input {
		if msg.ID != "" {
			msg.ID = ""
		}
		normalized[i] = msg
	}
	encoded, err := json.Marshal(normalized)
	if err != nil {
		return "", fmt.Errorf("openai: cache prompt serialization: %w", err)
	}
	return string(encoded), nil
}

// llmCacheKey builds the llm_string half of the global-cache key, mirroring
// BaseChatModel._get_llm_string (chat_models.py:1733-1745): the serialized
// model representation, then "---", then the sorted invocation params (stop —
// the only per-call param Python threads through; the Go adapter carries none
// per call). The representation covers the configuration that shapes a
// request — model identity, sampling knobs, tools, tool choice, response
// format, reasoning knobs, and the Extra passthrough (the model_kwargs
// analog) — encoded as canonical JSON (encoding/json sorts map keys, the
// sort_keys=True analog). Credentials, endpoints, HTTP clients, and the rate
// limiter are excluded: Python serializes neither secrets nor client objects,
// rate_limiter rides exclude=True (chat_models.py:402), and
// test_rate_limiting.py:212-224 pins that limiter information is not part of
// the cache key.
func (m ChatModel) llmCacheKey() string {
	repr := map[string]any{
		"llm_type":          m.LLMType(),
		"model":             m.config.Model,
		"extra":             m.config.Extra,
		"temperature":       m.config.Temperature,
		"max_tokens":        m.config.MaxTokens,
		"top_p":             m.topP,
		"seed":              m.seed,
		"presence_penalty":  m.presencePenalty,
		"frequency_penalty": m.frequencyPenalty,
		"logit_bias":        m.logitBias,
		"n":                 m.n,
		"logprobs":          m.logprobs,
		"top_logprobs":      m.topLogprobs,
		"reasoning_effort":  m.reasoningEffort,
		"verbosity":         m.verbosity,
		"store":             m.store,
	}
	if m.chatCompletions {
		repr["api"] = "chat-completions"
	} else {
		repr["api"] = "responses"
	}
	toolNames := make([]string, 0, len(m.boundTools))
	for _, tool := range m.boundTools {
		toolNames = append(toolNames, tool.Name())
	}
	if len(toolNames) > 0 {
		repr["tools"] = toolNames
	}
	if m.structuredOutput != nil {
		repr["structured_output"] = map[string]any{
			"name":   m.structuredOutput.Name,
			"schema": m.structuredOutput.Schema,
			"strict": m.structuredOutput.Strict,
		}
	}
	if m.responseFormat != nil {
		repr["response_format"] = m.responseFormat
	}
	if m.toolChoice != nil {
		repr["tool_choice"] = m.toolChoice.value
	}
	if m.parallelToolCalls != nil {
		repr["parallel_tool_calls"] = *m.parallelToolCalls
	}
	if key, ok := m.PromptCacheKey(); ok {
		repr["prompt_cache_key"] = key
	}
	encoded, err := json.Marshal(repr)
	if err != nil {
		// Unreachable for JSON-shaped configuration; degrade to the model
		// identity rather than failing the call over a cache key.
		return m.LLMType() + "---" + m.config.Model
	}
	// The params section mirrors str(sorted({**kwargs, "stop": stop}.items()))
	// — canonical JSON of the stop-shaped param map (Python's
	// {**kwargs, "stop": stop} with sorted items; the adapter carries stop as
	// model state, WithStop).
	var stopParam []string
	if len(m.stop) > 0 {
		stopParam = m.stop
	}
	params, _ := json.Marshal(map[string]any{"stop": stopParam})
	return string(encoded) + "---" + string(params)
}

func (m ChatModel) createResponse(
	ctx context.Context,
	input []messages.Message,
) (responsePayload, error) {
	if m.chatCompletions {
		return m.createChatCompletionsResponse(ctx, input)
	}
	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	defer cancel()
	request, err := m.buildRequest(input)
	if err != nil {
		return responsePayload{}, err
	}
	resp, err := postJSON[responsePayload](ctx, m.config, "/responses", request)
	if err != nil {
		return responsePayload{}, err
	}
	// Surface misconfigured endpoints / wrong model names loudly. Gateways that
	// wrap errors in HTTP 200 bodies (e.g. {"code":500,...} or {"error":{...}})
	// decode into an all-zero responsePayload.
	if len(resp.Output) == 0 && resp.Model == "" && resp.Usage == (usagePayload{}) {
		return responsePayload{}, fmt.Errorf(
			"openai %s: response parsed but empty — likely wrong BASE_URL or unsupported model (ensure BASE_URL ends with /v1 and the model ID is valid for this endpoint)",
			m.config.Model)
	}
	return resp, nil
}

func (m ChatModel) buildRequest(input []messages.Message) (requestPayload, error) {
	payload := requestPayload{
		Model: m.config.Model,
		Input: make([]inputItem, 0, len(input)),
		Tools: make([]toolSpec, 0, len(m.boundTools)),
		Store: m.store,
	}
	// use_previous_response_id truncates the input after the last AI message
	// carrying a resp_-prefixed response_metadata id and references it
	// instead (base.py:2119-2127, _get_last_messages).
	if m.usePreviousResponseID {
		for i := len(input) - 1; i >= 0; i-- {
			if input[i].Role != messages.RoleAI {
				continue
			}
			if id, _ := input[i].ResponseMetadata["id"].(string); strings.HasPrefix(id, "resp_") {
				payload.PreviousResponseID = id
				input = input[i+1:]
				break
			}
		}
	}
	if m.config.Temperature != nil {
		payload.Temperature = m.config.Temperature
	}
	if m.config.MaxTokens != nil {
		payload.MaxOutputTokens = m.config.MaxTokens
	}
	// top_p is forwarded to the Responses API (chat_models/base.py:1343); so
	// are the CC-only sampling knobs when set (base.py:4860-4973 pops only
	// stop). gpt-5* models drop temperature unless they are gpt-5-chat or
	// reasoning.effort is "none" (base.py:4873-4882).
	if m.topP != nil {
		payload.TopP = m.topP
	}
	payload.Seed = m.seed
	payload.PresencePenalty = m.presencePenalty
	payload.FrequencyPenalty = m.frequencyPenalty
	payload.LogitBias = m.logitBias
	payload.N = m.n
	payload.Logprobs = m.logprobs
	payload.TopLogprobs = m.topLogprobs
	if payload.Temperature != nil &&
		strings.HasPrefix(payload.Model, "gpt-5") &&
		!strings.Contains(payload.Model, "chat") &&
		m.reasoningEffort != "none" {
		payload.Temperature = nil
	}
	if m.reasoningEffort != "" {
		payload.Reasoning = &reasoningConfig{Effort: m.reasoningEffort}
	}
	if m.structuredOutput != nil {
		// Strict serialization is always explicit here (a *bool, false
		// included). The legacy WithStructuredOutput(bool) channel keeps its
		// historical shape — Strict: ptr(bool) — and the tri-state
		// WithStructuredOutputStrict channel resolves the same way (nil hint
		// → NewJSONSchemaStrict already collapsed it to Strict=false):
		// Explicit wins when set, else an explicit false — Python's
		// json_schema None → False (base.py:4604-4611). The two rules are
		// written separately to keep the contract readable.
		strict := ptr(m.structuredOutput.Strict)
		if m.structuredOutput.StrictFromConfigurer {
			strict = ptr(false)
			if m.structuredOutput.StrictExplicit != nil {
				strict = m.structuredOutput.StrictExplicit
			}
		}
		payload.Text = &textConfig{
			Format: responseFormat{
				Type:   "json_schema",
				Name:   m.structuredOutput.Name,
				Schema: m.structuredOutput.Schema,
				Strict: strict,
			},
			Verbosity: m.verbosity,
		}
	} else if m.responseFormat != nil {
		payload.Text = &textConfig{Format: toResponseFormat(m.responseFormat), Verbosity: m.verbosity}
	} else if m.verbosity != "" {
		payload.Text = &textConfig{Verbosity: m.verbosity}
	}
	if m.toolChoice != nil {
		payload.ToolChoice = responsesToolChoice(m.toolChoice.value)
	}
	if m.parallelToolCalls != nil {
		payload.ParallelToolCalls = m.parallelToolCalls
	}
	if key, ok := m.PromptCacheKey(); ok {
		payload.PromptCacheKey = key
	}

	for _, message := range input {
		switch message.Role {
		case messages.RoleSystem:
			// Python sends system/developer messages as regular input
			// message items and never sets instructions (base.py:5321-5362,
			// 5358-5361).
			item := inputItem{Type: "message", Role: "system"}
			if len(message.ContentBlocks) > 0 {
				parts, err := responsesContentParts(message.ContentBlocks)
				if err != nil {
					return requestPayload{}, err
				}
				item.Content = parts
			} else {
				item.Content = message.Content
			}
			payload.Input = append(payload.Input, item)
		case messages.RoleHuman:
			// Structured content blocks (text/image/audio) become Responses
			// input content parts; plain text stays a bare string so payloads
			// do not grow a parts array for text-only conversations.
			if len(message.ContentBlocks) > 0 {
				parts, err := responsesContentParts(message.ContentBlocks)
				if err != nil {
					return requestPayload{}, err
				}
				payload.Input = append(payload.Input, inputItem{
					Type:    "message",
					Role:    "user",
					Content: parts,
				})
				continue
			}
			payload.Input = append(payload.Input, inputItem{
				Type:    "message",
				Role:    "user",
				Content: message.Content,
			})
		case messages.RoleAI:
			// Collect non-empty refusal blocks (_compat.py:451-455: empty-text refusals are not sent).
			var refusalParts []any
			var refusalID, refusalPhase string
			for _, block := range message.ContentBlocks {
				if rb, ok := block.(messages.RefusalBlock); ok && rb.Refusal != "" {
					refusalParts = append(refusalParts, map[string]any{"type": "refusal", "refusal": rb.Refusal})
					if refusalID == "" {
						refusalID = rb.ID
					}
					if refusalPhase == "" {
						refusalPhase, _ = rb.Extras["phase"].(string)
					}
				}
			}
			if len(refusalParts) > 0 {
				// Refusal replay mirrors upstream _construct_responses_api_input:
				// the part carries only type+refusal; id/phase are lifted to the
				// item level.
				parts := make([]any, 0, 1+len(refusalParts))
				if message.Content != "" {
					parts = append(parts, map[string]any{"type": "output_text", "text": message.Content})
				}
				parts = append(parts, refusalParts...)
				item := inputItem{Type: "message", Role: "assistant", Content: parts}
				if refusalID != "" {
					item.ID = refusalID
				}
				if refusalPhase != "" {
					item.Phase = refusalPhase
				}
				payload.Input = append(payload.Input, item)
			} else if message.Content != "" {
				// A blocks-only AI message (e.g. a bare custom_tool_call) emits no
				// empty assistant text item, mirroring Python's block
				// pass-through; a plain-text one becomes a typed message item
				// carrying an output_text part with empty annotations
				// (base.py:5305-5318). A provider-issued id rides on the item;
				// lc_-prefixed auto ids never forward — the API rejects them
				// (base.py:5241-5249).
				item := inputItem{
					Type: "message",
					Role: "assistant",
					Content: []any{map[string]any{
						"type":        "output_text",
						"text":        message.Content,
						"annotations": []any{},
					}},
				}
				// store=false never forwards provider ids (base.py:5241-5249:
				// `store is not False` gates the id).
				if message.ID != "" && !strings.HasPrefix(message.ID, messages.AutoIDPrefix) &&
					(m.store == nil || *m.store) {
					item.ID = message.ID
				}
				payload.Input = append(payload.Input, item)
			}
			// Replay provider-native blocks (base.py:5250-5267): with the
			// store default the block forwards as-is; with store=false only
			// reasoning blocks carrying encrypted_content replay (stateless
			// requests reference no server state).
			storeOn := m.store == nil || *m.store
			for _, block := range message.ContentBlocks {
				if ns, ok := block.(messages.NonStandardContentBlock); ok {
					switch ns.Type {
					case "reasoning":
						if storeOn || stringFrom(ns.Value, "encrypted_content") != "" {
							m := maps.Clone(ns.Value)
							if m == nil {
								m = map[string]any{"type": "reasoning"}
							} else {
								m["type"] = "reasoning"
							}
							delete(m, "index")
							payload.Input = append(payload.Input, inputItem{
								Type: "reasoning",
								ID:   stringFrom(ns.Value, "id"),
								Raw:  m,
							})
						}
					case "web_search_call", "file_search_call", "computer_call",
						"code_interpreter_call", "mcp_call", "mcp_list_tools",
						"mcp_approval_request", "tool_search_call", "tool_search_output",
						"apply_patch_call", "apply_patch_call_output", "compaction":
						if storeOn {
							payload.Input = append(payload.Input, inputItem{
								Type: ns.Type,
								ID:   stringFrom(ns.Value, "id"),
							})
						}
					case "reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output":
						// Persistent-reasoning timing items (langchain PR
						// #42490, the beta "persistent reasoning" feature)
						// replay WHOLE — payload fields (deadline,
						// current_time, output, reason) ride along like
						// Python's _pop_index_and_sub_index pass-through —
						// and WITHOUT the store gate: Python's shared
						// pass-through branch has no store condition
						// (base.py:5352-5372), pinned by
						// test_persistent_reasoning_items_replayed_with_store_false
						// (stateless continuation re-sends the items so the
						// API can keep timing the task without server state).
						m := maps.Clone(ns.Value)
						if m == nil {
							m = map[string]any{"type": ns.Type}
						} else {
							m["type"] = ns.Type
						}
						delete(m, "index")
						delete(m, "sub_index")
						payload.Input = append(payload.Input, inputItem{
							Type: ns.Type,
							ID:   stringFrom(ns.Value, "id"),
							Raw:  m,
						})
					}
				}
			}
			// Replay custom_tool_call blocks as Responses input items
			// (chat_models/base.py:4661-4677).
			replayedCallIDs := map[string]bool{}
			for _, block := range message.ContentBlocks {
				if ns, ok := block.(messages.NonStandardContentBlock); ok && ns.Type == "custom_tool_call" {
					callID := stringFrom(ns.Value, "call_id")
					replayedCallIDs[callID] = true
					item := inputItem{
						Type:   "custom_tool_call",
						CallID: callID,
						Name:   stringFrom(ns.Value, "name"),
						Input:  stringFrom(ns.Value, "input"),
					}
					if m.store == nil || *m.store {
						item.ID = stringFrom(ns.Value, "id")
					}
					payload.Input = append(payload.Input, item)
				}
			}
			// Replay the message's tool calls as function_call items, skipping
			// any call already carried by a content block
			// (base.py:5310-5324): without this, follow-up turns send no
			// record of the assistant's calls and the API cannot answer them.
			for _, call := range message.ToolCalls {
				if replayedCallIDs[call.ID] {
					continue
				}
				args, err := json.Marshal(call.Args)
				if err != nil {
					return requestPayload{}, fmt.Errorf("marshal tool call arguments for %q: %w", call.Name, err)
				}
				payload.Input = append(payload.Input, inputItem{
					Type:      "function_call",
					CallID:    call.ID,
					Name:      call.Name,
					Arguments: string(args),
				})
			}
		case messages.RoleTool:
			// A custom_tool_call_output block replaces the plain tool message
			// (chat_models/base.py:4505-4523, 4597-4601).
			replayed := false
			for _, block := range message.ContentBlocks {
				if ns, ok := block.(messages.NonStandardContentBlock); ok && ns.Type == "custom_tool_call_output" {
					payload.Input = append(payload.Input, inputItem{
						Type:   "custom_tool_call_output",
						CallID: message.ToolCallID,
						Output: stringFrom(ns.Value, "output"),
					})
					replayed = true
				}
			}
			if !replayed {
				// Python emits {"type":"function_call_output","output","call_id"}
				// (base.py:5189-5197) — a role:"tool" item is not a valid
				// Responses input shape and broke multi-turn tool
				// conversations against the real API.
				payload.Input = append(payload.Input, inputItem{
					Type:   "function_call_output",
					CallID: message.ToolCallID,
					Output: message.Content,
				})
			}
		}
	}
	for _, tool := range m.boundTools {
		if builtin, ok := tool.(BuiltinTool); ok {
			spec, err := builtin.builtinResponsesSpec()
			if err != nil {
				return requestPayload{}, err
			}
			payload.Tools = append(payload.Tools, spec)
			continue
		}
		if custom, ok := tool.(CustomTool); ok {
			spec := toolSpec{Type: "custom", Name: custom.name, Description: custom.description}
			if len(custom.format) > 0 {
				spec.Format = custom.format
			}
			payload.Tools = append(payload.Tools, spec)
			continue
		}
		payload.Tools = append(payload.Tools, toolSpec{
			Type:        "function",
			Name:        tool.Name(),
			Description: tool.Description(),
			Parameters:  tool.ArgsSchema(),
			// The bind_tools strict tri-state (BindToolsWithOptions): a
			// non-nil hint serializes explicitly (function_calling.py:480-
			// 488); nil leaves the spec's strict unset so the #42311 default
			// below applies (Python's _LEAVE_STRICT_UNSET_KWARG leaves the
			// Responses tool to the API's implicit strict mode instead —
			// Go's pinned default differs by design).
			Strict: m.toolStrict,
			// Passthrough extras (defer_loading, async) ride the spec; the
			// responses flattening puts them next to the function fields
			// (base.py:4892-4894).
			Raw: passthroughExtras(tool),
		})
	}
	// Responses function tools default to strict:false (#42311): OpenAI's
	// Responses API treats a tool sent without `strict` as strict, and strict
	// mode makes every parameter required — a model then invents values for
	// optional parameters instead of leaving them out. An explicitly set
	// strict (typed or passed through a dict tool's Raw) is preserved
	// verbatim; built-in tools (web_search, ...) and custom tools are not
	// function tools and stay untouched. The Chat Completions request
	// builder is unchanged: that API keeps OpenAI's implicit tool default.
	// Go's structured output rides Responses text.format.json_schema (not a
	// function tool), so Python's _leave_strict_unset dance for
	// with_structured_output(method="function_calling") has no analog here.
	for i := range payload.Tools {
		payload.Tools[i] = defaultResponsesStrictOff(payload.Tools[i])
	}
	if len(payload.Tools) == 0 {
		payload.Tools = nil
	}
	return payload, nil
}

type requestPayload struct {
	Model             string           `json:"model"`
	Input             []inputItem      `json:"input"`
	Temperature       *float64         `json:"temperature,omitempty"`
	MaxOutputTokens   *int             `json:"max_output_tokens,omitempty"`
	TopP              *float64         `json:"top_p,omitempty"`
	Tools             []toolSpec       `json:"tools,omitempty"`
	ToolChoice        any              `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool            `json:"parallel_tool_calls,omitempty"`
	Text              *textConfig      `json:"text,omitempty"`
	Stream            bool             `json:"stream,omitzero"`
	Reasoning         *reasoningConfig `json:"reasoning,omitempty"`
	// The CC-only sampling knobs still forward on the Responses path when set
	// (base.py:4860-4973 never pops them); stop alone is dropped
	// (base.py:4869-4871).
	Seed             *int        `json:"seed,omitempty"`
	PresencePenalty  *float64    `json:"presence_penalty,omitempty"`
	FrequencyPenalty *float64    `json:"frequency_penalty,omitempty"`
	LogitBias        map[int]int `json:"logit_bias,omitempty"`
	N                *int        `json:"n,omitempty"`
	Logprobs         *bool       `json:"logprobs,omitempty"`
	TopLogprobs      *int        `json:"top_logprobs,omitempty"`
	// Store/PreviousResponseID mirror the Responses API state controls
	// (base.py:1632-1643, 2119-2127).
	Store              *bool  `json:"store,omitempty"`
	PreviousResponseID string `json:"previous_response_id,omitempty"`
	// PromptCacheKey is the shared cache-routing key (base.py:3842-3885,
	// #42415): a top-level field on both APIs, set via WithPromptCacheKey or
	// injected per-request by the OpenAIPromptCachingMiddleware through
	// bind model settings.
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
}

// reasoningConfig carries the Responses API reasoning controls. Effort maps
// from WithReasoningEffort (base.py emits {"reasoning": {"effort": ...}} on
// the Responses path, unlike the Chat Completions reasoning_effort scalar).
type reasoningConfig struct {
	Effort string `json:"effort,omitempty"`
}

type inputItem struct {
	// Content is a bare string for plain messages or a []any of structured
	// input content parts (input_text/input_image/input_audio) for
	// multimodal human messages.
	Role      string `json:"role,omitempty"`
	Content   any    `json:"content,omitempty"`
	Type      string `json:"type,omitempty"`
	ID        string `json:"id,omitempty"`
	Phase     string `json:"phase,omitempty"`
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Input     string `json:"input,omitempty"`
	Output    string `json:"output,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	// Raw carries a provider-native item dump (reasoning replay); MarshalJSON
	// folds it into the wire object.
	Raw map[string]any `json:"-"`
}

// MarshalJSON encodes the typed fields and folds Raw's provider keys in.
func (i inputItem) MarshalJSON() ([]byte, error) {
	type alias inputItem
	encoded, err := json.Marshal(alias(i))
	if err != nil {
		return nil, err
	}
	if len(i.Raw) == 0 {
		return encoded, nil
	}
	var base map[string]any
	if err := json.Unmarshal(encoded, &base); err != nil {
		return nil, err
	}
	maps.Copy(base, i.Raw)
	return json.Marshal(base)
}

// defaultResponsesStrictOff sends a Responses function tool with
// `strict: false` unless it sets `strict` itself, mirroring Python's
// _default_strict_off (chat_models/base.py, #42311). The Responses API
// converts a function tool sent without `strict` to strict mode, which makes
// every parameter required: the model then fills in optional parameters it
// would have left out, inventing a value (often "") for one with no default.
// Both serialized shapes pass through here — the flattened dict shape
// ({"type":"function","function":{...}}, carried as Type "function" with the
// flattened fields in Raw) and the Responses-native shape
// ({"type":"function","name":...}) — and an explicit strict (typed pointer or
// a non-null "strict" in Raw) is preserved verbatim. A null "strict" counts
// as unset, matching Python's `tool.get("strict") is not None` check; the
// null is dropped from Raw (which may be shared with the bound tool spec, so
// it is replaced, not mutated) so the typed default survives MarshalJSON's
// Raw fold.
func defaultResponsesStrictOff(spec toolSpec) toolSpec {
	if spec.Type != "function" {
		return spec
	}
	if spec.Strict != nil {
		return spec
	}
	if v, ok := spec.Raw["strict"]; ok {
		if v != nil {
			return spec
		}
		raw := make(map[string]any, len(spec.Raw))
		for key, value := range spec.Raw {
			if key != "strict" {
				raw[key] = value
			}
		}
		spec.Raw = raw
	}
	spec.Strict = ptr(false)
	return spec
}

type toolSpec struct {
	Type        string         `json:"type"`
	Name        string         `json:"name,omitempty"`
	Description string         `json:"description,omitempty"`
	Parameters  schema.Schema  `json:"parameters,omitempty"`
	Format      map[string]any `json:"format,omitempty"`
	// Strict carries an explicit strict setting. On the Responses path an
	// unset function tool defaults to strict:false (#42311, see
	// defaultResponsesStrictOff); on the Chat Completions path it is emitted
	// only when a bound response_format forces it (base.py:2653-2658:
	// binding response_format on Chat Completions sets strict=True on every
	// tool).
	Strict *bool `json:"strict,omitempty"`
	// Raw carries a provider-native builtin tool spec (BuiltinTool) or the
	// passthrough extras filtered from a tool's extras map; MarshalJSON
	// folds it into the wire object.
	Raw map[string]any `json:"-"`
}

// MarshalJSON encodes the typed fields and folds Raw's keys in: a builtin
// spec replaces the typed shape while its "type" value stays, and function
// tool extras (defer_loading, async) land next to the typed fields —
// mirroring Python's dict merges in bind_tools (base.py:2662-2670) and the
// Responses payload construction (base.py:4887-4915).
func (s toolSpec) MarshalJSON() ([]byte, error) {
	type alias toolSpec
	encoded, err := json.Marshal(alias(s))
	if err != nil {
		return nil, err
	}
	if len(s.Raw) == 0 {
		return encoded, nil
	}
	var base map[string]any
	if err := json.Unmarshal(encoded, &base); err != nil {
		return nil, err
	}
	maps.Copy(base, s.Raw)
	return json.Marshal(base)
}

type textConfig struct {
	Format responseFormat `json:"format"`
	// Verbosity mirrors Python's verbosity constructor field, which lands on
	// text.verbosity on the Responses path (base.py:4966-4971).
	Verbosity string `json:"verbosity,omitempty"`
}

type responseFormat struct {
	Type   string        `json:"type"`
	Name   string        `json:"name,omitempty"`
	Schema schema.Schema `json:"schema,omitempty"`
	// Strict is a pointer so an explicit strict:false serializes — Python
	// defaults response_format strict to False and sends it (base.py:4539-
	// 4543, test__convert_to_openai_response_format).
	Strict *bool `json:"strict,omitzero"`
}

// payloadSource identifies the wire API a responsePayload came from.
type payloadSource string

const (
	payloadSourceResponses       payloadSource = "responses"
	payloadSourceChatCompletions payloadSource = "chat_completions"
)

type responsePayload struct {
	ID     string       `json:"id"`
	Model  string       `json:"model"`
	Output []outputItem `json:"output"`
	Usage  usagePayload `json:"usage"`
	// ServiceTier rides the response and drives the tier-prefixed usage
	// detail keys (base.py:4779-4802).
	ServiceTier string `json:"service_tier,omitempty"`
	// Status and IncompleteDetails come from Responses API payloads
	// ("completed", "incomplete", "failed"; incomplete_details.reason).
	Status            string         `json:"status,omitempty"`
	IncompleteDetails map[string]any `json:"incomplete_details,omitempty"`
	// FinishReason carries a Chat Completions finish_reason through the
	// normalization in toResponsesPayload; Responses payloads never set it.
	FinishReason string `json:"-"`
	// Source marks which API produced the payload so toMessage can apply the
	// per-API response_metadata key sets (CC llm_output, base.py:2231-2240;
	// Responses allow-list, base.py:5409-5421).
	Source payloadSource `json:"-"`
	// SystemFingerprint/RawUsage/ChoiceLogprobs carry the CC-only llm_output
	// keys through the shared toMessage path.
	SystemFingerprint string         `json:"-"`
	RawUsage          map[string]any `json:"-"`
	ChoiceLogprobs    any            `json:"-"`
	// ReasoningKwargs carries the provider-specific reasoning
	// additional_kwargs (deepseek-style reasoning_content) through the shared
	// toMessage path; set only by the WithReasoningContentKwargs opt-in
	// (langchain_deepseek.ChatDeepSeek._create_chat_result,
	// chat_models.py:435-448).
	ReasoningKwargs map[string]any `json:"-"`

	// Error carries a response.failed event's error object
	// ({"code", "message"}), classified like an in-band error event
	// (#41952).
	Error *streamError `json:"error,omitempty"`
}

type outputItem struct {
	ID        string          `json:"id"`
	Type      string          `json:"type"`
	Role      string          `json:"role"`
	Phase     string          `json:"phase,omitempty"`
	Content   []contentOutput `json:"content"`
	CallID    string          `json:"call_id"`
	Name      string          `json:"name"`
	Arguments string          `json:"arguments"`
	Input     string          `json:"input"`
	Raw       map[string]any  `json:"-"`
}

// deleteEncryptedContent drops the encrypted_content key from the item's raw
// map: Python pops it on the added event because it is only complete on the
// done event, and blocks sharing an index merge by concatenation
// (base.py:6006-6011).
func (o outputItem) deleteEncryptedContent() {
	delete(o.Raw, "encrypted_content")
}

func (o *outputItem) UnmarshalJSON(data []byte) error {
	type alias outputItem
	var decoded alias
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*o = outputItem(decoded)
	o.Raw = raw
	return nil
}

type contentOutput struct {
	Type string `json:"type"`
	Text string `json:"text"`
	// Refusal is the text of a Responses API refusal content part; the part
	// carries no id (id/phase live at the message-item level).
	Refusal string `json:"refusal,omitempty"`
	// Parsed carries the structured-output object the client.responses.parse
	// endpoint attaches to an output_text part (Python reads it via
	// `hasattr(content, "parsed")`, base.py:5558-5559; the plain endpoint
	// never sends it). Decoded as any so objects arrive as map[string]any
	// for AdditionalKwargs["parsed"] (base.py:2302-2303 is the Chat
	// Completions twin).
	Parsed any `json:"parsed,omitempty"`
}

type usagePayload struct {
	InputTokens         int                  `json:"input_tokens"`
	OutputTokens        int                  `json:"output_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
	InputTokensDetails  *inputTokensDetails  `json:"input_tokens_details,omitempty"`
	OutputTokensDetails *outputTokensDetails `json:"output_tokens_details,omitempty"`
}

type inputTokensDetails struct {
	CachedTokens     int `json:"cached_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
	AudioTokens      int `json:"audio_tokens"`
}

type outputTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
	AudioTokens     int `json:"audio_tokens"`
}

func (r responsePayload) toMessage() messages.Message {
	var parts []string
	var toolCalls []messages.ToolCall
	var invalidToolCalls []messages.InvalidToolCall
	var contentBlocks []messages.ContentBlock
	var refusalText string
	var refusalSeen bool
	var parsed any
	for i, output := range r.Output {
		switch output.Type {
		case "message":
			if output.Role != "assistant" {
				continue
			}
			for _, content := range output.Content {
				if content.Type == "output_text" && content.Text != "" {
					parts = append(parts, content.Text)
				}
				// Structured-output parsed object: collected into
				// additional_kwargs so the validating parser can skip text
				// parsing (base.py:5558-5559 collects, base.py:4629-4643
				// reads). Only the first part wins, like Python's single
				// assignment.
				if content.Parsed != nil && parsed == nil {
					parsed = content.Parsed
				}
				if content.Type == "refusal" {
					// Presence of a refusal block drives the finish
					// flag regardless of its text (base.py:5450-5453).
					refusalSeen = true
					// The id hangs on the message item (base.py:5269-5277 reads output.id),
					// as does phase (base.py:5250); the content part itself carries no id.
					rb := messages.RefusalBlock{Refusal: content.Refusal, ID: output.ID}
					if output.Phase != "" {
						rb.Extras = map[string]any{"phase": output.Phase}
					}
					contentBlocks = append(contentBlocks, rb)
					refusalText = content.Refusal
				}
			}
		case "function_call":
			toolCall := messages.ToolCall{
				ID:   output.CallID,
				Name: output.Name,
			}
			if output.Arguments != "" {
				var args map[string]any
				if err := json.Unmarshal([]byte(output.Arguments), &args); err != nil {
					// Python retains the raw args text and the parse error
					// (make_invalid_tool_call, base.py:5490-5498).
					invalidToolCalls = append(invalidToolCalls, messages.InvalidToolCall{
						ID: toolCall.ID, Name: toolCall.Name, Args: output.Arguments,
						Err: "Failed to parse tool call arguments as JSON",
					})
					continue
				}
				toolCall.Args = args
			}
			toolCalls = append(toolCalls, toolCall)
		case "custom_tool_call":
			// chat_models/base.py:4883-4891: keep the raw item as a content
			// block and append a tool call with args {"__arg1": input}.
			contentBlocks = append(contentBlocks, messages.NonStandardContentBlock{
				Type:  "custom_tool_call",
				Value: output.Raw,
			})
			toolCalls = append(toolCalls, messages.ToolCall{
				ID:   output.CallID,
				Name: output.Name,
				Args: map[string]any{"__arg1": output.Input},
			})
		default:
			// Python appends every other output item's model_dump to the
			// message content (base.py:5508-5524): reasoning items with
			// encrypted_content/summary and every builtin-tool output
			// (web_search_call, file_search_call, apply_patch_call, mcp_*, …)
			// ride along whole instead of being dropped.
			m := maps.Clone(output.Raw)
			if m == nil {
				m = map[string]any{"type": output.Type}
			}
			m["index"] = i
			contentBlocks = append(contentBlocks, messages.ParseContentBlock(m))
		}
	}
	message := messages.AI(strings.Join(parts, ""))
	message.ID = r.ID
	message.ToolCalls = toolCalls
	message.InvalidToolCalls = invalidToolCalls
	message.ContentBlocks = contentBlocks
	if parsed != nil {
		if message.AdditionalKwargs == nil {
			message.AdditionalKwargs = map[string]any{}
		}
		message.AdditionalKwargs["parsed"] = parsed
	}
	if refusalText != "" {
		if message.AdditionalKwargs == nil {
			message.AdditionalKwargs = map[string]any{}
		}
		message.AdditionalKwargs["refusal"] = refusalText
	}
	// Provider-opted reasoning kwargs (WithReasoningContentKwargs) land on the
	// final message next to any refusal kwargs, mirroring ChatDeepSeek's
	// _create_chat_result (chat_models.py:435-448).
	if len(r.ReasoningKwargs) > 0 {
		if message.AdditionalKwargs == nil {
			message.AdditionalKwargs = map[string]any{}
		}
		maps.Copy(message.AdditionalKwargs, r.ReasoningKwargs)
	}
	// response_metadata mirrors each API's Python key set: Responses builds
	// from the allow-list at base.py:5409-5421 (model, not "model_name" as a
	// separate name key); Chat Completions builds the llm_output dict at
	// base.py:2231-2240 (model_name, token_usage, system_fingerprint, id,
	// service_tier) plus the choice's logprobs from generation_info
	// (base.py:2217-2218) — never a "model" key.
	if r.Source == payloadSourceChatCompletions {
		message.ResponseMetadata = map[string]any{
			"model_provider":     "openai",
			"model_name":         r.Model,
			"system_fingerprint": r.SystemFingerprint,
		}
		if r.RawUsage != nil {
			message.ResponseMetadata["token_usage"] = r.RawUsage
		}
		if r.ID != "" {
			message.ResponseMetadata["id"] = r.ID
		}
		if r.ServiceTier != "" {
			message.ResponseMetadata["service_tier"] = r.ServiceTier
		}
		if r.ChoiceLogprobs != nil {
			message.ResponseMetadata["logprobs"] = r.ChoiceLogprobs
		}
		// Python CC messages carry a run-derived (auto) id; the response id
		// stays in metadata only (base.py:2237-2238) — restore the auto id
		// the constructor minted.
		message.ID = messages.NewAutoID()
	} else {
		message.ResponseMetadata = map[string]any{
			"model":          r.Model,
			"model_provider": "openai",
			"model_name":     r.Model,
		}
		if r.ID != "" {
			message.ResponseMetadata["id"] = r.ID
		}
		if r.ServiceTier != "" {
			message.ResponseMetadata["service_tier"] = r.ServiceTier
		}
	}
	// Shared finish fields (#41926): Responses payloads map their status,
	// normalized Chat Completions payloads their finish_reason.
	hasToolCalls := len(toolCalls) > 0 || len(invalidToolCalls) > 0
	if r.Status != "" {
		message.ResponseMetadata["status"] = r.Status
		if r.IncompleteDetails != nil {
			message.ResponseMetadata["incomplete_details"] = r.IncompleteDetails
		}
		for key, value := range responsesFinishReasonFields(r.Status, r.IncompleteDetails, hasToolCalls, refusalSeen) {
			message.ResponseMetadata[key] = value
		}
	} else if r.FinishReason != "" {
		message.ResponseMetadata["finish_reason"] = r.FinishReason
		for key, value := range chatFinishReasonFields(r.FinishReason, hasToolCalls, refusalSeen) {
			message.ResponseMetadata[key] = value
		}
	}
	message.UsageMetadata = r.Usage.toUsageMetadata(r.ServiceTier)
	return message
}

// toUsageMetadata converts a Responses-shaped usage payload into the core
// UsageMetadata, mirroring Python's _create_usage_metadata_responses
// (base.py:4770-4813): cached-input and reasoning-output details ride along,
// and a priority/flex service_tier renames the detail keys with the tier
// prefix plus a tier remainder count (tier-priced tokens are counted
// separately). The Responses mapping never reads audio tokens.
func (u usagePayload) toUsageMetadata(serviceTier string) messages.UsageMetadata {
	total := u.TotalTokens
	if total == 0 {
		// Gateways omit the total; core's convention (and base.py:4611)
		// completes it from input + output.
		total = u.InputTokens + u.OutputTokens
	}
	md := messages.UsageMetadata{
		InputTokens:  u.InputTokens,
		OutputTokens: u.OutputTokens,
		TotalTokens:  total,
	}
	prefix, tiered := serviceTierPrefix(serviceTier)
	if details := u.InputTokensDetails; details != nil {
		md.InputTokenDetails = &messages.InputTokenDetails{
			CacheRead:     details.CachedTokens,
			CacheCreation: details.CacheWriteTokens,
		}
		if tiered {
			// Tier-priced tokens get their own counts; the shared keys move
			// under the tier prefix (base.py:4787-4802).
			md.InputTokenDetails.CacheRead = 0
			md.InputTokenDetails.CacheCreation = 0
			md.InputTokenDetails.Extras = map[string]any{
				prefix + "cache_read":     details.CachedTokens,
				prefix + "cache_creation": details.CacheWriteTokens,
				serviceTier:               u.InputTokens - details.CachedTokens,
			}
		}
	}
	if details := u.OutputTokensDetails; details != nil {
		md.OutputTokenDetails = &messages.OutputTokenDetails{
			Reasoning: details.ReasoningTokens,
		}
		if tiered {
			md.OutputTokenDetails.Reasoning = 0
			md.OutputTokenDetails.Extras = map[string]any{
				prefix + "reasoning": details.ReasoningTokens,
				serviceTier:          u.OutputTokens - details.ReasoningTokens,
			}
		}
	}
	return md
}

// serviceTierPrefix mirrors Python's tier gating (base.py:4729-4731): only
// priority/flex tiers rename the usage detail keys.
func serviceTierPrefix(serviceTier string) (prefix string, tiered bool) {
	if serviceTier != "priority" && serviceTier != "flex" {
		return "", false
	}
	return serviceTier + "_", true
}

func emit(
	ctx context.Context,
	cfg runnables.Config,
	kind callbacks.EventKind,
	input any,
	output any,
	err error,
) error {
	return providerutil.Emit(ctx, cfg, kind, input, output, err)
}

// stringFrom extracts m[key] as a string ("" when absent or not a string).
func stringFrom(m map[string]any, key string) string {
	s, _ := m[key].(string)
	return s
}

func cloneMetadata(metadata map[string]any) map[string]any {
	return providerutil.CloneMetadata(metadata)
}

// ptr returns a pointer to v.
func ptr[T any](v T) *T { return &v }
