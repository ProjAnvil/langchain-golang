package anthropic

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/caches"
	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/modelprofiles"
	"github.com/projanvil/langchain-golang/partners/internal/providerutil"
)

const defaultBaseURL = "https://api.anthropic.com/v1"

// ChatModel adapts LangChain chat calls to Anthropic's Messages API.
type ChatModel struct {
	config            modelconfig.Config
	boundTools        []tools.Tool
	toolStrict        *bool
	thinking          map[string]any
	reasoningEffort   string
	toolChoice        map[string]any
	parallelToolCalls *bool
	contextManagement map[string]any
	inferenceGeo      string
	userProfileID     string
	outputConfig      map[string]any
	// structuredErr carries a structured-output schema WithStructuredOutput
	// could not transform: a Go copy method cannot fail, so the error rides
	// the model and surfaces at request-build time (Python's transform_schema
	// raises at with_structured_output time instead).
	structuredErr error
	// admonitionWarned records that bindStructuredModel already warned the
	// thinking admonition on this derivation chain, keeping the Go per-call
	// resolution at ONE warning per call like Python's with_structured_output
	// (chat_models.py:3022-3030 warns once at configuration time; the Go
	// streaming face binds twice — FunctionCallingBinder.BindStructuredTool
	// then StreamStructured's re-bind — and without the flag would warn
	// twice within a single call).
	admonitionWarned bool
}

// Compile-time guard: ChatModel (value receiver) satisfies
// language.StructuredCaller so the agent's ProviderStrategy native path
// (agents.invokeModel → language.InvokeStructured) can use it.
var _ language.StructuredCaller = ChatModel{}

// Compile-time guard: ChatModel satisfies the optional language.ToolBinder
// capability so agent code can thread bind_tools tool_choice
// (agents.bindModelTools → BindToolsWithOptions).
var _ language.ToolBinder = ChatModel{}

// Compile-time guard: ChatModel satisfies the optional
// language.FinishSignalChecker capability so core's StreamEvents projection
// consults the same require_finish_signal resolution the adapter applies at
// its own stream end (#42365).
var _ language.FinishSignalChecker = ChatModel{}

// anthropicAPIURL is Anthropic's own API origin (Python's _ANTHROPIC_API_URL,
// chat_models.py:127). The Go defaultBaseURL adds the SDK's /v1 suffix, so
// both spellings count as own-API.
const anthropicAPIURL = "https://api.anthropic.com"

// usesAnthropicAPI reports whether requests go to Anthropic's own API,
// directly or through a gateway proxy (Python's _uses_anthropic_api,
// chat_models.py:1831-1842, #42365): no custom HTTP client stands in for
// Python's client/async_client check (Python's subclass-override check has no
// Go counterpart — the adapter has no client-owning subclass hooks), and the
// base URL is unset-or-default, accepting both the bare API origin and the
// Go default's /v1 suffix. Python's LangSmith-gateway clause has no Go
// counterpart (the port has no gateway concept).
func (m ChatModel) usesAnthropicAPI() bool {
	if m.config.HTTPClient != nil {
		return false
	}
	url := strings.TrimRight(m.config.BaseURL, "/")
	if url == "" {
		url = strings.TrimRight(defaultBaseURL, "/")
	}
	return url == anthropicAPIURL || url == strings.TrimRight(defaultBaseURL, "/")
}

// RequiresFinishSignal resolves the finish-signal requirement for this model
// (Python ChatAnthropic._requires_finish_signal, chat_models.py:1821-1830,
// #42365): an explicit require_finish_signal wins; the default is on only for
// Anthropic's own API — the Claude API always ends a complete stream with a
// message_delta event that carries a stop_reason (pause_turn counts as
// suspended). Servers behind a custom base URL or HTTP client may not.
// Implements language.FinishSignalChecker so core's StreamEvents projection
// consults the same resolution.
func (m ChatModel) RequiresFinishSignal() bool {
	if enabled, ok := m.config.Extra[requireFinishSignalKey].(bool); ok {
		return enabled
	}
	return m.usesAnthropicAPI()
}

// NewChatModel creates an Anthropic chat model adapter.
func NewChatModel(opts ...modelconfig.Option) ChatModel {
	cfg := modelconfig.New(opts...)
	if cfg.BaseURL == "" {
		cfg.BaseURL = defaultBaseURL
	}
	if cfg.Model == "" {
		cfg.Model = "claude-sonnet-4-5"
	}
	if cfg.Timeout == 0 {
		cfg.Timeout = 60 * time.Second
	}
	return ChatModel{config: cfg}
}

// Invoke calls the Anthropic Messages API.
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

	response, err := m.createMessage(ctx, input)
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

// Stream calls the Anthropic Messages API with stream enabled.
func (m ChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	if err := emit(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return nil, err
	}
	// Rate limiter acquire before the stream request is opened (Python
	// stream(), chat_models.py:918-919: acquire blocking right after
	// on_chat_model_start, before the first event is pumped). Streaming
	// skips the global cache entirely: the Python stream path drives
	// self._stream directly, without the consult-before/update-after of
	// _generate_with_cache — the caching abstraction does not support
	// streaming (the xfailed test_global_cache_stream, test_cache.py:256-272).
	if err := m.acquireRateLimit(ctx); err != nil {
		_ = emit(ctx, cfg, callbacks.EventChatModelError, input, nil, err)
		return nil, err
	}
	stream, err := m.createMessageStream(ctx, input, cfg)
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

// BindTools returns a copy of the model with Anthropic tools bound.
// It is equivalent to BindToolsWithOptions(tools, language.BindToolsOptions{}).
func (m ChatModel) BindTools(boundTools []tools.Tool) (language.ChatModel, error) {
	return m.BindToolsWithOptions(boundTools, language.BindToolsOptions{})
}

// BindToolsWithOptions implements language.ToolBinder, mapping the core
// ToolChoice modes onto the Messages API tool_choice shape: "auto"→
// {"type":"auto"}, "any"→{"type":"any"}, and any other non-empty string to
// the named tool {"type":"tool","name":X} — mirroring Python
// langchain-anthropic's bind_tools tool_choice conversion. "none" is NOT
// supported by the Messages API (there is no none tool_choice type; the way
// to express it is binding no tools), so it fails loudly rather than
// silently misrouting. A zero-value ToolChoice keeps any constructor-level
// WithToolChoice value. ParallelToolCalls is expressed as
// disable_parallel_tool_use inside tool_choice (inverted semantics,
// langchain-anthropic's payload assembly): when set, a missing tool_choice
// is synthesized as {"type":"auto"} so the flag always reaches the wire;
// nil leaves tool_choice exactly as bound. Strict is threaded into each tool
// definition (Python convert_to_anthropic_tool writes strict when it is a
// bool, chat_models.py:3632-3633); nil leaves the provider default.
//
// Before binding, tools whose root input_schema uses a top-level oneOf/anyOf
// are dropped with a warning (chat_models.py:3136-3158, 3544-3581) — the API
// rejects the entire request over them, and the dropped-tool names would
// otherwise surface only as an opaque 400. When nothing usable survives, or
// the requested tool_choice depends on a dropped tool, binding fails with
// the migration guidance instead (chat_models.py:3145-3158, 3165-3204).
func (m ChatModel) BindToolsWithOptions(boundTools []tools.Tool, opts language.BindToolsOptions) (language.ChatModel, error) {
	kept, dropped := dropUnsupportedRootCompositionTools(m.config.Model, boundTools)
	if len(boundTools) > 0 && len(kept) == 0 {
		return nil, allToolsDroppedError(len(boundTools), dropped)
	}
	if err := reconcileDroppedToolChoice(opts.ToolChoice, dropped, m.thinking); err != nil {
		return nil, err
	}
	next := m
	next.boundTools = append([]tools.Tool(nil), kept...)
	next.toolStrict = nil
	if opts.Strict != nil {
		next.toolStrict = cloneBoolPtr(opts.Strict)
	}
	if opts.ToolChoice != "" {
		choice, err := toolChoiceFromCore(opts.ToolChoice)
		if err != nil {
			return nil, err
		}
		// Python's bind_tools drops a forced tool_choice (any/tool) when
		// thinking is enabled, with this warning, BEFORE the choice is
		// stored (chat_models.py:3225-3239): the API rejects forced tool use
		// with thinking. "auto" stays. The request-level drop in buildRequest
		// remains as the backstop for constructor-level WithToolChoice
		// values, which Python's bind kwargs gate never sees.
		if t, _ := choice["type"].(string); (t == "any" || t == "tool") && thinkingActive(m) {
			slog.Warn("anthropic: tool_choice is forced but thinking is enabled. "+
				"The Anthropic API does not support forced tool use with thinking. "+
				"Dropping tool_choice to avoid an API error. Tool calls are not "+
				"guaranteed. Consider disabling thinking or adjusting your prompt "+
				"to ensure the tool is called.", slog.String("model", m.config.Model))
		} else {
			next.toolChoice = choice
		}
	}
	if opts.ParallelToolCalls != nil {
		next.parallelToolCalls = opts.ParallelToolCalls
	}
	return next, nil
}

// thinkingActive reports whether extended thinking is enabled or adaptive —
// the two types Python's bind_tools and with_structured_output gates test
// (chat_models.py:3032-3036, 3231-3239).
func thinkingActive(m ChatModel) bool {
	if m.thinking == nil {
		return false
	}
	t, _ := m.thinking["type"].(string)
	return t == "enabled" || t == "adaptive"
}

// toolChoiceFromCore translates a language.ToolChoice into the Anthropic
// tool_choice request object.
func toolChoiceFromCore(choice language.ToolChoice) (map[string]any, error) {
	switch choice {
	case language.ToolChoiceAuto:
		return map[string]any{"type": "auto"}, nil
	case language.ToolChoiceAny:
		return map[string]any{"type": "any"}, nil
	case language.ToolChoiceNone:
		return nil, fmt.Errorf("anthropic: tool_choice %q is not supported by the Messages API (bind no tools instead)", choice)
	default:
		// Any other string names the specific tool to force.
		return map[string]any{"type": "tool", "name": string(choice)}, nil
	}
}

// BindToolsStrict returns a copy of the model with Anthropic tools bound and
// the strict tool-use schema flag set on each tool definition.
func (m ChatModel) BindToolsStrict(boundTools []tools.Tool, strict bool) (ChatModel, error) {
	next := m
	next.boundTools = append([]tools.Tool(nil), boundTools...)
	next.toolStrict = new(strict)
	return next, nil
}

// WithThinking returns a copy of the model with Anthropic extended thinking
// enabled. The map is passed through as the request "thinking" field, e.g.
// {"type":"enabled","budget_tokens":1024} or {"type":"adaptive"}.
func (m ChatModel) WithThinking(thinking map[string]any) ChatModel {
	next := m
	next.thinking = cloneAnyMap(thinking)
	return next
}

// validEffortLevels mirrors Python ChatAnthropic's reasoning_effort field type
// Literal["max", "xhigh", "high", "medium", "low"] (alias "effort",
// langchain_anthropic/chat_models.py:1523). The set is model-independent: the
// per-model levels in the profile advertise support but are not enforced
// client-side.
var validEffortLevels = []string{"max", "xhigh", "high", "medium", "low"}

// Model-family prefixes for the new-model thinking rules. Python hardcodes
// them as startswith checks in _assert_valid_model_configuration
// (chat_models.py:1812-1813,1840) — not profile lookups.
const (
	opus5Prefix    = "claude-opus-5"
	fable5Prefix   = "claude-fable-5"
	mythos52Prefix = "claude-mythos-5-2"
	sonnet55Prefix = "claude-sonnet-5-5"
	opus56Prefix   = "claude-opus-5-6"
	sonnet56Prefix = "claude-sonnet-5-6"
)

// hasAlwaysOnThinking mirrors Python's _has_always_on_thinking
// (chat_models.py:1206, #42592): these models always think and reject
// sampling parameters — they reject thinking={"type":"disabled"} at every
// effort level and return thinking blocks on every response, even when
// thinking is omitted. Opus 5.6 and Sonnet 5.6 joined Fable/Mythos in
// langchain-anthropic 1.9.3.
func hasAlwaysOnThinking(model string) bool {
	return strings.HasPrefix(model, fable5Prefix) ||
		strings.HasPrefix(model, mythos52Prefix) ||
		strings.HasPrefix(model, opus56Prefix) ||
		strings.HasPrefix(model, sonnet56Prefix)
}

// forcedToolChoiceUnsupported lists the model prefixes Python's
// _supports_forced_tool_choice (chat_models.py:1191-1204) rejects tool_choice
// types any/tool on. Unlike hasAlwaysOnThinking this is a full enumeration:
// fable-5-1/fable-5-2 are excluded while plain claude-fable-5 still accepts
// forcing, and opus-5-5/sonnet-5-5 are listed without their whole family.
var forcedToolChoiceUnsupported = []string{
	"claude-fable-5-1",
	"claude-fable-5-2",
	"claude-mythos-5-2",
	"claude-opus-5-5",
	"claude-opus-5-6",
	"claude-sonnet-5-5",
	"claude-sonnet-5-6",
}

// supportsForcedToolChoice reports whether the model accepts tool_choice
// types "any" and "tool" (Python's _supports_forced_tool_choice, #42592).
func supportsForcedToolChoice(model string) bool {
	for _, prefix := range forcedToolChoiceUnsupported {
		if strings.HasPrefix(model, prefix) {
			return false
		}
	}
	return true
}

// WithEffort returns a copy of the model with the reasoning-effort level set
// (Python ChatAnthropic's `effort`/`reasoning_effort` constructor fields, #41536).
// The level is emitted as output_config.effort on the request. When no explicit
// thinking is set and the model's profile declares xhigh support (Opus 4.7+,
// Sonnet 5 and newer), thinking defaults to
// {"type":"adaptive","display":"summarized"} so the model actually reasons at
// the requested level. The level is validated at request-build time — an
// illegal value errors with Python's exact pydantic literal_error text, since
// a Go option chain cannot fail at construction.
func (m ChatModel) WithEffort(effort string) ChatModel {
	next := m
	next.reasoningEffort = effort
	return next
}

// Effort returns the resolved reasoning-effort level, or "" when unset. It is
// the Go counterpart of Python's `effort` property alias for `reasoning_effort`
// (chat_models.py:1611-1613): it exposes only the explicitly configured value
// (the profile's documented default is never resolved client-side).
func (m ChatModel) Effort() string { return m.reasoningEffort }

// assertValidModelConfiguration mirrors the effort, sampling, and thinking
// parts of Python's _assert_valid_model_configuration
// (chat_models.py:1793-1863), which runs before message conversion on every
// request:
//
//   - the effort level must be one of the Literal values — Python enforces
//     this at construction via pydantic's literal_error; Go surfaces the same
//     message here because WithEffort cannot fail;
//   - always-thinking models (fable/mythos/opus-5-6/sonnet-5-6, see
//     hasAlwaysOnThinking) and claude-sonnet-5-5* support only default
//     sampling: any top_k and any top_p/temperature other than 1 is rejected
//     (chat_models.py:1815-1831, `is_always_thinking or is_sonnet_55` since
//     #42592);
//   - the same models reject thinking={"type":"disabled"} outright (adaptive
//     thinking is their only mode, chat_models.py:1832-1837);
//   - claude-opus-5* / always-thinking / claude-sonnet-5-5* models reject
//     thinking={"type":"enabled"} at every effort level, manual budgets
//     included (chat_models.py:1839-1849);
//   - claude-opus-5* models reject thinking={"type":"disabled"} combined with
//     xhigh/max effort ("permits disabled thinking only through `high`
//     effort", chat_models.py:1851-1863). The effort is the resolved level —
//     the WithOutputConfig "effort" key overridden by WithEffort
//     (chat_models.py:1800-1802).
func (m ChatModel) assertValidModelConfiguration() error {
	thinkingType := ""
	if m.thinking != nil {
		thinkingType, _ = m.thinking["type"].(string)
	}
	if m.reasoningEffort != "" {
		if !slices.Contains(validEffortLevels, m.reasoningEffort) {
			return fmt.Errorf(
				"anthropic %s: effort %q is invalid: Input should be 'max', 'xhigh', 'high', 'medium' or 'low'",
				m.config.Model, m.reasoningEffort)
		}
	}
	// resolvedEffort mirrors Python's preflight merge (chat_models.py:1800-
	// 1802): the constructor output_config dict first, reasoning_effort on
	// top. Only the WithEffort level is literal-validated above — Python's
	// pydantic Literal governs the reasoning_effort field, not the dict.
	resolvedEffort, _ := m.outputConfig["effort"].(string)
	if m.reasoningEffort != "" {
		resolvedEffort = m.reasoningEffort
	}
	// Python: is_always_thinking or is_sonnet_55 (chat_models.py:2152-2153).
	alwaysThinkingOrSonnet55 := hasAlwaysOnThinking(m.config.Model) ||
		strings.HasPrefix(m.config.Model, sonnet55Prefix)
	if alwaysThinkingOrSonnet55 {
		// Python resolves per-request kwargs over the constructor fields
		// (chat_models.py:1815-1817: request_config.get("top_k",
		// self.top_k)); the Go adapter has no call-time channel for these
		// three parameters — they exist only as constructor modelconfig
		// options — so the constructor values are the resolved values. Only
		// values that would reach the payload are validated, mirroring the
		// type assertions in buildRequest. top_k has no default-value escape;
		// top_p and temperature pass at the API default 1.
		if _, ok := m.config.Extra[topKKey].(int); ok {
			// Python's message verbatim (chat_models.py:1818-1820) except the
			// trailing period, dropped per staticcheck ST1005.
			return fmt.Errorf("`top_k` is not supported for %s", m.config.Model)
		}
		if topP, ok := m.config.Extra[topPKey].(float64); ok && topP != 1 {
			// Python's message verbatim (chat_models.py:1821-1825) except the
			// trailing period.
			return fmt.Errorf(
				"`top_p` is not supported for %s at non-default values",
				m.config.Model)
		}
		if m.config.Temperature != nil && *m.config.Temperature != 1 {
			// Python's message verbatim (chat_models.py:1826-1830) except the
			// trailing period.
			return fmt.Errorf(
				"`temperature` is not supported for %s at non-default values",
				m.config.Model)
		}
	}
	if alwaysThinkingOrSonnet55 && thinkingType == "disabled" {
		// Python's message verbatim (chat_models.py:1833-1836) except the
		// trailing period, dropped per Go error-string convention (staticcheck
		// ST1005).
		return fmt.Errorf(
			"`thinking={\"type\": \"disabled\"}` is not supported for %s; "+
				"omit `thinking` to use adaptive thinking",
			m.config.Model)
	}
	if (alwaysThinkingOrSonnet55 || strings.HasPrefix(m.config.Model, opus5Prefix)) &&
		thinkingType == "enabled" {
		// Python's message verbatim (chat_models.py:1844-1848) except the
		// trailing period.
		return fmt.Errorf(
			"`thinking={\"type\": \"enabled\", \"budget_tokens\": ...}` is not "+
				"supported for %s; use adaptive thinking and "+
				"`output_config.effort` instead",
			m.config.Model)
	}
	if strings.HasPrefix(m.config.Model, opus5Prefix) &&
		thinkingType == "disabled" &&
		(resolvedEffort == "xhigh" || resolvedEffort == "max") {
		// Python's message verbatim (chat_models.py:1857-1862) except the
		// trailing period.
		return fmt.Errorf(
			"`thinking={\"type\": \"disabled\"}` is not supported for %s with "+
				"`output_config.effort='%s'`; use adaptive thinking, omit `thinking`, "+
				"or set effort to `high` or below",
			m.config.Model, resolvedEffort)
	}
	return nil
}

// WithToolChoice returns a copy of the model with the Anthropic tool_choice
// request parameter set, e.g. {"type":"auto"}, {"type":"any"},
// {"type":"tool","name":"search"}, or
// {"type":"auto","disable_parallel_tool_use":true}.
func (m ChatModel) WithToolChoice(choice map[string]any) ChatModel {
	next := m
	next.toolChoice = cloneAnyMap(choice)
	return next
}

// WithContextManagement returns a copy of the model with Anthropic context
// management request configuration set, e.g.
// {"edits":[{"type":"clear_tool_uses_20250919"}]}.
func (m ChatModel) WithContextManagement(contextManagement map[string]any) ChatModel {
	next := m
	next.contextManagement = cloneAnyMap(contextManagement)
	return next
}

// WithInferenceGeo returns a copy of the model with Anthropic inference_geo
// request routing set, e.g. "us".
func (m ChatModel) WithInferenceGeo(inferenceGeo string) ChatModel {
	next := m
	next.inferenceGeo = inferenceGeo
	return next
}

// WithUserProfileID returns a copy of the model with the Anthropic
// user_profile_id request parameter set, e.g. "uprof_..." (Python
// ChatAnthropic's user_profile_id constructor field, chat_models.py:1599).
// A non-empty id auto-appends the user-profiles beta flag
// (chat_models.py:2162-2169) and routes the request through the beta
// endpoint.
func (m ChatModel) WithUserProfileID(userProfileID string) ChatModel {
	next := m
	next.userProfileID = userProfileID
	return next
}

// WithOutputConfig returns a copy of the model with the constructor
// output_config dict set (Python ChatAnthropic's output_config field,
// chat_models.py:1495). Documented keys: "effort" (one of the WithEffort
// levels), "format" (structured-output format configuration), and
// "task_budget" (e.g. {"type":"tokens","total":128000}; auto-appends the
// task-budgets beta, chat_models.py:2120-2128). Keys are not validated
// client-side, matching Python's plain-dict field. At request build the dict
// is merged AHEAD of the effort-derived key, so WithEffort's level overrides
// a constructor "effort" while the other keys survive (chat_models.py:1970-
// 1998); a constructor "effort" alone does not trigger the adaptive-thinking
// default (that keys on an explicit reasoning effort only).
func (m ChatModel) WithOutputConfig(outputConfig map[string]any) ChatModel {
	next := m
	next.outputConfig = cloneAnyMap(outputConfig)
	return next
}

// Capabilities returns the adapter capability declaration. StructuredOutput
// is declared for both faces Python supports (chat_models.py:3361-3416):
// function_calling (InvokeStructured, the default method) and the native
// json_schema output_config.format (WithStructuredOutput).
func (m ChatModel) Capabilities() language.ChatModelCapabilities {
	return language.ChatModelCapabilities{
		ToolCalling:      true,
		ToolChoice:       true,
		StructuredOutput: true,
		ImageInputs:      true,
		ImageURLs:        true,
		UsageMetadata:    true,
		Streaming:        true,
	}
}

// LLMType reports the model's Python "_llm_type" identifier
// ("anthropic-chat"), mirroring Python's BaseChatModel._llm_type attribute.
// Used by middleware (e.g. SummarizationMiddleware) to tune provider-specific
// behavior. Matches the prefix Python's _get_approximate_token_counter checks
// (summarization.py:210).
func (m ChatModel) LLMType() string { return "anthropic-chat" }

// structuredTool adapts a JSON schema into a tools.Tool for anthropic's
// function_calling structured-output path (InvokeStructured). Only the schema
// surface (Name/Description/ArgsSchema) is used to build the request tool
// definition; Invoke is never called because the model's tool_use response is
// extracted directly, never executed. Mirrors Python's
// `convert_to_anthropic_tool(schema)` (langchain_anthropic/chat_models.py:2035).
type structuredTool struct {
	name   string
	desc   string
	inputs schema.Schema
}

func (t structuredTool) Name() string              { return t.name }
func (t structuredTool) Description() string       { return t.desc }
func (t structuredTool) ArgsSchema() schema.Schema { return t.inputs }
func (t structuredTool) Invoke(context.Context, map[string]any) (tools.Result, error) {
	return tools.Result{}, fmt.Errorf("structured output tool %q is not invocable", t.name)
}

// InvokeStructured implements language.StructuredCaller via Anthropic's
// function_calling method — Python's DEFAULT for with_structured_output
// (langchain_anthropic/chat_models.py:1943,2050 `tool_choice=tool_name`).
// It synthesizes one tool from sch, forces tool_choice to that tool, invokes,
// and returns a message whose Content is the JSON of the tool_use input args
// (matching language.InvokeStructured's "returned text is JSON" contract).
//
// The force is gated like Python's (chat_models.py:3377-3396, #42592): when
// thinking is enabled/adaptive, or the model is in
// _supports_forced_tool_choice's rejection list, the tool is bound WITHOUT
// forcing (the API rejects forced tool calls there), a warning names the
// fallback, and a response without tool calls raises the same admonition
// Python's _raise_if_no_tool_calls does. A stop_reason of
// "schema_enforcement_failed" discards the response — its tool input can
// still parse but does not match the requested schema (Opus 5.6 / Sonnet
// 5.6, #42592).
func (m ChatModel) InvokeStructured(
	ctx context.Context,
	input []messages.Message,
	sch schema.Schema,
) (messages.Message, error) {
	caller, forceToolChoice, err := m.bindStructuredModel(structuredOutputToolName(sch), sch)
	if err != nil {
		return messages.Message{}, err
	}

	response, err := caller.Invoke(ctx, input)
	if err != nil {
		return messages.Message{}, fmt.Errorf("anthropic structured output: invoke: %w", err)
	}
	if sr, _ := response.ResponseMetadata["stop_reason"].(string); sr == "schema_enforcement_failed" {
		return messages.Message{}, schemaEnforcementError(messages.Text(response))
	}
	if len(response.ToolCalls) == 0 {
		if !forceToolChoice {
			// Python's _raise_if_no_tool_calls exempts refusals and schema
			// enforcement failures (they belong to the parser step, which ran
			// above); everything else raises the admonition.
			if err := refusalErrorOf(response); err != nil {
				return messages.Message{}, err
			}
			return messages.Message{}, lcerrors.NewOutputParserException(
				thinkingAdmonition(m.config.Model))
		}
		return messages.Message{}, noToolCallError(response)
	}

	encoded, err := json.Marshal(response.ToolCalls[0].Args)
	if err != nil {
		return messages.Message{}, fmt.Errorf("anthropic structured output: encode tool input: %w", err)
	}
	out := messages.AI(string(encoded))
	out.ID = response.ID
	out.ResponseMetadata = response.ResponseMetadata
	out.UsageMetadata = response.UsageMetadata
	return out, nil
}

// thinkingAdmonition is Python's thinking_admonition verbatim
// (chat_models.py _get_llm_for_structured_output_when_thinking_is_enabled,
// #42592): the warning a non-forced structured output call prints, and the
// OutputParserException it raises when the model produces no tool calls.
func thinkingAdmonition(model string) string {
	return "You are attempting to use structured output via forced tool calling, " +
		"which is not supported when `thinking` is enabled or on " + model + ". " +
		"This method will raise an OutputParserException if tool " +
		"calls are not generated. Consider `method='json_schema'`, disabling " +
		"`thinking` where supported, or adjusting your prompt to ensure the " +
		"tool is called."
}

// schemaEnforcementError is Python's _raise_if_schema_enforcement_failed
// message verbatim (output_parsers.py:117-123, #42592): Claude Opus 5.6 and
// Sonnet 5.6 can end a structured output or strict tool response with
// stop_reason="schema_enforcement_failed" whose JSON or tool calls still
// parse — the response must be discarded, and retrying can succeed.
// llmOutput carries the accumulated text, Python's OutputParserException
// llm_output (message.text; the streaming path's partial-JSON projection).
func schemaEnforcementError(llmOutput string) error {
	err := lcerrors.NewOutputParserException(
		"The model's output did not match the requested schema " +
			"(`stop_reason='schema_enforcement_failed'`). Discard this response; " +
			"retrying the request can succeed.")
	err.LLMOutput = llmOutput
	return err
}

// noToolCallError builds the structured-output failure for a response
// without tool calls on the FORCED path, as an OutputParserException — the
// parse-stage failure Python's tool parsers raise. A refusal surfaces as
// ModelRefusalError instead (anthropic #41715: refusal semantics win over
// schema enforcement). The non-forced path raises the thinking admonition
// instead (see InvokeStructured).
func noToolCallError(response messages.Message) error {
	if err := refusalErrorOf(response); err != nil {
		return err
	}
	return lcerrors.NewOutputParserException(fmt.Sprintf(
		"anthropic structured output: model returned no tool_call (stop_reason=%v)",
		response.ResponseMetadata["stop_reason"]))
}

// refusalErrorOf returns a *lcerrors.ModelRefusalError when the message
// carries a refusal content block, else nil. Like Python's raise_if_refused
// (langchain_core/output_parsers/_refusal.py:7-13) it scans content blocks
// only: the adapter's toMessage derives the RefusalBlock from a
// stop_reason="refusal" response, and the streaming wrapper has its own
// final-chunk backstop — a bare stop_reason never carries category or
// explanation text to report.
func refusalErrorOf(msg messages.Message) error {
	return outputparser.RaiseIfRefused(msg)
}

// messagesEndpoint is the Messages API endpoint a request posts to. When the
// payload requires beta flags (in-place tool-change system turns), Python
// routes through the SDK's beta namespace (chat_models.py:2177-2190), whose
// endpoint is "/v1/messages?beta=true" — same path plus the beta query flag
// (anthropic-sdk-python resources/beta/messages/messages.py:1130-1131) — with
// the flags carried by the anthropic-beta header.
func messagesEndpoint(requiredBetas []string) string {
	if len(requiredBetas) > 0 {
		return "/messages?beta=true"
	}
	return "/messages"
}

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
		return fmt.Errorf("anthropic %s: rate limiter acquire: %w", m.config.Model, err)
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
		return "", fmt.Errorf("anthropic: cache prompt serialization: %w", err)
	}
	return string(encoded), nil
}

// llmCacheKey builds the llm_string half of the global-cache key, mirroring
// BaseChatModel._get_llm_string (chat_models.py:1733-1745): the serialized
// model representation, then "---", then the sorted invocation params (the
// stop-shaped param section; the adapter carries stop_sequences as model
// state, mirrored into the repr below). The representation covers the
// configuration that shapes a request — model identity, sampling knobs
// (including the Extra passthrough that carries anthropic_top_p, top_k and
// stop_sequences), thinking, effort, tools, tool choice, and the request
// addons — encoded as canonical JSON (encoding/json sorts map keys, the
// sort_keys=True analog). Credentials, endpoints, HTTP clients, and the rate
// limiter are excluded: Python serializes neither secrets nor client objects,
// rate_limiter rides exclude=True (chat_models.py:402), and
// test_rate_limiting.py:212-224 pins that limiter information is not part of
// the cache key.
func (m ChatModel) llmCacheKey() string {
	repr := map[string]any{
		"llm_type":           m.LLMType(),
		"model":              m.config.Model,
		"extra":              m.config.Extra,
		"temperature":        m.config.Temperature,
		"max_tokens":         m.config.MaxTokens,
		"thinking":           m.thinking,
		"effort":             m.reasoningEffort,
		"context_management": m.contextManagement,
		"inference_geo":      m.inferenceGeo,
		"user_profile_id":    m.userProfileID,
		"output_config":      m.outputConfig,
	}
	toolNames := make([]string, 0, len(m.boundTools))
	for _, tool := range m.boundTools {
		toolNames = append(toolNames, tool.Name())
	}
	if len(toolNames) > 0 {
		repr["tools"] = toolNames
	}
	if m.toolStrict != nil {
		repr["tool_strict"] = *m.toolStrict
	}
	if m.toolChoice != nil {
		repr["tool_choice"] = m.toolChoice
	}
	if m.parallelToolCalls != nil {
		repr["parallel_tool_calls"] = *m.parallelToolCalls
	}
	encoded, err := json.Marshal(repr)
	if err != nil {
		// Unreachable for JSON-shaped configuration; degrade to the model
		// identity rather than failing the call over a cache key.
		return m.LLMType() + "---" + m.config.Model
	}
	// The params section mirrors str(sorted({**kwargs, "stop": stop}.items()))
	// — canonical JSON of the stop-shaped param map.
	params, _ := json.Marshal(map[string]any{"stop": nil})
	return string(encoded) + "---" + string(params)
}

func (m ChatModel) createMessage(
	ctx context.Context,
	input []messages.Message,
) (messagePayload, error) {
	req, err := m.buildRequest(input)
	if err != nil {
		return messagePayload{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	defer cancel()
	resp, err := postJSON[messagePayload](ctx, m.configWithRequiredBetas(req.requiredBetas), messagesEndpoint(req.requiredBetas), req)
	if err != nil {
		return messagePayload{}, err
	}
	// Surface misconfigured endpoints / wrong model names loudly instead of
	// returning a silently-empty message. Some gateways wrap errors in HTTP 200
	// bodies (e.g. {"code":500,"msg":"404 NOT_FOUND","success":false}) or emit
	// a standard Anthropic error object ({"type":"error",...}) with status 200;
	// in both cases the JSON decodes into an all-zero messagePayload.
	if resp.Type == "error" {
		return messagePayload{}, fmt.Errorf(
			"anthropic %s: provider returned an error response (type=%q); check BASE_URL, API key, and model",
			m.config.Model, resp.Type)
	}
	if resp.Type != "message" && len(resp.Content) == 0 && resp.StopReason == "" && resp.Model == "" {
		return messagePayload{}, fmt.Errorf(
			"anthropic %s: response parsed but empty — likely wrong BASE_URL or unsupported model (ensure BASE_URL ends with /v1 and the model ID is valid for this endpoint)",
			m.config.Model)
	}
	return resp, nil
}

func (m ChatModel) buildRequest(input []messages.Message) (requestPayload, error) {
	// A schema WithStructuredOutput could not transform fails here: Python's
	// transform_schema raises at with_structured_output time, which a Go copy
	// method cannot do (the same deferral WithEffort uses).
	if m.structuredErr != nil {
		return requestPayload{}, m.structuredErr
	}
	if err := m.assertValidModelConfiguration(); err != nil {
		return requestPayload{}, err
	}
	// userRun tracks the index of the user turn the current human/tool run
	// is merging into (-1 = no open run); Python's _merge_messages folds
	// each such run into one HumanMessage (chat_models.py:347-408).
	userRun := -1
	payload := requestPayload{
		Model:     m.config.Model,
		MaxTokens: 4096,
		Messages:  make([]requestMessage, 0, len(input)),
		Tools:     make([]toolSpec, 0, len(m.boundTools)),
	}
	if m.config.MaxTokens != nil {
		payload.MaxTokens = *m.config.MaxTokens
	}
	if m.config.Temperature != nil {
		payload.Temperature = m.config.Temperature
	}
	if topP, ok := m.config.Extra[topPKey].(float64); ok {
		payload.TopP = &topP
	}
	if topK, ok := m.config.Extra[topKKey].(int); ok {
		payload.TopK = &topK
	}
	if stops, ok := m.config.Extra[stopSequencesKey].([]string); ok && len(stops) > 0 {
		payload.StopSequences = append([]string(nil), stops...)
	}

	midSystem, midTools := m.midConversationGates()

	var (
		systemText   []string
		systemBlocks []contentBlock
		// systemClaimed mirrors Python's `system is not None`
		// (chat_models.py:751): once the top-level system field holds the
		// leading run or a hoisted message, a further hoist on the
		// profile-enabled path is an error.
		systemClaimed bool
		// pending collects a run of system messages deferred for in-place
		// emission, mirroring Python's pending_system.
		pending []messages.Message
		// nonSystemSeen distinguishes the leading system run (hoisted without
		// warning) from mid-conversation ones.
		nonSystemSeen bool
	)

	// hoistSystemRun folds a run of system messages into the top-level system
	// field. allowToolChanges mirrors Python's preserve_tool_changes: the
	// leading run forwards tool-change blocks unconditionally (#40758,
	// chat_models.py:741-747 — no profile gate), while a hoisted
	// mid-conversation message never does (chat_models.py:759).
	hoistSystemRun := func(run []messages.Message, allowToolChanges, warn bool) error {
		if midSystem && systemClaimed {
			return fmt.Errorf(
				"anthropic %s: received multiple non-consecutive system messages (this model's profile allows mid-conversation system messages; place extra system messages last or before an AI message)",
				m.config.Model)
		}
		for _, message := range run {
			if message.Content != "" {
				systemText = append(systemText, message.Content)
			}
			if len(message.ContentBlocks) > 0 {
				blocks, err := formatSystemBlocks(message.ContentBlocks, allowToolChanges, m.config.Model)
				if err != nil {
					return err
				}
				systemBlocks = append(systemBlocks, blocks...)
			}
		}
		systemClaimed = true
		if warn {
			warnSystemMessageHoisted(m.config.Model)
		}
		return nil
	}

	for i := 0; i < len(input); {
		message := input[i]
		if message.Role != messages.RoleSystem {
			nonSystemSeen = true
			// Flush deferred system messages ahead of the turn they precede:
			// before an assistant turn they go in place
			// (chat_models.py:1043-1046), otherwise they are hoisted with a
			// warning (chat_models.py:1047-1054).
			if len(pending) > 0 {
				if message.Role == messages.RoleAI {
					turns, err := inPlaceSystemTurns(pending, midTools, m.config.Model)
					if err != nil {
						return requestPayload{}, err
					}
					payload.Messages = append(payload.Messages, turns...)
				} else if err := hoistSystemRun(pending, false, true); err != nil {
					return requestPayload{}, err
				}
				pending = nil
			}
			switch message.Role {
			case messages.RoleHuman, messages.RoleTool:
				// Python merges runs of human/tool messages into a single
				// user turn (_merge_messages, chat_models.py:347-408): tool
				// results ride as tool_result blocks inside the user turn,
				// changing the role sequence and cache-breakpoint placement
				// versus one turn per message.
				var content []contentBlock
				var err error
				if message.Role == messages.RoleHuman {
					content, err = formatHumanContent(message)
				} else {
					content, err = toolResultContent(message)
				}
				if err != nil {
					return requestPayload{}, err
				}
				if userRun < 0 {
					payload.Messages = append(payload.Messages, requestMessage{Role: "user"})
					userRun = len(payload.Messages) - 1
				}
				payload.Messages[userRun].Content = append(payload.Messages[userRun].Content, content...)
			case messages.RoleAI:
				content, err := messageToAnthropicContent(message)
				if err != nil {
					return requestPayload{}, err
				}
				payload.Messages = append(payload.Messages, requestMessage{
					Role:    "assistant",
					Content: content,
				})
				userRun = -1
			}
			i++
			continue
		}
		// A system run breaks any open user run.
		userRun = -1
		// Gather the run of consecutive system messages (Python's
		// _merge_messages coalesces them into one message, so placement
		// decisions are per run).
		j := i
		for j < len(input) && input[j].Role == messages.RoleSystem {
			j++
		}
		run := input[i:j]
		i = j
		switch {
		case !nonSystemSeen:
			// Leading run: hoisted into the top-level system field without a
			// warning. Tool-change blocks forward unconditionally — Python
			// formats the first system message with preserve_tool_changes=True
			// for every model, profile or not (#40758, chat_models.py:741-747):
			// send and let the server reject.
			if err := hoistSystemRun(run, true, false); err != nil {
				return requestPayload{}, err
			}
		case midSystem && (len(pending) > 0 || previousTurnAllowsSystem(payload.Messages)):
			pending = append(pending, run...)
		default:
			if err := hoistSystemRun(run, false, true); err != nil {
				return requestPayload{}, err
			}
		}
	}
	// A trailing run of deferred system messages is emitted in place
	// (chat_models.py:1063-1065).
	if len(pending) > 0 {
		turns, err := inPlaceSystemTurns(pending, midTools, m.config.Model)
		if err != nil {
			return requestPayload{}, err
		}
		payload.Messages = append(payload.Messages, turns...)
	}
	if len(systemBlocks) > 0 {
		if len(systemText) > 0 {
			systemBlocks = append([]contentBlock{{Type: "text", Text: strings.Join(systemText, "\n")}}, systemBlocks...)
		}
		payload.System = systemBlocks
	} else if len(systemText) > 0 {
		payload.System = strings.Join(systemText, "\n")
	}
	for _, tool := range m.boundTools {
		payload.Tools = append(payload.Tools, toolSpec{
			Name:        tool.Name(),
			Description: tool.Description(),
			InputSchema: tool.ArgsSchema(),
			Strict:      cloneBoolPtr(m.toolStrict),
		})
	}
	if len(payload.Tools) == 0 {
		payload.Tools = nil
	}
	if m.thinking != nil {
		payload.Thinking = m.thinking
	}
	// output_config (#41536, chat_models.py:1970-1998): Python starts from the
	// constructor dict and applies reasoning_effort on top, so WithEffort's
	// level overrides a constructor "effort" while task_budget/format survive.
	// The adaptive-thinking default (chat_models.py:2005-2010) fires only for
	// an explicit reasoning effort — a constructor output_config effort does
	// not set reasoning_effort_applied — and only when no explicit thinking is
	// set and the model's profile declares xhigh support — sending the
	// adaptive+summarized shape to an older model (Opus 4.5/4.6) is rejected
	// with "adaptive thinking is not supported on this model".
	outputConfig := cloneAnyMap(m.outputConfig)
	if m.reasoningEffort != "" {
		if outputConfig == nil {
			outputConfig = map[string]any{}
		}
		outputConfig["effort"] = m.reasoningEffort
		if payload.Thinking == nil && m.profileSupportsXHighEffort() {
			payload.Thinking = map[string]any{"type": "adaptive", "display": "summarized"}
		}
	}
	if len(outputConfig) > 0 {
		payload.OutputConfig = outputConfig
	}
	// Python pops temperature/top_k/top_p for always-thinking models
	// regardless of thinking (_has_always_on_thinking since #42592 —
	// fable/mythos/opus-5-6/sonnet-5-6); thinking itself never rewrites
	// sampling values.
	if hasAlwaysOnThinking(m.config.Model) {
		payload.Temperature = nil
		payload.TopP = nil
		payload.TopK = nil
	}
	if payload.Thinking != nil && m.toolChoice != nil {
		// Python never drops tool_choice at payload-assembly time — its only
		// gate is bind_tools' (chat_models.py:3231-3243), which fires for
		// the enabled/adaptive types alone (_thinking_in_params,
		// chat_models.py:3655-3661: "disabled" and empty dicts report
		// false). The Go request-level drop is the backstop for
		// constructor-level WithToolChoice values, which Python's bind kwargs
		// gate never sees, so it applies the same type gate: "any"/"tool"
		// drop while thinking is enabled or adaptive; "auto" and every other
		// thinking type stay (test_bind_tools_keeps_forced_tool_choice_when_
		// thinking_disabled, test_chat_models.py:6189-6214).
		if t, _ := m.toolChoice["type"].(string); (t == "any" || t == "tool") &&
			thinkingActive(m) {
			m.toolChoice = nil
		}
	}
	if m.toolChoice != nil {
		payload.ToolChoice = m.toolChoice
	}
	if m.parallelToolCalls != nil {
		choice := payload.ToolChoice
		if choice == nil {
			choice = map[string]any{"type": "auto"}
		} else {
			// Copy so the constructor-level toolChoice map is never mutated.
			choice = cloneAnyMap(choice)
		}
		choice["disable_parallel_tool_use"] = !*m.parallelToolCalls
		payload.ToolChoice = choice
	}
	if m.contextManagement != nil {
		payload.ContextManagement = m.contextManagement
	}
	if m.inferenceGeo != "" {
		payload.InferenceGeo = m.inferenceGeo
	}
	// Always-thinking models drop the sampling trio from the assembled
	// payload (_has_always_on_thinking, chat_models.py:2309-2312, applied
	// after thinking and inference_geo — and after the thinking sampling
	// constraints above, which would otherwise force temperature=1 back in):
	// validation only ever lets temperature/top_p reach 1 on them, and even
	// those defaults never reach the wire. Sonnet-5-5 validates the same
	// values but keeps them.
	if hasAlwaysOnThinking(m.config.Model) {
		payload.Temperature = nil
		payload.TopP = nil
		payload.TopK = nil
	}
	if m.userProfileID != "" {
		payload.UserProfileID = m.userProfileID
	}
	// Beta auto-appends run last, on the assembled payload: the
	// thinking-display flag keys on the final thinking map and the
	// task-budget flag on the final output_config, mirroring Python's
	// tail-of-build betas section (chat_models.py:2120-2169).
	payload.requiredBetas = requiredBetaHeaders(payload, splitBetaHeader(m.config.Headers[anthropicBetaHeader]))
	return payload, nil
}

// anthropicProviderID is the models.dev provider ID keying the modelprofiles
// bundle (modelprofiles/profiles.json).
const anthropicProviderID = "anthropic"

// Beta headers required to send tool-change system blocks
// (chat_models.py:545-549 documents both as REQUIRED for
// tool_addition/tool_removal).
const (
	// toolChangeBeta enables tool_addition/tool_removal blocks referencing
	// already-bound tools (tool_reference).
	toolChangeBeta = "mid-conversation-tool-changes-2026-07-01"
	// inlineToolsBeta enables defining a tool inline in a tool_addition block
	// (tool_definition); it supersedes toolChangeBeta when both apply.
	inlineToolsBeta = "inline-tools-2026-09-15"
	// thinkingDisplayBeta gates the `updates` thinking display mode
	// (chat_models.py:2130-2138).
	thinkingDisplayBeta = "thinking-display-updates-2026-08-18"
	// userProfilesBeta gates the user_profile_id request parameter
	// (chat_models.py:2162-2169).
	userProfilesBeta = "user-profiles-2026-03-24"
	// taskBudgetsBeta gates the output_config task_budget parameter
	// (chat_models.py:2120-2128).
	taskBudgetsBeta = "task-budgets-2026-03-13"
)

// requiredBetaHeaders mirrors Python's beta auto-append decisions, in the
// payload-build order of _get_request_payload: a task_budget in the resolved
// output_config (chat_models.py:2120-2128), the `updates` thinking display
// mode (:2130-2138), then the tool-change betas (:2140-2160), then
// user_profile_id (:2162-2169). All are append-if-absent against the
// caller-supplied flags. The tool-change scan covers the in-place system turns
// (payload messages with role "system" — the top-level system field is NOT
// scanned): an inline tool_definition requires the inline-tools beta
// (superseding the reference beta even when both block kinds are present);
// otherwise any tool_addition/tool_removal block requires the tool-changes
// beta, unless the inline beta is already caller-supplied. Returns the flags
// to append, in order, if any.
func requiredBetaHeaders(payload requestPayload, explicit []string) []string {
	var required []string
	appendIfAbsent := func(flag string) {
		if !slices.Contains(explicit, flag) && !slices.Contains(required, flag) {
			required = append(required, flag)
		}
	}
	// Python checks truthiness (`resolved_oc.get("task_budget")`); the
	// documented shape is a non-empty dict, mirrored as presence + non-nil.
	if budget, ok := payload.OutputConfig["task_budget"]; ok && budget != nil {
		appendIfAbsent(taskBudgetsBeta)
	}
	if display, _ := payload.Thinking["display"].(string); display == "updates" {
		appendIfAbsent(thinkingDisplayBeta)
	}
	if beta := toolChangeBetaFor(payload.Messages, explicit); beta != "" {
		appendIfAbsent(beta)
	}
	if payload.UserProfileID != "" {
		appendIfAbsent(userProfilesBeta)
	}
	return required
}

// toolChangeBetaFor returns the beta flag the payload's in-place tool-change
// system turns require, if any.
func toolChangeBetaFor(messages []requestMessage, explicit []string) string {
	hasToolChange := false
	hasInlineDefinition := false
	for _, message := range messages {
		if message.Role != "system" {
			continue
		}
		for _, block := range message.Content {
			switch block.Type {
			case "tool_addition", "tool_removal":
				hasToolChange = true
				if toolType, _ := block.Tool["type"].(string); toolType == "tool_definition" {
					hasInlineDefinition = true
				}
			}
		}
	}
	switch {
	case hasInlineDefinition:
		if !slices.Contains(explicit, inlineToolsBeta) {
			return inlineToolsBeta
		}
	case hasToolChange && !slices.Contains(explicit, inlineToolsBeta):
		if !slices.Contains(explicit, toolChangeBeta) {
			return toolChangeBeta
		}
	}
	return ""
}

// configWithRequiredBetas returns a copy of the model config with the required
// beta flags merged into the anthropic-beta header — the Go equivalent of
// Python appending to payload["betas"] (chat_models.py:2159-2161): the
// anthropic SDK turns that list into the comma-joined anthropic-beta header
// (anthropic-sdk-python resources/beta/messages/messages.py:1122-1124), which
// is exactly what WithBetaHeaders sets. Caller-supplied flags are preserved
// (append-if-absent), and the caller's config map is never mutated.
func (m ChatModel) configWithRequiredBetas(required []string) modelconfig.Config {
	cfg := m.config
	if len(required) == 0 {
		return cfg
	}
	merged := make(map[string]string, len(cfg.Headers)+1)
	maps.Copy(merged, cfg.Headers)
	flags := splitBetaHeader(merged[anthropicBetaHeader])
	for _, flag := range required {
		if !slices.Contains(flags, flag) {
			flags = append(flags, flag)
		}
	}
	merged[anthropicBetaHeader] = strings.Join(flags, ",")
	cfg.Headers = merged
	return cfg
}

// anthropicBetaHeader is the HTTP header carrying beta feature flags.
const anthropicBetaHeader = "anthropic-beta"

// splitBetaHeader splits a comma-joined anthropic-beta header value into its
// flags, dropping empties.
func splitBetaHeader(header string) []string {
	if header == "" {
		return nil
	}
	var flags []string
	for flag := range strings.SplitSeq(header, ",") {
		if flag = strings.TrimSpace(flag); flag != "" {
			flags = append(flags, flag)
		}
	}
	return flags
}

// midConversationGates reports whether the model's profile allows mid-
// conversation system messages and mid-conversation tool changes (Python
// #41180, langchain-anthropic chat_models.py:1901-1906 reads the same keys off
// self.profile). Model IDs are matched exactly, like Python's registry
// lookup; a profile that omits the keys allows neither, preserving the legacy
// hoisting behavior — that includes older and dated IDs in the bundle (e.g.
// claude-sonnet-4-5 and claude-sonnet-4-5-20250929 are both present in
// profiles.json but carry no mid_conversation keys) and IDs absent from the
// bundle entirely.
func (m ChatModel) midConversationGates() (system, tools bool) {
	profile, ok := modelprofiles.Lookup(anthropicProviderID, m.config.Model)
	if !ok {
		return false, false
	}
	return profile.Supports(modelprofiles.FieldMidConversationSystemMessages),
		profile.Supports(modelprofiles.FieldMidConversationTools)
}

// profileSupportsXHighEffort mirrors Python's gate `"xhigh" in
// _reasoning_effort_levels(self.profile)` (chat_models.py:2008): only models
// whose profile declares the xhigh level (Opus 4.7+, Sonnet 5 and newer) accept
// the adaptive+summarized thinking shape. Exact-ID lookup like
// midConversationGates — IDs absent from the bundle, or carrying no levels,
// report false, so older models keep their pre-effort payloads.
func (m ChatModel) profileSupportsXHighEffort() bool {
	profile, ok := modelprofiles.Lookup(anthropicProviderID, m.config.Model)
	if !ok {
		return false
	}
	return slices.Contains(profile.ReasoningEffortLevels(), "xhigh")
}

// previousTurnAllowsSystem mirrors Python's _previous_turn_allows_system
// (chat_models.py:668-680): a system message may be sent in place after a
// user turn (human or folded tool results), or after an assistant turn that
// ends with a server-side tool result block (any "*_tool_result" type). After
// a plain assistant turn it must be hoisted.
func previousTurnAllowsSystem(messages []requestMessage) bool {
	if len(messages) == 0 {
		return false
	}
	last := messages[len(messages)-1]
	if last.Role == "user" {
		return true
	}
	if last.Role != "assistant" || len(last.Content) == 0 {
		return false
	}
	return strings.HasSuffix(last.Content[len(last.Content)-1].Type, "_tool_result")
}

// inPlaceSystemTurns formats a run of deferred system messages into wire
// turns, mirroring Python's _merge_messages coalescing plus
// _format_in_place_system_messages (chat_models.py:329,679-707): the run
// becomes one system turn whose content is a block array (string contents
// become text blocks), except a single message with string content, which
// keeps the bare string. A run whose blocks all narrow away is omitted
// entirely rather than sent as an empty system turn.
func inPlaceSystemTurns(run []messages.Message, allowToolChanges bool, model string) ([]requestMessage, error) {
	if len(run) == 1 && len(run[0].ContentBlocks) == 0 {
		text := run[0].Content
		return []requestMessage{{Role: "system", Text: &text}}, nil
	}
	var blocks []contentBlock
	for _, message := range run {
		if message.Content != "" {
			blocks = append(blocks, contentBlock{Type: "text", Text: message.Content})
		}
		if len(message.ContentBlocks) > 0 {
			formatted, err := formatSystemBlocks(message.ContentBlocks, allowToolChanges, model)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, formatted...)
		}
	}
	if len(blocks) == 0 {
		return nil, nil
	}
	return []requestMessage{{Role: "system", Content: blocks}}, nil
}

// warnSystemMessageHoisted mirrors Python's _warn_system_message_hoisted
// (chat_models.py:661-671): a non-leading SystemMessage was folded into the
// top-level system field and now applies to the entire conversation.
func warnSystemMessageHoisted(model string) {
	slog.Warn("anthropic: a non-leading system message was hoisted into the top-level "+
		"system field and now applies to the entire conversation; to send it in place, "+
		"use a model whose profile sets mid_conversation_system_messages and place it "+
		"after a human or tool message, either last or before an AI message",
		slog.String("model", model))
}

// warnToolChangeBlockDropped mirrors Python's tool-change drop warning
// (chat_models.py:623-637) extended with the mid_conversation_tools profile
// gate: tool_addition/tool_removal blocks only reach the wire on a system
// message sent in place on a model whose profile allows mid-conversation tool
// changes.
func warnToolChangeBlockDropped(blockType, model string) {
	slog.Warn("anthropic: tool-change block dropped: tool_addition/tool_removal blocks "+
		"are only valid on a system message sent in place (after a human or tool "+
		"message, either last or before an AI message) on a model whose profile sets "+
		"mid_conversation_tools",
		slog.String("block_type", blockType),
		slog.String("model", model))
}

// warnUnrecognizedSystemBlockDropped mirrors Python's unrecognized-block
// warning (chat_models.py:635-642): Anthropic accepts `text` in any system
// message plus tool_addition/tool_removal on a mid-conversation one, so any
// other block type is dropped rather than forwarded to an API rejection.
func warnUnrecognizedSystemBlockDropped(blockType, model string) {
	slog.Warn("anthropic: unrecognized system content block dropped: Anthropic accepts "+
		"text in any system message, plus tool_addition and tool_removal on a "+
		"mid-conversation one",
		slog.String("block_type", blockType),
		slog.String("model", model))
}

type requestPayload struct {
	Model             string           `json:"model"`
	MaxTokens         int              `json:"max_tokens"`
	Messages          []requestMessage `json:"messages"`
	System            any              `json:"system,omitempty"`
	Temperature       *float64         `json:"temperature,omitempty"`
	TopP              *float64         `json:"top_p,omitempty"`
	TopK              *int             `json:"top_k,omitempty"`
	StopSequences     []string         `json:"stop_sequences,omitempty"`
	Tools             []toolSpec       `json:"tools,omitempty"`
	ToolChoice        map[string]any   `json:"tool_choice,omitempty"`
	Stream            bool             `json:"stream,omitzero"`
	Thinking          map[string]any   `json:"thinking,omitempty"`
	OutputConfig      map[string]any   `json:"output_config,omitempty"`
	ContextManagement map[string]any   `json:"context_management,omitempty"`
	InferenceGeo      string           `json:"inference_geo,omitempty"`
	UserProfileID     string           `json:"user_profile_id,omitempty"`

	// requiredBetas carries beta flags the payload's in-place tool-change
	// system turns require; senders merge them into the anthropic-beta header
	// and route to the beta endpoint. Unexported, so never serialized.
	requiredBetas []string
}

// requestMessage is one turn of the messages array. Content carries block
// content. An in-place system turn whose source message had string content
// carries the bare string in Text instead — Python's _format_messages emits
// {"role":"system","content":"..."} for a single string SystemMessage sent in
// place (chat_models.py:1044) — which MarshalJSON renders as the JSON string.
type requestMessage struct {
	Role    string         `json:"role"`
	Content []contentBlock `json:"content"`
	Text    *string        `json:"-"`
}

// MarshalJSON renders the message, preferring the bare string form when Text
// is set.
func (m requestMessage) MarshalJSON() ([]byte, error) {
	if m.Text != nil {
		return json.Marshal(struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{m.Role, *m.Text})
	}
	type requestMessageFields requestMessage
	return json.Marshal(requestMessageFields(m))
}

type contentBlock struct {
	Type      string         `json:"type"`
	Text      string         `json:"text,omitempty"`
	ID        string         `json:"id,omitempty"`
	Name      string         `json:"name,omitempty"`
	Input     map[string]any `json:"input,omitempty"`
	Tool      map[string]any `json:"tool,omitempty"`
	ToolUseID string         `json:"tool_use_id,omitempty"`
	Content   any            `json:"content,omitempty"`
	// IsError is a pointer so a tool_result always carries is_error (Python
	// sets it on every tool_result dict, chat_models.py:379-384) while other
	// block types stay free of the key.
	IsError      *bool          `json:"is_error,omitzero"`
	Source       map[string]any `json:"source,omitempty"`
	CacheControl map[string]any `json:"cache_control,omitempty"`
	Caller       map[string]any `json:"caller,omitempty"`
	Thinking     *string        `json:"thinking,omitempty"`
	Signature    string         `json:"signature,omitempty"`
	Data         string         `json:"data,omitempty"`
	// Raw captures the decoded provider block verbatim. Provider block types
	// the typed fields do not model (server_tool_use, advisor_tool_result,
	// document, ...) forward whole, mirroring Python's model_dump forwarding
	// (chat_models.py:2661-2706).
	// Raw carries provider keys the typed fields do not model (citations on
	// text blocks); MarshalJSON folds them into the wire object.
	Raw map[string]any `json:"-"`
}

// UnmarshalJSON decodes into the typed fields and captures the raw provider
// map for whole-block forwarding.
func (b *contentBlock) UnmarshalJSON(data []byte) error {
	if err := json.Unmarshal(data, &b.Raw); err != nil {
		return err
	}
	type contentBlockAlias contentBlock
	return json.Unmarshal(data, (*contentBlockAlias)(b))
}

// MarshalJSON encodes the typed fields and folds Raw's provider keys in
// (Python forwards raw SDK block dicts, so keys like citations survive).
func (b contentBlock) MarshalJSON() ([]byte, error) {
	type alias contentBlock
	encoded, err := json.Marshal(alias(b))
	if err != nil {
		return nil, err
	}
	if len(b.Raw) == 0 {
		return encoded, nil
	}
	var base map[string]any
	if err := json.Unmarshal(encoded, &base); err != nil {
		return nil, err
	}
	maps.Copy(base, b.Raw)
	return json.Marshal(base)
}

type toolSpec struct {
	Name        string        `json:"name"`
	Description string        `json:"description,omitempty"`
	InputSchema schema.Schema `json:"input_schema,omitempty"`
	Strict      *bool         `json:"strict,omitempty"`
}

type messagePayload struct {
	ID          string              `json:"id"`
	Type        string              `json:"type"`
	Role        string              `json:"role"`
	Model       string              `json:"model"`
	Content     []contentBlock      `json:"content"`
	StopReason  string              `json:"stop_reason"`
	StopDetails *stopDetailsPayload `json:"stop_details"`
	Usage       usagePayload        `json:"usage"`
}

// stopDetailsPayload carries Anthropic's refusal details on a
// stop_reason="refusal" response (both non-streaming message payloads
// and streaming message_delta deltas).
type stopDetailsPayload struct {
	Category    string `json:"category"`
	Explanation string `json:"explanation"`
}

type usagePayload struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	// CacheRead is the wire cache_read_input_tokens count.
	CacheRead int `json:"cache_read_input_tokens"`
	// CacheCreationInputTokens is the flat wire cache_creation_input_tokens
	// count; CacheCreationTTL is the newer usage.cache_creation object with
	// the ephemeral TTL breakdown.
	CacheCreationInputTokens int                  `json:"cache_creation_input_tokens"`
	CacheCreationTTL         cacheCreationPayload `json:"cache_creation"`
	// OutputTokensDetails carries the thinking-token breakdown
	// (output_tokens_details.thinking_tokens).
	OutputTokensDetails *outputTokensDetailsPayload `json:"output_tokens_details"`
}

// outputTokensDetailsPayload is the wire output_tokens_details object.
type outputTokensDetailsPayload struct {
	ThinkingTokens int `json:"thinking_tokens"`
}

// cacheCreationPayload models the newer Anthropic usage.cache_creation object,
// which breaks prompt-cache creation tokens down by TTL: 5-minute and 1-hour
// ephemeral caches.
type cacheCreationPayload struct {
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens"`
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens"`
}

// total returns the cache-creation tokens attributable to the specific
// ephemeral TTLs.
func (c cacheCreationPayload) total() int {
	return c.Ephemeral5mInputTokens + c.Ephemeral1hInputTokens
}

// toUsageMetadata mirrors Python's _create_usage_metadata
// (langchain_anthropic/chat_models.py:3426-3494): Anthropic's input_tokens
// excludes cached tokens, so cache_read and the cache-creation count are
// added back to get the true input total. When the usage.cache_creation TTL
// breakdown reports specific ephemeral tokens, those ride their own
// input-token-details keys with the generic cache_creation count zeroed
// (upstream 3443-3465) — the input total still adds the specific tokens.
// input_token_details is always present (possibly empty), like upstream.
func (u usagePayload) toUsageMetadata() messages.UsageMetadata {
	details := &messages.InputTokenDetails{CacheRead: u.CacheRead}
	cacheCreation := u.CacheCreationInputTokens
	if specific := u.CacheCreationTTL.total(); specific > 0 {
		details.Ephemeral5mInputTokens = u.CacheCreationTTL.Ephemeral5mInputTokens
		details.Ephemeral1hInputTokens = u.CacheCreationTTL.Ephemeral1hInputTokens
		cacheCreation = specific
		details.CacheCreation = 0
	} else {
		details.CacheCreation = cacheCreation
	}
	input := u.InputTokens + u.CacheRead + cacheCreation
	meta := messages.UsageMetadata{
		InputTokens:       input,
		OutputTokens:      u.OutputTokens,
		TotalTokens:       input + u.OutputTokens,
		InputTokenDetails: details,
	}
	if u.OutputTokensDetails != nil && u.OutputTokensDetails.ThinkingTokens > 0 {
		meta.OutputTokenDetails = &messages.OutputTokenDetails{
			Reasoning: u.OutputTokensDetails.ThinkingTokens,
		}
	}
	return meta
}

func (r messagePayload) toMessage() messages.Message {
	var textParts []string
	var blocks []messages.ContentBlock
	var toolCalls []messages.ToolCall
	for _, content := range r.Content {
		switch content.Type {
		case "text":
			if content.Text != "" {
				textParts = append(textParts, content.Text)
			}
			textBlock := messages.TextBlock{Text: content.Text}
			// Python keeps a text block's citations on the block
			// (chat_models.py raw SDK content; v1 turns them into
			// annotations). They ride Extras here so they survive the typed
			// block instead of being dropped.
			if citations, ok := content.Raw["citations"].([]any); ok && len(citations) > 0 {
				textBlock.Extras = map[string]any{"citations": citations}
			}
			blocks = append(blocks, textBlock)
		case "tool_use":
			toolBlock := messages.ToolCallBlock{
				ID:   content.ID,
				Name: content.Name,
				Args: content.Input,
			}
			// Provider extras on tool_use (caller, toolset_name) survive the
			// same way (chat_models.py:2661-2706 forwards the raw block).
			extras := map[string]any{}
			for _, key := range []string{"caller", "toolset_name"} {
				if v, ok := content.Raw[key]; ok {
					extras[key] = v
				}
			}
			if len(extras) > 0 {
				toolBlock.Extras = extras
			}
			blocks = append(blocks, toolBlock)
			toolCalls = append(toolCalls, messages.ToolCall{
				ID:   content.ID,
				Name: content.Name,
				Args: content.Input,
			})
		case "thinking":
			thinking := ""
			if content.Thinking != nil {
				thinking = *content.Thinking
			}
			blocks = append(blocks, messages.ReasoningBlock{
				Reasoning: thinking,
				Extras:    map[string]any{"signature": content.Signature},
			})
		case "redacted_thinking":
			extras := map[string]any{"data": content.Data}
			if content.ID != "" {
				extras["id"] = content.ID
			}
			blocks = append(blocks, messages.ReasoningBlock{
				Extras: extras,
			})
		default:
			// The typed struct's json:"-" Raw capture keeps provider keys the
			// struct does not model; forwarding Raw (not a marshal round-trip
			// of the typed fields, which strips them) mirrors Python's raw
			// SDK block forwarding (chat_models.py:2661-2706).
			m := maps.Clone(content.Raw)
			if m == nil {
				m = map[string]any{"type": content.Type}
			}
			blocks = append(blocks, messages.ParseContentBlock(m))
		}
	}
	message := messages.AI(strings.Join(textParts, ""))
	message.ID = r.ID
	message.ContentBlocks = blocks
	message.ToolCalls = toolCalls
	message.ResponseMetadata = map[string]any{
		"model":          r.Model,
		"model_provider": "anthropic",
		"stop_reason":    r.StopReason,
	}
	// Shared finish fields alongside the raw stop_reason (#41926).
	for key, value := range finishReasonFields(r.StopReason) {
		message.ResponseMetadata[key] = value
	}
	if r.StopReason == "refusal" {
		explanation := ""
		if r.StopDetails != nil {
			explanation = r.StopDetails.Explanation
			if r.StopDetails.Category != "" {
				message.ContentBlocks = append(message.ContentBlocks, messages.RefusalBlock{
					Refusal: explanation,
					Extras:  map[string]any{"category": r.StopDetails.Category},
				})
			}
		}
		if r.StopDetails == nil || r.StopDetails.Category == "" {
			message.ContentBlocks = append(message.ContentBlocks, messages.RefusalBlock{Refusal: explanation})
		}
		if r.StopDetails != nil {
			message.ResponseMetadata["stop_details"] = map[string]any{
				"category":    r.StopDetails.Category,
				"explanation": r.StopDetails.Explanation,
			}
		}
	}
	message.UsageMetadata = r.Usage.toUsageMetadata()
	return message
}

func messageToAnthropicContent(message messages.Message) ([]contentBlock, error) {
	var content []contentBlock
	if message.Content != "" {
		content = append(content, contentBlock{Type: "text", Text: message.Content})
	}
	if len(message.ContentBlocks) > 0 {
		// Python drops reasoning blocks from foreign providers
		// (chat_models.py:801-806): replaying another provider's thinking
		// block to the Anthropic API is a guaranteed 400.
		provider, _ := message.ResponseMetadata["model_provider"].(string)
		if provider != "" && provider != "anthropic" {
			filtered := make([]messages.ContentBlock, 0, len(message.ContentBlocks))
			for _, block := range message.ContentBlocks {
				if _, isReasoning := block.(messages.ReasoningBlock); isReasoning {
					continue
				}
				filtered = append(filtered, block)
			}
			message.ContentBlocks = filtered
		}
		blocks, err := formatContentBlocks(message.ContentBlocks)
		if err != nil {
			return nil, err
		}
		content = append(content, blocks...)
	}
	// ToolCalls only fill calls no content block already carries (Python
	// dedupes tool_use blocks against tool_calls, chat_models.py:816-856,
	// 1010-1038) — otherwise a message holding both sends every call twice.
	carried := map[string]bool{}
	for _, block := range content {
		if block.Type == "tool_use" && block.ID != "" {
			block.ID = normalizeToolCallID(block.ID)
			carried[block.ID] = true
		}
	}
	for _, call := range message.ToolCalls {
		id := normalizeToolCallID(call.ID)
		if carried[id] {
			continue
		}
		content = append(content, contentBlock{
			Type:  "tool_use",
			ID:    id,
			Name:  call.Name,
			Input: call.Args,
		})
	}
	if len(content) == 0 {
		content = append(content, contentBlock{Type: "text", Text: ""})
	}
	return content, nil
}

// toolCallIDPattern matches Anthropic-compatible tool-call ids
// (_normalize_tool_call_id, chat_models.py:312).
var toolCallIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)

// normalizeToolCallID maps a tool-call id to an Anthropic-compatible form
// (chat_models.py:306-320): ids minted by other providers can carry invalid
// characters (. or :), which are hashed deterministically so a rewritten
// tool_use.id and its paired tool_use_id resolve to the same value within a
// request and across turns. Empty ids pass through unchanged so a malformed
// request surfaces as a clear API error.
func normalizeToolCallID(id string) string {
	if id == "" || toolCallIDPattern.MatchString(id) {
		return id
	}
	digest := sha256.Sum256([]byte(id))
	return "toolu_" + hex.EncodeToString(digest[:])[:24]
}

func toolResultContent(message messages.Message) ([]contentBlock, error) {
	isError := message.ResponseMetadata["status"] == "error"
	result := contentBlock{
		Type:      "tool_result",
		ToolUseID: normalizeToolCallID(message.ToolCallID),
		IsError:   &isError,
	}
	if len(message.ContentBlocks) == 0 {
		result.Content = message.Content
		return []contentBlock{result}, nil
	}

	blocks, err := formatContentBlocks(message.ContentBlocks)
	if err != nil {
		return nil, err
	}
	if message.Content != "" {
		blocks = append([]contentBlock{{Type: "text", Text: message.Content}}, blocks...)
	}
	for i := range blocks {
		if blocks[i].CacheControl != nil {
			result.CacheControl = blocks[i].CacheControl
			blocks[i].CacheControl = nil
		}
	}
	result.Content = blocks
	return []contentBlock{result}, nil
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

func cloneMetadata(metadata map[string]any) map[string]any {
	return providerutil.CloneMetadata(metadata)
}

// cloneAnyMap returns a shallow defensive copy of an arbitrary config map.
func cloneAnyMap(m map[string]any) map[string]any {
	return maps.Clone(m)
}

func cloneBoolPtr(v *bool) *bool {
	if v == nil {
		return nil
	}
	out := *v
	return &out
}
