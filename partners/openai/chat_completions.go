package openai

import (
	"context"
	"encoding/json"
	"maps"
	"regexp"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
)

// Chat Completions API types and conversion. The Chat Completions request and
// response shapes differ from the Responses API, so they are modeled here and
// converted back into the Responses-shaped responsePayload that `Invoke` /
// `toMessage` already consume.

type chatCompletionsRequest struct {
	Model             string         `json:"model"`
	Messages          []chatMessage  `json:"messages"`
	Tools             []chatToolDef  `json:"tools,omitempty"`
	ToolChoice        any            `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool          `json:"parallel_tool_calls,omitempty"`
	ResponseFormat    map[string]any `json:"response_format,omitempty"`
	Temperature       *float64       `json:"temperature,omitempty"`
	// MaxCompletionTokens carries the token budget; the Chat Completions
	// wire key is max_completion_tokens (base.py:3941-3942, 3956-3957) —
	// o-series and gpt-5 models reject the legacy max_tokens spelling.
	MaxCompletionTokens *int `json:"max_completion_tokens,omitempty"`
	Stream              bool `json:"stream,omitzero"`
	// Sampling knobs mirroring Python BaseChatOpenAI's optional fields,
	// forwarded by _default_params' exclude_if_none map
	// (chat_models/base.py:1340-1350): presence_penalty (:753),
	// frequency_penalty (:756), seed (:759), logprobs (:762),
	// top_logprobs (:765), logit_bias (:772), n (:778), top_p (:781),
	// stop (:963).
	TopP             *float64    `json:"top_p,omitempty"`
	Stop             []string    `json:"stop,omitempty"`
	Seed             *int        `json:"seed,omitempty"`
	PresencePenalty  *float64    `json:"presence_penalty,omitempty"`
	FrequencyPenalty *float64    `json:"frequency_penalty,omitempty"`
	LogitBias        map[int]int `json:"logit_bias,omitempty"`
	N                *int        `json:"n,omitempty"`
	Logprobs         *bool       `json:"logprobs,omitempty"`
	TopLogprobs      *int        `json:"top_logprobs,omitempty"`
	// StreamOptions opts into streaming usage accounting
	// ({"include_usage": true}); the API then appends a final choices-less
	// chunk carrying the usage object.
	StreamOptions *chatStreamOptions `json:"stream_options,omitempty"`
	// ReasoningEffort (low|medium|high) steers reasoning models' effort on
	// the Chat Completions API (OpenAI o-series / gpt-5 family). Ignored by
	// non-reasoning models and gateways that don't know the field.
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
	// PromptCacheKey is the shared cache-routing key (base.py:3842-3885,
	// #42415): a top-level field on both the Chat Completions and Responses
	// APIs, set via WithPromptCacheKey or injected per-request by the
	// OpenAIPromptCachingMiddleware through bind model settings.
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
}

// chatStreamOptions is the Chat Completions stream_options object.
type chatStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// chatToolDef is the Chat Completions tools entry: the function descriptor
// is NESTED under "function", unlike the Responses API's flat toolSpec.
// OpenAI-compatible gateways (DeepSeek and friends) reject the flat shape
// with "missing field `function`".
type chatToolDef struct {
	Type     string           `json:"type"`
	Function chatFunctionSpec `json:"function"`
	// Raw carries a provider-native tool spec (BuiltinTool / CustomTool,
	// bound verbatim the way Python's CC payload sends bound tool dicts
	// as-is) or the extras filtered from a function tool's extras map;
	// MarshalJSON folds it into the wire object.
	Raw map[string]any `json:"-"`
}

// MarshalJSON encodes the typed shape and folds Raw's keys in. A Raw-only
// entry with an empty Type encodes verbatim (builtin and custom tools);
// function tools merge passthrough extras (defer_loading, async) next to
// the nested descriptor — Python's bind_tools extras loop (base.py:2662-
// 2670) lands them top-level on the bound dict, which the CC payload sends
// unchanged.
func (d chatToolDef) MarshalJSON() ([]byte, error) {
	if d.Type == "" && len(d.Raw) > 0 {
		return json.Marshal(d.Raw)
	}
	type alias chatToolDef
	encoded, err := json.Marshal(alias(d))
	if err != nil {
		return nil, err
	}
	if len(d.Raw) == 0 {
		return encoded, nil
	}
	var base map[string]any
	if err := json.Unmarshal(encoded, &base); err != nil {
		return nil, err
	}
	maps.Copy(base, d.Raw)
	return json.Marshal(base)
}

type chatFunctionSpec struct {
	Name        string        `json:"name"`
	Description string        `json:"description,omitempty"`
	Parameters  schema.Schema `json:"parameters,omitempty"`
	// Strict is emitted only when a bound response_format forces it
	// (base.py:2653-2658).
	Strict *bool `json:"strict,omitempty"`
}

type chatMessage struct {
	Role string `json:"role"`
	// Content is a bare string for plain messages or a []any of structured
	// content parts (text/image_url/input_audio) for multimodal human
	// messages.
	Content    any            `json:"content,omitempty"`
	Name       string         `json:"name,omitempty"`
	ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	// Reasoning / ReasoningDetails replay the assistant message's reasoning
	// kwargs onto the wire under the WithReasoningReplay opt-in, mirroring
	// langchain_openrouter._convert_message_to_dict's assistant branch
	// (chat_models.py:1320-1329): `reasoning` from
	// additional_kwargs["reasoning_content"], `reasoning_details` from
	// additional_kwargs["reasoning_details"] after merge
	// (_merge_reasoning_details) and ephemeral-id strip
	// (_strip_ephemeral_reasoning_ids). Always empty without the opt-in — the
	// generic ChatOpenAI request never sends these fields.
	Reasoning        string `json:"reasoning,omitempty"`
	ReasoningDetails []any  `json:"reasoning_details,omitempty"`
}

type chatToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function chatFunction `json:"function"`
}

type chatFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatCompletionsResponse struct {
	ID      string                  `json:"id"`
	Model   string                  `json:"model"`
	Choices []chatCompletionsChoice `json:"choices"`
	Usage   chatUsage               `json:"usage"`
	// ServiceTier rides the response and drives the tier-prefixed usage
	// detail keys (base.py:4729-4756).
	ServiceTier string `json:"service_tier,omitempty"`
	// SystemFingerprint surfaces on the assembled message's response_metadata
	// (llm_output, base.py:2231-2236).
	SystemFingerprint string `json:"system_fingerprint,omitempty"`
}

// chatUsage models the Chat Completions usage object. The official API spells
// the counts prompt_tokens/completion_tokens; the Responses-style
// input_tokens/output_tokens spellings (emitted by this repo's CC test fakes
// and some OpenAI-compatible gateways) are accepted as fallbacks so either
// spelling parses. toUsagePayload normalizes the winner into the
// Responses-shaped usagePayload the shared toMessage path consumes.
type chatUsage struct {
	PromptTokens            int                    `json:"prompt_tokens"`
	CompletionTokens        int                    `json:"completion_tokens"`
	TotalTokens             int                    `json:"total_tokens"`
	InputTokens             int                    `json:"input_tokens"`
	OutputTokens            int                    `json:"output_tokens"`
	PromptTokensDetails     *chatPromptDetails     `json:"prompt_tokens_details"`
	CompletionTokensDetails *chatCompletionDetails `json:"completion_tokens_details"`
	InputTokensDetails      *inputTokensDetails    `json:"input_tokens_details"`
	OutputTokensDetails     *outputTokensDetails   `json:"output_tokens_details"`
}

type chatPromptDetails struct {
	CachedTokens     int `json:"cached_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
	AudioTokens      int `json:"audio_tokens"`
}

type chatCompletionDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
	AudioTokens     int `json:"audio_tokens"`
}

// toUsagePayload normalizes either field spelling into usagePayload.
func (u chatUsage) toUsagePayload() usagePayload {
	input, inputDetails := u.PromptTokens, any(u.PromptTokensDetails)
	if input == 0 && u.InputTokens != 0 {
		input, inputDetails = u.InputTokens, u.InputTokensDetails
	}
	output, outputDetails := u.CompletionTokens, any(u.CompletionTokensDetails)
	if output == 0 && u.OutputTokens != 0 {
		output, outputDetails = u.OutputTokens, u.OutputTokensDetails
	}
	out := usagePayload{
		InputTokens:  input,
		OutputTokens: output,
		TotalTokens:  u.TotalTokens,
	}
	switch d := inputDetails.(type) {
	case *chatPromptDetails:
		if d != nil {
			out.InputTokensDetails = &inputTokensDetails{
				CachedTokens:     d.CachedTokens,
				CacheWriteTokens: d.CacheWriteTokens,
				AudioTokens:      d.AudioTokens,
			}
		}
	case *inputTokensDetails:
		if d != nil {
			out.InputTokensDetails = d
		}
	}
	switch d := outputDetails.(type) {
	case *chatCompletionDetails:
		if d != nil {
			out.OutputTokensDetails = &outputTokensDetails{
				ReasoningTokens: d.ReasoningTokens,
				AudioTokens:     d.AudioTokens,
			}
		}
	case *outputTokensDetails:
		if d != nil {
			out.OutputTokensDetails = d
		}
	}
	return out
}

// toUsageMetadata converts the Chat Completions usage object directly,
// mirroring Python's _create_usage_metadata (base.py:4720-4767): unlike the
// Responses mapping it reads audio tokens on both sides, and a priority/flex
// service_tier renames the detail keys with the tier prefix plus a tier
// remainder count.
func (u chatUsage) toUsageMetadata(serviceTier string) messages.UsageMetadata {
	input, inputDetails := u.PromptTokens, any(u.PromptTokensDetails)
	if input == 0 && u.InputTokens != 0 {
		input, inputDetails = u.InputTokens, u.InputTokensDetails
	}
	output, outputDetails := u.CompletionTokens, any(u.CompletionTokensDetails)
	if output == 0 && u.OutputTokens != 0 {
		output, outputDetails = u.OutputTokens, u.OutputTokensDetails
	}
	total := u.TotalTokens
	if total == 0 {
		total = input + output
	}
	md := messages.UsageMetadata{
		InputTokens:  input,
		OutputTokens: output,
		TotalTokens:  total,
	}
	prefix, tiered := serviceTierPrefix(serviceTier)
	var inCached, inCacheWrite, inAudio int
	switch d := inputDetails.(type) {
	case *chatPromptDetails:
		if d != nil {
			inCached, inCacheWrite, inAudio = d.CachedTokens, d.CacheWriteTokens, d.AudioTokens
		}
	case *inputTokensDetails:
		if d != nil {
			inCached, inCacheWrite, inAudio = d.CachedTokens, d.CacheWriteTokens, d.AudioTokens
		}
	}
	if inputDetails != nil {
		md.InputTokenDetails = &messages.InputTokenDetails{Audio: inAudio}
		if tiered {
			md.InputTokenDetails.Extras = map[string]any{
				prefix + "cache_read":     inCached,
				prefix + "cache_creation": inCacheWrite,
				serviceTier:               input - inCached,
			}
		} else {
			md.InputTokenDetails.CacheRead = inCached
			md.InputTokenDetails.CacheCreation = inCacheWrite
		}
	}
	var outReasoning, outAudio int
	switch d := outputDetails.(type) {
	case *chatCompletionDetails:
		if d != nil {
			outReasoning, outAudio = d.ReasoningTokens, d.AudioTokens
		}
	case *outputTokensDetails:
		if d != nil {
			outReasoning, outAudio = d.ReasoningTokens, d.AudioTokens
		}
	}
	if outputDetails != nil {
		md.OutputTokenDetails = &messages.OutputTokenDetails{Audio: outAudio}
		if tiered {
			md.OutputTokenDetails.Extras = map[string]any{
				prefix + "reasoning": outReasoning,
				serviceTier:          output - outReasoning,
			}
		} else {
			md.OutputTokenDetails.Reasoning = outReasoning
		}
	}
	return md
}

// isZero reports whether the usage object carries no data at all, so streams
// can skip yielding a usage chunk when the payload has none.
func (u chatUsage) isZero() bool {
	return u == chatUsage{}
}

type chatCompletionsChoice struct {
	Message      chatCompletionsMessage `json:"message"`
	FinishReason string                 `json:"finish_reason,omitempty"`
	// Logprobs rides the choice into response_metadata via generation_info
	// (base.py:2217-2218).
	Logprobs any `json:"logprobs,omitempty"`
}

type chatCompletionsMessage struct {
	Role      string         `json:"role"`
	Content   string         `json:"content"`
	ToolCalls []chatToolCall `json:"tool_calls,omitempty"`
	Refusal   string         `json:"refusal"`
	// ReasoningContent is the chain-of-thought text DeepSeek-style gateways
	// attach to the assistant message; Reasoning is OpenRouter's spelling of
	// the same field. Parsed for the provider-specific additional_kwargs
	// surfacing (WithReasoningContentKwargs); the generic conversion drops
	// them (base.py:7-11). Pointers keep "present but empty" distinct from
	// absent — Python's presence checks (hasattr / .get() is not None) key on
	// the field existing, not its value.
	ReasoningContent *string `json:"reasoning_content,omitempty"`
	Reasoning        *string `json:"reasoning,omitempty"`
	// ReasoningDetails is OpenRouter's structured reasoning metadata array
	// (reasoning.text / reasoning.signature fragments, thought signatures).
	// Parsed only under the WithReasoningDetailsKwargs opt-in; the generic
	// conversion and deepseek's contract drop it
	// (langchain_openrouter._convert_dict_to_message truthy-gates the field,
	// chat_models.py:1366-1369).
	ReasoningDetails []any `json:"reasoning_details,omitempty"`
}

// reasoningKwargs mirrors langchain_deepseek.ChatDeepSeek's
// _create_chat_result reasoning handling (chat_models.py:435-448):
// choices[0].message.reasoning_content wins whenever the key rode the wire
// (any value); the OpenRouter fallback (model_extra "reasoning") surfaces
// only when truthy. Both land under the "reasoning_content" key.
// includeDetails additionally surfaces the OpenRouter reasoning_details
// array under "reasoning_details" (truthy-gated — an empty array does not
// surface, mirroring Python's `if reasoning_details := ...`), the
// langchain_openrouter._convert_dict_to_message shape (chat_models.py:
// 1366-1369); deepseek keeps its capture-text-only contract with false.
func (r chatCompletionsResponse) reasoningKwargs(includeDetails bool) map[string]any {
	if len(r.Choices) == 0 {
		return nil
	}
	msg := r.Choices[0].Message
	var kwargs map[string]any
	if msg.ReasoningContent != nil {
		kwargs = map[string]any{"reasoning_content": *msg.ReasoningContent}
	} else if msg.Reasoning != nil && *msg.Reasoning != "" {
		kwargs = map[string]any{"reasoning_content": *msg.Reasoning}
	}
	if includeDetails && len(msg.ReasoningDetails) > 0 {
		if kwargs == nil {
			kwargs = map[string]any{}
		}
		kwargs["reasoning_details"] = msg.ReasoningDetails
	}
	return kwargs
}

func (m ChatModel) buildChatCompletionsRequest(input []messages.Message) (chatCompletionsRequest, error) {
	// Python rewrites system messages to the developer role for o-series
	// models (base.py:3960-3963).
	oSeries, _ := regexp.MatchString(`^o\d`, m.config.Model)
	payload := chatCompletionsRequest{
		Model:    m.config.Model,
		Messages: make([]chatMessage, 0, len(input)),
		Tools:    make([]chatToolDef, 0, len(m.boundTools)),
	}
	if m.config.Temperature != nil {
		payload.Temperature = m.config.Temperature
	}
	if m.config.MaxTokens != nil {
		payload.MaxCompletionTokens = m.config.MaxTokens
	}
	payload.TopP = m.topP
	payload.Stop = m.stop
	payload.Seed = m.seed
	payload.PresencePenalty = m.presencePenalty
	payload.FrequencyPenalty = m.frequencyPenalty
	payload.LogitBias = m.logitBias
	payload.N = m.n
	payload.Logprobs = m.logprobs
	payload.TopLogprobs = m.topLogprobs
	if m.reasoningEffort != "" {
		payload.ReasoningEffort = m.reasoningEffort
	}
	if m.toolChoice != nil {
		payload.ToolChoice = m.toolChoice.value
	}
	if m.parallelToolCalls != nil {
		payload.ParallelToolCalls = m.parallelToolCalls
	}
	if key, ok := m.PromptCacheKey(); ok {
		payload.PromptCacheKey = key
	}
	// Same precedence as the Responses builder (buildRequest): a
	// structuredOutput binding (InvokeStructured / WithStructuredOutput) wins
	// over a raw responseFormat dict. On the wire the json_schema config takes
	// the CC-native nested form
	// {"type":"json_schema","json_schema":{name,schema,strict}}. Strict
	// serialization splits by channel, mirroring
	// _convert_to_openai_response_format (base.py:4595-4611) over
	// convert_to_openai_function (function_calling.py:480-488):
	//
	//   - the legacy WithStructuredOutput(bool) channel keeps the historical
	//     shape — strict:true written, false omitted;
	//   - the tri-state WithStructuredOutputStrict channel serializes every
	//     state explicitly: a non-nil StrictExplicit as-is, a nil hint
	//     (Python strict=None) as strict:false — Python resolves None →
	//     False before building the response_format (base.py:4604-4611).
	//
	// name is omitted when empty (an explicit "name":"" is rejected by the
	// API). json_mode / raw dicts ({"type":"json_object"}, ...) pass through
	// verbatim.
	if m.structuredOutput != nil {
		jsonSchema := map[string]any{
			"schema": m.structuredOutput.Schema,
		}
		if m.structuredOutput.Name != "" {
			jsonSchema["name"] = m.structuredOutput.Name
		}
		if m.structuredOutput.StrictFromConfigurer {
			explicit := false
			if m.structuredOutput.StrictExplicit != nil {
				explicit = *m.structuredOutput.StrictExplicit
			}
			jsonSchema["strict"] = explicit
		} else if m.structuredOutput.Strict {
			jsonSchema["strict"] = true
		}
		payload.ResponseFormat = map[string]any{
			"type":        "json_schema",
			"json_schema": jsonSchema,
		}
	} else if m.responseFormat != nil {
		payload.ResponseFormat = m.responseFormat
	}

	for _, message := range input {
		cm := chatMessage{Content: message.Content, Name: message.Name}
		switch message.Role {
		case messages.RoleSystem:
			cm.Role = "system"
			if oSeries {
				cm.Role = "developer"
			}
		case messages.RoleHuman:
			cm.Role = "user"
			// Structured content blocks become Chat Completions content
			// parts; plain text keeps a bare string content.
			if len(message.ContentBlocks) > 0 {
				parts, err := chatContentParts(message.ContentBlocks)
				if err != nil {
					return chatCompletionsRequest{}, err
				}
				cm.Content = parts
			}
		case messages.RoleAI:
			cm.Role = "assistant"
			// Refusal replay mirrors the content-parts shape of upstream
			// _convert_from_v1_to_chat_completions (_compat.py:179-184): when an
			// AI message carries a non-empty refusal block, Content changes from
			// a plain string to a parts list.
			var refusalParts []any
			for _, block := range message.ContentBlocks {
				if rb, ok := block.(messages.RefusalBlock); ok && rb.Refusal != "" {
					refusalParts = append(refusalParts, map[string]any{"type": "refusal", "refusal": rb.Refusal})
				}
			}
			if refusal, ok := message.AdditionalKwargs["refusal"].(string); ok && refusal != "" && len(refusalParts) == 0 {
				refusalParts = append(refusalParts, map[string]any{"type": "refusal", "refusal": refusal})
			}
			if len(refusalParts) > 0 {
				parts := make([]any, 0, 1+len(refusalParts))
				if message.Content != "" {
					parts = append(parts, map[string]any{"type": "text", "text": message.Content})
				}
				parts = append(parts, refusalParts...)
				cm.Content = parts
			}
			for _, tc := range message.ToolCalls {
				argsJSON, _ := json.Marshal(tc.Args)
				cm.ToolCalls = append(cm.ToolCalls, chatToolCall{
					ID:       tc.ID,
					Type:     "function",
					Function: chatFunction{Name: tc.Name, Arguments: string(argsJSON)},
				})
			}
			// Outbound reasoning replay (WithReasoningReplay), mirroring
			// langchain_openrouter._convert_message_to_dict's assistant branch
			// (chat_models.py:1366-1369): additional_kwargs["reasoning_content"]
			// serializes as the wire `reasoning` field and
			// additional_kwargs["reasoning_details"] as `reasoning_details`,
			// the latter merged to undo streaming fragmentation
			// (_merge_reasoning_details) and stripped of OpenAI Responses
			// `rs_*` item ids (_strip_ephemeral_reasoning_ids) — unmerged
			// fragments make the provider reject the next turn with
			// BadRequestResponseError (`Invalid signature`). Assistant
			// messages only, like Python; without the opt-in the kwargs stay
			// message-local and never reach the wire. Python serializes a
			// present-but-empty details list verbatim; here omitempty drops
			// it — unreachable in practice because the inbound capture is
			// truthy-gated.
			if m.reasoningReplay {
				if reasoning, ok := message.AdditionalKwargs["reasoning_content"].(string); ok {
					cm.Reasoning = reasoning
				}
				if details, ok := message.AdditionalKwargs["reasoning_details"].([]any); ok {
					if stripped, ok := stripEphemeralReasoningIDs(mergeReasoningDetails(details)).([]any); ok {
						cm.ReasoningDetails = stripped
					}
				}
			}
		case messages.RoleTool:
			cm.Role = "tool"
			cm.ToolCallID = message.ToolCallID
		}
		payload.Messages = append(payload.Messages, cm)
	}

	// Binding a response_format forces strict=True on every Chat Completions
	// tool spec (base.py:2653-2658). The strict flag rides converted function
	// tools only: dict pass-throughs (builtin tools) and custom tools bypass
	// convert_to_openai_tool's strict kwarg entirely (function_calling.py:
	// 558-572), so Python never forces strict on them either.
	forcedStrict := m.structuredOutput != nil || m.responseFormat != nil
	for _, tool := range m.boundTools {
		switch t := tool.(type) {
		case BuiltinTool:
			// Python's CC payload sends bound tool dicts as-is; builtin
			// specs (including CC-shaped function dicts) ride verbatim.
			payload.Tools = append(payload.Tools, chatToolDef{Raw: t.spec})
			continue
		case CustomTool:
			raw := map[string]any{
				"type":        "custom",
				"name":        t.Name(),
				"description": t.Description(),
			}
			if len(t.format) > 0 {
				raw["format"] = t.format
			}
			payload.Tools = append(payload.Tools, chatToolDef{Raw: raw})
			continue
		}
		spec := chatFunctionSpec{
			Name:        tool.Name(),
			Description: tool.Description(),
			Parameters:  tool.ArgsSchema(),
		}
		if m.toolStrict != nil {
			// The bind_tools strict tri-state (BindToolsWithOptions):
			// convert_to_openai_tool writes strict only when the hint is not
			// None (function_calling.py:480-488), so nil keeps the field
			// omitted and a non-nil hint lands verbatim — including beating
			// the response_format forcing below (base.py:2716-2718 skips the
			// forcing when strict is explicitly False).
			spec.Strict = m.toolStrict
		} else if forcedStrict {
			spec.Strict = ptr(true)
		}
		payload.Tools = append(payload.Tools, chatToolDef{
			Type:     "function",
			Function: spec,
			Raw:      passthroughExtras(tool),
		})
	}
	if len(payload.Tools) == 0 {
		payload.Tools = nil
	}
	return payload, nil
}

func (m ChatModel) createChatCompletionsResponse(ctx context.Context, input []messages.Message) (responsePayload, error) {
	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	defer cancel()
	request, err := m.buildChatCompletionsRequest(input)
	if err != nil {
		return responsePayload{}, err
	}
	resp, err := postJSON[chatCompletionsResponse](ctx, m.config, "/chat/completions", request)
	if err != nil {
		return responsePayload{}, err
	}
	payload := resp.toResponsesPayload()
	if m.reasoningContentKwargs || m.reasoningDetailsKwargs {
		payload.ReasoningKwargs = resp.reasoningKwargs(m.reasoningDetailsKwargs)
	}
	return payload, nil
}

// toResponsesPayload converts a Chat Completions response into the
// Responses-shaped responsePayload so the shared `toMessage` path is reused.
func (r chatCompletionsResponse) toResponsesPayload() responsePayload {
	out := responsePayload{
		ID: r.ID, Model: r.Model, Usage: r.Usage.toUsagePayload(),
		ServiceTier: r.ServiceTier, SystemFingerprint: r.SystemFingerprint,
		Source: payloadSourceChatCompletions,
	}
	// Python's llm_output keeps the raw usage dict (base.py:2231); marshal
	// the wire-shaped usage back to a map so the assembled message can carry
	// it verbatim.
	if !r.Usage.isZero() {
		if encoded, err := json.Marshal(r.Usage); err == nil {
			var raw map[string]any
			if json.Unmarshal(encoded, &raw) == nil {
				out.RawUsage = raw
			}
		}
	}
	if len(r.Choices) > 0 && r.Choices[0].Logprobs != nil {
		out.ChoiceLogprobs = r.Choices[0].Logprobs
	}
	if len(r.Choices) == 0 {
		return out
	}
	// The raw finish_reason rides through normalization for toMessage's
	// shared finish fields (#41926).
	out.FinishReason = r.Choices[0].FinishReason
	msg := r.Choices[0].Message
	if msg.Content != "" {
		out.Output = append(out.Output, outputItem{
			Type:    "message",
			Role:    "assistant",
			Content: []contentOutput{{Type: "output_text", Text: msg.Content}},
		})
	}
	for _, tc := range msg.ToolCalls {
		out.Output = append(out.Output, outputItem{
			Type:      "function_call",
			CallID:    tc.ID,
			Name:      tc.Function.Name,
			Arguments: tc.Function.Arguments,
		})
	}
	if msg.Refusal != "" {
		out.Output = append(out.Output, outputItem{
			Type:    "message",
			Role:    "assistant",
			Content: []contentOutput{{Type: "refusal", Refusal: msg.Refusal}},
		})
	}
	return out
}
