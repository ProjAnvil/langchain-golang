package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/httpclient"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/streamevents"
)

// Chat Completions streaming. The Chat Completions API streams newline-
// delimited SSE `data:` events whose `choices[0].delta` carries incremental
// `content` and `tool_calls` fields.

func (m ChatModel) createChatCompletionsStream(
	ctx context.Context,
	input []messages.Message,
	cfg runnables.Config,
) (*chatCompletionsStream, error) {
	requestPayload, err := m.buildChatCompletionsRequest(input)
	if err != nil {
		return nil, err
	}
	requestPayload.Stream = true
	// Opt into streaming usage accounting (Python's stream_usage): the API
	// then appends a final choices-less chunk carrying usage, which next()
	// turns into a usage-only message chunk. Python defaults stream_usage on
	// only when no custom base URL/client is configured (base.py:1489-1508),
	// with Azure endpoints always opting in (base.py:1917-1934's fallback);
	// WithStreamUsage overrides either way.
	if m.shouldStreamUsage() {
		requestPayload.StreamOptions = &chatStreamOptions{IncludeUsage: true}
	}

	body, err := json.Marshal(requestPayload)
	if err != nil {
		return nil, err
	}

	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		strings.TrimRight(m.config.BaseURL, "/")+"/chat/completions",
		bytes.NewReader(body),
	)
	if err != nil {
		cancel()
		return nil, err
	}
	configureRequest(req, m.config)

	client := m.config.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := doStreamOpen(client, req, cancel, m.streamChunkTimeout, m.config.Model)
	if err != nil {
		cancel()
		return nil, wrapStreamOpenError(err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		cancel()
		return nil, httpclient.ResponseError(providerName, "/chat/completions", resp)
	}

	return &chatCompletionsStream{
		ctx:                 ctx,
		cancel:              cancel,
		body:                resp.Body,
		scanner:             bufio.NewScanner(resp.Body),
		cfg:                 cfg,
		input:               input,
		toolCalls:           make(map[int]*streamToolCall),
		chunkTimeout:        m.streamChunkTimeout,
		model:               m.config.Model,
		reasoning:           m.reasoningContentKwargs,
		reasoningDetails:    m.reasoningDetailsKwargs,
		requireFinishSignal: m.RequiresFinishSignal(),
		className:           "ChatOpenAI",
	}, nil
}

type chatCompletionsStream struct {
	ctx     context.Context
	cancel  context.CancelFunc
	body    io.Closer
	scanner *bufio.Scanner
	cfg     runnables.Config
	// input snapshots the model input so chat_model_error carries it
	// (#41820): Python's _send_error reports data["input"] for failed runs.
	input          []messages.Message
	done           bool
	toolCalls      map[int]*streamToolCall
	chunkTimeout   time.Duration
	model          string
	chunksReceived int
	// refusal accumulates the delta.refusal slices as a signal only —
	// Python never surfaces the text on the Chat Completions chunk stream;
	// it just feeds the normalized-finish-reason correction
	// (_StreamFinishTracker, base.py:5619-5642).
	refusal string
	// reasoning opts into the provider-specific reasoning surfacing
	// (WithReasoningContentKwargs), mirroring langchain_deepseek's
	// _convert_chunk_to_generation_chunk override (chat_models.py:470-487).
	reasoning bool
	// reasoningDetails opts into the OpenRouter reasoning_details surfacing
	// (WithReasoningDetailsKwargs), mirroring
	// langchain_openrouter._convert_chunk_to_message_chunk
	// (chat_models.py:1453-1456); each delta's slice rides its chunk and the
	// aggregate list-concatenates like Python's chunk __add__.
	reasoningDetails bool
	// aggregate state mirrors Python's merge_chat_generation_chunks (the
	// on_llm_end payload, chat_models.py:921-927): content concatenates,
	// usage sums, metadata/kwargs merge — tool calls assemble from the
	// sticky map in index order.
	aggContent  string
	aggUsage    messages.UsageMetadata
	aggMetadata map[string]any
	aggKwargs   map[string]any
	// requireFinishSignal mirrors the resolved Python
	// _requires_finish_signal (#42351): when true, a stream that ends without
	// any chunk carrying a finish field raises IncompleteStreamError instead
	// of returning the truncated reply as complete.
	requireFinishSignal bool
	// className is the Python class name used in the per-model error text
	// (_incomplete_stream_error): "ChatOpenAI" here, "AzureChatOpenAI" on the
	// Azure path.
	className string
	// finishSignalSeen records whether any delivered chunk carried a finish
	// signal (finish_reason / normalized_finish_reason / finish_state);
	// checked at the stream-end raise sites.
	finishSignalSeen bool
	guard            chunkTimeoutGuard
}

// accumulate folds one emitted chunk into the stream-end aggregate
// (merge_chat_generation_chunks parity). Tool slices already feed the sticky
// toolCalls map the aggregate derives calls from. reasoning_details
// list-concatenates ahead of the generic merge (Python merge_dicts routes
// list values through merge_lists — the AIMessageChunk.__add__ behavior —
// while core's MergeDicts would replace the slice), without mutating the
// chunk's kwargs map.
func (s *chatCompletionsStream) accumulate(chunk messages.Message) {
	s.aggContent += chunk.Content
	s.aggUsage = messages.AddUsage(s.aggUsage, chunk.UsageMetadata)
	if len(chunk.ResponseMetadata) > 0 {
		s.aggMetadata = messages.MergeDicts(s.aggMetadata, chunk.ResponseMetadata)
	}
	if len(chunk.AdditionalKwargs) > 0 {
		if details, ok := chunk.AdditionalKwargs["reasoning_details"].([]any); ok {
			kwargs := make(map[string]any, len(chunk.AdditionalKwargs))
			maps.Copy(kwargs, chunk.AdditionalKwargs)
			delete(kwargs, "reasoning_details")
			s.aggKwargs = messages.MergeDicts(s.aggKwargs, kwargs)
			existing, _ := s.aggKwargs["reasoning_details"].([]any)
			merged := make([]any, 0, len(existing)+len(details))
			merged = append(merged, existing...)
			merged = append(merged, details...)
			s.aggKwargs["reasoning_details"] = merged
			return
		}
		s.aggKwargs = messages.MergeDicts(s.aggKwargs, chunk.AdditionalKwargs)
	}
}

// aggregate assembles the merged chunk for the stream-end event.
func (s *chatCompletionsStream) aggregate() messages.Message {
	out := messages.AI(s.aggContent)
	out.UsageMetadata = s.aggUsage
	out.ResponseMetadata = s.aggMetadata
	out.AdditionalKwargs = s.aggKwargs
	for _, i := range slices.Sorted(maps.Keys(s.toolCalls)) {
		call := s.toolCalls[i]
		if toolCall, ok := call.toToolCall(); ok {
			out.ToolCalls = append(out.ToolCalls, toolCall)
		} else {
			out.InvalidToolCalls = append(out.InvalidToolCalls, messages.InvalidToolCall{
				ID: call.ID, Name: call.Name, Args: call.Arguments,
				Err: "Failed to parse tool call arguments as JSON",
			})
		}
	}
	return out
}

// Next arms the per-chunk timeout (stream_chunk_timeout, spec 4.6) around the
// underlying scan and converts a fire into StreamChunkTimeoutError.
func (s *chatCompletionsStream) Next(ctx context.Context) (messages.Message, bool, error) {
	timer := s.guard.arm(s.chunkTimeout, s.cancel)
	if timer != nil {
		defer timer.Stop()
	}
	chunk, ok, err := s.next(ctx)
	if err == nil && ok {
		s.chunksReceived++
		if !s.finishSignalSeen && streamevents.HasFinishSignal(chunk.ResponseMetadata) {
			s.finishSignalSeen = true
		}
		return chunk, true, nil
	}
	if !ok && s.guard.fired.Load() {
		s.done = true
		err = s.guard.timeoutError(s.chunkTimeout, s.model, s.chunksReceived)
		return messages.Message{}, false, err
	}
	return chunk, ok, err
}

// checkFinishSignalAtEnd raises IncompleteStreamError when the stream ended
// without a finish signal and one was required (#42321): consumers have
// already seen the content chunks, so the error surfaces after the partial
// reply (Python _raise_if_stream_incomplete merges the chunks into the
// error's raw_message, chat_models.py:623-632). A truly empty stream keeps
// the existing behavior (Python: `if not chunks` early return).
func (s *chatCompletionsStream) checkFinishSignalAtEnd(ctx context.Context) error {
	if !s.requireFinishSignal || s.chunksReceived == 0 || s.finishSignalSeen {
		return nil
	}
	aggregate := s.aggregate()
	err := lcerrors.NewIncompleteStreamError(s.className, &aggregate)
	s.done = true
	_ = emit(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
	return err
}

func (s *chatCompletionsStream) next(ctx context.Context) (messages.Message, bool, error) {
	for {
		if s.done {
			return messages.Message{}, false, nil
		}
		if err := ctx.Err(); err != nil {
			// End the run when an outside cancellation cuts the stream
			// (#42294): the error event carries the cancellation so tracers
			// classify the run as cancelled instead of leaving it pending.
			_ = emit(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
			return messages.Message{}, false, err
		}
		if !s.scanner.Scan() {
			if err := s.scanner.Err(); err != nil {
				return messages.Message{}, false, err
			}
			s.done = true
			// The body ended before [DONE]: when a finish signal is required,
			// an unterminated stream raises after the delivered chunks
			// (#42321).
			if err := s.checkFinishSignalAtEnd(ctx); err != nil {
				return messages.Message{}, false, err
			}
			_ = emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, nil, nil)
			return messages.Message{}, false, nil
		}

		line := s.scanner.Text()
		if line == "" {
			continue
		}
		rest, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		data := strings.TrimSpace(rest)
		if data == "[DONE]" {
			// Python parity: [DONE] is silent on the chunk stream — finish
			// fields already rode their arriving chunk, and the aggregated
			// message goes to the stream-end event (on_llm_end carries the
			// merged chunk, chat_models.py:921-927). A [DONE] without any
			// delivered finish field raises when one is required (#42321).
			if err := s.checkFinishSignalAtEnd(ctx); err != nil {
				return messages.Message{}, false, err
			}
			s.done = true
			_ = emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, s.aggregate(), nil)
			return messages.Message{}, false, nil
		}

		var event chatCompletionsStreamEvent
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return messages.Message{}, false, fmt.Errorf("decode openai chat completions stream event: %w", err)
		}
		// Usage rides any chunk, not only the choices-less tail: GLM/DeepSeek
		// gateways attach it to the finish_reason-bearing choice chunk, and
		// Python reads it either way (base.py:1686-1697, 1739-1740).
		var usageMetadata messages.UsageMetadata
		if usage := event.Usage; usage != nil && !usage.isZero() {
			usageMetadata = usage.toUsageMetadata(event.ServiceTier)
		}
		if len(event.Choices) == 0 {
			// An in-band error event is a terminal failure, classified
			// per #41952 (base.py:777-783): a transient server-error
			// code/type is retryable.
			if event.Error != nil {
				err := chatCompletionsStreamError(*event.Error)
				_ = emit(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
				return messages.Message{}, false, err
			}
			// Python yields an empty chunk for every choices-less chunk,
			// usage or not (base.py:1698-1714) — keepalive chunks included.
			chunk := messages.AI("")
			chunk.UsageMetadata = usageMetadata
			s.accumulate(chunk)
			if err := emitStream(ctx, s.cfg, chunk); err != nil {
				return messages.Message{}, false, err
			}
			return chunk, true, nil
		}
		delta := event.Choices[0].Delta
		s.refusal += delta.Refusal

		// reasoning_content / reasoning are NOT extracted or preserved on the
		// generic path (base.py:7-11 module docstring): the delta falls
		// through like any other unrecognized field. Provider-specific
		// packages opt in (langchain_deepseek's subclass override); the Go
		// stand-in is WithReasoningContentKwargs, applied below.

		// One delta carrying content AND tool slices yields ONE chunk with
		// both, mirroring _convert_delta_to_message_chunk (base.py:599-604);
		// dropping the tool slices here lost tool calls outright.
		var toolChunkBlocks []messages.ContentBlock
		for _, tc := range delta.ToolCalls {
			call := s.toolCalls[tc.Index]
			if call == nil {
				call = &streamToolCall{}
				s.toolCalls[tc.Index] = call
			}
			// Sticky first-wins, mirroring Python core's
			// _merge_chunk_into_store: id/name are only set when not
			// already present, so a later slice for the same index
			// repeating a (different) id/name cannot overwrite the
			// first-seen values. Args concatenate as before.
			if tc.ID != "" && call.ID == "" {
				call.ID = tc.ID
			}
			if tc.Function.Name != "" && call.Name == "" {
				call.Name = tc.Function.Name
			}
			call.Arguments += tc.Function.Arguments
			// Forward each args slice as it arrives (#41257): the chunk
			// carries only what the API sent on it — id/name on the call's
			// first slice, then args slices alone. Assembly is the
			// consumer's job (Python streams tool_call_chunks only).
			toolChunkBlocks = append(toolChunkBlocks, messages.ToolCallChunkBlock{
				ID:    tc.ID,
				Name:  tc.Function.Name,
				Args:  tc.Function.Arguments,
				Index: tc.Index,
			})
		}
		chunk := messages.AI(delta.Content)
		chunk.ContentBlocks = toolChunkBlocks
		if usageMetadata != (messages.UsageMetadata{}) {
			chunk.UsageMetadata = usageMetadata
		}
		// Legacy function_call deltas merge into additional_kwargs
		// (base.py:576-580), with a null name normalized to "".
		if delta.FunctionCall != nil {
			chunk.AdditionalKwargs = map[string]any{"function_call": map[string]any{
				"name":      delta.FunctionCall.Name,
				"arguments": delta.FunctionCall.Arguments,
			}}
		}
		// Provider opt-in (WithReasoningContentKwargs, the stand-in for
		// langchain_deepseek's _convert_chunk_to_generation_chunk override,
		// chat_models.py:470-487): each chunk carries its own reasoning slice
		// in additional_kwargs["reasoning_content"] — never a content block —
		// and the stream-end aggregate concatenates the slices (merge_dicts
		// sums strings). Applied after the function_call kwargs so the two
		// keys coexist on the same chunk like Python's super()+override pair.
		if s.reasoning {
			if value, present := reasoningDeltaValue(delta); present {
				if chunk.AdditionalKwargs == nil {
					chunk.AdditionalKwargs = map[string]any{}
				}
				chunk.AdditionalKwargs["reasoning_content"] = value
			}
		}
		// OpenRouter reasoning_details opt-in (WithReasoningDetailsKwargs, the
		// stand-in for langchain_openrouter._convert_chunk_to_message_chunk,
		// chat_models.py:1453-1456): each delta's details slice rides its own
		// chunk (truthy-gated, mirroring Python's
		// `if reasoning_details := ...`) and the stream-end aggregate
		// list-concatenates them like AIMessageChunk.__add__ (merge_lists —
		// streaming fragments carry float indexes, which merge_lists never
		// auto-merges, so accumulation is plain concatenation; the outbound
		// replay merges them back).
		if s.reasoningDetails && len(delta.ReasoningDetails) > 0 {
			if chunk.AdditionalKwargs == nil {
				chunk.AdditionalKwargs = map[string]any{}
			}
			chunk.AdditionalKwargs["reasoning_details"] = delta.ReasoningDetails
		}
		// Python stamps the provider on every choice-bearing chunk
		// (base.py:1742); downstream trim/provider logic keys on it.
		chunk.ResponseMetadata = map[string]any{"model_provider": providerName}
		// Finish fields ride the chunk that carried finish_reason
		// (base.py:1725-1737; CORE:867 surfaces generation_info on the
		// message), with the stream-observed corrections (_StreamFinishTracker,
		// base.py:5619-5642): a streamed tool call turns stop into tool_call,
		// a refusal delta wins over any normal stop.
		if finishReason := event.Choices[0].FinishReason; finishReason != "" {
			chunk.ResponseMetadata["finish_reason"] = finishReason
			for key, value := range chatFinishReasonFields(finishReason, len(s.toolCalls) > 0, s.refusal != "") {
				chunk.ResponseMetadata[key] = value
			}
			if event.Model != "" {
				chunk.ResponseMetadata["model_name"] = event.Model
			}
			if event.SystemFingerprint != "" {
				chunk.ResponseMetadata["system_fingerprint"] = event.SystemFingerprint
			}
			if event.ServiceTier != "" {
				chunk.ResponseMetadata["service_tier"] = event.ServiceTier
			}
		}
		if event.Choices[0].Logprobs != nil {
			chunk.ResponseMetadata["logprobs"] = event.Choices[0].Logprobs
		}
		s.accumulate(chunk)
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	}
}

func (s *chatCompletionsStream) Close() error {
	s.done = true
	s.cancel()
	return s.body.Close()
}

type chatCompletionsStreamEvent struct {
	Choices []chatCompletionsStreamChoice `json:"choices"`
	// Usage is set on the final choices-less chunk when the request opted in
	// via stream_options.include_usage, or rides any choice-bearing chunk
	// from GLM/DeepSeek-style gateways.
	Usage *chatUsage `json:"usage"`
	// Model / SystemFingerprint / ServiceTier ride the finish_reason-bearing
	// chunk and surface on its finish fields (base.py:1728-1733).
	Model             string `json:"model,omitempty"`
	SystemFingerprint string `json:"system_fingerprint,omitempty"`
	ServiceTier       string `json:"service_tier,omitempty"`
	// Error carries an in-band error event (the Chat Completions nested
	// shape), classified per #41952 instead of being dropped.
	Error *streamError `json:"error,omitempty"`
}

type chatCompletionsStreamChoice struct {
	Delta        chatCompletionsStreamDelta `json:"delta"`
	FinishReason string                     `json:"finish_reason,omitempty"`
	// Logprobs rides the choice and surfaces on the chunk's metadata
	// (base.py:1735-1737).
	Logprobs any `json:"logprobs,omitempty"`
}

type chatCompletionsStreamDelta struct {
	Content      string               `json:"content"`
	ToolCalls    []chatStreamToolCall `json:"tool_calls"`
	Refusal      string               `json:"refusal"`
	FunctionCall *chatFunction        `json:"function_call"`
	// ReasoningContent is the chain-of-thought delta on OpenAI-compatible
	// gateways that expose it (DeepSeek's reasoner models, GLM with thinking
	// enabled); Reasoning is OpenRouter's spelling of the same field. Parsed
	// for the provider-specific additional_kwargs surfacing
	// (WithReasoningContentKwargs); the generic conversion drops them
	// (base.py:7-11). Pointers keep "present but empty" distinct from absent
	// — Python's presence checks (.get(...) is not None) key on the field
	// existing, not its value.
	ReasoningContent *string `json:"reasoning_content"`
	Reasoning        *string `json:"reasoning"`
	// ReasoningDetails is OpenRouter's structured reasoning metadata array on
	// the delta; parsed only under the WithReasoningDetailsKwargs opt-in
	// (langchain_openrouter._convert_chunk_to_message_chunk,
	// chat_models.py:1453-1456); the generic conversion drops it.
	ReasoningDetails []any `json:"reasoning_details,omitempty"`
}

// reasoningDeltaValue extracts the reasoning slice one delta carries, with
// langchain_deepseek's precedence (chat_models.py:477-487): the
// reasoning_content key wins whenever it rode the delta (any value, empty
// string included); otherwise OpenRouter's reasoning spelling, also
// presence-based. The bool reports whether either key was present.
func reasoningDeltaValue(delta chatCompletionsStreamDelta) (string, bool) {
	if delta.ReasoningContent != nil {
		return *delta.ReasoningContent, true
	}
	if delta.Reasoning != nil {
		return *delta.Reasoning, true
	}
	return "", false
}

type chatStreamToolCall struct {
	Index    int          `json:"index"`
	ID       string       `json:"id"`
	Function chatFunction `json:"function"`
}
