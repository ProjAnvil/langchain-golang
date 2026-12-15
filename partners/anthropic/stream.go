package anthropic

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"strings"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/httpclient"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/streamevents"
	"github.com/projanvil/langchain-golang/partners/internal/providerutil"
)

func (m ChatModel) createMessageStream(
	ctx context.Context,
	input []messages.Message,
	cfg runnables.Config,
) (*messageStream, error) {
	requestPayload, err := m.buildRequest(input)
	if err != nil {
		return nil, err
	}
	requestPayload.Stream = true

	// Tool-change system turns require beta flags: merge them into the
	// anthropic-beta header and route to the beta endpoint, mirroring
	// createMessage (chat_models.py:2177-2190).
	requestConfig := m.configWithRequiredBetas(requestPayload.requiredBetas)

	body, err := json.Marshal(requestPayload)
	if err != nil {
		return nil, err
	}

	ctx, cancel := context.WithTimeout(ctx, requestConfig.Timeout)
	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		strings.TrimRight(requestConfig.BaseURL, "/")+messagesEndpoint(requestPayload.requiredBetas),
		bytes.NewReader(body),
	)
	if err != nil {
		cancel()
		return nil, err
	}
	setHeaders(req, requestConfig)

	client := requestConfig.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		cancel()
		return nil, lcerrors.WrapTransport(err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		cancel()
		return nil, httpclient.ResponseError(providerName, "/messages", resp)
	}

	// stream_usage defaults to true (Python ChatAnthropic's constructor
	// default, chat_models.py:996); WithStreamUsage(false) suppresses the
	// terminal usage-only chunk.
	streamUsage := true
	if v, ok := m.config.Extra[streamUsageKey].(bool); ok {
		streamUsage = v
	}

	// Python computes coerce_content_to_string per request (chat_models.py:
	// 2518-2524): plain-string text chunks only when no tools, documents, or
	// thinking ride the request and the model is not a fable/mythos variant;
	// structured requests stream index-carrying text blocks instead.
	coerceText := len(requestPayload.Tools) == 0 &&
		requestPayload.Thinking == nil &&
		!strings.HasPrefix(m.config.Model, "claude-fable-5") &&
		!strings.HasPrefix(m.config.Model, "claude-mythos-5-2") &&
		!inputHasDocumentBlocks(input)

	return &messageStream{
		ctx:                 ctx,
		cancel:              cancel,
		body:                resp.Body,
		scanner:             providerutil.NewSSEScanner(resp.Body),
		cfg:                 cfg,
		input:               input,
		streamUsage:         streamUsage,
		coerceText:          coerceText,
		textBlocks:          make(map[int]*streamTextBlock),
		toolBlocks:          make(map[int]*streamToolBlock),
		thinkingBlocks:      make(map[int]*streamThinkingBlock),
		requireFinishSignal: m.RequiresFinishSignal(),
		className:           "ChatAnthropic",
	}, nil
}

type messageStream struct {
	ctx     context.Context
	cancel  context.CancelFunc
	body    io.Closer
	scanner *bufio.Scanner
	cfg     runnables.Config
	// input snapshots the model input so chat_model_error carries it
	// (#41820): Python's _send_error reports data["input"] for failed runs.
	input       []messages.Message
	streamUsage bool
	// coerceText selects Python's coerce_content_to_string chunk shape
	// (plain strings vs index-carrying text blocks), computed per request.
	coerceText      bool
	done            bool
	eventName       string
	data            []string
	usage           usagePayload
	textBlocks      map[int]*streamTextBlock
	toolBlocks      map[int]*streamToolBlock
	thinkingBlocks  map[int]*streamThinkingBlock
	output          messages.Message
	protocolStarted bool
	// requireFinishSignal mirrors the resolved Python
	// _requires_finish_signal (#42365): when true, a stream whose body ends
	// without any message_delta stop_reason raises IncompleteStreamError
	// instead of returning the truncated reply as complete.
	requireFinishSignal bool
	// className is the Python class name used in the per-model error text
	// (_incomplete_stream_error).
	className string
	// chunksEmitted counts the chunks delivered through Next — Python's
	// _raise_if_stream_incomplete skips the check when no chunk arrived
	// (chat_models.py:623-625).
	chunksEmitted int
	// finishSignalSeen records whether any delivered chunk carried a finish
	// signal (finish_reason / normalized_finish_reason / finish_state): the
	// message_delta stop_reason chunk sets it, so a lost message_stop AFTER
	// message_delta does not raise.
	finishSignalSeen bool
}

type streamTextBlock struct {
	started bool
	text    string
}

type streamToolBlock struct {
	id        string
	name      string
	arguments string
	// started tracks whether the block's content-block-start skeleton has
	// been emitted (#41257): it goes out once, on first observation of the
	// block's index; input_json_delta slices carry only args from there on.
	started bool
}

// streamThinkingBlock accumulates an extended-thinking content block. Redacted
// thinking blocks carry opaque data instead of reasoning text/signature.
type streamThinkingBlock struct {
	text      string
	signature string
	redacted  bool
	data      string
	id        string
}

func (s *messageStream) Next(ctx context.Context) (messages.Message, bool, error) {
	for {
		if s.done {
			return messages.Message{}, false, nil
		}
		if err := ctx.Err(); err != nil {
			_ = s.emitError(ctx, err)
			return messages.Message{}, false, err
		}
		if !s.scanner.Scan() {
			if err := s.scanner.Err(); err != nil {
				_ = s.emitError(ctx, err)
				return messages.Message{}, false, err
			}
			s.done = true
			// The SSE body ended without message_stop: when a finish signal
			// is required, a truncated stream raises after the delivered
			// chunks (#42365). The message_delta stop_reason chunk is the
			// finish signal — a lost message_stop AFTER it loses nothing and
			// does not raise (Python _raise_if_stream_incomplete merges the
			// chunks into the error's raw_message, chat_models.py:623-632).
			// A body with no chunks at all keeps the existing behavior
			// (Python: `if not chunks` early return).
			if s.requireFinishSignal && s.chunksEmitted > 0 && !s.finishSignalSeen {
				partial := s.output
				err := lcerrors.NewIncompleteStreamError(s.className, &partial)
				_ = s.emitError(ctx, err)
				return messages.Message{}, false, err
			}
			if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, s.output, nil); err != nil {
				return messages.Message{}, false, err
			}
			return messages.Message{}, false, nil
		}

		line := s.scanner.Text()
		if line == "" {
			chunk, ok, err := s.consumeEvent(ctx)
			if err != nil || ok {
				if err == nil && ok {
					s.chunksEmitted++
					if !s.finishSignalSeen && streamevents.HasFinishSignal(chunk.ResponseMetadata) {
						s.finishSignalSeen = true
					}
				}
				return chunk, ok, err
			}
			continue
		}
		if rest, ok := strings.CutPrefix(line, "event:"); ok {
			s.eventName = strings.TrimSpace(rest)
			continue
		}
		if rest, ok := strings.CutPrefix(line, "data:"); ok {
			s.data = append(s.data, strings.TrimSpace(rest))
		}
	}
}

func (s *messageStream) Close() error {
	s.done = true
	s.cancel()
	return s.body.Close()
}

func (s *messageStream) consumeEvent(ctx context.Context) (messages.Message, bool, error) {
	defer func() {
		s.eventName = ""
		s.data = nil
	}()
	if len(s.data) == 0 {
		return messages.Message{}, false, nil
	}
	data := strings.Join(s.data, "\n")
	if data == "[DONE]" {
		s.done = true
		if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, s.output, nil); err != nil {
			return messages.Message{}, false, err
		}
		return messages.Message{}, false, nil
	}

	var event streamEvent
	if err := json.Unmarshal([]byte(data), &event); err != nil {
		err = fmt.Errorf("decode anthropic stream event: %w", err)
		_ = s.emitError(ctx, err)
		return messages.Message{}, false, err
	}
	eventType := cmp.Or(event.Type, s.eventName)

	switch eventType {
	case "message_start":
		s.output = event.Message.toMessage()
		s.usage = event.Message.Usage
		// Python yields a message_start chunk when stream_usage is on (the
		// default, chat_models.py:2648-2659): empty content carrying the
		// model identity as model_name — usage deliberately waits for
		// message_delta, which reports it complete.
		if s.streamUsage {
			chunk := messages.AI("")
			chunk.ResponseMetadata = map[string]any{
				"model_provider": "anthropic",
			}
			if event.Message.Model != "" {
				chunk.ResponseMetadata["model_name"] = event.Message.Model
			}
			if err := emitStream(ctx, s.cfg, chunk); err != nil {
				return messages.Message{}, false, err
			}
			return chunk, true, nil
		}
		return messages.Message{}, false, nil
	case "content_block_start":
		return s.contentBlockStart(ctx, event)
	case "content_block_delta":
		return s.contentBlockDelta(ctx, event)
	case "content_block_stop":
		return s.contentBlockStop(ctx, event.Index)
	case "message_delta":
		// Python yields the terminal chunk unconditionally (chat_models.py:
		// 2809-2836): usage computed from the delta event alone (never merged
		// with message_start — older gateways' output-only deltas report
		// input_tokens 0 exactly like Python), stop_reason/stop_sequence
		// always present as keys, and stop_details / context_management /
		// container riding response_metadata when the event carries them.
		// The refusal content block is NOT appended here — Python derives it
		// downstream from response_metadata (test_refusal.py:92-99).
		deltaUsage := event.Usage.toUsageMetadata()
		s.output.UsageMetadata = deltaUsage
		if event.Delta.StopReason != "" {
			if s.output.ResponseMetadata == nil {
				s.output.ResponseMetadata = map[string]any{}
			}
			s.output.ResponseMetadata["stop_reason"] = event.Delta.StopReason
			for key, value := range finishReasonFields(event.Delta.StopReason) {
				s.output.ResponseMetadata[key] = value
			}
		}
		chunk := messages.AI("")
		if s.streamUsage {
			chunk.UsageMetadata = deltaUsage
		}
		chunk.ResponseMetadata = map[string]any{
			"model_provider": "anthropic",
			"stop_reason":    event.Delta.StopReason,
			"stop_sequence":  event.Delta.StopSequence,
		}
		if event.Delta.StopReason != "" {
			for key, value := range finishReasonFields(event.Delta.StopReason) {
				chunk.ResponseMetadata[key] = value
			}
		}
		if event.Delta.StopDetails != nil {
			details := map[string]any{"category": event.Delta.StopDetails.Category, "explanation": event.Delta.StopDetails.Explanation}
			chunk.ResponseMetadata["stop_details"] = details
			if s.output.ResponseMetadata != nil {
				s.output.ResponseMetadata["stop_details"] = details
			}
		}
		if event.ContextManagement != nil {
			chunk.ResponseMetadata["context_management"] = event.ContextManagement
		}
		if event.Delta.Container != nil {
			chunk.ResponseMetadata["container"] = event.Delta.Container
		}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "message_stop":
		s.done = true
		if err := s.finishOpenBlocks(ctx); err != nil {
			return messages.Message{}, false, err
		}
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event:  streamevents.EventMessageFinish,
			Output: s.output,
		}); err != nil {
			return messages.Message{}, false, err
		}
		if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, s.output, nil); err != nil {
			return messages.Message{}, false, err
		}
		return messages.Message{}, false, nil
	case "error":
		err := fmt.Errorf("anthropic stream error: %s", event.Error.Message)
		if event.Error.Message == "" {
			err = fmt.Errorf("anthropic stream error")
		}
		_ = s.emitError(ctx, err)
		return messages.Message{}, false, err
	default:
		return messages.Message{}, false, nil
	}
}

type streamEvent struct {
	Type         string         `json:"type"`
	Index        int            `json:"index"`
	Message      messagePayload `json:"message"`
	ContentBlock contentBlock   `json:"content_block"`
	Delta        streamDelta    `json:"delta"`
	Usage        usagePayload   `json:"usage"`
	Error        streamError    `json:"error"`
	// ContextManagement rides a message_delta (chat_models.py:2820-2823).
	ContextManagement map[string]any `json:"context_management"`
}

type streamDelta struct {
	Type        string         `json:"type"`
	Text        string         `json:"text"`
	PartialJSON string         `json:"partial_json"`
	Thinking    string         `json:"thinking"`
	Signature   string         `json:"signature"`
	Citation    map[string]any `json:"citation"`
	// EncryptedContent rides a compaction_delta (chat_models.py:2797-2806).
	EncryptedContent string              `json:"encrypted_content"`
	StopReason       string              `json:"stop_reason"`
	StopSequence     string              `json:"stop_sequence"`
	StopDetails      *stopDetailsPayload `json:"stop_details"`
	// Container rides a message_delta (chat_models.py:2824-2828).
	Container map[string]any `json:"container"`
}

type streamError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

func (s *messageStream) contentBlockStart(ctx context.Context, event streamEvent) (messages.Message, bool, error) {
	switch event.ContentBlock.Type {
	case "text":
		block := s.upsertTextBlock(event.Index)
		block.started = true
		// A start block can carry opening text — common for the assistant
		// turn that follows a tool result (chat_models.py:2473-2483): it
		// seeds the block's text and streams as a chunk.
		opening := event.ContentBlock.Text
		block.text += opening
		s.output.Content += opening
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockStart,
			Index: event.Index,
			Content: messages.TextBlock{
				Text: "",
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		if opening != "" {
			var chunk messages.Message
			if s.coerceText {
				// Python's coerce mode streams the opening text as a plain
				// string (chat_models.py:2721-2725).
				chunk = messages.AI(opening)
			} else {
				chunk = messages.AI("")
				chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
					Text:  opening,
					Index: event.Index,
				}}
			}
			if err := emitStream(ctx, s.cfg, chunk); err != nil {
				return messages.Message{}, false, err
			}
			return chunk, true, nil
		}
	case "tool_use":
		block := s.upsertToolBlock(event.Index)
		block.id = event.ContentBlock.ID
		block.name = event.ContentBlock.Name
		// A start block that already carries the complete input seeds the
		// args; the API's usual empty `{"input":{}}` start must not (the
		// input_json_delta slices are the args source of truth there, and a
		// marshaled `{}` prefix would corrupt the accumulated JSON).
		var startArgs string
		if len(event.ContentBlock.Input) > 0 {
			raw, _ := json.Marshal(event.ContentBlock.Input)
			block.arguments = string(raw)
			startArgs = string(raw)
		}
		if err := s.emitToolBlockStart(ctx, event.Index, block); err != nil {
			return messages.Message{}, false, err
		}
		// Python parity (chat_models.py:2684-2705): the start chunk is a
		// tool_call_chunk carrying id/name (and the parsed args when the
		// start block already holds them) — never an assembled tool call.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ToolCallChunkBlock{
			ID:    event.ContentBlock.ID,
			Name:  event.ContentBlock.Name,
			Args:  startArgs,
			Index: event.Index,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "thinking":
		block := s.upsertThinkingBlock(event.Index)
		if event.ContentBlock.Thinking != nil && *event.ContentBlock.Thinking != "" {
			block.text = *event.ContentBlock.Thinking
		}
		if event.ContentBlock.Signature != "" {
			block.signature = event.ContentBlock.Signature
		}
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockStart,
			Index: event.Index,
			Content: messages.ReasoningBlock{
				Reasoning: "",
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		// Emitted even when empty: under display "omitted" no thinking text
		// streams, so this start is the first sign of reasoning (#41907).
		startThinking := ""
		if event.ContentBlock.Thinking != nil {
			startThinking = *event.ContentBlock.Thinking
		}
		startBlock := messages.ReasoningBlock{
			Reasoning: startThinking,
			Index:     event.Index,
		}
		if event.ContentBlock.Signature != "" {
			startBlock.Extras = map[string]any{"signature": event.ContentBlock.Signature}
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{startBlock}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "redacted_thinking":
		block := s.upsertThinkingBlock(event.Index)
		block.redacted = true
		block.data = event.ContentBlock.Data
		block.id = event.ContentBlock.ID
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event:   streamevents.EventContentBlockStart,
			Index:   event.Index,
			Content: messages.ReasoningBlock{},
		}); err != nil {
			return messages.Message{}, false, err
		}
		// The redacted start also surfaces as a chunk carrying its index
		// and opaque data (chat_models.py:2413-2458).
		redacted := messages.AI("")
		redacted.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{
			Index: event.Index,
			Extras: map[string]any{
				"data": event.ContentBlock.Data,
				"id":   event.ContentBlock.ID,
			},
		}}
		if err := emitStream(ctx, s.cfg, redacted); err != nil {
			return messages.Message{}, false, err
		}
		return redacted, true, nil
	default:
		// Python forwards provider blocks whose type contains tool_result or
		// document (the tool_use substring case is handled above) as a whole
		// raw block (chat_models.py:2661-2706), so the aggregated message
		// replays server-tool/advisor turns (test_sonnet55.py:231).
		// advisor_tool_result keeps only its documented keys and drops
		// caller (chat_models.py:2675-2682).
		blockType := event.ContentBlock.Type
		// The substring set mirrors Python's (chat_models.py:2661-2670):
		// the tool_use substring here only ever matches server_tool_use —
		// the exact tool_use type is handled by the case above.
		forwardable := strings.Contains(blockType, "tool_result") ||
			strings.Contains(blockType, "tool_use") ||
			strings.Contains(blockType, "document")
		if !forwardable {
			return messages.Message{}, false, nil
		}
		value := cloneMapShallow(event.ContentBlock.Raw)
		if value == nil {
			value = map[string]any{}
		}
		if blockType == "advisor_tool_result" {
			filtered := map[string]any{"type": blockType}
			for _, key := range []string{"tool_use_id", "content", "cache_control"} {
				if v, ok := value[key]; ok {
					filtered[key] = v
				}
			}
			value = filtered
		}
		value["index"] = event.Index
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event:   streamevents.EventContentBlockStart,
			Index:   event.Index,
			Content: messages.NonStandardContentBlock{Type: blockType},
		}); err != nil {
			return messages.Message{}, false, err
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.NonStandardContentBlock{
			Type:  blockType,
			Value: value,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	}
	return messages.Message{}, false, nil
}

// cloneMapShallow copies a decoded provider map (nil-safe) so forwarded
// blocks never alias the decoder's buffers.
func cloneMapShallow(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	maps.Copy(out, in)
	return out
}

func (s *messageStream) contentBlockDelta(ctx context.Context, event streamEvent) (messages.Message, bool, error) {
	switch event.Delta.Type {
	case "text_delta":
		block := s.upsertTextBlock(event.Index)
		block.text += event.Delta.Text
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: event.Index,
			Delta: messages.NonStandardContentBlock{
				Type:  "text-delta",
				Value: map[string]any{"text": event.Delta.Text},
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		s.output.Content += event.Delta.Text
		var chunk messages.Message
		if s.coerceText {
			// Python's coerce mode streams plain strings (chat_models.py:2746-2748).
			chunk = messages.AI(event.Delta.Text)
		} else {
			// Structured mode streams index-carrying text blocks
			// (chat_models.py:2749-2758).
			chunk = messages.AI("")
			chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
				Text:  event.Delta.Text,
				Index: event.Index,
			}}
		}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "input_json_delta":
		block := s.upsertToolBlock(event.Index)
		if err := s.emitToolBlockStart(ctx, event.Index, block); err != nil {
			return messages.Message{}, false, err
		}
		block.arguments += event.Delta.PartialJSON
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: event.Index,
			Delta: messages.NonStandardContentBlock{
				Type:  streamevents.ToolCallDeltaType,
				Value: map[string]any{"args": event.Delta.PartialJSON},
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		// Python parity (chat_models.py:2770-2794): an args slice forwards as
		// a tool_call_chunk carrying only the partial JSON.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ToolCallChunkBlock{
			Args:  event.Delta.PartialJSON,
			Index: event.Index,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "thinking_delta":
		block := s.upsertThinkingBlock(event.Index)
		block.text += event.Delta.Thinking
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: event.Index,
			Delta: messages.NonStandardContentBlock{
				Type:  "reasoning-delta",
				Value: map[string]any{"reasoning": event.Delta.Thinking},
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{
			Reasoning: event.Delta.Thinking,
			Index:     event.Index,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "signature_delta":
		block := s.upsertThinkingBlock(event.Index)
		block.signature += event.Delta.Signature
		// Python yields a thinking block chunk carrying the signature with
		// an explicit empty thinking field (chat_models.py:2761-2767): the
		// signature is mandatory for replaying the block to the API, so a
		// consumer aggregating chunks must see it (test docstring
		// test_signature_delta_preserves_empty_thinking_field).
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{
			Index:  event.Index,
			Extras: map[string]any{"signature": event.Delta.Signature},
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "citations_delta":
		// Python forwards the citation as a text block chunk carrying
		// citations=[citation] (chat_models.py:2749-2758); dropping it here
		// lost citations from the aggregated message. The v3 protocol has no
		// citation-delta shape, so the citation rides the chunk stream only.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
			Index:  event.Index,
			Extras: map[string]any{"citations": []any{event.Delta.Citation}},
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "compaction_delta":
		// Python forwards the compaction delta as a "compaction" block chunk
		// (chat_models.py:2797-2806).
		value := map[string]any{}
		if event.Delta.EncryptedContent != "" {
			value["encrypted_content"] = event.Delta.EncryptedContent
		}
		value["index"] = event.Index
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.NonStandardContentBlock{
			Type:  "compaction",
			Value: value,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	default:
		return messages.Message{}, false, nil
	}
}

func (s *messageStream) contentBlockStop(ctx context.Context, index int) (messages.Message, bool, error) {
	if block := s.textBlocks[index]; block != nil {
		delete(s.textBlocks, index)
		s.output.ContentBlocks = append(s.output.ContentBlocks, messages.TextBlock{
			Text: block.text,
		})
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockFinish,
			Index: index,
			Content: messages.TextBlock{
				Text: block.text,
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		return messages.Message{}, false, nil
	}
	if block := s.toolBlocks[index]; block != nil {
		delete(s.toolBlocks, index)
		call := messages.ToolCall{ID: block.id, Name: block.name}
		invalid := false
		if block.arguments != "" {
			if err := json.Unmarshal([]byte(block.arguments), &call.Args); err != nil {
				// Python never parses args on the stream path — invalid JSON
				// degrades to an invalid tool call in the consumer's merge
				// (parse_partial_json in init_tool_calls), not a failed
				// stream.
				invalid = true
			}
		}
		if invalid {
			raw := block.arguments
			call.Args = map[string]any{"raw": raw}
			s.output.InvalidToolCalls = append(s.output.InvalidToolCalls, messages.InvalidToolCall{
				ID: block.id, Name: block.name, Args: raw,
				Err: "Failed to parse tool call arguments as JSON",
			})
			s.output.ContentBlocks = append(s.output.ContentBlocks, messages.NonStandardContentBlock{
				Type:  "invalid_tool_call",
				Value: map[string]any{"id": block.id, "name": block.name, "args": raw},
			})
			if err := s.emitProtocol(ctx, streamevents.Event{
				Event: streamevents.EventContentBlockFinish,
				Index: index,
				Content: messages.NonStandardContentBlock{
					Type:  "invalid_tool_call",
					Value: map[string]any{"id": block.id, "name": block.name, "args": raw},
				},
			}); err != nil {
				return messages.Message{}, false, err
			}
			return messages.Message{}, false, nil
		}
		s.output.ToolCalls = append(s.output.ToolCalls, call)
		s.output.ContentBlocks = append(s.output.ContentBlocks, messages.ToolCallBlock{
			ID:   call.ID,
			Name: call.Name,
			Args: call.Args,
		})
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockFinish,
			Index: index,
			Content: messages.ToolCallBlock{
				ID:   call.ID,
				Name: call.Name,
				Args: call.Args,
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		// Python parity (issue #1): the chunk stream stays slice-only —
		// content_block_stop yields no chunk, so the assembled call is never
		// re-emitted next to the slices that already streamed it.
		return messages.Message{}, false, nil
	}
	if block := s.thinkingBlocks[index]; block != nil {
		delete(s.thinkingBlocks, index)
		var contentBlock messages.ContentBlock
		if block.redacted {
			extras := map[string]any{"data": block.data}
			if block.id != "" {
				extras["id"] = block.id
			}
			contentBlock = messages.ReasoningBlock{Extras: extras}
		} else {
			contentBlock = messages.ReasoningBlock{
				Reasoning: block.text,
				Extras:    map[string]any{"signature": block.signature},
			}
		}
		s.output.ContentBlocks = append(s.output.ContentBlocks, contentBlock)
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event:   streamevents.EventContentBlockFinish,
			Index:   index,
			Content: contentBlock,
		}); err != nil {
			return messages.Message{}, false, err
		}
		return messages.Message{}, false, nil
	}
	return messages.Message{}, false, nil
}

func (s *messageStream) finishOpenBlocks(ctx context.Context) error {
	for index := range s.textBlocks {
		if _, _, err := s.contentBlockStop(ctx, index); err != nil {
			return err
		}
	}
	for index := range s.toolBlocks {
		if _, _, err := s.contentBlockStop(ctx, index); err != nil {
			return err
		}
	}
	for index := range s.thinkingBlocks {
		if _, _, err := s.contentBlockStop(ctx, index); err != nil {
			return err
		}
	}
	return nil
}

func (s *messageStream) upsertTextBlock(index int) *streamTextBlock {
	block := s.textBlocks[index]
	if block == nil {
		block = &streamTextBlock{}
		s.textBlocks[index] = block
	}
	return block
}

func (s *messageStream) upsertToolBlock(index int) *streamToolBlock {
	block := s.toolBlocks[index]
	if block == nil {
		block = &streamToolBlock{}
		s.toolBlocks[index] = block
	}
	return block
}

// emitToolBlockStart emits the content-block-start skeleton for a streamed
// tool_use block (#41257): a tool_call_chunk carrying the call's id/name and
// provider index with empty args, emitted once on first observation of the
// block's index. Fields that arrive late (or the parsed args) ride the
// block's content-block-finish.
func (s *messageStream) emitToolBlockStart(ctx context.Context, index int, block *streamToolBlock) error {
	if block.started {
		return nil
	}
	block.started = true
	return s.emitProtocol(ctx, streamevents.Event{
		Event: streamevents.EventContentBlockStart,
		Index: index,
		Content: messages.ToolCallChunkBlock{
			ID:    block.id,
			Name:  block.name,
			Args:  "",
			Index: index,
		},
	})
}

func (s *messageStream) upsertThinkingBlock(index int) *streamThinkingBlock {
	block := s.thinkingBlocks[index]
	if block == nil {
		block = &streamThinkingBlock{}
		s.thinkingBlocks[index] = block
	}
	return block
}

func (s *messageStream) emitError(ctx context.Context, err error) error {
	return emit(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
}

// inputHasDocumentBlocks mirrors Python's _documents_in_params
// (chat_models.py:2518-2524): document content blocks in the request select
// the structured (non-coerced) chunk shape.
func inputHasDocumentBlocks(input []messages.Message) bool {
	for _, msg := range input {
		for _, block := range msg.ContentBlocks {
			if messages.BlockToMap(block)["type"] == "document" {
				return true
			}
		}
	}
	return false
}

func emitStream(ctx context.Context, cfg runnables.Config, chunk messages.Message) error {
	return providerutil.EmitStream(ctx, cfg, chunk)
}

func (s *messageStream) emitProtocol(ctx context.Context, event streamevents.Event) error {
	return providerutil.EmitProtocol(ctx, s.cfg, &s.protocolStarted, event)
}
