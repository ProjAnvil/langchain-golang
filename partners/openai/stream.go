package openai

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
	"strconv"
	"strings"
	"time"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/httpclient"
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/streamevents"
	"github.com/projanvil/langchain-golang/partners/internal/providerutil"
)

func (m ChatModel) createResponseStream(
	ctx context.Context,
	input []messages.Message,
	cfg runnables.Config,
) (*responseStream, error) {
	requestPayload, err := m.buildRequest(input)
	if err != nil {
		return nil, err
	}
	requestPayload.Stream = true
	// Streaming image_generation tools need partial_images set; the client
	// pins 1 (base.py:4906-4909, partial-image events are not surfaced).
	applyImageGenerationStreamDefaults(&requestPayload)

	body, err := json.Marshal(requestPayload)
	if err != nil {
		return nil, err
	}

	ctx, cancel := context.WithTimeout(ctx, m.config.Timeout)
	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		strings.TrimRight(m.config.BaseURL, "/")+"/responses",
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
		return nil, httpclient.ResponseError(providerName, "/responses", resp)
	}

	return &responseStream{
		ctx:               ctx,
		cancel:            cancel,
		body:              resp.Body,
		scanner:           providerutil.NewSSEScanner(resp.Body),
		cfg:               cfg,
		input:             input,
		toolCalls:         make(map[int]*streamToolCall),
		textBlocks:        make(map[int]*streamTextBlock),
		reasoningBlocks:   make(map[int]*streamReasoningBlock),
		itemOutputIndices: make(map[string]int),
		customToolCalls:   make(map[string]*customToolCallState),
		// base.py:1787-1789: counters start at -1 so the first block lands on
		// index 0.
		currentIndex:        -1,
		currentOutputIndex:  -1,
		currentSubIndex:     -1,
		toolIndexByID:       make(map[string]int),
		toolArgsByID:        make(map[string]string),
		chunkTimeout:        m.streamChunkTimeout,
		model:               m.config.Model,
		requireFinishSignal: m.RequiresFinishSignal(),
		className:           "ChatOpenAI",
	}, nil
}

type responseStream struct {
	ctx     context.Context
	cancel  context.CancelFunc
	body    io.Closer
	scanner *bufio.Scanner
	cfg     runnables.Config
	// input snapshots the model input so chat_model_error carries it
	// (#41820): Python's _send_error reports data["input"] for failed runs.
	input             []messages.Message
	done              bool
	eventName         string
	data              []string
	toolCalls         map[int]*streamToolCall
	textBlocks        map[int]*streamTextBlock
	reasoningBlocks   map[int]*streamReasoningBlock
	itemOutputIndices map[string]int
	// customToolCalls mirrors Python's custom_tool_calls dict (langchain PR
	// #42388): item id → the streaming state of one custom_tool_call item, so
	// its input can stream incrementally and finish exactly once.
	customToolCalls map[string]*customToolCallState
	// currentIndex/currentOutputIndex/currentSubIndex port Python's running
	// content-block counter (base.py:5729-5778): a multi-part item (shared
	// output_index, several sub-indexes) yields one block per part, and every
	// item transition bumps the counter — indices on streamed blocks are
	// running content positions, not raw output_index values.
	currentIndex       int
	currentOutputIndex int
	currentSubIndex    int
	// toolIndexByID / toolArgsByID mirror Python's function_call_indices /
	// function_call_arguments (base.py:5717-5718): item id → wire index and
	// item id → streamed args, so response.completed can recover
	// never-streamed argument tails from response.output (base.py:5867-5872).
	toolIndexByID   map[string]int
	toolArgsByID    map[string]string
	protocolStarted bool
	chunkTimeout    time.Duration
	model           string
	chunksReceived  int
	// requireFinishSignal mirrors the resolved Python
	// _requires_finish_signal (#42351): when true, a stream that ends without
	// response.completed / response.incomplete (no chunk carrying a finish
	// field) raises IncompleteStreamError instead of returning the truncated
	// reply as complete.
	requireFinishSignal bool
	// className is the Python class name used in the per-model error text
	// (_incomplete_stream_error).
	className string
	// finishSignalSeen records whether any delivered chunk carried a finish
	// signal (finish_reason / normalized_finish_reason / finish_state);
	// checked at the stream-end raise sites.
	finishSignalSeen bool
	// aggregate state mirrors Python's merge_chat_generation_chunks for the
	// partial-reply payload of the stream-end error (#42321): content
	// concatenates, usage sums, metadata/kwargs merge. Assembled content
	// blocks and tool calls stay the consumer's chunk-merge job — the error
	// carries the streamed text, not a re-assembly.
	aggContent  string
	aggUsage    messages.UsageMetadata
	aggMetadata map[string]any
	aggKwargs   map[string]any
	guard       chunkTimeoutGuard
}

// accumulatePartial folds one delivered chunk into the stream-end aggregate
// used for the IncompleteStreamError's RawMessage (merge_chat_generation_chunks
// parity with the Chat Completions stream's accumulate).
func (s *responseStream) accumulatePartial(chunk messages.Message) {
	s.aggContent += chunk.Content
	s.aggUsage = messages.AddUsage(s.aggUsage, chunk.UsageMetadata)
	if len(chunk.ResponseMetadata) > 0 {
		s.aggMetadata = messages.MergeDicts(s.aggMetadata, chunk.ResponseMetadata)
	}
	if len(chunk.AdditionalKwargs) > 0 {
		s.aggKwargs = messages.MergeDicts(s.aggKwargs, chunk.AdditionalKwargs)
	}
}

// partialAggregate assembles the merged partial reply for the error payload.
func (s *responseStream) partialAggregate() messages.Message {
	out := messages.AI(s.aggContent)
	out.UsageMetadata = s.aggUsage
	out.ResponseMetadata = s.aggMetadata
	out.AdditionalKwargs = s.aggKwargs
	return out
}

// Next arms the per-chunk timeout (stream_chunk_timeout, spec 4.6) around the
// underlying scan and converts a fire into StreamChunkTimeoutError.
func (s *responseStream) Next(ctx context.Context) (messages.Message, bool, error) {
	timer := s.guard.arm(s.chunkTimeout, s.cancel)
	if timer != nil {
		defer timer.Stop()
	}
	chunk, ok, err := s.next(ctx)
	if err == nil && ok {
		s.chunksReceived++
		s.accumulatePartial(chunk)
		if !s.finishSignalSeen && streamevents.HasFinishSignal(chunk.ResponseMetadata) {
			s.finishSignalSeen = true
		}
		return chunk, true, nil
	}
	if !ok && s.guard.fired.Load() {
		s.done = true
		err = s.guard.timeoutError(s.chunkTimeout, s.model, s.chunksReceived)
		_ = s.emitError(ctx, err)
		return messages.Message{}, false, err
	}
	return chunk, ok, err
}

// checkFinishSignalAtEnd raises IncompleteStreamError when the stream ended
// without a finish signal and one was required (#42321): OpenAI's Responses
// API always ends with response.completed / response.incomplete, whose final
// chunk carries the finish fields — a body that stops earlier is truncated.
// Consumers have already seen the content chunks, so the error surfaces after
// the partial reply. A truly empty stream keeps the existing behavior
// (Python: `if not chunks` early return, chat_models.py:623-625).
func (s *responseStream) checkFinishSignalAtEnd(ctx context.Context) error {
	if !s.requireFinishSignal || s.chunksReceived == 0 || s.finishSignalSeen {
		return nil
	}
	partial := s.partialAggregate()
	err := lcerrors.NewIncompleteStreamError(s.className, &partial)
	s.done = true
	_ = s.emitError(ctx, err)
	return err
}

func (s *responseStream) next(ctx context.Context) (messages.Message, bool, error) {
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
			// The body ended before a terminal event: when a finish signal is
			// required, a truncated stream raises after the delivered chunks
			// (#42321).
			if err := s.checkFinishSignalAtEnd(ctx); err != nil {
				return messages.Message{}, false, err
			}
			if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, nil, nil); err != nil {
				return messages.Message{}, false, err
			}
			return messages.Message{}, false, nil
		}

		line := s.scanner.Text()
		if line == "" {
			chunk, ok, err := s.consumeEvent(ctx)
			if err != nil || ok {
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

func (s *responseStream) Close() error {
	s.done = true
	s.cancel()
	return s.body.Close()
}

func (s *responseStream) consumeEvent(ctx context.Context) (messages.Message, bool, error) {
	defer func() {
		s.eventName = ""
		s.data = nil
	}()
	if len(s.data) == 0 {
		return messages.Message{}, false, nil
	}
	data := strings.Join(s.data, "\n")
	if data == "[DONE]" {
		// A [DONE] without response.completed / response.incomplete carries no
		// finish fields: raise when one is required (#42321).
		if err := s.checkFinishSignalAtEnd(ctx); err != nil {
			return messages.Message{}, false, err
		}
		s.done = true
		if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, nil, nil); err != nil {
			return messages.Message{}, false, err
		}
		return messages.Message{}, false, nil
	}

	var event streamEvent
	if err := json.Unmarshal([]byte(data), &event); err != nil {
		err = fmt.Errorf("decode openai stream event: %w", err)
		_ = s.emitError(ctx, err)
		return messages.Message{}, false, err
	}
	eventType := cmp.Or(event.Type, s.eventName)

	// #41121: after several built-in tool calls the API can report a later
	// output_index on an item's done events than on its added event. Pin each
	// item id to the first output_index seen so every later event for that
	// item lands on the content block it started on. Events without an item
	// id keep the raw event index (mirrors Python's item_output_indices). A
	// missing output_index decodes as 0, so an item whose first event omits
	// it pins to block 0 — the same value Python's pin map records.
	if itemID := cmp.Or(event.Item.ID, event.ItemID); itemID != "" {
		if pinned, ok := s.itemOutputIndices[itemID]; ok {
			event.OutputIndex = pinned
		} else {
			s.itemOutputIndices[itemID] = event.OutputIndex
		}
	}

	switch eventType {
	case "response.output_text.delta":
		if event.Delta == "" {
			return messages.Message{}, false, nil
		}
		idx := s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, &event.ContentIndex)
		if err := s.emitTextDelta(ctx, idx, event.Delta); err != nil {
			return messages.Message{}, false, err
		}
		chunk := messages.AI(event.Delta)
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.output_text.done":
		idx := s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, &event.ContentIndex)
		if err := s.finishTextBlock(ctx, idx); err != nil {
			return messages.Message{}, false, err
		}
		// Python yields a chunk carrying the message-item id on an empty text
		// block (base.py:5834-5843) — the mechanism that stamps item ids onto
		// aggregated text blocks for round-tripping.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
			ID:    event.ItemID,
			Index: idx,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.output_text.annotation.added":
		// Python forwards each annotation as a text block chunk carrying
		// annotations=[formatted] (base.py:5819-5833).
		idx := s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, &event.ContentIndex)
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
			Index: idx,
			Extras: map[string]any{
				"annotations": []any{event.Annotation},
			},
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.created":
		// Python yields a chunk carrying the response id (base.py:5844-5847)
		// so aggregated messages keep the provider id.
		chunk := messages.AI("")
		chunk.ID = event.Response.ID
		chunk.ResponseMetadata = map[string]any{"id": event.Response.ID}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.output_item.added":
		if event.Item.Type != "function_call" {
			// Python's added handling covers message items (phase),
			// function_call, reasoning, and custom_tool_call
			// (base.py:5890-5911, 6002-6011, and #42388's custom branch);
			// other built-in tool items yield nothing until their done event.
			switch {
			case event.Item.Type == "reasoning":
				idx := s.advance(event.Item.ID, event.OutputIndex, nil)
				s.upsertReasoningBlock(idx).item = event.Item
				// Python pops encrypted_content from the added item
				// (base.py:6006-6011): it is only complete on the done
				// event, and blocks sharing an index merge by
				// concatenation — keeping it here doubles the string.
				item := event.Item
				item.deleteEncryptedContent()
				return s.emitOutputItemStart(ctx, idx, item)
			case event.Item.Type == "custom_tool_call":
				idx := s.advance(event.Item.ID, event.OutputIndex, nil)
				initialInput := event.Item.Input
				// The streamed block is built from the full item dump minus
				// status (base.py:6162-6171, langchain PR #42388), so fields
				// such as caller and namespace are kept; input and index are
				// pinned to the streamed state.
				itemMap := nonNilCopy(event.Item.Raw)
				delete(itemMap, "status")
				itemMap["input"] = initialInput
				itemMap["index"] = idx
				if event.Item.ID != "" {
					emitted := make(map[string]struct{}, len(itemMap))
					for k := range itemMap {
						emitted[k] = struct{}{}
					}
					s.customToolCalls[event.Item.ID] = &customToolCallState{
						index:         idx,
						input:         initialInput,
						emittedFields: emitted,
					}
				}
				block := messages.ParseContentBlock(itemMap)
				// Protocol start skeleton, mirroring the function-call path's
				// #41257 shape: one start, then deltas, then the finish the
				// done event emits.
				if event.Item.ID != "" {
					state := s.customToolCalls[event.Item.ID]
					if !state.started {
						state.started = true
						if err := s.emitProtocol(ctx, streamevents.Event{
							Event: streamevents.EventContentBlockStart,
							Index: idx,
							Content: messages.ToolCallChunkBlock{
								ID:    event.Item.CallID,
								Name:  event.Item.Name,
								Args:  "",
								Index: idx,
							},
						}); err != nil {
							return messages.Message{}, false, err
						}
					}
				}
				// The tool_call_chunk OPENS the {"__arg1": ...} wrapper
				// (base.py:6179-6186): args carry the key and the escaped
				// initial input with no closing quote — the input deltas
				// append to it and the done events close it.
				chunk := messages.AI("")
				chunk.ContentBlocks = []messages.ContentBlock{
					block,
					messages.ToolCallChunkBlock{
						ID:    event.Item.CallID,
						Name:  event.Item.Name,
						Args:  `{"__arg1": "` + jsonQuoteValue(initialInput),
						Index: idx,
					},
				}
				if err := emitStream(ctx, s.cfg, chunk); err != nil {
					return messages.Message{}, false, err
				}
				return chunk, true, nil
			case event.Item.Type == "message" && event.Item.Phase != "":
				// Python emits a phase-bearing empty text block for phased
				// message items (base.py:5893-5902).
				zero := 0
				idx := s.advance(event.Item.ID, event.OutputIndex, &zero)
				chunk := messages.AI("")
				chunk.ContentBlocks = []messages.ContentBlock{messages.TextBlock{
					Index:  idx,
					Extras: map[string]any{"phase": event.Item.Phase},
				}}
				if err := emitStream(ctx, s.cfg, chunk); err != nil {
					return messages.Message{}, false, err
				}
				return chunk, true, nil
			}
			return messages.Message{}, false, nil
		}
		idx := s.functionCallIndex(event.Item.ID, event.OutputIndex)
		call := s.upsertToolCall(idx)
		call.ID = event.Item.CallID
		call.Name = event.Item.Name
		call.Arguments = event.Item.Arguments
		if event.Item.ID != "" {
			s.toolArgsByID[event.Item.ID] = event.Item.Arguments
		}
		if err := s.emitToolCallStart(ctx, idx, call); err != nil {
			return messages.Message{}, false, err
		}
		// Python parity (base.py:5905-5922): the added item forwards as a
		// tool_call_chunk slice carrying id/name (and the item's arguments
		// verbatim — usually empty here), never an assembled tool call.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ToolCallChunkBlock{
			ID:    event.Item.CallID,
			Name:  event.Item.Name,
			Args:  event.Item.Arguments,
			Index: idx,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.function_call_arguments.delta":
		idx := s.functionCallIndex(event.ItemID, event.OutputIndex)
		call := s.upsertToolCall(idx)
		call.Arguments += event.Delta
		if event.ItemID != "" {
			s.toolArgsByID[event.ItemID] += event.Delta
		}
		if err := s.emitToolCallStart(ctx, idx, call); err != nil {
			return messages.Message{}, false, err
		}
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: idx,
			Delta: messages.NonStandardContentBlock{
				Type:  streamevents.ToolCallDeltaType,
				Value: map[string]any{"args": event.Delta},
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		// Python parity (base.py:5985-5996): an args delta forwards as a
		// tool_call_chunk slice carrying only the delta.
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ToolCallChunkBlock{
			Args:  event.Delta,
			Index: idx,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.function_call_arguments.done":
		call := s.upsertToolCall(s.functionCallIndex(event.ItemID, event.OutputIndex))
		if event.Name != "" {
			call.Name = event.Name
		}
		streamed := s.argsByID(event.ItemID, call.Arguments)
		if event.Arguments != "" {
			call.Arguments = event.Arguments
		}
		s.recordArgsByID(event.ItemID, event.Arguments)
		idx := s.functionCallIndex(event.ItemID, event.OutputIndex)
		return s.remainingArgsTail(ctx, idx, streamed, event.Arguments)
	case "response.custom_tool_call_input.delta":
		// The input streams piece by piece (langchain PR #42388): raw in a
		// custom_tool_call content block, JSON-escaped in the tool_call_chunk
		// slice appended to the opened wrapper (base.py:6201-6213).
		state, idx := s.customToolCallStateFor(event.ItemID, event.OutputIndex)
		state.input += event.Delta
		if state.started {
			if err := s.emitProtocol(ctx, streamevents.Event{
				Event: streamevents.EventContentBlockDelta,
				Index: idx,
				Delta: messages.NonStandardContentBlock{
					Type:  streamevents.ToolCallDeltaType,
					Value: map[string]any{"args": event.Delta},
				},
			}); err != nil {
				return messages.Message{}, false, err
			}
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{
			messages.NonStandardContentBlock{
				Type:  "custom_tool_call",
				Value: map[string]any{"input": event.Delta, "index": idx},
			},
			messages.ToolCallChunkBlock{
				Args:  jsonQuoteValue(event.Delta),
				Index: idx,
			},
		}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.custom_tool_call_input.done":
		// Adds any input not streamed yet and closes the wrapper (langchain
		// PR #42388, base.py:6214-6215).
		state, idx := s.customToolCallStateFor(event.ItemID, event.OutputIndex)
		blocks, err := s.finishCustomToolCall(state, event.Input, idx, true, nil)
		if err != nil {
			return messages.Message{}, false, err
		}
		if len(blocks) == 0 {
			// Python's empty-chunk suppression for done events.
			return messages.Message{}, false, nil
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = blocks
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.output_item.done":
		if event.Item.Type != "function_call" {
			if event.Item.Type == "custom_tool_call" {
				if state, tracked := s.customToolCalls[event.Item.ID]; tracked {
					// Finish the tracked call at its pinned index (Python
					// does not advance here, base.py:6187-6200): any input
					// not streamed yet rides this chunk, the wrapper closes
					// unless the item is incomplete, and fields first known
					// at the end (status, caller, ...) are emitted once.
					status, _ := event.Item.Raw["status"].(string)
					blocks, ferr := s.finishCustomToolCall(state, event.Item.Input, state.index, status != "incomplete", &event.Item)
					if ferr != nil {
						return messages.Message{}, false, ferr
					}
					if !state.started {
						state.started = true
						if perr := s.emitProtocol(ctx, streamevents.Event{
							Event: streamevents.EventContentBlockStart,
							Index: state.index,
							Content: messages.ToolCallChunkBlock{
								ID:    event.Item.CallID,
								Name:  event.Item.Name,
								Args:  "",
								Index: state.index,
							},
						}); perr != nil {
							return messages.Message{}, false, perr
						}
					}
					if err := s.emitOutputItemFinish(ctx, state.index, event.Item); err != nil {
						return messages.Message{}, false, err
					}
					if len(blocks) == 0 {
						// Python's empty-chunk suppression for done events;
						// the protocol finish above still fired.
						return messages.Message{}, false, nil
					}
					chunk := messages.AI("")
					chunk.ContentBlocks = blocks
					if err := emitStream(ctx, s.cfg, chunk); err != nil {
						return messages.Message{}, false, err
					}
					return chunk, true, nil
				}
			}
			if isProtocolOutputItem(event.Item.Type) {
				idx := s.advance(event.Item.ID, event.OutputIndex, nil)
				if err := s.emitOutputItemFinish(ctx, idx, event.Item); err != nil {
					return messages.Message{}, false, err
				}
				// Python yields a chunk for a done reasoning item only when
				// it carries encrypted_content, synthesized as
				// {type,id,summary:[],encrypted_content,index}
				// (base.py:6012-6026); without it the item yields nothing —
				// emitting anyway would add an empty chunk per reasoning item
				// (test_responses_stream.py:820-848).
				if event.Item.Type == "reasoning" {
					encrypted, _ := event.Item.Raw["encrypted_content"].(string)
					if encrypted == "" {
						return messages.Message{}, false, nil
					}
					chunk := messages.AI("")
					chunk.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{
						ID:     event.Item.ID,
						Extras: map[string]any{"encrypted_content": encrypted},
						Index:  idx,
					}}
					if err := emitStream(ctx, s.cfg, chunk); err != nil {
						return messages.Message{}, false, err
					}
					return chunk, true, nil
				}
				chunk := messages.AI("")
				chunk.ContentBlocks = []messages.ContentBlock{contentBlockFromOutputItem(event.Item, idx)}
				// Python appends a tool_call_chunk carrying the custom tool's
				// text input as __arg1 (base.py:5976-5984) so the streamed
				// call reaches consumers like an assembled one.
				if event.Item.Type == "custom_tool_call" {
					chunk.ContentBlocks = append(chunk.ContentBlocks, messages.ToolCallChunkBlock{
						ID:    event.Item.CallID,
						Name:  event.Item.Name,
						Args:  fmt.Sprintf(`{"__arg1":%s}`, strconv.Quote(event.Item.Input)),
						Index: idx,
					})
				}
				if err := emitStream(ctx, s.cfg, chunk); err != nil {
					return messages.Message{}, false, err
				}
				return chunk, true, nil
			}
			return messages.Message{}, false, nil
		}
		idx := s.functionCallIndex(event.Item.ID, event.OutputIndex)
		call := s.upsertToolCall(idx)
		if event.Item.CallID != "" {
			call.ID = event.Item.CallID
		}
		if event.Item.Name != "" {
			call.Name = event.Item.Name
		}
		streamed := s.argsByID(event.Item.ID, call.Arguments)
		if event.Item.Arguments != "" {
			call.Arguments = event.Item.Arguments
		}
		s.recordArgsByID(event.Item.ID, event.Item.Arguments)
		toolCall, ok := call.toToolCall()
		if ok {
			if err := s.emitProtocol(ctx, streamevents.Event{
				Event: streamevents.EventContentBlockFinish,
				Index: idx,
				Content: messages.ToolCallBlock{
					ID:   toolCall.ID,
					Name: toolCall.Name,
					Args: toolCall.Args,
				},
			}); err != nil {
				return messages.Message{}, false, err
			}
		} else {
			if err := s.emitProtocol(ctx, streamevents.Event{
				Event: streamevents.EventContentBlockFinish,
				Index: idx,
				Content: messages.NonStandardContentBlock{
					Type:  "invalid_tool_call",
					Value: map[string]any{"id": call.ID, "name": call.Name},
				},
			}); err != nil {
				return messages.Message{}, false, err
			}
		}
		// Python parity (base.py:5941-5948): the done item never re-emits the
		// assembled call on the chunk stream — only the never-streamed tail
		// of its arguments, if any (issue #1).
		return s.remainingArgsTail(ctx, idx, streamed, event.Item.Arguments)
	case "response.reasoning_summary_text.delta":
		idx := s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, nil)
		block := s.upsertReasoningBlock(idx)
		block.text += event.Delta
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockDelta,
			Index: idx,
			Delta: messages.NonStandardContentBlock{
				Type:  "reasoning-delta",
				Value: map[string]any{"reasoning": event.Delta},
			},
		}); err != nil {
			return messages.Message{}, false, err
		}
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.ReasoningBlock{
			Reasoning: event.Delta,
			Index:     idx,
		}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.reasoning_summary_text.done":
		block := s.upsertReasoningBlock(s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, nil))
		if event.Text != "" {
			block.text = event.Text
		}
		return messages.Message{}, false, nil
	case "response.reasoning_summary_part.done":
		block := s.upsertReasoningBlock(s.advance(cmp.Or(event.Item.ID, event.ItemID), event.OutputIndex, nil))
		if event.Part.Text != "" {
			block.text = event.Part.Text
		}
		return messages.Message{}, false, nil
	case "response.refusal.done":
		chunk := messages.AI("")
		chunk.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: event.Refusal}}
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		return chunk, true, nil
	case "response.completed", "response.incomplete":
		// Both terminal statuses go through the same assembly: an
		// incomplete response maps its incomplete_details.reason onto
		// the shared finish fields (base.py:5749-5759).
		s.done = true
		output := messages.Message{}
		if event.Response != nil {
			output = event.Response.toMessage()
		}
		if err := s.finishOpenTextBlocks(ctx); err != nil {
			return messages.Message{}, false, err
		}
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event:  streamevents.EventMessageFinish,
			Output: output,
		}); err != nil {
			return messages.Message{}, false, err
		}
		// Recover never-streamed argument tails from response.output
		// (base.py:5867-5872): when both done events were swallowed, the
		// full tool arguments still reach the chunk stream through the
		// final chunk. Python rides the tails on the same final chunk as
		// the usage; Go merges them the same way.
		var tailBlocks []messages.ContentBlock
		if event.Response != nil {
			for _, item := range event.Response.Output {
				switch item.Type {
				case "function_call":
					index, tracked := s.toolIndexByID[item.ID]
					if !tracked {
						continue
					}
					streamed := s.toolArgsByID[item.ID]
					if strings.HasPrefix(item.Arguments, streamed) {
						if tail := item.Arguments[len(streamed):]; tail != "" {
							tailBlocks = append(tailBlocks, messages.ToolCallChunkBlock{
								Args:  tail,
								Index: index,
							})
						}
						s.toolArgsByID[item.ID] = item.Arguments
					}
				case "custom_tool_call":
					// Finish any tracked custom call (langchain PR #42388,
					// base.py:6039-6046): remaining input and the closing
					// wrapper ride the final chunk, and the wrapper only
					// closes on a completed response whose item is not
					// incomplete.
					state, tracked := s.customToolCalls[item.ID]
					if !tracked {
						continue
					}
					status, _ := item.Raw["status"].(string)
					blocks, ferr := s.finishCustomToolCall(state, item.Input, state.index, eventType == "response.completed" && status != "incomplete", &item)
					if ferr != nil {
						return messages.Message{}, false, ferr
					}
					tailBlocks = append(tailBlocks, blocks...)
				}
			}
		}
		// Python's final chunk is unconditional (base.py:5865-5889 →
		// 6070-6078): empty content plus the recovered argument tails, the
		// usage, the assembled message's structured-output `parsed`, and
		// its response_metadata minus the id. This is the stream's terminal
		// chunk.
		chunk := messages.AI("")
		chunk.ContentBlocks = tailBlocks
		chunk.UsageMetadata = output.UsageMetadata
		if parsed, ok := output.AdditionalKwargs["parsed"]; ok {
			chunk.AdditionalKwargs = map[string]any{"parsed": parsed}
		}
		finalMetadata := make(map[string]any, len(output.ResponseMetadata))
		maps.Copy(finalMetadata, output.ResponseMetadata)
		delete(finalMetadata, "id")
		chunk.ResponseMetadata = finalMetadata
		if err := emitStream(ctx, s.cfg, chunk); err != nil {
			return messages.Message{}, false, err
		}
		finalChunk := chunk
		if err := emit(ctx, s.cfg, callbacks.EventChatModelEnd, nil, output, nil); err != nil {
			return messages.Message{}, false, err
		}
		return finalChunk, true, nil
	case "error", "response.failed":
		// A transient server-error code is retryable like an HTTP 5xx
		// (#41952); other in-band errors stay plain errors with the
		// code prefixing the message (base.py:5745).
		code, message := event.Code, event.Message
		if code == "" && message == "" {
			if eventType == "response.failed" && event.Response != nil {
				// The failure rides the response payload
				// (base.py:5732-5743): response.error, or the bare
				// "Response {id} failed." text when absent.
				if event.Response.Error != nil {
					code = event.Response.Error.Code
					message = event.Response.Error.Message
				} else {
					message = fmt.Sprintf("Response %s failed.", event.Response.ID)
				}
			} else {
				// Gateway fallback for the nested spelling.
				code = event.Error.Code
				message = event.Error.Message
			}
		}
		err := streamServerError(eventType, code, message)
		_ = s.emitError(ctx, err)
		return messages.Message{}, false, err
	default:
		return messages.Message{}, false, nil
	}
}

// advance ports Python's _advance (base.py:5729-5778): identifies updates in
// output or sub-indexes and increments the running content-block counter
// accordingly. A nil subIdx tracks item-level blocks; an int subIdx tracks
// sub-blocks inside one item (each part of a multi-part message gets its own
// block).
func (s *responseStream) advance(itemID string, outputIdx int, subIdx *int) int {
	if pinned, ok := s.itemOutputIndices[itemID]; ok {
		outputIdx = pinned
	}
	if subIdx == nil {
		if s.currentOutputIndex != outputIdx {
			s.currentIndex++
		}
	} else {
		if s.currentOutputIndex != outputIdx || s.currentSubIndex != *subIdx {
			s.currentIndex++
		}
		s.currentSubIndex = *subIdx
	}
	s.currentOutputIndex = outputIdx
	return s.currentIndex
}

// functionCallIndex ports Python's _function_call_index (base.py:5780-5784):
// a known item keeps the content index it started on; an unknown one
// advances the counter and pins it.
func (s *responseStream) functionCallIndex(itemID string, outputIdx int) int {
	if index, ok := s.toolIndexByID[itemID]; ok {
		return index
	}
	index := s.advance(itemID, outputIdx, nil)
	if itemID != "" {
		s.toolIndexByID[itemID] = index
	}
	return index
}

func (s *responseStream) emitError(ctx context.Context, err error) error {
	return emit(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
}

// argsByID returns the streamed args accumulation for the item id, falling
// back to the per-index accumulation when the stream carries no item ids.
func (s *responseStream) argsByID(itemID, fallback string) string {
	if itemID == "" {
		return fallback
	}
	if args, ok := s.toolArgsByID[itemID]; ok {
		return args
	}
	return fallback
}

// recordArgsByID applies Python's _remaining_function_call_arguments state
// update (base.py:5696-5705): the accumulation advances to the full
// arguments only when they extend what was streamed (a prefix); a divergent
// payload corrects nothing.
func (s *responseStream) recordArgsByID(itemID, full string) {
	if itemID == "" {
		return
	}
	streamed := s.toolArgsByID[itemID]
	if strings.HasPrefix(full, streamed) {
		s.toolArgsByID[itemID] = full
	}
}

// remainingArgsTail forwards the missing suffix of a completed function
// call's arguments as one final slice, mirroring Python's
// _remaining_function_call_arguments (base.py:5696-5705): the done event
// carries the full arguments, but re-sending them whole would double the
// merged args — only the never-streamed tail goes out, and assembly stays
// the consumer's job (issue #1). A done payload that diverges from what was
// streamed (not a prefix) corrects nothing, like Python returning "".
func (s *responseStream) remainingArgsTail(ctx context.Context, index int, streamed, full string) (messages.Message, bool, error) {
	if full == "" || !strings.HasPrefix(full, streamed) {
		return messages.Message{}, false, nil
	}
	remaining := full[len(streamed):]
	if remaining == "" {
		return messages.Message{}, false, nil
	}
	chunk := messages.AI("")
	chunk.ContentBlocks = []messages.ContentBlock{messages.ToolCallChunkBlock{
		Args:  remaining,
		Index: index,
	}}
	if err := emitStream(ctx, s.cfg, chunk); err != nil {
		return messages.Message{}, false, err
	}
	return chunk, true, nil
}

func emitStream(ctx context.Context, cfg runnables.Config, chunk messages.Message) error {
	return providerutil.EmitStream(ctx, cfg, chunk)
}

type streamEvent struct {
	Type  string `json:"type"`
	Delta string `json:"delta"`
	Text  string `json:"text"`
	// Annotation rides response.output_text.annotation.added.
	Annotation   map[string]any `json:"annotation"`
	OutputIndex  int            `json:"output_index"`
	ContentIndex int            `json:"content_index"`
	SummaryIndex int            `json:"summary_index"`
	ItemID       string         `json:"item_id"`
	Refusal      string         `json:"refusal"`
	// Input carries response.custom_tool_call_input.done's full input (langchain
	// PR #42388; the delta event streams the same field incrementally).
	Input     string           `json:"input"`
	Item      outputItem       `json:"item"`
	Part      reasoningPart    `json:"part"`
	Name      string           `json:"name"`
	Arguments string           `json:"arguments"`
	Response  *responsePayload `json:"response"`
	Error     streamError      `json:"error"`
	// Code and Message carry a top-level error event's payload (the real
	// Responses wire shape; base.py:5744-5748 reads chunk.code and
	// chunk.message directly).
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
}

type streamError struct {
	Message string `json:"message"`
	Code    string `json:"code"`
	Type    string `json:"type"`
}

// customToolCallState mirrors Python's _CustomToolCallState (langchain PR
// #42388): the streaming state of one Responses custom_tool_call item — its
// content index, the input streamed so far, the item fields already sent, and
// whether the {"__arg1": ...} wrapper is closed.
type customToolCallState struct {
	index         int
	input         string
	emittedFields map[string]struct{}
	closed        bool
	// started tracks whether the protocol content-block-start skeleton has
	// been emitted for this call (the function-call path's #41257 shape).
	started bool
}

// jsonQuoteValue returns s as the body of a JSON string literal with the
// surrounding quotes stripped — the Go form of Python's
// json.dumps(s)[1:-1] slices the custom-tool-call wrapper builds on.
func jsonQuoteValue(s string) string {
	encoded, err := json.Marshal(s)
	if err != nil {
		return ""
	}
	return string(encoded[1 : len(encoded)-1])
}

// nonNilCopy copies raw without nil values (Python's
// model_dump(exclude_none=True, mode="json", by_alias=True) — the wire dump
// with nulls dropped, keys already aliased).
func nonNilCopy(raw map[string]any) map[string]any {
	out := make(map[string]any, len(raw))
	for k, v := range raw {
		if v == nil {
			continue
		}
		out[k] = v
	}
	return out
}

// customToolCallStateFor ports Python's _custom_tool_call_state: a tracked
// item keeps the content index it started on; an unknown one advances the
// counter, pins it, and starts an empty state (a stream that sends input
// deltas with no output_item.added builds the call from the deltas).
func (s *responseStream) customToolCallStateFor(itemID string, outputIdx int) (*customToolCallState, int) {
	if state, ok := s.customToolCalls[itemID]; ok {
		return state, state.index
	}
	index := s.advance(itemID, outputIdx, nil)
	state := &customToolCallState{index: index, emittedFields: make(map[string]struct{})}
	s.customToolCalls[itemID] = state
	return state, index
}

// finishCustomToolCall ports Python's _finish_custom_tool_call (langchain PR
// #42388): appends any input not streamed yet, closes the {"__arg1": ...}
// wrapper when closing, and emits item fields first known at the end (status,
// caller, ...) without repeating fields already sent. Returns nil when there
// is nothing to emit (Python's empty-chunk suppression for done events).
func (s *responseStream) finishCustomToolCall(state *customToolCallState, fullInput string, index int, close bool, item *outputItem) ([]messages.ContentBlock, error) {
	var blocks []messages.ContentBlock
	remaining := ""
	if fullInput != "" && strings.HasPrefix(fullInput, state.input) {
		remaining = fullInput[len(state.input):]
		state.input = fullInput
	}
	closing := ""
	if close && !state.closed {
		closing = "\"}"
		state.closed = true
	}
	if remaining != "" {
		blocks = append(blocks, messages.NonStandardContentBlock{
			Type:  "custom_tool_call",
			Value: map[string]any{"input": remaining, "index": index},
		})
	}
	if remaining != "" || closing != "" {
		blocks = append(blocks, messages.ToolCallChunkBlock{
			Args:  jsonQuoteValue(remaining) + closing,
			Index: index,
		})
	}
	if item != nil {
		itemMap := nonNilCopy(item.Raw)
		delete(itemMap, "input")
		finalFields := map[string]any{}
		for k, v := range itemMap {
			if _, emitted := state.emittedFields[k]; emitted {
				continue
			}
			finalFields[k] = v
			state.emittedFields[k] = struct{}{}
		}
		if len(finalFields) > 0 {
			if _, ok := finalFields["type"]; !ok {
				finalFields["type"] = "custom_tool_call"
			}
			finalFields["index"] = index
			blocks = append(blocks, messages.ParseContentBlock(finalFields))
		}
	}
	if len(blocks) == 0 {
		return nil, nil
	}
	return blocks, nil
}

type streamToolCall struct {
	ID        string
	Name      string
	Arguments string
	// started tracks whether the call's content-block-start skeleton has been
	// emitted (#41257): it goes out once, on first observation of the call's
	// index; deltas carry only args slices from there on.
	started bool
}

// emitToolCallStart emits the content-block-start skeleton for a streamed
// function call (#41257): a tool_call_chunk carrying the call's id/name and
// provider index with empty args. Fields that arrive late ride the call's
// content-block-finish.
func (s *responseStream) emitToolCallStart(ctx context.Context, index int, call *streamToolCall) error {
	if call.started {
		return nil
	}
	call.started = true
	return s.emitProtocol(ctx, streamevents.Event{
		Event: streamevents.EventContentBlockStart,
		Index: index,
		Content: messages.ToolCallChunkBlock{
			ID:    call.ID,
			Name:  call.Name,
			Args:  "",
			Index: index,
		},
	})
}

type streamTextBlock struct {
	started bool
	text    string
}

type streamReasoningBlock struct {
	item outputItem
	text string
}

type reasoningPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

func (s *responseStream) emitProtocol(ctx context.Context, event streamevents.Event) error {
	return providerutil.EmitProtocol(ctx, s.cfg, &s.protocolStarted, event)
}

func (s *responseStream) emitTextDelta(ctx context.Context, index int, text string) error {
	block := s.textBlocks[index]
	if block == nil {
		block = &streamTextBlock{}
		s.textBlocks[index] = block
	}
	if !block.started {
		block.started = true
		if err := s.emitProtocol(ctx, streamevents.Event{
			Event: streamevents.EventContentBlockStart,
			Index: index,
			Content: messages.TextBlock{
				Text: "",
			},
		}); err != nil {
			return err
		}
	}
	block.text += text
	return s.emitProtocol(ctx, streamevents.Event{
		Event: streamevents.EventContentBlockDelta,
		Index: index,
		Delta: messages.NonStandardContentBlock{
			Type:  "text-delta",
			Value: map[string]any{"text": text},
		},
	})
}

func (s *responseStream) finishTextBlock(ctx context.Context, index int) error {
	block := s.textBlocks[index]
	if block == nil || !block.started {
		return nil
	}
	delete(s.textBlocks, index)
	return s.emitProtocol(ctx, streamevents.Event{
		Event: streamevents.EventContentBlockFinish,
		Index: index,
		Content: messages.TextBlock{
			Text: block.text,
		},
	})
}

func (s *responseStream) finishOpenTextBlocks(ctx context.Context) error {
	for index := range s.textBlocks {
		if err := s.finishTextBlock(ctx, index); err != nil {
			return err
		}
	}
	return nil
}

func (s *responseStream) emitOutputItemStart(ctx context.Context, index int, item outputItem) (messages.Message, bool, error) {
	block := contentBlockFromOutputItem(item, index)
	if err := s.emitProtocol(ctx, streamevents.Event{
		Event:   streamevents.EventContentBlockStart,
		Index:   index,
		Content: block,
	}); err != nil {
		return messages.Message{}, false, err
	}
	chunk := messages.AI("")
	chunk.ContentBlocks = []messages.ContentBlock{block}
	if err := emitStream(ctx, s.cfg, chunk); err != nil {
		return messages.Message{}, false, err
	}
	return chunk, true, nil
}

func (s *responseStream) emitOutputItemFinish(ctx context.Context, index int, item outputItem) error {
	block := contentBlockFromOutputItem(item, index)
	if item.Type == "reasoning" {
		if reasoning := s.reasoningBlocks[index]; reasoning != nil {
			if reasoning.text != "" {
				m := messages.BlockToMap(block)
				m["reasoning"] = reasoning.text
				block = messages.ParseContentBlock(m)
			}
			delete(s.reasoningBlocks, index)
		}
	}
	return s.emitProtocol(ctx, streamevents.Event{
		Event:   streamevents.EventContentBlockFinish,
		Index:   index,
		Content: block,
	})
}

func contentBlockFromOutputItem(item outputItem, index int) messages.ContentBlock {
	m := make(map[string]any, len(item.Raw)+2)
	maps.Copy(m, item.Raw)
	if m["type"] == nil {
		m["type"] = item.Type
	}
	m["index"] = index
	return messages.ParseContentBlock(m)
}

func isProtocolOutputItem(itemType string) bool {
	switch itemType {
	case "reasoning",
		"web_search_call",
		"file_search_call",
		"code_interpreter_call",
		"custom_tool_call",
		"computer_call",
		"mcp_call",
		"mcp_list_tools",
		"mcp_approval_request",
		"image_generation_call",
		"tool_search_call",
		"tool_search_output",
		"apply_patch_call",
		"apply_patch_call_output",
		// Persistent-reasoning timing items (langchain PR #42490): streamed
		// like the other built-in output items — whole dump plus the running
		// content index — instead of being dropped.
		"reasoning_deadline",
		"current_time_reminder",
		"clock_call",
		"clock_call_output",
		"compaction":
		return true
	default:
		return false
	}
}

func (s *responseStream) upsertReasoningBlock(index int) *streamReasoningBlock {
	block := s.reasoningBlocks[index]
	if block == nil {
		block = &streamReasoningBlock{}
		s.reasoningBlocks[index] = block
	}
	return block
}

func (s *responseStream) upsertToolCall(index int) *streamToolCall {
	call := s.toolCalls[index]
	if call == nil {
		call = &streamToolCall{}
		s.toolCalls[index] = call
	}
	return call
}

func (c streamToolCall) toToolCall() (messages.ToolCall, bool) {
	toolCall := messages.ToolCall{
		ID:   c.ID,
		Name: c.Name,
	}
	if c.Arguments == "" {
		return toolCall, true
	}
	if err := json.Unmarshal([]byte(c.Arguments), &toolCall.Args); err != nil {
		return messages.ToolCall{}, false
	}
	return toolCall, true
}
