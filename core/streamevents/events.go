package streamevents

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
)

// EventName identifies a chat stream protocol event. The names match the
// LangChain v3 content-block streaming protocol.
type EventName string

const (
	EventMessageStart       EventName = "message-start"
	EventContentBlockStart  EventName = "content-block-start"
	EventContentBlockDelta  EventName = "content-block-delta"
	EventContentBlockFinish EventName = "content-block-finish"
	EventMessageFinish      EventName = "message-finish"
)

// ToolCallDeltaType tags the wire shape (#41257) for streamed tool-call args:
// a content-block-delta whose payload carries only the incremental args
// slice. The call's id, name, and provider index arrive on its
// content-block-start skeleton; fields that arrive late ride its
// content-block-finish. Legacy producers that repeat id/name on every delta
// keep the "tool_call_chunk" delta type; the consumer accepts both.
const ToolCallDeltaType = "tool-call-delta"

// Event is a provider-neutral chat streaming protocol event.
type Event struct {
	Event   EventName             `json:"event"`
	Index   int                   `json:"index,omitzero"`
	Content messages.ContentBlock `json:"content,omitempty"`
	Delta   messages.ContentBlock `json:"delta,omitempty"`
	Output  messages.Message      `json:"output,omitempty"`
	Extra   map[string]any        `json:"extra,omitempty"`
}

// ChatModelStream projects v3 content-block protocol events into typed views.
//
// It is the Go equivalent of Python's ChatModelStream projection surface:
// text and reasoning accumulate from content-block-delta events, tool calls
// finalize from content-block-finish events, and Output returns the assembled
// AI message after message-finish. The input is only the provider-neutral
// streamevents.Event protocol; provider-native payload normalization belongs in
// adapters.
type ChatModelStream struct {
	events []Event

	textDeltas       []string
	reasoningDeltas  []string
	textByBlock      map[int]string
	reasoningByBlock map[int]string
	blocks           map[int]map[string]any

	toolChunks       map[int]toolChunk
	toolCalls        []messages.ToolCall
	invalidToolCalls []messages.InvalidToolCall

	output messages.Message
	done   bool
	err    error
}

type toolChunk struct {
	ID   string
	Name string
	Args string
}

// NewChatModelStream creates an empty typed projection accumulator.
func NewChatModelStream() *ChatModelStream {
	return &ChatModelStream{
		textByBlock:      make(map[int]string),
		reasoningByBlock: make(map[int]string),
		blocks:           make(map[int]map[string]any),
		toolChunks:       make(map[int]toolChunk),
	}
}

// Dispatch records and applies one v3 protocol event.
func (s *ChatModelStream) Dispatch(event Event) {
	if s.done {
		return
	}
	s.events = append(s.events, cloneEvent(event))
	switch event.Event {
	case EventContentBlockStart:
		s.startBlock(event.Index, event.Content)
	case EventContentBlockDelta:
		s.pushDelta(event.Index, event.Delta)
	case EventContentBlockFinish:
		s.finishBlock(event.Index, event.Content)
	case EventMessageFinish:
		s.finish(event.Output)
	}
}

// Fail marks the stream complete with an error.
func (s *ChatModelStream) Fail(err error) {
	s.err = err
	s.done = true
}

// Done reports whether the stream has reached message-finish or failed.
func (s *ChatModelStream) Done() bool {
	return s.done
}

// Events returns a replayable copy of all raw protocol events seen so far.
func (s *ChatModelStream) Events() []Event {
	out := make([]Event, len(s.events))
	for i, event := range s.events {
		out[i] = cloneEvent(event)
	}
	return out
}

// TextDeltas returns a copy of streamed text deltas.
func (s *ChatModelStream) TextDeltas() []string {
	return append([]string(nil), s.textDeltas...)
}

// Text returns the final text projection, or the current delta sum mid-stream.
func (s *ChatModelStream) Text() string {
	if len(s.textByBlock) > 0 {
		return joinIndexedStrings(s.textByBlock)
	}
	return joinStrings(s.textDeltas)
}

// ReasoningDeltas returns a copy of streamed reasoning deltas.
func (s *ChatModelStream) ReasoningDeltas() []string {
	return append([]string(nil), s.reasoningDeltas...)
}

// Reasoning returns the final reasoning projection, or current delta sum.
func (s *ChatModelStream) Reasoning() string {
	if len(s.reasoningByBlock) > 0 {
		return joinIndexedStrings(s.reasoningByBlock)
	}
	return joinStrings(s.reasoningDeltas)
}

// ToolCalls returns finalized client-side tool calls.
func (s *ChatModelStream) ToolCalls() []messages.ToolCall {
	return cloneToolCalls(s.toolCalls)
}

// InvalidToolCalls returns finalized invalid client-side tool calls.
func (s *ChatModelStream) InvalidToolCalls() []messages.InvalidToolCall {
	return messages.CloneInvalidToolCalls(s.invalidToolCalls)
}

// Usage returns the UsageMetadata from the final assembled message.
// It is only meaningful after Done() returns true (i.e., after message-finish).
// This is the Go equivalent of Python's ChatModelStream.usage projection.
func (s *ChatModelStream) Usage() messages.UsageMetadata {
	return s.output.UsageMetadata
}

// Output returns the assembled AI message after message-finish.
func (s *ChatModelStream) Output() (messages.Message, error) {
	if s.err != nil {
		return messages.Message{}, s.err
	}
	if !s.done {
		return messages.Message{}, fmt.Errorf("stream is not done")
	}
	return cloneMessage(s.output), nil
}

// startBlock seeds tool-call chunk state from a content-block-start
// skeleton (#41246): tool-call-delta events carry only args slices, so the
// start is the only place to learn the call's id and name. Other block types
// need nothing from their start.
func (s *ChatModelStream) startBlock(index int, block messages.ContentBlock) {
	if block == nil {
		return
	}
	m := messages.BlockToMap(block)
	if m["type"] != "tool_call_chunk" {
		return
	}
	chunk := s.toolChunks[index]
	if id, _ := m["id"].(string); id != "" && chunk.ID == "" {
		chunk.ID = id
	}
	if name, _ := m["name"].(string); name != "" && chunk.Name == "" {
		chunk.Name = name
	}
	if args, _ := m["args"].(string); args != "" {
		chunk.Args += args
	}
	s.toolChunks[index] = chunk
}

func (s *ChatModelStream) pushDelta(index int, delta messages.ContentBlock) {
	if delta == nil {
		return
	}
	m := messages.BlockToMap(delta)
	switch m["type"] {
	case "text-delta":
		text, _ := m["text"].(string)
		if text == "" {
			return
		}
		s.textDeltas = append(s.textDeltas, text)
		s.textByBlock[index] += text
	case "reasoning-delta":
		reasoning, _ := m["reasoning"].(string)
		if reasoning == "" {
			return
		}
		s.reasoningDeltas = append(s.reasoningDeltas, reasoning)
		s.reasoningByBlock[index] += reasoning
	case ToolCallDeltaType:
		args, _ := m["args"].(string)
		if args == "" {
			return
		}
		// Python parity (#41246): a delta whose start this stream never saw
		// is left to content-block-finish, which carries the call.
		chunk, ok := s.toolChunks[index]
		if !ok {
			return
		}
		chunk.Args += args
		s.toolChunks[index] = chunk
	case "tool_call_chunk":
		chunk := s.toolChunks[index]
		if id, _ := m["id"].(string); id != "" && chunk.ID == "" {
			chunk.ID = id
		}
		if name, _ := m["name"].(string); name != "" && chunk.Name == "" {
			chunk.Name = name
		}
		if args, _ := m["args"].(string); args != "" {
			chunk.Args += args
		}
		s.toolChunks[index] = chunk
	}
}

func (s *ChatModelStream) finishBlock(index int, block messages.ContentBlock) {
	if block == nil {
		return
	}
	m := cloneBlockMap(messages.BlockToMap(block))
	switch m["type"] {
	case "text":
		if text, _ := m["text"].(string); text != "" {
			s.textByBlock[index] = text
		}
		m["text"] = s.textByBlock[index]
		s.blocks[index] = m
	case "reasoning":
		if reasoning, _ := m["reasoning"].(string); reasoning != "" {
			s.reasoningByBlock[index] = reasoning
		}
		if reasoning := s.reasoningByBlock[index]; reasoning != "" {
			m["reasoning"] = reasoning
		}
		s.blocks[index] = m
	case "tool_call":
		call := toolCallFromMap(m)
		if !s.hasToolCallID(call.ID) {
			s.toolCalls = append(s.toolCalls, call)
		}
		s.dropToolChunksByID(call.ID, index)
		s.blocks[index] = m
	case "invalid_tool_call":
		call := toolCallFromMap(m)
		rawArgs, _ := m["args"].(string)
		s.invalidToolCalls = append(s.invalidToolCalls, messages.InvalidToolCall{
			Name: call.Name, ID: call.ID, Args: rawArgs,
			Err: "Failed to parse tool call arguments as JSON",
		})
		delete(s.toolChunks, index)
		s.blocks[index] = m
	default:
		s.blocks[index] = m
	}
}

func (s *ChatModelStream) finish(output messages.Message) {
	s.sweepToolChunks()
	message := output
	if message.Role == "" {
		message = messages.AI("")
	}
	// Preserve usage metadata and response metadata from the provider message;
	// overwrite content-level fields from accumulated stream projections.
	message.Content = s.Text()
	message.ContentBlocks = s.orderedBlocks()
	message.ToolCalls = cloneToolCalls(s.toolCalls)
	message.InvalidToolCalls = messages.CloneInvalidToolCalls(s.invalidToolCalls)
	// The message-finish output carries the finish fields the provider set,
	// with the provider-agnostic corrections applied (#41926): a refusal
	// wins over any normalized reason, and a normalized stop with tool
	// calls becomes tool_call.
	hasToolCalls := len(message.ToolCalls) > 0 || len(message.InvalidToolCalls) > 0
	if corrected := FinishReasonFields(message.ResponseMetadata, hasToolCalls, hasRefusalBlock(message)); len(corrected) > 0 {
		if message.ResponseMetadata == nil {
			message.ResponseMetadata = map[string]any{}
		}
		for key, value := range corrected {
			message.ResponseMetadata[key] = value
		}
	}
	s.output = message
	s.done = true
}

// hasToolCallID reports whether a call with the id was already finalized.
// Anonymous calls (empty id) can never match, mirroring Python's v1
// dedupe-by-id (ai.py init_tool_calls), which leaves index-less chunks alone.
func (s *ChatModelStream) hasToolCallID(id string) bool {
	if id == "" {
		return false
	}
	for _, call := range s.toolCalls {
		if call.ID == id {
			return true
		}
	}
	return false
}

// dropToolChunksByID retires the slice-accumulated chunk for an assembled
// call: an id-bearing finish closes every toolChunk with that id (at any
// index, so a finish arriving under a different wire index cannot leave a
// duplicate for sweepToolChunks), and drops its stale block. Anonymous calls
// only close the chunk at the finishing index.
func (s *ChatModelStream) dropToolChunksByID(id string, index int) {
	delete(s.toolChunks, index)
	delete(s.blocks, index)
	if id == "" {
		return
	}
	for chunkIndex, chunk := range s.toolChunks {
		if chunk.ID == id {
			delete(s.toolChunks, chunkIndex)
			delete(s.blocks, chunkIndex)
		}
	}
}

func (s *ChatModelStream) sweepToolChunks() {
	indexes := slices.Sorted(maps.Keys(s.toolChunks))
	for _, index := range indexes {
		chunk := s.toolChunks[index]
		// An id already finalized by an assembled finish must not sweep back
		// in (Python's v1 id dedupe); anonymous chunks always sweep.
		if s.hasToolCallID(chunk.ID) {
			delete(s.toolChunks, index)
			continue
		}
		call := messages.ToolCall{ID: chunk.ID, Name: chunk.Name}
		if chunk.Args != "" {
			if err := json.Unmarshal([]byte(chunk.Args), &call.Args); err != nil {
				s.invalidToolCalls = append(s.invalidToolCalls, messages.InvalidToolCall{
					Name: chunk.Name, ID: chunk.ID, Args: chunk.Args,
					Err: "Failed to parse tool call arguments as JSON",
				})
				s.blocks[index] = map[string]any{
					"type": "invalid_tool_call",
					"id":   chunk.ID,
					"name": chunk.Name,
					"args": chunk.Args,
				}
				continue
			}
		}
		s.toolCalls = append(s.toolCalls, call)
		s.blocks[index] = map[string]any{
			"type": "tool_call",
			"id":   chunk.ID,
			"name": chunk.Name,
			"args": call.Args,
		}
	}
	clear(s.toolChunks)
}

func (s *ChatModelStream) orderedBlocks() []messages.ContentBlock {
	if len(s.blocks) == 0 {
		return nil
	}
	indexes := slices.Sorted(maps.Keys(s.blocks))
	blocks := make([]messages.ContentBlock, 0, len(indexes))
	for _, index := range indexes {
		blocks = append(blocks, messages.ParseContentBlock(cloneBlockMap(s.blocks[index])))
	}
	return blocks
}

func toolCallFromMap(m map[string]any) messages.ToolCall {
	call := messages.ToolCall{}
	call.ID, _ = m["id"].(string)
	call.Name, _ = m["name"].(string)
	if args, ok := m["args"].(map[string]any); ok {
		call.Args = cloneMap(args)
	}
	return call
}

func joinIndexedStrings(values map[int]string) string {
	indexes := slices.Sorted(maps.Keys(values))
	var out strings.Builder
	for _, index := range indexes {
		out.WriteString(values[index])
	}
	return out.String()
}

func joinStrings(values []string) string {
	var out strings.Builder
	for _, value := range values {
		out.WriteString(value)
	}
	return out.String()
}

func cloneEvent(event Event) Event {
	event.Content = messages.CloneBlock(event.Content)
	event.Delta = messages.CloneBlock(event.Delta)
	event.Output = cloneMessage(event.Output)
	if event.Extra != nil {
		event.Extra = cloneMap(event.Extra)
	}
	return event
}

func cloneMessage(message messages.Message) messages.Message {
	message.ContentBlocks = cloneBlocks(message.ContentBlocks)
	message.ToolCalls = cloneToolCalls(message.ToolCalls)
	message.InvalidToolCalls = messages.CloneInvalidToolCalls(message.InvalidToolCalls)
	message.ResponseMetadata = cloneMap(message.ResponseMetadata)
	message.AdditionalKwargs = cloneMap(message.AdditionalKwargs)
	message.ProviderNativeEvent = cloneMap(message.ProviderNativeEvent)
	return message
}

func cloneBlocks(blocks []messages.ContentBlock) []messages.ContentBlock {
	if blocks == nil {
		return nil
	}
	out := make([]messages.ContentBlock, len(blocks))
	for i, block := range blocks {
		out[i] = messages.CloneBlock(block)
	}
	return out
}

// cloneBlockMap returns a shallow copy of m (nil-safe).
func cloneBlockMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	maps.Copy(out, m)
	return out
}

func cloneToolCalls(calls []messages.ToolCall) []messages.ToolCall {
	if calls == nil {
		return nil
	}
	out := make([]messages.ToolCall, len(calls))
	for i, call := range calls {
		out[i] = call
		out[i].Args = cloneMap(call.Args)
	}
	return out
}

func cloneMap(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	maps.Copy(out, in)
	return out
}
