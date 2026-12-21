package callbacks

import (
	"context"
	"fmt"
	"io"
	"maps"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputs"
)

// EventKind identifies a callback lifecycle event.
type EventKind string

const (
	// EventChatModelStart marks the start of a chat model invocation
	// (Python's on_chat_model_start).
	EventChatModelStart EventKind = "chat_model_start"
	// EventChatModelStream carries one streamed chat model message chunk
	// (Python's on_chat_model_stream).
	EventChatModelStream EventKind = "chat_model_stream"
	// EventChatModelProtocol carries one v3 streaming-protocol event (a
	// streamevents.Event) from a chat model, the typed content-block stream
	// projected by language.StreamEvents in place of legacy message chunks.
	EventChatModelProtocol EventKind = "chat_model_protocol"
	// EventChatModelEnd marks the successful completion of a chat model run
	// and carries the final message(s) (Python's on_chat_model_end).
	EventChatModelEnd EventKind = "chat_model_end"
	// EventChatModelError marks a failed chat model run and carries the
	// error (Python's on_chat_model_error).
	EventChatModelError EventKind = "chat_model_error"
	// EventLLMStart marks the start of a legacy text-completion LLM
	// invocation (Python's on_llm_start).
	EventLLMStart EventKind = "llm_start"
	// EventLLMStream carries one streamed text-completion chunk
	// (Python's on_llm_stream).
	EventLLMStream EventKind = "llm_stream"
	// EventLLMEnd marks the successful completion of an LLM run and carries
	// the final text(s) (Python's on_llm_end).
	EventLLMEnd EventKind = "llm_end"
	// EventLLMError marks a failed LLM run and carries the error
	// (Python's on_llm_error).
	EventLLMError EventKind = "llm_error"
	// EventToolStart marks the start of a tool invocation
	// (Python's on_tool_start).
	EventToolStart EventKind = "tool_start"
	// EventToolDelta carries one incremental chunk of a streamed tool call.
	// It is currently reserved: no core emitter produces it yet.
	EventToolDelta EventKind = "tool_delta"
	// EventToolEnd marks the successful completion of a tool run and
	// carries its output (Python's on_tool_end).
	EventToolEnd EventKind = "tool_end"
	// EventToolError marks a failed tool run and carries the error
	// (Python's on_tool_error).
	EventToolError EventKind = "tool_error"
	// EventRetrieverStart marks the start of a retriever call
	// (Python's on_retriever_start).
	EventRetrieverStart EventKind = "retriever_start"
	// EventRetrieverEnd marks the completion of a retriever call and
	// carries the retrieved documents (Python's on_retriever_end).
	EventRetrieverEnd EventKind = "retriever_end"
	// EventRetrieverError marks a failed retriever call and carries the
	// error (Python's on_retriever_error).
	EventRetrieverError EventKind = "retriever_error"
)

// Chain lifecycle events mark the start, per-chunk streaming, completion, and
// failure of Runnable-level runs. The core/runnables combinators (Func, Pipe /
// SeqN, Each, Router, Branch, Pick, WithFallbacks, Retry, Assign, Passthrough)
// emit these for their own runs when the caller's Config carries a non-empty
// callback manager; each child invocation gets a freshly minted run ID so
// events pair into a run tree via RunID/ParentID. Bind is a transparent
// pass-through and emits nothing. Consumers can reconstruct nesting by
// resolving each event's ParentID against earlier EventChainStart RunIDs.
const (
	// EventChainStart marks the start of a runnable-level (chain) run.
	EventChainStart EventKind = "chain_start"
	// EventChainStream carries one intermediate output chunk from a chain
	// run.
	EventChainStream EventKind = "chain_stream"
	// EventChainEnd marks the successful completion of a chain run and
	// carries its final output.
	EventChainEnd EventKind = "chain_end"
	// EventChainError marks a failed chain run and carries the error.
	EventChainError EventKind = "chain_error"
)

// Event is the normalized tracing payload emitted by runnables, models, tools,
// retrievers, and vector stores.
type Event struct {
	Kind     EventKind      `json:"kind"`
	Name     string         `json:"name,omitempty"`
	RunID    string         `json:"run_id,omitempty"`
	ParentID string         `json:"parent_id,omitempty"`
	Tags     []string       `json:"tags,omitempty"`
	Metadata map[string]any `json:"metadata,omitempty"`
	Input    any            `json:"input,omitempty"`
	Output   any            `json:"output,omitempty"`
	Chunk    any            `json:"chunk,omitempty"`
	Error    string         `json:"error,omitempty"`
	// Status carries an explicit run status for error paths: "cancelled" or
	// "interrupted" (#41785). An empty status means the server derives it.
	Status string `json:"status,omitempty"`
	// Err preserves the original error so tracers can derive an explicit
	// run status (cancelled/interrupted). It is not serialized.
	Err       error     `json:"-"`
	Timestamp time.Time `json:"timestamp"`
}

// Handler receives callback events.
type Handler interface {
	HandleEvent(ctx context.Context, event Event) error
}

// Manager fans callback events out to handlers.
type Manager struct {
	handlers []Handler
	tags     []string
	metadata map[string]any
	parentID string
}

// NewManager creates a callback manager.
func NewManager(handlers ...Handler) Manager {
	return Manager{handlers: append([]Handler(nil), handlers...)}
}

// WithTags returns a manager that appends inherited tags to every event.
func (m Manager) WithTags(tags ...string) Manager {
	m.tags = append(append([]string(nil), m.tags...), tags...)
	return m
}

// WithMetadata returns a manager that merges inherited metadata into every
// event. Event metadata wins on key conflicts.
func (m Manager) WithMetadata(metadata map[string]any) Manager {
	if len(metadata) == 0 {
		return m
	}
	merged := make(map[string]any, len(m.metadata)+len(metadata))
	maps.Copy(merged, m.metadata)
	maps.Copy(merged, metadata)
	m.metadata = merged
	return m
}

// WithParentRunID returns a manager that fills missing event parent IDs.
func (m Manager) WithParentRunID(parentID string) Manager {
	m.parentID = parentID
	return m
}

// Child returns a manager for child runs that inherits handlers, tags, and
// metadata while assigning a default parent run ID.
func (m Manager) Child(parentID string) Manager {
	return m.WithParentRunID(parentID)
}

// Emit sends an event to all handlers.
func (m Manager) Emit(ctx context.Context, event Event) error {
	event = m.prepareEvent(event)
	for _, handler := range m.handlers {
		if err := handler.HandleEvent(ctx, event); err != nil {
			return err
		}
	}
	return nil
}

// HandleEvent lets a Manager be nested inside another Manager.
func (m Manager) HandleEvent(ctx context.Context, event Event) error {
	return m.Emit(ctx, event)
}

// managerContextKey is the context-value key under which ContextWithManager
// installs a Manager.
type managerContextKey struct{}

// ContextWithManager returns a derived ctx carrying manager, so code deeper
// in the call stack (e.g. a graph node) can discover it via ManagerFromContext
// and fan it into runnable configs (runnables.WithCallbacks). It is a plain
// carrier: installing a manager changes no behavior by itself.
func ContextWithManager(ctx context.Context, manager Manager) context.Context {
	return context.WithValue(ctx, managerContextKey{}, manager)
}

// ManagerFromContext returns the Manager installed in ctx by
// ContextWithManager, or the zero Manager and false when ctx carries none.
// Callers should check the boolean: the zero Manager has no handlers, so
// emitting through it silently drops events.
func ManagerFromContext(ctx context.Context) (Manager, bool) {
	manager, ok := ctx.Value(managerContextKey{}).(Manager)
	return manager, ok
}

// Empty reports whether the manager has handlers.
func (m Manager) Empty() bool {
	return len(m.handlers) == 0
}

func (m Manager) prepareEvent(event Event) Event {
	if event.Timestamp.IsZero() {
		event.Timestamp = time.Now().UTC()
	}
	if event.ParentID == "" {
		event.ParentID = m.parentID
	}
	if len(m.tags) > 0 || len(event.Tags) > 0 {
		tags := make([]string, 0, len(m.tags)+len(event.Tags))
		tags = append(tags, m.tags...)
		tags = append(tags, event.Tags...)
		event.Tags = tags
	}
	if len(m.metadata) > 0 || len(event.Metadata) > 0 {
		metadata := make(map[string]any, len(m.metadata)+len(event.Metadata))
		maps.Copy(metadata, m.metadata)
		maps.Copy(metadata, event.Metadata)
		event.Metadata = metadata
	}
	return event
}

// StdOutHandler writes human-readable lifecycle events to an io.Writer.
type StdOutHandler struct {
	Writer io.Writer
}

// NewStdOutHandler creates a stdout callback handler.
func NewStdOutHandler(writer io.Writer) StdOutHandler {
	if writer == nil {
		writer = os.Stdout
	}
	return StdOutHandler{Writer: writer}
}

// HandleEvent writes selected lifecycle events.
func (h StdOutHandler) HandleEvent(_ context.Context, event Event) error {
	writer := h.Writer
	if writer == nil {
		writer = os.Stdout
	}
	switch event.Kind {
	case EventChatModelStart, EventLLMStart, EventToolStart, EventRetrieverStart:
		_, err := fmt.Fprintf(writer, "\n> Entering %s %s...\n", eventLabel(event.Kind), event.Name)
		return err
	case EventChatModelEnd, EventLLMEnd, EventToolEnd, EventRetrieverEnd:
		_, err := fmt.Fprintf(writer, "> Finished %s %s.\n", eventLabel(event.Kind), event.Name)
		return err
	case EventChatModelError, EventLLMError, EventToolError, EventRetrieverError:
		_, err := fmt.Fprintf(writer, "> %s %s error: %s\n", eventLabel(event.Kind), event.Name, event.Error)
		return err
	default:
		return nil
	}
}

// StreamingStdOutHandler writes stream chunks to an io.Writer.
type StreamingStdOutHandler struct {
	Writer io.Writer
}

// NewStreamingStdOutHandler creates a streaming handler writing to writer; a
// nil writer falls back to os.Stdout (Python's StreamingStdOutCallbackHandler).
func NewStreamingStdOutHandler(writer io.Writer) StreamingStdOutHandler {
	if writer == nil {
		writer = os.Stdout
	}
	return StreamingStdOutHandler{Writer: writer}
}

// HandleEvent writes the text of chat-model and LLM stream chunks to the
// writer; every other event kind is ignored.
func (h StreamingStdOutHandler) HandleEvent(_ context.Context, event Event) error {
	if event.Kind != EventChatModelStream && event.Kind != EventLLMStream {
		return nil
	}
	writer := h.Writer
	if writer == nil {
		writer = os.Stdout
	}
	_, err := io.WriteString(writer, eventText(event.Chunk))
	return err
}

// FileHandler writes callback output to an opened file.
type FileHandler struct {
	file *os.File
}

// NewFileHandler opens a callback file. The caller should call Close.
func NewFileHandler(filename string, appendMode bool) (*FileHandler, error) {
	flag := os.O_CREATE | os.O_WRONLY
	if appendMode {
		flag |= os.O_APPEND
	} else {
		flag |= os.O_TRUNC
	}
	file, err := os.OpenFile(filename, flag, 0o644)
	if err != nil {
		return nil, err
	}
	return &FileHandler{file: file}, nil
}

// HandleEvent writes the event with the same format as StdOutHandler to the
// handler's file. It returns an error when the file is not open.
func (h *FileHandler) HandleEvent(ctx context.Context, event Event) error {
	if h == nil || h.file == nil {
		return fmt.Errorf("callback file is not open")
	}
	return NewStdOutHandler(h.file).HandleEvent(ctx, event)
}

// Close closes the underlying file. It is a no-op when the handler is nil or
// the file is already closed (Python's FileCallbackHandler relies on the
// caller closing the file; Go tracks it here).
func (h *FileHandler) Close() error {
	if h == nil || h.file == nil {
		return nil
	}
	err := h.file.Close()
	h.file = nil
	return err
}

// UsageMetadataHandler aggregates AI message usage by model name.
type UsageMetadataHandler struct {
	mu    sync.Mutex
	usage map[string]messages.UsageMetadata
}

// NewUsageMetadataHandler creates an empty usage aggregator.
func NewUsageMetadataHandler() *UsageMetadataHandler {
	return &UsageMetadataHandler{usage: map[string]messages.UsageMetadata{}}
}

// RawPayloads opts the handler out of payload-policy transforms
// (callbacks.RawPayloadHandler): usage aggregation is metering, not tracing —
// an omitting node policy must not destroy usage data (upstream #9486 keeps
// every non-tracer handler on the real payloads).
func (h *UsageMetadataHandler) RawPayloads() bool { return true }

// HandleEvent extracts usage metadata from AI messages in chat-model end
// events (model name taken from the message's response metadata, falling
// back to event metadata) and adds it to the per-model totals. Every other
// event kind is ignored.
func (h *UsageMetadataHandler) HandleEvent(_ context.Context, event Event) error {
	if event.Kind != EventChatModelEnd {
		return nil
	}
	for _, message := range outputMessages(event.Output) {
		if message.Role != messages.RoleAI {
			continue
		}
		modelName, _ := message.ResponseMetadata["model_name"].(string)
		if modelName == "" {
			modelName, _ = message.ResponseMetadata["model"].(string)
		}
		if modelName == "" {
			modelName, _ = event.Metadata["model_name"].(string)
		}
		if modelName == "" || message.UsageMetadata == (messages.UsageMetadata{}) {
			continue
		}
		h.add(modelName, message.UsageMetadata)
	}
	return nil
}

// Usage returns a defensive copy of usage aggregated by model name.
func (h *UsageMetadataHandler) Usage() map[string]messages.UsageMetadata {
	h.mu.Lock()
	defer h.mu.Unlock()
	out := make(map[string]messages.UsageMetadata, len(h.usage))
	maps.Copy(out, h.usage)
	return out
}

func (h *UsageMetadataHandler) add(modelName string, usage messages.UsageMetadata) {
	h.mu.Lock()
	defer h.mu.Unlock()
	current := h.usage[modelName]
	current.InputTokens += usage.InputTokens
	current.OutputTokens += usage.OutputTokens
	current.TotalTokens += usage.TotalTokens
	h.usage[modelName] = current
}

// Recorder is an in-memory callback handler for tests.
type Recorder struct {
	mu     sync.Mutex
	events []Event
}

// NewRecorder creates an event recorder.
func NewRecorder() *Recorder {
	return &Recorder{}
}

// HandleEvent records an event.
func (r *Recorder) HandleEvent(_ context.Context, event Event) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, cloneEvent(event))
	return nil
}

// Events returns recorded events.
func (r *Recorder) Events() []Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Event, len(r.events))
	for i, event := range r.events {
		out[i] = cloneEvent(event)
	}
	return out
}

func cloneEvent(event Event) Event {
	event.Tags = append([]string(nil), event.Tags...)
	event.Metadata = maps.Clone(event.Metadata)
	return event
}

func eventLabel(kind EventKind) string {
	value := string(kind)
	value = strings.TrimSuffix(value, "_start")
	value = strings.TrimSuffix(value, "_stream")
	value = strings.TrimSuffix(value, "_end")
	value = strings.TrimSuffix(value, "_error")
	return strings.ReplaceAll(value, "_", " ")
}

func eventText(value any) string {
	switch v := value.(type) {
	case nil:
		return ""
	case string:
		return v
	case messages.Message:
		return messages.Text(v)
	case fmt.Stringer:
		return v.String()
	default:
		return fmt.Sprint(v)
	}
}

func outputMessages(value any) []messages.Message {
	switch v := value.(type) {
	case messages.Message:
		return []messages.Message{v}
	case []messages.Message:
		return v
	case outputs.ChatGeneration:
		return []messages.Message{v.Message}
	case outputs.ChatResult:
		out := make([]messages.Message, len(v.Generations))
		for i, generation := range v.Generations {
			out[i] = generation.Message
		}
		return out
	default:
		return nil
	}
}
