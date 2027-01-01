package language

import (
	"context"
	"fmt"
	"maps"
	"sync"
	"unicode"

	"github.com/google/uuid"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/ratelimiters"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/modelprofiles"
)

// ChatModelCapabilities describes optional behavior supported by a chat model.
type ChatModelCapabilities struct {
	ToolCalling      bool
	ToolChoice       bool
	StructuredOutput bool
	JSONMode         bool
	ImageInputs      bool
	ImageURLs        bool
	AudioInputs      bool
	PDFInputs        bool
	VideoInputs      bool
	UsageMetadata    bool
	Streaming        bool
}

// ModelProfile returns a model profile-shaped view of the capabilities.
func (c ChatModelCapabilities) ModelProfile() modelprofiles.Profile {
	return modelprofiles.Profile{
		"text_inputs":         true,
		"text_outputs":        true,
		"image_inputs":        c.ImageInputs,
		"image_url_inputs":    c.ImageURLs,
		"audio_inputs":        c.AudioInputs,
		"pdf_inputs":          c.PDFInputs,
		"video_inputs":        c.VideoInputs,
		"tool_calling":        c.ToolCalling,
		"tool_choice":         c.ToolChoice,
		"structured_output":   c.StructuredOutput,
		"tool_call_streaming": c.Streaming && c.ToolCalling,
	}
}

// ChatModel is the common interface for conversational models.
type ChatModel interface {
	runnables.Runnable[[]messages.Message, messages.Message]
	BindTools(boundTools []tools.Tool) (ChatModel, error)
	Capabilities() ChatModelCapabilities
}

// ToolChoice constrains how a model with bound tools must call them — the Go
// form of Python's bind_tools(tool_choice=...). The zero value means "no
// constraint" (the provider default). Recognized modes are ToolChoiceAuto,
// ToolChoiceNone, and ToolChoiceAny; any other non-empty string names the
// specific tool the model must call (Python's str form). Providers translate
// these to their native shapes (e.g. OpenAI maps "any" to "required",
// Anthropic to {"type":"any"}).
type ToolChoice string

const (
	// ToolChoiceAuto lets the model decide whether to call a tool.
	ToolChoiceAuto ToolChoice = "auto"
	// ToolChoiceNone forbids tool calls.
	ToolChoiceNone ToolChoice = "none"
	// ToolChoiceAny forces the model to call at least one tool. This is what
	// an agent's ToolStrategy structured-output path uses so the model must
	// answer through the schema tool (langchain factory.py:1388).
	ToolChoiceAny ToolChoice = "any"
)

// BindToolsOptions carries the optional bind_tools kwargs from Python's
// BaseChatModel.bind_tools(tools, *, tool_choice=None, **kwargs)
// (langchain_core/language_models/chat_models.py:2338-2344). The zero value
// requests no constraint and no parallel-tool-calls override.
type BindToolsOptions struct {
	// ToolChoice constrains tool calling (see ToolChoice). Empty = no
	// constraint.
	ToolChoice ToolChoice
	// ParallelToolCalls enables/disables parallel tool calls. nil leaves the
	// provider default. Providers without a payload field for it ignore it
	// (see each adapter's godoc).
	ParallelToolCalls *bool
	// Strict is the schema-strictness hint Python passes as bind_tools'
	// strict kwarg (openai base.py:2963-2966: function_calling structured
	// output binds strict alongside tool_choice). nil means unset (Python
	// strict=None — the provider default); non-nil values are explicit
	// hints. Providers without a strict payload field ignore it.
	Strict *bool
}

// ToolBinder is the optional capability interface for chat models that accept
// bind_tools options such as tool_choice. It exists so BindTools' signature
// stays stable: models that only implement ChatModel keep working unchanged,
// while models implementing ToolBinder additionally receive the options.
//
// Implementations MUST treat BindTools(tools) as equivalent to
// BindToolsWithOptions(tools, BindToolsOptions{}) — a zero-value opts call
// binds the tools exactly like the base method.
type ToolBinder interface {
	BindToolsWithOptions(boundTools []tools.Tool, opts BindToolsOptions) (ChatModel, error)
}

// FinishSignalChecker is the optional capability interface for chat models
// that know whether their streams must end with a finish signal. It is the Go
// stand-in for Python's require_finish_signal tri-state plus the integration
// override of _requires_finish_signal (chat_models.py:618-641, #42321):
// Python's BaseChatModel defaults the check off (bool(None)) and integrations
// whose APIs always send a finish signal override the hook to
// `require_finish_signal is not False`; Go has no base-class hook, so models
// implement RequiresFinishSignal() to report the effective value and
// StreamEvents consults the interface. Core's default stays off: a ChatModel
// that does not implement the interface is never checked.
type FinishSignalChecker interface {
	RequiresFinishSignal() bool
}

// DisabledParamsFilterer is the optional capability interface for chat models
// that must drop bind_tools options the provider has disabled. It mirrors
// OpenAI's BaseChatOpenAI._filter_disabled_params (base.py:3055-3068), which
// with_structured_output applies when assembling bind kwargs for
// function_calling (base.py:2964) and json_schema (base.py:3056): a disabled
// parameter with a nil value set is dropped entirely, and one whose value set
// contains the pending value drops just that value. The structured-output
// assembly site applies the filter after building BindToolsOptions and before
// BindToolsWithOptions; BindToolsWithOptions itself does NOT filter, matching
// Python where bind_tools does not filter either.
type DisabledParamsFilterer interface {
	FilterDisabledParams(opts BindToolsOptions) BindToolsOptions
}

// FakeChatModel is a deterministic chat model for unit tests and standard
// conformance suites.
type FakeChatModel struct {
	mu              sync.Mutex
	responses       []messages.Message
	cursor          *fakeCursor
	streamChunks    []messages.Message
	invokeError     error
	streamError     error
	boundTools      []tools.Tool
	boundToolChoice ToolChoice
	capabilities    ChatModelCapabilities
	rateLimiter     ratelimiters.RateLimiter
	profile         modelprofiles.Profile
}

// fakeCursor tracks which scripted response is next. It carries its own lock
// so a FakeChatModel and its bound copies (each with an independent mutex)
// can safely advance the same position. Sharing mirrors Python's
// GenericFakeChatModel: bind_tools returns a shallow copy whose messages
// iterator is the same object, so an agent that re-binds tools every round
// still consumes the scripted sequence in order instead of resetting to the
// first response.
type fakeCursor struct {
	mu  sync.Mutex
	idx int
}

// next returns the current position modulo n and advances it, cycling like
// FakeMessagesListChatModel's wrap-around index.
func (c *fakeCursor) next(n int) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	i := c.idx % n
	c.idx++
	return i
}

// FakeChatModelOption configures a FakeChatModel.
type FakeChatModelOption func(*FakeChatModel)

// NewFakeChatModel creates a deterministic chat model. Responses configured
// via WithResponses are consumed in order, cycling when exhausted — the
// union of Python's FakeMessagesListChatModel (list cycling) and
// GenericFakeChatModel (per-call consumption, shared with bound copies, so
// multi-round agent loops with tool binding stream the scripted sequence).
func NewFakeChatModel(opts ...FakeChatModelOption) *FakeChatModel {
	model := &FakeChatModel{
		cursor: &fakeCursor{},
		capabilities: ChatModelCapabilities{
			Streaming:     true,
			UsageMetadata: true,
		},
	}
	for _, opt := range opts {
		opt(model)
	}
	return model
}

// WithResponses configures fixed responses returned by Invoke.
func WithResponses(responses ...messages.Message) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.responses = append([]messages.Message(nil), responses...)
	}
}

// WithStreamChunks configures a fixed chunk list replayed verbatim by every
// Stream call (a static double; the responses cursor does not advance). To
// script per-round streamed output in a multi-round agent loop, configure
// WithResponses instead and let Stream derive chunks from each consumed
// response.
func WithStreamChunks(chunks ...messages.Message) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.streamChunks = append([]messages.Message(nil), chunks...)
	}
}

// WithInvokeError makes Invoke fail with err right after the start event
// (#41820 test support): the emitted chat_model_error carries the model
// input, the same shape the partner adapters emit on invoke failures.
func WithInvokeError(err error) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.invokeError = err
	}
}

// WithStreamError makes Stream fail on the first pull (#41820 test support):
// the start event is emitted, then the wrapped stream errors and
// callbackStream emits chat_model_error carrying the model input.
func WithStreamError(err error) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.streamError = err
	}
}

// errStream is a Stream whose first Next returns a fixed error.
type errStream struct {
	err error
}

func (s *errStream) Next(context.Context) (messages.Message, bool, error) {
	return messages.Message{}, false, s.err
}

func (s *errStream) Close() error { return nil }

// WithCapabilities configures model capabilities.
// WithCapabilities replaces the fake's whole capability set (it does not
// merge with the Streaming+UsageMetadata defaults), mirroring how partner
// models declare their capabilities as one struct. To only add tool calling,
// restate what you need:
//
//	language.WithCapabilities(language.ChatModelCapabilities{
//		ToolCalling: true, Streaming: true,
//	})
func WithCapabilities(capabilities ChatModelCapabilities) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.capabilities = capabilities
	}
}

// WithRateLimiter configures a limiter acquired before invoke/stream calls.
func WithRateLimiter(limiter ratelimiters.RateLimiter) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.rateLimiter = limiter
	}
}

// WithModelProfile configures explicit model profile metadata.
func WithModelProfile(profile modelprofiles.Profile) FakeChatModelOption {
	return func(model *FakeChatModel) {
		model.profile = cloneProfile(profile)
	}
}

// Invoke returns the next configured response or an echo response.
func (m *FakeChatModel) Invoke(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (messages.Message, error) {
	if err := m.acquireRateLimit(ctx); err != nil {
		return messages.Message{}, err
	}
	cfg := runnables.NewConfig(opts...)
	if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return messages.Message{}, err
	}

	if m.invokeError != nil {
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelError, input, nil, m.invokeError); err != nil {
			return messages.Message{}, err
		}
		return messages.Message{}, m.invokeError
	}

	m.mu.Lock()

	if len(m.responses) > 0 {
		n := len(m.responses)
		m.mu.Unlock()
		response := stampReplyRunID(cfg, m.responses[m.cursor.next(n)])
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelEnd, nil, response, nil); err != nil {
			return messages.Message{}, err
		}
		return response, nil
	}

	content := "fake response"
	if len(input) > 0 {
		content = fmt.Sprintf("fake response: %s", input[len(input)-1].Content)
	}
	response := stampReplyRunID(cfg, messages.AI(content))
	response.UsageMetadata = messages.UsageMetadata{
		InputTokens:  len(input),
		OutputTokens: 1,
		TotalTokens:  len(input) + 1,
	}
	m.mu.Unlock()

	if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelEnd, nil, response, nil); err != nil {
		return messages.Message{}, err
	}
	return response, nil
}

// Batch invokes the model for all inputs while preserving order, bounded by
// the config's MaxConcurrency (see runnables.ParallelMap).
func (m *FakeChatModel) Batch(
	ctx context.Context,
	inputs [][]messages.Message,
	opts ...runnables.Option,
) ([]messages.Message, error) {
	return runnables.ParallelMap(ctx, runnables.NewConfig(opts...), inputs, func(ctx context.Context, input []messages.Message) (messages.Message, error) {
		return m.Invoke(ctx, input, opts...)
	})
}

// Stream returns a stream of chunks derived from the scripted responses, or
// a single Invoke response when none are configured. Resolution order:
//
//  1. WithStreamChunks, when set, replays the configured chunk list verbatim
//     on every call (a static double; the cursor does not advance).
//  2. WithResponses, when set, consumes the next scripted response — the
//     same shared cursor Invoke uses — and splits its text content into
//     chunks (mirroring GenericFakeChatModel._stream, which delegates to
//     _generate and re.split(r"(\s)")-splits the content; responses carrying
//     tool calls or content blocks are emitted as a single chunk).
//  3. Otherwise a single echo Invoke response.
//
// The responses-derived path lets a multi-round agent loop (tool call turn,
// then final answer turn) script distinct streamed outputs per round, which
// WithStreamChunks alone cannot express.
func (m *FakeChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	m.mu.Lock()
	chunks := append([]messages.Message(nil), m.streamChunks...)
	streamErr := m.streamError
	n := len(m.responses)
	m.mu.Unlock()

	if streamErr != nil {
		if err := m.acquireRateLimit(ctx); err != nil {
			return nil, err
		}
		cfg := runnables.NewConfig(opts...)
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
			return nil, err
		}
		return newCallbackStream(ctx, cfg, input, &errStream{err: streamErr}), nil
	}

	if len(chunks) > 0 {
		if err := m.acquireRateLimit(ctx); err != nil {
			return nil, err
		}
		cfg := runnables.NewConfig(opts...)
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
			return nil, err
		}
		return newCallbackStream(ctx, cfg, input, runnables.NewSliceStream(chunks)), nil
	}

	if n > 0 {
		if err := m.acquireRateLimit(ctx); err != nil {
			return nil, err
		}
		cfg := runnables.NewConfig(opts...)
		if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
			return nil, err
		}
		m.mu.Lock()
		response := m.responses[m.cursor.next(n)]
		m.mu.Unlock()
		return newCallbackStream(ctx, cfg, input, runnables.NewSliceStream(chunkResponse(response))), nil
	}

	response, err := m.Invoke(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	return runnables.NewSliceStream([]messages.Message{response}), nil
}

// chunkResponse splits a scripted response into stream chunks for the
// responses-derived Stream path. Text content is split on whitespace with
// the separators retained; the trailing chunk carries the response's usage
// metadata and response metadata, following the streaming convention that
// aggregate fields arrive with the final chunk. Responses with no splittable
// text or with tool calls / content blocks / additional kwargs are emitted
// as a single chunk.
func chunkResponse(response messages.Message) []messages.Message {
	tokens := splitKeepingWhitespace(response.Content)
	if len(tokens) <= 1 ||
		len(response.ToolCalls) > 0 ||
		len(response.ContentBlocks) > 0 ||
		len(response.AdditionalKwargs) > 0 {
		return []messages.Message{response}
	}
	chunks := make([]messages.Message, 0, len(tokens))
	for i, tok := range tokens {
		if i == len(tokens)-1 {
			last := response
			last.Content = tok
			chunks = append(chunks, last)
			break
		}
		chunks = append(chunks, messages.Message{
			Role:    response.Role,
			Name:    response.Name,
			ID:      response.ID,
			Content: tok,
		})
	}
	return chunks
}

// splitKeepingWhitespace splits s into runs of whitespace and non-whitespace,
// keeping the separators as their own tokens — the Go equivalent of Python's
// re.split(r"(\s)", content) used by GenericFakeChatModel._stream.
func splitKeepingWhitespace(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	var cur []rune
	var curIsSpace bool
	for i, r := range s {
		isSpace := unicode.IsSpace(r)
		if i > 0 && isSpace != curIsSpace {
			out = append(out, string(cur))
			cur = cur[:0]
		}
		curIsSpace = isSpace
		cur = append(cur, r)
	}
	if len(cur) > 0 {
		out = append(out, string(cur))
	}
	return out
}

// InputSchema returns the chat model input schema.
func (m *FakeChatModel) InputSchema() schema.Schema {
	return schema.Schema{
		"type":        "array",
		"description": "chat messages",
	}
}

// OutputSchema returns the chat model output schema.
func (m *FakeChatModel) OutputSchema() schema.Schema {
	return schema.Object(map[string]schema.Schema{
		"role":    schema.String("message role"),
		"content": schema.String("message content"),
	})
}

// BindTools returns a copy of the model with the provided tools bound.
// It is equivalent to BindToolsWithOptions(tools, BindToolsOptions{}).
func (m *FakeChatModel) BindTools(boundTools []tools.Tool) (ChatModel, error) {
	return m.bindTools(boundTools, BindToolsOptions{})
}

// BindToolsWithOptions implements ToolBinder. The received ToolChoice is
// recorded on both the receiver and the returned copy so tests can assert
// what an agent threaded into the model (BoundToolChoice).
// ParallelToolCalls is recorded for symmetry but has no behavioral effect on
// the fake.
func (m *FakeChatModel) BindToolsWithOptions(boundTools []tools.Tool, opts BindToolsOptions) (ChatModel, error) {
	return m.bindTools(boundTools, opts)
}

func (m *FakeChatModel) bindTools(boundTools []tools.Tool, opts BindToolsOptions) (ChatModel, error) {
	if len(boundTools) > 0 && !m.capabilities.ToolCalling {
		return nil, fmt.Errorf(
			"tool calling is not supported: enable it via language.WithCapabilities(language.ChatModelCapabilities{ToolCalling: true, ...}) — note the option replaces the whole capability set, so keep Streaming/UsageMetadata if you rely on them")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	// Record the received choice on the receiver for test assertions (the
	// fake is a test double; the returned copy stays the authoritative value
	// holder for chained binds).
	m.boundToolChoice = opts.ToolChoice

	// Construct the copy field-by-field instead of `*m` so no sync.Mutex value
	// is copied (go vet copylocks). Each copy owns a fresh zero-value mutex.
	// The cursor pointer is shared, not copied: like Python's
	// GenericFakeChatModel (whose bound copy holds the same messages
	// iterator), an agent that re-binds tools every round advances the same
	// scripted position instead of resetting to the first response.
	next := &FakeChatModel{
		responses:       append([]messages.Message(nil), m.responses...),
		cursor:          m.cursor,
		streamChunks:    append([]messages.Message(nil), m.streamChunks...),
		invokeError:     m.invokeError,
		streamError:     m.streamError,
		boundTools:      append([]tools.Tool(nil), boundTools...),
		boundToolChoice: opts.ToolChoice,
		capabilities:    m.capabilities,
		rateLimiter:     m.rateLimiter,
		profile:         cloneProfile(m.profile),
	}
	return next, nil
}

// Capabilities returns the fake model capability declaration.
func (m *FakeChatModel) Capabilities() ChatModelCapabilities {
	return m.capabilities
}

// BoundTools returns the currently bound tools.
func (m *FakeChatModel) BoundTools() []tools.Tool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]tools.Tool(nil), m.boundTools...)
}

// BoundToolChoice returns the ToolChoice most recently received via
// BindToolsWithOptions (also recorded when BindTools is called, as the zero
// value). For test assertions on what an agent threaded into the model.
func (m *FakeChatModel) BoundToolChoice() ToolChoice {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.boundToolChoice
}

// ModelProfile returns explicit profile metadata or a profile derived from
// capabilities.
func (m *FakeChatModel) ModelProfile() modelprofiles.Profile {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.profile) > 0 {
		return cloneProfile(m.profile)
	}
	return m.capabilities.ModelProfile()
}

func (m *FakeChatModel) acquireRateLimit(ctx context.Context) error {
	m.mu.Lock()
	limiter := m.rateLimiter
	m.mu.Unlock()
	if limiter == nil {
		return nil
	}
	_, err := limiter.Acquire(ctx, true)
	return err
}

// stampReplyRunID fills a scripted reply's missing id with the per-run
// stamp, mirroring Python's invoke path: _generate_with_cache stamps
// lc_run--<run_manager.run_id> (a fresh uuid per run, the user-supplied
// config run_id winning) onto replies whose id is missing or auto
// (_needs_reply_id), keeping explicit provider/scripted ids. Distinct
// per-call stamps keep cycling scripted responses from colliding in
// add_messages-style reducers (#8).
func stampReplyRunID(cfg runnables.Config, response messages.Message) messages.Message {
	if response.ID != "" && !messages.IsAutoID(response.ID) {
		return response
	}
	runID := cfg.RunID
	if runID == "" {
		runID = uuid.New().String()
	}
	response.ID = messages.RunIDPrefix + "-" + runID
	return response
}

// resolveCallbacks returns the config's callback manager, falling back to a
// manager attached to the context. The fallback mirrors Python's
// RunnableConfig propagation — `agent.invoke(input, config={"callbacks": ...})`
// threads handlers into every model call — using the Go equivalent: a
// manager attached via callbacks.ContextWithManager by the caller (or a
// middleware trace policy, see applyMiddlewareTracePolicy) flows through the
// agent run into these emit points.
func resolveCallbacks(ctx context.Context, cfg runnables.Config) callbacks.Manager {
	if !cfg.Callbacks.Empty() {
		return cfg.Callbacks
	}
	if manager, ok := callbacks.ManagerFromContext(ctx); ok {
		return manager
	}
	return cfg.Callbacks
}

// emitChatEvent dispatches a chat-model lifecycle event.
func emitChatEvent(
	ctx context.Context,
	cfg runnables.Config,
	kind callbacks.EventKind,
	input any,
	output any,
	err error,
) error {
	cfg.Callbacks = resolveCallbacks(ctx, cfg)
	if cfg.Callbacks.Empty() {
		return nil
	}
	event := callbacks.Event{
		Kind:     kind,
		Name:     cfg.Name,
		RunID:    cfg.RunID,
		ParentID: cfg.ParentID,
		Tags:     append([]string(nil), cfg.Tags...),
		Metadata: cloneMetadata(cfg.Metadata),
		Input:    input,
		Output:   output,
	}
	if err != nil {
		event.Error = err.Error()
		event.Err = err
	}
	return cfg.Callbacks.Emit(ctx, event)
}

type callbackStream struct {
	ctx    context.Context
	cfg    runnables.Config
	stream runnables.Stream[messages.Message]
	// input snapshots the model input from the start event so the error path
	// can attach it to chat_model_error (#41820): Python's _send_error
	// reports the failing run's input in data["input"].
	input      []messages.Message
	ended      bool
	providerID string
	runID      string
}

func newCallbackStream(
	ctx context.Context,
	cfg runnables.Config,
	input []messages.Message,
	stream runnables.Stream[messages.Message],
) *callbackStream {
	// Python's BaseChatModel stamps lc_run--<run id> when a reply has no
	// provider id (#42050/#42069), and that run id comes from the callback
	// manager, which mints a fresh uuid per run (chat_models.py:923: the
	// user-supplied config run_id wins, else run_manager.run_id). An empty
	// cfg.RunID must NOT collapse to the constant "lc_run--":
	// add_messages-style reducers merge by id (replace-on-match), so every
	// scripted fake reply sharing one constant id would overwrite the
	// previous round's turn in multi-round loops (#8).
	runID := cfg.RunID
	if runID == "" {
		runID = uuid.New().String()
	}
	return &callbackStream{
		ctx:    ctx,
		cfg:    cfg,
		stream: stream,
		input:  input,
		runID:  messages.RunIDPrefix + "-" + runID,
	}
}

func (s *callbackStream) Next(ctx context.Context) (messages.Message, bool, error) {
	chunk, ok, err := s.stream.Next(ctx)
	if err != nil {
		_ = emitChatEvent(ctx, s.cfg, callbacks.EventChatModelError, s.input, nil, err)
		return messages.Message{}, false, err
	}
	if !ok {
		if !s.ended {
			s.ended = true
			if eventErr := emitChatEvent(ctx, s.cfg, callbacks.EventChatModelEnd, nil, nil, nil); eventErr != nil {
				return messages.Message{}, false, eventErr
			}
		}
		return messages.Message{}, false, nil
	}
	// Reuse the provider id across chunks. Auto ids count as missing, so a
	// reply built with messages.AI() still gets the provider's id (#42050).
	if chunk.ID != "" && !messages.IsAutoID(chunk.ID) && s.providerID == "" {
		s.providerID = chunk.ID
	}
	if chunk.ID == "" || messages.IsAutoID(chunk.ID) {
		chunk.ID = s.providerID
		if chunk.ID == "" {
			chunk.ID = s.runID
		}
	}
	if eventErr := emitStreamEvent(ctx, s.cfg, chunk); eventErr != nil {
		return messages.Message{}, false, eventErr
	}
	return chunk, true, nil
}

func (s *callbackStream) Close() error {
	return s.stream.Close()
}

func emitStreamEvent(ctx context.Context, cfg runnables.Config, chunk messages.Message) error {
	cfg.Callbacks = resolveCallbacks(ctx, cfg)
	if cfg.Callbacks.Empty() {
		return nil
	}
	return cfg.Callbacks.Emit(ctx, callbacks.Event{
		Kind:     callbacks.EventChatModelStream,
		Name:     cfg.Name,
		RunID:    cfg.RunID,
		ParentID: cfg.ParentID,
		Tags:     append([]string(nil), cfg.Tags...),
		Metadata: cloneMetadata(cfg.Metadata),
		Chunk:    chunk,
	})
}

func cloneMetadata(metadata map[string]any) map[string]any {
	if metadata == nil {
		return nil
	}
	out := make(map[string]any, len(metadata))
	maps.Copy(out, metadata)
	return out
}

func cloneProfile(profile modelprofiles.Profile) modelprofiles.Profile {
	if profile == nil {
		return nil
	}
	out := make(modelprofiles.Profile, len(profile))
	maps.Copy(out, profile)
	return out
}
