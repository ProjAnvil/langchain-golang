package middleware

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/google/uuid"
	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	agenttools "github.com/projanvil/langchain-golang/langchain/tools"
)

// PIIInputFingerprintsStateKey is the agent-state key holding the post-scan
// input fingerprints (Python's _PIIState.pii_input_fingerprints,
// pii.py:561-565: a NotRequired Annotated dict[middleware name,
// dict[message id, digest]] PrivateStateAttr). It records, per middleware
// name, the digest of every HumanMessage the input scan has already seen, so
// unchanged inputs are skipped on subsequent calls in the same thread
// (langchain PR #42519).
const PIIInputFingerprintsStateKey = "pii_input_fingerprints"

// PIIMiddleware detects and handles Personally Identifiable Information (PII)
// in conversations, applying a configurable strategy (block/redact/mask/hash)
// to detected matches (Python's PIIMiddleware, pii.py).
//
// With ApplyToInput, the middleware checks the text of ALL user messages in
// state before each model call — not just the newest one (langchain PR
// #42519). For messages with multiple content blocks, it checks each block's
// text independently; it does not extract text from PDFs, images, or other
// binary attachments. Unchanged inputs are skipped on subsequent calls in the
// same thread: every scanned message's digest is recorded under
// PIIInputFingerprintsStateKey (keyed by middleware name and message ID) and
// a message is only re-processed when it is new or its text changed.
//
// With the block strategy, a raised PIIDetectionError does not remove the
// input from checkpointed state: a clean follow-up still fails while the
// blocked message remains in the thread. Continue by replacing it with a
// corrected HumanMessage carrying the SAME ID or removing it.
//
// Built-in detectors look for common formats and can miss sensitive values or
// match unrelated text; do not rely on them as the sole safeguard against
// disclosure (langchain PR #42521).
type PIIMiddleware struct {
	PIIType            string
	Strategy           RedactionStrategy
	Detector           Detector
	ApplyToInput       bool
	ApplyToOutput      bool
	ApplyToToolResults bool
	rule               ResolvedRedactionRule
	// inputRule is salted into every input fingerprint (Python's
	// self._input_rule, pii.py:729-730): repr((strategy, detector_key))
	// encoded, where detector_key is a fresh UUID for a custom callable
	// detector and the detector value itself otherwise (None for the
	// built-ins). Go's Detector option is always a func or nil (there is no
	// string-pattern constructor arg), so the key is a fresh UUID whenever
	// Detector != nil and empty otherwise; a custom-detector instance
	// therefore never trusts another instance's fingerprints, while built-in
	// instances of the same type+strategy share them.
	inputRule []byte
}

// PIIOption customizes the middleware built by NewPIIMiddleware.
type PIIOption func(*PIIMiddleware)

// NewPIIMiddleware builds a PII scanner for piiType (a BuiltinDetectors key
// or a custom type with WithPIIDetector). Defaults mirror Python's
// constructor: the "redact" strategy, input scanning on, output scanning off,
// tool-result scanning off. piiType must resolve to a detector or
// construction fails.
func NewPIIMiddleware(piiType string, opts ...PIIOption) (*PIIMiddleware, error) {
	m := &PIIMiddleware{
		PIIType:       piiType,
		Strategy:      RedactionRedact,
		ApplyToInput:  true,
		ApplyToOutput: false,
	}
	for _, opt := range opts {
		opt(m)
	}
	rule, err := (RedactionRule{
		PIIType:  m.PIIType,
		Strategy: m.Strategy,
		Detector: m.Detector,
	}).Resolve()
	if err != nil {
		return nil, err
	}
	m.rule = rule
	m.PIIType = rule.PIIType
	m.Strategy = rule.Strategy
	m.Detector = rule.Detector
	// Python: detector_key = uuid4() if callable(detector) else detector;
	// self._input_rule = repr((strategy, detector_key)).encode()
	// (pii.py:729-730). The raw constructor-arg detector (Python callable /
	// str / None; Go Detector func / nil) decides the key, so the encoding
	// below need not match Python's repr byte-for-byte — fingerprints are
	// internal-only and only ever compared against fingerprints produced by
	// this same encoding (a divergence note in DIVERGENCES.md covers it).
	detectorKey := ""
	if m.Detector != nil {
		detectorKey = uuid.New().String()
	}
	m.inputRule = []byte(fmt.Sprintf("(%q, %s)", rule.Strategy, detectorKey))
	return m, nil
}

// WithPIIStrategy sets how detected PII is handled: "block" raises
// PIIDetectionError; "redact"/"mask"/"hash" rewrite the content (the default
// is "redact").
func WithPIIStrategy(strategy RedactionStrategy) PIIOption {
	return func(m *PIIMiddleware) {
		m.Strategy = strategy
	}
}

// WithPIIDetector replaces the built-in detector for the middleware's PII
// type with a custom one.
func WithPIIDetector(detector Detector) PIIOption {
	return func(m *PIIMiddleware) {
		m.Detector = detector
	}
}

// WithPIIApplyToInput toggles scanning all user messages in state before
// each model call (default on; unchanged messages are skipped via stored
// fingerprints).
func WithPIIApplyToInput(apply bool) PIIOption {
	return func(m *PIIMiddleware) {
		// Python's apply_to_input docstring (pii.py:685-686): "Check all user
		// messages in state before each model call. Unchanged inputs are
		// skipped on subsequent calls in the same thread."
		m.ApplyToInput = apply
	}
}

// WithPIIApplyToOutput toggles scanning the AI message after each model call
// (default off; Python's apply_to_output).
func WithPIIApplyToOutput(apply bool) PIIOption {
	return func(m *PIIMiddleware) {
		m.ApplyToOutput = apply
	}
}

// WithPIIApplyToToolResults toggles scanning tool results during tool
// dispatch (default off; Python's apply_to_tool_results).
func WithPIIApplyToToolResults(apply bool) PIIOption {
	return func(m *PIIMiddleware) {
		m.ApplyToToolResults = apply
	}
}

// Name identifies the middleware instance by its PII type.
func (m *PIIMiddleware) Name() string {
	return "PIIMiddleware[" + m.PIIType + "]"
}

// StateSchema implements StateSchemaContributor: the input fingerprints key
// (Python's _PIIState.pii_input_fingerprints, pii.py:561-565, a PrivateStateAttr
// with default LastValue semantics) so CreateAgent registers it as a state
// field alongside the caller's state_schema (factory.py:1150-1156). Go has no
// field-visibility metadata (state_schema.go's documented non-goals), so — a
// divergence from Python — the key is visible to every node and appears in the
// agent's returned state instead of being filtered out of the output schema.
func (m *PIIMiddleware) StateSchema() []StateField {
	return []StateField{{Name: PIIInputFingerprintsStateKey}}
}

// inputFingerprint fingerprints the text seen by the detector, preserving
// block boundaries (Python's _input_fingerprint, pii.py:757-763): sha256 over
// the middleware's inputRule and the message text — for plain-string content
// the text itself, for block-list content the per-block texts (string blocks
// as-is, dict blocks via their "text" entry, absent → nil) in a repr-like
// rendering. The exact rendering need not match Python's repr byte-for-byte;
// fingerprints are internal-only and compared only against digests produced by
// this same encoding (see inputRule).
func (m *PIIMiddleware) inputFingerprint(msg messages.Message) string {
	h := sha256.New()
	h.Write(m.inputRule)
	if len(msg.ContentBlocks) == 0 {
		h.Write([]byte("text:"))
		h.Write([]byte(msg.Content))
	} else {
		texts := make([]string, len(msg.ContentBlocks))
		for i, block := range msg.ContentBlocks {
			switch b := block.(type) {
			case messages.TextBlock:
				texts[i] = strconv.Quote(b.Text)
			case messages.PlainTextBlock:
				texts[i] = strconv.Quote(b.Text)
			case messages.NonStandardContentBlock:
				if text, ok := b.Value["text"].(string); ok {
					texts[i] = strconv.Quote(text)
				} else {
					texts[i] = "None"
				}
			default:
				texts[i] = "None"
			}
		}
		// Python: sha256(input_rule + repr(texts)) — a rendering of the
		// per-block text list, e.g. "['a', None, 'b']".
		h.Write([]byte("[" + strings.Join(texts, ", ") + "]"))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// piiFingerprintsFromState reads the fingerprint record from state, coercing
// the shapes a checkpoint serde round-trip can produce (fresh writes carry
// map[string]map[string]string; a JSON checkpoint restores
// map[string]any/map[string]any).
func piiFingerprintsFromState(state map[string]any) map[string]map[string]string {
	out := map[string]map[string]string{}
	if state == nil {
		return out
	}
	raw, ok := state[PIIInputFingerprintsStateKey]
	if !ok {
		return out
	}
	switch typed := raw.(type) {
	case map[string]map[string]string:
		return typed
	case map[string]any:
		for name, perName := range typed {
			digests := map[string]string{}
			switch records := perName.(type) {
			case map[string]string:
				digests = records
			case map[string]any:
				for id, digest := range records {
					if s, ok := digest.(string); ok {
						digests[id] = s
					}
				}
			}
			out[name] = digests
		}
	}
	return out
}

// redactHumanMessage redacts one HumanMessage's content surfaces — the plain
// Content string and each text-bearing block of ContentBlocks — mirroring
// Python's _redact_message → _process_content (pii.py:799-806, 767-797). It
// returns the message unchanged (changed=false) when nothing matched; under
// the block strategy a detection raises PIIDetectionError before anything is
// written.
func (m *PIIMiddleware) redactHumanMessage(msg messages.Message) (messages.Message, bool, error) {
	if msg.Content == "" && len(msg.ContentBlocks) == 0 {
		return msg, false, nil
	}
	changed := false
	if msg.Content != "" {
		updated, matches, err := m.rule.Apply(msg.Content)
		if err != nil {
			return messages.Message{}, false, err
		}
		if len(matches) > 0 {
			msg.Content = updated
			changed = true
		}
	}
	blocks, blocksChanged, err := m.redactContentBlocks(msg.ContentBlocks)
	if err != nil {
		return messages.Message{}, false, err
	}
	if blocksChanged {
		msg.ContentBlocks = blocks
		changed = true
	}
	return msg, changed, nil
}

// BeforeModel scans user messages (ApplyToInput) and tool results
// (ApplyToToolResults) in state, returning redacted messages and updated
// fingerprints; with the block strategy a detection raises PIIDetectionError.
func (m *PIIMiddleware) BeforeModel(ctx context.Context, state map[string]any) (map[string]any, error) {
	if !m.ApplyToInput && !m.ApplyToToolResults {
		return nil, nil
	}
	msgs, ok := messagesFromState(state)
	if !ok || len(msgs) == 0 {
		return nil, nil
	}

	next := cloneMessages(msgs)
	modified := false
	// updates collects every state write this scan produces: redacted
	// messages AND the fingerprints record, which persists even when no
	// message text changed (Python's `updates` dict, pii.py:856-880). Note
	// create_agent keeps a BeforeModelHook's "messages" update local to the
	// model call (see create_agent.go's scope note): the fingerprints key IS
	// persisted, so unchanged clean inputs skip re-scanning, while a message
	// redacted here is re-scanned on later turns because the committed state
	// keeps its raw text and no longer matches the stored (redacted-text)
	// digest.
	updates := map[string]any{}
	if m.ApplyToInput {
		fingerprints := piiFingerprintsFromState(state)
		previous := fingerprints[m.Name()]
		current := map[string]string{}
		for i := range msgs {
			msg := msgs[i]
			if msg.Role != messages.RoleHuman {
				continue
			}
			if msg.Content == "" && len(msg.ContentBlocks) == 0 {
				continue
			}
			digest := m.inputFingerprint(msg)
			if msg.ID == "" || previous[msg.ID] != digest {
				redacted, changed, err := m.redactHumanMessage(msg)
				if err != nil {
					return nil, err
				}
				if changed {
					next[i] = redacted
					modified = true
					// Store the REDACTED text's digest (Python
					// pii.py:870-874): next turn the committed text either
					// matches it (Python, which commits the redaction) and
					// the scan skips, or it does not (Go's local-only
					// redaction keeps the raw text) and the message is
					// re-scanned — either way the detector never runs on an
					// unchanged surface it already cleared.
					digest = m.inputFingerprint(redacted)
				}
			}
			if msg.ID != "" {
				current[msg.ID] = digest
			}
		}
		if !maps.Equal(current, previous) {
			// Copy-on-write: keep every other middleware's fingerprint record
			// (Python's {**fingerprints, self.name: current}).
			merged := maps.Clone(fingerprints)
			merged[m.Name()] = current
			updates[PIIInputFingerprintsStateKey] = merged
		}
	}
	if m.ApplyToToolResults {
		lastAI := -1
		for i, n := range slices.Backward(next) {
			if n.Role == messages.RoleAI {
				lastAI = i
				break
			}
		}
		if lastAI >= 0 {
			for i := lastAI + 1; i < len(next); i++ {
				if next[i].Role != messages.RoleTool {
					continue
				}
				if next[i].Content == "" && len(next[i].ContentBlocks) == 0 {
					continue
				}
				updated, matches, err := m.rule.Apply(next[i].Content)
				if err != nil {
					return nil, err
				}
				if len(matches) > 0 {
					next[i].Content = updated
					modified = true
				}
				blocks, blocksChanged, berr := m.redactContentBlocks(next[i].ContentBlocks)
				if berr != nil {
					return nil, berr
				}
				if blocksChanged {
					next[i].ContentBlocks = blocks
					modified = true
				}
			}
		}
	}
	if modified {
		updates["messages"] = next
	}
	// Python: `return updates or None` (pii.py:883) — a scan that only
	// recorded fingerprints (no message text changed) still returns the
	// fingerprints write so it persists.
	if len(updates) == 0 {
		return nil, nil
	}
	return updates, nil
}

// AfterModel scans the AI message produced by the model call when
// ApplyToOutput is set, returning it redacted (or raising, for block).
func (m *PIIMiddleware) AfterModel(ctx context.Context, state map[string]any) (map[string]any, error) {
	if !m.ApplyToOutput {
		return nil, nil
	}
	msgs, ok := messagesFromState(state)
	if !ok || len(msgs) == 0 {
		return nil, nil
	}
	next := cloneMessages(msgs)
	for i := len(next) - 1; i >= 0; i-- {
		if next[i].Role != messages.RoleAI {
			continue
		}
		updated, changed, err := m.redactAIMessage(next[i])
		if err != nil {
			return nil, err
		}
		if !changed {
			return nil, nil
		}
		next[i] = updated
		return map[string]any{"messages": next}, nil
	}
	return nil, nil
}

// WrapModelCall implements WrapModelCallHook (Python's
// `AgentMiddleware.wrap_model_call`, langchain PR #41580): with
// apply_to_output, the model call runs hidden from the messages stream and its
// AIMessages are redacted BEFORE the model node writes them to state — so
// stream() consumers, checkpoints and state history never see the raw text,
// and the reply reaches the messages projection once, as a whole message.
// Without apply_to_output the hook is a pass-through.
//
// Stream hiding rides the CONTEXT, not the model: the call runs under
// callbacks.WithInternalCall (the Go analog of Python's TAG_NOSTREAM), which
// the graph's messages-mode bridge drops. Because the marker is a context
// value, a model swapped in by a later middleware is covered too, and nothing
// can be un-hidden by a model carrying its own stream preferences. Trade-offs
// match Python: model tokens no longer stream (the model node suppresses
// model_delta emissions for hidden calls — see invokeModelStreaming), while
// tracing-style surfaces keep seeing the raw reply.
//
// Raises (returns) PIIDetectionError under the block strategy before any PII
// is written, so a ModelFallbackMiddleware listed BEFORE this middleware sees
// the raise and tries its fallback models.
func (m *PIIMiddleware) WrapModelCall(ctx context.Context, request ModelRequest, handler ModelHandler) (ModelResponse, error) {
	if !m.ApplyToOutput {
		return handler(ctx, request)
	}
	response, err := handler(callbacks.WithInternalCall(ctx), request)
	if err != nil {
		return ModelResponse{}, err
	}
	result := make([]messages.Message, len(response.Result))
	changedAny := false
	for i, msg := range response.Result {
		if msg.Role != messages.RoleAI {
			result[i] = msg
			continue
		}
		redacted, changed, rerr := m.redactAIMessage(msg)
		if rerr != nil {
			return ModelResponse{}, rerr
		}
		result[i] = redacted
		changedAny = changedAny || changed
	}
	if !changedAny {
		return response, nil
	}
	response.Result = result
	return response, nil
}

// WrapToolCall implements WrapToolCallHook (Python's
// `AgentMiddleware.wrap_tool_call`, langchain PR #41580): with
// apply_to_tool_results, the tool's result message is redacted BEFORE the
// tools node writes it — covering the tools-mode tool-finished payload, the
// agent's tool_end event and the state update, which all derive from the wrap
// chain's return value. Without apply_to_tool_results the hook is a
// pass-through.
//
// Divergences from Python, both driven by the Go port's shape:
//   - Python additionally tags the invoked tool copy with TAG_NOSTREAM so the
//     tool's lifecycle events drop out of the tools stream mode entirely. The
//     Go tools stream mode is fed by langgraph's tools bridge, which ignores
//     the event context (and the emit sites sit outside this wrap chain), so
//     the lifecycle events still appear; their RESULT-bearing payloads carry
//     the redacted content, so no PII streams with them.
//   - Python's wrap_tool_call also redacts the ToolMessages inside a Command
//     update or a list result. The Go wrap chain is message-only: a Command
//     rides Result.Artifact past it (create_agent's tools node), so
//     Command/list shapes have no wrap-chain hook. The BeforeModel backstop
//     (apply_to_tool_results) still redacts committed tool messages before
//     the next model call.
//
// Under the block strategy the raise fails the run: PIIDetectionError is
// returned wrapped in agenttools.UnhandledToolError — the sentinel the
// ToolNode's runOne-level conversion unwraps to re-raise the original error
// unconverted (Python's create_agent ToolNode uses the default
// handle_tool_errors, whose handler re-raises every non-invocation error, so
// the exception propagates there too) — before any PII streams or persists.
func (m *PIIMiddleware) WrapToolCall(ctx context.Context, request ToolCallRequest, handler ToolHandler) (messages.Message, error) {
	if !m.ApplyToToolResults {
		return handler(ctx, request)
	}
	msg, err := handler(ctx, request)
	if err != nil {
		return messages.Message{}, err
	}
	if msg.Content == "" && len(msg.ContentBlocks) == 0 {
		return msg, nil
	}
	if msg.Content != "" {
		redacted, matches, rerr := m.rule.Apply(msg.Content)
		if rerr != nil {
			var piiErr PIIDetectionError
			if errors.As(rerr, &piiErr) {
				// Python: the exception propagates (the ToolNode's default error
				// handler re-raises it), failing the run before anything is
				// written; the Go conversion gate needs the decline sentinel.
				return messages.Message{}, &agenttools.UnhandledToolError{Err: rerr}
			}
			return messages.Message{}, rerr
		}
		if len(matches) > 0 {
			msg.Content = redacted
		}
	}
	// Block-list results (Python's _redact_tool_result routes the ToolMessage
	// through _redact_message → _process_content, which handles block content):
	// redact block text before the message lands in state.
	blocks, blocksChanged, berr := m.redactContentBlocks(msg.ContentBlocks)
	if berr != nil {
		var piiErr PIIDetectionError
		if errors.As(berr, &piiErr) {
			return messages.Message{}, &agenttools.UnhandledToolError{Err: berr}
		}
		return messages.Message{}, berr
	}
	if blocksChanged {
		msg.ContentBlocks = blocks
	}
	return msg, nil
}

// redactAIMessage redacts an AI message's content surfaces: the plain Content
// string, each text-bearing block of ContentBlocks (langchain PR #41580 —
// partners send block-list content alongside the plain string, and blocks that
// passed through raw would land PII in state/checkpoints AND re-send it to the
// provider on the next turn), tool-call args, and invalid-tool-call args.
func (m *PIIMiddleware) redactAIMessage(message messages.Message) (messages.Message, bool, error) {
	changed := false
	if message.Content != "" {
		updated, matches, err := m.rule.Apply(message.Content)
		if err != nil {
			return messages.Message{}, false, err
		}
		if len(matches) > 0 {
			message.Content = updated
			changed = true
		}
	}
	if len(message.ContentBlocks) > 0 {
		blocks, blocksChanged, err := m.redactContentBlocks(message.ContentBlocks)
		if err != nil {
			return messages.Message{}, false, err
		}
		if blocksChanged {
			message.ContentBlocks = blocks
			changed = true
		}
	}
	for i, call := range message.ToolCalls {
		args, argChanged, err := m.redactMapStrings(call.Args)
		if err != nil {
			return messages.Message{}, false, err
		}
		if argChanged {
			message.ToolCalls[i].Args = args
			changed = true
		}
	}
	for i, call := range message.InvalidToolCalls {
		// InvalidToolCall.Args is the raw (unparseable) argument text, so
		// redaction runs over the string itself.
		if call.Args == "" {
			continue
		}
		redacted, matches, err := m.rule.Apply(call.Args)
		if err != nil {
			return messages.Message{}, false, err
		}
		if len(matches) > 0 {
			message.InvalidToolCalls[i].Args = redacted
			changed = true
		}
	}
	return message, changed, nil
}

func (m *PIIMiddleware) redactMapStrings(input map[string]any) (map[string]any, bool, error) {
	if input == nil {
		return nil, false, nil
	}
	out := cloneAnyMap(input)
	changed := false
	for key, value := range out {
		text, ok := value.(string)
		if !ok || text == "" {
			continue
		}
		updated, matches, err := m.rule.Apply(text)
		if err != nil {
			return nil, false, err
		}
		if len(matches) > 0 {
			out[key] = updated
			changed = true
		}
	}
	return out, changed, nil
}

// redactContentBlocks redacts the text of each text-bearing block in blocks,
// mirroring Python's _process_content block-list branch (pii.py:730-750, which
// processes every block's "text" value): a TextBlock's or PlainTextBlock's
// Text, and the "text" key of a NonStandardContentBlock's payload (the escape
// hatch provider dict blocks land in), are redacted in place; non-text blocks
// (image/audio/file/video, reasoning — whose field is "reasoning", not
// "text" — refusal, tool-call blocks) pass through untouched; the block list
// keeps its shape and order, so block-list content never collapses into a
// stringified repr.
func (m *PIIMiddleware) redactContentBlocks(blocks []messages.ContentBlock) ([]messages.ContentBlock, bool, error) {
	if len(blocks) == 0 {
		return nil, false, nil
	}
	out := make([]messages.ContentBlock, len(blocks))
	changed := false
	for i, block := range blocks {
		switch b := block.(type) {
		case messages.TextBlock:
			if b.Text != "" {
				updated, matches, err := m.rule.Apply(b.Text)
				if err != nil {
					return nil, false, err
				}
				if len(matches) > 0 {
					b.Text = updated
					changed = true
				}
			}
			out[i] = b
		case messages.PlainTextBlock:
			if b.Text != "" {
				updated, matches, err := m.rule.Apply(b.Text)
				if err != nil {
					return nil, false, err
				}
				if len(matches) > 0 {
					b.Text = updated
					changed = true
				}
			}
			out[i] = b
		case messages.NonStandardContentBlock:
			if text, ok := b.Value["text"].(string); ok && text != "" {
				updated, matches, err := m.rule.Apply(text)
				if err != nil {
					return nil, false, err
				}
				if len(matches) > 0 {
					// Copy-on-write: clone the payload so the caller's block
					// (and every other holder of the map) keeps its original.
					value := cloneAnyMap(b.Value)
					value["text"] = updated
					b.Value = value
					changed = true
				}
			}
			out[i] = b
		default:
			out[i] = block
		}
	}
	return out, changed, nil
}

func messagesFromState(state map[string]any) ([]messages.Message, bool) {
	if state == nil {
		return nil, false
	}
	msgs, ok := state["messages"].([]messages.Message)
	return msgs, ok
}

// defaultStreamLookback is the floor for the trailing buffer when no
// patterns are supplied. The brief specifies the lookback as "the longest
// pattern length"; when patterns ARE supplied we use exactly that (no floor),
// so the brief's BoundaryStraddle test — whose full text is shorter than 128
// chars — actually emits redacted output rather than swallowing it whole.
// 128 mirrors Python's _DEFAULT_STREAM_LOOKBACK; we only fall back to it for
// the degenerate empty-patterns case so the transformer stays a no-op
// redactor rather than dividing by zero.
const defaultStreamLookback = 128

// PIIStreamTransformer is a WrapModelStreamHook that redacts PII from
// streaming model deltas using a lookback buffer. It exists for the case the
// batch PIIMiddleware cannot cover: a PII pattern split across two text-delta
// chunks (e.g. "SSN" + "-123") would escape per-chunk redaction because
// neither chunk alone matches the regex.
//
// The transformer holds back a trailing tail of size lookback between deltas;
// the next delta is concatenated with the tail before redaction runs, so
// straddling patterns are caught. The held tail is emitted on Flush (or, in
// the streaming-agent pipeline, implicitly via the model_end full-text call —
// see below).
//
// Task 3.1's WrapModelStreamHook contract calls the SAME composed
// DeltaTransform instance multiple times per model call: once per text-delta,
// once on the content-block-finish event's fully-assembled block text, and
// once on the assembled model_end message. A naive append-only buffer would
// re-process the full text on the latter calls and corrupt it (duplicating
// the leading fragment). The transformer detects these terminal/full-text
// calls — the incoming text re-delivers the raw text accumulated from prior
// deltas (length >= accumulated raw bytes AND prefix matches rawSeen) — and
// returns the freshly-redacted FULL text with no trailing withhold (so the
// final message is never truncated). The held tail is PRESERVED across a
// terminal call rather than discarded: a coincidental-prefix delta that
// falsely triggers the terminal branch would otherwise lose the buffered tail
// and leak any PII straddling the reset boundary. In the genuine terminal
// path (finish/model_end) no further deltas arrive, so the preserved tail is
// simply unused. Regex PII redaction is idempotent, so re-redacting the
// assembled text is safe.
//
// Mirrors Python's _PIIStreamTransformer (langchain_v1/langchain/agents/
// middleware/pii.py), scoped to the Go middleware streaming surface.
//
// Scope note: the per-call state is a SINGLE buffer (not keyed by content
// block index, unlike Python). The Go port's only streaming surface is the
// streamChunkBridge legacy bridge, which emits exactly one text content block
// at index 0; the single buffer covers that path. Multi-block native-v3
// streaming (where text deltas for blocks 0 and 1 interleave) is out of scope
// for this port and would need per-index buffers to handle correctly.
type PIIStreamTransformer struct {
	patterns []*regexp.Regexp
	lookback int

	// lastState + flushMu let Flush() reach into the most-recent closure's
	// state. They are only touched under flushMu. In the streaming-agent
	// path Flush is never called (the model_end full-text call resets the
	// buffer via the multi-call reset branch), so this is a convenience for
	// direct/test usage where a caller wires up one transform and consumes
	// only per-delta output.
	flushMu   sync.Mutex
	lastState *piiStreamState
}

// piiStreamState is the per-call mutable state closed over by the
// DeltaTransform returned from TransformModelStream. A fresh state per model
// call keeps the transformer safe to reuse across many calls (and across
// concurrent agents on the same PIIStreamTransformer).
type piiStreamState struct {
	patterns []*regexp.Regexp
	lookback int

	// mu guards held (and rawSeen) so that a concurrent Flush() from another
	// goroutine does not race with the delta path. The streaming-agent
	// pipeline drives the delta path single-threaded and never calls Flush,
	// so in normal use mu is uncontended; this protects direct/test callers
	// that MAY run Flush concurrently with a streaming producer.
	mu sync.Mutex

	// held is the trailing tail of the post-redaction buffer held back from
	// the previous delta. Concatenating the next delta onto it lets the
	// regex see straddling patterns as one continuous string. Guarded by mu.
	held string
	// rawSeen is the concatenation of every raw text input the delta path
	// has observed so far this call. The full-text model_end / finish call
	// delivers the entire assembled message; it will start with rawSeen (or
	// equal it), which is the signature used to detect the terminal/reset
	// case. Guarded by mu.
	rawSeen string
}

// NewPIIStreamTransformer builds a streaming PII redactor from a list of
// regex patterns. Each match on the (buffered) stream text is replaced with
// the literal "[REDACTED]". The lookback window is the longest pattern source
// length — a pattern can only straddle a chunk boundary if at least
// (pattern-length - 1) chars are held back, so using the pattern source
// length keeps the buffer minimal while still catching cross-boundary matches
// for fixed-shape regexes. Callers needing a larger window for variable-
// length patterns (e.g. `\d+`) can include a longer sentinel regex.
//
// Mirrors Python's _PIIStreamTransformer constructor.
func NewPIIStreamTransformer(patterns []string) *PIIStreamTransformer {
	compiled := make([]*regexp.Regexp, 0, len(patterns))
	lookback := 0
	for _, p := range patterns {
		re := regexp.MustCompile(p)
		compiled = append(compiled, re)
		if n := len(p); n > lookback {
			lookback = n
		}
	}
	if lookback == 0 {
		// No patterns supplied: keep the transformer usable (Flush/lookback
		// queries still work) but it redacts nothing.
		lookback = defaultStreamLookback
	}
	return &PIIStreamTransformer{patterns: compiled, lookback: lookback}
}

// Lookback returns the size (in bytes) of the trailing buffer held back
// between deltas. Exposed for tests and observability.
func (x *PIIStreamTransformer) Lookback() int { return x.lookback }

// Patterns returns the compiled regex patterns (for diagnostics/tests).
func (x *PIIStreamTransformer) Patterns() []*regexp.Regexp {
	out := make([]*regexp.Regexp, len(x.patterns))
	copy(out, x.patterns)
	return out
}

// TransformModelStream implements WrapModelStreamHook. It returns a fresh
// DeltaTransform with its own buffer state so the same PIIStreamTransformer
// is safe to reuse across model calls (and across goroutines — each call
// gets an independent state, so there is no shared mutable state to guard).
//
// The returned transform, per call:
//  1. Terminal/full-text detection: if the incoming text re-delivers the raw
//     text accumulated from prior deltas (the signature of a content-block-
//     finish or model_end full-text call from Task 3.1's invokeModelStreaming
//     path — incoming length >= accumulated raw bytes AND text starts with
//     rawSeen), return the freshly-redacted FULL text with no trailing
//     withhold. The held tail is PRESERVED (not cleared) so that a false-
//     positive reset on a coincidental-prefix delta does not lose buffered
//     content; the next delta still concatenates with the pre-reset tail.
//  2. Per-delta path: concatenate the held tail with the incoming text,
//     redact, hold back the trailing `lookback` bytes, and emit the prefix.
//
// next is the inner transform in the WrapModelStreamHook composition chain
// (Task 3.1).
func (x *PIIStreamTransformer) TransformModelStream(next DeltaTransform) DeltaTransform {
	state := &piiStreamState{
		patterns: x.patterns,
		lookback: x.lookback,
	}
	x.flushMu.Lock()
	x.lastState = state
	x.flushMu.Unlock()
	return func(text string) string {
		return next(state.apply(text))
	}
}

// Flush emits any held-back tail at stream end. Streaming-agent callers do
// not need to call this — Task 3.1's invokeModelStreaming applies the
// transform to the full assembled model_end text, which hits the terminal
// branch (see TransformModelStream) and emits the cleanly-redacted full text.
// Flush is provided for direct callers that consume only the per-delta output.
//
// Flush is safe to call concurrently with the delta path: both serialize on
// the per-call state's mutex. It is safe to call at most once per stream;
// calling it twice returns the held tail again only if new deltas have
// arrived in between.
func (x *PIIStreamTransformer) Flush() string {
	// Flush operates on the receiver's patterns but needs access to the
	// state held by the closure returned from TransformModelStream. Because
	// Flush is a method on the transformer (not the closure), it tracks a
	// sentinel state used only when the caller is using Flush directly
	// rather than going through the streaming pipeline. Tests that exercise
	// Flush pair it with a single active closure, so we route through the
	// last state.
	x.flushMu.Lock()
	last := x.lastState
	x.flushMu.Unlock()
	if last == nil {
		return ""
	}
	return last.flush()
}

// apply runs the per-call lookback machinery. See TransformModelStream for
// the contract.
//
// apply is guarded by s.mu so a concurrent Flush cannot race with the delta
// path's held read/write. The streaming pipeline runs the delta path single-
// threaded, so the lock is uncontended in normal use.
func (s *piiStreamState) apply(text string) string {
	if text == "" {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	// Terminal detection: the incoming text is the assembled full text from
	// a content-block-finish or model_end event (Task 3.1's multi-call
	// pattern). It re-delivers everything the delta path has emitted so far,
	// so its length is >= the accumulated raw delta bytes and it begins with
	// rawSeen. On a terminal call the transform returns the freshly-redacted
	// FULL text with no trailing withhold — otherwise the final message would
	// be truncated by up to `lookback` bytes (the held tail would never be
	// released, since the streaming pipeline does not call Flush).
	//
	// held is INTENTIONALLY PRESERVED (not cleared) on a terminal. This is
	// the fix for the false-positive reset bug: if a per-delta call happens
	// to start with the accumulated rawSeen (rare for token streams, but a
	// real correctness gap), discarding held would lose the buffered tail and
	// any PII straddling the reset boundary would leak. Preserving held means
	// the NEXT delta still concatenates with the pre-reset tail, so straddling
	// patterns are caught. In the genuine terminal path (finish/model_end) no
	// further deltas arrive for this call, so the preserved held is simply
	// unused (harmless).
	if s.rawSeen != "" && len(text) >= len(s.rawSeen) && strings.HasPrefix(text, s.rawSeen) {
		// Do NOT clear held — see the preserve-held rationale above.
		// Keep rawSeen as `text` so a subsequent terminal call (e.g.
		// model_end after content-block-finish) re-fires rather than being
		// mistaken for a delta, and so a post-reset delta does not
		// false-match the old (shorter) prefix.
		s.rawSeen = text
		return s.redact(text)
	}

	combined := s.held + text
	s.rawSeen += text
	redacted := s.redact(combined)

	var emit, held string
	if len(redacted) > s.lookback {
		emit = redacted[:len(redacted)-s.lookback]
		held = redacted[len(redacted)-s.lookback:]
	} else {
		emit = ""
		held = redacted
	}
	s.held = held
	return emit
}

// flush emits and clears the held tail. After flush, the state is empty.
// flush is guarded by s.mu so it cannot race with a concurrent apply.
func (s *piiStreamState) flush() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.held
	s.held = ""
	return out
}

// redact applies every compiled pattern to text, replacing each match with
// the literal "[REDACTED]". Patterns are applied sequentially; later
// patterns see the output of earlier ones, but since "[REDACTED]" contains
// no characters that could re-trigger a PII regex, ordering is immaterial.
func (s *piiStreamState) redact(text string) string {
	out := text
	for _, re := range s.patterns {
		out = re.ReplaceAllString(out, "[REDACTED]")
	}
	return out
}
