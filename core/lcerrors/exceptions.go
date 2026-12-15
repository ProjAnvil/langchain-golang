// Typed exception hierarchy ported from langchain-core's
// langchain_core.exceptions module. These types let callers distinguish
// categories of failure with errors.As/errors.Is while preserving the
// underlying error chain through Unwrap.

package lcerrors

import (
	"errors"

	"github.com/projanvil/langchain-golang/core/messages"
)

// ErrorCode mirrors Python's ErrorCode enum. The string values are stable and
// are used verbatim when building the troubleshooting URL in CreateMessage.
type ErrorCode string

const (
	// ErrorCodeInvalidPromptInput indicates a prompt was rejected as invalid.
	ErrorCodeInvalidPromptInput ErrorCode = "INVALID_PROMPT_INPUT"
	// ErrorCodeInvalidToolResults indicates tool results were malformed.
	ErrorCodeInvalidToolResults ErrorCode = "INVALID_TOOL_RESULTS"
	// ErrorCodeMessageCoercionFailure indicates a message could not be coerced.
	ErrorCodeMessageCoercionFailure ErrorCode = "MESSAGE_COERCION_FAILURE"
	// ErrorCodeModelAuthentication indicates provider authentication failed.
	ErrorCodeModelAuthentication ErrorCode = "MODEL_AUTHENTICATION"
	// ErrorCodeModelNotFound indicates the requested model was not found.
	ErrorCodeModelNotFound ErrorCode = "MODEL_NOT_FOUND"
	// ErrorCodeModelRateLimit indicates the provider rate-limited the request.
	ErrorCodeModelRateLimit ErrorCode = "MODEL_RATE_LIMIT"
	// ErrorCodeOutputParsingFailure indicates an output parser failed.
	ErrorCodeOutputParsingFailure ErrorCode = "OUTPUT_PARSING_FAILURE"
)

// CreateMessage appends the LangChain troubleshooting line to message, matching
// Python's create_message exactly (including the trailing space).
func CreateMessage(message string, code ErrorCode) string {
	return message + "\n" +
		"For troubleshooting, visit: https://docs.langchain.com/oss/python/langchain/errors/" +
		string(code) + " "
}

// LangChainException is the general LangChain exception.
type LangChainException struct {
	Message string
}

// Error implements the error interface.
func (e *LangChainException) Error() string { return e.Message }

// NewLangChainException creates a LangChainException with the given message.
func NewLangChainException(msg string) *LangChainException {
	return &LangChainException{Message: msg}
}

// OutputParserException marks a parsing error, differentiating it from other
// code or execution errors that may arise inside an output parser.
//
// It mirrors Python's OutputParserException fields: observation, llm_output,
// and send_to_llm. Err carries the underlying error so errors.Is/errors.As can
// still reach it.
type OutputParserException struct {
	Message     string
	Observation string
	LLMOutput   string
	SendToLLM   bool
	Err         error
}

// Error implements the error interface, returning the message.
func (e *OutputParserException) Error() string { return e.Message }

// Unwrap returns the wrapped underlying error, keeping it reachable for
// errors.Is and errors.As.
func (e *OutputParserException) Unwrap() error { return e.Err }

// NewOutputParserException mirrors Python's OutputParserException str path: it
// augments message with the OUTPUT_PARSING_FAILURE troubleshooting link.
func NewOutputParserException(message string) *OutputParserException {
	return &OutputParserException{
		Message: CreateMessage(message, ErrorCodeOutputParsingFailure),
	}
}

// NewOutputParserExceptionFromError wraps an existing error as an
// OutputParserException, preserving its message text and its error chain.
// It returns nil when err is nil.
func NewOutputParserExceptionFromError(err error) *OutputParserException {
	if err == nil {
		return nil
	}
	return &OutputParserException{
		Message: err.Error(),
		Err:     err,
	}
}

// ContextOverflowError is raised when input exceeds the model's context limit.
type ContextOverflowError struct {
	Message string
}

// Error implements the error interface.
func (e *ContextOverflowError) Error() string { return e.Message }

// NewContextOverflowError creates a ContextOverflowError with the given message.
func NewContextOverflowError(msg string) *ContextOverflowError {
	return &ContextOverflowError{Message: msg}
}

// TracerException is the base class for exceptions in tracers.
type TracerException struct {
	Message string
}

// Error implements the error interface.
func (e *TracerException) Error() string { return e.Message }

// ErrModelRefusal is the sentinel matched by ModelRefusalError.Is.
var ErrModelRefusal = errors.New("model refusal")

// ModelRefusalError mirrors Python's ModelRefusalError (langchain-core 1.7.5,
// #41582): the model declined to produce the requested output. Providers
// report refusals as successful responses (Anthropic stop_reason="refusal",
// OpenAI's refusal field), so plain model calls return the message as-is;
// paths that need the withheld content (structured output, output parsers,
// ModelRefusalMiddleware) surface this error instead.
//
// It is NOT a ProviderError: a refusal arrives with HTTP 200.
type ModelRefusalError struct {
	// Message is the error text; empty means the default.
	Message string
	// RawMessage is the model response that contained the refusal; its
	// ContentBlocks hold the refusal block including provider extras.
	RawMessage *messages.Message
}

// Error implements the error interface, defaulting the message.
func (e *ModelRefusalError) Error() string {
	if e.Message == "" {
		return "Model refused to produce the requested output"
	}
	return e.Message
}

// Is matches ErrModelRefusal.
func (e *ModelRefusalError) Is(target error) bool { return target == ErrModelRefusal }

// IsModelRetryable reports false — retrying the same request is unlikely to
// succeed (Python: ModelRefusalError.is_retryable = False).
func (e *ModelRefusalError) IsModelRetryable() bool { return false }

// ModelRefusalFromBlock builds a ModelRefusalError from a standard refusal
// block, mirroring Python's ModelRefusalError.from_refusal: the message
// carries the refusal's category and text when present.
func ModelRefusalFromBlock(block messages.RefusalBlock, raw messages.Message) *ModelRefusalError {
	msg := "Model refused to produce the requested output"
	if category, ok := block.Extras["category"].(string); ok && category != "" {
		msg += " (category='" + category + "')"
	}
	if block.Refusal != "" {
		msg += ": " + block.Refusal
	}
	return &ModelRefusalError{Message: msg, RawMessage: &raw}
}

// ErrIncompleteStream is the sentinel matched by IncompleteStreamError.Is.
var ErrIncompleteStream = errors.New("incomplete stream")

// IncompleteStreamError mirrors Python's IncompleteStreamError
// (langchain-core 1.9.3, #42321): a streamed response ended without a finish
// signal. A provider can close a stream early without sending an error, for
// example when a connection drops partway through a response — the chunks
// received so far would otherwise be returned as a complete message, so an
// agent can mistake a truncated reply for a final answer. Chat models raise
// this when require_finish_signal is enabled and no chunk carried
// finish_reason, normalized_finish_reason or finish_state. Retrying the same
// request may succeed.
//
// It is NOT a ProviderError: the stream closes cleanly (HTTP-level success).
type IncompleteStreamError struct {
	// Message is the error text; empty means the default
	// ("Stream ended without a finish signal").
	Message string
	// RawMessage is the partial message assembled from the chunks received
	// before the stream ended, if any. It is nil when no partial content
	// exists (e.g. the message-finish-event raise site).
	RawMessage *messages.Message
}

// Error implements the error interface, defaulting the message.
func (e *IncompleteStreamError) Error() string {
	if e.Message == "" {
		return "Stream ended without a finish signal"
	}
	return e.Message
}

// Is matches ErrIncompleteStream.
func (e *IncompleteStreamError) Is(target error) bool { return target == ErrIncompleteStream }

// IsModelRetryable reports true — the stream may have been cut short by a
// transient provider hiccup, so retrying the same request may succeed
// (Python: IncompleteStreamError.is_retryable = True).
func (e *IncompleteStreamError) IsModelRetryable() bool { return true }

// NewIncompleteStreamError builds the per-model error text Python's
// BaseChatModel._incomplete_stream_error produces (chat_models.py:638-645):
// "{ClassName} stream ended without a finish signal, so the response may be
// incomplete. If this model doesn't send a finish reason, set
// `require_finish_signal=False`." className is the model's class name
// (Python's type(self).__name__); raw carries the partial message when one
// was assembled.
func NewIncompleteStreamError(className string, raw *messages.Message) *IncompleteStreamError {
	msg := className + " stream ended without a finish signal, so " +
		"the response may be incomplete. If this model doesn't send a " +
		"finish reason, set `require_finish_signal=False`."
	return &IncompleteStreamError{Message: msg, RawMessage: raw}
}
