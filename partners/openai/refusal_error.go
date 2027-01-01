package openai

import (
	"github.com/projanvil/langchain-golang/core/lcerrors"
	"github.com/projanvil/langchain-golang/core/messages"
)

// OpenAIRefusalError mirrors Python's OpenAIRefusalError (base.py:4770-4781):
// raised when an OpenAI model refuses a structured output request, and for
// responses stopped by a content filter (finish_reason="content_filter").
//
// It wraps *lcerrors.ModelRefusalError (Python subclasses it), so provider-
// agnostic code can errors.As / errors.Is the base type exactly like
// Python's `isinstance(err, ModelRefusalError)`: Unwrap exposes the wrapped
// error and Is matches the ErrModelRefusal sentinel.
type OpenAIRefusalError struct {
	// Refusal is the wrapped ModelRefusalError carrying the refusal text
	// (Message) and the raw model response (RawMessage).
	Refusal *lcerrors.ModelRefusalError
}

// Error renders the wrapped refusal text.
func (e *OpenAIRefusalError) Error() string { return e.Refusal.Error() }

// Unwrap exposes the wrapped *lcerrors.ModelRefusalError.
func (e *OpenAIRefusalError) Unwrap() error { return e.Refusal }

// Is matches the ErrModelRefusal sentinel so errors.Is chains like the base.
func (e *OpenAIRefusalError) Is(target error) bool {
	return target == lcerrors.ErrModelRefusal
}

// contentFilterMessage is the error text for a content-filter stop, matching
// Python verbatim (base.py:4658, pinned by test_base.py:6348/6448).
const contentFilterMessage = "Model output was stopped by a content filter"

// raiseOnRefusal ports _raise_on_refusal (base.py:4646-4659): raises (returns)
// an *OpenAIRefusalError when the message carries a refusal content block —
// its text when present, else the wrapped default — or when the response
// stopped because of a content filter (the CC finish_reason or the Responses
// incomplete_details.reason). Returns nil otherwise.
//
// Applied per message on invoke and per chunk on stream, the Go stand-in for
// _RefusalCheckedParser's invoke/transform hooks (base.py:4720-4745).
func raiseOnRefusal(message messages.Message) error {
	for _, block := range message.ContentBlocks {
		if rb, ok := block.(messages.RefusalBlock); ok {
			raw := message
			return &OpenAIRefusalError{Refusal: &lcerrors.ModelRefusalError{
				Message:    rb.Refusal,
				RawMessage: &raw,
			}}
		}
	}
	if reason, _ := message.ResponseMetadata["finish_reason"].(string); reason == "content_filter" {
		raw := message
		return &OpenAIRefusalError{Refusal: &lcerrors.ModelRefusalError{
			Message:    contentFilterMessage,
			RawMessage: &raw,
		}}
	}
	if details, ok := message.ResponseMetadata["incomplete_details"].(map[string]any); ok {
		if reason, _ := details["reason"].(string); reason == "content_filter" {
			raw := message
			return &OpenAIRefusalError{Refusal: &lcerrors.ModelRefusalError{
				Message:    contentFilterMessage,
				RawMessage: &raw,
			}}
		}
	}
	return nil
}

// RaiseOnRefusal implements structuredoutput.RefusalRaiser, wiring the
// provider refusal report into the with_structured_output core: Python wraps
// every method's parser in _RefusalCheckedParser (base.py:4720-4745), whose
// invoke calls _raise_on_refusal before parsing and whose transform checks
// every streamed chunk; Go's structured-output core runs this method at the
// same two consumption points on the resolved model.
func (m ChatModel) RaiseOnRefusal(message messages.Message) error {
	return raiseOnRefusal(message)
}
