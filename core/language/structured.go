package language

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/outputparser"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
)

// StructuredCaller is implemented by ChatModels that can produce output
// conforming to a JSON schema natively (provider response_format / tool-based).
// Models that do not implement it fall back to InvokeStructured's default
// JSON-decode-and-validate path.
type StructuredCaller interface {
	InvokeStructured(ctx context.Context, input []messages.Message, sch schema.Schema) (messages.Message, error)
}

// StrictStructuredCaller is implemented by ChatModels that accept a strict
// tri-state hint alongside a schema: nil is Python's strict=None (provider
// default), a non-nil pointer is an explicit hint. It exists so callers that
// must force strictness (the agents' ProviderStrategy passes strict=True the
// way Python does at factory.py:1470-1473) can do so without disturbing the
// hint-less StructuredCaller implementations; agents fall back to
// InvokeStructured when a model does not implement it, matching Python where
// non-OpenAI models never receive a strict hint.
type StrictStructuredCaller interface {
	InvokeStructuredStrict(ctx context.Context, input []messages.Message, sch schema.Schema, strict *bool) (messages.Message, error)
}

// StructuredStreamer is the optional streaming counterpart of StructuredCaller
// (chat models able to constrain streamed output to a JSON schema natively),
// declared along the ToolBinder/FinishSignalChecker optional-interface
// convention. Models that do not implement it fall back to StreamStructured's
// transparent m.Stream path.
type StructuredStreamer interface {
	StreamStructured(ctx context.Context, input []messages.Message, sch schema.Schema, opts ...runnables.Option) (runnables.Stream[messages.Message], error)
}

// StreamStructured streams output for input constrained toward sch. If m
// implements StructuredStreamer the native path is used; otherwise m.Stream is
// passed through verbatim — the schema never reaches the wire on the fallback,
// so the guarantee is only checked downstream at the text level, exactly the
// streaming symmetric of InvokeStructured's non-native fallback.
//
// The variadic opts are the Python-faithful shape, not an ergonomic accident:
// Python's with_structured_output returns a Runnable whose stream(input,
// config, **kwargs) threads config — callbacks, tags, metadata, and the
// ls_structured_output_format marker (chat_models.py:3391-3395) — through
// every step of the wrapping RunnableSequence into the underlying model's
// stream call (langchain_core/runnables/base.py streams each step with the
// inherited config). The Go runnables.Option list is that config carrier; a
// fixed-parameter signature here would strand those options at the dispatch
// boundary, so BOTH branches forward opts verbatim — the native
// StreamStructured and the transparent m.Stream fallback — and callers cannot
// lose callbacks or run metadata however the model resolves.
//
// Divergence from Python: the base-class with_structured_output
// (chat_models.py:2793-2820) has no streaming text-fallback at all — its only
// fallback path binds the schema as a tool and streams through
// JsonOutputToolsParser. Go keeps a schema-less transparent stream because a
// Go ChatModel always has Stream; partners that need the tool-parser behavior
// implement StructuredStreamer.
func StreamStructured(
	ctx context.Context,
	m ChatModel,
	input []messages.Message,
	sch schema.Schema,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	if streamer, ok := m.(StructuredStreamer); ok {
		return streamer.StreamStructured(ctx, input, sch, opts...)
	}
	return m.Stream(ctx, input, opts...)
}

// ErrSchemaViolation is returned when a model's response text does not parse
// as JSON or is missing keys the schema marks required.
var ErrSchemaViolation = errors.New("schema violation")

// InvokeStructured calls m (or a StructuredCaller it implements) to produce a
// message whose text is JSON conforming to sch. If m implements StructuredCaller,
// the native path is used; otherwise the model is invoked normally and the
// response text is validated against sch (best-effort JSON decode + required-key
// check). The returned message's text is the model's JSON text.
func InvokeStructured(
	ctx context.Context,
	m ChatModel,
	input []messages.Message,
	sch schema.Schema,
) (messages.Message, error) {
	// Prefer the provider-native structured-output path when available so that
	// partners (e.g. OpenAI response_format) can enforce the schema upstream.
	if native, ok := m.(StructuredCaller); ok {
		msg, err := native.InvokeStructured(ctx, input, sch)
		if err != nil {
			return msg, err
		}
		if err := outputparser.RaiseIfRefused(msg); err != nil {
			return messages.Message{}, err
		}
		// Deliberate hardening: the native response text is decoded and
		// required-key checked before succeeding. This is stricter than
		// Python's dict branch (JsonOutputParser only decodes,
		// base.py:3033) and looser than its pydantic branch (full schema
		// validation) — the middle ground fixes "native path silently
		// succeeds on schema-violating or malformed JSON" without
		// reimplementing schema validation here.
		if err := validateStructuredText(messages.Text(msg), sch); err != nil {
			return messages.Message{}, err
		}
		return msg, nil
	}

	response, err := m.Invoke(ctx, input)
	if err != nil {
		return messages.Message{}, fmt.Errorf("structured output: invoke model: %w", err)
	}
	if err := outputparser.RaiseIfRefused(response); err != nil {
		return messages.Message{}, err
	}
	if err := validateStructuredText(messages.Text(response), sch); err != nil {
		return messages.Message{}, err
	}

	return response, nil
}

// validateStructuredText decodes text as one JSON value and checks the keys the
// schema marks required. The value decodes into any, so top-level arrays are
// dispatched by the schema's declared "type": an object-typed schema rejects
// them, anything else accepts (a schema that itself describes an array is
// satisfied by one). Required keys use outputparser.RequiredKeys so both the
// []string and []any encodings are honored.
func validateStructuredText(text string, sch schema.Schema) error {
	var decoded any
	if err := json.Unmarshal([]byte(text), &decoded); err != nil {
		return fmt.Errorf("structured output: parse response JSON: %w: %v",
			ErrSchemaViolation, err)
	}
	if obj, ok := decoded.(map[string]any); ok {
		for _, required := range outputparser.RequiredKeys(sch["required"]) {
			if _, present := obj[required]; !present {
				return fmt.Errorf("structured output: missing required key %q: %w",
					required, ErrSchemaViolation)
			}
		}
		return nil
	}
	if declared, _ := sch["type"].(string); declared == "object" {
		return fmt.Errorf("structured output: expected a JSON object: %w", ErrSchemaViolation)
	}
	return nil
}
