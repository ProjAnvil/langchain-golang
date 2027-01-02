package messages

import (
	"encoding/json"
	"fmt"
	"maps"
	"strings"
)

// This file mirrors langchain_core/messages/utils.py's convert_to_messages and
// convert_to_openai_messages. The Go port reduces Python's MessageLikeRepresentation
// union (BaseMessage | str | dict | tuple) to the three shapes the Message struct
// can express: an existing Message, a raw string (human shorthand), or a
// map[string]any carrying "role" and "content".

// ConvertToMessages converts a sequence of message-like values into a slice of
// Messages. Each element may be:
//
//   - a Message (passed through unchanged);
//   - a string (wrapped as a human-role Message whose Content is that string); or
//   - a map[string]any with "role" and "content" keys, where "content" is either a
//     string or a list of content-block maps parsed via ParseContentBlock. String
//     elements inside a content list are treated as text blocks. Top-level keys
//     that are declared Message fields (usage_metadata, invalid_tool_calls,
//     tool_calls, response_metadata, artifact, ...) populate the struct; every
//     other key lands in AdditionalKwargs, merged with the dict's nested
//     "additional_kwargs" (#42696 semantics — see messageFromDict).
//
// It mirrors Python's convert_to_messages and raises a typed error (the Go analog
// of Python's ValueError) on unsupported inputs and malformed declared-field
// values (*FieldValidationError, the analog of the constructor's ValidationError).
func ConvertToMessages(inputs []any) ([]Message, error) {
	out := make([]Message, 0, len(inputs))
	for i, input := range inputs {
		msg, err := convertToMessage(input)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		out = append(out, msg)
	}
	return out, nil
}

func convertToMessage(input any) (Message, error) {
	switch value := input.(type) {
	case Message:
		return value, nil
	case *Message:
		if value == nil {
			return Message{}, fmt.Errorf("unsupported message type <nil>: expected Message, string, or map[string]any")
		}
		return *value, nil
	case string:
		return Human(value), nil
	case map[string]any:
		return messageFromDict(value)
	default:
		return Message{}, fmt.Errorf("unsupported message type %T: expected Message, string, or map[string]any", input)
	}
}

// FieldValidationError is the Go analog of the pydantic ValidationError that
// Python's message constructors raise when a declared field's value has the
// wrong shape. #42696 made convert_to_messages validate declared-field values
// like the constructor does (libs/core/langchain_core/messages/utils.py:707-710)
// instead of silently coercing or dropping them; Field names the offending
// message-dict key (with an index suffix for list entries), Reason states the
// problem, and Value carries the rejected value. Callers can errors.As into it.
type FieldValidationError struct {
	Field  string
	Reason string
	Value  any
}

func (e *FieldValidationError) Error() string {
	if e.Value == nil {
		return fmt.Sprintf("invalid message field %q: %s", e.Field, e.Reason)
	}
	return fmt.Sprintf("invalid message field %q: %s (got %v)", e.Field, e.Reason, e.Value)
}

// messageFromDict builds a Message from a {"role", "content"} map. It mirrors
// Python's _create_message_from_message_type after #42696
// (libs/core/langchain_core/messages/utils.py:650-742): "role" is preferred
// over "type", content may be a string or a list of block maps (or strings,
// which become text blocks), and top-level keys are split — keys that are
// declared fields of the message class go to the constructor (here: the Go
// Message struct's own fields), everything else lands in AdditionalKwargs,
// merged with the dict's nested "additional_kwargs" (utils.py:704-716).
//
// Python routes by the resolved message class's model_fields (so artifact
// reaches ToolMessage.artifact but usage_metadata on a system dict would stay
// in additional_kwargs); the Go Message is a single struct carrying every
// role's fields at once, so declared-field routing is role-independent — the
// residual per-key divergences (example, status, tool_call_chunks) are listed
// in DIVERGENCES.md.
func messageFromDict(m map[string]any) (Message, error) {
	roleValue, ok := m["role"]
	consumedRoleKey := "role"
	if !ok {
		roleValue, ok = m["type"]
		consumedRoleKey = "type"
	}
	if !ok {
		return Message{}, fmt.Errorf("message dict must contain 'role' and 'content' keys, got %v", m)
	}
	roleStr, ok := roleValue.(string)
	if !ok {
		return Message{}, fmt.Errorf("message 'role' must be a string, got %T", roleValue)
	}
	role, err := roleFromString(roleStr)
	if err != nil {
		return Message{}, err
	}

	contentValue, ok := m["content"]
	if !ok {
		return Message{}, fmt.Errorf("message dict must contain 'role' and 'content' keys, got %v", m)
	}

	msg := Message{Role: role}
	switch content := contentValue.(type) {
	case nil:
		// Python treats a missing/None content as the empty string.
		msg.Content = ""
	case string:
		msg.Content = content
	case []any:
		blocks, err := parseContentBlocks(content)
		if err != nil {
			return Message{}, err
		}
		msg.ContentBlocks = blocks
	default:
		return Message{}, fmt.Errorf("unsupported message content type %T", contentValue)
	}

	// Python collects unknown keys into `extra` and merges the dict's own
	// nested additional_kwargs over them (utils.py:704-712): nested keys stay
	// nested — including legacy additional_kwargs.usage_metadata — and win on
	// conflict, since nested additional_kwargs is a declared field that Python
	// passes through whole.
	extra := map[string]any{}

	// Python resolves declared fields against message_cls.model_fields
	// (utils.py:707). The Go Message struct's json tags are the equivalent
	// declaration; only the keys below route to the struct.
	for key, value := range m {
		switch key {
		case consumedRoleKey, "content":
			// Already consumed above.
		case "role", "type":
			// Python pops only the consumed key and leaves the other one in
			// additional_kwargs (utils.py:707 keeps "type" out of the
			// constructor); mirror that.
			extra[key] = value
		case "name":
			if name, ok := value.(string); ok {
				msg.Name = name
			}
		case "id":
			if id, ok := value.(string); ok {
				msg.ID = id
			}
		case "tool_call_id":
			if toolCallID, ok := value.(string); ok {
				msg.ToolCallID = toolCallID
			}
		case "tool_calls":
			if toolCalls, ok := value.([]any); ok {
				msg.ToolCalls = parseToolCalls(toolCalls)
			}
		case "response_metadata":
			if responseMetadata, ok := value.(map[string]any); ok {
				msg.ResponseMetadata = responseMetadata
			}
		case "additional_kwargs":
			// Handled after the loop: merged into extra without hoisting.
		case "usage_metadata":
			usage, err := parseUsageMetadata(value)
			if err != nil {
				return Message{}, err
			}
			msg.UsageMetadata = usage
		case "invalid_tool_calls":
			invalid, err := parseInvalidToolCalls(value)
			if err != nil {
				return Message{}, err
			}
			msg.InvalidToolCalls = invalid
		case "artifact":
			// Go Message carries ToolMessage.artifact end-to-end
			// (messages.go Artifact field).
			if value != nil {
				msg.Artifact = value
			}
		case "provider_native_event":
			if event, ok := value.(map[string]any); ok {
				msg.ProviderNativeEvent = event
			}
		case "content_blocks":
			// Go dump shape: structured blocks serialized at the top level
			// (Message.MarshalJSON). Python has no such key — its block
			// content arrives under "content" — so this only fires on
			// Go-produced dicts. Blocks parse like a content list.
			blocks, err := parseContentBlocksField(value)
			if err != nil {
				return Message{}, err
			}
			msg.ContentBlocks = append(msg.ContentBlocks, blocks...)
		default:
			// Unknown key → additional_kwargs (utils.py:711). Notably this
			// covers "example", which Python special-cases into the
			// constructor (utils.py:707 `or key == "example"`, an extra="allow"
			// model attribute on HumanMessage/AIMessage): the Go Message struct
			// has no Example field, so it stays nested here — see
			// DIVERGENCES.md. Also covers Python-declared fields with no Go
			// counterpart (status, tool_call_chunks, refusal) and legacy
			// payloads whose keys used to be silently dropped.
			extra[key] = value
		}
	}

	if nested, ok := m["additional_kwargs"]; ok && nested != nil {
		nestedMap, ok := nested.(map[string]any)
		if !ok {
			return Message{}, &FieldValidationError{
				Field:  "additional_kwargs",
				Reason: "expected an object",
				Value:  nested,
			}
		}
		maps.Copy(extra, nestedMap)
	}
	if roleStr == "developer" {
		// Python stamps SystemMessage.additional_kwargs.__openai_role__ for
		// developer dicts (utils.py:713-714); after the nested merge, so the
		// marker wins over a nested value. The Go Role enum has no developer
		// member — the marker plus RoleSystem is the round-trip carrier.
		extra["__openai_role__"] = "developer"
	}
	if len(extra) > 0 {
		msg.AdditionalKwargs = extra
	}
	return msg, nil
}

// parseContentBlocksField parses a "content_blocks" dict field: a list of
// block maps (strings are not Go-produced but are accepted like a content
// list). A nil value is treated as absent, mirroring Python's None-value
// declared fields being skipped (utils.py:708-710).
func parseContentBlocksField(value any) ([]ContentBlock, error) {
	if value == nil {
		return nil, nil
	}
	list, ok := value.([]any)
	if !ok {
		return nil, &FieldValidationError{
			Field:  "content_blocks",
			Reason: "expected a list of content blocks",
			Value:  value,
		}
	}
	return parseContentBlocks(list)
}

// parseUsageMetadata decodes a message dict's usage_metadata into the
// UsageMetadata struct. Python validates the field like its constructor
// (#42696): UsageMetadata requires input_tokens, output_tokens and
// total_tokens (ai.py:138-144), so a partial dict such as {"total_tokens": 3}
// raises ValidationError — mirrored here as a typed *FieldValidationError
// naming the missing keys instead of a zero-filled struct. A nil value is
// absent (utils.py:708-710 skips None declared fields).
func parseUsageMetadata(value any) (UsageMetadata, error) {
	if value == nil {
		return UsageMetadata{}, nil
	}
	switch typed := value.(type) {
	case UsageMetadata:
		return typed, nil
	case *UsageMetadata:
		if typed == nil {
			return UsageMetadata{}, nil
		}
		return *typed, nil
	case map[string]any:
		var missing []string
		for _, key := range []string{"input_tokens", "output_tokens", "total_tokens"} {
			if _, ok := typed[key]; !ok {
				missing = append(missing, key)
			}
		}
		if len(missing) > 0 {
			return UsageMetadata{}, &FieldValidationError{
				Field:  "usage_metadata",
				Reason: "missing required field(s) " + strings.Join(missing, ", ") + " (input_tokens, output_tokens and total_tokens are required)",
				Value:  value,
			}
		}
		// Round-trip through JSON so the decode follows the UsageMetadata
		// struct's declared shape (including the token-details sub-structs);
		// non-numeric or fractional counts surface as decode failures wrapped
		// in the same typed error.
		data, err := json.Marshal(typed)
		if err != nil {
			return UsageMetadata{}, &FieldValidationError{
				Field:  "usage_metadata",
				Reason: "not a valid usage metadata object",
				Value:  value,
			}
		}
		var usage UsageMetadata
		if err := json.Unmarshal(data, &usage); err != nil {
			return UsageMetadata{}, &FieldValidationError{
				Field:  "usage_metadata",
				Reason: "token counts must be integers (" + err.Error() + ")",
				Value:  value,
			}
		}
		return usage, nil
	default:
		return UsageMetadata{}, &FieldValidationError{
			Field:  "usage_metadata",
			Reason: "expected an object with input_tokens, output_tokens and total_tokens",
			Value:  value,
		}
	}
}

// parseInvalidToolCalls decodes a message dict's invalid_tool_calls list into
// []InvalidToolCall. Entries keep the raw args STRING (Python InvalidToolCall,
// content.py:337-363: args is the unparsed argument text and error the parse
// failure); a non-object entry or a non-string name/args/id/error raises the
// same typed error the constructor-side validation now produces (#42696).
// Python entry keys without a Go field ("type", "index", "extras") are
// ignored, like pydantic's TypedDict extra-key handling, so Go and Python
// dumps both decode.
func parseInvalidToolCalls(value any) ([]InvalidToolCall, error) {
	if value == nil {
		return nil, nil
	}
	switch typed := value.(type) {
	case []InvalidToolCall:
		return append([]InvalidToolCall(nil), typed...), nil
	case []any:
		out := make([]InvalidToolCall, 0, len(typed))
		for i, entry := range typed {
			switch call := entry.(type) {
			case InvalidToolCall:
				out = append(out, call)
			case map[string]any:
				invalid, err := invalidToolCallFromMap(call)
				if err != nil {
					return nil, &FieldValidationError{
						Field:  fmt.Sprintf("invalid_tool_calls[%d]", i),
						Reason: err.Field + ": " + err.Reason,
						Value:  err.Value,
					}
				}
				out = append(out, invalid)
			default:
				return nil, &FieldValidationError{
					Field:  fmt.Sprintf("invalid_tool_calls[%d]", i),
					Reason: "expected an object with name, args (raw string), id and error",
					Value:  entry,
				}
			}
		}
		return out, nil
	default:
		return nil, &FieldValidationError{
			Field:  "invalid_tool_calls",
			Reason: "expected a list of invalid tool call objects",
			Value:  value,
		}
	}
}

func invalidToolCallFromMap(call map[string]any) (InvalidToolCall, *FieldValidationError) {
	var invalid InvalidToolCall
	for _, key := range []string{"name", "args", "id", "error"} {
		value, ok := call[key]
		if !ok || value == nil {
			continue
		}
		str, ok := value.(string)
		if !ok {
			return InvalidToolCall{}, &FieldValidationError{
				Field:  key,
				Reason: "expected a string (args carries the raw argument text)",
				Value:  value,
			}
		}
		switch key {
		case "name":
			invalid.Name = str
		case "args":
			invalid.Args = str
		case "id":
			invalid.ID = str
		case "error":
			invalid.Err = str
		}
	}
	return invalid, nil
}

// roleFromString maps a wire role string to a Role. It accepts the same aliases
// Python's _create_message_from_message_type does for the roles the Go Message
// models (system/human/ai/tool). Python's "function" and "remove" message types
// have no Role counterpart in this port and are rejected.
func roleFromString(role string) (Role, error) {
	switch role {
	case "human", "user":
		return RoleHuman, nil
	case "ai", "assistant":
		return RoleAI, nil
	case "system", "developer":
		return RoleSystem, nil
	case "tool":
		return RoleTool, nil
	default:
		return "", fmt.Errorf(
			"unexpected message type %q: use one of 'human', 'user', 'ai', 'assistant', 'system', 'developer', or 'tool'",
			role,
		)
	}
}

func parseContentBlocks(values []any) ([]ContentBlock, error) {
	blocks := make([]ContentBlock, 0, len(values))
	for i, value := range values {
		switch block := value.(type) {
		case string:
			blocks = append(blocks, TextBlock{Text: block})
		case map[string]any:
			blocks = append(blocks, ParseContentBlock(block))
		default:
			return nil, fmt.Errorf("unsupported content block type %T at index %d", value, i)
		}
	}
	return blocks, nil
}

// parseToolCalls converts a raw tool_calls list into []ToolCall, accepting both
// the OpenAI wire shape ({"id", "type": "function", "function": {"name", "arguments"}})
// and the LangChain shape ({"id", "name", "args"}). Invalid elements are skipped.
func parseToolCalls(values []any) []ToolCall {
	out := make([]ToolCall, 0, len(values))
	for _, value := range values {
		tcMap, ok := value.(map[string]any)
		if !ok {
			continue
		}
		if fn, ok := tcMap["function"].(map[string]any); ok {
			// OpenAI format: parse the JSON-encoded arguments string.
			args := fn["arguments"]
			if argsStr, ok := args.(string); ok {
				args = parseJSONArgs(argsStr)
			}
			name, _ := fn["name"].(string)
			id, _ := tcMap["id"].(string)
			out = append(out, ToolCall{ID: id, Name: name, Args: argsAsMap(args)})
			continue
		}
		name, _ := tcMap["name"].(string)
		id, _ := tcMap["id"].(string)
		args, _ := tcMap["args"].(map[string]any)
		out = append(out, ToolCall{ID: id, Name: name, Args: args})
	}
	return out
}

// parseJSONArgs decodes an OpenAI-format arguments string. On failure it returns
// the raw string so no data is silently dropped.
func parseJSONArgs(raw string) any {
	var decoded map[string]any
	if err := json.Unmarshal([]byte(raw), &decoded); err != nil {
		return raw
	}
	return decoded
}

func argsAsMap(value any) map[string]any {
	if m, ok := value.(map[string]any); ok {
		return m
	}
	return nil
}

// ConvertToOpenAIMessages converts a slice of Messages into OpenAI-format dicts
// with {"role", "content"} keys. It mirrors Python's convert_to_openai_messages:
//
//   - RoleSystem -> "system", RoleHuman -> "user", RoleAI -> "assistant",
//     RoleTool -> "tool";
//   - content is the message's string content, or a list of block maps produced by
//     BlockToMap when the message carries structured ContentBlocks;
//   - "name" and "tool_call_id" are included when set;
//   - an AI message with ToolCalls emits the OpenAI tool_calls shape
//     {"type": "function", "id", "function": {"name", "arguments"}}.
//
// Unlike Python's helper, this port does not collapse all-text block content into
// a single joined string (the text_format="string" behavior); block content is
// always emitted as a list of block maps.
func ConvertToOpenAIMessages(messages []Message) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(messages))
	for i, message := range messages {
		// Anthropic-style tool_result blocks expand into OpenAI ToolMessages
		// inserted before the carrying message (utils.py:565-600); the
		// carrying human message keeps its remaining blocks.
		toolResults, remaining, err := extractToolResultBlocks(message)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		out = append(out, toolResults...)
		message.ContentBlocks = remaining

		role, err := openAIRole(message.Role)
		if err != nil {
			return nil, fmt.Errorf("messages[%d]: %w", i, err)
		}
		oai := map[string]any{"role": role}
		if message.Name != "" {
			oai["name"] = message.Name
		}
		if message.ToolCallID != "" {
			oai["tool_call_id"] = message.ToolCallID
		}
		toolCalls := message.ToolCalls
		// tool_use content blocks synthesize into tool_calls when the message
		// carries none (utils.py:590-597: blocks and tool_calls merge by id).
		if message.Role == RoleAI {
			synthesized, remainingBlocks, err := synthesizeToolUseBlocks(message)
			if err != nil {
				return nil, fmt.Errorf("messages[%d]: %w", i, err)
			}
			toolCalls = mergeToolCallsByID(toolCalls, synthesized)
			message.ContentBlocks = remainingBlocks
		}
		if message.Role == RoleAI && len(toolCalls) > 0 {
			oai["tool_calls"] = openAIToolCalls(toolCalls)
			if message.Content == "" && len(message.ContentBlocks) == 0 {
				// Python forces content: null alongside tool_calls
				// (utils.py:525-526).
				oai["content"] = nil
				out = append(out, oai)
				continue
			}
		}
		oai["content"] = openAIContent(message)
		out = append(out, oai)
	}
	return out, nil
}

// extractToolResultBlocks pulls tool_result blocks out of a message's content
// and renders each as an OpenAI ToolMessage dict (utils.py:565-600). Human
// messages carrying tool_result blocks are the Anthropic multi-turn shape.
func extractToolResultBlocks(message Message) ([]map[string]any, []ContentBlock, error) {
	var toolMessages []map[string]any
	remaining := make([]ContentBlock, 0, len(message.ContentBlocks))
	for _, block := range message.ContentBlocks {
		m := BlockToMap(block)
		blockType, _ := m["type"].(string)
		if blockType != "tool_result" {
			remaining = append(remaining, block)
			continue
		}
		toolUseID, _ := m["tool_use_id"].(string)
		content := m["content"]
		toolMessages = append(toolMessages, map[string]any{
			"role":         "tool",
			"tool_call_id": toolUseID,
			"content":      toolResultContentJSON(content),
		})
	}
	return toolMessages, remaining, nil
}

// toolResultContentJSON renders a tool_result block's content (string or
// block list) as the ToolMessage content.
func toolResultContentJSON(content any) any {
	switch typed := content.(type) {
	case string:
		if typed == "" {
			return nil
		}
		return typed
	case []any:
		out := make([]map[string]any, 0, len(typed))
		for _, entry := range typed {
			if m, ok := entry.(map[string]any); ok {
				out = append(out, m)
			}
		}
		if len(out) > 0 {
			return out
		}
	}
	return nil
}

// synthesizeToolUseBlocks converts tool_use content blocks into ToolCalls
// (utils.py:590-597), returning the calls and the non-tool_use blocks.
func synthesizeToolUseBlocks(message Message) ([]ToolCall, []ContentBlock, error) {
	var calls []ToolCall
	remaining := make([]ContentBlock, 0, len(message.ContentBlocks))
	for _, block := range message.ContentBlocks {
		m := BlockToMap(block)
		blockType, _ := m["type"].(string)
		if blockType != "tool_use" {
			remaining = append(remaining, block)
			continue
		}
		id, _ := m["id"].(string)
		name, _ := m["name"].(string)
		args, _ := m["input"].(map[string]any)
		if args == nil {
			args = map[string]any{}
		}
		calls = append(calls, ToolCall{ID: id, Name: name, Args: args})
	}
	return calls, remaining, nil
}

// mergeToolCallsByID unions explicit ToolCalls with block-synthesized ones,
// first occurrence winning (Python dedupes by id, utils.py:590-597).
func mergeToolCallsByID(explicit, synthesized []ToolCall) []ToolCall {
	seen := map[string]bool{}
	merged := make([]ToolCall, 0, len(explicit)+len(synthesized))
	for _, call := range append(append([]ToolCall(nil), explicit...), synthesized...) {
		if seen[call.ID] {
			continue
		}
		seen[call.ID] = true
		merged = append(merged, call)
	}
	return merged
}

// openAIRole maps a Role to its OpenAI wire string. It mirrors Python's
// _get_message_openai_role for the roles this port models.
func openAIRole(role Role) (string, error) {
	switch role {
	case RoleSystem:
		return "system", nil
	case RoleHuman:
		return "user", nil
	case RoleAI:
		return "assistant", nil
	case RoleTool:
		return "tool", nil
	default:
		return "", fmt.Errorf("unknown message role %q", role)
	}
}

// openAIContent returns the OpenAI content value: the message's string content,
// or a list of block maps when structured blocks are present.
// Refusal blocks are emitted as bare {"type","refusal"} parts — id/index/extras
// are NOT forwarded (Python utils.py:1955-1959 builds a fresh two-key dict, and
// test_refusal.py:200-207 pins extras staying off the wire); empty-text
// refusals are dropped ("Refusals without text have nothing to send").
func openAIContent(message Message) any {
	if len(message.ContentBlocks) > 0 {
		blocks := make([]map[string]any, 0, len(message.ContentBlocks))
		for _, block := range message.ContentBlocks {
			if rb, ok := block.(RefusalBlock); ok {
				if rb.Refusal == "" {
					continue
				}
				blocks = append(blocks, map[string]any{"type": "refusal", "refusal": rb.Refusal})
				continue
			}
			blocks = append(blocks, BlockToMap(block))
		}
		return blocks
	}
	return message.Content
}

// openAIToolCalls converts ToolCalls to OpenAI's tool_calls shape, mirroring
// Python's _convert_to_openai_tool_calls (arguments JSON-encoded with
// ensure_ascii=False, which Go's json encoding matches natively).
func openAIToolCalls(calls []ToolCall) []map[string]any {
	out := make([]map[string]any, 0, len(calls))
	for _, call := range calls {
		out = append(out, map[string]any{
			"type": "function",
			"id":   call.ID,
			"function": map[string]any{
				"name":      call.Name,
				"arguments": toolCallArgsJSON(call.Args),
			},
		})
	}
	return out
}
