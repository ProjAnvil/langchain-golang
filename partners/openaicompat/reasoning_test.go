package openaicompat

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/langchain/chatmodels"
)

// The deepseek factory opts into partners/openai's reasoning surfacing
// (WithReasoningContentKwargs), mirroring langchain_deepseek.ChatDeepSeek's
// subclass overrides (chat_models.py:435-448, 470-487): the reasoning text
// rides additional_kwargs["reasoning_content"], per-slice on stream chunks
// and whole on the non-stream message, with OpenRouter's "reasoning" spelling
// as fallback.

// TestDeepSeekStreamReasoningContent drives a deepseek-reasoner-shaped SSE
// stream through the registry-resolved model: reasoning deltas interleaved
// with text and tool deltas surface per chunk in additional_kwargs and
// concatenate in the stream-end aggregate (merge_dicts sums strings).
func TestDeepSeekStreamReasoningContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"step one, \"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step two\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"final\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()
	t.Setenv("DEEPSEEK_API_KEY", "ds-test-key")
	t.Setenv("DEEPSEEK_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "deepseek", Model: "deepseek-reasoner"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) != 5 {
		t.Fatalf("chunks = %d, want 5: %+v", len(chunks), chunks)
	}
	wantKwargs := []any{"step one, ", "step two", nil, nil, nil}
	for i, want := range wantKwargs {
		got, present := chunks[i].AdditionalKwargs["reasoning_content"]
		if want == nil {
			if present {
				t.Fatalf("chunk %d kwargs = %v, want absent", i, got)
			}
			continue
		}
		if got != want {
			t.Fatalf("chunk %d kwargs = %v, want %v", i, got, want)
		}
	}
	if chunks[2].Content != "final" {
		t.Fatalf("content chunk = %q", chunks[2].Content)
	}
	merged := ""
	for _, chunk := range chunks {
		if v, ok := chunk.AdditionalKwargs["reasoning_content"].(string); ok {
			merged += v
		}
	}
	if merged != "step one, step two" {
		t.Fatalf("merged reasoning = %q", merged)
	}
}

// TestDeepSeekInvokeReasoningContent locks the non-stream shape through the
// registry: message.reasoning_content lands on the returned message's
// additional_kwargs next to the content.
func TestDeepSeekInvokeReasoningContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-ds-2",
			"model":"deepseek-reasoner",
			"choices":[{"message":{
				"role":"assistant",
				"content":"answer",
				"reasoning_content":"whole chain"
			}}],
			"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}
		}`))
	}))
	defer server.Close()
	t.Setenv("DEEPSEEK_API_KEY", "ds-test-key")
	t.Setenv("DEEPSEEK_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "deepseek", Model: "deepseek-reasoner"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if got := resp.AdditionalKwargs["reasoning_content"]; got != "whole chain" {
		t.Fatalf("reasoning_content = %v, want %q", got, "whole chain")
	}
	if resp.Content != "answer" {
		t.Fatalf("content = %q", resp.Content)
	}
}

// TestDeepSeekInvokeReasoningOpenRouterSpelling locks the fallback
// (chat_models.py:441-448): when the deepseek factory is pointed at an
// OpenRouter-style endpoint spelling the field "reasoning", it surfaces under
// the same additional_kwargs key.
func TestDeepSeekInvokeReasoningOpenRouterSpelling(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"gen-or-2",
			"model":"deepseek/deepseek-r1",
			"choices":[{"message":{
				"role":"assistant",
				"content":"answer",
				"reasoning":"routed chain"
			}}],
			"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}
		}`))
	}))
	defer server.Close()
	t.Setenv("DEEPSEEK_API_KEY", "ds-test-key")
	t.Setenv("DEEPSEEK_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "deepseek", Model: "deepseek/deepseek-r1"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if got := resp.AdditionalKwargs["reasoning_content"]; got != "routed chain" {
		t.Fatalf("reasoning_content = %v, want %q", got, "routed chain")
	}
}

// The openrouter factory opts into the full reasoning field set
// (langchain_openrouter.ChatOpenRouter's subclass overrides,
// chat_models.py:1320-1329, 1366-1369, 1453-1456): reasoning AND
// reasoning_details surface inbound on the non-stream message and per stream
// chunk (details list-concatenating across chunks like Python's chunk add),
// and assistant messages replay both onto the wire — details merged
// (consecutive same-(type, index) fragments collapsed) and OpenAI Responses
// `rs_*` ephemeral ids stripped — so multi-turn tool loops round-trip.

// TestOpenRouterInvokeReasoningDetails ports TestReasoningDetails's
// test_reasoning_details_in_non_streaming_response and
// test_reasoning_and_reasoning_details_coexist through the registry.
func TestOpenRouterInvokeReasoningDetails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"gen-or-3",
			"model":"openai/o4-mini",
			"choices":[{"message":{
				"role":"assistant",
				"content":"9.9 is larger than 9.11",
				"reasoning":"Comparing decimals: 9.9 = 9.90 > 9.11",
				"reasoning_details":[
					{"type":"reasoning.text","text":"Let me compare these numbers..."},
					{"type":"reasoning.text","text":"9.9 wins"}
				]
			},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}
		}`))
	}))
	defer server.Close()
	t.Setenv("OPENROUTER_API_KEY", "or-test-key")
	t.Setenv("OPENROUTER_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "openrouter", Model: "openai/o4-mini"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("Which is larger: 9.11 or 9.9?")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	if got := resp.AdditionalKwargs["reasoning_content"]; got != "Comparing decimals: 9.9 = 9.90 > 9.11" {
		t.Fatalf("reasoning_content = %v", got)
	}
	details, ok := resp.AdditionalKwargs["reasoning_details"].([]any)
	if !ok || len(details) != 2 {
		t.Fatalf("reasoning_details = %#v, want 2 entries", resp.AdditionalKwargs["reasoning_details"])
	}
	if resp.Content != "9.9 is larger than 9.11" {
		t.Fatalf("content = %q", resp.Content)
	}
}

// TestOpenRouterStreamReasoningDetails ports TestReasoningDetails's
// test_reasoning_details_in_streaming_chunk plus the chunk concatenation of
// test_streamed_reasoning_details_roundtrip_to_next_turn_payload through the
// registry: each delta's fragment rides its own chunk and the stream-end
// aggregate list-concatenates the three fragments (chunk __add__ parity).
func TestOpenRouterStreamReasoningDetails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning\":\"The user wants\",\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\"The\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\" a comparison\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"signature\":\"sig_abc123\",\"format\":\"anthropic-claude-v1\",\"index\":0.0}]},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"9.9 is larger\"},\"index\":0}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()
	t.Setenv("OPENROUTER_API_KEY", "or-test-key")
	t.Setenv("OPENROUTER_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "openrouter", Model: "openai/o4-mini"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("Think about this")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	// Fragments 1-3 carry one detail entry each; the reasoning text rides the
	// first fragment's chunk (one delta carried both keys).
	fragmentChunks := 0
	var firstReasoning string
	for _, chunk := range chunks {
		if list, ok := chunk.AdditionalKwargs["reasoning_details"].([]any); ok {
			fragmentChunks++
			if len(list) != 1 {
				t.Fatalf("fragment chunk reasoning_details = %#v, want one entry", list)
			}
		}
		if s, ok := chunk.AdditionalKwargs["reasoning_content"].(string); ok && firstReasoning == "" {
			firstReasoning = s
		}
	}
	if fragmentChunks != 3 {
		t.Fatalf("fragment chunks = %d, want 3", fragmentChunks)
	}
	if firstReasoning != "The user wants" {
		t.Fatalf("reasoning_content = %q", firstReasoning)
	}
}

// TestOpenRouterReasoningReplayMultiTurn ports
// test_ai_message_with_both_reasoning_fields_to_dict plus the tool-loop
// replay the Python _convert_message_to_dict comment describes: turn one's
// assistant message (tool call + fragmented reasoning_details carrying an
// rs_ id) replays onto turn two's wire body with the reasoning text, the
// fragments merged into one entry, and the rs_ id stripped.
func TestOpenRouterReasoningReplayMultiTurn(t *testing.T) {
	var turnBodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		turnBodies = append(turnBodies, body)
		if len(turnBodies) == 1 {
			_, _ = w.Write([]byte(`{
				"id":"gen-or-4",
				"model":"openai/o4-mini",
				"choices":[{"message":{
					"role":"assistant",
					"content":"",
					"reasoning":"I should look it up",
					"reasoning_details":[
						{"type":"reasoning.text","id":"rs_053a05e24b0da75e0169fa358ea9fc81908b18aff8157798c1","text":"The","format":"anthropic-claude-v1","index":0.0},
						{"type":"reasoning.text","text":" user asks","format":"anthropic-claude-v1","index":0.0},
						{"type":"reasoning.text","signature":"sig_abc123","format":"anthropic-claude-v1","index":0.0}
					],
					"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"x\"}"}}]
				},"finish_reason":"tool_calls"}],
				"usage":{"prompt_tokens":5,"completion_tokens":5,"total_tokens":10}
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"id":"gen-or-5",
			"model":"openai/o4-mini",
			"choices":[{"message":{"role":"assistant","content":"the answer"},"finish_reason":"stop"}],
			"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}
		}`))
	}))
	defer server.Close()
	t.Setenv("OPENROUTER_API_KEY", "or-test-key")
	t.Setenv("OPENROUTER_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "openrouter", Model: "openai/o4-mini"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}

	first, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("first turn: %v", err)
	}
	if len(first.ToolCalls) != 1 || first.ToolCalls[0].ID != "call_1" {
		t.Fatalf("first turn tool calls = %+v", first.ToolCalls)
	}
	if got := first.AdditionalKwargs["reasoning_content"]; got != "I should look it up" {
		t.Fatalf("first turn reasoning_content = %v", got)
	}

	// Tool loop: feed the assistant message and its tool result back.
	if _, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("hi"), first, {Role: messages.RoleTool, Content: "result", ToolCallID: "call_1"},
	}); err != nil {
		t.Fatalf("second turn: %v", err)
	}

	second := turnBodies[1]
	msgs, ok := second["messages"].([]any)
	if !ok || len(msgs) != 3 {
		t.Fatalf("second turn messages = %#v, want 3 entries", second["messages"])
	}
	assistant, ok := msgs[1].(map[string]any)
	if !ok {
		t.Fatalf("messages[1] = %T, want object", msgs[1])
	}
	if assistant["reasoning"] != "I should look it up" {
		t.Fatalf("replayed reasoning = %#v", assistant["reasoning"])
	}
	wantDetails := []any{map[string]any{
		"type":      "reasoning.text",
		"text":      "The user asks",
		"format":    "anthropic-claude-v1",
		"signature": "sig_abc123",
		"index":     0.0,
	}}
	if !reflect.DeepEqual(assistant["reasoning_details"], wantDetails) {
		t.Fatalf("replayed reasoning_details = %#v, want %#v", assistant["reasoning_details"], wantDetails)
	}
	toolMsg, ok := msgs[2].(map[string]any)
	if !ok || toolMsg["tool_call_id"] != "call_1" {
		t.Fatalf("tool message = %#v", msgs[2])
	}
	for _, field := range []string{"reasoning", "reasoning_details"} {
		if _, present := toolMsg[field]; present {
			t.Fatalf("tool message must not carry %q", field)
		}
	}
}

// TestDeepSeekDoesNotCaptureReasoningDetails locks the deepseek wire
// contract against the shared-details extension: langchain_deepseek captures
// only the reasoning text (chat_models.py:435-448, 470-487), so a stream
// whose deltas carry OpenRouter-style reasoning_details must NOT surface
// them on the deepseek-resolved model.
func TestDeepSeekDoesNotCaptureReasoningDetails(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w,
			"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"thinking\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"reasoning_details\":[{\"type\":\"reasoning.text\",\"text\":\"fragment\",\"index\":0.0}]}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"}}]}\n\n"+
				"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n",
		)
	}))
	defer server.Close()
	t.Setenv("DEEPSEEK_API_KEY", "ds-test-key")
	t.Setenv("DEEPSEEK_API_BASE", server.URL)

	model, err := chatmodels.Resolve(chatmodels.ChatModelSpec{Provider: "deepseek", Model: "deepseek-reasoner"})
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer stream.Close()
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if !ok {
			break
		}
		if _, present := chunk.AdditionalKwargs["reasoning_details"]; present {
			t.Fatalf("deepseek must not capture reasoning_details: %#v", chunk.AdditionalKwargs)
		}
	}
}
