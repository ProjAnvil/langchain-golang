package openaicompat

import (
	"fmt"
	"net/http"
	"net/http/httptest"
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
