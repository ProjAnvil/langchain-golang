package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	coretools "github.com/projanvil/langchain-golang/core/tools"
)

func TestChatCompletionsInvoke(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-123",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"hello back"}}],
			"usage":{"input_tokens":5,"output_tokens":6,"total_tokens":11}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()

	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hello")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if gotPath != "/chat/completions" {
		t.Fatalf("path = %q, want /chat/completions", gotPath)
	}
	if resp.Content != "hello back" {
		t.Fatalf("content = %q", resp.Content)
	}
	if gotBody["model"] != "gpt-test" {
		t.Fatalf("model = %v", gotBody["model"])
	}
	if msgs, ok := gotBody["messages"].([]any); !ok || len(msgs) != 1 {
		t.Fatalf("messages = %v", gotBody["messages"])
	}
}

func TestChatCompletionsToolCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-456",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"","tool_calls":[{
				"id":"call_1","type":"function",
				"function":{"name":"search","arguments":"{\"q\":\"hi\"}"}
			}]}}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()

	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("search hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(resp.ToolCalls) != 1 {
		t.Fatalf("tool calls = %d, want 1", len(resp.ToolCalls))
	}
	tc := resp.ToolCalls[0]
	if tc.ID != "call_1" || tc.Name != "search" || tc.Args["q"] != "hi" {
		t.Fatalf("tool call = %#v", tc)
	}
}

func TestChatCompletionsToolResultSerialization(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{"id":"x","model":"gpt-test","choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{}}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()

	_, err := model.Invoke(t.Context(), []messages.Message{
		messages.Tool("toolcall-9", "result"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	msgs := gotBody["messages"].([]any)
	msg := msgs[0].(map[string]any)
	if msg["role"] != "tool" || msg["tool_call_id"] != "toolcall-9" {
		t.Fatalf("tool message = %#v", msg)
	}
}

func TestChatCompletionsUsageMetadataCacheTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-usage",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"ok"}}],
			"usage":{
				"input_tokens":10,"output_tokens":20,"total_tokens":30,
				"input_tokens_details":{"cached_tokens":4,"cache_write_tokens":6},
				"output_tokens_details":{"reasoning_tokens":5}
			}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()

	resp, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Invoke: %v", err)
	}
	um := resp.UsageMetadata
	if um.InputTokens != 10 || um.OutputTokens != 20 || um.TotalTokens != 30 {
		t.Fatalf("usage = %#v", um)
	}
	if um.InputTokenDetails == nil ||
		um.InputTokenDetails.CacheRead != 4 ||
		um.InputTokenDetails.CacheCreation != 6 {
		t.Fatalf("input token details = %#v", um.InputTokenDetails)
	}
	if um.OutputTokenDetails == nil || um.OutputTokenDetails.Reasoning != 5 {
		t.Fatalf("output token details = %#v", um.OutputTokenDetails)
	}
}

func TestDefaultStillResponsesAPI(t *testing.T) {
	var gotPath string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = w.Write([]byte(`{"id":"resp_1","model":"gpt-test","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{}}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if gotPath != "/responses" {
		t.Fatalf("path = %q, want /responses (default unchanged)", gotPath)
	}
}

func TestChatCompletionsToolsNestedFunctionShape(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-789",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"ok"}}],
			"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	tool, err := coretools.FromFunc("search", "search the web", func(ctx context.Context, args struct{ Q string }) (coretools.Result, error) {
		return coretools.Result{Content: args.Q}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	bound, err := model.BindTools([]coretools.Tool{tool})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	tools, ok := gotBody["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("tools = %v", gotBody["tools"])
	}
	entry, _ := tools[0].(map[string]any)
	fn, ok := entry["function"].(map[string]any)
	if !ok || fn["name"] != "search" {
		t.Fatalf("tools[0] must nest the descriptor under function (Chat Completions shape), got %v", entry)
	}
	if _, flat := entry["name"]; flat {
		t.Fatalf("flat Responses-style toolSpec leaked into Chat Completions: %v", entry)
	}
}

// TestChatCompletionsMaxCompletionTokensKey locks the wire key
// (base.py:3941-3942, 3956-3957): the Chat Completions payload spells the
// budget max_completion_tokens — o-series and gpt-5 models reject the legacy
// max_tokens spelling — and assistant tool calls replay as function_call
// items on the Responses path with tool results as function_call_output
// items (base.py:5189-5197, 5310-5324).
func TestChatCompletionsMaxCompletionTokensKey(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotBody)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithMaxTokens(16),
	).WithChatCompletions()
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); err != nil {
		t.Fatalf("Next: %v", err)
	}
	_ = stream.Close()
	if gotBody["max_completion_tokens"] != float64(16) {
		t.Fatalf("max_completion_tokens = %#v", gotBody["max_completion_tokens"])
	}
	if _, has := gotBody["max_tokens"]; has {
		t.Fatalf("legacy max_tokens must not be sent: %#v", gotBody["max_tokens"])
	}
}
