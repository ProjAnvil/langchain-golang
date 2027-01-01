package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/streamevents"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
	"github.com/projanvil/langchain-golang/core/tools"
)

func TestChatModelInvokeResponsesAPI(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/responses" {
			t.Fatalf("path: got %q", r.URL.Path)
		}
		if r.Method != http.MethodPost {
			t.Fatalf("method: got %q", r.Method)
		}
		if r.Header.Get("Authorization") != "Bearer test-key" {
			t.Fatalf("authorization header: got %q", r.Header.Get("Authorization"))
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"Hello from OpenAI"}]
			}],
			"usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithTemperature(0.1),
		modelconfig.WithMaxTokens(32),
	)

	response, err := model.Invoke(t.Context(), []messages.Message{
		messages.System("Be concise"),
		messages.Human("Say hello"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if got.Model != "gpt-test" {
		t.Fatalf("model: got %q", got.Model)
	}
	// Python parity: the system message rides as a typed message input item,
	// never as instructions (base.py:5321-5362).
	if len(got.Input) != 2 {
		t.Fatalf("input: %+v", got.Input)
	}
	if got.Input[0].Type != "message" || got.Input[0].Role != "system" || got.Input[0].Content != "Be concise" {
		t.Fatalf("system item: %+v", got.Input[0])
	}
	if got.Input[1].Role != "user" || got.Input[1].Content != "Say hello" || got.Input[1].Type != "message" {
		t.Fatalf("user item: %+v", got.Input[1])
	}
	if got.Temperature == nil || *got.Temperature != 0.1 {
		t.Fatalf("temperature: %v", got.Temperature)
	}
	if got.MaxOutputTokens == nil || *got.MaxOutputTokens != 32 {
		t.Fatalf("max output tokens: %v", got.MaxOutputTokens)
	}
	if response.Content != "Hello from OpenAI" {
		t.Fatalf("content: got %q", response.Content)
	}
	if response.UsageMetadata.TotalTokens != 5 {
		t.Fatalf("usage: %+v", response.UsageMetadata)
	}
	if response.ResponseMetadata["model"] != "gpt-test" {
		t.Fatalf("metadata: %+v", response.ResponseMetadata)
	}
}

func TestChatModelRequestMapping(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Test-Header") != "custom-value" {
			t.Fatalf("custom header: got %q", r.Header.Get("X-Test-Header"))
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithHeader("X-Test-Header", "custom-value"),
	)
	_, err := model.Invoke(t.Context(), []messages.Message{
		messages.System("first instruction"),
		messages.System("second instruction"),
		messages.Human("hello"),
		messages.AI("hi"),
		messages.Tool("call_123", "tool result"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	// Python parity: system messages ride as typed message input items in
	// arrival order (base.py:5321-5362); the assistant text becomes an
	// output_text part (5305-5318) and the tool result a function_call_output
	// item (5189-5197).
	if len(got.Input) != 5 {
		t.Fatalf("input length: got %d want 5: %+v", len(got.Input), got.Input)
	}
	if got.Input[0].Type != "message" || got.Input[0].Role != "system" || got.Input[0].Content != "first instruction" {
		t.Fatalf("system[0]: %+v", got.Input[0])
	}
	if got.Input[1].Type != "message" || got.Input[1].Role != "system" || got.Input[1].Content != "second instruction" {
		t.Fatalf("system[1]: %+v", got.Input[1])
	}
	if got.Input[2].Type != "message" || got.Input[2].Role != "user" || got.Input[2].Content != "hello" {
		t.Fatalf("user item: %+v", got.Input[2])
	}
	if got.Input[3].Type != "message" || got.Input[3].Role != "assistant" {
		t.Fatalf("assistant item: %+v", got.Input[3])
	}
	parts, _ := got.Input[3].Content.([]any)
	if len(parts) != 1 {
		t.Fatalf("assistant content parts: %+v", got.Input[3].Content)
	}
	part, _ := parts[0].(map[string]any)
	if part["type"] != "output_text" || part["text"] != "hi" {
		t.Fatalf("assistant part: %+v", parts[0])
	}
	if _, has := part["annotations"]; !has {
		t.Fatalf("assistant part must carry annotations: %+v", part)
	}
	if got.Input[4].Type != "function_call_output" || got.Input[4].CallID != "call_123" || got.Input[4].Output != "tool result" {
		t.Fatalf("tool item: %+v", got.Input[4])
	}
}

func TestChatModelParsesMultipleResponseOutputs(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"resp_multi",
			"model":"gpt-test",
			"output":[
				{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello "}]},
				{"type":"message","role":"user","content":[{"type":"output_text","text":"ignored"}]},
				{"type":"message","role":"assistant","content":[{"type":"output_text","text":"there"}]},
				{"type":"function_call","call_id":"call_123","name":"lookup","arguments":"{\"query\":\"weather\"}"}
			],
			"usage":{"input_tokens":4,"output_tokens":5,"total_tokens":9}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	response, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if response.ID != "resp_multi" {
		t.Fatalf("id: got %q", response.ID)
	}
	if response.Content != "Hello there" {
		t.Fatalf("content: got %q", response.Content)
	}
	if len(response.ToolCalls) != 1 {
		t.Fatalf("tool calls: %+v", response.ToolCalls)
	}
	if response.ToolCalls[0].Args["query"] != "weather" {
		t.Fatalf("tool call args: %+v", response.ToolCalls[0].Args)
	}
	if response.UsageMetadata.InputTokens != 4 ||
		response.UsageMetadata.OutputTokens != 5 ||
		response.UsageMetadata.TotalTokens != 9 {
		t.Fatalf("usage: %+v", response.UsageMetadata)
	}
}

func TestChatModelBindTools(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[],
			"usage":{}
		}`))
	}))
	defer server.Close()

	adder, err := tools.NewFunc(
		"adder",
		"adds integers",
		schema.Object(map[string]schema.Schema{
			"a": schema.Integer("left side"),
			"b": schema.Integer("right side"),
		}, "a", "b"),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{Content: "3"}, nil
		},
	)
	if err != nil {
		t.Fatalf("new tool: %v", err)
	}

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	bound, err := model.BindTools([]tools.Tool{adder})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	_, err = bound.Invoke(t.Context(), []messages.Message{
		messages.Human("use a tool"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if len(got.Tools) != 1 {
		t.Fatalf("tools: got %d want 1", len(got.Tools))
	}
	if got.Tools[0].Type != "function" || got.Tools[0].Name != "adder" {
		t.Fatalf("tool spec: %+v", got.Tools[0])
	}
}

func TestChatModelCallbacks(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"ok"}]
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	_, err := model.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events: got %d want 2", len(events))
	}
	if events[0].Kind != callbacks.EventChatModelStart {
		t.Fatalf("start event: %+v", events[0])
	}
	if events[1].Kind != callbacks.EventChatModelEnd {
		t.Fatalf("end event: %+v", events[1])
	}
}

func TestChatModelParsesToolCalls(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"function_call",
				"call_id":"call_123",
				"name":"adder",
				"arguments":"{\"a\":2,\"b\":3}"
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	response, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("add two numbers"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if len(response.ToolCalls) != 1 {
		t.Fatalf("tool calls: got %d want 1", len(response.ToolCalls))
	}
	toolCall := response.ToolCalls[0]
	if toolCall.ID != "call_123" || toolCall.Name != "adder" {
		t.Fatalf("tool call identity: %+v", toolCall)
	}
	if toolCall.Args["a"].(float64) != 2 || toolCall.Args["b"].(float64) != 3 {
		t.Fatalf("tool call args: %+v", toolCall.Args)
	}
}

func TestChatModelInvalidToolCallArguments(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"function_call",
				"call_id":"call_123",
				"name":"adder",
				"arguments":"{bad json}"
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	response, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("add two numbers"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if len(response.ToolCalls) != 0 {
		t.Fatalf("tool calls: got %d want 0", len(response.ToolCalls))
	}
	if len(response.InvalidToolCalls) != 1 {
		t.Fatalf("invalid tool calls: got %d want 1", len(response.InvalidToolCalls))
	}
}

func TestChatModelStructuredOutputRequest(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"{\"name\":\"Ada\"}"}]
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithStructuredOutput(
		"person",
		schema.Object(map[string]schema.Schema{
			"name": schema.String("person name"),
		}, "name"),
		true,
	)

	response, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("extract person"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if got.Text == nil {
		t.Fatal("expected text config")
	}
	if got.Text.Format.Type != "json_schema" {
		t.Fatalf("format type: got %q", got.Text.Format.Type)
	}
	if got.Text.Format.Name != "person" {
		t.Fatalf("format name: got %q", got.Text.Format.Name)
	}
	if got.Text.Format.Strict == nil || !*got.Text.Format.Strict {
		t.Fatal("expected strict schema")
	}
	if got.Text.Format.Schema["type"] != "object" {
		t.Fatalf("schema: %+v", got.Text.Format.Schema)
	}
	if response.Content != `{"name":"Ada"}` {
		t.Fatalf("content: got %q", response.Content)
	}
}

func TestChatModelTypedStructuredOutput(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_123",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"{\"name\":\"Ada\",\"age\":37}"}]
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	runnable, err := structuredoutput.BindJSON[ChatModel, openAIPerson](
		model,
		"person",
		schema.Object(map[string]schema.Schema{
			"name": schema.String("person name"),
			"age":  schema.Integer("person age"),
		}, "name", "age"),
		true,
	)
	if err != nil {
		t.Fatalf("bind json: %v", err)
	}

	response, err := runnable.Invoke(t.Context(), []messages.Message{
		messages.Human("extract person"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if got.Text == nil {
		t.Fatal("expected text config")
	}
	if got.Text.Format.Type != "json_schema" ||
		got.Text.Format.Name != "person" ||
		got.Text.Format.Strict == nil || !*got.Text.Format.Strict {
		t.Fatalf("format: %+v", got.Text.Format)
	}
	if response.Name != "Ada" || response.Age != 37 {
		t.Fatalf("typed response: %+v", response)
	}
}

type openAIPerson struct {
	Name string `json:"name"`
	Age  int    `json:"age"`
}

func TestChatModelStreamTextDeltas(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.delta","delta":"hel"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.delta","delta":"lo"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	var content string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		content += chunk.Content
	}

	if !got.Stream {
		t.Fatal("expected stream request")
	}
	if content != "hello" {
		t.Fatalf("content: got %q", content)
	}
	// Python parity adds the unconditional completed terminal chunk
	// (base.py:5865-5889), so 5 events.
	events := filterEvents(recorder.Events(), callbacks.EventChatModelStart, callbacks.EventChatModelStream, callbacks.EventChatModelEnd)
	if len(events) != 5 {
		t.Fatalf("events: got %d want 5", len(events))
	}
	if events[0].Kind != callbacks.EventChatModelStart ||
		events[1].Kind != callbacks.EventChatModelStream ||
		events[2].Kind != callbacks.EventChatModelStream ||
		events[3].Kind != callbacks.EventChatModelStream ||
		events[4].Kind != callbacks.EventChatModelEnd {
		t.Fatalf("events: %+v", events)
	}
}

func TestChatModelStreamEventNameFallbackAndCompletedOutput(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"delta":"hi"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"response":{"id":"resp_done","model":"gpt-test","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil {
		t.Fatalf("next delta: %v", err)
	}
	if !ok || chunk.Content != "hi" {
		t.Fatalf("delta chunk: ok=%v chunk=%+v", ok, chunk)
	}
	// response.completed carries usage, so a final usage-only chunk must be
	// yielded (Python's _stream_responses tail chunk) before the stream ends.
	usageChunk, ok, err := stream.Next(t.Context())
	if err != nil {
		t.Fatalf("next completed: %v", err)
	}
	if !ok || usageChunk.Content != "" || usageChunk.UsageMetadata.TotalTokens != 2 {
		t.Fatalf("usage chunk: ok=%v chunk=%+v", ok, usageChunk)
	}
	if _, ok, err := stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected stream end after usage chunk, ok=%v err=%v", ok, err)
	}

	events := filterEvents(recorder.Events(), callbacks.EventChatModelStart, callbacks.EventChatModelStream, callbacks.EventChatModelEnd)
	if len(events) != 4 {
		t.Fatalf("events: got %d want 4", len(events))
	}
	end := events[3]
	if end.Kind != callbacks.EventChatModelEnd {
		t.Fatalf("end event: %+v", end)
	}
	output, ok := end.Output.(messages.Message)
	if !ok {
		t.Fatalf("end output type: got %T", end.Output)
	}
	if output.Content != "hi" ||
		output.ID != "resp_done" ||
		output.UsageMetadata.TotalTokens != 2 {
		t.Fatalf("end output: %+v", output)
	}
}

func TestChatModelStreamProtocolEvents(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.delta","output_index":0,"delta":"hel"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.delta","output_index":0,"delta":"lo"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_text.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_text.done","output_index":0}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}

	events := filterEvents(recorder.Events(), callbacks.EventChatModelProtocol)
	if len(events) != 6 {
		t.Fatalf("protocol events: got %d want 6: %+v", len(events), events)
	}
	want := []streamevents.EventName{
		streamevents.EventMessageStart,
		streamevents.EventContentBlockStart,
		streamevents.EventContentBlockDelta,
		streamevents.EventContentBlockDelta,
		streamevents.EventContentBlockFinish,
		streamevents.EventMessageFinish,
	}
	for i := range want {
		got, ok := events[i].Chunk.(streamevents.Event)
		if !ok {
			t.Fatalf("event[%d] chunk type: %T", i, events[i].Chunk)
		}
		if got.Event != want[i] {
			t.Fatalf("event[%d]: got %q want %q", i, got.Event, want[i])
		}
	}
	finish := events[4].Chunk.(streamevents.Event)
	if messages.BlockToMap(finish.Content)["text"] != "hello" {
		t.Fatalf("finish content: %+v", finish.Content)
	}
}

func TestChatModelStreamFunctionCallDeltas(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_123","type":"function_call","call_id":"call_123","name":"adder","arguments":""}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.function_call_arguments.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_123","delta":"{\"a\":2,"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.function_call_arguments.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_123","delta":"\"b\":3}"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.function_call_arguments.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_123","name":"adder","arguments":"{\"a\":2,\"b\":3}"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":0,"item":{"id":"fc_123","type":"function_call","call_id":"call_123","name":"adder","arguments":"{\"a\":2,\"b\":3}"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{
		messages.Human("add two numbers"),
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}

	// Python parity (issue #1): the stream is slice-only — the added slice
	// (id/name), two args deltas, and nothing from the done events (both
	// tails are empty because the deltas already streamed the full args).
	// Assembly is the consumer's merge job.
	if len(chunks) != 4 {
		t.Fatalf("chunks: got %d want 4 (start slice + 2 deltas + terminal): %+v", len(chunks), chunks)
	}
	if len(chunks[0].ContentBlocks) != 1 {
		t.Fatalf("added chunk blocks: %+v", chunks[0].ContentBlocks)
	}
	c0 := messages.BlockToMap(chunks[0].ContentBlocks[0])
	if c0["type"] != "tool_call_chunk" || c0["name"] != "adder" || c0["id"] != "call_123" {
		t.Fatalf("added chunk block: %+v", chunks[0].ContentBlocks[0])
	}
	if messages.BlockToMap(chunks[1].ContentBlocks[0])["args"] != `{"a":2,` ||
		messages.BlockToMap(chunks[2].ContentBlocks[0])["args"] != `"b":3}` {
		t.Fatalf("argument chunks: %+v %+v", chunks[1], chunks[2])
	}
	for i, chunk := range chunks {
		if len(chunk.ToolCalls) != 0 {
			t.Fatalf("chunk[%d] must not carry assembled tool calls: %+v", i, chunk.ToolCalls)
		}
	}
}

func TestChatModelStreamInvalidFunctionCallArguments(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","call_id":"call_bad","name":"adder","arguments":""}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.function_call_arguments.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{bad json}"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_bad","name":"adder","arguments":"{bad json}"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(t.Context(), []messages.Message{
		messages.Human("add two numbers"),
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	// Python parity (issue #1): the unparseable args forward as a raw slice;
	// flagging them as an invalid tool call is the consumer's parse job
	// (Python's parse_partial_json in init_tool_calls), never a re-assembly
	// on the done event.
	var chunks []messages.Message
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) != 3 {
		t.Fatalf("chunks: got %d want 3 (start slice + args slice + terminal): %+v", len(chunks), chunks)
	}
	if args := messages.BlockToMap(chunks[1].ContentBlocks[0]); args["args"] != "{bad json}" {
		t.Fatalf("args slice = %#v", args)
	}
	for i, chunk := range chunks {
		if len(chunk.ToolCalls) != 0 || len(chunk.InvalidToolCalls) != 0 {
			t.Fatalf("chunk[%d] must not carry assembled calls: %+v %+v", i, chunk.ToolCalls, chunk.InvalidToolCalls)
		}
	}
}

func TestChatModelStreamAdditionalResponsesItemsProtocolEvents(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":0,"item":{"id":"ws_123","type":"web_search_call","status":"in_progress"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":0,"item":{"id":"ws_123","type":"web_search_call","status":"completed"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":1,"item":{"id":"fs_123","type":"file_search_call","queries":["python code"]}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":1,"item":{"id":"fs_123","type":"file_search_call","queries":["python code"],"results":[{"filename":"example.py"}]}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":2,"item":{"id":"ci_123","type":"code_interpreter_call","code":"print(1)"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":2,"item":{"id":"ci_123","type":"code_interpreter_call","code":"print(1)","outputs":[{"type":"logs","logs":"1"}]}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":3,"item":{"id":"ct_123","type":"custom_tool_call","call_id":"call_custom","name":"grammar","input":"abc"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":3,"item":{"id":"ct_123","type":"custom_tool_call","call_id":"call_custom","name":"grammar","input":"abc"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("use tools")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}

	var finishes []streamevents.Event
	for _, event := range filterEvents(recorder.Events(), callbacks.EventChatModelProtocol) {
		chunk, ok := event.Chunk.(streamevents.Event)
		if !ok || chunk.Event != streamevents.EventContentBlockFinish {
			continue
		}
		finishes = append(finishes, chunk)
	}
	if len(finishes) != 4 {
		t.Fatalf("finish protocol events: got %d want 4: %+v", len(finishes), finishes)
	}
	wantTypes := []string{"web_search_call", "file_search_call", "code_interpreter_call", "custom_tool_call"}
	for i, want := range wantTypes {
		if got := messages.BlockToMap(finishes[i].Content)["type"]; got != want {
			t.Fatalf("finish[%d] type: got %v want %q (%+v)", i, got, want, finishes[i].Content)
		}
	}
	if messages.BlockToMap(finishes[1].Content)["queries"] == nil || messages.BlockToMap(finishes[2].Content)["outputs"] == nil || messages.BlockToMap(finishes[3].Content)["input"] != "abc" {
		t.Fatalf("finish payloads not preserved: %+v", finishes)
	}
}

func TestChatModelStreamReasoningFinishProtocolEvent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: response.output_item.added\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.added","output_index":0,"item":{"id":"rs_123","type":"reasoning","summary":[]}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.reasoning_summary_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"reasoning block"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.reasoning_summary_text.delta\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":" one"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.reasoning_summary_text.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.reasoning_summary_text.done","output_index":0,"summary_index":0,"text":"reasoning block one"}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.reasoning_summary_part.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.reasoning_summary_part.done","output_index":0,"summary_index":0,"part":{"type":"summary_text","text":"reasoning block one"}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.output_item.done\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.output_item.done","output_index":0,"item":{"id":"rs_123","type":"reasoning","summary":[{"type":"summary_text","text":"reasoning block one"}]}}`+"\n\n")
		_, _ = fmt.Fprint(w, "event: response.completed\n")
		_, _ = fmt.Fprint(w, `data: {"type":"response.completed","response":{"id":"resp_123","model":"gpt-test","output":[],"usage":{}}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("think")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	for {
		_, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}

	var finish streamevents.Event
	for _, event := range filterEvents(recorder.Events(), callbacks.EventChatModelProtocol) {
		chunk, ok := event.Chunk.(streamevents.Event)
		if ok && chunk.Event == streamevents.EventContentBlockFinish {
			finish = chunk
		}
	}
	if finish.Event != streamevents.EventContentBlockFinish {
		t.Fatal("missing reasoning finish event")
	}
	rc := messages.BlockToMap(finish.Content)
	if rc["type"] != "reasoning" || rc["reasoning"] != "reasoning block one" {
		t.Fatalf("finish content: %+v", finish.Content)
	}
}

func TestChatModelStreamErrorEvent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "event: error\n")
		_, _ = fmt.Fprint(w, `data: {"type":"error","error":{"message":"boom","code":"server_error"}}`+"\n\n")
	}))
	defer server.Close()

	recorder := callbacks.NewRecorder()
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)
	stream, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	_, _, err = stream.Next(t.Context())
	if err == nil {
		t.Fatal("expected stream error")
	}
	// A server_error code is the retryable in-band classification (#41952).
	streamServerErr, ok := err.(*StreamServerError)
	if !ok || !streamServerErr.IsModelRetryable() {
		t.Fatalf("error: got %#v", err)
	}
	if streamServerErr.Message != "boom" {
		t.Fatalf("message: got %q", streamServerErr.Message)
	}
	events := recorder.Events()
	if len(events) != 2 {
		t.Fatalf("events: got %d want 2", len(events))
	}
	if events[1].Kind != callbacks.EventChatModelError {
		t.Fatalf("error event: %+v", events[1])
	}
}

func filterEvents(events []callbacks.Event, kinds ...callbacks.EventKind) []callbacks.Event {
	want := map[callbacks.EventKind]bool{}
	for _, kind := range kinds {
		want[kind] = true
	}
	var out []callbacks.Event
	for _, event := range events {
		if want[event.Kind] {
			out = append(out, event)
		}
	}
	return out
}

// TestChatModelInvokeStructured drives the language.StructuredCaller native
// path: InvokeStructured must configure the model for json_schema
// response_format (deriving the format name from the schema's "title") and
// delegate to Invoke. The response text is the model's JSON text, verbatim.
func TestChatModelInvokeStructured(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_struct",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"{\"answer\":\"yes\"}"}]
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithModel("gpt-test"),
	)

	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("yes/no answer"),
	}, "answer")
	sch["title"] = "answer_schema"

	response, err := model.InvokeStructured(t.Context(), []messages.Message{
		messages.Human("answer yes"),
	}, sch)
	if err != nil {
		t.Fatalf("invoke structured: %v", err)
	}

	if response.Content != `{"answer":"yes"}` {
		t.Fatalf("content: got %q want %q", response.Content, `{"answer":"yes"}`)
	}
	if got.Text == nil {
		t.Fatal("expected text config")
	}
	if got.Text.Format.Type != "json_schema" {
		t.Fatalf("format type: got %q want %q", got.Text.Format.Type, "json_schema")
	}
	if got.Text.Format.Name != "answer_schema" {
		t.Fatalf("format name (must derive from schema \"title\"): got %q want %q",
			got.Text.Format.Name, "answer_schema")
	}
	if got.Text.Format.Strict == nil || *got.Text.Format.Strict {
		t.Fatal("expected explicit strict=false (Python with_structured_output default strict=None → False, base.py:4604-4611)")
	}
	// Compare the schema as JSON because the request round-trips through JSON
	// (so []string required-keys decode back as []any, breaking reflect.DeepEqual).
	gotSchemaJSON, err := json.Marshal(got.Text.Format.Schema)
	if err != nil {
		t.Fatalf("marshal got schema: %v", err)
	}
	wantSchemaJSON, err := json.Marshal(sch)
	if err != nil {
		t.Fatalf("marshal want schema: %v", err)
	}
	if string(gotSchemaJSON) != string(wantSchemaJSON) {
		t.Fatalf("format schema deep-equal:\n got: %s\nwant: %s",
			gotSchemaJSON, wantSchemaJSON)
	}
}

// TestChatModelInvokeStructuredDefaultName covers the fallback branch: when
// the schema has no (or empty) "title", InvokeStructured must default the
// response_format name to "response_format".
func TestChatModelInvokeStructuredDefaultName(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"id":"resp_struct",
			"model":"gpt-test",
			"output":[{
				"type":"message",
				"role":"assistant",
				"content":[{"type":"output_text","text":"{}"}]
			}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	)

	// No "title" key: name must default to "response_format".
	sch := schema.Object(map[string]schema.Schema{
		"answer": schema.String("yes/no answer"),
	}, "answer")

	if _, err := model.InvokeStructured(t.Context(), []messages.Message{
		messages.Human("answer"),
	}, sch); err != nil {
		t.Fatalf("invoke structured: %v", err)
	}
	if got.Text == nil {
		t.Fatal("expected text config")
	}
	if got.Text.Format.Name != "response_format" {
		t.Fatalf("default name: got %q want %q",
			got.Text.Format.Name, "response_format")
	}
}

// TestUsageMetadataServiceTierPrefixing ports Python's tier logic
// (base.py:4729-4756, 4779-4802; test_base.py:1499+): a priority/flex
// service_tier renames the usage detail keys with the tier prefix and adds a
// tier remainder count; other tiers change nothing.
func TestUsageMetadataServiceTierPrefixing(t *testing.T) {
	cc := chatUsage{
		PromptTokens: 100, CompletionTokens: 40, TotalTokens: 140,
		PromptTokensDetails:     &chatPromptDetails{CachedTokens: 60, CacheWriteTokens: 10, AudioTokens: 5},
		CompletionTokensDetails: &chatCompletionDetails{ReasoningTokens: 20},
	}
	tiered := cc.toUsageMetadata("priority")
	in := tiered.InputTokenDetails
	if in == nil || in.CacheRead != 0 || in.Extras["priority_cache_read"] != 60 ||
		in.Extras["priority_cache_creation"] != 10 || in.Extras["priority"] != 40 || in.Audio != 5 {
		t.Fatalf("tiered input details: %+v", in)
	}
	out := tiered.OutputTokenDetails
	if out == nil || out.Reasoning != 0 || out.Extras["priority_reasoning"] != 20 || out.Extras["priority"] != 20 {
		t.Fatalf("tiered output details: %+v", out)
	}
	plain := cc.toUsageMetadata("default")
	if plain.InputTokenDetails.CacheRead != 60 || plain.InputTokenDetails.CacheCreation != 10 || plain.InputTokenDetails.Audio != 5 {
		t.Fatalf("untiered input details: %+v", plain.InputTokenDetails)
	}
	if plain.OutputTokenDetails.Reasoning != 20 || plain.OutputTokenDetails.Audio != 0 {
		t.Fatalf("untiered output details: %+v", plain.OutputTokenDetails)
	}

	// The Responses mapping reads no audio and keys cache/reasoning the same
	// way under a tier (base.py:4770-4813).
	resp := usagePayload{
		InputTokens: 100, OutputTokens: 40, TotalTokens: 140,
		InputTokensDetails:  &inputTokensDetails{CachedTokens: 60, CacheWriteTokens: 10, AudioTokens: 7},
		OutputTokensDetails: &outputTokensDetails{ReasoningTokens: 20},
	}
	rt := resp.toUsageMetadata("flex")
	if rt.InputTokenDetails.Audio != 0 {
		t.Fatalf("responses mapping must not read input audio: %+v", rt.InputTokenDetails)
	}
	if rt.InputTokenDetails.Extras["flex_cache_read"] != 60 || rt.InputTokenDetails.Extras["flex"] != 40 {
		t.Fatalf("responses tiered input details: %+v", rt.InputTokenDetails)
	}
	if rt.OutputTokenDetails.Extras["flex_reasoning"] != 20 || rt.OutputTokenDetails.Extras["flex"] != 20 {
		t.Fatalf("responses tiered output details: %+v", rt.OutputTokenDetails)
	}
}

// TestShouldStreamUsageDefaults locks the default resolution (base.py:1489-
// 1508, 1917-1934): the default base URL and Azure hosts opt in; a custom
// base URL, a custom HTTP client, or an explicit pin decides otherwise.
func TestShouldStreamUsageDefaults(t *testing.T) {
	withDefault := NewChatModel(modelconfig.WithModel("gpt-test")).WithChatCompletions()
	if !withDefault.shouldStreamUsage() {
		t.Fatal("default base URL must opt in")
	}
	azure := NewChatModel(
		modelconfig.WithBaseURL("https://x.openai.azure.com/v1"),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	if !azure.shouldStreamUsage() {
		t.Fatal("azure.com host must opt in")
	}
	customBase := NewChatModel(
		modelconfig.WithBaseURL("https://gateway.example/v1"),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	if customBase.shouldStreamUsage() {
		t.Fatal("custom base URL must not opt in by default")
	}
	customClient := NewChatModel(
		modelconfig.WithModel("gpt-test"),
		modelconfig.WithHTTPClient(&http.Client{}),
	).WithChatCompletions()
	if customClient.shouldStreamUsage() {
		t.Fatal("custom HTTP client must not opt in by default")
	}
	pinned := customBase.WithStreamUsage(true)
	if !pinned.shouldStreamUsage() {
		t.Fatal("explicit pin must win")
	}
}

// TestChatUsageToUsageMetadataFallbackSpellings covers the Responses-style
// fallback spellings of the Chat Completions usage object (input_tokens/
// output_tokens) through the CC mapping, including audio on both sides
// (base.py:4720-4767).
func TestChatUsageToUsageMetadataFallbackSpellings(t *testing.T) {
	u := chatUsage{
		InputTokens:         9,
		OutputTokens:        4,
		InputTokensDetails:  &inputTokensDetails{CachedTokens: 2, AudioTokens: 3},
		OutputTokensDetails: &outputTokensDetails{ReasoningTokens: 1, AudioTokens: 6},
	}
	md := u.toUsageMetadata("")
	if md.InputTokens != 9 || md.OutputTokens != 4 || md.TotalTokens != 13 {
		t.Fatalf("counts: %+v", md)
	}
	if md.InputTokenDetails == nil || md.InputTokenDetails.CacheRead != 2 || md.InputTokenDetails.Audio != 3 {
		t.Fatalf("input details: %+v", md.InputTokenDetails)
	}
	if md.OutputTokenDetails == nil || md.OutputTokenDetails.Reasoning != 1 || md.OutputTokenDetails.Audio != 6 {
		t.Fatalf("output details: %+v", md.OutputTokenDetails)
	}
}

// TestResponsesToolCallReplayRoundTrip locks the multi-turn tool-conversation
// request shape (base.py:5189-5197, 5310-5324): an assistant message with
// tool calls replays as function_call items, and each tool result rides as a
// function_call_output item carrying the call_id — the shape the real
// Responses API requires to answer follow-up turns.
func TestResponsesToolCallReplayRoundTrip(t *testing.T) {
	var got requestPayload
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		_, _ = w.Write([]byte(`{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}`))
	}))
	defer server.Close()

	assistant := messages.AI("let me check")
	assistant.ToolCalls = []messages.ToolCall{
		{ID: "call_1", Name: "search", Args: map[string]any{"q": "x"}},
	}
	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	_, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("search"),
		assistant,
		messages.Tool("call_1", "found"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	var sawMessage, sawFunctionCall, sawOutput bool
	for _, item := range got.Input {
		switch item.Type {
		case "message":
			if item.Role == "assistant" {
				sawMessage = true
			}
		case "function_call":
			sawFunctionCall = true
			if item.CallID != "call_1" || item.Name != "search" || item.Arguments != `{"q":"x"}` {
				t.Fatalf("function_call item: %+v", item)
			}
		case "function_call_output":
			sawOutput = true
			if item.CallID != "call_1" || item.Output != "found" {
				t.Fatalf("function_call_output item: %+v", item)
			}
		}
	}
	if !sawMessage || !sawFunctionCall || !sawOutput {
		t.Fatalf("missing items: message=%v function_call=%v output=%v in %+v", sawMessage, sawFunctionCall, sawOutput, got.Input)
	}
	for _, item := range got.Input {
		if item.Role == "tool" {
			t.Fatalf("role:tool items are not valid Responses input: %+v", item)
		}
	}
}

// TestResponsesNonStreamKeepsReasoningAndBuiltinItems ports Python's content
// rule (base.py:5508-5524): reasoning items (encrypted_content, summary) and
// builtin-tool outputs ride on the message content whole instead of being
// dropped.
func TestResponsesNonStreamKeepsReasoningAndBuiltinItems(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"resp_r","model":"gpt-test",
			"output":[
				{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"thought"}],"encrypted_content":"enc"},
				{"type":"web_search_call","id":"ws_1","status":"completed"},
				{"type":"message","role":"assistant","content":[{"type":"output_text","text":"answer"}]}
			],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
	response, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	var sawReasoning, sawSearch bool
	for _, block := range response.ContentBlocks {
		m := messages.BlockToMap(block)
		if m["type"] == "reasoning" && m["encrypted_content"] == "enc" && m["id"] == "rs_1" {
			sawReasoning = true
		}
		if m["type"] == "web_search_call" && m["id"] == "ws_1" {
			sawSearch = true
		}
	}
	if !sawReasoning || !sawSearch {
		t.Fatalf("dropped items: reasoning=%v search=%v in %+v", sawReasoning, sawSearch, response.ContentBlocks)
	}
	if response.Content != "answer" {
		t.Fatalf("content = %q", response.Content)
	}
}

// TestChatCompletionsMetadataKeySet locks the CC llm_output key set
// (base.py:2231-2240 + generation_info logprobs at 2217-2218): model_name,
// token_usage, system_fingerprint, id, service_tier, logprobs — and no
// "model" key; the message id stays auto-derived with the response id only
// in metadata.
func TestChatCompletionsMetadataKeySet(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"id":"cc_9","model":"gpt-test","system_fingerprint":"fp_1","service_tier":"default",
			"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop","logprobs":{"content":[{"token":"hi"}]}}],
			"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	response, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	md := response.ResponseMetadata
	if md["model_name"] != "gpt-test" {
		t.Fatalf("model_name: %v", md["model_name"])
	}
	if _, has := md["model"]; has {
		t.Fatalf("CC metadata must not carry a model key: %v", md)
	}
	if md["id"] != "cc_9" || md["system_fingerprint"] != "fp_1" || md["service_tier"] != "default" {
		t.Fatalf("identity keys: %v", md)
	}
	if md["logprobs"] == nil {
		t.Fatalf("logprobs missing: %v", md)
	}
	tu, _ := md["token_usage"].(map[string]any)
	if tu == nil || tu["prompt_tokens"] != float64(1) {
		t.Fatalf("token_usage: %v", md["token_usage"])
	}
	if strings.HasPrefix(response.ID, "cc_") {
		t.Fatalf("CC message id must stay auto-derived, got %q", response.ID)
	}
}

// TestStoreControlsReplayState locks the Responses state controls
// (base.py:2119-2127, 5241-5267): WithPreviousResponseID truncates the input
// after the last resp_-id AI message and references it; WithStore(false)
// drops assistant item ids and non-encrypted reasoning while keeping
// encrypted reasoning and the explicit store:false flag.
func TestStoreControlsReplayState(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotBody)
		_, _ = w.Write([]byte(`{"id":"resp_9","model":"gpt-test","output":[],"usage":{}}`))
	}))
	defer server.Close()

	prior := messages.AI("earlier answer")
	prior.ID = "msg_1"
	prior.ResponseMetadata = map[string]any{"id": "resp_77"}
	prior.ContentBlocks = []messages.ContentBlock{
		messages.NonStandardContentBlock{Type: "reasoning", Value: map[string]any{"id": "rs_1", "summary": []any{}, "encrypted_content": "enc"}},
		messages.NonStandardContentBlock{Type: "reasoning", Value: map[string]any{"id": "rs_2", "summary": []any{}}},
		messages.NonStandardContentBlock{Type: "web_search_call", Value: map[string]any{"id": "ws_1"}},
	}
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithPreviousResponseID().WithStore(false)
	if _, err := model.Invoke(t.Context(), []messages.Message{
		messages.Human("first"),
		prior,
		messages.Human("second"),
	}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if gotBody["previous_response_id"] != "resp_77" {
		t.Fatalf("previous_response_id = %#v", gotBody["previous_response_id"])
	}
	if gotBody["store"] != false {
		t.Fatalf("store = %#v, want explicit false", gotBody["store"])
	}
	input, _ := gotBody["input"].([]any)
	// Only the truncation tail rides: the "second" human message.
	if len(input) != 1 {
		t.Fatalf("input = %#v, want only the post-reference tail", input)
	}
	item, _ := input[0].(map[string]any)
	if item["role"] != "user" {
		t.Fatalf("tail item = %#v", item)
	}
}

// TestStatelessReplayKeepsEncryptedReasoningOnly locks the store=false block
// rules (base.py:5254-5267): only reasoning blocks with encrypted_content
// replay; bare reasoning and builtin-tool references drop.
func TestStatelessReplayKeepsEncryptedReasoningOnly(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &gotBody)
		_, _ = w.Write([]byte(`{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}`))
	}))
	defer server.Close()

	prior := messages.AI("answer")
	prior.ID = "msg_1"
	prior.ContentBlocks = []messages.ContentBlock{
		messages.NonStandardContentBlock{Type: "reasoning", Value: map[string]any{"id": "rs_1", "summary": []any{}, "encrypted_content": "enc"}},
		messages.NonStandardContentBlock{Type: "reasoning", Value: map[string]any{"id": "rs_2", "summary": []any{}}},
		messages.NonStandardContentBlock{Type: "web_search_call", Value: map[string]any{"id": "ws_1"}},
	}
	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithStore(false)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("q"), prior}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	input, _ := gotBody["input"].([]any)
	var reasoningItems, searchItems, assistantIDs int
	for _, raw := range input {
		item, _ := raw.(map[string]any)
		switch item["type"] {
		case "reasoning":
			reasoningItems++
			if item["id"] != "rs_1" || item["encrypted_content"] != "enc" {
				t.Fatalf("reasoning item = %#v", item)
			}
		case "web_search_call":
			searchItems++
		}
		if item["role"] == "assistant" {
			if _, has := item["id"]; has {
				assistantIDs++
			}
		}
	}
	if reasoningItems != 1 || searchItems != 0 {
		t.Fatalf("reasoning=%d search=%d, want only encrypted reasoning", reasoningItems, searchItems)
	}
	if assistantIDs != 0 {
		t.Fatalf("store=false must not forward assistant item ids")
	}
}

// persistentReasoningItems is the item set from langchain PR #42490's tests:
// the four timing output items the persistent-reasoning beta emits before the
// assistant message.
var persistentReasoningItems = []map[string]any{
	{"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-08T14:00:00Z", "reason": "activated"},
	{"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-07T14:00:00Z"},
	{"type": "clock_call", "id": "cc_1", "call_id": "call_1"},
	{"type": "clock_call_output", "id": "cco_1", "call_id": "call_1", "output": "2026-12-07T14:20:00Z"},
}

func persistentReasoningResponseJSON() string {
	items := make([]string, 0, len(persistentReasoningItems)+1)
	for _, item := range persistentReasoningItems {
		encoded, err := json.Marshal(item)
		if err != nil {
			panic(err)
		}
		items = append(items, string(encoded))
	}
	items = append(items, `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Done.","annotations":[]}]}`)
	return `{"id":"resp_123","model":"gpt-6.3-astra","status":"completed","output":[` +
		strings.Join(items, ",") + `],"usage":{}}`
}

// TestPersistentReasoningItemsReplayedWithStoreFalse ports
// test_persistent_reasoning_items_replayed_with_store_false (langchain PR
// #42490): the timing items are KEPT as content blocks ahead of the assistant
// message and are sent back IN ORDER on the next request even with store=false
// — stateless continuation re-sends them so the API can keep timing the task
// without server state. (Go's block dump carries the running content index the
// same way the streaming path does; Python's non-stream dump omits it.)
func TestPersistentReasoningItemsReplayedWithStoreFalse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(persistentReasoningResponseJSON()))
	}))
	defer server.Close()

	model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-6.3-astra")).WithStore(false)
	ai, err := model.Invoke(t.Context(), []messages.Message{messages.Human("Plan the season.")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if len(ai.ToolCalls) != 0 {
		t.Fatalf("tool calls = %#v, want none", ai.ToolCalls)
	}
	// Go keeps the timing items as content blocks; the assistant text lands on
	// Content rather than a separate block.
	blocks := ai.ContentBlocks
	if len(blocks) != len(persistentReasoningItems) {
		t.Fatalf("content blocks = %d, want %d (timing items)", len(blocks), len(persistentReasoningItems))
	}
	if ai.Content != "Done." {
		t.Fatalf("content = %q, want %q", ai.Content, "Done.")
	}
	for i, want := range persistentReasoningItems {
		got := messages.BlockToMap(blocks[i])
		for k, v := range want {
			if got[k] != v {
				t.Fatalf("item %d field %q = %#v, want %#v (block %#v)", i, k, got[k], v, got)
			}
		}
	}

	// The follow-up request replays the items whole, in order, index-stripped,
	// ahead of the assistant message.
	replay := NewChatModel(modelconfig.WithModel("gpt-6.3-astra")).WithStore(false)
	payload, err := replay.buildRequest([]messages.Message{
		messages.Human("Plan the season."),
		ai,
		messages.Human("Add a bye week."),
	})
	if err != nil {
		t.Fatalf("buildRequest: %v", err)
	}
	// The four timing items must appear consecutively, in order, with their
	// payloads whole. (Positional note: Python's replay emits the items where
	// they sat in content — before the assistant text item, whose block the
	// loop reaches last; Go's assistant arm appends its text item first, an
	// existing shape this port pins elsewhere, so the items sit one slot
	// later.)
	firstItem := -1
	for i, item := range payload.Input {
		if item.Type == persistentReasoningItems[0]["type"] {
			firstItem = i
			break
		}
	}
	if firstItem < 0 {
		t.Fatalf("no reasoning_deadline item in input: %+v", payload.Input)
	}
	for i, want := range persistentReasoningItems {
		item := payload.Input[firstItem+i]
		if item.Type != want["type"] {
			t.Fatalf("input[%d] type = %q, want %q", firstItem+i, item.Type, want["type"])
		}
		if item.ID != want["id"] {
			t.Fatalf("input[%d] id = %q, want %q", firstItem+i, item.ID, want["id"])
		}
		for k, v := range want {
			if item.Raw[k] != v {
				t.Fatalf("input[%d] field %q = %#v, want %#v", firstItem+i, k, item.Raw[k], v)
			}
		}
		if _, hasIndex := item.Raw["index"]; hasIndex {
			t.Fatalf("input[%d] must drop the aggregation index: %#v", firstItem+i, item.Raw)
		}
	}
	var sawAssistant bool
	for _, item := range payload.Input {
		if item.Role == "assistant" {
			sawAssistant = true
		}
	}
	if !sawAssistant {
		t.Fatal("assistant message missing from the replayed input")
	}
}

// TestPersistentReasoningItemStreamed ports
// test_persistent_reasoning_item_streamed (langchain PR #42490): a streamed
// timing item is emitted as a content block rather than dropped, carrying the
// running content index.
func TestPersistentReasoningItemStreamed(t *testing.T) {
	for _, item := range persistentReasoningItems {
		encoded, err := json.Marshal(item)
		if err != nil {
			t.Fatalf("marshal item: %v", err)
		}
		body := strings.Join([]string{
			`data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`,
			fmt.Sprintf(`data: {"type":"response.output_item.done","output_index":0,"item":%s}`, encoded),
			`data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-test","output":[],"usage":{}}}`,
			"",
		}, "\n\n")
		server := sseServer(t, body)
		model := NewChatModel(modelconfig.WithBaseURL(server.URL), modelconfig.WithModel("gpt-test"))
		stream, serr := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if serr != nil {
			t.Fatalf("Stream: %v", serr)
		}
		var found map[string]any
		for {
			chunk, ok, nerr := stream.Next(t.Context())
			if nerr != nil {
				t.Fatalf("Next: %v", nerr)
			}
			if !ok {
				break
			}
			for _, block := range chunk.ContentBlocks {
				m := messages.BlockToMap(block)
				if m["type"] == item["type"] {
					found = m
				}
			}
		}
		stream.Close()
		if found == nil {
			t.Fatalf("item %v streamed as nothing", item)
		}
		for k, v := range item {
			if found[k] != v {
				t.Fatalf("item %v: field %q = %#v, want %#v", item, k, found[k], v)
			}
		}
		if found["index"] != 0 {
			t.Fatalf("item %v: index = %#v, want 0", item, found["index"])
		}
	}
}
