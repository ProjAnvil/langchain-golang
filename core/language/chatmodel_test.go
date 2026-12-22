package language

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/projanvil/langchain-golang/core/callbacks"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/streamevents"
	"github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/modelprofiles"
)

func TestFakeChatModelInvokeEchoesLastMessage(t *testing.T) {
	model := NewFakeChatModel()

	got, err := model.Invoke(t.Context(), []messages.Message{
		messages.System("be concise"),
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if got.Role != messages.RoleAI {
		t.Fatalf("role: got %q want %q", got.Role, messages.RoleAI)
	}
	if got.Content != "fake response: hello" {
		t.Fatalf("content: got %q", got.Content)
	}
	if got.UsageMetadata.TotalTokens == 0 {
		t.Fatal("expected usage metadata")
	}
}

func TestFakeChatModelBindTools(t *testing.T) {
	model := NewFakeChatModel(WithCapabilities(ChatModelCapabilities{
		ToolCalling: true,
		Streaming:   true,
	}))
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

	bound, err := model.BindTools([]tools.Tool{adder})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}

	fake, ok := bound.(*FakeChatModel)
	if !ok {
		t.Fatalf("bound model type: %T", bound)
	}
	if len(fake.BoundTools()) != 1 {
		t.Fatalf("bound tools: got %d want 1", len(fake.BoundTools()))
	}
}

func TestFakeChatModelBindToolsUnsupported(t *testing.T) {
	model := NewFakeChatModel()
	_, err := model.BindTools([]tools.Tool{
		mustNoopTool(t),
	})
	if err == nil {
		t.Fatal("expected unsupported tool calling error")
	}
}

func TestFakeChatModelInvokeCallbacks(t *testing.T) {
	recorder := callbacks.NewRecorder()
	model := NewFakeChatModel()

	_, err := model.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithName("fake-chat"),
		runnables.WithRunID("run-1"),
		runnables.WithTags("unit"),
		runnables.WithMetadata("provider", "fake"),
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
		t.Fatalf("start kind: got %q", events[0].Kind)
	}
	if events[1].Kind != callbacks.EventChatModelEnd {
		t.Fatalf("end kind: got %q", events[1].Kind)
	}
	if events[0].Name != "fake-chat" || events[0].RunID != "run-1" {
		t.Fatalf("event identity: %+v", events[0])
	}
	if events[0].Metadata["provider"] != "fake" {
		t.Fatalf("metadata: %+v", events[0].Metadata)
	}
}

func TestFakeChatModelStreamCallbacks(t *testing.T) {
	recorder := callbacks.NewRecorder()
	model := NewFakeChatModel(
		WithStreamChunks(
			messages.AI("hel"),
			messages.AI("lo"),
		),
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

	events := recorder.Events()
	if len(events) != 4 {
		t.Fatalf("events: got %d want 4", len(events))
	}
	want := []callbacks.EventKind{
		callbacks.EventChatModelStart,
		callbacks.EventChatModelStream,
		callbacks.EventChatModelStream,
		callbacks.EventChatModelEnd,
	}
	for i := range want {
		if events[i].Kind != want[i] {
			t.Fatalf("event[%d]: got %q want %q", i, events[i].Kind, want[i])
		}
	}
}

func TestFakeChatModelRateLimiter(t *testing.T) {
	limiter := &recordingLimiter{}
	model := NewFakeChatModel(WithRateLimiter(limiter))
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hello")}); err != nil {
		t.Fatal(err)
	}
	if limiter.calls != 1 || !limiter.blocking {
		t.Fatalf("limiter calls=%d blocking=%v", limiter.calls, limiter.blocking)
	}

	streamModel := NewFakeChatModel(
		WithRateLimiter(limiter),
		WithStreamChunks(messages.AI("chunk")),
	)
	stream, err := streamModel.Stream(t.Context(), []messages.Message{messages.Human("hello")})
	if err != nil {
		t.Fatal(err)
	}
	_ = stream.Close()
	if limiter.calls != 2 {
		t.Fatalf("limiter calls after stream=%d, want 2", limiter.calls)
	}
}

func TestFakeChatModelRateLimiterErrorPreventsStartEvent(t *testing.T) {
	recorder := callbacks.NewRecorder()
	wantErr := errors.New("rate limited")
	model := NewFakeChatModel(WithRateLimiter(&recordingLimiter{err: wantErr}))
	_, err := model.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}
	if len(recorder.Events()) != 0 {
		t.Fatalf("unexpected events: %#v", recorder.Events())
	}
}

func TestChatModelCapabilitiesModelProfile(t *testing.T) {
	profile := (ChatModelCapabilities{
		ToolCalling:      true,
		ToolChoice:       true,
		StructuredOutput: true,
		ImageInputs:      true,
		ImageURLs:        true,
		Streaming:        true,
	}).ModelProfile()
	if profile["tool_calling"] != true ||
		profile["tool_choice"] != true ||
		profile["structured_output"] != true ||
		profile["image_inputs"] != true ||
		profile["image_url_inputs"] != true ||
		profile["tool_call_streaming"] != true {
		t.Fatalf("profile: %#v", profile)
	}
}

func TestFakeChatModelExplicitModelProfile(t *testing.T) {
	model := NewFakeChatModel(WithModelProfile(map[string]any{
		"name":             "Fake",
		"max_input_tokens": 128,
	}))
	profile := model.ModelProfile()
	if profile["name"] != "Fake" || profile["max_input_tokens"] != 128 {
		t.Fatalf("profile: %#v", profile)
	}
	profile["name"] = "Changed"
	if model.ModelProfile()["name"] != "Fake" {
		t.Fatal("profile was not copied")
	}
}

func TestStreamEventsFallbackTextProjection(t *testing.T) {
	model := NewFakeChatModel(
		WithStreamChunks(
			messages.AI("hel"),
			messages.AI("lo"),
		),
	)

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	if got := stream.Text(); got != "hello" {
		t.Fatalf("text: got %q", got)
	}
	if got := stream.TextDeltas(); len(got) != 2 || got[0] != "hel" || got[1] != "lo" {
		t.Fatalf("text deltas: %+v", got)
	}
	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if output.Content != "hello" {
		t.Fatalf("output content: %+v", output)
	}
	if events := stream.Events(); len(events) != 6 {
		t.Fatalf("protocol events: got %d want 6: %+v", len(events), events)
	}
}

func TestStreamEventsPreservesUserCallbacks(t *testing.T) {
	recorder := callbacks.NewRecorder()
	model := NewFakeChatModel(
		WithStreamChunks(messages.AI("ok")),
	)

	_, err := StreamEvents(
		t.Context(),
		model,
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(recorder)),
	)
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	events := recorder.Events()
	if len(events) != 3 {
		t.Fatalf("events: got %d want 3: %+v", len(events), events)
	}
	if events[0].Kind != callbacks.EventChatModelStart ||
		events[1].Kind != callbacks.EventChatModelStream ||
		events[2].Kind != callbacks.EventChatModelEnd {
		t.Fatalf("events: %+v", events)
	}
}

// TestStreamEventsBridgeToolCallDeltaSequence locks the bridge's #41257 wire
// shape: tool_call_chunk message-chunk blocks become a content-block-start
// skeleton on first observation of the call's index, then tool-call-delta
// events carrying ONLY the args slices, with per-key stable wire indices even
// when calls interleave.
func TestStreamEventsBridgeToolCallDeltaSequence(t *testing.T) {
	chunks := []messages.Message{
		{Role: messages.RoleAI, ContentBlocks: []messages.ContentBlock{
			messages.ToolCallChunkBlock{ID: "c1", Name: "search", Args: `{"q":`, Index: 0},
		}},
		{Role: messages.RoleAI, ContentBlocks: []messages.ContentBlock{
			messages.ToolCallChunkBlock{Args: `"x"}`, Index: 0},
			messages.ToolCallChunkBlock{ID: "c2", Name: "write", Args: `{"p":1}`, Index: 1},
		}},
	}
	model := NewFakeChatModel(WithStreamChunks(chunks...))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("search"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	events := stream.Events()
	type step struct {
		event streamevents.EventName
		index int
	}
	want := []step{
		{streamevents.EventMessageStart, 0},
		{streamevents.EventContentBlockStart, 0},
		{streamevents.EventContentBlockDelta, 0},
		{streamevents.EventContentBlockDelta, 0},
		{streamevents.EventContentBlockStart, 1},
		{streamevents.EventContentBlockDelta, 1},
		{streamevents.EventMessageFinish, 0},
	}
	if len(events) != len(want) {
		t.Fatalf("events: got %d want %d: %+v", len(events), len(want), events)
	}
	for i, w := range want {
		if events[i].Event != w.event || events[i].Index != w.index {
			t.Fatalf("event[%d]: got %s/%d want %s/%d", i, events[i].Event, events[i].Index, w.event, w.index)
		}
	}

	start := messages.BlockToMap(events[1].Content)
	if start["type"] != "tool_call_chunk" || start["id"] != "c1" || start["name"] != "search" {
		t.Fatalf("start skeleton: %#v", start)
	}
	// The skeleton must not carry an args payload (BlockToMap drops empty
	// args; either way the first slice's args arrive only on its delta).
	if args, ok := start["args"].(string); ok && args != "" {
		t.Fatalf("start skeleton must not carry args: %#v", start)
	}
	wantArgs := []string{`{"q":`, `"x"}`}
	for i, args := range wantArgs {
		delta := messages.BlockToMap(events[2+i].Delta)
		if delta["type"] != streamevents.ToolCallDeltaType || delta["args"] != args {
			t.Fatalf("delta[%d]: %#v", i, delta)
		}
		if _, ok := delta["id"]; ok {
			t.Fatalf("delta[%d] must not carry id: %#v", i, delta)
		}
	}
	secondStart := messages.BlockToMap(events[4].Content)
	if secondStart["id"] != "c2" || secondStart["name"] != "write" {
		t.Fatalf("second start skeleton: %#v", secondStart)
	}
	if args, ok := secondStart["args"].(string); ok && args != "" {
		t.Fatalf("second start skeleton must not carry args: %#v", secondStart)
	}
	if delta := messages.BlockToMap(events[5].Delta); delta["args"] != `{"p":1}` {
		t.Fatalf("second call delta: %#v", delta)
	}

	// Both interleaved calls assemble from their own slices.
	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if len(output.ToolCalls) != 2 {
		t.Fatalf("tool calls: %+v", output.ToolCalls)
	}
	if output.ToolCalls[0].ID != "c1" || output.ToolCalls[0].Name != "search" ||
		output.ToolCalls[0].Args["q"] != "x" {
		t.Fatalf("call[0]: %+v", output.ToolCalls[0])
	}
	if output.ToolCalls[1].ID != "c2" || output.ToolCalls[1].Name != "write" ||
		output.ToolCalls[1].Args["p"] != float64(1) {
		t.Fatalf("call[1]: %+v", output.ToolCalls[1])
	}
}

// TestStreamEventsBridgeToolCallChunkStableIndicesWithoutSourceIndex covers
// producers that emit tool_call_chunk blocks without a source index: slices
// of the same call must keep one stable wire index (per-key map, not a
// len(events) fallback that drifts on every event).
func TestStreamEventsBridgeToolCallChunkStableIndicesWithoutSourceIndex(t *testing.T) {
	chunks := []messages.Message{
		{Role: messages.RoleAI, ContentBlocks: []messages.ContentBlock{
			messages.ToolCallChunkBlock{ID: "c1", Name: "search", Args: `{"q":`},
		}},
		{Role: messages.RoleAI, ContentBlocks: []messages.ContentBlock{
			messages.ToolCallChunkBlock{Args: `"x"}`},
		}},
	}
	model := NewFakeChatModel(WithStreamChunks(chunks...))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("search"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	events := stream.Events()
	if len(events) != 5 {
		t.Fatalf("events: got %d want 5: %+v", len(events), events)
	}
	for i, event := range events {
		if event.Event == streamevents.EventContentBlockStart ||
			event.Event == streamevents.EventContentBlockDelta {
			if event.Index != 1 {
				t.Fatalf("event[%d] (%s): index = %d, want stable 1", i, event.Event, event.Index)
			}
		}
	}
	if delta := messages.BlockToMap(events[3].Delta); delta["args"] != `"x"}` {
		t.Fatalf("second slice delta: %#v", delta)
	}

	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if len(output.ToolCalls) != 1 || output.ToolCalls[0].Args["q"] != "x" ||
		output.ToolCalls[0].Name != "search" {
		t.Fatalf("assembled call: %+v", output.ToolCalls)
	}
}

// TestStreamEventsBridgeSyntheticIndicesAvoidSourceIndices locks the
// allocation rule for blocks without a source index: their synthetic wire
// index must not collide with an index another block claimed (directly or
// via its source index), or ordered-block assembly would clobber content.
func TestStreamEventsBridgeSyntheticIndicesAvoidSourceIndices(t *testing.T) {
	chunk := messages.AI("")
	chunk.ContentBlocks = []messages.ContentBlock{
		messages.ReasoningBlock{Reasoning: "step", Index: 1},
		messages.ReasoningBlock{Reasoning: "two", Index: 2},
		messages.ToolCallChunkBlock{ID: "c1", Name: "search", Args: `{"q":"x"}`},
	}
	model := NewFakeChatModel(WithStreamChunks(chunk))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("search"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	seen := map[int]streamevents.EventName{}
	for _, event := range stream.Events() {
		switch event.Event {
		case streamevents.EventContentBlockStart, streamevents.EventContentBlockFinish:
			if prior, clash := seen[event.Index]; clash {
				t.Fatalf("index %d claimed twice (%s then %s)", event.Index, prior, event.Event)
			}
			seen[event.Index] = event.Event
		}
	}
	if len(seen) != 3 {
		t.Fatalf("expected 3 distinct block indices, got %d: %v", len(seen), seen)
	}

	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if len(output.ContentBlocks) != 3 {
		t.Fatalf("output blocks: %+v", output.ContentBlocks)
	}
}

func TestStreamEventsFallbackMalformedToolCallChunk(t *testing.T) {
	chunk := messages.AI("")
	chunk.ContentBlocks = []messages.ContentBlock{messages.ParseContentBlock(map[string]any{
		"type":  "tool_call_chunk",
		"id":    "call_1",
		"name":  "search",
		"args":  `{"q": `,
		"index": 0,
	})}
	model := NewFakeChatModel(WithStreamChunks(chunk))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("search"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if len(output.ToolCalls) != 0 || len(output.InvalidToolCalls) != 1 {
		t.Fatalf("tool calls: valid=%+v invalid=%+v", output.ToolCalls, output.InvalidToolCalls)
	}
	if output.InvalidToolCalls[0].Name != "search" {
		t.Fatalf("invalid tool call: %+v", output.InvalidToolCalls[0])
	}
}

func TestStreamEventsUsesNativeProtocolEvents(t *testing.T) {
	model := protocolFakeChatModel{}

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	if got := stream.Text(); got != "native" {
		t.Fatalf("text: got %q", got)
	}
	events := stream.Events()
	if len(events) != 5 {
		t.Fatalf("events: got %d want 5: %+v", len(events), events)
	}
	if events[0].Event != streamevents.EventMessageStart ||
		events[4].Event != streamevents.EventMessageFinish {
		t.Fatalf("protocol events: %+v", events)
	}
}

type protocolFakeChatModel struct{}

func (m protocolFakeChatModel) Invoke(context.Context, []messages.Message, ...runnables.Option) (messages.Message, error) {
	return messages.AI("native"), nil
}

func (m protocolFakeChatModel) Batch(context.Context, [][]messages.Message, ...runnables.Option) ([]messages.Message, error) {
	return []messages.Message{messages.AI("native")}, nil
}

func (m protocolFakeChatModel) Stream(
	ctx context.Context,
	input []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	if err := emitChatEvent(ctx, cfg, callbacks.EventChatModelStart, input, nil, nil); err != nil {
		return nil, err
	}
	events := []streamevents.Event{
		{Event: streamevents.EventMessageStart},
		{
			Event: streamevents.EventContentBlockStart,
			Index: 0,
			Content: messages.ParseContentBlock(map[string]any{
				"type": "text",
				"text": "",
			}),
		},
		{
			Event: streamevents.EventContentBlockDelta,
			Index: 0,
			Delta: messages.ParseContentBlock(map[string]any{
				"type": "text-delta",
				"text": "native",
			}),
		},
		{
			Event: streamevents.EventContentBlockFinish,
			Index: 0,
			Content: messages.ParseContentBlock(map[string]any{
				"type": "text",
				"text": "native",
			}),
		},
		{Event: streamevents.EventMessageFinish, Output: messages.AI("native")},
	}
	for _, event := range events {
		if err := cfg.Callbacks.Emit(ctx, callbacks.Event{Kind: callbacks.EventChatModelProtocol, Chunk: event}); err != nil {
			return nil, err
		}
	}
	return runnables.NewSliceStream([]messages.Message{messages.AI("legacy should be ignored")}), nil
}

func (m protocolFakeChatModel) InputSchema() schema.Schema {
	return schema.Schema{"type": "array"}
}

func (m protocolFakeChatModel) OutputSchema() schema.Schema {
	return schema.Schema{"type": "object"}
}

func (m protocolFakeChatModel) BindTools([]tools.Tool) (ChatModel, error) {
	return m, nil
}

func (m protocolFakeChatModel) Capabilities() ChatModelCapabilities {
	return ChatModelCapabilities{Streaming: true}
}

func TestFakeChatModelBindToolsSharesCursor(t *testing.T) {
	model := NewFakeChatModel(
		WithCapabilities(ChatModelCapabilities{ToolCalling: true}),
		WithResponses(
			messages.AI("original-1"),
			messages.AI("original-2"),
		),
	)

	bound, err := model.BindTools([]tools.Tool{mustNoopTool(t)})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}
	if _, ok := bound.(*FakeChatModel); !ok {
		t.Fatalf("bound model type: %T", bound)
	}

	// The bound copy advances the same scripted position as the original —
	// GenericFakeChatModel semantics (its bind_tools copy holds the same
	// messages iterator), so agents that re-bind tools every round keep
	// consuming the sequence instead of resetting to the first response.
	if _, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("a")}); err != nil {
		t.Fatalf("bound invoke: %v", err)
	}

	// The original sees the advanced position, not a fresh one.
	got, err := model.Invoke(t.Context(), []messages.Message{messages.Human("b")})
	if err != nil {
		t.Fatalf("original invoke: %v", err)
	}
	if got.Content != "original-2" {
		t.Fatalf("original content: got %q want %q (shared cursor)", got.Content, "original-2")
	}
}

func TestFakeChatModelBoundAndOriginalAreConcurrentlySafe(t *testing.T) {
	model := NewFakeChatModel(
		WithCapabilities(ChatModelCapabilities{ToolCalling: true}),
		WithResponses(messages.AI("ok")),
	)
	bound, err := model.BindTools([]tools.Tool{mustNoopTool(t)})
	if err != nil {
		t.Fatalf("bind tools: %v", err)
	}

	input := []messages.Message{messages.Human("hi")}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 50 {
			if _, err := model.Invoke(t.Context(), input); err != nil {
				t.Errorf("original invoke: %v", err)
				return
			}
		}
	}()
	for range 50 {
		if _, err := bound.Invoke(t.Context(), input); err != nil {
			t.Fatalf("bound invoke: %v", err)
		}
	}
	<-done
}

func mustNoopTool(t *testing.T) tools.Tool {
	t.Helper()
	tool, err := tools.NewFunc(
		"noop",
		"does nothing",
		schema.Object(map[string]schema.Schema{}),
		func(_ context.Context, _ map[string]any) (tools.Result, error) {
			return tools.Result{}, nil
		},
	)
	if err != nil {
		t.Fatalf("new noop tool: %v", err)
	}
	return tool
}

type recordingLimiter struct {
	calls    int
	blocking bool
	err      error
}

func (l *recordingLimiter) Acquire(_ context.Context, blocking bool) (bool, error) {
	l.calls++
	l.blocking = blocking
	if l.err != nil {
		return false, l.err
	}
	return true, nil
}

func TestFakeChatModelBatch(t *testing.T) {
	// Batch runs the invokes concurrently, so per-input outputs must come from
	// the deterministic echo path rather than the shared response cursor.
	model := NewFakeChatModel()

	got, err := model.Batch(t.Context(), [][]messages.Message{
		{messages.Human("a")},
		{messages.Human("b")},
		{messages.Human("c")},
	})
	if err != nil {
		t.Fatalf("batch: %v", err)
	}
	want := []string{"fake response: a", "fake response: b", "fake response: c"}
	if len(got) != len(want) {
		t.Fatalf("batch len: got %d want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].Content != want[i] {
			t.Fatalf("batch[%d]: got %q want %q", i, got[i].Content, want[i])
		}
	}
}

func TestFakeChatModelBatchPropagatesErrors(t *testing.T) {
	wantErr := errors.New("rate limited")
	// Batch invokes concurrently, so use a stateless limiter to stay race-free.
	model := NewFakeChatModel(WithRateLimiter(staticErrorLimiter{err: wantErr}))

	_, err := model.Batch(t.Context(), [][]messages.Message{
		{messages.Human("a")},
		{messages.Human("b")},
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}
}

func TestFakeChatModelSchemasAndCapabilities(t *testing.T) {
	model := NewFakeChatModel(WithCapabilities(ChatModelCapabilities{
		ToolCalling: true,
		Streaming:   true,
	}))

	input := model.InputSchema()
	if input["type"] != "array" {
		t.Fatalf("input schema: %#v", input)
	}
	output := model.OutputSchema()
	if output["type"] != "object" {
		t.Fatalf("output schema: %#v", output)
	}
	props, ok := output["properties"].(map[string]any)
	if !ok || props["role"] == nil || props["content"] == nil {
		t.Fatalf("output schema properties: %#v", output)
	}
	capabilities := model.Capabilities()
	if !capabilities.ToolCalling || !capabilities.Streaming {
		t.Fatalf("capabilities: %+v", capabilities)
	}
}

func TestFakeChatModelModelProfileFromCapabilities(t *testing.T) {
	model := NewFakeChatModel(WithCapabilities(ChatModelCapabilities{
		ToolCalling: true,
		Streaming:   true,
	}))

	profile := model.ModelProfile()
	if profile["tool_calling"] != true || profile["tool_call_streaming"] != true {
		t.Fatalf("profile: %#v", profile)
	}
}

func TestFakeChatModelStreamFallsBackToInvoke(t *testing.T) {
	// Neither streamChunks nor responses configured: Stream echoes a single
	// Invoke response. (With responses configured, Stream now derives chunks
	// from the shared cursor instead — see
	// TestFakeChatModelStreamConsumesResponsesCursor.)
	model := NewFakeChatModel()

	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hello")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	chunk, ok, err := stream.Next(t.Context())
	if err != nil {
		t.Fatalf("next: %v", err)
	}
	if !ok || chunk.Content != "fake response: hello" {
		t.Fatalf("chunk: ok=%v content=%q", ok, chunk.Content)
	}
	if _, ok, err := stream.Next(t.Context()); err != nil || ok {
		t.Fatalf("expected exhausted stream, ok=%v err=%v", ok, err)
	}
}

func TestFakeChatModelStreamRateLimiterError(t *testing.T) {
	wantErr := errors.New("rate limited")
	model := NewFakeChatModel(
		WithRateLimiter(&recordingLimiter{err: wantErr}),
		WithStreamChunks(messages.AI("chunk")),
	)

	_, err := model.Stream(t.Context(), []messages.Message{messages.Human("hello")})
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}

	// Without configured chunks, Stream delegates to Invoke, which must surface
	// the same limiter error.
	noChunks := NewFakeChatModel(WithRateLimiter(&recordingLimiter{err: wantErr}))
	_, err = noChunks.Stream(t.Context(), []messages.Message{messages.Human("hello")})
	if !errors.Is(err, wantErr) {
		t.Fatalf("fallback stream err=%v, want %v", err, wantErr)
	}
}

func TestFakeChatModelInvokeCallbackError(t *testing.T) {
	wantErr := errors.New("callback failed")

	startModel := NewFakeChatModel(WithResponses(messages.AI("ok")))
	_, err := startModel.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(failOnKindHandler{
			kind: callbacks.EventChatModelStart,
			err:  wantErr,
		})),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("start err=%v, want %v", err, wantErr)
	}

	endHandler := failOnKindHandler{kind: callbacks.EventChatModelEnd, err: wantErr}

	// End-event failure on the configured-response path.
	endModel := NewFakeChatModel(WithResponses(messages.AI("ok")))
	_, err = endModel.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(endHandler)),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("end err=%v, want %v", err, wantErr)
	}

	// End-event failure on the echo path (no configured responses).
	echoModel := NewFakeChatModel()
	_, err = echoModel.Invoke(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(endHandler)),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("echo end err=%v, want %v", err, wantErr)
	}
}

func TestFakeChatModelStreamStartCallbackError(t *testing.T) {
	wantErr := errors.New("callback failed")
	model := NewFakeChatModel(WithStreamChunks(messages.AI("chunk")))

	_, err := model.Stream(
		t.Context(),
		[]messages.Message{messages.Human("hello")},
		runnables.WithCallbacks(callbacks.NewManager(failOnKindHandler{
			kind: callbacks.EventChatModelStart,
			err:  wantErr,
		})),
	)
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}
}

func TestCallbackStreamErrorPaths(t *testing.T) {
	wantErr := errors.New("boom")

	t.Run("inner stream error emits error event", func(t *testing.T) {
		recorder := callbacks.NewRecorder()
		input := []messages.Message{messages.Human("hi")}
		stream := newCallbackStream(
			t.Context(),
			runnables.NewConfig(runnables.WithCallbacks(callbacks.NewManager(recorder))),
			input,
			errorMessageStream{err: wantErr},
		)

		_, ok, err := stream.Next(t.Context())
		if !errors.Is(err, wantErr) || ok {
			t.Fatalf("next: ok=%v err=%v", ok, err)
		}

		events := recorder.Events()
		if len(events) != 1 || events[0].Kind != callbacks.EventChatModelError {
			t.Fatalf("events: %+v", events)
		}
		if events[0].Error != wantErr.Error() {
			t.Fatalf("event error: got %q want %q", events[0].Error, wantErr)
		}
		// chat_model_error carries the model input for the v2 event surface's
		// data["input"] (#41820).
		if got, ok := events[0].Input.([]messages.Message); !ok || !reflect.DeepEqual(got, input) {
			t.Fatalf("event input %#v, want the model input", events[0].Input)
		}
	})

	t.Run("end event failure propagates once", func(t *testing.T) {
		stream := newCallbackStream(
			t.Context(),
			runnables.NewConfig(runnables.WithCallbacks(callbacks.NewManager(failOnKindHandler{
				kind: callbacks.EventChatModelEnd,
				err:  wantErr,
			}))),
			nil,
			runnables.NewSliceStream([]messages.Message{}),
		)

		_, ok, err := stream.Next(t.Context())
		if !errors.Is(err, wantErr) || ok {
			t.Fatalf("next: ok=%v err=%v", ok, err)
		}
		// The end event must only be emitted once; a second Next is a clean stop.
		if _, ok, err := stream.Next(t.Context()); err != nil || ok {
			t.Fatalf("second next: ok=%v err=%v", ok, err)
		}
	})

	t.Run("stream event failure propagates", func(t *testing.T) {
		stream := newCallbackStream(
			t.Context(),
			runnables.NewConfig(runnables.WithCallbacks(callbacks.NewManager(failOnKindHandler{
				kind: callbacks.EventChatModelStream,
				err:  wantErr,
			}))),
			nil,
			runnables.NewSliceStream([]messages.Message{messages.AI("chunk")}),
		)

		_, ok, err := stream.Next(t.Context())
		if !errors.Is(err, wantErr) || ok {
			t.Fatalf("next: ok=%v err=%v", ok, err)
		}
	})
}

func TestStreamEventsModelStreamError(t *testing.T) {
	wantErr := errors.New("stream unavailable")
	model := stubChatModel{streamErr: wantErr}

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}
	if _, outErr := stream.Output(); !errors.Is(outErr, wantErr) {
		t.Fatalf("output err=%v, want %v", outErr, wantErr)
	}
}

func TestStreamEventsStreamNextError(t *testing.T) {
	wantErr := errors.New("chunk decode failed")
	model := stubChatModel{nextErr: wantErr}

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("err=%v, want %v", err, wantErr)
	}
	if _, outErr := stream.Output(); !errors.Is(outErr, wantErr) {
		t.Fatalf("output err=%v, want %v", outErr, wantErr)
	}
}

func TestStreamEventsFallbackContentBlocks(t *testing.T) {
	chunk := messages.AI("")
	chunk.ContentBlocks = []messages.ContentBlock{
		messages.TextBlock{Text: "block text"},
		messages.TextBlock{Text: ""}, // empty text blocks produce no delta
		messages.ReasoningBlock{Reasoning: "step one", Index: 1},
		messages.ReasoningBlock{Reasoning: "step two", Index: float64(2)},
		messages.ParseContentBlock(map[string]any{
			"type": "tool_call_chunk",
			"id":   "call_1",
			"name": "search",
			"args": `{"q":"go"}`,
		}),
		messages.NonStandardContentBlock{Type: "custom_block", Value: map[string]any{"foo": "bar"}},
		messages.NonStandardContentBlock{Type: "", Value: map[string]any{"ignored": true}},
	}
	model := NewFakeChatModel(WithStreamChunks(chunk))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	if got := stream.Text(); got != "block text" {
		t.Fatalf("text: got %q", got)
	}
	if got := stream.Reasoning(); got != "step onestep two" {
		t.Fatalf("reasoning: got %q", got)
	}
	if got := stream.ToolCalls(); len(got) != 1 || got[0].Name != "search" {
		t.Fatalf("tool calls: %+v", got)
	}

	var sawTextDelta, sawReasoningDelta, sawCustomFinish bool
	for _, event := range stream.Events() {
		switch event.Event {
		case streamevents.EventContentBlockDelta:
			if block, ok := event.Delta.(messages.NonStandardContentBlock); ok {
				if block.Type == "text-delta" {
					sawTextDelta = true
				}
				if block.Type == "reasoning-delta" {
					sawReasoningDelta = true
				}
			}
		case streamevents.EventContentBlockFinish:
			if block, ok := event.Content.(messages.NonStandardContentBlock); ok && block.Type == "custom_block" {
				sawCustomFinish = true
			}
		}
	}
	if !sawTextDelta || !sawReasoningDelta || !sawCustomFinish {
		t.Fatalf("events: textDelta=%v reasoningDelta=%v customFinish=%v",
			sawTextDelta, sawReasoningDelta, sawCustomFinish)
	}
}

func TestStreamEventsFallbackToolCalls(t *testing.T) {
	chunk := messages.AI("")
	chunk.ToolCalls = []messages.ToolCall{{
		ID:   "call_1",
		Name: "search",
		Args: map[string]any{"q": "go"},
	}}
	chunk.InvalidToolCalls = []messages.InvalidToolCall{{
		ID:   "call_2",
		Name: "broken",
		Args: `{"q":`,
	}}
	model := NewFakeChatModel(WithStreamChunks(chunk))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("search"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	if got := stream.ToolCalls(); len(got) != 1 || got[0].Name != "search" {
		t.Fatalf("tool calls: %+v", got)
	}
	if got := stream.InvalidToolCalls(); len(got) != 1 || got[0].Name != "broken" {
		t.Fatalf("invalid tool calls: %+v", got)
	}
	// No text was streamed, so the fallback must not emit a text finish block.
	for _, event := range stream.Events() {
		if event.Event == streamevents.EventContentBlockFinish {
			if _, ok := event.Content.(messages.TextBlock); ok {
				t.Fatalf("unexpected text finish block: %+v", event)
			}
		}
	}
	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if output.Content != "" {
		t.Fatalf("output content: got %q want empty", output.Content)
	}
}

func TestStreamEventsEmptyStream(t *testing.T) {
	model := stubChatModel{}

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	events := stream.Events()
	if len(events) != 1 || events[0].Event != streamevents.EventMessageFinish {
		t.Fatalf("events: %+v", events)
	}
}

func TestStreamEventsIgnoresMalformedProtocolEvent(t *testing.T) {
	model := badProtocolChatModel{chunks: []messages.Message{messages.AI("legacy")}}

	stream, err := StreamEvents(t.Context(), model, []messages.Message{
		messages.Human("hello"),
	})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}

	// A protocol event whose chunk is not a streamevents.Event must be ignored,
	// so the legacy chunk bridge still projects the text.
	if got := stream.Text(); got != "legacy" {
		t.Fatalf("text: got %q", got)
	}
}

// failOnKindHandler returns its error for events of a single kind.
type failOnKindHandler struct {
	kind callbacks.EventKind
	err  error
}

func (h failOnKindHandler) HandleEvent(_ context.Context, event callbacks.Event) error {
	if event.Kind == h.kind {
		return h.err
	}
	return nil
}

// errorMessageStream fails on the first Next call.
type errorMessageStream struct {
	err error
}

func (s errorMessageStream) Next(context.Context) (messages.Message, bool, error) {
	return messages.Message{}, false, s.err
}

func (s errorMessageStream) Close() error { return nil }

// stubChatModel streams fixed chunks (or fails) without emitting callbacks.
type stubChatModel struct {
	chunks    []messages.Message
	streamErr error
	nextErr   error
}

func (m stubChatModel) Invoke(context.Context, []messages.Message, ...runnables.Option) (messages.Message, error) {
	return messages.AI("stub"), nil
}

func (m stubChatModel) Batch(_ context.Context, inputs [][]messages.Message, _ ...runnables.Option) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i := range out {
		out[i] = messages.AI("stub")
	}
	return out, nil
}

func (m stubChatModel) Stream(
	_ context.Context,
	_ []messages.Message,
	_ ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	if m.streamErr != nil {
		return nil, m.streamErr
	}
	if m.nextErr != nil {
		return errorMessageStream{err: m.nextErr}, nil
	}
	return runnables.NewSliceStream(m.chunks), nil
}

func (m stubChatModel) InputSchema() schema.Schema {
	return schema.Schema{"type": "array"}
}

func (m stubChatModel) OutputSchema() schema.Schema {
	return schema.Schema{"type": "object"}
}

func (m stubChatModel) BindTools([]tools.Tool) (ChatModel, error) {
	return m, nil
}

func (m stubChatModel) Capabilities() ChatModelCapabilities {
	return ChatModelCapabilities{Streaming: true}
}

// badProtocolChatModel emits a protocol event with a chunk of the wrong type
// before streaming legacy chunks.
type badProtocolChatModel struct {
	chunks []messages.Message
}

func (m badProtocolChatModel) Invoke(context.Context, []messages.Message, ...runnables.Option) (messages.Message, error) {
	return messages.AI("stub"), nil
}

func (m badProtocolChatModel) Batch(_ context.Context, inputs [][]messages.Message, _ ...runnables.Option) ([]messages.Message, error) {
	out := make([]messages.Message, len(inputs))
	for i := range out {
		out[i] = messages.AI("stub")
	}
	return out, nil
}

func (m badProtocolChatModel) Stream(
	ctx context.Context,
	_ []messages.Message,
	opts ...runnables.Option,
) (runnables.Stream[messages.Message], error) {
	cfg := runnables.NewConfig(opts...)
	if err := cfg.Callbacks.Emit(ctx, callbacks.Event{
		Kind:  callbacks.EventChatModelProtocol,
		Chunk: "not-a-protocol-event",
	}); err != nil {
		return nil, err
	}
	return runnables.NewSliceStream(m.chunks), nil
}

func (m badProtocolChatModel) InputSchema() schema.Schema {
	return schema.Schema{"type": "array"}
}

func (m badProtocolChatModel) OutputSchema() schema.Schema {
	return schema.Schema{"type": "object"}
}

func (m badProtocolChatModel) BindTools([]tools.Tool) (ChatModel, error) {
	return m, nil
}

func (m badProtocolChatModel) Capabilities() ChatModelCapabilities {
	return ChatModelCapabilities{Streaming: true}
}

func TestFakeChatModelStreamWithoutCallbacks(t *testing.T) {
	model := NewFakeChatModel(WithStreamChunks(
		messages.AI("he"),
		messages.AI("llo"),
	))

	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hello")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	var text string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		text += chunk.Content
	}
	if text != "hello" {
		t.Fatalf("streamed text: got %q want %q", text, "hello")
	}
}

// staticErrorLimiter always fails Acquire with the same error and keeps no
// mutable state, so it is safe under concurrent Batch invokes.
type staticErrorLimiter struct {
	err error
}

func (l staticErrorLimiter) Acquire(context.Context, bool) (bool, error) {
	return false, l.err
}

// TestStreamEventsBridgeCarriesFinishFields pins the #41926 chunk-bridge
// contract: a chunk-only stream's terminal chunk carries the provider's
// finish fields on response_metadata, and the message-finish output surfaces
// them with core's corrections applied (here: a stop with a streamed tool
// call becomes tool_call).
func TestStreamEventsBridgeCarriesFinishFields(t *testing.T) {
	terminal := messages.AI("")
	terminal.ToolCalls = []messages.ToolCall{{ID: "call_1", Name: "search"}}
	terminal.ResponseMetadata = map[string]any{
		"finish_reason":            "stop",
		"normalized_finish_reason": "stop",
	}
	model := NewFakeChatModel(WithStreamChunks(
		messages.AI("working"),
		terminal,
	))

	stream, err := StreamEvents(t.Context(), model, []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if output.ResponseMetadata["finish_reason"] != "stop" ||
		output.ResponseMetadata["normalized_finish_reason"] != "tool_call" {
		t.Fatalf("finish fields on output: %#v", output.ResponseMetadata)
	}
	// The chunks set no finish_state, so none may appear (upstream
	// test_chunks_to_events_tool_call_override).
	if _, has := output.ResponseMetadata["finish_state"]; has {
		t.Fatalf("finish_state must stay absent: %#v", output.ResponseMetadata)
	}
	if len(output.ToolCalls) != 1 || output.ToolCalls[0].Name != "search" {
		t.Fatalf("tool calls: %#v", output.ToolCalls)
	}
}

// TestStreamEventsBridgeFinishFieldVariants ports the upstream
// chunks_to_events finish-reason tests (#41926): provider fields pass
// through untouched when no correction applies, absent fields stay absent,
// and a refusal block overrides a normalized stop.
func TestStreamEventsBridgeFinishFieldVariants(t *testing.T) {
	suspended := messages.AI("")
	suspended.ResponseMetadata = map[string]any{
		"stop_reason":              "pause_turn",
		"finish_reason":            "pause_turn",
		"normalized_finish_reason": "other",
		"finish_state":             "suspended",
	}
	stream, err := StreamEvents(t.Context(), NewFakeChatModel(
		WithStreamChunks(messages.AI("hi"), suspended),
	), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	output, err := stream.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if output.ResponseMetadata["finish_reason"] != "pause_turn" ||
		output.ResponseMetadata["normalized_finish_reason"] != "other" ||
		output.ResponseMetadata["finish_state"] != "suspended" {
		t.Fatalf("passthrough finish fields: %#v", output.ResponseMetadata)
	}
	// stop_reason stays alongside the shared fields.
	if output.ResponseMetadata["stop_reason"] != "pause_turn" {
		t.Fatalf("stop_reason must be kept: %#v", output.ResponseMetadata)
	}

	// Without provider fields the output carries none of the three keys.
	plain := messages.AI("hi")
	plain.ResponseMetadata = map[string]any{"stop_reason": "end_turn"}
	stream2, err := StreamEvents(t.Context(), NewFakeChatModel(
		WithStreamChunks(plain),
	), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	output2, err := stream2.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	for _, key := range []string{"finish_reason", "normalized_finish_reason", "finish_state"} {
		if _, has := output2.ResponseMetadata[key]; has {
			t.Errorf("absent provider field %q must stay absent: %#v", key, output2.ResponseMetadata)
		}
	}

	// A refusal block in the chunks overrides a normalized stop, and a
	// tool-call override adds no finish_state.
	refusalStop := messages.AI("")
	refusalStop.ContentBlocks = []messages.ContentBlock{messages.RefusalBlock{Refusal: "I can't help."}}
	refusalStop.ResponseMetadata = map[string]any{
		"finish_reason":            "stop",
		"normalized_finish_reason": "stop",
	}
	stream3, err := StreamEvents(t.Context(), NewFakeChatModel(
		WithStreamChunks(refusalStop),
	), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("stream events: %v", err)
	}
	output3, err := stream3.Output()
	if err != nil {
		t.Fatalf("output: %v", err)
	}
	if output3.ResponseMetadata["normalized_finish_reason"] != "refusal" {
		t.Fatalf("refusal override: %#v", output3.ResponseMetadata)
	}
}

// Mirrors test_cache_policy_survives_model_validation in
// libs/core/tests/unit_tests/language_models/test_model_profile.py (#42204).
// Go profiles are open maps, so any declared shape is preserved verbatim;
// Python additionally rejects a top-level `true`, which Go does not validate.
func TestCachePolicySurvivesModelProfile(t *testing.T) {
	policies := []any{
		false,
		map[string]any{"implicit": true},
		map[string]any{"implicit": false, "explicit": false},
		map[string]any{"explicit": map[string]any{"targets": []any{"tool_results"}, "future_option": "kept"}},
		map[string]any{"future_mechanism": map[string]any{"enabled": true}},
		map[string]any{"implicit": map[string]any{"ttl": []any{"30m"}, "min_tokens": 1024}},
		map[string]any{"explicit": map[string]any{
			"ttl": []any{"5m", "1h"}, "min_tokens": 4096,
			"max_breakpoints": 4, "targets": []any{"tools", "system", "messages"},
		}},
	}
	for _, policy := range policies {
		model := NewFakeChatModel(WithModelProfile(modelprofiles.Profile{"cache": policy}))
		got := model.ModelProfile()
		if !reflect.DeepEqual(got["cache"], policy) {
			t.Errorf("cache = %#v, want %#v", got["cache"], policy)
		}
	}
}

// Mirrors test_stream_reuses_provider_id and test_non_auto_reply_id_kept in
// libs/core/tests/unit_tests/language_models/chat_models/test_base.py.
func TestStreamReusesProviderIDAcrossChunks(t *testing.T) {
	first := messages.Message{Role: messages.RoleAI, Content: "a", ID: "resp_1"}
	first.ID = "resp_1"
	second := messages.Message{Role: messages.RoleAI, Content: "b"}
	third := messages.Message{Role: messages.RoleAI, Content: "c", ID: messages.NewAutoID()}
	model := NewFakeChatModel(WithStreamChunks(first, second, third))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream() error = %v", err)
	}
	defer stream.Close()
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("Next() error = %v", err)
		}
		if !ok {
			break
		}
		if chunk.ID != "resp_1" {
			t.Fatalf("chunk id = %q, want resp_1", chunk.ID)
		}
	}
}

func TestStreamKeepsLaterNonAutoID(t *testing.T) {
	model := NewFakeChatModel(WithStreamChunks(
		messages.Message{Role: messages.RoleAI, Content: "a", ID: "resp_1"},
		messages.Message{Role: messages.RoleAI, Content: "b", ID: "resp_2"},
		messages.Message{Role: messages.RoleAI, Content: "c"},
	))
	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("Stream() error = %v", err)
	}
	defer stream.Close()
	want := []string{"resp_1", "resp_2", "resp_1"}
	for i, expected := range want {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil || !ok {
			t.Fatalf("Next(%d) = (%v, %v, %v)", i, chunk, ok, err)
		}
		if chunk.ID != expected {
			t.Fatalf("chunk[%d].ID = %q, want %q", i, chunk.ID, expected)
		}
	}
}

func TestStreamFallsBackToRunID(t *testing.T) {
	model := NewFakeChatModel(WithStreamChunks(
		messages.Message{Role: messages.RoleAI, Content: "a"},
	))
	stream, err := model.Stream(t.Context(), nil, runnables.WithRunID("run-1"))
	if err != nil {
		t.Fatalf("Stream() error = %v", err)
	}
	defer stream.Close()
	chunk, ok, err := stream.Next(t.Context())
	if err != nil || !ok {
		t.Fatalf("Next() = (%v, %v, %v)", chunk, ok, err)
	}
	if chunk.ID != messages.RunIDPrefix+"-run-1" {
		t.Fatalf("chunk id = %q, want %q", chunk.ID, messages.RunIDPrefix+"-run-1")
	}
}

// TestFakeChatModelErrorOptionsCarryInput pins the #41820 test doubles:
// WithInvokeError and WithStreamError end the run with a chat_model_error
// whose Input is the model input — the same shape the partner adapters emit.
func TestFakeChatModelErrorOptionsCarryInput(t *testing.T) {
	recorder := callbacks.NewRecorder()
	model := NewFakeChatModel(WithInvokeError(errors.New("boom")))
	input := []messages.Message{messages.Human("hello")}

	_, err := model.Invoke(t.Context(), input, runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if err == nil || err.Error() != "boom" {
		t.Fatalf("invoke error = %v, want boom", err)
	}
	events := recorder.Events()
	if len(events) != 2 || events[1].Kind != callbacks.EventChatModelError {
		t.Fatalf("events = %+v, want start+chat_model_error", events)
	}
	if got, ok := events[1].Input.([]messages.Message); !ok || len(got) != 1 || got[0].Content != "hello" {
		t.Errorf("error event input = %#v, want the model input", events[1].Input)
	}

	recorder = callbacks.NewRecorder()
	model = NewFakeChatModel(WithStreamError(errors.New("stream boom")))
	stream, err := model.Stream(t.Context(), input, runnables.WithCallbacks(callbacks.NewManager(recorder)))
	if err != nil {
		t.Fatalf("stream open: %v", err)
	}
	if _, _, err := stream.Next(t.Context()); err == nil || err.Error() != "stream boom" {
		t.Fatalf("stream next error = %v, want stream boom", err)
	}
	events = recorder.Events()
	if len(events) != 2 || events[1].Kind != callbacks.EventChatModelError {
		t.Fatalf("stream events = %+v, want start+chat_model_error", events)
	}
	if got, ok := events[1].Input.([]messages.Message); !ok || len(got) != 1 || got[0].Content != "hello" {
		t.Errorf("stream error event input = %#v, want the model input", events[1].Input)
	}
}

func TestFakeChatModelStreamConsumesResponsesCursor(t *testing.T) {
	model := NewFakeChatModel(
		WithResponses(
			messages.AI("first turn"),
			messages.AI("second turn"),
		),
	)

	drain := func() string {
		stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		var sb strings.Builder
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("next: %v", err)
			}
			if !ok {
				break
			}
			sb.WriteString(chunk.Content)
		}
		return sb.String()
	}

	if got := drain(); got != "first turn" {
		t.Fatalf("first stream = %q, want %q", got, "first turn")
	}
	if got := drain(); got != "second turn" {
		t.Fatalf("second stream = %q, want %q", got, "second turn")
	}
	// Cursor cycles like the invoke path (FakeMessagesListChatModel).
	if got := drain(); got != "first turn" {
		t.Fatalf("third stream = %q, want %q (cycled)", got, "first turn")
	}
}

func TestFakeChatModelStreamResponseChunkBoundaries(t *testing.T) {
	model := NewFakeChatModel(WithResponses(messages.AI("hello world")))

	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	var contents []string
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		contents = append(contents, chunk.Content)
	}
	// re.split(r"(\s)") keeps the separator as its own token.
	want := []string{"hello", " ", "world"}
	if !reflect.DeepEqual(contents, want) {
		t.Fatalf("chunks = %q, want %q", contents, want)
	}
}

func TestChatModelEventsFlowFromContextManager(t *testing.T) {
	model := NewFakeChatModel(WithResponses(messages.AI("ok")))
	rec := callbacks.NewRecorder()
	ctx := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(rec))

	// No runnables.WithCallbacks option: the manager rides the context, the
	// Go equivalent of Python's config={"callbacks": ...} propagation.
	if _, err := model.Invoke(ctx, []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	kinds := eventKinds(rec.Events())
	if !reflect.DeepEqual(kinds, []callbacks.EventKind{callbacks.EventChatModelStart, callbacks.EventChatModelEnd}) {
		t.Fatalf("context-manager events = %v, want start+end", kinds)
	}

	// The stream path emits start/stream/end through the same fallback.
	rec2 := callbacks.NewRecorder()
	ctx2 := callbacks.ContextWithManager(t.Context(), callbacks.NewManager(rec2))
	stream, err := model.Stream(ctx2, []messages.Message{messages.Human("hi")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		_, ok, err := stream.Next(ctx2)
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
	}
	kinds2 := eventKinds(rec2.Events())
	want2 := []callbacks.EventKind{
		callbacks.EventChatModelStart,
		callbacks.EventChatModelStream,
		callbacks.EventChatModelEnd,
	}
	if !reflect.DeepEqual(kinds2, want2) {
		t.Fatalf("context-manager stream events = %v, want %v", kinds2, want2)
	}
}

func eventKinds(events []callbacks.Event) []callbacks.EventKind {
	kinds := make([]callbacks.EventKind, 0, len(events))
	for _, ev := range events {
		kinds = append(kinds, ev.Kind)
	}
	return kinds
}

// TestFakeChatModelStreamReplyIDsUniquePerCall (#8): with no runnables
// options (empty cfg.RunID), each Stream call must stamp provider-less
// scripted replies with a distinct lc_run--<uuid> — never the constant
// "lc_run--" — because add_messages-style reducers merge by id and a shared
// id makes round 2's reply overwrite round 1's turn. Python's BaseChatModel
// uses the callback manager's per-run uuid for exactly this stamp
// (chat_models.py:923, #42050/#42069).
func TestFakeChatModelStreamReplyIDsUniquePerCall(t *testing.T) {
	model := NewFakeChatModel(
		WithCapabilities(ChatModelCapabilities{ToolCalling: true, Streaming: true}),
		WithResponses(
			messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
				{ID: "1", Name: "read", Args: map[string]any{"p": "x"}},
			}},
			messages.AI("final answer"),
		),
	)
	bound, err := model.BindTools(nil)
	if err != nil {
		t.Fatalf("bind: %v", err)
	}

	lastID := func() string {
		stream, err := bound.Stream(t.Context(), []messages.Message{messages.Human("go")})
		if err != nil {
			t.Fatalf("stream: %v", err)
		}
		defer stream.Close()
		var id string
		for {
			chunk, ok, err := stream.Next(t.Context())
			if err != nil {
				t.Fatalf("next: %v", err)
			}
			if !ok {
				break
			}
			id = chunk.ID
		}
		return id
	}

	first := lastID()
	second := lastID()

	if first == "" || first == "lc_run--" {
		t.Fatalf("round 1 reply id = %q, want a stamped lc_run--<uuid>", first)
	}
	if second == "" || second == "lc_run--" {
		t.Fatalf("round 2 reply id = %q, want a stamped lc_run--<uuid>", second)
	}
	if first == second {
		t.Fatalf("both rounds share reply id %q — add_messages would collapse the turns", first)
	}
	if !strings.HasPrefix(first, messages.RunIDPrefix+"-") || !strings.HasPrefix(second, messages.RunIDPrefix+"-") {
		t.Fatalf("reply ids = %q / %q, want the lc_run-- prefix", first, second)
	}
}

// TestFakeChatModelStreamPreservesExplicitReplyID: a scripted reply that
// already carries an explicit (non-auto) id keeps it — the per-run stamp
// only fills provider-less replies, matching Python's
// provider_id or run_id ordering.
func TestFakeChatModelStreamPreservesExplicitReplyID(t *testing.T) {
	explicit := messages.Message{Role: messages.RoleAI, ID: "custom-1", Content: "hi"}
	model := NewFakeChatModel(WithResponses(explicit))

	stream, err := model.Stream(t.Context(), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()
	for {
		chunk, ok, err := stream.Next(t.Context())
		if err != nil {
			t.Fatalf("next: %v", err)
		}
		if !ok {
			break
		}
		if chunk.ID != "custom-1" {
			t.Fatalf("chunk id = %q, want the scripted %q preserved", chunk.ID, "custom-1")
		}
	}
}

// TestFakeChatModelInvokeStampsUniqueRunID (#8, invoke half): the invoke
// path stamps provider-less scripted replies with a distinct per-call
// lc_run--<uuid>, mirroring Python's _generate_with_cache (which stamps
// lc_run--<run_manager.run_id> on replies whose id is missing or auto).
// Cycling scripted responses therefore never collide in add_messages-style
// reducers, and scripted ids never leak a shared constant.
func TestFakeChatModelInvokeStampsUniqueRunID(t *testing.T) {
	model := NewFakeChatModel(WithResponses(
		messages.Message{Role: messages.RoleAI, ToolCalls: []messages.ToolCall{
			{ID: "1", Name: "read", Args: map[string]any{"p": "x"}},
		}},
		messages.AI("final answer"),
	))
	bound, err := model.BindTools(nil)
	if err != nil {
		t.Fatalf("bind: %v", err)
	}
	var ids []string
	for i := 0; i < 2; i++ {
		reply, err := bound.Invoke(t.Context(), []messages.Message{messages.Human("go")})
		if err != nil {
			t.Fatalf("invoke %d: %v", i, err)
		}
		if !strings.HasPrefix(reply.ID, messages.RunIDPrefix+"-") || reply.ID == "lc_run--" {
			t.Fatalf("invoke %d reply id = %q, want a stamped lc_run--<uuid>", i, reply.ID)
		}
		ids = append(ids, reply.ID)
	}
	if ids[0] == ids[1] {
		t.Fatalf("both rounds share reply id %q — add_messages would collapse the turns", ids[0])
	}
}

// TestFakeChatModelInvokePreservesExplicitReplyID: explicit scripted ids
// survive the invoke stamp (provider_id or run_id ordering — only missing
// and auto ids are stamped).
func TestFakeChatModelInvokePreservesExplicitReplyID(t *testing.T) {
	model := NewFakeChatModel(WithResponses(
		messages.Message{Role: messages.RoleAI, ID: "custom-1", Content: "hi"},
	))
	reply, err := model.Invoke(t.Context(), []messages.Message{messages.Human("go")})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if reply.ID != "custom-1" {
		t.Fatalf("reply id = %q, want the scripted %q preserved", reply.ID, "custom-1")
	}
}
