package agents

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/language"
	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	graphpkg "github.com/projanvil/langchain-golang/langgraph/graph"
)

// End-to-end ports of TestNoPIIOnStreamOrCheckpoint and the PII-block retry
// regression tests from langchain PR #41580
// (tests/unit_tests/agents/middleware/implementations/test_pii.py,
// test_model_retry.py, test_tool_retry.py): PIIMiddleware output redaction
// must happen BEFORE anything is written, so raw PII never streams on any
// stream mode and never lands in a checkpoint.

const piiRawEmail = "alice@example.com"

// piiEmailModel returns a fake chat model whose reply carries the raw email.
func piiEmailModel() *language.FakeChatModel {
	return language.NewFakeChatModel(language.WithResponses(
		messages.AI("Reach me at " + piiRawEmail + " today."),
	))
}

// piiStream runs the agent over every stream mode the Python test scans
// (_STREAM_MODES = messages/updates/values/checkpoints/tools) and returns the
// chunks plus the terminal run error, if any.
func piiStream(t *testing.T, agent *Agent, threadID string) ([]graphpkg.StreamChunk, error) {
	t.Helper()
	var chunks []graphpkg.StreamChunk
	var runErr error
	for chunk, err := range agent.Graph.Stream(t.Context(),
		map[string]any{"messages": []messages.Message{messages.Human("hi")}},
		graphpkg.StreamOptions{
			Options: graphpkg.Options{ThreadID: threadID},
			Modes: []graphpkg.StreamMode{
				graphpkg.StreamMessages,
				graphpkg.StreamUpdates,
				graphpkg.StreamValues,
				graphpkg.StreamCheckpoints,
				graphpkg.StreamTools,
			},
		}) {
		if err != nil {
			runErr = err
			break
		}
		chunks = append(chunks, chunk)
	}
	return chunks, runErr
}

// piiChunkRepr renders one chunk payload for the raw-PII scan (Python scans
// repr(part["data"]) across every mode).
func piiChunkRepr(chunk graphpkg.StreamChunk) string {
	if mc, ok := chunk.Payload.(graphpkg.MessageChunk); ok {
		return mc.Message.Content + "|" + mc.Message.ToolCallID
	}
	return fmt.Sprintf("%+v", chunk.Payload)
}

// piiHistoryContainsRawEmail scans every checkpoint of the thread (Python's
// get_state_history scan) for the raw email in any channel value.
func piiHistoryContainsRawEmail(t *testing.T, saver *checkpoint.MemorySaver, threadID string) bool {
	t.Helper()
	tuples, err := saver.List(t.Context(), checkpoint.Config{ThreadID: threadID}, checkpoint.ListOptions{})
	if err != nil {
		t.Fatalf("list checkpoints: %v", err)
	}
	for _, tuple := range tuples {
		for _, value := range tuple.Checkpoint.ChannelValues {
			if strings.Contains(fmt.Sprintf("%+v", value), piiRawEmail) {
				return true
			}
		}
	}
	return false
}

// piiStreamedMessages extracts the messages-mode (message type, content)
// pairs (Python's _streamed_messages helper).
func piiStreamedMessages(chunks []graphpkg.StreamChunk) []string {
	var out []string
	for _, chunk := range chunks {
		if chunk.Mode != graphpkg.StreamMessages {
			continue
		}
		if mc, ok := chunk.Payload.(graphpkg.MessageChunk); ok {
			out = append(out, fmt.Sprintf("%s:%s", mc.Message.Role, mc.Message.Content))
		}
	}
	return out
}

// TestPIIOutputNeverStreamsOrPersists ports
// test_output_pii_never_streams_or_persists: with apply_to_output the reply is
// redacted before it streams or is checkpointed, and reaches the messages
// projection once, as a whole message.
func TestPIIOutputNeverStreamsOrPersists(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	agent, err := CreateAgent(piiEmailModel(), nil,
		WithAgentMiddleware(pii), WithAgentCheckpointer(saver))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	chunks, runErr := piiStream(t, agent, "pii-output")
	if runErr != nil {
		t.Fatalf("stream: %v", runErr)
	}

	for _, chunk := range chunks {
		if strings.Contains(piiChunkRepr(chunk), piiRawEmail) {
			t.Fatalf("raw email streamed on mode %q: %s", chunk.Mode, piiChunkRepr(chunk))
		}
	}
	if piiHistoryContainsRawEmail(t, saver, "pii-output") {
		t.Fatal("raw email persisted in checkpoint history")
	}
	want := []string{"ai:Reach me at [REDACTED_EMAIL] today."}
	if got := piiStreamedMessages(chunks); len(got) != 1 || got[0] != want[0] {
		t.Fatalf("streamed messages = %#v, want %#v", got, want)
	}
}

// TestPIIOutputNeverPersistsWithInvoke ports
// test_output_pii_never_persists_with_invoke: the non-streaming Invoke path
// commits the redacted copy too.
func TestPIIOutputNeverPersistsWithInvoke(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	agent, err := CreateAgent(piiEmailModel(), nil,
		WithAgentMiddleware(pii), WithAgentCheckpointer(saver))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}
	state, _, err := agent.InvokeWithStateOptions(t.Context(),
		[]messages.Message{messages.Human("hi")}, graphpkg.Options{ThreadID: "pii-invoke"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	msgs, _ := state["messages"].([]messages.Message)
	if len(msgs) == 0 || msgs[len(msgs)-1].Content != "Reach me at [REDACTED_EMAIL] today." {
		t.Fatalf("invoked messages mismatch: %#v", msgs)
	}
	if piiHistoryContainsRawEmail(t, saver, "pii-invoke") {
		t.Fatal("raw email persisted in checkpoint history")
	}
}

// piiLookupTool builds the lookup_user tool whose result carries the raw email.
func piiLookupTool(t *testing.T, ran *[]string) coretools.Tool {
	t.Helper()
	tool, err := coretools.NewFunc("lookup_user", "Look up a user", schema.Schema{
		"type": "object",
		"properties": map[string]any{
			"user_id": map[string]any{"type": "string"},
		},
		"required": []string{"user_id"},
	}, func(_ context.Context, args map[string]any) (coretools.Result, error) {
		userID, _ := args["user_id"].(string)
		*ran = append(*ran, userID)
		return coretools.Result{Content: "User " + userID + ": " + piiRawEmail}, nil
	})
	if err != nil {
		t.Fatalf("lookup tool: %v", err)
	}
	return tool
}

// piiToolCallingModel returns a model that first calls lookup_user, then
// answers with a final reply (Python's FakeToolCallingModel analog). It is a
// sequenceModel so BindTools returns the same instance (response sequence
// shared across the loop's repeated bind+invoke cycles; language.FakeChatModel
// binds to a state copy, which would restart the sequence every cycle).
func piiToolCallingModel() *sequenceModel {
	return &sequenceModel{responses: []messages.Message{
		{
			Role: messages.RoleAI,
			ToolCalls: []messages.ToolCall{
				{ID: "c1", Name: "lookup_user", Args: map[string]any{"user_id": "u1"}},
			},
		},
		messages.AI("done"),
	}}
}

// TestPIIToolResultNeverStreamsOrPersists ports
// test_tool_result_pii_never_streams_or_persists (the "text" result shape):
// with apply_to_tool_results the tool result is redacted before it is written
// or streamed.
//
// Divergence from Python (see PIIMiddleware.WrapToolCall): Python additionally
// hides the tool's lifecycle events from the tools stream mode entirely via a
// nostream-tagged tool copy; the Go tools stream bridge has no context gate
// (langgraph-owned), so tool-started/tool-finished chunks still appear — with
// their result payload carrying the REDACTED content. The raw-PII scan below
// is the invariant both implementations share.
func TestPIIToolResultNeverStreamsOrPersists(t *testing.T) {
	var ran []string
	saver := checkpoint.NewMemorySaver()
	pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToToolResults(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	agent, err := CreateAgent(piiToolCallingModel(), []coretools.Tool{piiLookupTool(t, &ran)},
		WithAgentMiddleware(pii), WithAgentCheckpointer(saver))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	chunks, runErr := piiStream(t, agent, "pii-tool")
	if runErr != nil {
		t.Fatalf("stream: %v", runErr)
	}
	if len(ran) != 1 {
		t.Fatalf("tool must run exactly once, ran=%v", ran)
	}

	toolsModeChunks := 0
	for _, chunk := range chunks {
		if chunk.Mode == graphpkg.StreamTools {
			toolsModeChunks++
		}
		if strings.Contains(piiChunkRepr(chunk), piiRawEmail) {
			t.Fatalf("raw email streamed on mode %q: %s", chunk.Mode, piiChunkRepr(chunk))
		}
	}
	if toolsModeChunks == 0 {
		t.Fatal("expected tools-mode lifecycle chunks (redacted payload) to still appear")
	}
	if piiHistoryContainsRawEmail(t, saver, "pii-tool") {
		t.Fatal("raw email persisted in checkpoint history")
	}
}

// TestPIIBlockStrategyRaisesBeforeAnyPIIStreams ports
// test_block_strategy_raises_before_any_pii_streams for both apply_to_output
// and apply_to_tool_results: the run fails with PIIDetectionError and nothing
// containing the raw PII streamed or persisted.
func TestPIIBlockStrategyRaisesBeforeAnyPIIStreams(t *testing.T) {
	t.Run("output", func(t *testing.T) {
		saver := checkpoint.NewMemorySaver()
		pii, err := middleware.NewPIIMiddleware("email",
			middleware.WithPIIStrategy(middleware.RedactionBlock),
			middleware.WithPIIApplyToOutput(true))
		if err != nil {
			t.Fatalf("pii middleware: %v", err)
		}
		agent, err := CreateAgent(piiEmailModel(), nil,
			WithAgentMiddleware(pii), WithAgentCheckpointer(saver))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		chunks, runErr := piiStream(t, agent, "pii-block-output")
		var piiErr middleware.PIIDetectionError
		if !errors.As(runErr, &piiErr) {
			t.Fatalf("expected PIIDetectionError, got %v", runErr)
		}
		assertNoRawPII(t, chunks, saver, "pii-block-output")
	})

	t.Run("tool_results", func(t *testing.T) {
		var ran []string
		saver := checkpoint.NewMemorySaver()
		pii, err := middleware.NewPIIMiddleware("email",
			middleware.WithPIIStrategy(middleware.RedactionBlock),
			middleware.WithPIIApplyToToolResults(true))
		if err != nil {
			t.Fatalf("pii middleware: %v", err)
		}
		agent, err := CreateAgent(piiToolCallingModel(), []coretools.Tool{piiLookupTool(t, &ran)},
			WithAgentMiddleware(pii), WithAgentCheckpointer(saver))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		chunks, runErr := piiStream(t, agent, "pii-block-tool")
		var piiErr middleware.PIIDetectionError
		if !errors.As(runErr, &piiErr) {
			t.Fatalf("expected PIIDetectionError, got %v", runErr)
		}
		if len(ran) != 1 {
			t.Fatalf("tool must run exactly once before the block, ran=%v", ran)
		}
		assertNoRawPII(t, chunks, saver, "pii-block-tool")
	})
}

func assertNoRawPII(t *testing.T, chunks []graphpkg.StreamChunk, saver *checkpoint.MemorySaver, threadID string) {
	t.Helper()
	for _, chunk := range chunks {
		if strings.Contains(piiChunkRepr(chunk), piiRawEmail) {
			t.Fatalf("raw email streamed on mode %q: %s", chunk.Mode, piiChunkRepr(chunk))
		}
	}
	if piiHistoryContainsRawEmail(t, saver, threadID) {
		t.Fatal("raw email persisted in checkpoint history")
	}
}

// TestPIIStackedMiddlewareKeepEveryTypeOffTheStream ports
// test_stacked_pii_middleware_keep_every_type_off_the_stream: two PIIMiddleware
// layers redact their own types in the same pre-write pass.
func TestPIIStackedMiddlewareKeepEveryTypeOffTheStream(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	emailPII, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("email pii middleware: %v", err)
	}
	ipPII, err := middleware.NewPIIMiddleware("ip",
		middleware.WithPIIStrategy(middleware.RedactionMask),
		middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("ip pii middleware: %v", err)
	}
	model := language.NewFakeChatModel(language.WithResponses(
		messages.AI("Mail " + piiRawEmail + " from 192.168.1.100"),
	))
	agent, err := CreateAgent(model, nil,
		WithAgentMiddleware(emailPII, ipPII), WithAgentCheckpointer(saver))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	chunks, runErr := piiStream(t, agent, "pii-stacked")
	if runErr != nil {
		t.Fatalf("stream: %v", runErr)
	}
	for _, chunk := range chunks {
		repr := piiChunkRepr(chunk)
		if strings.Contains(repr, piiRawEmail) || strings.Contains(repr, "192.168.1.100") {
			t.Fatalf("raw PII streamed on mode %q: %s", chunk.Mode, repr)
		}
	}
	if piiHistoryContainsRawEmail(t, saver, "pii-stacked") {
		t.Fatal("raw email persisted in checkpoint history")
	}
	got := piiStreamedMessages(chunks)
	if len(got) != 1 || got[0] != "ai:Mail [REDACTED_EMAIL] from *.*.*.100" {
		t.Fatalf("streamed messages = %#v, want the doubly-redacted reply", got)
	}
}

// TestPIIModelSwappedByLaterMiddlewareIsHidden ports
// test_model_swapped_in_by_a_later_middleware_is_hidden_too: the nostream
// marker rides the context, so a model a later middleware swaps in is hidden
// and redacted too.
func TestPIIModelSwappedByLaterMiddlewareIsHidden(t *testing.T) {
	saver := checkpoint.NewMemorySaver()
	pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	swapModel := FuncWrapModelCall(func(ctx context.Context, request middleware.ModelRequest, handler middleware.ModelHandler) (middleware.ModelResponse, error) {
		swapped, err := request.Override(middleware.WithModel(piiEmailModel()))
		if err != nil {
			return middleware.ModelResponse{}, err
		}
		return handler(ctx, swapped)
	})
	// The originally configured model would fail the run if it were called
	// (no responses configured): the swap must be the model that answers.
	original := language.NewFakeChatModel()
	agent, err := CreateAgent(original, nil,
		WithAgentMiddleware(pii, swapModel), WithAgentCheckpointer(saver))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	chunks, runErr := piiStream(t, agent, "pii-swap")
	if runErr != nil {
		t.Fatalf("stream: %v", runErr)
	}
	assertNoRawPII(t, chunks, saver, "pii-swap")
	got := piiStreamedMessages(chunks)
	if len(got) != 1 || got[0] != "ai:Reach me at [REDACTED_EMAIL] today." {
		t.Fatalf("streamed messages = %#v, want the redacted swapped-model reply", got)
	}
}

// TestPIIModelTokensStillStreamWithoutApplyToOutput ports
// test_model_tokens_still_stream_without_apply_to_output: without
// apply_to_output the model call is not hidden — tokens still stream; with
// apply_to_output they do not (the documented trade-off).
func TestPIIModelTokensStillStreamWithoutApplyToOutput(t *testing.T) {
	streamDeltaText := func(t *testing.T, mw any) (deltas string, modelEnds int) {
		t.Helper()
		model := language.NewFakeChatModel(language.WithStreamChunks(
			messages.AI("hello"),
			messages.AI(" "),
			messages.AI("there"),
		))
		agent, err := CreateAgent(model, nil, WithAgentMiddleware(mw))
		if err != nil {
			t.Fatalf("create agent: %v", err)
		}
		stream, err := agent.StreamEvents(t.Context(), []messages.Message{messages.Human("hi")})
		if err != nil {
			t.Fatalf("StreamEvents: %v", err)
		}
		defer stream.Close()
		for {
			ev, ok, err := stream.Next(t.Context())
			if err != nil || !ok {
				break
			}
			switch ev.Type {
			case StreamModelDelta:
				deltas += ev.Text
			case StreamModelEnd:
				modelEnds++
			}
		}
		return deltas, modelEnds
	}

	t.Run("without_apply_to_output", func(t *testing.T) {
		pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToToolResults(true))
		if err != nil {
			t.Fatalf("pii middleware: %v", err)
		}
		deltas, modelEnds := streamDeltaText(t, pii)
		if deltas != "hello there" || modelEnds != 1 {
			t.Fatalf("tokens must still stream without apply_to_output: deltas=%q modelEnds=%d", deltas, modelEnds)
		}
	})

	t.Run("with_apply_to_output", func(t *testing.T) {
		pii, err := middleware.NewPIIMiddleware("email", middleware.WithPIIApplyToOutput(true))
		if err != nil {
			t.Fatalf("pii middleware: %v", err)
		}
		deltas, modelEnds := streamDeltaText(t, pii)
		if deltas != "" || modelEnds != 0 {
			t.Fatalf("tokens must not stream with apply_to_output: deltas=%q modelEnds=%d", deltas, modelEnds)
		}
	})
}

// TestModelRetryDoesNotRetryPIIBlock ports
// test_model_retry_does_not_retry_a_pii_block: ModelRetryMiddleware listed
// before PIIMiddleware must not retry a blocked reply — the model is called
// exactly once and the raise surfaces.
func TestModelRetryDoesNotRetryPIIBlock(t *testing.T) {
	model := &sequenceModel{responses: []messages.Message{
		messages.AI("Reach me at " + piiRawEmail + " today."),
	}}
	retry, err := middleware.NewModelRetryMiddleware(
		middleware.WithModelRetryMaxRetries(2),
		middleware.WithModelRetryBackoff(10*time.Millisecond, 20*time.Millisecond, 2, false))
	if err != nil {
		t.Fatalf("retry middleware: %v", err)
	}
	pii, err := middleware.NewPIIMiddleware("email",
		middleware.WithPIIStrategy(middleware.RedactionBlock),
		middleware.WithPIIApplyToInput(false),
		middleware.WithPIIApplyToOutput(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	agent, err := CreateAgent(model, nil, WithAgentMiddleware(retry, pii))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	_, err = agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("Reach me at " + piiRawEmail)})
	var piiErr middleware.PIIDetectionError
	if !errors.As(err, &piiErr) {
		t.Fatalf("expected PIIDetectionError, got %v", err)
	}
	if len(model.invocations) != 1 {
		t.Fatalf("model must be called exactly once (no retry), got %d", len(model.invocations))
	}
}

// TestToolRetryDoesNotRetryPIIBlock ports
// test_tool_retry_does_not_retry_a_pii_block: ToolRetryMiddleware listed
// before PIIMiddleware must not retry a blocked tool result — the tool runs
// exactly once and the raise surfaces, failing the run.
func TestToolRetryDoesNotRetryPIIBlock(t *testing.T) {
	var ran []string
	retry, err := middleware.NewToolRetryMiddleware(
		middleware.WithToolRetryMaxRetries(2),
		middleware.WithToolRetryBackoff(10*time.Millisecond, 20*time.Millisecond, 2, false))
	if err != nil {
		t.Fatalf("retry middleware: %v", err)
	}
	pii, err := middleware.NewPIIMiddleware("email",
		middleware.WithPIIStrategy(middleware.RedactionBlock),
		middleware.WithPIIApplyToToolResults(true))
	if err != nil {
		t.Fatalf("pii middleware: %v", err)
	}
	agent, err := CreateAgent(piiToolCallingModel(), []coretools.Tool{piiLookupTool(t, &ran)},
		WithAgentMiddleware(retry, pii))
	if err != nil {
		t.Fatalf("create agent: %v", err)
	}

	_, err = agent.InvokeWithState(t.Context(), []messages.Message{messages.Human("hi")})
	var piiErr middleware.PIIDetectionError
	if !errors.As(err, &piiErr) {
		t.Fatalf("expected PIIDetectionError, got %v", err)
	}
	if len(ran) != 1 {
		t.Fatalf("tool must run exactly once (no retry), ran=%v", ran)
	}
}
