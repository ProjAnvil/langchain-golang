package openai

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
)

// Mirrors the sampling-parameter fields of Python BaseChatOpenAI
// (chat_models/base.py:753-781, 963) flowing into the Chat Completions payload
// via _default_params' exclude_if_none map (chat_models/base.py:1340-1350).

func TestChatCompletionsSamplingParamsInPayload(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-sampling",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"ok"}}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions().
		WithTopP(0.9).
		WithStop("END", "STOP").
		WithSeed(42).
		WithPresencePenalty(0.5).
		WithFrequencyPenalty(0.25).
		WithLogitBias(map[int]int{50256: -100}).
		WithN(2).
		WithLogprobs(true).
		WithTopLogprobs(5)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}

	if gotBody["top_p"] != 0.9 {
		t.Fatalf("top_p = %v, want 0.9", gotBody["top_p"])
	}
	stop, ok := gotBody["stop"].([]any)
	if !ok || len(stop) != 2 || stop[0] != "END" || stop[1] != "STOP" {
		t.Fatalf("stop = %#v, want [END STOP]", gotBody["stop"])
	}
	if gotBody["seed"] != float64(42) {
		t.Fatalf("seed = %v, want 42", gotBody["seed"])
	}
	if gotBody["presence_penalty"] != 0.5 {
		t.Fatalf("presence_penalty = %v, want 0.5", gotBody["presence_penalty"])
	}
	if gotBody["frequency_penalty"] != 0.25 {
		t.Fatalf("frequency_penalty = %v, want 0.25", gotBody["frequency_penalty"])
	}
	bias, ok := gotBody["logit_bias"].(map[string]any)
	if !ok || bias["50256"] != float64(-100) {
		t.Fatalf("logit_bias = %#v, want {\"50256\": -100}", gotBody["logit_bias"])
	}
	if gotBody["n"] != float64(2) {
		t.Fatalf("n = %v, want 2", gotBody["n"])
	}
	if gotBody["logprobs"] != true {
		t.Fatalf("logprobs = %v, want true", gotBody["logprobs"])
	}
	if gotBody["top_logprobs"] != float64(5) {
		t.Fatalf("top_logprobs = %v, want 5", gotBody["top_logprobs"])
	}
}

func TestChatCompletionsSamplingParamsOmittedByDefault(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-plain",
			"model":"gpt-test",
			"choices":[{"message":{"role":"assistant","content":"ok"}}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).WithChatCompletions()
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	for _, key := range []string{
		"top_p", "stop", "seed", "presence_penalty", "frequency_penalty",
		"logit_bias", "n", "logprobs", "top_logprobs",
	} {
		if _, ok := gotBody[key]; ok {
			t.Fatalf("payload unexpectedly carries %q: %#v", key, gotBody[key])
		}
	}
}

// Responses API: top_p forwards (chat_models/base.py:1343) and so do the
// CC-only sampling knobs when set (base.py:4860-4973 pops only stop —
// "Responses API has no `stop` parameter", base.py:4869-4871).
func TestResponsesSamplingParams(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		_, _ = w.Write([]byte(`{
			"id":"resp_sampling",
			"model":"gpt-test",
			"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],
			"usage":{}
		}`))
	}))
	defer server.Close()

	model := NewChatModel(
		modelconfig.WithBaseURL(server.URL),
		modelconfig.WithModel("gpt-test"),
	).
		WithTopP(0.8).
		WithStop("END").
		WithSeed(7).
		WithPresencePenalty(0.1)
	if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if gotBody["top_p"] != 0.8 {
		t.Fatalf("top_p = %v, want 0.8", gotBody["top_p"])
	}
	if _, ok := gotBody["stop"]; ok {
		t.Fatalf("Responses payload unexpectedly carries stop: %#v", gotBody["stop"])
	}
	if gotBody["seed"] != float64(7) {
		t.Fatalf("seed = %v, want forwarded 7", gotBody["seed"])
	}
	if gotBody["presence_penalty"] != 0.1 {
		t.Fatalf("presence_penalty = %v, want forwarded 0.1", gotBody["presence_penalty"])
	}
}

// TestResponsesGPT5TemperatureDrop locks base.py:4873-4882: gpt-5* models
// drop temperature unless the name contains "chat" or reasoning.effort is
// "none".
func TestResponsesGPT5TemperatureDrop(t *testing.T) {
	cases := []struct {
		model    string
		effort   string
		keptName string
	}{
		{"gpt-5", "", "dropped"},
		{"gpt-5-mini", "high", "dropped"},
		{"gpt-5-chat", "", "kept"},
		{"gpt-5", "none", "kept"},
		{"gpt-4.1", "", "kept"},
	}
	for _, tc := range cases {
		var gotBody map[string]any
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&gotBody)
			_, _ = w.Write([]byte(`{"id":"r","model":"m","output":[],"usage":{}}`))
		}))
		model := NewChatModel(
			modelconfig.WithBaseURL(server.URL),
			modelconfig.WithModel(tc.model),
			modelconfig.WithTemperature(0.3),
		)
		if tc.effort != "" {
			model = model.WithReasoningEffort(tc.effort)
		}
		if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
			server.Close()
			t.Fatalf("%s invoke: %v", tc.model, err)
		}
		server.Close()
		_, has := gotBody["temperature"]
		if tc.keptName == "kept" && (!has || gotBody["temperature"] != 0.3) {
			t.Fatalf("%s effort=%q: temperature must stay: %#v", tc.model, tc.effort, gotBody["temperature"])
		}
		if tc.keptName == "dropped" && has {
			t.Fatalf("%s effort=%q: temperature must drop: %#v", tc.model, tc.effort, gotBody["temperature"])
		}
	}
}
