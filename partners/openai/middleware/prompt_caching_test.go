package middleware

// Wire-level tests for OpenAIPromptCachingMiddleware. Port of
// libs/partners/openai/tests/unit_tests/middleware/test_prompt_caching.py
// (PR #42415).

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/modelconfig"
	"github.com/projanvil/langchain-golang/langchain/agents"
	agentsmiddleware "github.com/projanvil/langchain-golang/langchain/agents/middleware"
	"github.com/projanvil/langchain-golang/partners/openai"
)

// TestTracePolicyOmitsHookInputs ports test_trace_policy_omits_hook_inputs.
func TestTracePolicyOmitsHookInputs(t *testing.T) {
	mw := &OpenAIPromptCachingMiddleware{}
	policy := mw.TracePolicy()
	if policy.ProcessInputs == nil {
		t.Fatal("TracePolicy().ProcessInputs must be set (omit-payload)")
	}
	if got := policy.ProcessInputs(map[string]any{
		"messages": []messages.Message{messages.Human("hi")},
	}); got != nil {
		t.Fatalf("ProcessInputs = %#v, want nil (payload omitted)", got)
	}
	if policy.ProcessOutputs != nil {
		t.Fatal("ProcessOutputs must be nil")
	}
}

// TestConstructorRejectsStringPromptCacheKey ports
// test_constructor_rejects_string_prompt_cache_key: a literal key is a
// construction-time error (Python TypeError).
func TestConstructorRejectsStringPromptCacheKey(t *testing.T) {
	_, err := NewOpenAIPromptCachingMiddleware("shared-prefix")
	if err == nil {
		t.Fatal("expected a construction error for a literal key")
	}
	if !strings.Contains(err.Error(), "prompt_cache_key must be a callable or None") {
		t.Fatalf("error = %v", err)
	}
	// nil (no callback) is accepted.
	if _, err := NewOpenAIPromptCachingMiddleware(nil); err != nil {
		t.Fatalf("nil callback rejected: %v", err)
	}
}

// cacheKeyForHi mirrors Python's cache_key callback: a key only for "hi".
func cacheKeyForHi(request agentsmiddleware.ModelRequest) (string, bool) {
	last := request.Messages[len(request.Messages)-1]
	if last.Content == "hi" {
		return "shared-prefix", true
	}
	return "", false
}

func neverKey(agentsmiddleware.ModelRequest) (string, bool) { return "", false }

// mockCacheTransport stands in for Python's httpx.MockTransport: it answers
// from a func without touching the network and records every request body it
// sees, keyed by the request URL's host and path.
type mockCacheTransport struct {
	mu       sync.Mutex
	requests []recordedCacheRequest
	status   func(host string) int
}

type recordedCacheRequest struct {
	host string
	path string
	body map[string]any
}

func (t *mockCacheTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	raw, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	var body map[string]any
	_ = json.Unmarshal(raw, &body)
	if body == nil {
		body = map[string]any{}
	}
	t.mu.Lock()
	t.requests = append(t.requests, recordedCacheRequest{host: req.URL.Host, path: req.URL.Path, body: body})
	t.mu.Unlock()

	status := http.StatusOK
	if t.status != nil {
		status = t.status(req.URL.Host)
	}
	payload := `{"id":"resp_1","model":"test-model","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
	if strings.HasSuffix(req.URL.Path, "/chat/completions") {
		payload = `{"id":"chatcmpl-1","model":"test-model","choices":[{"message":{"role":"assistant","content":"done"}}]}`
	}
	if status != http.StatusOK {
		payload = `{"error":{"message":"unavailable"}}`
	}
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(payload)),
		Request:    req,
	}, nil
}

func (t *mockCacheTransport) recorded() []recordedCacheRequest {
	t.mu.Lock()
	defer t.mu.Unlock()
	return append([]recordedCacheRequest(nil), t.requests...)
}

func cacheTestModel(baseURL string, responses bool, transport http.RoundTripper, extra ...modelconfig.Option) openai.ChatModel {
	opts := append([]modelconfig.Option{
		modelconfig.WithModel("test-model"),
		modelconfig.WithBaseURL(baseURL),
		modelconfig.WithAPIKey("test-key"),
		modelconfig.WithMaxRetries(0),
		modelconfig.WithHTTPClient(&http.Client{Transport: transport}),
	}, extra...)
	model := openai.NewChatModel(opts...)
	if !responses {
		model = model.WithChatCompletions()
	}
	return model
}

// TestPromptCacheKeyAtRequestBoundary ports the
// test_prompt_cache_key_at_request_boundary matrix: injection depends on the
// endpoint host (api.openai.com yes / compatible.example no /
// gateway.smith.langchain.com yes), both APIs, callback presence, and an
// explicit key's precedence; a standalone model invoke outside the agent is
// never modified.
func TestPromptCacheKeyAtRequestBoundary(t *testing.T) {
	tests := []struct {
		name     string
		baseURL  string
		response bool
		// explicitModelKey pins WithPromptCacheKey on the model (Python's
		// model_kwargs / extra_body rows — both land on the same Go carrier;
		// see the extra_body note below).
		explicitModelKey string
		callback         PromptCacheKeyFunc
		expected         string
	}{
		{
			name:     "gateway responses",
			baseURL:  "https://gateway.smith.langchain.com/v1",
			response: true,
			callback: cacheKeyForHi,
			expected: "shared-prefix",
		},
		{
			name:     "openai chat completions",
			baseURL:  "https://api.openai.com/v1",
			response: false,
			callback: cacheKeyForHi,
			expected: "shared-prefix",
		},
		{
			name:     "compatible host untouched",
			baseURL:  "https://compatible.example/v1",
			response: true,
			callback: cacheKeyForHi,
			expected: "",
		},
		{
			name:     "no callback",
			baseURL:  "https://api.openai.com/v1",
			response: false,
			callback: nil,
			expected: "",
		},
		{
			name:     "callback declines",
			baseURL:  "https://api.openai.com/v1",
			response: false,
			callback: neverKey,
			expected: "",
		},
		{
			name:             "explicit model key wins (Python model_kwargs row)",
			baseURL:          "https://gateway.smith.langchain.com/v1",
			response:         true,
			explicitModelKey: "explicit",
			callback:         cacheKeyForHi,
			expected:         "explicit",
		},
		{
			name:             "explicit config-extra key wins (Python extra_body row)",
			baseURL:          "https://gateway.smith.langchain.com/v1",
			response:         true,
			explicitModelKey: "explicit-extra",
			callback:         cacheKeyForHi,
			expected:         "explicit-extra",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			transport := &mockCacheTransport{}
			var model openai.ChatModel
			if tt.name == "explicit config-extra key wins (Python extra_body row)" {
				// Python's extra_body row passes extra_body={"prompt_cache_key":
				// "explicit"}; Go has no extra_body carrier — the modelconfig
				// Extra passthrough ("prompt_cache_key") is its stand-in
				// (openai.ChatModel.PromptCacheKey reads it).
				model = cacheTestModel(tt.baseURL, tt.response, transport,
					modelconfig.WithExtra("prompt_cache_key", tt.explicitModelKey))
			} else if tt.explicitModelKey != "" {
				model = cacheTestModel(tt.baseURL, tt.response, transport).
					WithPromptCacheKey(tt.explicitModelKey)
			} else {
				model = cacheTestModel(tt.baseURL, tt.response, transport)
			}

			caching, err := NewOpenAIPromptCachingMiddleware(tt.callback)
			if err != nil {
				t.Fatalf("new caching middleware: %v", err)
			}
			agent, err := agents.CreateAgent(model, nil, agents.WithAgentMiddleware(caching))
			if err != nil {
				t.Fatalf("CreateAgent: %v", err)
			}
			if _, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
				t.Fatalf("agent invoke: %v", err)
			}
			// The standalone call runs outside any middleware.
			if _, err := model.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
				t.Fatalf("standalone invoke: %v", err)
			}

			requests := transport.recorded()
			if len(requests) != 2 {
				t.Fatalf("requests = %d, want 2 (agent, standalone)", len(requests))
			}
			agentBody, standaloneBody := requests[0].body, requests[1].body
			if tt.expected == "" {
				if _, present := agentBody["prompt_cache_key"]; present {
					t.Fatalf("agent body must not carry prompt_cache_key: %v", agentBody["prompt_cache_key"])
				}
			} else if agentBody["prompt_cache_key"] != tt.expected {
				t.Fatalf("agent prompt_cache_key = %v, want %q", agentBody["prompt_cache_key"], tt.expected)
			}
			// The standalone body carries only the model's own explicit key.
			if _, present := standaloneBody["prompt_cache_key"]; present != (tt.explicitModelKey != "") {
				t.Fatalf("standalone prompt_cache_key present = %v, want %v",
					present, tt.explicitModelKey != "")
			}
		})
	}
}

// TestFallbackChecksTheSelectedEndpoint ports
// test_fallback_checks_the_selected_endpoint: with the caching middleware
// listed after ModelFallbackMiddleware, the key rides the attempt whose
// endpoint supports it and drops on the fallback attempt whose endpoint does
// not.
func TestFallbackChecksTheSelectedEndpoint(t *testing.T) {
	transport := &mockCacheTransport{
		status: func(host string) int {
			if host == "gateway.smith.langchain.com" {
				return http.StatusInternalServerError
			}
			return http.StatusOK
		},
	}
	primary := cacheTestModel("https://gateway.smith.langchain.com/v1", true, transport)
	backup := cacheTestModel("https://compatible.example/v1", true, transport)
	caching, err := NewOpenAIPromptCachingMiddleware(cacheKeyForHi)
	if err != nil {
		t.Fatalf("new caching middleware: %v", err)
	}
	agent, err := agents.CreateAgent(primary, nil, agents.WithAgentMiddleware(
		agentsmiddleware.NewModelFallbackMiddleware(backup),
		caching,
	))
	if err != nil {
		t.Fatalf("CreateAgent: %v", err)
	}
	if _, err := agent.Invoke(t.Context(), []messages.Message{messages.Human("hi")}); err != nil {
		t.Fatalf("agent invoke: %v", err)
	}

	var keys []any
	for _, request := range transport.recorded() {
		keys = append(keys, request.body["prompt_cache_key"])
	}
	if len(keys) != 2 {
		t.Fatalf("requests = %d (%v), want 2 attempts", len(keys), keys)
	}
	if keys[0] != "shared-prefix" {
		t.Fatalf("first attempt key = %v, want shared-prefix", keys[0])
	}
	if keys[1] != nil {
		t.Fatalf("fallback attempt key = %v, want none", keys[1])
	}
}

// TestBlankCallbackKeyErrors mirrors Python's ValueError for a blank key
// (prompt_caching.py: `prompt_cache_key must not be blank.`).
func TestBlankCallbackKeyErrors(t *testing.T) {
	transport := &mockCacheTransport{}
	model := cacheTestModel("https://api.openai.com/v1", true, transport)
	caching, err := NewOpenAIPromptCachingMiddleware(
		func(agentsmiddleware.ModelRequest) (string, bool) { return "   ", true })
	if err != nil {
		t.Fatalf("new caching middleware: %v", err)
	}
	agent, err := agents.CreateAgent(model, nil, agents.WithAgentMiddleware(caching))
	if err != nil {
		t.Fatalf("CreateAgent: %v", err)
	}
	_, err = agent.Invoke(t.Context(), []messages.Message{messages.Human("hi")})
	if err == nil {
		t.Fatal("expected a blank-key error")
	}
	if !strings.Contains(err.Error(), "prompt_cache_key must not be blank") {
		t.Fatalf("error = %v", err)
	}
}
