package mcp

// Classified call-failure tests (#42249, port of the upstream unit tests in
// libs/langchain_v1/tests/unit_tests/mcp/test_adapter.py and test_tools.py):
// the adapter's default request limit, and the mapping of failed calls onto
// model-readable error results that never carry raw error text.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/mark3labs/mcp-go/client/transport"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/mark3labs/mcp-go/server"
	coretools "github.com/projanvil/langchain-golang/core/tools"
)

// toolsLoader covers the Adapter aggregate and a single ClientGroup alike.
type toolsLoader interface {
	LoadTools(ctx context.Context, opts ...LoadOption) ([]coretools.Tool, error)
}

// fakeCallClient is a ClientGroup member whose tool calls fail with the
// injected error — the Go stand-in for the upstream tests' mocked
// client.call_tool.
type fakeCallClient struct {
	fakeGroupClient
	callErr error
}

func (f *fakeCallClient) CallTool(context.Context, mcp.CallToolRequest) (*mcp.CallToolResult, error) {
	if f.callErr != nil {
		return nil, f.callErr
	}
	return nil, nil
}

// callFailureTool loads srv_ping from a group whose member fails every tool
// call with callErr.
func callFailureTool(t *testing.T, callErr error) *Tool {
	t.Helper()
	group, err := NewClientGroup(t.Context(), map[string]Client{
		"srv": &fakeCallClient{
			fakeGroupClient: fakeGroupClient{tools: []mcp.Tool{mcp.NewTool("ping")}},
			callErr:         callErr,
		},
	})
	if err != nil {
		t.Fatalf("NewClientGroup() error = %v", err)
	}
	t.Cleanup(func() { _ = group.Close() })
	tools, err := group.LoadTools(t.Context())
	if err != nil {
		t.Fatalf("LoadTools() error = %v", err)
	}
	i := slicesIndexTool(tools, "srv_ping")
	if i < 0 {
		t.Fatalf("srv_ping not found among %v", toolNamesOf(tools))
	}
	return tools[i].(*Tool)
}

func slicesIndexTool(tools []coretools.Tool, name string) int {
	for i, tl := range tools {
		if tl.Name() == name {
			return i
		}
	}
	return -1
}

// shortenDefaultRequestLimit temporarily rewrites the package default the way
// the upstream tests monkeypatch _DEFAULT_TIMEOUT_SECONDS (a stalled server
// must still be reachable in a fast test).
func shortenDefaultRequestLimit(t *testing.T, limit time.Duration) {
	t.Helper()
	saved := defaultRequestTimeout
	defaultRequestTimeout = limit
	t.Cleanup(func() { defaultRequestTimeout = saved })
}

// newStallMCPServer serves one stalled tool and one echo tool. When release
// is non-nil the stalled handler parks on it (so the test controls exactly
// when the abandoned call unwinds); otherwise it sleeps briefly and answers.
func newStallMCPServer(release <-chan struct{}) *server.MCPServer {
	s := server.NewMCPServer("stalls", "1.0.0")
	s.AddTool(
		mcp.NewTool("stall", mcp.WithDescription("never answers in time")),
		func(_ context.Context, _ mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			if release != nil {
				<-release
			} else {
				time.Sleep(250 * time.Millisecond)
			}
			return mcp.NewToolResultText("late"), nil
		},
	)
	s.AddTool(
		mcp.NewTool("echo", mcp.WithDescription("echo the input")),
		func(_ context.Context, req mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			text, err := req.RequireString("text")
			if err != nil {
				return mcp.NewToolResultError(err.Error()), nil
			}
			return mcp.NewToolResultText("echo: " + text), nil
		},
	)
	return s
}

// invokeTool loads the named tool from loader's listing and invokes it.
func invokeTool(t *testing.T, loader toolsLoader, name string, input map[string]any) (coretools.Result, error) {
	t.Helper()
	tools, err := loader.LoadTools(t.Context())
	if err != nil {
		t.Fatalf("LoadTools() error = %v", err)
	}
	i := slicesIndexTool(tools, name)
	if i < 0 {
		t.Fatalf("tool %q not found among %v", name, toolNamesOf(tools))
	}
	return tools[i].Invoke(t.Context(), input)
}

// TestDefaultRequestLimitIsFiveMinutes: the constant mirrors Python's
// _DEFAULT_TIMEOUT_SECONDS = 300 (libs/langchain_v1/langchain/mcp/adapter.py).
func TestDefaultRequestLimitIsFiveMinutes(t *testing.T) {
	if defaultRequestTimeout != 300*time.Second {
		t.Fatalf("defaultRequestTimeout = %v, want 300s", defaultRequestTimeout)
	}
}

// TestAdapterBuiltClientHasDefaultRequestLimit: a stalled call through an
// adapter-built client reaches the model as a timed-out error result instead
// of hanging, and the cut-off call leaves the client usable for the next one
// (Python test_a_client_the_adapter_builds_has_a_default_time_limit and
// test_call_over_the_client_time_limit_reaches_the_model_as_failed_output).
func TestAdapterBuiltClientHasDefaultRequestLimit(t *testing.T) {
	shortenDefaultRequestLimit(t, 30*time.Millisecond)

	release := make(chan struct{})
	defer close(release) // let the abandoned in-flight call unwind
	adapter, err := New(t.Context(), MCPConfig{
		Servers: map[string]Server{"slow": &InProcessServer{Server: newStallMCPServer(release)}},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	defer adapter.Close()

	started := time.Now()
	_, err = invokeTool(t, adapter, "slow_stall", nil)
	if err == nil {
		t.Fatal("stalled call must fail")
	}
	var failure *callFailure
	if !errors.As(err, &failure) {
		t.Fatalf("error = %T (%v), want *callFailure", err, err)
	}
	want := "MCP tool 'slow_stall' timed out. It may still be running on the server, so retrying may repeat its work."
	if failure.Error() != want {
		t.Fatalf("failure text = %q, want %q", failure.Error(), want)
	}
	if elapsed := time.Since(started); elapsed > 10*time.Second {
		t.Fatalf("stalled call took %v, want it cut off by the request limit", elapsed)
	}

	// The next call over the same client succeeds.
	res, err := invokeTool(t, adapter, "slow_echo", map[string]any{"text": "again"})
	if err != nil {
		t.Fatalf("invoke after a timed-out call error = %v", err)
	}
	if res.Content != "echo: again" {
		t.Fatalf("content = %q, want %q", res.Content, "echo: again")
	}
}

// TestStalledHTTPCallTimesOut: the limit also cuts off a stalled streamable-
// HTTP backend, where the deadline propagates through the real transport.
func TestStalledHTTPCallTimesOut(t *testing.T) {
	shortenDefaultRequestLimit(t, 40*time.Millisecond)

	ts := newStreamableHTTPServer(t, newStallMCPServer(nil))
	adapter, err := New(t.Context(), MCPConfig{
		Servers: map[string]Server{"slow": &HTTPServer{URL: ts.URL + "/mcp"}},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	defer adapter.Close()

	_, err = invokeTool(t, adapter, "slow_stall", nil)
	if !errors.As(err, new(*callFailure)) {
		t.Fatalf("error = %v, want a classified timeout failure", err)
	}
	if !strings.Contains(err.Error(), "MCP tool 'slow_stall' timed out.") {
		t.Fatalf("error text = %q, want the timeout message", err.Error())
	}
	res, err := invokeTool(t, adapter, "slow_echo", map[string]any{"text": "http"})
	if err != nil {
		t.Fatalf("invoke after a timed-out call error = %v", err)
	}
	if res.Content != "echo: http" {
		t.Fatalf("content = %q", res.Content)
	}
}

// TestPrebuiltClientKeepsItsOwnLimit: a group joined over prebuilt clients
// imposes no request limit, so a client you build yourself keeps the limit it
// was built with — even while the adapter default is shortened.
func TestPrebuiltClientKeepsItsOwnLimit(t *testing.T) {
	shortenDefaultRequestLimit(t, 20*time.Millisecond)

	group, err := NewClientGroup(t.Context(), map[string]Client{
		"slow": newInProcessClient(t, newStallMCPServer(nil)),
	})
	if err != nil {
		t.Fatalf("NewClientGroup() error = %v", err)
	}
	defer group.Close()

	res, err := invokeTool(t, group, "slow_stall", nil)
	if err != nil {
		t.Fatalf("prebuilt client must keep its own (no) limit, error = %v", err)
	}
	if res.Content != "late" {
		t.Fatalf("content = %q, want the stalled call to complete", res.Content)
	}
}

// TestTransportFailureReachesTheModelWithoutItsMessage: the model learns the
// failure's type, never text that may hold credentials (Python
// test_transport_failure_reaches_the_model_without_its_message).
func TestTransportFailureReachesTheModelWithoutItsMessage(t *testing.T) {
	secret := "sk-secret"
	raw := fmt.Errorf("SSE stream failed at https://mcp.example.com/sse?token=%s", secret)
	tool := callFailureTool(t, &transport.Error{Err: fmt.Errorf("%w: %w", raw, io.ErrUnexpectedEOF)})

	_, err := tool.Invoke(t.Context(), nil)
	if !errors.As(err, new(*callFailure)) {
		t.Fatalf("error = %v, want a classified transport failure", err)
	}
	want := "MCP tool 'srv_ping' failed with EndOfStream. The server may be unavailable; retry or continue without it."
	if err.Error() != want {
		t.Fatalf("error text = %q, want %q", err.Error(), want)
	}
	if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), raw.Error()) {
		t.Fatalf("model text leaks raw error detail: %q", err.Error())
	}
}

// TestUnreachableServerReachesTheModelAsFailedOutput: a refused connection is
// classified by its cause (Python test_unreachable_server_reaches_the_model_
// as_failed_output, which reads the RuntimeError's transport cause).
func TestUnreachableServerReachesTheModelAsFailedOutput(t *testing.T) {
	tool := callFailureTool(t, &transport.Error{Err: &net.OpError{
		Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED,
	}})

	_, err := tool.Invoke(t.Context(), nil)
	want := "MCP tool 'srv_ping' failed with ConnectionError. The server may be unavailable; retry or continue without it."
	if err == nil || err.Error() != want {
		t.Fatalf("error = %v, want %q", err, want)
	}
}

// TestRefusedCredentialsReachTheModelWithoutRetryAdvice: 401/403 name the
// status, never the reply body, and tell the model not to retry (Python
// test_refused_credentials_reach_the_model_without_retry_advice).
func TestRefusedCredentialsReachTheModelWithoutRetryAdvice(t *testing.T) {
	t.Run("401 typed authorization error", func(t *testing.T) {
		// A 401 without an OAuth handler surfaces as mcp-go's typed error.
		tool := callFailureTool(t, &transport.Error{Err: &transport.AuthorizationRequiredError{}})
		_, err := tool.Invoke(t.Context(), nil)
		want := "MCP tool 'srv_ping' was refused access by the server (HTTP 401). Retrying will not help."
		if err == nil || err.Error() != want {
			t.Fatalf("error = %v, want %q", err, want)
		}
	})
	t.Run("403 status error", func(t *testing.T) {
		tool := callFailureTool(t, &transport.Error{Err: errors.New(
			"request failed with status 403: denied body carrying sk-secret")})
		_, err := tool.Invoke(t.Context(), nil)
		want := "MCP tool 'srv_ping' was refused access by the server (HTTP 403). Retrying will not help."
		if err == nil || err.Error() != want {
			t.Fatalf("error = %v, want %q", err, want)
		}
		if strings.Contains(err.Error(), "sk-secret") || strings.Contains(err.Error(), "denied body") {
			t.Fatalf("model text leaks the reply body: %q", err.Error())
		}
	})
}

// TestJSONRPCErrorReachesTheModelByCodeWithoutRetryAdvice: a protocol
// rejection is named by its code alone (Python
// test_json_rpc_error_reaches_the_model_by_code_without_retry_advice). The
// error shape mirrors mcp-go's JSONRPCErrorDetails.AsError, which wraps the
// sentinel with the server's message.
func TestJSONRPCErrorReachesTheModelByCodeWithoutRetryAdvice(t *testing.T) {
	tool := callFailureTool(t, fmt.Errorf("%w: %s", mcp.ErrInvalidParams, "argument 'x' must be positive"))

	_, err := tool.Invoke(t.Context(), nil)
	want := fmt.Sprintf("MCP tool 'srv_ping' failed with JSON-RPC error %d.", mcp.INVALID_PARAMS)
	if err == nil || err.Error() != want {
		t.Fatalf("error = %v, want %q", err, want)
	}
	if strings.Contains(strings.ToLower(err.Error()), "retry") {
		t.Fatalf("JSON-RPC failure must carry no retry advice: %q", err.Error())
	}
	if strings.Contains(err.Error(), "must be positive") {
		t.Fatalf("model text leaks the server's message: %q", err.Error())
	}
}

// TestConfigurationErrorStillRaises: failures that are not connection,
// protocol, or credential problems keep raising (Python
// test_configuration_error_still_raises: a missing stdio command).
func TestConfigurationErrorStillRaises(t *testing.T) {
	raw := errors.New("Client failed to connect: No such file or directory")
	tool := callFailureTool(t, raw)

	_, err := tool.Invoke(t.Context(), nil)
	if err == nil {
		t.Fatal("configuration error must raise")
	}
	var failure *callFailure
	if errors.As(err, &failure) {
		t.Fatalf("configuration error must not be classified, got %q", failure.Error())
	}
	if !strings.Contains(err.Error(), "Client failed to connect") {
		t.Fatalf("error = %v, want the raw configuration error", err)
	}
}

// TestURLElicitationRequestStillRaises: only a human can complete a URL
// elicitation, so it is not handed to the model (Python
// test_url_elicitation_request_still_raises).
func TestURLElicitationRequestStillRaises(t *testing.T) {
	tool := callFailureTool(t, fmt.Errorf("tools/call failed: %w", mcp.URLElicitationRequiredError{
		Elicitations: []mcp.ElicitationParams{{
			Mode:          "url",
			Message:       "Authorize access.",
			URL:           "https://auth.example.com/authorize",
			ElicitationID: "auth-1",
		}},
	}))

	_, err := tool.Invoke(t.Context(), nil)
	var elicitation mcp.URLElicitationRequiredError
	if !errors.As(err, &elicitation) {
		t.Fatalf("error = %v, want the elicitation request to propagate", err)
	}
	var failure *callFailure
	if errors.As(err, &failure) {
		t.Fatalf("elicitation must not be classified, got %q", failure.Error())
	}
}

// TestClassifyCallFailureTable pins the classifier's decision table over the
// error shapes mcp-go actually produces (Python's _call_failure_message,
// which reads exception classes and MCPError.code).
func TestClassifyCallFailureTable(t *testing.T) {
	timedOutNetErr := &transport.Error{Err: &net.OpError{Op: "write", Net: "tcp", Err: os.ErrDeadlineExceeded}}
	cases := []struct {
		name string
		err  error
		want string // "" means the failure must propagate unclassified
	}{
		{
			name: "context deadline",
			err:  context.DeadlineExceeded,
			want: "MCP tool 'x' timed out. It may still be running on the server, so retrying may repeat its work.",
		},
		{
			name: "socket deadline wrapped by the transport",
			err:  timedOutNetErr,
			want: "MCP tool 'x' timed out. It may still be running on the server, so retrying may repeat its work.",
		},
		{
			name: "caller cancellation",
			err:  context.Canceled,
		},
		{
			name: "parse error code",
			err:  fmt.Errorf("%w: %s", mcp.ErrParseError, "bad json"),
			want: fmt.Sprintf("MCP tool 'x' failed with JSON-RPC error %d.", mcp.PARSE_ERROR),
		},
		{
			name: "internal error code",
			err:  fmt.Errorf("%w: %s", mcp.ErrInternalError, "boom"),
			want: fmt.Sprintf("MCP tool 'x' failed with JSON-RPC error %d.", mcp.INTERNAL_ERROR),
		},
		{
			name: "header mismatch code",
			err:  &transport.Error{Err: mcp.HeaderMismatchError{Reason: "stale session"}},
			want: fmt.Sprintf("MCP tool 'x' failed with JSON-RPC error %d.", mcp.HEADER_MISMATCH),
		},
		{
			name: "other http status falls to the transport message",
			err:  &transport.Error{Err: errors.New("request failed with status 500: explode")},
			want: "MCP tool 'x' failed with HTTPStatusError. The server may be unavailable; retry or continue without it.",
		},
		{
			name: "closed connection",
			err:  &transport.Error{Err: net.ErrClosed},
			want: "MCP tool 'x' failed with ClosedResourceError. The server may be unavailable; retry or continue without it.",
		},
		{
			name: "opaque http-layer failure",
			err: &transport.Error{Err: &url.Error{Op: "Post", URL: "https://mcp.example.com/mcp",
				Err: errors.New("http: server gave HTTP response to HTTPS client")}},
			want: "MCP tool 'x' failed with ConnectionError. The server may be unavailable; retry or continue without it.",
		},
		{
			name: "unnamed transport cause reads as the transport",
			err:  &transport.Error{Err: errors.New("proxy connect handshake rejected")},
			want: "MCP tool 'x' failed with TransportError. The server may be unavailable; retry or continue without it.",
		},
		{
			name: "unrecognized errors propagate",
			err:  errors.New("client not initialized"),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := classifyCallFailure("x", tc.err)
			if tc.want == "" {
				if ok {
					t.Fatalf("classifyCallFailure(%v) = %q, want it to propagate", tc.err, got)
				}
				return
			}
			if !ok {
				t.Fatalf("classifyCallFailure(%v) = unclassified, want %q", tc.err, tc.want)
			}
			if got != tc.want {
				t.Fatalf("classifyCallFailure(%v) = %q, want %q", tc.err, got, tc.want)
			}
		})
	}
}
