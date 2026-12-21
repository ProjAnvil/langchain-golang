package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/mark3labs/mcp-go/client/transport"
	"github.com/mark3labs/mcp-go/mcp"
	coremessages "github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/langgraph/graph"
)

// CacheMode controls how LoadTools consults the group's tool listing cache,
// mirroring the upstream list_tools cache_mode parameter. The Go port caches
// by presence (mcp-go surfaces no server TTL hints); upstream's TTL-honoring
// "use" therefore degrades to "serve the cached listing until refreshed".
type CacheMode string

const (
	// CacheModeUse serves the cached listing when present and fetches
	// otherwise (the default).
	CacheModeUse CacheMode = "use"
	// CacheModeRefresh re-fetches the listing and updates the cache.
	CacheModeRefresh CacheMode = "refresh"
	// CacheModeBypass fetches the live listing without reading or updating
	// the cache.
	CacheModeBypass CacheMode = "bypass"
)

// LoadOption configures LoadTools.
type LoadOption func(*loadConfig)

type loadConfig struct {
	cacheMode CacheMode
}

// WithCacheMode overrides the list_tools cache mode (default CacheModeUse).
func WithCacheMode(mode CacheMode) LoadOption {
	return func(c *loadConfig) { c.cacheMode = mode }
}

// toolsCache memoizes one tool listing per server key.
type toolsCache struct {
	mu    sync.Mutex
	tools map[string][]mcp.Tool
}

func (c *toolsCache) get(key string) ([]mcp.Tool, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	tools, ok := c.tools[key]
	return tools, ok
}

func (c *toolsCache) put(key string, tools []mcp.Tool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.tools == nil {
		c.tools = make(map[string][]mcp.Tool)
	}
	c.tools[key] = tools
}

// LoadTools lists tools across every member connection and adapts them to
// coretools.Tool. Names are namespaced {server}_{tool} so identical remote
// tool names stay distinguishable. A listing or adaption failure on any
// server aborts the load with that error.
func (g *ClientGroup) LoadTools(ctx context.Context, opts ...LoadOption) ([]coretools.Tool, error) {
	cfg := loadConfig{cacheMode: CacheModeUse}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	var out []coretools.Tool
	for _, key := range g.ClientNames() {
		tools, err := g.listTools(ctx, key, cfg.cacheMode)
		if err != nil {
			return nil, err
		}
		for _, mt := range tools {
			tool, err := newTool(g.members[key], key, mt, g.elicit, g.requestTimeout)
			if err != nil {
				return nil, err
			}
			out = append(out, tool)
		}
	}
	if out == nil {
		out = []coretools.Tool{}
	}
	return out, nil
}

func (g *ClientGroup) listTools(ctx context.Context, key string, mode CacheMode) ([]mcp.Tool, error) {
	if mode == CacheModeUse {
		if tools, ok := g.cache.get(key); ok {
			return tools, nil
		}
	}
	callCtx := ctx
	if g.requestTimeout > 0 {
		// The adapter's request limit covers list_tools too (#42249); a
		// listing failure still raises — only tool calls are classified.
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(ctx, g.requestTimeout)
		defer cancel()
	}
	result, err := g.members[key].ListTools(callCtx, mcp.ListToolsRequest{})
	if err != nil {
		return nil, fmt.Errorf("mcp: list tools on server %q: %w", key, err)
	}
	if mode != CacheModeBypass {
		g.cache.put(key, result.Tools)
	}
	return result.Tools, nil
}

// Tool is an MCP server tool adapted to coretools.Tool. Invoke calls through
// the mcp-go client, mapping the result per the upstream four quadrants
// (content blocks / structured artifact / error ToolMessage semantics /
// classified call failures) and bridging mid-call input requests to
// LangGraph interrupts.
type Tool struct {
	name        string
	description string
	argsSchema  schema.Schema
	client      Client
	serverKey   string
	remoteName  string
	annotations mcp.ToolAnnotation
	elicit      bool
	// requestTimeout bounds each call; zero means no group-imposed limit
	// (prebuilt-client groups keep the limits their clients were built with).
	requestTimeout time.Duration
}

// newTool adapts one listed MCP tool.
func newTool(cli Client, serverKey string, mt mcp.Tool, elicit bool, requestTimeout time.Duration) (*Tool, error) {
	argsSchema, err := convertInputSchema(mt)
	if err != nil {
		return nil, fmt.Errorf("mcp: tool %q on server %q: %w", mt.Name, serverKey, err)
	}
	return &Tool{
		name:           serverKey + "_" + mt.Name,
		description:    mt.Description,
		argsSchema:     argsSchema,
		client:         cli,
		serverKey:      serverKey,
		remoteName:     mt.Name,
		annotations:    mt.Annotations,
		elicit:         elicit,
		requestTimeout: requestTimeout,
	}, nil
}

// Name returns the namespaced {server}_{tool} name.
func (t *Tool) Name() string { return t.name }

// Description returns the server-provided tool description.
func (t *Tool) Description() string { return t.description }

// ArgsSchema returns the tool's MCP input schema as a JSON Schema map.
func (t *Tool) ArgsSchema() schema.Schema { return t.argsSchema }

// ServerName returns the config key / group member name backing the tool.
func (t *Tool) ServerName() string { return t.serverKey }

// RemoteName returns the tool's un-prefixed name on its MCP server.
func (t *Tool) RemoteName() string { return t.remoteName }

// Annotations returns the server's tool annotations (destructiveHint and
// friends), used by InterruptOnConfigs for HITL gating.
func (t *Tool) Annotations() mcp.ToolAnnotation { return t.annotations }

// Invoke executes the tool on its MCP server.
//
// A call that fails against the group's request limit, loses its connection,
// gets a JSON-RPC error response, or is refused for bad credentials comes
// back as a *callFailure whose text is exactly what the model should read
// (Python's _MCPToolError becoming an error ToolMessage, #42249) — the raw
// error text, which can carry URLs or tokens, never reaches the model. A URL
// elicitation request (only a human can complete it), a configuration error,
// and anything unrecognized still raise. An abandoned call leaves the client
// usable for the next one.
func (t *Tool) Invoke(ctx context.Context, input map[string]any) (coretools.Result, error) {
	req := mcp.CallToolRequest{}
	req.Params.Name = t.remoteName
	req.Params.Arguments = input

	var batch *elicitBatch
	if t.elicit && graph.InterruptSupported(ctx) {
		batch = newElicitBatch()
		ctx = context.WithValue(ctx, elicitBatchKey{}, batch)
	}
	defer func() {
		if batch != nil {
			batch.abort()
		}
	}()

	// The group's request limit (#42249): derived from the caller's context,
	// so the deadline propagates into the transport and the abandoned call
	// unwinds on the server connection as well. callCtx == ctx when no limit
	// is set.
	callCtx := ctx
	if t.requestTimeout > 0 {
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(ctx, t.requestTimeout)
		defer cancel()
	}

	type callOutcome struct {
		result *mcp.CallToolResult
		err    error
	}
	outcomeCh := make(chan callOutcome, 1)
	go func() {
		result, err := t.client.CallTool(callCtx, req)
		outcomeCh <- callOutcome{result: result, err: err}
	}()

	for {
		var arrival <-chan struct{}
		if batch != nil {
			arrival = batch.arrived
		}
		select {
		case outcome := <-outcomeCh:
			if outcome.err != nil {
				if batch != nil && batch.isCanceled() {
					return coretools.Result{}, fmt.Errorf("%w (tool %q)", ErrElicitationCanceled, t.name)
				}
				if msg, ok := classifyCallFailure(t.name, outcome.err); ok {
					return coretools.Result{}, &callFailure{message: msg}
				}
				return coretools.Result{}, fmt.Errorf("mcp: call tool %q: %w", t.name, outcome.err)
			}
			return mapCallResult(t, outcome.result)
		case <-arrival:
			// Requests are waiting: pause for their answers, deliver, and
			// repeat while any request stays unanswered (partial or
			// key-mismatched resumes re-pause with just the missing
			// subset — answers are key-addressed, so this converges
			// without misattributing values).
			for {
				pending := batch.snapshot()
				if len(pending) == 0 {
					break
				}
				responses, err := DecodeElicitationResponses(graph.Interrupt(ctx, elicitInterruptValue(t, pending)))
				if err != nil {
					return coretools.Result{}, err
				}
				if batch.deliver(responses) {
					// A cancel answer abandons the whole call: wait for
					// the in-flight CallTool to unwind (its handlers were
					// released by the cancellation), bounded by ctx, then
					// surface the cancellation.
					select {
					case <-outcomeCh:
					case <-ctx.Done():
					}
					return coretools.Result{}, fmt.Errorf("%w (tool %q)", ErrElicitationCanceled, t.name)
				}
			}
		case <-ctx.Done():
			// The caller (or the run) canceled — that raises, as before;
			// only the group's own limit is classified.
			return coretools.Result{}, ctx.Err()
		case <-callCtx.Done():
			// Same channel as ctx.Done when no limit is set, so this branch
			// is reached only when the group's request limit cut the call
			// off while the caller's context is still live. Return without
			// waiting on outcomeCh: a stalled handler may ignore ctx, and
			// the abandoned goroutine lands in the buffered channel — the
			// client stays usable for the next call (#42249).
			if err := ctx.Err(); err != nil {
				return coretools.Result{}, err
			}
			return coretools.Result{}, &callFailure{message: timeoutFailureMessage(t.name)}
		}
	}
}

// callFailure is a classified MCP call failure returned as the tool's error
// so the tool-error handling (langchain/tools ToolNode, agents
// ToolErrorMiddleware) hands its text to the model as an error ToolMessage
// with status="error" — the Go analog of Python's _MCPToolError wired through
// handle_tool_error (#42249). Error text is exactly the model-readable
// message; raw error detail never rides on it.
type callFailure struct {
	message string
}

func (e *callFailure) Error() string { return e.message }

// classifyCallFailure maps a failed CallTool to the model-readable text, or
// reports false when the failure must keep propagating (a URL elicitation
// request, a configuration error, anything unrecognized). Port of Python's
// _call_failure_message (libs/langchain_v1/langchain/mcp/tools.py, #42249):
// only the failure's type, the JSON-RPC code, or the HTTP status is named,
// since the error text can carry URLs or credentials.
func classifyCallFailure(toolName string, err error) (string, bool) {
	// A URL elicitation request propagates: only a human can complete it.
	var elicitation mcp.URLElicitationRequiredError
	if errors.As(err, &elicitation) {
		return "", false
	}
	// A JSON-RPC error response is named by its code alone.
	if code, ok := jsonRPCErrorCode(err); ok {
		return fmt.Sprintf("MCP tool '%s' failed with JSON-RPC error %d.", toolName, code), true
	}
	// HTTP 401/403 are credentials the server rejects; a retry cannot fix
	// them, so the model is told not to bother.
	if status, ok := refusedHTTPStatus(err); ok {
		return fmt.Sprintf(
			"MCP tool '%s' was refused access by the server (HTTP %d). Retrying will not help.",
			toolName, status), true
	}
	// A caller cancellation is not a server failure.
	if errors.Is(err, context.Canceled) {
		return "", false
	}
	// A client-side limit (the group's request timeout, an HTTP client
	// timeout, a socket deadline) times the call out. Python sees this as
	// fastmcp's MCPError(REQUEST_TIMEOUT); the server-side -32001 code is
	// not observable here (mcp-go discards unknown JSON-RPC codes), so the
	// deadline is what classifies it.
	if timedOut(err) {
		return timeoutFailureMessage(toolName), true
	}
	// Transport failures name their type and the possibility the server is
	// gone; the model can retry or move on.
	if name, ok := transportFailureType(err); ok {
		return fmt.Sprintf(
			"MCP tool '%s' failed with %s. The server may be unavailable; retry or continue without it.",
			toolName, name), true
	}
	// Configuration errors (a stdio command that does not exist) and
	// anything unrecognized keep raising.
	return "", false
}

// timeoutFailureMessage is the model-readable text for a call that hit the
// client's request limit (Python's REQUEST_TIMEOUT branch, #42249): the call
// may still be running server-side, so a retry may repeat its work.
func timeoutFailureMessage(toolName string) string {
	return fmt.Sprintf(
		"MCP tool '%s' timed out. It may still be running on the server, so retrying may repeat its work.",
		toolName)
}

// jsonRPCErrorCode recovers the JSON-RPC error code mcp-go mapped onto a
// sentinel or typed error (mcp/errors.go JSONRPCErrorDetails.AsError).
// mcp-go v1.1.0 discards any other code — REQUEST_TIMEOUT (-32001) and
// CONNECTION_CLOSED (-32803) among them, the two extra codes Python's
// _call_failure_message special-cases — leaving a plain error whose only
// content is the server's message text; those propagate (the timeout case is
// covered by the deadline detection in classifyCallFailure).
func jsonRPCErrorCode(err error) (int, bool) {
	for _, coded := range []struct {
		code     int
		sentinel error
	}{
		{mcp.PARSE_ERROR, mcp.ErrParseError},
		{mcp.INVALID_REQUEST, mcp.ErrInvalidRequest},
		{mcp.METHOD_NOT_FOUND, mcp.ErrMethodNotFound},
		{mcp.INVALID_PARAMS, mcp.ErrInvalidParams},
		{mcp.INTERNAL_ERROR, mcp.ErrInternalError},
		{mcp.REQUEST_INTERRUPTED, mcp.ErrRequestInterrupted},
		{mcp.RESOURCE_NOT_FOUND, mcp.ErrResourceNotFound},
	} {
		if errors.Is(err, coded.sentinel) {
			return coded.code, true
		}
	}
	var headerMismatch mcp.HeaderMismatchError
	if errors.As(err, &headerMismatch) {
		return mcp.HEADER_MISMATCH, true
	}
	return 0, false
}

// statusErrorPattern matches the status-bearing message the mcp-go HTTP
// transports raise for non-200 replies (client/transport/streamable_http.go:
// "request failed with status %d: %s").
var statusErrorPattern = regexp.MustCompile(`request failed with status (\d{3})`)

// refusedHTTPStatus reports the HTTP status for credentials the server
// rejected (Python's httpx2.HTTPStatusError with status in {401, 403}),
// without exposing the reply body the error text may carry.
func refusedHTTPStatus(err error) (int, bool) {
	var authz *transport.AuthorizationRequiredError
	if errors.As(err, &authz) {
		// A 401 without an OAuth handler surfaces as this typed error.
		return http.StatusUnauthorized, true
	}
	var terr *transport.Error
	if !errors.As(err, &terr) {
		return 0, false
	}
	if match := statusErrorPattern.FindStringSubmatch(terr.Error()); match != nil {
		status, convErr := strconv.Atoi(match[1])
		if convErr == nil && (status == http.StatusUnauthorized || status == http.StatusForbidden) {
			return status, true
		}
	}
	return 0, false
}

// timedOut reports whether the failure is a deadline: the context deadline
// (the group's request limit), a socket deadline, or an HTTP client timeout.
func timedOut(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, os.ErrDeadlineExceeded) {
		return true
	}
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

// transportFailureType names a failure to reach the server or keep the
// connection to it (Python's _TRANSPORT_FAILURES: connection errors, closed
// resources, timeouts, end of stream), or reports false for anything else so
// it keeps propagating. Only errors the mcp-go transport raised (wrapped in
// transport.Error) are considered: a transport failure names its type, never
// its text.
func transportFailureType(err error) (string, bool) {
	var terr *transport.Error
	if !errors.As(err, &terr) || terr.Err == nil {
		return "", false
	}
	switch {
	case errors.Is(err, syscall.ECONNREFUSED),
		errors.Is(err, syscall.ECONNRESET),
		errors.Is(err, syscall.ECONNABORTED),
		errors.Is(err, syscall.EPIPE),
		errors.Is(err, syscall.ENETUNREACH),
		errors.Is(err, syscall.EHOSTUNREACH):
		return "ConnectionError", true
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		// anyio.EndOfStream upstream: the stream ended mid-conversation.
		return "EndOfStream", true
	case errors.Is(err, net.ErrClosed),
		errors.Is(err, io.ErrClosedPipe),
		errors.Is(err, os.ErrClosed),
		errors.Is(err, transport.ErrTransportClosed):
		// anyio.ClosedResourceError upstream: the connection was closed.
		return "ClosedResourceError", true
	}
	var urlErr *url.Error
	if errors.As(err, &urlErr) {
		// A remaining HTTP-layer failure (e.g. an HTTPS endpoint answered
		// with plain HTTP) is connection-shaped to the model.
		return "ConnectionError", true
	}
	if match := statusErrorPattern.FindStringSubmatch(terr.Error()); match != nil {
		// Another HTTP status: Python names httpx2.HTTPStatusError.
		return "HTTPStatusError", true
	}
	// Any other transport-level failure names its Go error type the way
	// Python names the exception class (type(failure).__name__).
	return goTypeName(terr.Err), true
}

// goTypeName renders an error's Go type the way Python renders
// type(failure).__name__: pointer and package qualifiers stripped
// (*net.OpError reads as OpError). Go's anonymous wrappers (errorString,
// wrapError) carry no meaningful name and read as the transport failure they
// are wrapped in.
func goTypeName(err error) string {
	name := fmt.Sprintf("%T", err)
	name = strings.TrimPrefix(name, "*")
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		name = name[i+1:]
	}
	if i := strings.IndexByte(name, '.'); i >= 0 {
		name = name[i+1:]
	}
	if name == "errorString" || name == "wrapError" {
		return "TransportError"
	}
	return name
}

// ToolError is returned when the server reports isError=true. The server's
// own message is preserved so a HandleToolErrors policy (langchain/tools)
// can render it into the error ToolMessage the model reads and retries on.
type ToolError struct {
	// Message is the server-provided error text.
	Message string
	// ToolName is the namespaced tool that failed.
	ToolName string
}

// Error renders the failure as "mcp tool <tool> failed: <server message>".
func (e *ToolError) Error() string {
	return fmt.Sprintf("mcp tool %s failed: %s", e.ToolName, e.Message)
}

// mapCallResult maps one CallToolResult to the core Result contract.
func mapCallResult(t *Tool, result *mcp.CallToolResult) (coretools.Result, error) {
	if result.IsError {
		return coretools.Result{}, &ToolError{
			Message:  contentText(result.Content),
			ToolName: t.name,
		}
	}
	var texts []string
	var blocks []coremessages.ContentBlock
	for _, content := range result.Content {
		switch c := content.(type) {
		case mcp.TextContent:
			texts = append(texts, c.Text)
		case mcp.ImageContent:
			blocks = append(blocks, coremessages.ImageBlock{
				MimeType: c.MIMEType,
				Base64:   c.Data,
			})
		case mcp.AudioContent:
			blocks = append(blocks, coremessages.AudioBlock{
				MimeType: c.MIMEType,
				Base64:   c.Data,
			})
		case mcp.EmbeddedResource:
			if blob, ok := c.Resource.(*mcp.BlobResourceContents); ok && blob.MIMEType != "" {
				// A blob resource is the MCP "file" content: carried as a
				// standardized file block.
				blocks = append(blocks, coremessages.FileBlock{
					MimeType: blob.MIMEType,
					Base64:   blob.Blob,
				})
			}
		}
	}
	out := coretools.Result{Content: strings.Join(texts, "\n")}
	if result.StructuredContent != nil || len(blocks) > 0 {
		out.Artifact = &ToolArtifact{
			StructuredContent: result.StructuredContent,
			ContentBlocks:     blocks,
		}
	}
	return out, nil
}

// contentText concatenates the text parts of an MCP content list.
func contentText(contents []mcp.Content) string {
	var texts []string
	for _, content := range contents {
		if text, ok := content.(mcp.TextContent); ok {
			texts = append(texts, text.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// convertInputSchema round-trips the MCP input schema into a JSON Schema
// map, preserving $defs/required/additionalProperties and the property order
// the server declared.
func convertInputSchema(mt mcp.Tool) (schema.Schema, error) {
	if len(mt.RawInputSchema) > 0 {
		var out schema.Schema
		if err := json.Unmarshal(mt.RawInputSchema, &out); err != nil {
			return nil, fmt.Errorf("decode raw input schema: %w", err)
		}
		if out == nil {
			out = schema.Schema{}
		}
		return out, nil
	}
	raw, err := json.Marshal(mt.InputSchema)
	if err != nil {
		return nil, fmt.Errorf("encode input schema: %w", err)
	}
	var out schema.Schema
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("decode input schema: %w", err)
	}
	if out == nil {
		out = schema.Schema{}
	}
	return out, nil
}
