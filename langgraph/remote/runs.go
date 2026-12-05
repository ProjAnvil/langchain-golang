// Package remote ports the LangGraph SDK runs client and the strict_resume
// run option (langgraph-sdk 0.4.15, #9599). It talks to an Agent Server over
// HTTP; no server implementation is included.
package remote

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
)

// RunCreate is the body sent to create, stream, or wait on a run. Fields
// mirror langgraph_sdk.schema.RunCreate. StrictResume uses a pointer so an
// unset option is omitted from the wire payload, matching Python's
// `payload = {k: v for k, v in payload.items() if v is not None}`.
type RunCreate struct {
	Input        any            `json:"input,omitempty"`
	Command      map[string]any `json:"command,omitempty"`
	AssistantID  string         `json:"assistant_id,omitempty"`
	Durability   string         `json:"durability,omitempty"`
	StreamModes  []string       `json:"stream_mode,omitempty"`
	StrictResume *bool          `json:"strict_resume,omitempty"`
	Metadata     map[string]any `json:"metadata,omitempty"`
	Context      map[string]any `json:"context,omitempty"`
	Config       map[string]any `json:"config,omitempty"`
	CheckpointID string         `json:"checkpoint_id,omitempty"`
	Extra        map[string]any `json:"-"`
}

// Run is the minimal shape returned by a background run creation.
type Run struct {
	RunID string         `json:"run_id"`
	Raw   map[string]any `json:"-"`
}

// StreamEvent is one server-sent event from a streamed run.
type StreamEvent struct {
	Event string
	Data  []byte
}

// RunsClient posts run requests to an Agent Server.
type RunsClient struct {
	BaseURL    string
	HTTPClient *http.Client
}

// NewRunsClient creates a client. A nil HTTPClient uses http.DefaultClient.
func NewRunsClient(baseURL string, client *http.Client) *RunsClient {
	return RunsClientPtr(baseURL, client)
}

// RunsClientPtr returns a pointer to a configured client. Kept separate from
// NewRunsClient so callers can use either value or pointer style.
func RunsClientPtr(baseURL string, client *http.Client) *RunsClient {
	if client == nil {
		client = http.DefaultClient
	}
	return &RunsClient{BaseURL: strings.TrimRight(baseURL, "/"), HTTPClient: client}
}

// Create starts a background run on threadID. An empty threadID posts to
// /runs, matching Python's RunsClient.create.
func (c *RunsClient) Create(ctx context.Context, threadID string, req RunCreate) (Run, error) {
	path := "/runs"
	if threadID != "" {
		path = "/threads/" + url.PathEscape(threadID) + "/runs"
	}
	var run Run
	body, err := c.post(ctx, path, req)
	if err != nil {
		return run, err
	}
	if err := json.Unmarshal(body, &run); err != nil {
		return run, fmt.Errorf("remote: decode run response: %w", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(body, &raw); err == nil {
		run.Raw = raw
	}
	return run, nil
}

// Wait creates a run and waits for its final state.
func (c *RunsClient) Wait(ctx context.Context, threadID string, req RunCreate) (map[string]any, error) {
	path := c.runPath(threadID, "/runs/wait")
	body, err := c.post(ctx, path, req)
	if err != nil {
		return nil, err
	}
	var state map[string]any
	if err := json.Unmarshal(body, &state); err != nil {
		return nil, fmt.Errorf("remote: decode wait response: %w", err)
	}
	return state, nil
}

// Stream creates a run and streams server-sent events. The channel closes
// when the response ends or the context is cancelled.
func (c *RunsClient) Stream(ctx context.Context, threadID string, req RunCreate) (<-chan StreamEvent, error) {
	path := c.runPath(threadID, "/runs/stream")
	resp, err := c.postRaw(ctx, path, req)
	if err != nil {
		return nil, err
	}
	out := make(chan StreamEvent)
	go func() {
		defer close(out)
		defer func() { _ = resp.Body.Close() }()
		scanner := bufio.NewScanner(resp.Body)
		var event string
		for scanner.Scan() {
			line := strings.TrimRight(scanner.Text(), "\r")
			switch {
			case line == "":
				continue
			case strings.HasPrefix(line, "event:"):
				event = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
			case strings.HasPrefix(line, "data:"):
				data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
				select {
				case out <- StreamEvent{Event: event, Data: []byte(data)}:
				case <-ctx.Done():
					return
				}
			}
		}
	}()
	return out, nil
}

func (c *RunsClient) runPath(threadID, suffix string) string {
	if threadID == "" {
		return suffix
	}
	return "/threads/" + url.PathEscape(threadID) + suffix
}

func (c *RunsClient) post(ctx context.Context, path string, req RunCreate) ([]byte, error) {
	resp, err := c.postRaw(ctx, path, req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("remote: read %s response: %w", path, err)
	}
	return body, nil
}

func (c *RunsClient) postRaw(ctx context.Context, path string, req RunCreate) (*http.Response, error) {
	payload, err := json.Marshal(withExtra(req))
	if err != nil {
		return nil, fmt.Errorf("remote: encode run request: %w", err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+path, bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("remote: build run request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTPClient.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("remote: post %s: %w", path, err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		defer func() { _ = resp.Body.Close() }()
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("remote: post %s returned %s: %s", path, resp.Status, string(body))
	}
	return resp, nil
}

// withExtra flattens Extra keys into the wire body. Unknown run fields are
// forwarded so newer servers stay usable without a client upgrade.
func withExtra(req RunCreate) map[string]any {
	body, _ := json.Marshal(req)
	out := map[string]any{}
	_ = json.Unmarshal(body, &out)
	for k, v := range req.Extra {
		out[k] = v
	}
	return out
}
