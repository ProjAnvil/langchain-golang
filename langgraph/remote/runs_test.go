package remote

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

// Mirrors libs/sdk-py/tests/test_runs_client.py
// test_runs_send_strict_resume_only_when_set: create, stream, and wait must
// carry strict_resume only when the caller sets it (#9599).
func TestRunsSendStrictResumeOnlyWhenSet(t *testing.T) {
	resume := true
	noResume := false
	for _, method := range []string{"create", "stream", "wait"} {
		for _, tc := range []struct {
			name string
			flag *bool
		}{
			{"opted-in", &resume},
			{"explicit-false", &noResume},
			{"default", nil},
		} {
			t.Run(method+"/"+tc.name, func(t *testing.T) {
				var payload map[string]any
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body, err := io.ReadAll(r.Body)
					if err != nil {
						t.Errorf("read request: %v", err)
					}
					if err := json.Unmarshal(body, &payload); err != nil {
						t.Errorf("decode request: %v", err)
					}
					if r.URL.Path == "/threads/t1/runs/stream" {
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = io.WriteString(w, "event: end\ndata: null\n\n")
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, `{"run_id":"r1"}`)
				}))
				defer server.Close()

				client := NewRunsClient(server.URL, nil)
				req := RunCreate{
					Command:      map[string]any{"resume": map[string]any{"00000000000000000000000000000000": "yes"}},
					StrictResume: tc.flag,
				}
				ctx := t.Context()
				var err error
				switch method {
				case "create":
					_, err = client.Create(ctx, "t1", req)
				case "wait":
					_, err = client.Wait(ctx, "t1", req)
				case "stream":
					events, streamErr := client.Stream(ctx, "t1", req)
					if streamErr != nil {
						t.Fatalf("Stream() error = %v", streamErr)
					}
					for range events {
					}
				}
				if err != nil {
					t.Fatalf("%s() error = %v", method, err)
				}
				got, present := payload["strict_resume"]
				if tc.flag == nil {
					if present {
						t.Fatalf("strict_resume present with default: %v", got)
					}
					return
				}
				if !present || got != *tc.flag {
					t.Fatalf("strict_resume = %v (present=%t), want %t", got, present, *tc.flag)
				}
			})
		}
	}
}

func TestRunsClientUsesRunEndpoints(t *testing.T) {
	var paths []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.EscapedPath())
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"run_id":"r1"}`)
	}))
	defer server.Close()

	client := NewRunsClient(server.URL, nil)
	if _, err := client.Create(t.Context(), "", RunCreate{}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	if _, err := client.Wait(t.Context(), "thread/a", RunCreate{}); err != nil {
		t.Fatalf("Wait() error = %v", err)
	}
	events, err := client.Stream(t.Context(), "thread/a", RunCreate{})
	if err != nil {
		t.Fatalf("Stream() error = %v", err)
	}
	for range events {
	}
	want := []string{
		"/runs",
		"/threads/thread%2Fa/runs/wait",
		"/threads/thread%2Fa/runs/stream",
	}
	for i, path := range want {
		if paths[i] != path {
			t.Errorf("path[%d] = %q, want %q", i, paths[i], path)
		}
	}
}

func TestRunsClientForwardsExtraFields(t *testing.T) {
	var payload map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
		}
		if err := json.Unmarshal(body, &payload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"run_id":"r1"}`)
	}))
	defer server.Close()

	client := NewRunsClient(server.URL, nil)
	_, err := client.Create(t.Context(), "t1", RunCreate{
		Extra: map[string]any{"future_field": "kept"},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	if payload["future_field"] != "kept" {
		t.Fatalf("extra field = %v, want kept", payload["future_field"])
	}
}
