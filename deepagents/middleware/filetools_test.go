package middleware

import (
	"context"
	"errors"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/projanvil/langchain-golang/core/schema"
	coretools "github.com/projanvil/langchain-golang/core/tools"
	"github.com/projanvil/langchain-golang/deepagents/backends"
	"github.com/projanvil/langchain-golang/langgraph/channels"
	"github.com/projanvil/langchain-golang/langgraph/types"
)

// --- Test helpers -----------------------------------------------------

// meta builds a utf-8 FileMeta for seeding state views.
func meta(content string) backends.FileMeta {
	return backends.FileMeta{Content: content, Encoding: "utf-8"}
}

// newTempFilesystemBackend builds a FilesystemBackend rooted at a fresh temp
// directory (a Deleter, so the delete tool registers).
func newTempFilesystemBackend(t *testing.T) *backends.FilesystemBackend {
	t.Helper()
	backend, err := backends.NewFilesystemBackend(t.TempDir())
	if err != nil {
		t.Fatalf("NewFilesystemBackend: %v", err)
	}
	return backend
}

// stateCtx builds a context carrying a StateView over files, standing in for
// the injection FilesystemMiddleware.WrapToolCall performs around real calls.
func stateCtx(files map[string]backends.FileMeta) context.Context {
	return backends.WithStateView(context.Background(), backends.NewStateView(files))
}

func mustNewFilesystemMiddleware(t *testing.T, backend backends.Backend, rules ...backends.PermissionRule) *FilesystemMiddleware {
	t.Helper()
	m, err := NewFilesystemMiddleware(backend, rules...)
	if err != nil {
		t.Fatalf("NewFilesystemMiddleware: %v", err)
	}
	return m
}

func fileToolByName(t *testing.T, m *FilesystemMiddleware, name string) coretools.Tool {
	t.Helper()
	for _, tool := range m.Tools {
		if tool.Name() == name {
			return tool
		}
	}
	t.Fatalf("tool %q not registered; have %d tools", name, len(m.Tools))
	return nil
}

// invokeFileTool runs a tool and enforces the port-wide contract that a
// filesystem tool never fails the run: every outcome, including backend
// errors, arrives as (Result, nil).
func invokeFileTool(t *testing.T, ctx context.Context, m *FilesystemMiddleware, name string, args map[string]any) coretools.Result {
	t.Helper()
	tool := fileToolByName(t, m, name)
	res, err := tool.Invoke(ctx, args)
	if err != nil {
		// The core schema validation layer rejects malformed calls before the
		// tool body runs (Python pydantic parity); surface the error text the
		// way the tool node's default conversion would.
		return coretools.Result{Content: "Error: " + err.Error()}
	}
	return res
}

// recordingBackend wraps a Backend and counts calls per operation so tests
// can assert the deny gate short-circuits before the backend is touched.
// It deliberately does not implement Deleter.
type recordingBackend struct {
	inner     backends.Backend
	calls     map[string]int
	globPath  string
	grepPath  string
	grepMax   int
	grepGlobs string
}

func newRecordingBackend(inner backends.Backend) *recordingBackend {
	return &recordingBackend{inner: inner, calls: map[string]int{}}
}

func (r *recordingBackend) Ls(ctx context.Context, path string) (backends.LsResult, error) {
	r.calls["ls"]++
	return r.inner.Ls(ctx, path)
}

func (r *recordingBackend) Read(ctx context.Context, path string, offset, limit int) (backends.ReadResult, error) {
	r.calls["read"]++
	return r.inner.Read(ctx, path, offset, limit)
}

func (r *recordingBackend) Write(ctx context.Context, path string, content string) (backends.WriteResult, error) {
	r.calls["write"]++
	return r.inner.Write(ctx, path, content)
}

func (r *recordingBackend) Edit(ctx context.Context, path string, oldString, newString string, replaceAll bool) (backends.EditResult, error) {
	r.calls["edit"]++
	return r.inner.Edit(ctx, path, oldString, newString, replaceAll)
}

func (r *recordingBackend) Glob(ctx context.Context, path string, pattern string) (backends.GlobResult, error) {
	r.calls["glob"]++
	r.globPath = path
	return r.inner.Glob(ctx, path, pattern)
}

func (r *recordingBackend) Grep(ctx context.Context, pattern string, path string, glob string, maxCount int) (backends.GrepResult, error) {
	r.calls["grep"]++
	r.grepPath = path
	r.grepMax = maxCount
	r.grepGlobs = glob
	return r.inner.Grep(ctx, pattern, path, glob, maxCount)
}

// Delete delegates to the inner backend's Deleter implementation so the
// recordingBackend satisfies backends.Deleter and the delete tool registers.
func (r *recordingBackend) Delete(ctx context.Context, path string) (backends.DeleteResult, error) {
	r.calls["delete"]++
	return r.inner.(backends.Deleter).Delete(ctx, path)
}

// blockingBackend blocks every operation until the context deadline fires,
// standing in for a runaway backend in the timeout tests.
type blockingBackend struct{}

func (b *blockingBackend) block(ctx context.Context) error {
	<-ctx.Done()
	return ctx.Err()
}

func (b *blockingBackend) Ls(ctx context.Context, path string) (backends.LsResult, error) {
	return backends.LsResult{}, b.block(ctx)
}

func (b *blockingBackend) Read(ctx context.Context, path string, offset, limit int) (backends.ReadResult, error) {
	return backends.ReadResult{}, b.block(ctx)
}

func (b *blockingBackend) Write(ctx context.Context, path string, content string) (backends.WriteResult, error) {
	return backends.WriteResult{}, b.block(ctx)
}

func (b *blockingBackend) Edit(ctx context.Context, path string, oldString, newString string, replaceAll bool) (backends.EditResult, error) {
	return backends.EditResult{}, b.block(ctx)
}

func (b *blockingBackend) Glob(ctx context.Context, path string, pattern string) (backends.GlobResult, error) {
	return backends.GlobResult{}, b.block(ctx)
}

func (b *blockingBackend) Grep(ctx context.Context, pattern string, path string, glob string, maxCount int) (backends.GrepResult, error) {
	return backends.GrepResult{}, b.block(ctx)
}

// overrideFileToolTimeouts swaps the package-level glob/grep deadlines for the
// duration of one test and restores them on cleanup.
func overrideFileToolTimeouts(t *testing.T, glob, grep time.Duration) {
	t.Helper()
	oldGlob, oldGrep := fsGlobTimeout, fsGrepTimeout
	fsGlobTimeout, fsGrepTimeout = glob, grep
	t.Cleanup(func() { fsGlobTimeout, fsGrepTimeout = oldGlob, oldGrep })
}

// filesArtifact extracts the Command artifact's files update — the view's
// full post-mutation snapshot, wrapped in a channels.Overwrite marker (the
// files channel commits snapshots as replacements; see filesCommand) —
// failing when the artifact is missing, unmarked, or malformed.
func filesArtifact(t *testing.T, res coretools.Result) map[string]backends.FileMeta {
	t.Helper()
	cmd, ok := res.Artifact.(*types.Command)
	if !ok {
		t.Fatalf("Artifact = %#v; want *types.Command", res.Artifact)
	}
	inner, isOverwrite := channels.AsOverwrite(cmd.Update["files"])
	if !isOverwrite {
		t.Fatalf("Command.Update[files] = %#v; want a channels.Overwrite-wrapped snapshot", cmd.Update["files"])
	}
	files, ok := inner.(map[string]backends.FileMeta)
	if !ok {
		t.Fatalf("Command.Update[files] inner value = %#v; want map[string]backends.FileMeta", inner)
	}
	return files
}

var denyLockedWrites = backends.PermissionRule{
	Operations: []string{"write"},
	Paths:      []string{"/locked/**"},
	Mode:       backends.PermissionDeny,
}

var denySecretsRead = backends.PermissionRule{
	Operations: []string{"read"},
	Paths:      []string{"/secret/**"},
	Mode:       backends.PermissionDeny,
}

// --- ls ---------------------------------------------------------------

func TestLsTool(t *testing.T) {
	seed := map[string]backends.FileMeta{
		"/a.txt":     meta("x"),
		"/sub/c.txt": meta("y"),
	}
	tests := []struct {
		name       string
		backend    backends.Backend
		ctxFiles   map[string]backends.FileMeta
		args       map[string]any
		want       string
		wantNoCall bool // deny rows must not reach the backend
	}{
		{
			name:     "lists root entries as python list",
			backend:  backends.NewStateBackend(),
			ctxFiles: seed,
			args:     map[string]any{"path": "/"},
			want:     "['/a.txt', '/sub/']",
		},
		{
			// Task 5 review handoff: ls drops entries under read-denied rules
			// after the backend call (UP filesystem.py:2183-2185), the same
			// readDenied post-filter family glob/grep use.
			name:     "read-denied entries are dropped from the listing",
			backend:  backends.NewStateBackend(),
			ctxFiles: map[string]backends.FileMeta{"/a.txt": meta("x"), "/secret/k.txt": meta("y")},
			args:     map[string]any{"path": "/"},
			want:     "['/a.txt']",
		},
		{
			name:     "empty directory reports no files found",
			backend:  backends.NewStateBackend(),
			ctxFiles: seed,
			args:     map[string]any{"path": "/empty"},
			want:     "No files found",
		},
		{
			name:     "relative path is normalized before listing",
			backend:  backends.NewStateBackend(),
			ctxFiles: map[string]backends.FileMeta{"/dir/a.txt": meta("x")},
			args:     map[string]any{"path": "dir"},
			want:     "['/dir/a.txt']",
		},
		{
			name:     "missing directory on filesystem backend",
			backend:  newTempFilesystemBackend(t),
			ctxFiles: nil,
			args:     map[string]any{"path": "/nope"},
			want:     "Error: Path '/nope': path_not_found",
		},
		{
			name:       "deny gate blocks the backend call",
			backend:    newRecordingBackend(backends.NewStateBackend()),
			ctxFiles:   map[string]backends.FileMeta{"/secret/a.txt": meta("x")},
			args:       map[string]any{"path": "/secret"},
			want:       "Error: permission denied for read on /secret",
			wantNoCall: true,
		},
		{
			name:     "path traversal is rejected",
			backend:  backends.NewStateBackend(),
			ctxFiles: seed,
			args:     map[string]any{"path": "../etc"},
			want:     "Error: Path traversal not allowed: ../etc",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec, isRec := tt.backend.(*recordingBackend)
			m := mustNewFilesystemMiddleware(t, tt.backend, denySecretsRead)
			res := invokeFileTool(t, stateCtx(tt.ctxFiles), m, "ls", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if res.Artifact != nil {
				t.Fatalf("ls is read-only; Artifact = %#v, want nil", res.Artifact)
			}
			if isRec && tt.wantNoCall && rec.calls["ls"] != 0 {
				t.Fatalf("backend Ls called %d times under deny; want 0", rec.calls["ls"])
			}
		})
	}
}

// --- read_file ----------------------------------------------------------

func TestReadFileTool(t *testing.T) {
	files := map[string]backends.FileMeta{"/a.txt": meta("alpha\nbeta\n")}
	tests := []struct {
		name     string
		ctxFiles map[string]backends.FileMeta
		args     map[string]any
		want     string
	}{
		{
			name:     "whole file with header",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt"},
			want:     "@@ lines 1-2 of 2 @@\nalpha\nbeta",
		},
		{
			name:     "first page carries next offset",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt", "offset": 0, "limit": 1},
			want:     "@@ lines 1-1 of 2 | next offset 1 @@\nalpha",
		},
		{
			name:     "resuming at offset 1 reaches EOF",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt", "offset": 1},
			want:     "@@ lines 2-2 of 2 @@\nbeta",
		},
		{
			name:     "negative offset reads from line 1 with a notice",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt", "offset": -5},
			want:     "[Requested offset -5 is before the start of the file; read from line 1 instead.]\n@@ lines 1-2 of 2 @@\nalpha\nbeta",
		},
		{
			name:     "missing file",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/missing.txt"},
			want:     "Error: File '/missing.txt' not found",
		},
		{
			name:     "empty file returns the system reminder",
			ctxFiles: map[string]backends.FileMeta{"/empty.txt": meta("")},
			args:     map[string]any{"file_path": "/empty.txt"},
			want:     "System reminder: File exists but has empty contents",
		},
		{
			name:     "offset beyond EOF",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt", "offset": 9},
			want:     "Error: Line offset 9 exceeds file length (2 lines)",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
			res := invokeFileTool(t, stateCtx(tt.ctxFiles), m, "read_file", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if res.Artifact != nil {
				t.Fatalf("read_file is read-only; Artifact = %#v, want nil", res.Artifact)
			}
		})
	}
}

func TestReadFileToolDenyGate(t *testing.T) {
	rec := newRecordingBackend(backends.NewStateBackend())
	m := mustNewFilesystemMiddleware(t, rec, denySecretsRead)
	res := invokeFileTool(t, stateCtx(map[string]backends.FileMeta{"/secret/a.txt": meta("x")}), m,
		"read_file", map[string]any{"file_path": "/secret/a.txt"})
	want := "Error: permission denied for read on /secret/a.txt"
	if res.Content != want {
		t.Fatalf("Content = %q, want %q", res.Content, want)
	}
	if rec.calls["read"] != 0 {
		t.Fatalf("backend Read called %d times under deny; want 0", rec.calls["read"])
	}
}

// --- write_file ---------------------------------------------------------

func TestWriteFileTool(t *testing.T) {
	t.Run("writes on state backend return updated file and files artifact", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(nil), m, "write_file",
			map[string]any{"file_path": "/a.txt", "content": "hi"})
		if want := "Updated file /a.txt"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		files := filesArtifact(t, res)
		if len(files) != 1 || files["/a.txt"].Content != "hi" {
			t.Fatalf("files artifact = %#v, want snapshot with one entry /a.txt with content \"hi\"", files)
		}
	})

	t.Run("writes on filesystem backend return no artifact", func(t *testing.T) {
		backend := newTempFilesystemBackend(t)
		m := mustNewFilesystemMiddleware(t, backend)
		res := invokeFileTool(t, context.Background(), m, "write_file",
			map[string]any{"file_path": "/a.txt", "content": "hi"})
		if want := "Updated file /a.txt"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if res.Artifact != nil {
			t.Fatalf("Artifact = %#v; want nil without a state view in context", res.Artifact)
		}
	})

	t.Run("deny gate blocks the backend call", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec, denyLockedWrites)
		res := invokeFileTool(t, stateCtx(nil), m, "write_file",
			map[string]any{"file_path": "/locked/a.txt", "content": "x"})
		want := "Error: permission denied for write on /locked/a.txt"
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if rec.calls["write"] != 0 {
			t.Fatalf("backend Write called %d times under deny; want 0", rec.calls["write"])
		}
		if res.Artifact != nil {
			t.Fatalf("Artifact = %#v under deny; want nil", res.Artifact)
		}
	})

	t.Run("deny rule matches the normalized path when the model sends a relative one", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec, denyLockedWrites)
		res := invokeFileTool(t, stateCtx(nil), m, "write_file",
			map[string]any{"file_path": "locked/a.txt", "content": "x"})
		want := "Error: permission denied for write on /locked/a.txt"
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if rec.calls["write"] != 0 {
			t.Fatalf("backend Write called %d times under deny; want 0", rec.calls["write"])
		}
	})

	t.Run("path traversal is rejected", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(nil), m, "write_file",
			map[string]any{"file_path": "../etc/passwd", "content": "x"})
		want := "Error: Path traversal not allowed: ../etc/passwd"
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("interrupt mode falls through as allow at the tool gate", func(t *testing.T) {
		interrupt := backends.PermissionRule{
			Operations: []string{"write"},
			Paths:      []string{"/**"},
			Mode:       backends.PermissionInterrupt,
		}
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), interrupt)
		res := invokeFileTool(t, stateCtx(nil), m, "write_file",
			map[string]any{"file_path": "/a.txt", "content": "hi"})
		if want := "Updated file /a.txt"; res.Content != want {
			t.Fatalf("Content = %q, want %q (interrupt gating is owned by the HITL middleware; the tool gate treats interrupt as allow)", res.Content, want)
		}
	})
}

// --- edit_file ------------------------------------------------------------

func TestEditFileTool(t *testing.T) {
	files := map[string]backends.FileMeta{"/a.txt": meta("foo bar\n")}
	tests := []struct {
		name         string
		ctxFiles     map[string]backends.FileMeta
		args         map[string]any
		want         string
		wantArtifact bool
	}{
		{
			name:         "single replacement",
			ctxFiles:     files,
			args:         map[string]any{"file_path": "/a.txt", "old_string": "foo", "new_string": "baz"},
			want:         "Successfully replaced 1 instance(s) of the string in '/a.txt'",
			wantArtifact: true,
		},
		{
			name:         "replace_all",
			ctxFiles:     map[string]backends.FileMeta{"/a.txt": meta("foo foo\n")},
			args:         map[string]any{"file_path": "/a.txt", "old_string": "foo", "new_string": "bar", "replace_all": true},
			want:         "Successfully replaced 2 instance(s) of the string in '/a.txt'",
			wantArtifact: true,
		},
		{
			name:     "string not found",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/a.txt", "old_string": "zzz", "new_string": "y"},
			want:     "Error: String not found in file: 'zzz'",
		},
		{
			name:     "ambiguous without replace_all",
			ctxFiles: map[string]backends.FileMeta{"/a.txt": meta("foo foo\n")},
			args:     map[string]any{"file_path": "/a.txt", "old_string": "foo", "new_string": "bar"},
			want:     "Error: String 'foo' appears 2 times in file. Use replace_all=True to replace all instances, or provide a more specific string with surrounding context.",
		},
		{
			name:     "missing file",
			ctxFiles: files,
			args:     map[string]any{"file_path": "/missing.txt", "old_string": "a", "new_string": "b"},
			want:     "Error: File '/missing.txt' not found",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
			res := invokeFileTool(t, stateCtx(tt.ctxFiles), m, "edit_file", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if tt.wantArtifact && res.Artifact == nil {
				t.Fatalf("Artifact = nil; want files Command for a mutating tool")
			}
			if !tt.wantArtifact && res.Artifact != nil {
				t.Fatalf("Artifact = %#v; want nil on error path", res.Artifact)
			}
		})
	}

	t.Run("deny gate blocks the backend call", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec, denyLockedWrites)
		res := invokeFileTool(t, stateCtx(nil), m, "edit_file",
			map[string]any{"file_path": "/locked/a.txt", "old_string": "a", "new_string": "b"})
		want := "Error: permission denied for write on /locked/a.txt"
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if rec.calls["edit"] != 0 {
			t.Fatalf("backend Edit called %d times under deny; want 0", rec.calls["edit"])
		}
	})
}

// --- delete -----------------------------------------------------------------

func TestDeleteTool(t *testing.T) {
	files := map[string]backends.FileMeta{"/a.txt": meta("x"), "/b/c.txt": meta("y")}

	t.Run("deletes by file_path argument and returns a deletion artifact", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(files), m, "delete", map[string]any{"file_path": "/a.txt"})
		if want := "Deleted /a.txt"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		snapshot := filesArtifact(t, res)
		if _, ok := snapshot["/a.txt"]; ok {
			t.Fatalf("files artifact = %#v; want /a.txt absent from the post-delete snapshot", snapshot)
		}
		// The artifact is the FULL post-mutation snapshot, so the surviving
		// seeded file is still present.
		if len(snapshot) != 1 || snapshot["/b/c.txt"].Content != "y" {
			t.Fatalf("files artifact = %#v; want exactly the surviving /b/c.txt entry", snapshot)
		}
	})

	t.Run("missing file surfaces the backend error text", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(files), m, "delete", map[string]any{"file_path": "/nope.txt"})
		if want := "Error: File '/nope.txt' not found"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if res.Artifact != nil {
			t.Fatalf("Artifact = %#v on error; want nil", res.Artifact)
		}
	})

	t.Run("deny gate checks file_path against write rules", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec, denyLockedWrites)
		res := invokeFileTool(t, stateCtx(files), m, "delete", map[string]any{"file_path": "/locked/a.txt"})
		want := "Error: permission denied for write on /locked/a.txt (matches deny rule(s): /locked/**)"
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("not registered when the backend lacks Deleter", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, &blockingBackend{})
		for _, tool := range m.Tools {
			if tool.Name() == "delete" {
				t.Fatalf("delete tool registered for a non-Deleter backend: %#v", tool)
			}
		}
	})
}

// --- glob ---------------------------------------------------------------------

func TestGlobTool(t *testing.T) {
	seed := map[string]backends.FileMeta{
		"/a.py":     meta("x"),
		"/sub/b.py": meta("y"),
		"/c.md":     meta("z"),
	}
	tests := []struct {
		name  string
		args  map[string]any
		rules []backends.PermissionRule
		want  string
	}{
		{
			name: "matching pattern under root",
			args: map[string]any{"pattern": "*.py", "path": "/"},
			want: "['/a.py', '/sub/b.py']",
		},
		{
			name: "no matches",
			args: map[string]any{"pattern": "*.rs", "path": "/"},
			want: "No files found",
		},
		{
			name: "pathless glob gates and searches at root",
			args: map[string]any{"pattern": "*.md"},
			want: "['/c.md']",
		},
		{
			name: "deny gate on the search path",
			args: map[string]any{"pattern": "*.py", "path": "/secret"},
			rules: []backends.PermissionRule{{
				Operations: []string{"read"},
				Paths:      []string{"/secret/**"},
				Mode:       backends.PermissionDeny,
			}},
			want: "Error: permission denied for read on /secret",
		},
		{
			name: "pathless glob conservatively denied by a root-wide deny rule",
			args: map[string]any{"pattern": "*.py"},
			rules: []backends.PermissionRule{{
				Operations: []string{"read"},
				Paths:      []string{"/**"},
				Mode:       backends.PermissionDeny,
			}},
			want: "Error: permission denied for read on /",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rules := tt.rules
			if rules == nil {
				rules = []backends.PermissionRule{denySecretsRead}
			}
			rec := newRecordingBackend(backends.NewStateBackend())
			m := mustNewFilesystemMiddleware(t, rec, rules...)
			res := invokeFileTool(t, stateCtx(seed), m, "glob", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if res.Artifact != nil {
				t.Fatalf("glob is read-only; Artifact = %#v, want nil", res.Artifact)
			}
		})
	}

	t.Run("pathless glob passes root to the backend", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec)
		invokeFileTool(t, stateCtx(seed), m, "glob", map[string]any{"pattern": "*.md"})
		if rec.globPath != "/" {
			t.Fatalf("backend Glob path = %q; want \"/\" for a pathless call", rec.globPath)
		}
	})

	t.Run("times out with the upstream error text", func(t *testing.T) {
		overrideFileToolTimeouts(t, 50*time.Millisecond, 50*time.Millisecond)
		m := mustNewFilesystemMiddleware(t, &blockingBackend{})
		res := invokeFileTool(t, context.Background(), m, "glob", map[string]any{"pattern": "*.py", "path": "/"})
		want := "Error: glob timed out after 0.1s. Try a more specific pattern or a narrower path."
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})
}

// --- grep ------------------------------------------------------------------------

func TestGrepTool(t *testing.T) {
	seed := map[string]backends.FileMeta{
		"/a.go":  meta("needle here\nplain\nneedle again\n"),
		"/b.txt": meta("nothing"),
	}
	tests := []struct {
		name  string
		args  map[string]any
		rules []backends.PermissionRule
		want  string
	}{
		{
			name: "default output mode lists matching files",
			args: map[string]any{"pattern": "needle"},
			want: "/a.go",
		},
		{
			name: "content mode groups matched lines under the file",
			args: map[string]any{"pattern": "needle", "output_mode": "content"},
			want: "/a.go:\n  1: needle here\n  3: needle again",
		},
		{
			name: "count mode reports per-file counts",
			args: map[string]any{"pattern": "needle", "output_mode": "count"},
			want: "/a.go: 2",
		},
		{
			name: "no matches",
			args: map[string]any{"pattern": "zzz"},
			want: "No matches found",
		},
		{
			// UP _format_grep_tool_result (filesystem.py:932-934) appends the
			// regex_literal_hint (backends/utils.py:1229-1245) when the result
			// is empty and the pattern carries a regex signal (".*" here).
			name: "no-match regex-looking pattern appends the literal-search hint",
			args: map[string]any{"pattern": "needle.*here"},
			want: "No matches found\n\nNote: grep matches literal text, not regex, so characters like `|`, `.*`, and `\\.` are searched verbatim. Search for the literal text you need instead; for `|` alternation, run a separate search per alternative.",
		},
		{
			name: "alternation pattern with no match also hints",
			args: map[string]any{"pattern": "needle|pin"},
			want: "No matches found\n\nNote: grep matches literal text, not regex, so characters like `|`, `.*`, and `\\.` are searched verbatim. Search for the literal text you need instead; for `|` alternation, run a separate search per alternative.",
		},
		{
			name: "escaped regex class with no match hints",
			args: map[string]any{"pattern": "\\d+"},
			want: "No matches found\n\nNote: grep matches literal text, not regex, so characters like `|`, `.*`, and `\\.` are searched verbatim. Search for the literal text you need instead; for `|` alternation, run a separate search per alternative.",
		},
		{
			// _REGEX_SIGNAL_RE deliberately omits bare `.`, `(`, `[`, ... —
			// they appear routinely in literal code searches (utils.py:1215-1221).
			name: "bare brackets are not a regex signal (conservative set)",
			args: map[string]any{"pattern": "arr[0]"},
			want: "No matches found",
		},
		{
			name: "include glob filters the search",
			args: map[string]any{"pattern": "needle", "glob": "*.txt"},
			want: "No matches found",
		},
		{
			name: "deny gate on the search path",
			args: map[string]any{"pattern": "needle", "path": "/secret"},
			rules: []backends.PermissionRule{{
				Operations: []string{"read"},
				Paths:      []string{"/secret/**"},
				Mode:       backends.PermissionDeny,
			}},
			want: "Error: permission denied for read on /secret",
		},
		{
			name: "pathless grep conservatively denied by a root-wide deny rule",
			args: map[string]any{"pattern": "needle"},
			rules: []backends.PermissionRule{{
				Operations: []string{"read"},
				Paths:      []string{"/**"},
				Mode:       backends.PermissionDeny,
			}},
			want: "Error: permission denied for read on /",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rules := tt.rules
			if rules == nil {
				rules = []backends.PermissionRule{denySecretsRead}
			}
			rec := newRecordingBackend(backends.NewStateBackend())
			m := mustNewFilesystemMiddleware(t, rec, rules...)
			res := invokeFileTool(t, stateCtx(seed), m, "grep", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if res.Artifact != nil {
				t.Fatalf("grep is read-only; Artifact = %#v, want nil", res.Artifact)
			}
		})
	}

	t.Run("match present with a regex-looking pattern gets no hint", func(t *testing.T) {
		// A literal match can itself contain regex signals ("a.*b" matching
		// the text "a.*b"); the hint is gated on the no-match result only.
		files := map[string]backends.FileMeta{"/re.txt": meta("a.*b\n")}
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(files), m, "grep", map[string]any{"pattern": "a.*b"})
		if res.Content != "/re.txt" {
			t.Fatalf("Content = %q, want /re.txt with no hint", res.Content)
		}
	})

	t.Run("permission-filtered matches get no hint (backend had matches)", func(t *testing.T) {
		// UP gates the hint on `not backend_had_matches`: when matches existed
		// but permission filtering removed them all, the emptiness is the
		// permission system's doing, not a regex-literal mismatch.
		files := map[string]backends.FileMeta{"/secret/k.txt": meta("x.*y\n")}
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denySecretsRead)
		res := invokeFileTool(t, stateCtx(files), m, "grep", map[string]any{"pattern": "x.*y"})
		if res.Content != "No matches found" {
			t.Fatalf("Content = %q, want the bare no-matches text with no hint", res.Content)
		}
	})

	t.Run("default max_count of 1000 is applied when omitted", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec)
		invokeFileTool(t, stateCtx(seed), m, "grep", map[string]any{"pattern": "needle"})
		if rec.grepMax != 1000 {
			t.Fatalf("backend Grep maxCount = %d; want the upstream default 1000", rec.grepMax)
		}
	})

	t.Run("explicit max_count overrides the default", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec)
		invokeFileTool(t, stateCtx(seed), m, "grep", map[string]any{"pattern": "needle", "max_count": 5})
		if rec.grepMax != 5 {
			t.Fatalf("backend Grep maxCount = %d; want 5", rec.grepMax)
		}
	})

	t.Run("pathless grep passes root to the backend", func(t *testing.T) {
		rec := newRecordingBackend(backends.NewStateBackend())
		m := mustNewFilesystemMiddleware(t, rec)
		invokeFileTool(t, stateCtx(seed), m, "grep", map[string]any{"pattern": "needle"})
		if rec.grepPath != "/" {
			t.Fatalf("backend Grep path = %q; want \"/\" for a pathless call", rec.grepPath)
		}
	})

	t.Run("times out with the upstream error text", func(t *testing.T) {
		overrideFileToolTimeouts(t, 50*time.Millisecond, 50*time.Millisecond)
		m := mustNewFilesystemMiddleware(t, &blockingBackend{})
		res := invokeFileTool(t, context.Background(), m, "grep", map[string]any{"pattern": "needle", "path": "/"})
		want := "Error: grep timed out after 0.05s. Try a more specific pattern or a narrower path."
		if res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})
}

// --- constructor: permission-rule validation + tool registration ------------------

func TestNewFilesystemMiddlewareValidatesPermissionRules(t *testing.T) {
	tests := []struct {
		name    string
		rule    backends.PermissionRule
		wantErr string
	}{
		{
			name:    "valid rule passes",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/docs/**"}},
			wantErr: "",
		},
		{
			name:    "relative path is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"rel/path"}},
			wantErr: "Permission path must start with '/': 'rel/path'",
		},
		{
			name:    "dot-dot component is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/a/../b"}},
			wantErr: "Permission path must not contain '..': '/a/../b'",
		},
		{
			// A "~" prefix trips the '/'-prefix check first (the reference
			// checks startswith("/") before tilde components); only a tilde
			// component after the leading slash reaches the tilde check.
			name:    "tilde component is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/~/secrets"}},
			wantErr: "Permission path must not contain '~': '/~/secrets'",
		},
		{
			name:    "tilde prefix is rejected by the slash-prefix check",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"~/secrets"}},
			wantErr: "Permission path must start with '/': '~/secrets'",
		},
		{
			name:    "backslash traversal is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/a\\..\\b"}},
			wantErr: "Permission path must not contain '..': '/a\\..\\b'",
		},
		// Mode, operations and path checks added in 0.7.44 (#8078).
		{
			name:    "invalid mode is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/docs/**"}, Mode: "Deny"},
			wantErr: "Permission mode must be 'allow', 'deny', or 'interrupt': 'Deny'",
		},
		{
			name:    "unknown mode is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read"}, Paths: []string{"/docs/**"}, Mode: "block"},
			wantErr: "Permission mode must be 'allow', 'deny', or 'interrupt': 'block'",
		},
		{
			name:    "empty operations is rejected",
			rule:    backends.PermissionRule{Operations: []string{}, Paths: []string{"/docs/**"}, Mode: backends.PermissionDeny},
			wantErr: "Permission operations must not be empty",
		},
		{
			name:    "nil operations is rejected",
			rule:    backends.PermissionRule{Paths: []string{"/docs/**"}, Mode: backends.PermissionDeny},
			wantErr: "Permission operations must not be empty",
		},
		{
			name:    "unknown operation is rejected",
			rule:    backends.PermissionRule{Operations: []string{"ls"}, Paths: []string{"/docs/**"}, Mode: backends.PermissionDeny},
			wantErr: "Permission operation must be 'read' or 'write': 'ls'",
		},
		{
			name:    "mixed valid and invalid operations is rejected",
			rule:    backends.PermissionRule{Operations: []string{"read", "ls"}, Paths: []string{"/docs/**"}, Mode: backends.PermissionDeny},
			wantErr: "Permission operation must be 'read' or 'write': 'ls'",
		},
		{
			name:    "empty operation string is rejected",
			rule:    backends.PermissionRule{Operations: []string{"write", ""}, Paths: []string{"/docs/**"}, Mode: backends.PermissionDeny},
			wantErr: "Permission operation must be 'read' or 'write': ''",
		},
		{
			name:    "zero-value mode means the upstream default allow",
			rule:    backends.PermissionRule{Operations: []string{"read", "write"}, Paths: []string{"/docs/**"}},
			wantErr: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewFilesystemMiddleware(backends.NewStateBackend(), tt.rule)
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("NewFilesystemMiddleware: unexpected error %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("NewFilesystemMiddleware error = nil; want %q", tt.wantErr)
			}
			if err.Error() != tt.wantErr {
				t.Fatalf("error = %q; want %q", err.Error(), tt.wantErr)
			}
		})
	}
}

func TestFilesystemMiddlewareRegistersTools(t *testing.T) {
	t.Run("state backend gets all seven tools", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		want := []string{"delete", "edit_file", "glob", "grep", "ls", "read_file", "write_file"}
		got := make([]string, 0, len(m.Tools))
		for _, tool := range m.Tools {
			got = append(got, tool.Name())
		}
		sort.Strings(got)
		if len(got) != len(want) {
			t.Fatalf("tools = %v; want %v", got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("tools = %v; want %v", got, want)
			}
		}
		if provided := m.ProvidedTools(); len(provided) != len(want) {
			t.Fatalf("ProvidedTools() = %d tools; want %d", len(provided), len(want))
		}
	})

	t.Run("non-Deleter backend omits delete", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, &blockingBackend{})
		if len(m.Tools) != 6 {
			t.Fatalf("len(Tools) = %d; want 6 without delete", len(m.Tools))
		}
		for _, tool := range m.Tools {
			if tool.Name() == "delete" {
				t.Fatalf("delete registered for a non-Deleter backend")
			}
		}
	})
}

// failingGlobBackend fails Glob immediately with a non-context error,
// standing in for a hard backend failure under the glob tool.
type failingGlobBackend struct {
	blockingBackend
	fail error
}

func (f *failingGlobBackend) Glob(ctx context.Context, path string, pattern string) (backends.GlobResult, error) {
	return backends.GlobResult{}, f.fail
}

// --- Security follow-ups: delete subtree deny, search post-filter, path args ---

func TestDeleteToolSubtreeDeny(t *testing.T) {
	tests := []struct {
		name     string
		rules    []backends.PermissionRule
		files    map[string]backends.FileMeta
		args     map[string]any
		want     string
		wantCall bool
	}{
		{
			name: "deleting a directory overlapping a deeper deny rule is denied",
			rules: []backends.PermissionRule{{
				Operations: []string{"write"},
				Paths:      []string{"/work/secrets/**"},
				Mode:       backends.PermissionDeny,
			}},
			files: map[string]backends.FileMeta{"/work/notes.txt": meta("x")},
			args:  map[string]any{"file_path": "/work"},
			want:  "Error: permission denied for write on /work (matches deny rule(s): /work/secrets/**)",
		},
		{
			name: "deny on the exact file still denies",
			rules: []backends.PermissionRule{{
				Operations: []string{"write"},
				Paths:      []string{"/work/secrets/**"},
				Mode:       backends.PermissionDeny,
			}},
			files: map[string]backends.FileMeta{"/work/secrets/key.pem": meta("x")},
			args:  map[string]any{"file_path": "/work/secrets/key.pem"},
			want:  "Error: permission denied for write on /work/secrets/key.pem (matches deny rule(s): /work/secrets/**)",
		},
		{
			name: "literal deny on an ancestor directory blocks inner deletes",
			rules: []backends.PermissionRule{{
				Operations: []string{"write"},
				Paths:      []string{"/work"},
				Mode:       backends.PermissionDeny,
			}},
			files: map[string]backends.FileMeta{"/work/notes.txt": meta("x")},
			args:  map[string]any{"file_path": "/work/notes.txt"},
			want:  "Error: permission denied for write on /work/notes.txt (matches deny rule(s): /work)",
		},
		{
			name: "deleting under a wildcard-denied directory is blocked via the ancestor match",
			rules: []backends.PermissionRule{{
				Operations: []string{"write"},
				Paths:      []string{"/work/*"},
				Mode:       backends.PermissionDeny,
			}},
			files: map[string]backends.FileMeta{"/work/app/child": meta("x")},
			args:  map[string]any{"file_path": "/work/app/child"},
			want:  "Error: permission denied for write on /work/app/child (matches deny rule(s): /work/*)",
		},
		{
			name: "sibling wildcard deny does not block unrelated deletes",
			rules: []backends.PermissionRule{{
				Operations: []string{"write"},
				Paths:      []string{"/work/*.log"},
				Mode:       backends.PermissionDeny,
			}},
			files:    map[string]backends.FileMeta{"/work/notes.txt": meta("x")},
			args:     map[string]any{"file_path": "/work/notes.txt"},
			want:     "Deleted /work/notes.txt",
			wantCall: true,
		},
		{
			name: "overlapping allow rule is a no-op",
			rules: []backends.PermissionRule{
				{Operations: []string{"write"}, Paths: []string{"/work/**"}, Mode: backends.PermissionAllow},
				{Operations: []string{"write"}, Paths: []string{"/other/**"}, Mode: backends.PermissionDeny},
			},
			files:    map[string]backends.FileMeta{"/work/a.txt": meta("x")},
			args:     map[string]any{"file_path": "/work/a.txt"},
			want:     "Deleted /work/a.txt",
			wantCall: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := newRecordingBackend(backends.NewStateBackend())
			m := mustNewFilesystemMiddleware(t, rec, tt.rules...)
			res := invokeFileTool(t, stateCtx(tt.files), m, "delete", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if !tt.wantCall && rec.calls["delete"] != 0 {
				t.Fatalf("backend Delete called %d times under deny; want 0", rec.calls["delete"])
			}
			if tt.wantCall && rec.calls["delete"] != 1 {
				t.Fatalf("backend Delete called %d times; want 1", rec.calls["delete"])
			}
		})
	}
}

func TestSearchResultsPostFilter(t *testing.T) {
	denySecrets := backends.PermissionRule{
		Operations: []string{"read"},
		Paths:      []string{"/secrets/**"},
		Mode:       backends.PermissionDeny,
	}
	seed := map[string]backends.FileMeta{
		"/a.go":            meta("needle"),
		"/secrets/key.pem": meta("needle"),
	}

	grepModes := []struct {
		mode string
		want string
	}{
		{"files_with_matches", "/a.go"},
		{"content", "/a.go:\n  1: needle"},
		{"count", "/a.go: 1"},
	}
	for _, tt := range grepModes {
		t.Run("grep "+tt.mode+" drops denied files", func(t *testing.T) {
			m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denySecrets)
			res := invokeFileTool(t, stateCtx(seed), m, "grep",
				map[string]any{"pattern": "needle", "path": "/", "output_mode": tt.mode})
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
		})
	}

	t.Run("glob drops denied files", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denySecrets)
		res := invokeFileTool(t, stateCtx(seed), m, "glob",
			map[string]any{"pattern": "*", "path": "/"})
		if want := "['/a.go']"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})
}

func TestRequiredPathArgs(t *testing.T) {
	seed := map[string]backends.FileMeta{
		"/a.txt": meta("x\n"),
		"/c.md":  meta("z"),
	}
	tests := []struct {
		name string
		tool string
		args map[string]any
		want string
	}{
		// Missing-required calls are rejected by the core schema validation
		// layer before the tool body runs (Python pydantic parity); empty
		// strings still reach the tool's own guard.
		{"ls missing path", "ls", nil, `Error: invalid tool arguments: missing required field "path"`},
		{"ls empty path", "ls", map[string]any{"path": ""}, "Error: path is required"},
		{"read_file missing file_path", "read_file", nil, `Error: invalid tool arguments: missing required field "file_path"`},
		{"read_file empty file_path", "read_file", map[string]any{"file_path": ""}, "Error: file_path is required"},
		{"write_file missing file_path", "write_file", map[string]any{"content": "x"}, `Error: invalid tool arguments: missing required field "file_path"`},
		{"edit_file missing file_path", "edit_file", map[string]any{"old_string": "a", "new_string": "b"}, `Error: invalid tool arguments: missing required field "file_path"`},
		{"delete empty file_path", "delete", map[string]any{"file_path": ""}, "Error: file_path is required"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			view := backends.NewStateView(seed)
			ctx := backends.WithStateView(context.Background(), view)
			m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
			res := invokeFileTool(t, ctx, m, tt.tool, tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if res.Artifact != nil {
				t.Fatalf("Artifact = %#v on a rejected call; want nil", res.Artifact)
			}
			if changed := view.Changed(); len(changed) != 0 {
				t.Fatalf("state mutated on a rejected call: %v", changed)
			}
		})
	}

	t.Run("optional glob path still defaults to root", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(seed), m, "glob", map[string]any{"pattern": "*.md"})
		if want := "['/c.md']"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("optional grep path still defaults to root", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
		res := invokeFileTool(t, stateCtx(map[string]backends.FileMeta{"/a.go": meta("needle")}), m,
			"grep", map[string]any{"pattern": "needle"})
		if want := "/a.go"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})
}

func TestGlobToolBackendFailureText(t *testing.T) {
	m := mustNewFilesystemMiddleware(t, &failingGlobBackend{fail: errors.New("disk on fire")})
	res := invokeFileTool(t, context.Background(), m, "glob", map[string]any{"pattern": "*.py", "path": "/"})
	want := "Error: glob failed: disk on fire"
	if res.Content != want {
		t.Fatalf("Content = %q, want %q", res.Content, want)
	}
}

func TestGrepToolMaxCountValidation(t *testing.T) {
	seed := map[string]backends.FileMeta{"/a.go": meta("needle")}
	tests := []struct {
		name string
		args map[string]any
		want string
	}{
		{"zero max_count is rejected", map[string]any{"pattern": "needle", "max_count": 0}, "Error: max_count must be greater than 0"},
		{"negative max_count is rejected", map[string]any{"pattern": "needle", "max_count": -3}, "Error: max_count must be greater than 0"},
		{"float zero is rejected", map[string]any{"pattern": "needle", "max_count": 0.0}, "Error: max_count must be greater than 0"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := newRecordingBackend(backends.NewStateBackend())
			m := mustNewFilesystemMiddleware(t, rec)
			res := invokeFileTool(t, stateCtx(seed), m, "grep", tt.args)
			if res.Content != tt.want {
				t.Fatalf("Content = %q, want %q", res.Content, tt.want)
			}
			if rec.calls["grep"] != 0 {
				t.Fatalf("backend Grep called %d times on invalid max_count; want 0", rec.calls["grep"])
			}
		})
	}
}

// TestReadFileToolDefaultLimit1000 mirrors the 0.7.44 change that raised
// DEFAULT_READ_LIMIT from 100 to 1000 lines (#8081). A 1200-line file read
// without an explicit limit returns exactly the first 1000 lines.
func TestReadFileToolDefaultLimit1000(t *testing.T) {
	seed := map[string]backends.FileMeta{"/big.txt": meta(strings.Repeat("x\n", 1200))}
	m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())

	t.Run("omitted limit reads 1000 lines", func(t *testing.T) {
		res := invokeFileTool(t, stateCtx(seed), m, "read_file", map[string]any{"file_path": "/big.txt"})
		const header = "@@ lines 1-1000 of 1200 | next offset 1000 @@\n"
		if !strings.HasPrefix(res.Content, header) {
			t.Fatalf("header = %q; want %q", strings.SplitN(res.Content, "\n", 2)[0], strings.TrimSuffix(header, "\n"))
		}
		body := strings.TrimPrefix(res.Content, header)
		if got := len(strings.Split(body, "\n")); got != 1000 {
			t.Errorf("returned %d lines, want 1000", got)
		}
	})

	t.Run("explicit limit still paginates", func(t *testing.T) {
		res := invokeFileTool(t, stateCtx(seed), m, "read_file", map[string]any{"file_path": "/big.txt", "limit": 7})
		if !strings.HasPrefix(res.Content, "@@ lines 1-7 of 1200 | next offset 7 @@\n") {
			t.Fatalf("header = %q; want the 7-line window header", strings.SplitN(res.Content, "\n", 2)[0])
		}
	})
}

// TestToolDescriptionsUpstreamParity pins the two description edits from
// 0.7.41/0.7.44: the read_file default window is 1000 lines (#8081) and
// edit_file no longer claims that unread files cause an error (#7823).
func TestToolDescriptionsUpstreamParity(t *testing.T) {
	if fsDefaultReadLimit != 1000 {
		t.Errorf("fsDefaultReadLimit = %d, want 1000", fsDefaultReadLimit)
	}
	if !strings.Contains(readFileToolDescription, "up to 1000 lines") {
		t.Errorf("readFileToolDescription does not state the 1000-line default")
	}
	if strings.Contains(readFileToolDescription, "up to 100 lines") {
		t.Errorf("readFileToolDescription still states the old 100-line default")
	}
	if !strings.Contains(editFileToolDescription, "- You must read the file before editing.\n") {
		t.Errorf("editFileToolDescription lost the read-before-edit instruction")
	}
	if strings.Contains(editFileToolDescription, "this tool errors otherwise") {
		t.Errorf("editFileToolDescription still makes the incorrect error claim")
	}
	// 910eca491 (0.7.45): the redundant pagination sentence is gone.
	if strings.Contains(readFileToolDescription, "page through large files") {
		t.Errorf("readFileToolDescription still carries the dropped pagination guidance (910eca491)")
	}
	// This port has no large-tool-result offload surface, so the tool text
	// must not promise one: the read_file offload bullet and the grep
	// /large_tool_results/ sentence are dropped.
	if strings.Contains(readFileToolDescription, "offloaded") {
		t.Errorf("readFileToolDescription still promises offload this port does not implement")
	}
	if strings.Contains(grepToolDescription, "large_tool_results") {
		t.Errorf("grepToolDescription still points at the /large_tool_results/ artifacts root")
	}
	// The "almost ALWAYS use" pressure sentence is gone from ls.
	if strings.Contains(lsToolDescription, "almost ALWAYS") {
		t.Errorf("lsToolDescription still carries the pressure sentence")
	}
	// The glob dot wording matches the final upstream phrasing (bcfceb14c
	// and successor, middleware/filesystem.py:1725 / GlobSchema.pattern).
	for _, desc := range []string{globToolDescription, globPatternArgDescription} {
		if strings.Contains(desc, "Leading-dot names are only matched") ||
			strings.Contains(desc, "Leading-dot names are excluded") {
			t.Errorf("glob description still uses the outdated dot wording: %q", desc[:60])
		}
	}
	if !strings.Contains(globToolDescription, "To match a leading dot, start the pattern segment with a literal dot.") {
		t.Errorf("globToolDescription lacks the final leading-dot wording")
	}
	if !strings.Contains(globPatternArgDescription, "Wildcards never match a leading dot") {
		t.Errorf("globPatternArgDescription lacks the final leading-dot wording")
	}
}

// TestHiddenPathPermissionTools mirrors TestHiddenPathPermissions in
// deepagents/tests/unit_tests/test_permissions.py (#8066) at the tool layer.
// With DOTGLOB permission matching, a wildcard deny rule gates hidden paths
// for writes, reads, edits, deletes and search-result post-filters.
func TestHiddenPathPermissionTools(t *testing.T) {
	denyAll := backends.PermissionRule{
		Operations: []string{"read", "write"},
		Paths:      []string{"/**"},
		Mode:       backends.PermissionDeny,
	}
	seed := map[string]backends.FileMeta{
		"/.env":       meta("TOKEN=secret"),
		"/normal.txt": meta("TOKEN=public"),
		"/.config":    meta("old"),
	}

	t.Run("write_file denied for hidden path", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denyAll)
		res := invokeFileTool(t, stateCtx(seed), m, "write_file",
			map[string]any{"file_path": "/.hidden.txt", "content": "x"})
		if want := "Error: permission denied for write on /.hidden.txt"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("read_file denied for hidden path", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denyAll)
		res := invokeFileTool(t, stateCtx(seed), m, "read_file",
			map[string]any{"file_path": "/.env"})
		if want := "Error: permission denied for read on /.env"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
		if strings.Contains(res.Content, "TOKEN=secret") {
			t.Fatal("denied read leaked file content")
		}
	})

	t.Run("edit_file denied for hidden path", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denyAll)
		res := invokeFileTool(t, stateCtx(seed), m, "edit_file",
			map[string]any{"file_path": "/.config", "old_string": "old", "new_string": "new"})
		if want := "Error: permission denied for write on /.config"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("delete denied for hidden path", func(t *testing.T) {
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denyAll)
		res := invokeFileTool(t, stateCtx(seed), m, "delete",
			map[string]any{"file_path": "/.env"})
		if want := "Error: permission denied for write on /.env (matches deny rule(s): /**)"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("grep results drop hidden files under a denied directory", func(t *testing.T) {
		denySecrets := backends.PermissionRule{
			Operations: []string{"read"},
			Paths:      []string{"/secrets/**"},
			Mode:       backends.PermissionDeny,
		}
		files := map[string]backends.FileMeta{
			"/secrets/.env":        meta("TOKEN=abc"),
			"/workspace/notes.txt": meta("TOKEN=public"),
		}
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denySecrets)
		res := invokeFileTool(t, stateCtx(files), m, "grep",
			map[string]any{"pattern": "TOKEN", "path": "/", "output_mode": "content"})
		if want := "/workspace/notes.txt:\n  1: TOKEN=public"; res.Content != want {
			t.Fatalf("Content = %q, want %q", res.Content, want)
		}
	})

	t.Run("delete deny pattern matches hidden sibling", func(t *testing.T) {
		denyData := backends.PermissionRule{
			Operations: []string{"write"},
			Paths:      []string{"/data/*"},
			Mode:       backends.PermissionDeny,
		}
		m := mustNewFilesystemMiddleware(t, backends.NewStateBackend(), denyData)
		if patterns := m.deleteDenyPatterns("/data/.hidden"); len(patterns) != 1 || patterns[0] != "/data/*" {
			t.Fatalf("deleteDenyPatterns(/data/.hidden) = %v, want [/data/*]", patterns)
		}
	})
}

// grepToolProperties returns the grep tool's exposed argument properties.
func grepToolProperties(t *testing.T, m *FilesystemMiddleware) map[string]schema.Schema {
	t.Helper()
	tool := fileToolByName(t, m, "grep")
	props, ok := tool.ArgsSchema()["properties"].(map[string]any)
	if !ok {
		t.Fatalf("grep schema properties = %#v, want a map", tool.ArgsSchema()["properties"])
	}
	out := make(map[string]schema.Schema, len(props))
	for name, prop := range props {
		out[name] = prop.(schema.Schema)
	}
	return out
}

// TestGrepToolIgnoreCase ports test_grep_tool_ignore_case_matches_any_
// capitalization (127004a5f, libs/deepagents/tests/unit_tests/
// test_middleware.py:875-890): the model can request a case-insensitive
// search through the tool.
func TestGrepToolIgnoreCase(t *testing.T) {
	content := "break costs\nBreak Costs\nBREAK COSTS"
	m := mustNewFilesystemMiddleware(t, backends.NewStateBackend())
	ctx := stateCtx(map[string]backends.FileMeta{"/terms.txt": meta(content)})
	args := map[string]any{"pattern": "Break Costs", "output_mode": "content"}

	exact := invokeFileTool(t, ctx, m, "grep", args)
	if strings.Contains(exact.Content, "BREAK COSTS") {
		t.Fatalf("exact Content = %q, want no case-folded match", exact.Content)
	}

	folded := invokeFileTool(t, ctx, m, "grep", map[string]any{
		"pattern": "Break Costs", "output_mode": "content", "ignore_case": true,
	})
	for _, want := range []string{"break costs", "Break Costs", "BREAK COSTS"} {
		if !strings.Contains(folded.Content, want) {
			t.Errorf("folded Content = %q, want it to contain %q", folded.Content, want)
		}
	}
}

// TestGrepToolOffersIgnoreCaseOnlyWhenBackendSupportsIt ports
// test_grep_tool_offers_ignore_case_only_when_backend_supports_it
// (127004a5f, libs/deepagents/tests/unit_tests/test_middleware.py:910-921):
// the model only sees ignore_case when the backend implements the optional
// capability; a legacy backend is still searched, case-sensitively, with its
// cap intact.
func TestGrepToolOffersIgnoreCaseOnlyWhenBackendSupportsIt(t *testing.T) {
	grepProps := func(t *testing.T, backend backends.Backend) map[string]schema.Schema {
		t.Helper()
		m := mustNewFilesystemMiddleware(t, backend)
		return grepToolProperties(t, m)
	}

	capableProps := grepProps(t, backends.NewStateBackend())
	if _, ok := capableProps["ignore_case"]; !ok {
		t.Error("StateBackend-backed grep schema lacks ignore_case")
	}
	if _, ok := capableProps["max_count"]; !ok {
		t.Error("StateBackend-backed grep schema lacks max_count")
	}

	// recordingBackend implements only the plain Backend.Grep — the Go
	// analog of the upstream LegacyBackend whose grep predates ignore_case.
	legacyProps := grepProps(t, newRecordingBackend(backends.NewStateBackend()))
	if _, ok := legacyProps["ignore_case"]; ok {
		t.Error("legacy-backend grep schema exposes ignore_case")
	}
	if _, ok := legacyProps["max_count"]; !ok {
		t.Error("legacy-backend grep schema lacks max_count")
	}

	// A legacy backend is searched case-sensitively, and a stray
	// ignore_case argument never reaches it: the schema layer rejects the
	// unknown field outright (the pydantic analog of _CaseSensitiveGrepSchema
	// refusing the flag), so plain Backend.Grep cannot observe it.
	m := mustNewFilesystemMiddleware(t, newRecordingBackend(backends.NewStateBackend()))
	ctx := stateCtx(map[string]backends.FileMeta{
		"/one.py": meta("needle\nNEEDLE\n"),
	})
	res := invokeFileTool(t, ctx, m, "grep", map[string]any{
		"pattern": "NEEDLE", "output_mode": "content",
	})
	if strings.Contains(res.Content, "1: needle") {
		t.Errorf("legacy grep Content = %q, want case-sensitive match only", res.Content)
	}
	if !strings.Contains(res.Content, "NEEDLE") {
		t.Errorf("legacy grep Content = %q, want the exact-case match", res.Content)
	}

	stray := invokeFileTool(t, ctx, m, "grep", map[string]any{
		"pattern": "NEEDLE", "output_mode": "content", "ignore_case": true,
	})
	if !strings.Contains(stray.Content, "ignore_case") {
		t.Errorf("stray ignore_case Content = %q, want a schema rejection naming the field", stray.Content)
	}
}
