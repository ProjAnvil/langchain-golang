package middleware

import (
	"bytes"
	"context"
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/projanvil/langchain-golang/core/schema"
	"github.com/projanvil/langchain-golang/core/tools"
)

// ShellToolName is the default name of the shell tool the middleware binds
// (Python's default tool name, langchain/agents/middleware/shell_tool.py).
const ShellToolName = "shell"

// ShellTempPrefix names auto-created temp workspace directories when no
// WorkspaceRoot is configured (Python's tempfile prefix).
const ShellTempPrefix = "langchain-shell-"

// DefaultShellToolDescription is the description bound to the shell tool
// (Python's default tool description).
const DefaultShellToolDescription = "Execute a shell command inside a controlled session. Outputs may be truncated when they become very large, and long running commands will be terminated once their configured timeout elapses."

// ShellExecutionPolicy bounds how shell commands run: per-command,
// startup-session, and termination timeouts plus output truncation limits.
// The zero value is not usable; construct via DefaultShellExecutionPolicy and
// adjust fields (Python's ShellExecutionPolicy, shell_tool.py).
type ShellExecutionPolicy struct {
	CommandTimeout     time.Duration
	StartupTimeout     time.Duration
	TerminationTimeout time.Duration
	MaxOutputLines     int
	MaxOutputBytes     int
}

// DefaultShellExecutionPolicy returns Python's defaults: 30s command and
// startup timeouts, 10s termination timeout, and 100-line output truncation
// (no byte cap).
func DefaultShellExecutionPolicy() ShellExecutionPolicy {
	return ShellExecutionPolicy{
		CommandTimeout:     30 * time.Second,
		StartupTimeout:     30 * time.Second,
		TerminationTimeout: 10 * time.Second,
		MaxOutputLines:     100,
	}
}

// Validate rejects negative timeouts, a non-positive line cap, and a negative
// byte cap; NewShellToolMiddleware runs it on the configured policy.
func (p ShellExecutionPolicy) Validate() error {
	if p.CommandTimeout < 0 || p.StartupTimeout < 0 || p.TerminationTimeout < 0 {
		return fmt.Errorf("shell timeouts must be non-negative")
	}
	if p.MaxOutputLines <= 0 {
		return fmt.Errorf("max_output_lines must be positive")
	}
	if p.MaxOutputBytes < 0 {
		return fmt.Errorf("max_output_bytes must be non-negative")
	}
	return nil
}

// CommandExecutionResult is one shell command's outcome: combined
// stdout+stderr output (after redaction and truncation), the process exit
// code, timeout/truncation flags, and the untruncated totals
// (Python's CommandResult, shell_tool.py).
type CommandExecutionResult struct {
	Output           string
	ExitCode         int
	TimedOut         bool
	TruncatedByLines bool
	TruncatedByBytes bool
	TotalLines       int
	TotalBytes       int
}

// ShellSessionResourcesKey is the agent-state key holding the
// *ShellSessionResources lifecycle record between BeforeAgent and AfterAgent
// (Python's ShellToolState.shell_session_resources, shell_tool.py:107).
const ShellSessionResourcesKey = "shell_session_resources"

// ShellSessionResources tracks one shell session's lifecycle: its workspace
// root, whether the middleware created (and therefore removes) that
// workspace, and whether startup/shutdown commands ran
// (Python's ShellSessionResources).
type ShellSessionResources struct {
	WorkspaceRoot string
	OwnsWorkspace bool
	StartupRan    bool
	ShutdownRan   bool
	Closed        bool
}

// ShellToolMiddleware gives the agent a sandboxed shell tool, mirroring
// Python's ShellToolMiddleware (langchain/agents/middleware/shell_tool.py):
// commands run inside a workspace directory with configurable timeouts,
// output truncation, redaction rules, and an execution policy (host/docker/
// codex). One command runs per invocation unless Persistent is set.
// Construct via NewShellToolMiddleware.
type ShellToolMiddleware struct {
	WorkspaceRoot    string
	StartupCommands  []string
	ShutdownCommands []string
	Policy           ShellExecutionPolicy
	RedactionRules   []ResolvedRedactionRule
	ToolName         string
	ShellCommand     []string
	Env              map[string]string
	Tools            []tools.Tool
	OwnsWorkspace    bool
	// Persistent, when true, keeps a single long-lived shell subprocess across
	// commands (mirroring Python's persistent ShellSession) instead of one
	// process per command. Defaults to false (existing behavior).
	Persistent bool
	// ExecutionPolicy builds the argv used to launch the shell (host / docker /
	// codex sandbox). Defaults to HostExecutionPolicy.
	ExecutionPolicy ExecutionPolicy

	sessionMu sync.Mutex
	session   *ShellSession
}

// NewShellToolMiddleware builds the middleware and its shell tool. Defaults
// mirror Python: DefaultShellExecutionPolicy, /bin/sh -c, the "shell" tool
// name, and a HostExecutionPolicy; an empty workspaceRoot creates (and later
// removes) a temp directory under ShellTempPrefix. Startup commands, policy
// values, and policy validation errors fail construction.
func NewShellToolMiddleware(workspaceRoot string, opts ...ShellToolOption) (*ShellToolMiddleware, error) {
	policy := DefaultShellExecutionPolicy()
	m := &ShellToolMiddleware{
		WorkspaceRoot:   workspaceRoot,
		Policy:          policy,
		ToolName:        ShellToolName,
		ShellCommand:    []string{"/bin/sh", "-c"},
		Env:             map[string]string{},
		ExecutionPolicy: HostExecutionPolicy{},
	}
	for _, opt := range opts {
		opt(m)
	}
	if m.ToolName == "" {
		m.ToolName = ShellToolName
	}
	if len(m.ShellCommand) == 0 {
		return nil, fmt.Errorf("shell command must contain at least one argument")
	}
	if err := m.Policy.Validate(); err != nil {
		return nil, err
	}
	// Python validates execution-policy fields at construction (__post_init__);
	// Go policies are plain structs, so validation hooks in here. Policies
	// without a Validate method (e.g. CodexSandboxExecutionPolicy, whose
	// binary/platform errors surface at spawn like Python's) are unaffected.
	if validating, ok := m.ExecutionPolicy.(interface{ Validate() error }); ok {
		if err := validating.Validate(); err != nil {
			return nil, err
		}
	}
	if m.WorkspaceRoot == "" {
		temp, err := os.MkdirTemp("", ShellTempPrefix)
		if err != nil {
			return nil, err
		}
		m.WorkspaceRoot = temp
		m.OwnsWorkspace = true
	}
	abs, err := filepath.Abs(m.WorkspaceRoot)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(abs, 0o755); err != nil {
		return nil, err
	}
	m.WorkspaceRoot = abs
	tool, err := tools.NewFunc(
		m.ToolName,
		DefaultShellToolDescription,
		schema.Object(map[string]schema.Schema{
			"command": schema.String("The shell command to execute."),
			"restart": schema.Boolean("Whether to restart the shell session."),
		}),
		func(ctx context.Context, input map[string]any) (tools.Result, error) {
			command, _ := input["command"].(string)
			restart, _ := input["restart"].(bool)
			result, err := m.Run(ctx, command, restart)
			if err != nil {
				return tools.Result{}, err
			}
			return tools.Result{Content: result.Output, Metadata: map[string]any{
				"exit_code":          result.ExitCode,
				"timed_out":          result.TimedOut,
				"truncated_by_lines": result.TruncatedByLines,
				"truncated_by_bytes": result.TruncatedByBytes,
				"total_lines":        result.TotalLines,
				"total_bytes":        result.TotalBytes,
			}}, nil
		},
	)
	if err != nil {
		return nil, err
	}
	m.Tools = []tools.Tool{tool}
	return m, nil
}

// ProvidedTools implements ToolProvider: the shell tool is registered with
// the agent's ToolNode automatically (factory.py:1005 collects
// AgentMiddleware.tools; the Go method name differs because the public Tools
// field must stay and Go forbids a field/method name collision).
func (m *ShellToolMiddleware) ProvidedTools() []tools.Tool {
	return m.Tools
}

// ShellToolOption customizes the middleware built by NewShellToolMiddleware.
type ShellToolOption func(*ShellToolMiddleware)

// WithShellExecutionPolicy replaces the timeout/truncation policy (validated
// at construction).
func WithShellExecutionPolicy(policy ShellExecutionPolicy) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.Policy = policy
	}
}

// WithShellRedactionRules sets rules applied to every command's output before
// it is returned to the model.
func WithShellRedactionRules(rules ...ResolvedRedactionRule) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.RedactionRules = append([]ResolvedRedactionRule(nil), rules...)
	}
}

// WithShellEnv sets extra environment variables for the shell subprocess
// (copied; combined with the inherited environment).
func WithShellEnv(env map[string]string) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.Env = map[string]string{}
		maps.Copy(m.Env, env)
	}
}

// WithShellCommand replaces the shell invocation argv (default
// /bin/sh -c); the command string is appended as the final argument.
func WithShellCommand(command ...string) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.ShellCommand = append([]string(nil), command...)
	}
}

// WithShellStartupCommands sets commands run once when the session is
// created (BeforeAgent or first use); any failure aborts session setup.
func WithShellStartupCommands(commands ...string) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.StartupCommands = append([]string(nil), commands...)
	}
}

// WithShellShutdownCommands sets commands run once at AfterAgent before the
// workspace is torn down; failures are ignored.
func WithShellShutdownCommands(commands ...string) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.ShutdownCommands = append([]string(nil), commands...)
	}
}

// WithShellPersistentSession enables a single long-lived shell subprocess that
// keeps its working directory and environment across commands.
func WithShellPersistentSession() ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.Persistent = true
	}
}

// WithShellExecutionPolicyRunner sets the execution policy used to launch the shell.
func WithShellExecutionPolicyRunner(policy ExecutionPolicy) ShellToolOption {
	return func(m *ShellToolMiddleware) {
		m.ExecutionPolicy = policy
	}
}

// BeforeAgent creates the session (running startup commands) and stores its
// resources in state at session start.
func (m *ShellToolMiddleware) BeforeAgent(ctx context.Context, state map[string]any) (map[string]any, error) {
	resources, err := m.GetOrCreateResources(ctx, state)
	if err != nil {
		return nil, err
	}
	return map[string]any{ShellSessionResourcesKey: resources}, nil
}

// AfterAgent runs shutdown commands, stops any persistent session, and
// removes the workspace when the middleware owns it, marking the stored
// resources closed.
func (m *ShellToolMiddleware) AfterAgent(ctx context.Context, state map[string]any) error {
	resources, ok := shellResourcesFromState(state)
	if !ok || resources.Closed {
		return nil
	}
	for _, command := range m.ShutdownCommands {
		_, _ = m.runInWorkspace(ctx, resources.WorkspaceRoot, command, m.Policy.CommandTimeout)
	}
	resources.ShutdownRan = len(m.ShutdownCommands) > 0
	resources.Closed = true
	if m.Persistent {
		m.stopPersistentSession(m.Policy.TerminationTimeout)
	}
	if resources.OwnsWorkspace {
		_ = os.RemoveAll(resources.WorkspaceRoot)
	}
	return nil
}

// GetOrCreateResources returns the open session resources recorded in state,
// creating them (and running startup commands) when absent or closed.
func (m *ShellToolMiddleware) GetOrCreateResources(ctx context.Context, state map[string]any) (*ShellSessionResources, error) {
	if resources, ok := shellResourcesFromState(state); ok && !resources.Closed {
		return resources, nil
	}
	resources := &ShellSessionResources{
		WorkspaceRoot: m.WorkspaceRoot,
		OwnsWorkspace: m.OwnsWorkspace,
	}
	for _, command := range m.StartupCommands {
		result, err := m.runInWorkspace(ctx, resources.WorkspaceRoot, command, m.Policy.StartupTimeout)
		if err != nil {
			return nil, fmt.Errorf("startup command %q failed: %w", command, err)
		}
		if result.TimedOut || result.ExitCode != 0 {
			return nil, fmt.Errorf("startup command %q failed with exit code %d", command, result.ExitCode)
		}
	}
	resources.StartupRan = len(m.StartupCommands) > 0
	if state != nil {
		state[ShellSessionResourcesKey] = resources
	}
	return resources, nil
}

// RunWithState executes command within the session tracked by state
// (re-running startup commands when restart is set), so lifecycle-aware
// callers share the BeforeAgent/AfterAgent session.
func (m *ShellToolMiddleware) RunWithState(ctx context.Context, state map[string]any, command string, restart bool) (CommandExecutionResult, error) {
	resources, err := m.GetOrCreateResources(ctx, state)
	if err != nil {
		return CommandExecutionResult{}, err
	}
	if restart {
		resources.StartupRan = false
		for _, command := range m.StartupCommands {
			result, err := m.runInWorkspace(ctx, resources.WorkspaceRoot, command, m.Policy.StartupTimeout)
			if err != nil {
				return CommandExecutionResult{}, fmt.Errorf("startup command %q failed: %w", command, err)
			}
			if result.TimedOut || result.ExitCode != 0 {
				return CommandExecutionResult{}, fmt.Errorf("startup command %q failed with exit code %d", command, result.ExitCode)
			}
		}
		resources.StartupRan = len(m.StartupCommands) > 0
		return CommandExecutionResult{Output: "Shell session restarted.", ExitCode: 0}, nil
	}
	return m.run(ctx, resources.WorkspaceRoot, command, false)
}

// Run executes one shell command in the middleware's workspace root,
// bypassing session-state tracking; restart alone re-runs startup commands.
func (m *ShellToolMiddleware) Run(ctx context.Context, command string, restart bool) (CommandExecutionResult, error) {
	return m.run(ctx, m.WorkspaceRoot, command, restart)
}

func (m *ShellToolMiddleware) run(ctx context.Context, workspace string, command string, restart bool) (CommandExecutionResult, error) {
	if command == "" && !restart {
		return CommandExecutionResult{}, fmt.Errorf("shell tool requires either 'command' or 'restart'")
	}
	if command != "" && restart {
		return CommandExecutionResult{}, fmt.Errorf("specify only one of 'command' or 'restart'")
	}
	if restart {
		return CommandExecutionResult{Output: "Shell session restarted.", ExitCode: 0}, nil
	}
	return m.runInWorkspace(ctx, workspace, command, m.Policy.CommandTimeout)
}

func (m *ShellToolMiddleware) runInWorkspace(ctx context.Context, workspace string, command string, timeout time.Duration) (CommandExecutionResult, error) {
	if m.Persistent {
		return m.runInPersistentSession(ctx, workspace, command, timeout)
	}
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	args := append([]string(nil), m.ShellCommand...)
	if len(args) == 1 {
		args = append(args, "-c")
	}
	args = append(args, command)
	// Apply the execution policy to the constructed argv (host/docker/codex).
	argv := m.ExecutionPolicy.BuildCommand(args, workspace)
	cmd := exec.CommandContext(runCtx, argv[0], argv[1:]...)
	cmd.Dir = workspace
	cmd.Env = os.Environ()
	for key, value := range m.Env {
		cmd.Env = append(cmd.Env, key+"="+value)
	}
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	timedOut := runCtx.Err() == context.DeadlineExceeded
	exitCode := 0
	if err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			exitCode = exitErr.ExitCode()
		} else if !timedOut {
			return CommandExecutionResult{}, err
		}
	}
	output := stdout.String()
	if stderr.Len() > 0 {
		if output != "" && !strings.HasSuffix(output, "\n") {
			output += "\n"
		}
		output += stderr.String()
	}
	output, err = m.applyRedaction(output)
	if err != nil {
		return CommandExecutionResult{}, err
	}
	result := truncateShellOutput(output, m.Policy)
	result.ExitCode = exitCode
	result.TimedOut = timedOut
	if timedOut && result.Output == "" {
		result.Output = "Command timed out."
	}
	return result, nil
}

// runInPersistentSession lazily starts (and reuses) a long-lived shell for the
// middleware and executes command in it, so cwd/env state persists across calls.
func (m *ShellToolMiddleware) runInPersistentSession(ctx context.Context, workspace string, command string, timeout time.Duration) (CommandExecutionResult, error) {
	m.sessionMu.Lock()
	defer m.sessionMu.Unlock()

	if m.session == nil {
		m.session = NewShellSession(workspace, m.ShellCommand, m.Env)
		if err := m.session.Start(ctx); err != nil {
			return CommandExecutionResult{}, fmt.Errorf("start persistent shell: %w", err)
		}
	}

	result, err := m.session.Execute(ctx, command, timeout)
	if err != nil {
		return CommandExecutionResult{}, err
	}
	output, redactionErr := m.applyRedaction(result.Output)
	if redactionErr != nil {
		return CommandExecutionResult{}, redactionErr
	}
	truncated := truncateShellOutput(output, m.Policy)
	truncated.ExitCode = result.ExitCode
	truncated.TimedOut = result.TimedOut
	return truncated, nil
}

// stopPersistentSession terminates the long-lived shell, if any.
func (m *ShellToolMiddleware) stopPersistentSession(timeout time.Duration) {
	m.sessionMu.Lock()
	defer m.sessionMu.Unlock()
	if m.session != nil {
		_ = m.session.Stop(timeout)
		m.session = nil
	}
}

func shellResourcesFromState(state map[string]any) (*ShellSessionResources, bool) {
	if state == nil {
		return nil, false
	}
	resources, ok := state[ShellSessionResourcesKey].(*ShellSessionResources)
	return resources, ok
}

func (m *ShellToolMiddleware) applyRedaction(output string) (string, error) {
	var err error
	for _, rule := range m.RedactionRules {
		updated, _, applyErr := rule.Apply(output)
		if applyErr != nil {
			err = applyErr
			break
		}
		output = updated
	}
	return output, err
}

func truncateShellOutput(output string, policy ShellExecutionPolicy) CommandExecutionResult {
	totalBytes := len([]byte(output))
	lines := strings.SplitAfter(output, "\n")
	totalLines := len(lines)
	if output == "" {
		totalLines = 0
		lines = nil
	}
	truncatedByLines := false
	if policy.MaxOutputLines > 0 && len(lines) > policy.MaxOutputLines {
		lines = lines[:policy.MaxOutputLines]
		truncatedByLines = true
		output = strings.Join(lines, "")
	}
	truncatedByBytes := false
	if policy.MaxOutputBytes > 0 && len([]byte(output)) > policy.MaxOutputBytes {
		output = string([]byte(output)[:policy.MaxOutputBytes])
		truncatedByBytes = true
	}
	return CommandExecutionResult{
		Output:           output,
		TruncatedByLines: truncatedByLines,
		TruncatedByBytes: truncatedByBytes,
		TotalLines:       totalLines,
		TotalBytes:       totalBytes,
	}
}
