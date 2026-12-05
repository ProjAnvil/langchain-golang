package tools

import (
	"context"
	"fmt"

	"github.com/projanvil/langchain-golang/core/callbacks"
)

// EmitOutputDelta publishes a partial tool output as a callback event. It is
// the Go analog of Python's ToolRuntime.emit_output_delta (#9778); tools call
// it explicitly because Go has no injected ToolRuntime.
func EmitOutputDelta(ctx context.Context, toolCallID string, delta any) error {
	manager, ok := callbacks.ManagerFromContext(ctx)
	if !ok || manager.Empty() {
		return nil
	}
	return manager.Emit(ctx, callbacks.Event{
		Kind:  callbacks.EventToolDelta,
		RunID: toolCallID,
		Chunk: delta,
	})
}

func emitToolEvent(ctx context.Context, kind callbacks.EventKind, call ToolCallRequest, err error, output any) {
	manager, ok := callbacks.ManagerFromContext(ctx)
	if !ok || manager.Empty() {
		return
	}
	event := callbacks.Event{
		Kind:  kind,
		Name:  call.ToolCall.Name,
		RunID: toolID(call),
		Input: call.ToolCall.Args,
	}
	if err != nil {
		event.Error = err.Error()
		event.Err = err
	}
	if output != nil {
		event.Output = output
	}
	_ = manager.Emit(ctx, event)
}

// toolID returns the call id for callback events.
func toolID(call ToolCallRequest) string {
	if call.ToolCall.ID != "" {
		return call.ToolCall.ID
	}
	return fmt.Sprintf("tool-%s", call.ToolCall.Name)
}
