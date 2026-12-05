package graph

import (
	"context"

	"github.com/projanvil/langchain-golang/core/callbacks"
)

// ToolsPayload is the payload carried by a StreamTools chunk. The Event key
// discriminates the four shapes, matching Python's ToolsPayload TypedDict.
type ToolsPayload = map[string]any

// toolsBridge maps tool callback events onto the run's tools stream. Go tool
// implementations emit these events through callbacks.ManagerFromContext;
// langchain/tools.ToolNode emits start/end/error for every call.
type toolsBridge struct {
	emitter *streamEmitter
}

func (h *toolsBridge) RawPayloads() bool { return true }

func (h *toolsBridge) HandleEvent(_ context.Context, event callbacks.Event) error {
	var name string
	switch event.Kind {
	case callbacks.EventToolStart:
		name = "tool-started"
	case callbacks.EventToolDelta:
		name = "tool-output-delta"
	case callbacks.EventToolEnd:
		name = "tool-finished"
	case callbacks.EventToolError:
		name = "tool-error"
	default:
		return nil
	}
	payload := ToolsPayload{
		"event":        name,
		"tool_call_id": event.RunID,
	}
	if event.Name != "" {
		payload["tool_name"] = event.Name
	}
	if event.Input != nil {
		payload["input"] = event.Input
	}
	if event.Chunk != nil {
		payload["delta"] = event.Chunk
	}
	if event.Output != nil {
		payload["output"] = event.Output
	}
	if event.Error != "" {
		payload["message"] = event.Error
	}
	h.emitter.emit(StreamTools, payload)
	return nil
}
