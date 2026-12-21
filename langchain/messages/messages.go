package messages

import core "github.com/projanvil/langchain-golang/core/messages"

// Role is a message role ("system", "human", "ai", "tool"), re-exported from
// core/messages (Python's langchain.messages, backed by langchain_core.messages).
type Role = core.Role

// ContentBlock is the sealed interface for normalized multimodal content
// blocks (text, image, audio, file, ...), re-exported from core/messages.
type ContentBlock = core.ContentBlock

// ToolCall is a tool invocation requested by the model, re-exported from
// core/messages.
type ToolCall = core.ToolCall

// UsageMetadata carries token usage accounting for a message, re-exported
// from core/messages.
type UsageMetadata = core.UsageMetadata

// Message is the common chat message shape used across providers,
// re-exported from core/messages.
type Message = core.Message

// Role constants re-exported from core/messages.
const (
	RoleSystem = core.RoleSystem
	RoleHuman  = core.RoleHuman
	RoleAI     = core.RoleAI
	RoleTool   = core.RoleTool
)

// Message constructors and stable JSON codecs re-exported from core/messages.
var (
	System              = core.System
	Human               = core.Human
	AI                  = core.AI
	Tool                = core.Tool
	MarshalJSONStable   = core.MarshalJSONStable
	UnmarshalJSONStable = core.UnmarshalJSONStable
)
