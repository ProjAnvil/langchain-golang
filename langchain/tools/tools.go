package tools

import core "github.com/projanvil/langchain-golang/core/tools"

// Result is the value returned by a tool invocation, re-exported from
// core/tools (Python's langchain.tools, backed by langchain_core.tools).
type Result = core.Result

// Tool is the shared executable tool contract, re-exported from core/tools.
type Tool = core.Tool

// Simple is a single-input string tool (Python's classic @tool behavior),
// re-exported from core/tools.
type Simple = core.Simple

// Func is a tool backed by a Go function and an explicit args schema,
// re-exported from core/tools.
type Func = core.Func

// RetrieverToolOptions configures CreateRetrieverTool, re-exported from
// core/tools.
type RetrieverToolOptions = core.RetrieverToolOptions

// Tool constructors and helpers re-exported from core/tools.
var (
	NewSimple                    = core.NewSimple
	NewFunc                      = core.NewFunc
	NewStructuredFunc            = core.NewStructuredFunc
	ValidateArgsSchema           = core.ValidateArgsSchema
	RenderTextDescription        = core.RenderTextDescription
	RenderTextDescriptionAndArgs = core.RenderTextDescriptionAndArgs
	ToFunctionSpec               = core.ToFunctionSpec
	ToOpenAIToolSpec             = core.ToOpenAIToolSpec
	CreateRetrieverTool          = core.CreateRetrieverTool
)
