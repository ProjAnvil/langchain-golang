package openai

import (
	"log/slog"
	"strings"

	"github.com/projanvil/langchain-golang/core/messages"
	"github.com/projanvil/langchain-golang/core/runnables"
	"github.com/projanvil/langchain-golang/core/structuredoutput"
)

// BindStructuredOutput binds model for provider-native structured output and
// parses the result into T — the OpenAI-flavored front door to
// structuredoutput.BindOptions (named distinctly to avoid confusion with it).
// It ports the incompatible-model branch of BaseChatOpenAI.with_structured_output
// (base.py:2935-2945): on a model name that predates OpenAI's Structured
// Outputs API — gpt-3* prefixes, gpt-4-* prefixes, or exactly "gpt-4" (the
// pattern excludes the gpt-4o family, which does not start with "gpt-4-") —
// it warns and rewrites opts.Method to function_calling before delegating.
// Python's pydantic-v1 branch has no Go analog (see the core package's
// is_pydantic_schema notes).
//
// The model name is read through the optional ModelName method this
// package's ChatModel implements; a model type without it skips the check
// and delegates unchanged.
func BindStructuredOutput[M structuredoutput.JSONSchemaModel[M], T any](
	model M,
	opts structuredoutput.Options,
) (runnables.Runnable[[]messages.Message, T], error) {
	if named, ok := any(model).(interface{ ModelName() string }); ok {
		if name := named.ModelName(); incompatibleStructuredModel(name) {
			slog.Warn("Cannot use method='json_schema' with model " + name +
				" since it doesn't support OpenAI's Structured Output API. You can" +
				" see supported models here:" +
				" https://platform.openai.com/docs/guides/structured-outputs#supported-models." +
				" To fix this warning, set `method='function_calling'." +
				" Overriding to method='function_calling'.")
			opts.Method = structuredoutput.MethodFunctionCalling
		}
	}
	return structuredoutput.BindOptions[M, T](model, opts)
}

// incompatibleStructuredModel reports whether the model name predates the
// Structured Outputs API (base.py:2936-2940): gpt-3* / gpt-4-* prefixes or
// exactly "gpt-4". gpt-4o* does not match (no "gpt-4-" prefix).
func incompatibleStructuredModel(name string) bool {
	return name != "" &&
		(strings.HasPrefix(name, "gpt-3") ||
			strings.HasPrefix(name, "gpt-4-") ||
			name == "gpt-4")
}
