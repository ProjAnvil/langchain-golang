// Package anthropic adapts langchain-golang chat calls to Anthropic's Messages
// API. ChatModel implements core/language.ChatModel (Invoke/Batch/Stream),
// core/language.StructuredCaller (InvokeStructured via the function_calling
// method — Python's with_structured_output default),
// core/language.StructuredStreamer (StreamStructured: json_schema text path
// or function_calling tool-args projection, both with stream-end stop-reason
// validation), and structuredoutput.JSONSchemaModel (WithStructuredOutput →
// output_config.format={"type":"json_schema","schema":transformSchema(...)}).
//
// Structured output has two supported methods, like Python's
// with_structured_output (chat_models.py:3361-3416): function_calling (the
// default of BindStructuredOutput) and json_schema
// (Options.Method=MethodJSONSchema). include_raw envelopes come via
// core/structuredoutput.BindOptionsWithRaw — satisfiable since
// WithStructuredOutput exists — and BindStructuredOutput threads the
// last-text-block projection (LastTextBlockText) into both the invoke parse
// and every streaming re-selection, mirroring langchain-anthropic's
// _LastTextBlock parser mixin (output_parsers.py:134-165).
//
// Limitation: the native InvokeStructured path (used by agents'
// ProviderStrategy through language.InvokeStructured) runs under the model
// interface, which carries no run-metadata channel, so it cannot attach
// Python's ls_structured_output_format run metadata. The
// BindStructuredOutput/structuredoutput.BindOptions path threads it through
// runnables.WithMetadata instead.
//
// Importing this package self-registers the "anthropic" factory into
// langchain/chatmodels, so WithAgentModel("anthropic:<model>") resolves
// end-to-end. ANTHROPIC_API_KEY / ANTHROPIC_API_URL / ANTHROPIC_BASE_URL are
// read from the environment by the self-registered factory.
package anthropic
