package messages

import (
	"encoding/json"
	"strings"
)

// MergeChunk folds a streamed message chunk into the accumulated message, the
// Go counterpart of AIMessageChunk.__add__ → add_ai_message_chunks
// (langchain_core/messages/ai.py:644-735) as used by the cumulative streaming
// parsers (output_parsers/transform.py:140). Field behavior, mirroring
// ai.py:675-735:
//
//   - Content concatenates (merge_content over plain string content);
//   - ContentBlocks merge by block index — a TextBlock delta whose Index
//     matches an accumulated text block appends to that block's text, other
//     blocks append (merge_content's index-aligned dict merge);
//   - ToolCalls merge by ID (falling back to an empty-ID name match): Args
//     deep-merge via MergeDicts (ai.py:664-669 uses merge_dicts for kwargs;
//     Go reuses the same helper for tool args, the structured-output analog),
//     the first non-empty Name wins;
//   - AdditionalKwargs and ResponseMetadata merge via MergeDicts;
//   - UsageMetadata sums field-wise via AddUsage, but only when either side
//     carries usage at all — with none present the result stays zero, Python's
//     usage_metadata=None gate (ai.py:692-697);
//   - ID picks the best-ranked chunk id via PreferMessageChunkID
//     (ai.py:717-735);
//   - InvalidToolCalls append.
//
// Python semantics are kept verbatim here even where a work-item draft said
// "override": merge_dicts concatenates same-key strings, deep-merges nested
// dicts and merges lists (_merge.py:6-95), and add_usage accumulates
// (ai.py:737-785) — override semantics would silently drop streamed metadata
// the same way Python declines to.
//
// Documented structural divergences (Go message model, not merge rules):
//
//   - add_ai_message_chunks merges raw tool_call_chunks (string args
//     concatenated by index) and re-parses them into calls; the Go message
//     model carries parsed ToolCalls, so deltas that arrive as argument maps
//     merge through MergeDicts instead. Partners whose wire deltas are
//     partial JSON text accumulate that text before decoding (see each
//     adapter).
//   - Python rebuilds the result chunk without `name` (ai.py:726-734 never
//     passes it, base.py:126), so a merged Python chunk has name=None; Go
//     keeps the first non-empty Name because the Go Message carries name as
//     part of its identity.
//   - Python re-derives invalid_tool_calls from the merged tool_call_chunks
//     validators (ai.py:521-574); the Go model keeps parsed InvalidToolCalls
//     and appends them.
func MergeChunk(acc, chunk Message) Message {
	if isEmptyChunkBase(acc) {
		return Clone(chunk)
	}
	merged := Clone(acc)
	merged.Content = acc.Content + chunk.Content
	merged.ContentBlocks = mergeContentBlocks(acc.ContentBlocks, chunk.ContentBlocks)
	merged.ToolCalls = mergeToolCalls(acc.ToolCalls, chunk.ToolCalls)
	merged.InvalidToolCalls = append(
		append([]InvalidToolCall(nil), acc.InvalidToolCalls...),
		chunk.InvalidToolCalls...)
	merged.AdditionalKwargs = MergeDicts(acc.AdditionalKwargs, chunk.AdditionalKwargs)
	merged.ResponseMetadata = MergeDicts(acc.ResponseMetadata, chunk.ResponseMetadata)
	// Python gates the usage sum on either side carrying usage metadata and
	// leaves usage_metadata=None when neither does (ai.py:692-697); the zero
	// UsageMetadata is the Go None.
	if acc.UsageMetadata != (UsageMetadata{}) || chunk.UsageMetadata != (UsageMetadata{}) {
		merged.UsageMetadata = AddUsage(acc.UsageMetadata, chunk.UsageMetadata)
	}
	if merged.Name == "" {
		merged.Name = chunk.Name
	}
	merged.ID = PreferMessageChunkID(acc.ID, chunk.ID)
	return merged
}

// isEmptyChunkBase reports whether acc carries nothing yet, making the chunk
// itself the accumulation base (Python's acc_gen starts as None and the first
// chunk becomes it, transform.py:128-140).
func isEmptyChunkBase(acc Message) bool {
	return acc.Role == "" &&
		acc.Content == "" &&
		len(acc.ContentBlocks) == 0 &&
		len(acc.ToolCalls) == 0 &&
		len(acc.InvalidToolCalls) == 0 &&
		len(acc.AdditionalKwargs) == 0 &&
		len(acc.ResponseMetadata) == 0 &&
		acc.UsageMetadata == (UsageMetadata{})
}

// mergeContentBlocks merges chunk content blocks into acc. TextBlock deltas
// with a matching Index append to the accumulated block's text; everything
// else appends as a new block.
func mergeContentBlocks(acc []ContentBlock, chunk []ContentBlock) []ContentBlock {
	if len(chunk) == 0 {
		return cloneBlocks(acc)
	}
	merged := cloneBlocks(acc)
	for _, block := range chunk {
		if delta, ok := block.(TextBlock); ok && delta.Index != nil {
			match := -1
			for i, existing := range merged {
				live, ok := existing.(TextBlock)
				if !ok || live.Index == nil {
					continue
				}
				if blockIndexKey(live.Index) == blockIndexKey(delta.Index) {
					match = i
					break
				}
			}
			if match >= 0 {
				live := merged[match].(TextBlock)
				live.Text += delta.Text
				if live.ID == "" {
					live.ID = delta.ID
				}
				merged[match] = live
				continue
			}
		}
		merged = append(merged, CloneBlock(block))
	}
	return merged
}

// blockIndexKey renders a block Index as a comparison key. Index arrives as
// any (int from Go literals, float64 from decoded JSON), so the key goes
// through a JSON render where 0 and 0.0 collide — matching Python's dict
// equality, where 0 == 0.0.
func blockIndexKey(index any) string {
	data, err := json.Marshal(index)
	if err != nil {
		return ""
	}
	return string(data)
}

// mergeToolCalls merges chunk tool calls into acc by ID (an empty chunk ID
// matches an accumulated call with an empty ID and the same Name — the
// position-analog of Python's tool_call_chunks index merge).
func mergeToolCalls(acc []ToolCall, chunk []ToolCall) []ToolCall {
	if len(chunk) == 0 {
		return cloneToolCalls(acc)
	}
	merged := cloneToolCalls(acc)
	for _, call := range chunk {
		match := -1
		for i, existing := range merged {
			if call.ID != "" {
				if existing.ID == call.ID {
					match = i
					break
				}
				continue
			}
			if existing.ID == "" && existing.Name == call.Name {
				match = i
				break
			}
		}
		if match < 0 {
			merged = append(merged, ToolCall{
				ID:   call.ID,
				Name: call.Name,
				Args: call.Args,
			})
			continue
		}
		existing := merged[match]
		existing.Args = MergeDicts(existing.Args, call.Args)
		if existing.Name == "" {
			existing.Name = call.Name
		}
		if existing.ID == "" {
			existing.ID = call.ID
		}
		merged[match] = existing
	}
	return merged
}

// ToolArgsDelta extracts the concatenated tool-call argument deltas of one
// streamed chunk and reports whether the chunk carries a tool call at all.
// It is the shared text projection of the streamed function_calling
// structured-output faces: the argument text is the partial JSON a
// cumulative parser must accumulate (Python's JsonOutputKeyToolsParser
// parsing message.tool_calls progressively,
// langchain_core/output_parsers/openai_tools.py:249-303), so a
// structured-output stream wrapper forwards ONLY this text — plain text
// deltas would pollute the accumulated JSON. ToolCallChunkBlock argument
// slices concatenate (the wire's partial-JSON deltas, one per chunk);
// ToolCallBlock counts as tool-call evidence but contributes no text (an
// assembled call carries a map, not the raw delta text — partners whose
// streams deliver complete calls project them separately).
func ToolArgsDelta(chunk Message) (string, bool) {
	var args strings.Builder
	sawToolCall := false
	for _, block := range chunk.ContentBlocks {
		switch b := block.(type) {
		case ToolCallChunkBlock:
			sawToolCall = true
			args.WriteString(b.Args)
		case ToolCallBlock:
			sawToolCall = true
		}
	}
	return args.String(), sawToolCall
}

// ToolArgsFilter is the stateful key_name filter of the streamed
// function_calling structured-output faces. Python's
// JsonOutputKeyToolsParser.parse_result filters the parsed tool calls on
// key_name and returns None when only other tools were called
// (openai_tools.py:305-312) — a call for any OTHER tool never reaches the
// structured output. The Go projection streams the matching tool's argument
// text into the cumulative parser instead, so the same filter lives on the
// wire side: only the expected structured tool's argument slices project.
//
// Wire shapes name a tool once, on the chunk that opens the call (Chat
// Completions and Responses function-call items, Anthropic
// content_block_start), while the argument slices that follow carry only the
// wire index — so a name-bearing tool-call chunk registers its index as
// active when the name matches, and later name-less slices forward only for
// active indexes. A call whose name never arrives projects nothing (Python:
// the merged tool_call_chunks re-parse without a usable name and the
// key_name filter rejects them). Delta's sawToolCall stays true for ANY tool
// call — Python's no-tool-call stream-end admonition
// (_raise_if_no_tool_calls, chat_models.py:3041-3051) keys on tool calls
// generally, not on the structured one. An empty toolName disables the
// filter (every slice projects), the pre-filter behavior.
type ToolArgsFilter struct {
	toolName string
	active   map[string]bool
}

// NewToolArgsFilter filters tool-args deltas to the named structured tool.
func NewToolArgsFilter(toolName string) *ToolArgsFilter {
	return &ToolArgsFilter{toolName: toolName, active: map[string]bool{}}
}

// Delta extracts one chunk's matching argument text and reports whether the
// chunk carried a tool call at all (any tool, matching or not).
func (f *ToolArgsFilter) Delta(chunk Message) (string, bool) {
	if f.toolName == "" {
		return ToolArgsDelta(chunk)
	}
	var args strings.Builder
	sawToolCall := false
	for _, block := range chunk.ContentBlocks {
		switch b := block.(type) {
		case ToolCallChunkBlock:
			sawToolCall = true
			if b.Name != "" {
				// The chunk that names the call: activate its wire index for
				// the expected tool only.
				if b.Name == f.toolName {
					f.active[indexStateKey(b.Index)] = true
					args.WriteString(b.Args)
				}
				continue
			}
			// A name-less args slice forwards only when its wire index
			// belongs to the expected tool.
			if f.active[indexStateKey(b.Index)] {
				args.WriteString(b.Args)
			}
		case ToolCallBlock:
			// An assembled call is tool-call evidence but contributes no
			// delta text (its args ride a map, not the raw slice text —
			// partners whose streams deliver complete calls project them
			// separately).
			sawToolCall = true
		}
	}
	return args.String(), sawToolCall
}

// indexStateKey renders a wire block index as a filter-state key (same JSON
// equality as blockIndexKey: 0 == 0.0, Python dict-key semantics).
func indexStateKey(index any) string { return blockIndexKey(index) }
