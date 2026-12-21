package prompts

import (
	"bytes"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"text/template"

	"github.com/projanvil/langchain-golang/core/chathistory"
	"github.com/projanvil/langchain-golang/core/messages"
)

// PromptTemplate renders a string prompt from variables.
type PromptTemplate struct {
	name      string
	template  string
	parsed    *template.Template
	partials  map[string]any
	variables []string
}

// NewPromptTemplate creates a text/template-backed prompt template.
func NewPromptTemplate(name string, templateText string) (PromptTemplate, error) {
	return NewPromptTemplateWithPartials(name, templateText, nil)
}

// NewPromptTemplateWithPartials creates a prompt template with pre-bound
// partial variables.
func NewPromptTemplateWithPartials(name string, templateText string, partials map[string]any) (PromptTemplate, error) {
	if name == "" {
		name = "prompt"
	}
	parsed, err := template.New(name).Option("missingkey=error").Parse(templateText)
	if err != nil {
		return PromptTemplate{}, err
	}
	copiedPartials := cloneMapAny(partials)
	return PromptTemplate{
		name:      name,
		template:  templateText,
		parsed:    parsed,
		partials:  copiedPartials,
		variables: templateVariables(templateText, copiedPartials),
	}, nil
}

// Format renders the prompt with variables.
func (p PromptTemplate) Format(values map[string]any) (string, error) {
	merged := p.mergePartialAndUserVariables(values)
	var buffer bytes.Buffer
	if err := p.parsed.Execute(&buffer, merged); err != nil {
		return "", fmt.Errorf("format prompt %q: %w", p.name, err)
	}
	return buffer.String(), nil
}

// FormatPrompt renders the prompt as a prompt value.
func (p PromptTemplate) FormatPrompt(values map[string]any) (StringPromptValue, error) {
	text, err := p.Format(values)
	if err != nil {
		return StringPromptValue{}, err
	}
	return StringPromptValue{Text: text}, nil
}

// Template returns the original template text.
func (p PromptTemplate) Template() string {
	return p.template
}

// InputVariables returns variables required from the caller after applying
// partial variables.
func (p PromptTemplate) InputVariables() []string {
	return append([]string(nil), p.variables...)
}

// Partial returns a copy of the prompt with additional partial variables.
//
// Python semantics (verified against langchain_core 1.4.9, libs/core
// langchain_core/prompts/base.py:289-303):
//   - partialed variables are removed from the required input set
//     (base.py:296-298 `set(self.input_variables).difference(kwargs)`),
//   - new partial values are merged over existing partials
//     (base.py:301 `{**self.partial_variables, **kwargs}`),
//   - unknown keys are NOT rejected: base.py performs no validation that
//     partial keys appear in the template, and rendering still succeeds
//     (verified at runtime: `prompt.partial(unknown='x')` stores the key and
//     leaves input variables unchanged). Python raises KeyError only for
//     variables still missing at render time (see Format).
func (p PromptTemplate) Partial(values map[string]any) (PromptTemplate, error) {
	partials := cloneMapAny(p.partials)
	if partials == nil {
		partials = map[string]any{}
	}
	maps.Copy(partials, values)
	return NewPromptTemplateWithPartials(p.name, p.template, partials)
}

// Validate checks that the expected input variables match the template after
// partial variables are applied.
func (p PromptTemplate) Validate(expected []string) error {
	got := p.InputVariables()
	slices.Sort(got)
	want := append([]string(nil), expected...)
	slices.Sort(want)
	if len(got) != len(want) {
		return fmt.Errorf("prompt variables mismatch: got %v want %v", got, want)
	}
	for i := range got {
		if got[i] != want[i] {
			return fmt.Errorf("prompt variables mismatch: got %v want %v", got, want)
		}
	}
	return nil
}

func (p PromptTemplate) mergePartialAndUserVariables(values map[string]any) map[string]any {
	return mergePartialAndUserValues(p.partials, values)
}

// mergePartialAndUserValues merges partial variables (evaluating callable
// ones) with call-time values. Call-time values override partial values,
// matching Python base.py:305-312 `_merge_partial_and_user_variables`:
// `{**partial_kwargs, **kwargs}` with callables resolved first
// (base.py:307 `v if not callable(v) else v()`).
func mergePartialAndUserValues(partials map[string]any, values map[string]any) map[string]any {
	merged := cloneMapAny(partials)
	if merged == nil {
		merged = map[string]any{}
	}
	for key, value := range merged {
		if fn, ok := value.(func() any); ok {
			merged[key] = fn()
		}
	}
	maps.Copy(merged, values)
	return merged
}

// ChatPromptPart renders zero or more chat messages.
type ChatPromptPart interface {
	FormatMessages(values map[string]any) ([]messages.Message, error)
}

// ChatMessageTemplate renders one chat message.
type ChatMessageTemplate struct {
	Role   messages.Role
	Prompt PromptTemplate
}

// NewChatMessageTemplate creates a chat message template.
func NewChatMessageTemplate(
	role messages.Role,
	name string,
	templateText string,
) (ChatMessageTemplate, error) {
	prompt, err := NewPromptTemplate(name, templateText)
	if err != nil {
		return ChatMessageTemplate{}, err
	}
	return ChatMessageTemplate{
		Role:   role,
		Prompt: prompt,
	}, nil
}

// NewChatMessageTemplateWithPartials creates a chat message template with
// pre-bound partial variables.
func NewChatMessageTemplateWithPartials(
	role messages.Role,
	name string,
	templateText string,
	partials map[string]any,
) (ChatMessageTemplate, error) {
	prompt, err := NewPromptTemplateWithPartials(name, templateText, partials)
	if err != nil {
		return ChatMessageTemplate{}, err
	}
	return ChatMessageTemplate{
		Role:   role,
		Prompt: prompt,
	}, nil
}

// Format renders the chat message.
func (t ChatMessageTemplate) Format(values map[string]any) (messages.Message, error) {
	content, err := t.Prompt.Format(values)
	if err != nil {
		return messages.Message{}, err
	}
	return messages.Message{
		Role:    t.Role,
		Content: content,
	}, nil
}

// FormatMessages renders the chat message as a single-message slice.
func (t ChatMessageTemplate) FormatMessages(values map[string]any) ([]messages.Message, error) {
	message, err := t.Format(values)
	if err != nil {
		return nil, err
	}
	return []messages.Message{message}, nil
}

// MessageContentPartTemplate renders one content block inside a rich chat
// message template.
type MessageContentPartTemplate interface {
	InputVariables() []string
	FormatContentBlock(values map[string]any) (messages.ContentBlock, bool, error)
}

// TextContentTemplate renders a text content block.
type TextContentTemplate struct {
	Prompt PromptTemplate
}

// NewTextContentTemplate creates a text content template.
func NewTextContentTemplate(name string, templateText string) (TextContentTemplate, error) {
	prompt, err := NewPromptTemplate(name, templateText)
	if err != nil {
		return TextContentTemplate{}, err
	}
	return TextContentTemplate{Prompt: prompt}, nil
}

// InputVariables returns the prompt's input variables.
func (t TextContentTemplate) InputVariables() []string {
	return t.Prompt.InputVariables()
}

// FormatContentBlock renders the template into a text content block. An empty
// rendered text yields no block (ok=false), so blank parts are dropped from
// the finished message.
func (t TextContentTemplate) FormatContentBlock(values map[string]any) (messages.ContentBlock, bool, error) {
	text, err := t.Prompt.Format(values)
	if err != nil {
		return nil, false, err
	}
	if text == "" {
		return nil, false, nil
	}
	return messages.TextBlock{Text: text}, true, nil
}

// ImagePromptTemplate renders image_url content.
type ImagePromptTemplate struct {
	Template map[string]any
}

// NewImagePromptTemplate creates an image prompt template. Template string
// values may use the same Go text/template syntax as PromptTemplate. A
// "path" key is rejected — this matches Python (removed for security):
// langchain_core 0.3.15 dropped loading images from 'path'; images must be
// specified by "url".
func NewImagePromptTemplate(template map[string]any) (ImagePromptTemplate, error) {
	if _, ok := template["path"]; ok {
		return ImagePromptTemplate{}, fmt.Errorf("image prompt template path is not supported; use url")
	}
	if _, ok := template["url"]; !ok {
		return ImagePromptTemplate{}, fmt.Errorf("image prompt template requires url")
	}
	for key, value := range template {
		if text, ok := value.(string); ok {
			if _, err := NewPromptTemplate("image-"+key, text); err != nil {
				return ImagePromptTemplate{}, err
			}
		}
	}
	return ImagePromptTemplate{Template: cloneMapAny(template)}, nil
}

// InputVariables returns the sorted, de-duplicated variables referenced by
// the template's string values (Python derives ImagePromptTemplate
// input_variables from the template the same way).
func (t ImagePromptTemplate) InputVariables() []string {
	seen := map[string]bool{}
	for _, value := range t.Template {
		text, ok := value.(string)
		if !ok {
			continue
		}
		for _, variable := range templateVariables(text, nil) {
			seen[variable] = true
		}
	}
	out := make([]string, 0, len(seen))
	for variable := range seen {
		out = append(out, variable)
	}
	slices.Sort(out)
	return out
}

// Format renders the image URL payload.
func (t ImagePromptTemplate) Format(values map[string]any) (map[string]any, error) {
	out := make(map[string]any, len(t.Template))
	for key, value := range t.Template {
		text, ok := value.(string)
		if !ok {
			out[key] = value
			continue
		}
		rendered, err := renderInlineTemplate("image-"+key, text, values)
		if err != nil {
			return nil, err
		}
		out[key] = rendered
	}
	return out, nil
}

// FormatContentBlock renders the template into an "image_url" content block
// shaped as {"image_url": payload}, mirroring Python's ImagePromptTemplate
// format output.
func (t ImagePromptTemplate) FormatContentBlock(values map[string]any) (messages.ContentBlock, bool, error) {
	payload, err := t.Format(values)
	if err != nil {
		return nil, false, err
	}
	return messages.NonStandardContentBlock{Type: "image_url", Value: map[string]any{"image_url": payload}}, true, nil
}

// DictContentTemplate renders an arbitrary dictionary content block.
type DictContentTemplate struct {
	Prompt DictPromptTemplate
}

// NewDictContentTemplate creates a dictionary content template.
func NewDictContentTemplate(template map[string]any) DictContentTemplate {
	return DictContentTemplate{Prompt: NewDictPromptTemplate(template)}
}

// InputVariables returns the sorted variables referenced anywhere in the
// nested template dictionary.
func (t DictContentTemplate) InputVariables() []string {
	seen := map[string]bool{}
	collectTemplateVariables(t.Prompt.Template, seen)
	return slices.Sorted(maps.Keys(seen))
}

// FormatContentBlock renders the template dictionary and parses the result
// into a typed content block.
func (t DictContentTemplate) FormatContentBlock(values map[string]any) (messages.ContentBlock, bool, error) {
	rendered, err := t.Prompt.Format(values)
	if err != nil {
		return nil, false, err
	}
	return messages.ParseContentBlock(rendered), true, nil
}

// RichChatMessageTemplate renders multimodal content blocks for one chat
// message.
type RichChatMessageTemplate struct {
	Role  messages.Role
	Parts []MessageContentPartTemplate
}

// NewRichChatMessageTemplate creates a multimodal chat message template.
func NewRichChatMessageTemplate(role messages.Role, parts ...MessageContentPartTemplate) RichChatMessageTemplate {
	return RichChatMessageTemplate{
		Role:  role,
		Parts: append([]MessageContentPartTemplate(nil), parts...),
	}
}

// Format renders every part into content blocks and assembles them into one
// message with the template's role. Parts that render no block (ok=false,
// e.g. empty text) are skipped.
func (t RichChatMessageTemplate) Format(values map[string]any) (messages.Message, error) {
	blocks := make([]messages.ContentBlock, 0, len(t.Parts))
	for _, part := range t.Parts {
		block, ok, err := part.FormatContentBlock(values)
		if err != nil {
			return messages.Message{}, err
		}
		if ok {
			blocks = append(blocks, block)
		}
	}
	return messages.Message{Role: t.Role, ContentBlocks: blocks}, nil
}

// FormatMessages renders the message and returns it as a single-message
// slice, satisfying ChatPromptPart.
func (t RichChatMessageTemplate) FormatMessages(values map[string]any) ([]messages.Message, error) {
	message, err := t.Format(values)
	if err != nil {
		return nil, err
	}
	return []messages.Message{message}, nil
}

// MessagesPlaceholder inserts a preformatted message list from input values.
type MessagesPlaceholder struct {
	VariableName string
	Optional     bool
	NMessages    int
}

// NewMessagesPlaceholder creates a chat message placeholder.
func NewMessagesPlaceholder(variableName string, optional bool, nMessages int) MessagesPlaceholder {
	return MessagesPlaceholder{
		VariableName: variableName,
		Optional:     optional,
		NMessages:    nMessages,
	}
}

// FormatMessages returns the provided message list, optionally truncated to the
// most recent N messages.
func (p MessagesPlaceholder) FormatMessages(values map[string]any) ([]messages.Message, error) {
	value, ok := values[p.VariableName]
	if !ok {
		if p.Optional {
			return nil, nil
		}
		return nil, fmt.Errorf("missing messages placeholder variable %q", p.VariableName)
	}
	out, err := convertToMessages(value)
	if err != nil {
		return nil, fmt.Errorf("format messages placeholder %q: %w", p.VariableName, err)
	}
	if p.NMessages > 0 && len(out) > p.NMessages {
		out = out[len(out)-p.NMessages:]
	}
	return out, nil
}

// ChatPromptTemplate renders a sequence of chat messages.
type ChatPromptTemplate struct {
	Messages []ChatMessageTemplate
	Parts    []ChatPromptPart
	partials map[string]any
}

// NewChatPromptTemplate creates a chat prompt template.
func NewChatPromptTemplate(messageTemplates ...ChatMessageTemplate) ChatPromptTemplate {
	parts := make([]ChatPromptPart, len(messageTemplates))
	for i := range messageTemplates {
		parts[i] = messageTemplates[i]
	}
	return ChatPromptTemplate{
		Messages: append([]ChatMessageTemplate(nil), messageTemplates...),
		Parts:    parts,
	}
}

// NewChatPromptTemplateFromParts creates a chat prompt template from mixed
// message templates and placeholders.
func NewChatPromptTemplateFromParts(parts ...ChatPromptPart) ChatPromptTemplate {
	return ChatPromptTemplate{Parts: append([]ChatPromptPart(nil), parts...)}
}

// Partial returns a copy of the chat prompt template with some input
// variables already filled in.
//
// Semantics verified against langchain_core 1.4.9 (chat.py:1230-1261 and
// base.py:289-312):
//   - partialed variables are removed from the required input set
//     (base.py:296-298), so InputVariables no longer lists them;
//   - new partial values are merged over existing partials, so a later
//     Partial overrides an earlier partial value for the same key
//     (base.py:301);
//   - at render time call values override partial values
//     (base.py:305-312 `{**partial_kwargs, **kwargs}`), and callable partials
//     are evaluated then (base.py:307);
//   - unknown keys are NOT rejected (chat.py:1230-1261 performs no such
//     validation; verified at runtime that partial(zzz='x') succeeds). A
//     variable still missing at render time raises KeyError in Python and an
//     error here.
func (p ChatPromptTemplate) Partial(values map[string]any) ChatPromptTemplate {
	partials := cloneMapAny(p.partials)
	if partials == nil {
		partials = map[string]any{}
	}
	maps.Copy(partials, values)
	out := p
	out.partials = partials
	return out
}

// InputVariables returns the variables required by the message templates
// after applying partial variables, mirroring Python chat.py:1036-1103
// (validate_input_variables): the union over all message templates minus
// partial variables. Required placeholders contribute their variable name;
// optional placeholders are excluded because they default to an empty message
// list (chat.py:1073-1078).
func (p ChatPromptTemplate) InputVariables() []string {
	seen := map[string]bool{}
	collect := func(variables []string) {
		for _, variable := range variables {
			seen[variable] = true
		}
	}
	if len(p.Parts) == 0 {
		for _, messageTemplate := range p.Messages {
			collect(messageTemplate.Prompt.InputVariables())
		}
	} else {
		for _, part := range p.Parts {
			switch typed := part.(type) {
			case ChatMessageTemplate:
				collect(typed.Prompt.InputVariables())
			case MessagesPlaceholder:
				if !typed.Optional {
					seen[typed.VariableName] = true
				}
			case RichChatMessageTemplate:
				for _, contentPart := range typed.Parts {
					collect(contentPart.InputVariables())
				}
			default:
				if provider, ok := part.(interface{ InputVariables() []string }); ok {
					collect(provider.InputVariables())
				}
			}
		}
	}
	for key := range p.partials {
		delete(seen, key)
	}
	return slices.Sorted(maps.Keys(seen))
}

// FormatMessages renders all messages in order.
func (p ChatPromptTemplate) FormatMessages(values map[string]any) ([]messages.Message, error) {
	values = mergePartialAndUserValues(p.partials, values)
	if len(p.Parts) == 0 {
		out := make([]messages.Message, len(p.Messages))
		for i, messageTemplate := range p.Messages {
			message, err := messageTemplate.Format(values)
			if err != nil {
				return nil, err
			}
			out[i] = message
		}
		return out, nil
	}
	out := []messages.Message{}
	for _, part := range p.Parts {
		rendered, err := part.FormatMessages(values)
		if err != nil {
			return nil, err
		}
		out = append(out, rendered...)
	}
	return out, nil
}

// FormatPrompt renders all messages as a chat prompt value.
func (p ChatPromptTemplate) FormatPrompt(values map[string]any) (ChatPromptValue, error) {
	rendered, err := p.FormatMessages(values)
	if err != nil {
		return ChatPromptValue{}, err
	}
	return ChatPromptValue{Messages: rendered}, nil
}

func convertToMessages(value any) ([]messages.Message, error) {
	switch typed := value.(type) {
	case []messages.Message:
		return append([]messages.Message(nil), typed...), nil
	case messages.Message:
		return []messages.Message{typed}, nil
	case []any:
		out := make([]messages.Message, 0, len(typed))
		for _, item := range typed {
			message, err := convertOneMessage(item)
			if err != nil {
				return nil, err
			}
			out = append(out, message)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("expected a list of messages, got %T", value)
	}
}

func convertOneMessage(value any) (messages.Message, error) {
	switch typed := value.(type) {
	case messages.Message:
		return typed, nil
	case map[string]any:
		role, _ := typed["role"].(string)
		content, _ := typed["content"].(string)
		if role == "" {
			return messages.Message{}, fmt.Errorf("message map is missing role")
		}
		return messages.Message{Role: messages.Role(role), Content: content}, nil
	case []string:
		if len(typed) != 2 {
			return messages.Message{}, fmt.Errorf("message tuple should have role and content")
		}
		return messages.Message{Role: messages.Role(typed[0]), Content: typed[1]}, nil
	default:
		return messages.Message{}, fmt.Errorf("expected message, map, or role/content pair, got %T", value)
	}
}

func templateVariables(templateText string, partials map[string]any) []string {
	re := regexp.MustCompile(`{{\s*\.([A-Za-z_][A-Za-z0-9_]*)`)
	matches := re.FindAllStringSubmatch(templateText, -1)
	seen := map[string]bool{}
	for _, match := range matches {
		if len(match) < 2 {
			continue
		}
		name := match[1]
		if _, partial := partials[name]; partial {
			continue
		}
		seen[name] = true
	}
	return slices.Sorted(maps.Keys(seen))
}

func collectTemplateVariables(value any, seen map[string]bool) {
	switch typed := value.(type) {
	case string:
		for _, variable := range templateVariables(typed, nil) {
			seen[variable] = true
		}
	case map[string]any:
		for _, child := range typed {
			collectTemplateVariables(child, seen)
		}
	case []any:
		for _, child := range typed {
			collectTemplateVariables(child, seen)
		}
	}
}

// PromptValue is a formatted prompt that can be rendered as string or chat
// messages.
type PromptValue interface {
	ToString() string
	ToMessages() []messages.Message
}

// StringPromptValue is a formatted string prompt.
type StringPromptValue struct {
	Text string
}

// ToString returns the prompt text.
func (v StringPromptValue) ToString() string { return v.Text }

// ToMessages converts the prompt text to one human message.
func (v StringPromptValue) ToMessages() []messages.Message {
	return []messages.Message{messages.Human(v.Text)}
}

// ChatPromptValue is a formatted chat prompt.
type ChatPromptValue struct {
	Messages []messages.Message
}

// ToString returns a readable chat transcript.
func (v ChatPromptValue) ToString() string {
	return chathistory.BufferString(v.Messages)
}

// ToMessages returns a defensive copy of the chat messages.
func (v ChatPromptValue) ToMessages() []messages.Message {
	out := make([]messages.Message, len(v.Messages))
	copy(out, v.Messages)
	return out
}
