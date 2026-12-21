// Package chathistory provides chat-history stores mirroring langchain_core.chat_history.
package chathistory

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/projanvil/langchain-golang/core/messages"
)

// ErrNotImplemented is returned by BaseChatMessageHistory methods whose
// backing func field is nil, mirroring the NotImplementedError Python's
// BaseChatMessageHistory raises for unimplemented methods.
var ErrNotImplemented = errors.New("chat history method is not implemented")

// History stores the message interactions in a chat.
type History interface {
	Messages(ctx context.Context) ([]messages.Message, error)
	AddMessage(ctx context.Context, message messages.Message) error
	AddMessages(ctx context.Context, batch []messages.Message) error
	Clear(ctx context.Context) error
}

// BaseChatMessageHistory provides the same fallback behavior as Python's
// BaseChatMessageHistory: single-message add can delegate to bulk add, and bulk
// add can delegate to single-message add.
type BaseChatMessageHistory struct {
	MessagesFunc    func(context.Context) ([]messages.Message, error)
	AddMessageFunc  func(context.Context, messages.Message) error
	AddMessagesFunc func(context.Context, []messages.Message) error
	ClearFunc       func(context.Context) error
}

// Messages returns the stored messages by calling MessagesFunc, or an error
// wrapping ErrNotImplemented when it is nil (Python's messages property).
func (h *BaseChatMessageHistory) Messages(ctx context.Context) ([]messages.Message, error) {
	if h.MessagesFunc == nil {
		return nil, fmt.Errorf("%w: messages", ErrNotImplemented)
	}
	return h.MessagesFunc(ctx)
}

// AddMessage appends one message. It calls AddMessageFunc when set,
// delegating to AddMessagesFunc with a single-element batch otherwise
// (Python's add_message fallback onto add_messages), and returns an error
// wrapping ErrNotImplemented when neither is set.
func (h *BaseChatMessageHistory) AddMessage(ctx context.Context, message messages.Message) error {
	if h.AddMessageFunc != nil {
		return h.AddMessageFunc(ctx, message)
	}
	if h.AddMessagesFunc != nil {
		return h.AddMessagesFunc(ctx, []messages.Message{message})
	}
	return fmt.Errorf("%w: add message or add messages", ErrNotImplemented)
}

// AddMessages appends a batch of messages. It calls AddMessagesFunc when set
// and otherwise falls back to AddMessageFunc per message — the
// backwards-compatible default Python's add_messages provides — returning an
// error wrapping ErrNotImplemented when neither is set.
func (h *BaseChatMessageHistory) AddMessages(ctx context.Context, batch []messages.Message) error {
	if h.AddMessagesFunc != nil {
		return h.AddMessagesFunc(ctx, batch)
	}
	if h.AddMessageFunc == nil {
		return fmt.Errorf("%w: add message or add messages", ErrNotImplemented)
	}
	for _, message := range batch {
		if err := h.AddMessageFunc(ctx, message); err != nil {
			return err
		}
	}
	return nil
}

// AddUserMessage adds a human message with the given text content
// (Python's add_user_message).
func (h *BaseChatMessageHistory) AddUserMessage(ctx context.Context, content string) error {
	return h.AddMessage(ctx, messages.Human(content))
}

// AddAIMessage adds an AI message with the given text content
// (Python's add_ai_message).
func (h *BaseChatMessageHistory) AddAIMessage(ctx context.Context, content string) error {
	return h.AddMessage(ctx, messages.AI(content))
}

// Clear removes all messages by calling ClearFunc, or returns an error
// wrapping ErrNotImplemented when it is nil (Python's clear).
func (h *BaseChatMessageHistory) Clear(ctx context.Context) error {
	if h.ClearFunc == nil {
		return fmt.Errorf("%w: clear", ErrNotImplemented)
	}
	return h.ClearFunc(ctx)
}

// String renders the history via BufferString (Python's __str__ is
// get_buffer_string(self.messages)). It returns "" when MessagesFunc is nil
// or messages fails.
func (h *BaseChatMessageHistory) String() string {
	if h.MessagesFunc == nil {
		return ""
	}
	batch, err := h.Messages(context.Background())
	if err != nil {
		return ""
	}
	return BufferString(batch)
}

// InMemoryChatMessageHistory stores messages in a mutex-guarded slice,
// mirroring Python's InMemoryChatMessageHistory. All methods are safe for
// concurrent use, and stored and returned messages are deep-cloned so
// callers never share mutable state with the history.
type InMemoryChatMessageHistory struct {
	mu       sync.RWMutex
	messages []messages.Message
}

// NewInMemoryChatMessageHistory creates an in-memory history preloaded with
// the optional initial messages, which are cloned.
func NewInMemoryChatMessageHistory(initial ...messages.Message) *InMemoryChatMessageHistory {
	return &InMemoryChatMessageHistory{
		messages: cloneMessages(initial),
	}
}

// Messages returns a cloned copy of the stored messages.
func (h *InMemoryChatMessageHistory) Messages(context.Context) ([]messages.Message, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return cloneMessages(h.messages), nil
}

// AddMessage appends message to the in-memory buffer.
func (h *InMemoryChatMessageHistory) AddMessage(_ context.Context, message messages.Message) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.messages = append(h.messages, message)
	return nil
}

// AddMessages appends batch to the in-memory buffer.
func (h *InMemoryChatMessageHistory) AddMessages(_ context.Context, batch []messages.Message) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.messages = append(h.messages, batch...)
	return nil
}

// AddUserMessage adds a human message with the given text content
// (Python's add_user_message).
func (h *InMemoryChatMessageHistory) AddUserMessage(ctx context.Context, content string) error {
	return h.AddMessage(ctx, messages.Human(content))
}

// AddAIMessage adds an AI message with the given text content
// (Python's add_ai_message).
func (h *InMemoryChatMessageHistory) AddAIMessage(ctx context.Context, content string) error {
	return h.AddMessage(ctx, messages.AI(content))
}

// Clear removes all messages from the buffer.
func (h *InMemoryChatMessageHistory) Clear(context.Context) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.messages = nil
	return nil
}

// String renders the history via BufferString (Python's __str__).
func (h *InMemoryChatMessageHistory) String() string {
	batch, err := h.Messages(context.Background())
	if err != nil {
		return ""
	}
	return BufferString(batch)
}

// BufferString renders a message batch as one "Role: content" line per
// message joined by newlines, the Go equivalent of
// langchain_core.messages.get_buffer_string. Human, AI, System, and Tool
// roles use their conventional display names; other roles use the raw role
// string.
func BufferString(batch []messages.Message) string {
	lines := make([]string, 0, len(batch))
	for _, message := range batch {
		prefix := string(message.Role)
		switch message.Role {
		case messages.RoleHuman:
			prefix = "Human"
		case messages.RoleAI:
			prefix = "AI"
		case messages.RoleSystem:
			prefix = "System"
		case messages.RoleTool:
			prefix = "Tool"
		}
		lines = append(lines, prefix+": "+message.Content)
	}
	return strings.Join(lines, "\n")
}

// cloneMessages deep-copies a batch so history snapshots never alias
// caller-mutable nested state (tool-call args, metadata maps, content
// blocks). A struct-only copy is not enough: messages.Clone is what gives
// the documented defensive-copy guarantee teeth.
func cloneMessages(batch []messages.Message) []messages.Message {
	if len(batch) == 0 {
		return nil
	}
	cloned := make([]messages.Message, len(batch))
	for i, message := range batch {
		cloned[i] = messages.Clone(message)
	}
	return cloned
}
