package messages

import (
	"crypto/rand"
	"fmt"
	"sync/atomic"
)

var autoIDFallback atomic.Uint64

// autoUUID returns a UUID4 string without the lc_ prefix. messages cannot
// import core/utils: core/utils already imports messages for tool conversion.
func autoUUID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}

func nextAutoFallback() string {
	return fmt.Sprintf("00000000-0000-4000-8000-%012x", autoIDFallback.Add(1))
}
