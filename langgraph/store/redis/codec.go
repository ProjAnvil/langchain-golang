package redis

import (
	"encoding/json"
	"fmt"
	"strconv"
	"time"

	"github.com/projanvil/langchain-golang/langgraph/checkpoint"
	"github.com/projanvil/langchain-golang/langgraph/store"
)

// storedItem pairs the decoded store.Item with its per-field vectors.
type storedItem struct {
	item    store.Item
	vectors map[string][]float64
}

// encodeStoredItem projects one Put into HASH field pairs, the counterpart
// of checkpoint/redis codec.go's encodeCheckpoint. The value goes through
// the serde (type tag plus data) so typed values — int, []string, nested
// ints, messages — round-trip exactly instead of degrading to JSON-decoded
// float64/[]any; timestamps are unix microseconds, the granularity Python's
// store writes (int(datetime.now().timestamp() * 1_000_000)).
func encodeStoredItem(namespace []string, key, vtyp string, value []byte, now time.Time, vectors map[string][]float64) (map[string]any, error) {
	nsJSON, err := json.Marshal(namespace)
	if err != nil {
		return nil, fmt.Errorf("encode namespace: %w", err)
	}
	fields := map[string]any{
		fieldNamespace: string(nsJSON),
		fieldKey:       key,
		fieldValueType: vtyp,
		fieldValue:     string(value),
		fieldCreatedAt: strconv.FormatInt(now.UnixMicro(), 10),
		fieldUpdatedAt: strconv.FormatInt(now.UnixMicro(), 10),
	}
	if len(vectors) > 0 {
		vecJSON, err := json.Marshal(vectors)
		if err != nil {
			return nil, fmt.Errorf("encode vectors: %w", err)
		}
		fields[fieldVectors] = string(vecJSON)
	}
	return fields, nil
}

// decodeStoredItem restores an item from its HASH fields. len(fields) == 0
// (a key that vanished between SCAN and HGETALL, e.g. TTL expiry) is the
// caller's skip signal and never reaches here.
func decodeStoredItem(serde checkpoint.Serializer, fields map[string]string) (*storedItem, error) {
	var namespace []string
	if err := json.Unmarshal([]byte(fields[fieldNamespace]), &namespace); err != nil {
		return nil, fmt.Errorf("decode namespace: %w", err)
	}
	raw, err := serde.LoadsTyped(fields[fieldValueType], []byte(fields[fieldValue]))
	if err != nil {
		return nil, fmt.Errorf("decode value: %w", err)
	}
	var value map[string]any
	if raw != nil {
		m, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("decode value: stored value is %T, want map[string]any", raw)
		}
		value = m
	}
	createdMicro, err := strconv.ParseInt(fields[fieldCreatedAt], 10, 64)
	if err != nil {
		return nil, fmt.Errorf("decode created_at: %w", err)
	}
	updatedMicro, err := strconv.ParseInt(fields[fieldUpdatedAt], 10, 64)
	if err != nil {
		return nil, fmt.Errorf("decode updated_at: %w", err)
	}
	si := &storedItem{
		item: store.Item{
			Namespace: namespace,
			Key:       fields[fieldKey],
			Value:     value,
			CreatedAt: time.UnixMicro(createdMicro).UTC(),
			UpdatedAt: time.UnixMicro(updatedMicro).UTC(),
		},
	}
	if vecJSON, ok := fields[fieldVectors]; ok {
		if err := json.Unmarshal([]byte(vecJSON), &si.vectors); err != nil {
			return nil, fmt.Errorf("decode vectors: %w", err)
		}
	}
	return si, nil
}
