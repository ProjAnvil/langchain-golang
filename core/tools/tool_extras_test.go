package tools

import (
	"context"
	"testing"

	"github.com/projanvil/langchain-golang/core/schema"
)

// TestFuncWithExtras locks the copy-on-configure extras surface (Python's
// BaseTool.extras, set via @tool(extras={...})): WithExtras returns a copy
// carrying a clone of the map; the original Func and the caller's map stay
// unchanged.
func TestFuncWithExtras(t *testing.T) {
	base, err := NewFunc("t", "d", schema.Object(map[string]schema.Schema{}), func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	original := map[string]any{"defer_loading": true}
	withExtras := base.WithExtras(original)
	if len(base.Extras()) != 0 {
		t.Fatalf("original Func must stay extras-free: %v", base.Extras())
	}
	if withExtras.Extras()["defer_loading"] != true {
		t.Fatalf("copy must carry extras: %v", withExtras.Extras())
	}
	original["defer_loading"] = false
	if withExtras.Extras()["defer_loading"] != true {
		t.Fatal("extras must be cloned, not aliased")
	}
}

// TestExtrasOf covers the optional-interface lookup: Func opts in, a tool
// without extras (Simple) and a nil tool report nil.
func TestExtrasOf(t *testing.T) {
	fn, err := NewFunc("t", "d", schema.Object(map[string]schema.Schema{}), func(context.Context, map[string]any) (Result, error) {
		return Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if ExtrasOf(fn.WithExtras(map[string]any{"async": true}))["async"] != true {
		t.Fatal("Func extras must be discoverable")
	}
	simple, err := NewSimple("s", "d", func(context.Context, string) (Result, error) {
		return Result{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if ExtrasOf(simple) != nil {
		t.Fatalf("Simple has no extras: %v", ExtrasOf(simple))
	}
	if ExtrasOf(nil) != nil {
		t.Fatal("nil tool has no extras")
	}
	if ExtrasOf(fn) != nil {
		t.Fatalf("Func without WithExtras has no extras: %v", ExtrasOf(fn))
	}
}
