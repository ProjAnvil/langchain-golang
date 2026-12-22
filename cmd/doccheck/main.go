// Command doccheck extracts ```go check-fenced code blocks from the docs
// and compiles each one in a scratch module, failing on the first block
// that does not build. It is the docs counterpart of examples/validate.sh:
// examples are whole runnable modules gated by `make examples-validate`,
// while doc snippets are fragments — only blocks whose opening fence is
// ```go check participate, and those must be self-contained (all imports
// present, no undefined symbols). Unmarked ```go blocks are display
// fragments and are ignored.
//
// Synthesis rules per block: import declarations are hoisted above the
// package clause; the remainder is placed at package level when it declares
// funcs or types, and wrapped in func main() otherwise. No stub variables
// are injected — a check block that references an undeclared name fails,
// by design.
//
// Usage:
//
//	go run ./cmd/doccheck [-root repo] [file...]   # default: README.md + docs/usage/*.md (non-zh)
package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
)

var checkFence = regexp.MustCompile("^```go[ \\t]+check[ \\t]*$")
var plainFence = regexp.MustCompile("^```go[ \\t]*$")
var endFence = regexp.MustCompile("^```[ \\t]*$")

type block struct {
	file string
	line int
	body []string
}

func main() {
	root := flag.String("root", ".", "repository root")
	keep := flag.Bool("keep", false, "keep the scratch modules for debugging")
	flag.Parse()

	files := flag.Args()
	if len(files) == 0 {
		files = defaultFiles(*root)
	}
	if len(files) == 0 {
		fatal("no doc files found under %s", *root)
	}

	var blocks []block
	for _, f := range files {
		blocks = append(blocks, extract(f)...)
	}
	if len(blocks) == 0 {
		fmt.Println("doccheck: no ```go check blocks found (nothing to do)")
		return
	}

	tmp, err := os.MkdirTemp("", "doccheck")
	if err != nil {
		fatal("tmp: %v", err)
	}
	if !*keep {
		defer func() { _ = os.RemoveAll(tmp) }()
	}

	absRoot, err := filepath.Abs(*root)
	if err != nil {
		fatal("abs root: %v", err)
	}

	pass := 0
	for i, b := range blocks {
		dir := filepath.Join(tmp, fmt.Sprintf("b%03d", i+1))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fatal("mkdir: %v", err)
		}
		src, mod := synthesize(b, absRoot)
		if err := os.WriteFile(filepath.Join(dir, "main.go"), []byte(src), 0o644); err != nil {
			fatal("write: %v", err)
		}
		if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte(mod), 0o644); err != nil {
			fatal("write: %v", err)
		}
		if out, ok := run(dir, "go", "mod", "tidy"); !ok {
			fail(b, dir, "go mod tidy: "+out)
		}
		if out, ok := run(dir, "go", "build", "./..."); !ok {
			fail(b, dir, "go build: "+out)
		}
		pass++
		fmt.Printf("OK   %s:%d\n", b.file, b.line)
	}
	fmt.Printf("\ndoccheck: %d/%d blocks compile\n", pass, len(blocks))
}

// defaultFiles lists the English docs: zh-CN files mirror the English
// blocks and are kept in sync manually.
func defaultFiles(root string) []string {
	var files []string
	if _, err := os.Stat(filepath.Join(root, "README.md")); err == nil {
		files = append(files, filepath.Join(root, "README.md"))
	}
	matches, _ := filepath.Glob(filepath.Join(root, "docs", "usage", "*.md"))
	for _, m := range matches {
		if strings.HasSuffix(m, ".zh-CN.md") {
			continue
		}
		files = append(files, m)
	}
	return files
}

func extract(path string) []block {
	data, err := os.ReadFile(path)
	if err != nil {
		fatal("read %s: %v", path, err)
	}
	var blocks []block
	var cur []string
	inCheck, inPlain := false, false
	for i, line := range strings.Split(string(data), "\n") {
		switch {
		case inPlain || inCheck:
			if endFence.MatchString(line) {
				if inCheck {
					blocks = append(blocks, block{file: path, line: i + 1 - len(cur), body: cur})
				}
				cur, inCheck, inPlain = nil, false, false
			} else {
				cur = append(cur, line)
			}
		case checkFence.MatchString(line):
			inCheck, cur = true, nil
		case plainFence.MatchString(line):
			inPlain, cur = true, nil
		}
	}
	return blocks
}

// synthesize builds a compilable main package from a check block: imports
// hoisted, declarations kept at package level, bare statements wrapped in
// func main().
func synthesize(b block, repoRoot string) (src, gomod string) {
	// A block that already declares a package is used verbatim.
	for _, l := range b.body {
		if strings.HasPrefix(l, "package ") {
			return strings.Join(b.body, "\n") + "\n", modFor(b, repoRoot)
		}
	}

	var imports, rest []string
	inImport := false
	for _, l := range b.body {
		s := strings.TrimSpace(l)
		switch {
		case inImport:
			imports = append(imports, l)
			if s == ")" {
				inImport = false
			}
		case strings.HasPrefix(s, "import ("):
			inImport = true
			imports = append(imports, l)
		case strings.HasPrefix(s, "import "):
			imports = append(imports, l)
		default:
			rest = append(rest, l)
		}
	}

	// Split the remainder into balanced top-level segments (brace/paren/
	// bracket depth back to zero) and classify each whole segment:
	// `type`/`func ` declarations are hoisted to package level, everything
	// else — statements, including `func(` closures in argument position —
	// is wrapped in main. Splitting on balance keeps multi-line struct
	// declarations and multi-line call expressions intact.
	var decls, stmts []string
	var seg []string
	depth := 0
	flush := func() {
		if len(seg) == 0 {
			return
		}
		head := strings.TrimSpace(seg[0])
		if strings.HasPrefix(head, "type ") || strings.HasPrefix(head, "func ") {
			decls = append(decls, seg...)
		} else {
			stmts = append(stmts, seg...)
		}
		seg = nil
	}
	for _, l := range rest {
		seg = append(seg, l)
		depth += strings.Count(l, "(") + strings.Count(l, "{") + strings.Count(l, "[")
		depth -= strings.Count(l, ")") + strings.Count(l, "}") + strings.Count(l, "]")
		if depth <= 0 {
			depth = 0
			flush()
		}
	}
	flush()

	var sb strings.Builder
	sb.WriteString("package main\n\n")
	if len(imports) > 0 {
		sb.WriteString(strings.Join(imports, "\n"))
		sb.WriteString("\n\n")
	}
	if len(decls) > 0 {
		sb.WriteString(strings.Join(decls, "\n"))
		sb.WriteString("\n\n")
	}
	if len(stmts) > 0 {
		sb.WriteString("func main() {\n")
		sb.WriteString(strings.Join(stmts, "\n"))
		// Doc snippets often end right after building an agent or stream;
		// blank-assign every declared-but-unused name so the snippet reads
		// naturally while still compiling (same trick as example mains).
		for _, name := range declaredNames(stmts) {
			sb.WriteString("\n\t_ = " + name)
		}
		sb.WriteString("\n}\n")
	}

	return sb.String(), modFor(b, repoRoot)
}

func modFor(b block, repoRoot string) string {
	return fmt.Sprintf("module doccheck%d\n\ngo 1.26\n\nrequire github.com/projanvil/langchain-golang v0.0.0\n\nreplace github.com/projanvil/langchain-golang => %s\n", b.line, repoRoot)
}

func run(dir, name string, args ...string) (string, bool) {
	cmd := exec.Command(name, args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	return string(out), err == nil
}

func fail(b block, dir, msg string) {
	fmt.Printf("FAIL %s:%d (scratch dir %s)\n     %s\n", b.file, b.line, dir, strings.ReplaceAll(msg, "\n", "\n     "))
	os.Exit(1)
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "doccheck: "+format+"\n", args...)
	os.Exit(1)
}

// declaredNames returns the left-hand identifiers of `:=` short
// declarations in stmts, in order — the names a display snippet may leave
// unused. Multi-value declarations contribute each name; `_` and err are
// skipped (err reads as used or is itself blanked harmlessly).
func declaredNames(stmts []string) []string {
	var names []string
	for _, l := range stmts {
		// Indented lines are closure bodies inside call arguments; their
		// locals are scoped there and must not be blanked at main level.
		if l != strings.TrimLeft(l, " \t") {
			continue
		}
		s := strings.TrimSpace(l)
		// Comment lines (including commented-out setup snippets) may contain
		// ":=" but declare nothing.
		if strings.HasPrefix(s, "//") {
			continue
		}
		i := strings.Index(s, ":=")
		if i < 0 {
			continue
		}
		lhs := s[:i]
		lhs = strings.TrimPrefix(lhs, "\t")
		for _, part := range strings.Split(lhs, ",") {
			part = strings.TrimSpace(part)
			if part == "" || part == "_" || part == "err" {
				continue
			}
			names = append(names, part)
		}
	}
	return names
}
