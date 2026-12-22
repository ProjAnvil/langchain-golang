#!/usr/bin/env bash
# Compile-gate the self-contained doc snippets: every ```go check block in
# README.md and docs/usage/*.md (non-zh) must build against this repository
# via a replace directive. Docs counterpart of examples/validate.sh.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

go run ./cmd/doccheck -root .
