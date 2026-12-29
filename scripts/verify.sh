#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Checking for zero .github/workflows files..."
if [ -d ".github/workflows" ]; then
  WORKFLOW_COUNT=$(find .github/workflows -type f | wc -l | tr -d ' ')
  if [ "$WORKFLOW_COUNT" -ne 0 ]; then
    echo "ERROR: .github/workflows must not contain any files (found $WORKFLOW_COUNT)"
    exit 1
  fi
fi

echo "[2/4] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[3/4] Running Clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "ALL LOCAL VERIFICATION GATES PASSED."
