#!/usr/bin/env bash
# SessionStart hook: idempotently bootstrap a repository created from this template.
# Never blocks a session on failure.
set -u

repo_root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"

cat >/dev/null 2>/dev/null || true

if [ ! -f "$repo_root/Makefile" ] || ! command -v make >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  exit 0
fi

output=$(make -s --no-print-directory -C "$repo_root" bootstrap-auto 2>&1) || true
if [ -n "$output" ]; then
  printf '%s\n' "$output"
fi
exit 0
