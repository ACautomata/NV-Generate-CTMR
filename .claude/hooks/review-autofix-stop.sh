#!/usr/bin/env bash
# Stop hook: remind the session about unhandled AI review items before it stops.
set -u

repo_root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
hook_input=$(cat)

if [ ! -f "$repo_root/Makefile" ] || ! command -v make >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  exit 0
fi

printf '%s' "$hook_input" | make -s --no-print-directory -C "$repo_root" review-autofix-stop 2>/dev/null || true
exit 0
