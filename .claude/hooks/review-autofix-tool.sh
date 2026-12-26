#!/usr/bin/env bash
# PostToolUse hook (Bash): start watching the PR's AI review when the session
# creates a pull request, and re-arm the listener after review-triggering
# commands. A non-empty result is written to stderr and exits 2 so an
# asyncRewake hook returns it to the session.
set -u

repo_root="${CLAUDE_PROJECT_DIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
hook_input=$(cat)

if [ ! -f "$repo_root/Makefile" ] || ! command -v make >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  exit 0
fi

result=$(printf '%s' "$hook_input" | make -s --no-print-directory -C "$repo_root" review-autofix-tool 2>/dev/null) || true
if [ -n "$result" ]; then
  printf '%s\n' "$result" >&2
  exit 2
fi
exit 0
