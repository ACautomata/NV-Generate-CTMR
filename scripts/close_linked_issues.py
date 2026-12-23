#!/usr/bin/env python3
"""Close issues referenced with closing keywords in a merged PR description.

GitHub only auto-closes issues when a PR merges into the repository's default
branch. This script implements the same closing-keyword behavior for PRs
merged into other branches (e.g. `develop` in Git Flow).

Patterns are loaded from `[pull_request].closing_patterns` in gitflow.toml;
each must define a named group `ref`. Only references to issues in the current
repository are closed. Issues that are already closed are skipped.

Usage:
    close_linked_issues.py --body TEXT [--repo OWNER/REPO] [--dry-run]
    close_linked_issues.py --body-file FILE [--repo OWNER/REPO] [--dry-run]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "gitflow.toml"

URL_REF = re.compile(r"^https?://github\.com/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(?P<number>\d+)$")
SHORT_REF = re.compile(r"^(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(?P<number>\d+)$")


def load_patterns(path: Path) -> list[re.Pattern[str]]:
    with path.open("rb") as fh:
        rules = tomllib.load(fh)
    raw = rules.get("pull_request", {}).get("closing_patterns", [])
    patterns = []
    for pattern in raw:
        compiled = re.compile(pattern)
        if "ref" not in compiled.groupindex:
            raise SystemExit(f"closing pattern is missing a named group 'ref': {pattern}")
        patterns.append(compiled)
    return patterns


def find_refs(patterns: list[re.Pattern[str]], body: str) -> list[tuple[str, int]]:
    """Return (repo, issue_number) pairs referenced by closing keywords."""
    refs: list[tuple[str, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(body):
            ref = match.group("ref")
            url = URL_REF.match(ref)
            short = SHORT_REF.match(ref)
            if url:
                repo = url.group("repo")
                number = int(url.group("number"))
            elif short:
                repo = short.group("repo") or ""
                number = int(short.group("number"))
            else:
                continue
            if (repo, number) not in refs:
                refs.append((repo, number))
    return refs


def gh(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gh", *args], cwd=ROOT, text=True, capture_output=True)


def current_repo() -> str:
    result = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
    if result.returncode != 0:
        raise SystemExit(f"cannot determine repository: {result.stderr.strip()}")
    return result.stdout.strip()


def issue_state(repo: str, number: int) -> str | None:
    result = gh("issue", "view", str(number), "--repo", repo, "--json", "state", "--jq", ".state")
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Close issues referenced by closing keywords in a PR description.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    body = parser.add_mutually_exclusive_group(required=True)
    body.add_argument("--body", help="pull request description text")
    body.add_argument("--body-file", help="file containing the pull request description")
    parser.add_argument("--repo", help="OWNER/REPO (default: current repository)")
    parser.add_argument("--dry-run", action="store_true", help="print actions without closing")
    parser.add_argument("--pr", help="pull request number, for the closing comment")
    args = parser.parse_args(argv)

    if args.body_file:
        text = Path(args.body_file).read_text(encoding="utf-8")
    else:
        text = args.body

    patterns = load_patterns(Path(args.config))
    refs = find_refs(patterns, text)
    repo = (args.repo or current_repo()) if refs else args.repo

    closed = 0
    for ref_repo, number in refs:
        if ref_repo and repo and ref_repo.lower() != repo.lower():
            print(f"skip #{number}: belongs to {ref_repo}, not {repo}")
            continue
        target_repo = ref_repo or repo
        state = issue_state(target_repo, number)
        if state is None:
            print(f"skip #{number}: not found in {target_repo}")
            continue
        if state == "CLOSED":
            print(f"skip #{number}: already closed")
            continue
        if args.dry_run:
            print(f"would close #{number} in {target_repo}")
            continue
        comment = (
            f"Closed automatically: linked pull request #{args.pr} was merged."
            if args.pr
            else "Closed automatically: linked pull request was merged."
        )
        result = gh("issue", "close", str(number), "--repo", target_repo, "--comment", comment)
        if result.returncode != 0:
            print(f"failed to close #{number}: {result.stderr.strip()}", file=sys.stderr)
            continue
        print(f"closed #{number} in {target_repo}")
        closed += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
