#!/usr/bin/env python3
"""Bootstrap a repository created from this template.

Steps:
    1. Enable the repository git hooks (`core.hooksPath` -> `.githooks`).
    2. Create the triage labels listed in docs/agents/triage-labels.md.
    3. Create or update the GitHub branch rulesets in .github/rulesets/*.json.

Requires the `gh` CLI logged in with admin access to the repository.
Steps 2 and 3 can be skipped with --no-labels / --no-rulesets; everything can
be previewed with --dry-run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RULESET_DIR = ROOT / ".github" / "rulesets"
TRIAGE_DOC = ROOT / "docs" / "agents" / "triage-labels.md"

LABEL_COLORS = {
    "needs-triage": "e4e669",
    "needs-info": "d876e3",
    "ready-for-agent": "0e8a16",
    "ready-for-human": "1d76db",
    "wontfix": "ffffff",
}


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if check and result.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed: {result.stderr.strip()}")
    return result


def triage_labels() -> list[str]:
    labels: list[str] = []
    for line in TRIAGE_DOC.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2 or cells[1].startswith("-") or cells[1].startswith("Label"):
            continue
        label = cells[1].strip("`")
        if label and label not in labels:
            labels.append(label)
    return labels


def enable_hooks(dry_run: bool) -> None:
    if dry_run:
        print("would run: git config core.hooksPath .githooks")
        return
    run(["git", "config", "core.hooksPath", ".githooks"])
    print("enabled git hooks: core.hooksPath = .githooks")


def create_labels(dry_run: bool) -> None:
    for label in triage_labels():
        if dry_run:
            print(f"would ensure label: {label}")
            continue
        result = run(
            [
                "gh",
                "label",
                "create",
                label,
                "--color",
                LABEL_COLORS.get(label, "ededed"),
                "--force",
            ],
            check=False,
        )
        if result.returncode != 0:
            print(f"failed to create label {label}: {result.stderr.strip()}", file=sys.stderr)
        else:
            print(f"label ready: {label}")


def existing_rulesets() -> dict[str, int]:
    result = run(["gh", "api", "repos/{owner}/{repo}/rulesets"])
    return {r["name"]: r["id"] for r in json.loads(result.stdout or "[]")}


def apply_rulesets(dry_run: bool) -> None:
    current = {} if dry_run else existing_rulesets()
    for path in sorted(RULESET_DIR.glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        name = spec["name"]
        if dry_run:
            action = "update" if name in current else "create"
            print(f"would {action} ruleset: {name}")
            continue
        if name in current:
            endpoint = f"repos/{{owner}}/{{repo}}/rulesets/{current[name]}"
            args = ["gh", "api", "-X", "PUT", endpoint, "--input", "-"]
            action = "updated"
        else:
            args = ["gh", "api", "-X", "POST", "repos/{owner}/{repo}/rulesets", "--input", "-"]
            action = "created"
        result = subprocess.run(args, cwd=ROOT, input=json.dumps(spec), text=True, capture_output=True)
        if result.returncode != 0:
            raise SystemExit(f"failed to apply ruleset {name}: {result.stderr.strip()}")
        print(f"{action} ruleset: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap a repository from this template.")
    parser.add_argument("--dry-run", action="store_true", help="print actions without applying")
    parser.add_argument("--no-hooks", action="store_true")
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--no-rulesets", action="store_true")
    args = parser.parse_args(argv)

    if not args.no_hooks:
        enable_hooks(args.dry_run)
    if not args.no_labels:
        create_labels(args.dry_run)
    if not args.no_rulesets:
        apply_rulesets(args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
