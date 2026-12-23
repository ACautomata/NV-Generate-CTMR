#!/usr/bin/env python3
"""Git Flow branch and Conventional Commits lint for this repository.

Rules are loaded from gitflow.toml at the repo root. Exit code 0 means
compliant; 1 means at least one violation was reported.

Subcommands:
    branch [NAME] [--allow-protected]   check a branch name (default: current)
    target HEAD_BRANCH BASE_BRANCH      check a PR's head branch may merge into base
    commits [RANGE] [--branch NAME]     check commit messages (default range: <base>..HEAD)
    message FILE                        check a single commit message file (commit-msg hook)
    base [--branch NAME]                check the branch is based on the right branch
    check [--branch NAME] [--range R]   branch + base + commits for the current branch
    pull-request HEAD BASE [--body TEXT | --body-file FILE]
                                        everything CI checks for a pull request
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


class LintError(Exception):
    """Raised when git itself cannot answer a question the linter needs."""


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    if result.returncode != 0:
        raise LintError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def load_rules(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def current_branch() -> str:
    try:
        return git("symbolic-ref", "--short", "HEAD").strip()
    except LintError as exc:
        raise LintError("HEAD is detached; pass an explicit branch name") from exc


def ref_exists(ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    return result.returncode == 0


def resolve_ref(ref: str) -> str | None:
    """Return ref itself if it exists, else origin/<ref> if that exists."""
    for candidate in (ref, f"origin/{ref}"):
        if ref_exists(candidate):
            return candidate
    return None


def branch_type(rules: dict, name: str) -> dict | None:
    for rule in rules.get("branches", {}).get("types", []):
        if re.fullmatch(rule["pattern"], name):
            return rule
    return None


def is_protected(rules: dict, name: str) -> bool:
    return name in rules.get("branches", {}).get("protected", [])


def check_branch(rules: dict, name: str, allow_protected: bool = False) -> list[str]:
    errors: list[str] = []
    if is_protected(rules, name):
        if not allow_protected:
            errors.append(f'"{name}" is a protected branch: never commit to it directly, open a topic branch from it instead')
        return errors
    rule = branch_type(rules, name)
    if rule is None:
        hints = "; ".join(f"{r['hint']}" for r in rules.get("branches", {}).get("types", []))
        errors.append(f'branch "{name}" is not a Git Flow branch name; expected one of: main, develop, {hints}')
        return errors
    max_length = rules.get("branches", {}).get("max_length")
    if max_length and len(name) > max_length:
        errors.append(f'branch "{name}" is {len(name)} characters, limit is {max_length}')
    return errors


def check_target(rules: dict, head: str, base: str) -> list[str]:
    rule = branch_type(rules, head)
    if rule is None:
        return [f'branch "{head}" is not a Git Flow branch name']
    target = rule.get("target")
    if target and base != target:
        return [f'"{rule["name"]}" branches must target "{target}", not "{base}"']
    return []


def check_base(rules: dict, branch: str) -> list[str]:
    rule = branch_type(rules, branch)
    if rule is None or not rule.get("from"):
        return []
    expected = rule["from"]
    base_ref = resolve_ref(expected)
    if base_ref is None:
        return [f'branch "{expected}" does not exist; create it before using "{branch}"']
    try:
        merge_base = git("merge-base", base_ref, "HEAD").strip()
    except LintError:
        return [f'branch "{branch}" shares no history with "{expected}"']
    ahead = int(git("rev-list", "--count", f"{merge_base}..HEAD").strip())
    if ahead == 0:
        return [f'branch "{branch}" has no commits ahead of "{expected}"']
    return []


def commit_pattern(rules: dict) -> re.Pattern[str]:
    cfg = rules["commits"]
    types = "|".join(re.escape(t) for t in cfg["types"])
    scope = cfg.get("scope_pattern", r"[a-z0-9][a-z0-9._/-]*")
    return re.compile(rf"^(?P<type>{types})(?:\((?P<scope>{scope})\))?(?P<breaking>!)?: (?P<description>\S.*)$")


def check_message(rules: dict, message: str) -> list[str]:
    cfg = rules["commits"]
    errors: list[str] = []

    # commit-msg templates add comment lines; drop them (and everything after the
    # scissors line) before validating.
    raw_lines = message.splitlines()
    kept: list[str] = []
    for line in raw_lines:
        if line.startswith("# ------------------------ >8 ------------------------"):
            break
        if line.startswith("#"):
            continue
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    if not kept:
        return ["commit message is empty"]

    header = kept[0]
    if header != header.strip():
        errors.append("commit header must not have leading or trailing whitespace")

    if cfg.get("allow_merge_commits", True) and re.match(r"^Merge (branch|pull request|remote-tracking branch|tag) ", header):
        return errors
    if cfg.get("allow_revert_commits", True) and re.match(r'^Revert ".*"$', header):
        return errors

    max_len = cfg.get("max_header_length")
    if max_len and len(header) > max_len:
        errors.append(f"commit header is {len(header)} characters, limit is {max_len}: {header!r}")

    pattern = commit_pattern(rules)
    match = pattern.fullmatch(header)
    if match is None:
        types = ", ".join(cfg["types"])
        errors.append(f"commit header does not follow Conventional Commits `<type>(<scope>): <description>` (types: {types}): {header!r}")
    else:
        description = match.group("description")
        if cfg.get("forbid_trailing_period", True) and description.endswith("."):
            errors.append(f"commit description must not end with a period: {header!r}")

    if len(kept) > 1 and kept[1].strip() != "":
        errors.append("the second line of a commit message must be blank (separate the header from the body with an empty line)")
    return errors


def check_range(rules: dict, rev_range: str) -> list[str]:
    try:
        output = git("log", "--format=%x1e%H%x00%B", rev_range)
    except LintError as exc:
        return [f'cannot read commit range "{rev_range}": {exc}']
    errors: list[str] = []
    for record in output.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, _, message = record.partition("\x00")
        short = sha[:8]
        for problem in check_message(rules, message):
            errors.append(f"commit {short}: {problem}")
    return errors


def default_range(rules: dict, branch: str) -> str | None:
    rule = branch_type(rules, branch)
    if rule and rule.get("from"):
        base_ref = resolve_ref(rule["from"])
        if base_ref:
            return f"{base_ref}..HEAD"
    return None


def check_issue_link(rules: dict, body: str) -> list[str]:
    cfg = rules.get("pull_request", {})
    if not cfg.get("require_issue_link", False):
        return []
    patterns = cfg.get("issue_link_patterns", [])
    if not patterns:
        return ["require_issue_link is enabled but issue_link_patterns is empty"]
    if any(re.search(pattern, body) for pattern in patterns):
        return []
    return ["pull request description must link an issue (e.g. `Closes #12` or an issue URL)"]


def report(errors: list[str]) -> int:
    if not errors:
        print("git-flow lint: OK")
        return 0
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    print(f"git-flow lint: {len(errors)} violation(s)", file=sys.stderr)
    return 1


def cmd_branch(rules: dict, args: argparse.Namespace) -> int:
    name = args.name or current_branch()
    return report(check_branch(rules, name, allow_protected=args.allow_protected))


def cmd_target(rules: dict, args: argparse.Namespace) -> int:
    return report(check_target(rules, args.head, args.base))


def cmd_base(rules: dict, args: argparse.Namespace) -> int:
    name = args.branch or current_branch()
    return report(check_base(rules, name))


def cmd_message(rules: dict, args: argparse.Namespace) -> int:
    path = Path(args.path)
    message = path.read_text(encoding="utf-8")
    return report(check_message(rules, message))


def cmd_commits(rules: dict, args: argparse.Namespace) -> int:
    rev_range = args.range
    if rev_range is None:
        branch = args.branch or current_branch()
        rev_range = default_range(rules, branch)
        if rev_range is None:
            return report([f'cannot infer a commit range for branch "{branch}"; pass a range explicitly'])
    return report(check_range(rules, rev_range))


def cmd_check(rules: dict, args: argparse.Namespace) -> int:
    branch = args.branch or current_branch()
    errors = check_branch(rules, branch)
    if branch_type(rules, branch) is not None:
        errors += check_base(rules, branch)
    rev_range = args.range or default_range(rules, branch)
    if rev_range is None:
        errors.append(f'cannot infer a commit range for branch "{branch}"; pass --range')
    else:
        errors += check_range(rules, rev_range)
    return report(errors)


def cmd_pull_request(rules: dict, args: argparse.Namespace) -> int:
    errors = check_branch(rules, args.head)
    errors += check_target(rules, args.head, args.base)
    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8")
    else:
        body = args.body or ""
    errors += check_issue_link(rules, body)
    rev_range = args.range or f"origin/{args.base}..HEAD"
    errors += check_range(rules, rev_range)
    return report(errors)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lint branch names and commit messages against gitflow.toml.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("branch", help="check a branch name")
    p.add_argument("name", nargs="?")
    p.add_argument("--allow-protected", action="store_true")
    p.set_defaults(func=cmd_branch)

    p = sub.add_parser("target", help="check a PR head branch may target a base branch")
    p.add_argument("head")
    p.add_argument("base")
    p.set_defaults(func=cmd_target)

    p = sub.add_parser("base", help="check current branch is based on its Git Flow base")
    p.add_argument("--branch")
    p.set_defaults(func=cmd_base)

    p = sub.add_parser("commits", help="check commit messages in a range")
    p.add_argument("range", nargs="?")
    p.add_argument("--branch")
    p.set_defaults(func=cmd_commits)

    p = sub.add_parser("message", help="check one commit message file")
    p.add_argument("path")
    p.set_defaults(func=cmd_message)

    p = sub.add_parser("check", help="branch + base + commits for the current branch")
    p.add_argument("--branch")
    p.add_argument("--range")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("pull-request", help="checks CI runs on a pull request")
    p.add_argument("head")
    p.add_argument("base")
    p.add_argument("--range")
    body = p.add_mutually_exclusive_group()
    body.add_argument("--body", help="pull request description text")
    body.add_argument("--body-file", help="file containing the pull request description")
    p.set_defaults(func=cmd_pull_request)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rules = load_rules(Path(args.config))
    try:
        return args.func(rules, args)
    except LintError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
