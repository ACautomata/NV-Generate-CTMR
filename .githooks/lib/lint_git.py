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
    deletion NAME                       check whether branch may be deleted manually
    check [--branch NAME] [--range R]   branch + base + commits for the current branch
    pull-request HEAD BASE [--body TEXT | --body-file FILE]
                                        everything CI checks for a pull request
    pre-push                            check pushed refs read from stdin (pre-push hook)
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from subprocess import CompletedProcess, run
from typing import Pattern

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "gitflow.toml"


class LintError(Exception):
    """Raised when git itself cannot answer a question the linter needs."""


class GitClient:
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd

    def run(self, *args: str) -> str:
        result = self._invoke(["git", *args])
        if result.returncode != 0:
            raise LintError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
        return result.stdout

    def succeeds(self, *args: str) -> bool:
        return self._invoke(["git", *args]).returncode == 0

    def _invoke(self, cmd: list[str]) -> CompletedProcess[str]:
        return run(cmd, cwd=self.cwd, text=True, capture_output=True)

    def current_branch(self) -> str:
        try:
            return self.run("symbolic-ref", "--short", "HEAD").strip()
        except LintError as exc:
            raise LintError("HEAD is detached; pass an explicit branch name") from exc

    def resolve_ref(self, ref: str) -> str | None:
        for candidate in (ref, f"origin/{ref}"):
            if self.succeeds("rev-parse", "--verify", "--quiet", candidate):
                return candidate
        return None


class BranchRules:
    def __init__(self, rules: dict) -> None:
        self.rules = rules

    def branch_type(self, name: str) -> dict | None:
        for rule in self.rules.get("branches", {}).get("types", []):
            if re.fullmatch(rule["pattern"], name):
                return rule
        return None

    def is_protected(self, name: str) -> bool:
        return name in self.rules.get("branches", {}).get("protected", [])

    def is_short_lived(self, name: str) -> bool:
        rule = self.branch_type(name)
        return bool(rule and rule.get("short_lived"))

    def check_deletion(self, name: str) -> list[str]:
        if self.is_protected(name):
            return [f'protected branch "{name}" can never be deleted']
        if self.is_short_lived(name):
            return [
                f'short-lived branch "{name}" cannot be deleted manually: close its linked '
                "issue and GitHub Actions deletes it automatically"
            ]
        return []

    def check_branch(self, name: str, allow_protected: bool = False) -> list[str]:
        if self.is_protected(name):
            if not allow_protected:
                return [
                    f'"{name}" is a protected branch: never commit to it directly, '
                    "open a topic branch from it instead"
                ]
            return []
        rule = self.branch_type(name)
        if rule is None:
            hints = "; ".join(r["hint"] for r in self.rules.get("branches", {}).get("types", []))
            return [
                f'branch "{name}" is not a Git Flow branch name; expected one of: '
                f"main, develop, {hints}"
            ]
        max_length = self.rules.get("branches", {}).get("max_length")
        if max_length and len(name) > max_length:
            return [f'branch "{name}" is {len(name)} characters, limit is {max_length}']
        return []

    def check_target(self, head: str, base: str) -> list[str]:
        rule = self.branch_type(head)
        if rule is None:
            return [f'branch "{head}" is not a Git Flow branch name']
        target = rule.get("target")
        if target and base != target:
            return [f'"{rule["name"]}" branches must target "{target}", not "{base}"']
        return []

    def check_base(self, git: GitClient, branch: str) -> list[str]:
        rule = self.branch_type(branch)
        if rule is None or not rule.get("from"):
            return []
        expected = rule["from"]
        base_ref = git.resolve_ref(expected)
        if base_ref is None:
            return [f'branch "{expected}" does not exist; create it before using "{branch}"']
        try:
            merge_base = git.run("merge-base", base_ref, "HEAD").strip()
        except LintError:
            return [f'branch "{branch}" shares no history with "{expected}"']
        ahead = int(git.run("rev-list", "--count", f"{merge_base}..HEAD").strip())
        if ahead == 0:
            return [f'branch "{branch}" has no commits ahead of "{expected}"']
        return []

    def default_range(self, git: GitClient, branch: str) -> str | None:
        rule = self.branch_type(branch)
        if rule and rule.get("from"):
            base_ref = git.resolve_ref(rule["from"])
            if base_ref:
                return f"{base_ref}..HEAD"
        return None


class CommitRules:
    def __init__(self, rules: dict) -> None:
        self.rules = rules

    def pattern(self) -> Pattern[str]:
        cfg = self.rules["commits"]
        types = "|".join(re.escape(t) for t in cfg["types"])
        scope = cfg.get("scope_pattern", r"[a-z0-9][a-z0-9._/-]*")
        return re.compile(
            rf"^(?P<type>{types})(?:\((?P<scope>{scope})\))?(?P<breaking>!)?: (?P<description>\S.*)$"
        )

    def check_message(self, message: str) -> list[str]:
        cfg = self.rules["commits"]
        errors: list[str] = []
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
        if cfg.get("allow_merge_commits", True) and re.match(
            r"^Merge (branch|pull request|remote-tracking branch|tag) ", header
        ):
            return errors
        if cfg.get("allow_revert_commits", True) and re.match(r'^Revert ".*"$', header):
            return errors

        max_len = cfg.get("max_header_length")
        if max_len and len(header) > max_len:
            errors.append(f"commit header is {len(header)} characters, limit is {max_len}: {header!r}")

        match = self.pattern().fullmatch(header)
        if match is None:
            types = ", ".join(cfg["types"])
            errors.append(
                "commit header does not follow Conventional Commits "
                f"`<type>(<scope>): <description>` (types: {types}): {header!r}"
            )
        else:
            description = match.group("description")
            if cfg.get("forbid_trailing_period", True) and description.endswith("."):
                errors.append(f"commit description must not end with a period: {header!r}")

        if len(kept) > 1 and kept[1].strip() != "":
            errors.append(
                "the second line of a commit message must be blank "
                "(separate the header from the body with an empty line)"
            )
        return errors

    def check_range(self, git: GitClient, rev_range: str) -> list[str]:
        try:
            output = git.run("log", "--format=%x1e%H%x00%B", rev_range)
        except LintError as exc:
            return [f'cannot read commit range "{rev_range}": {exc}']
        errors: list[str] = []
        for record in output.split("\x1e"):
            record = record.strip("\n")
            if not record:
                continue
            sha, _, message = record.partition("\x00")
            short = sha[:8]
            for problem in self.check_message(message):
                errors.append(f"commit {short}: {problem}")
        return errors

    def check_issue_link(self, body: str) -> list[str]:
        cfg = self.rules.get("pull_request", {})
        if not cfg.get("require_issue_link", False):
            return []
        patterns = cfg.get("issue_link_patterns", [])
        if not patterns:
            return ["require_issue_link is enabled but issue_link_patterns is empty"]
        if any(re.search(pattern, body) for pattern in patterns):
            return []
        return [
            "pull request description must link an issue "
            "(e.g. `Closes #12` or an issue URL)"
        ]


class Linter:
    def __init__(self, rules: dict, git: GitClient) -> None:
        self.branches = BranchRules(rules)
        self.commits = CommitRules(rules)
        self.git = git

    def report(self, errors: list[str]) -> int:
        if not errors:
            print("git-flow lint: OK")
            return 0
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"git-flow lint: {len(errors)} violation(s)", file=sys.stderr)
        return 1

    def branch(self, args: argparse.Namespace) -> int:
        name = args.name or self.git.current_branch()
        if args.protected_only:
            if self.branches.is_protected(name):
                return self.report([])
            return self.report([f'"{name}" is not a protected branch'])
        return self.report(self.branches.check_branch(name, allow_protected=args.allow_protected))

    def target(self, args: argparse.Namespace) -> int:
        return self.report(self.branches.check_target(args.head, args.base))

    def base(self, args: argparse.Namespace) -> int:
        name = args.branch or self.git.current_branch()
        return self.report(self.branches.check_base(self.git, name))

    def deletion(self, args: argparse.Namespace) -> int:
        return self.report(self.branches.check_deletion(args.name))

    def message(self, args: argparse.Namespace) -> int:
        text = Path(args.path).read_text(encoding="utf-8")
        return self.report(self.commits.check_message(text))

    def commits_range(self, args: argparse.Namespace) -> int:
        rev_range = args.range
        if rev_range is None:
            branch = args.branch or self.git.current_branch()
            rev_range = self.branches.default_range(self.git, branch)
            if rev_range is None:
                return self.report([f'cannot infer a commit range for branch "{branch}"; pass a range explicitly'])
        return self.report(self.commits.check_range(self.git, rev_range))

    def check_errors(self, branch: str, rev_range: str | None = None) -> list[str]:
        errors = self.branches.check_branch(branch)
        if self.branches.branch_type(branch) is not None:
            errors += self.branches.check_base(self.git, branch)
        rev_range = rev_range or self.branches.default_range(self.git, branch)
        if rev_range is None:
            errors.append(f'cannot infer a commit range for branch "{branch}"; pass --range')
        else:
            errors += self.commits.check_range(self.git, rev_range)
        return errors

    def check(self, args: argparse.Namespace) -> int:
        branch = args.branch or self.git.current_branch()
        return self.report(self.check_errors(branch, args.range))

    def pre_push(self, args: argparse.Namespace) -> int:
        del args
        try:
            current = self.git.current_branch()
        except LintError:
            current = None
        errors: list[str] = []
        for line in sys.stdin:
            parts = line.split()
            if len(parts) != 4:
                continue
            _local_ref, local_sha, remote_ref, _remote_sha = parts
            if not remote_ref.startswith("refs/heads/"):
                continue
            branch = remote_ref.removeprefix("refs/heads/")
            if set(local_sha) == {"0"}:
                errors += self.branches.check_deletion(branch)
                continue
            branch_errors = self.branches.check_branch(branch, allow_protected=True)
            if not branch_errors and not self.branches.is_protected(branch) and branch == current:
                branch_errors = self.check_errors(branch)
            errors += branch_errors
        return self.report(errors)

    def pull_request(self, args: argparse.Namespace) -> int:
        sync_pairs = {
            (item["head"], item["base"])
            for item in self.branches.rules.get("pull_request", {}).get("sync_prs", [])
        }
        is_sync = (args.head, args.base) in sync_pairs and self.branches.is_protected(args.head)
        body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else (args.body or "")
        errors = self.commits.check_issue_link(body)
        if is_sync:
            return self.report(errors)
        errors += self.branches.check_branch(args.head)
        errors += self.branches.check_target(args.head, args.base)
        rev_range = args.range or f"origin/{args.base}..HEAD"
        errors += self.commits.check_range(self.git, rev_range)
        return self.report(errors)


class Cli:
    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Lint branch names and commit messages against gitflow.toml."
        )
        parser.add_argument("--config", default=str(DEFAULT_CONFIG))
        sub = parser.add_subparsers(dest="command", required=True)

        p = sub.add_parser("branch", help="check a branch name")
        p.add_argument("name", nargs="?")
        p.add_argument("--allow-protected", action="store_true")
        p.add_argument("--protected-only", action="store_true", help="exit 0 only if the branch is protected")
        p.set_defaults(method="branch")

        p = sub.add_parser("target", help="check a PR head branch may target a base branch")
        p.add_argument("head")
        p.add_argument("base")
        p.set_defaults(method="target")

        p = sub.add_parser("base", help="check current branch is based on its Git Flow base")
        p.add_argument("--branch")
        p.set_defaults(method="base")

        p = sub.add_parser("deletion", help="exit 0 only if branch may be deleted manually")
        p.add_argument("name")
        p.set_defaults(method="deletion")

        p = sub.add_parser("commits", help="check commit messages in a range")
        p.add_argument("range", nargs="?")
        p.add_argument("--branch")
        p.set_defaults(method="commits_range")

        p = sub.add_parser("message", help="check one commit message file")
        p.add_argument("path")
        p.set_defaults(method="message")

        p = sub.add_parser("check", help="branch + base + commits for the current branch")
        p.add_argument("--branch")
        p.add_argument("--range")
        p.set_defaults(method="check")

        p = sub.add_parser("pre-push", help="check pushed refs read from stdin")
        p.set_defaults(method="pre_push")

        p = sub.add_parser("pull-request", help="checks CI runs on a pull request")
        p.add_argument("head")
        p.add_argument("base")
        p.add_argument("--range")
        body = p.add_mutually_exclusive_group()
        body.add_argument("--body", help="pull request description text")
        body.add_argument("--body-file", help="file containing the pull request description")
        p.set_defaults(method="pull_request")
        return parser

    def execute(self, argv: list[str] | None) -> int:
        args = self.build_parser().parse_args(argv)
        with Path(args.config).open("rb") as fh:
            rules = tomllib.load(fh)
        linter = Linter(rules, GitClient(ROOT))
        try:
            handler = getattr(linter, args.method)
            return int(handler(args))
        except LintError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1


def main(argv: list[str] | None = None) -> int:
    return Cli().execute(argv)


if __name__ == "__main__":
    sys.exit(main())
