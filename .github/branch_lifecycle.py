#!/usr/bin/env python3
"""Issue-driven lifecycle for short-lived branches.

Run by .github/workflows/issue-branch-lifecycle.yml (and safe to run locally):

1. Close issues referenced with closing keywords (e.g. `Closes #12`) when their PR
   merges (GitHub only auto-closes issues for PRs merged into the default branch).
2. Delete short-lived branches (feature/*, release/*, hotfix/* per gitflow.toml) once
   every issue linked to the branch is closed. Branch-to-issue links come from
   closing keywords in same-repository PR descriptions (for non-open PRs only when
   their `headRefOid` still matches the branch tip) and from `issue-<number>` in
   branch names.
3. Prevent manual deletion:
   - Local `pre-push` rejects pushes that delete short-lived branches.
   - `delete_branch_on_merge` stays false so merging a PR never auto-deletes its branch.
   - The `delete` event watchdog restores a short-lived branch on GitHub when it was
     deleted while any linked issue is confirmed OPEN (restoring at an open PR's
     `headRefOid`, or the newest same-repository PR's `headRefOid` for that head).
     Unknown issue states skip restoration instead of guessing.
   - Every sweep also closes still-open closing-keyword issues of PRs merged in the
     last 24 hours whose head branch still exists at the merged `headRefOid` (in
     case a `pull_request` run was displaced from the single pending queue slot),
     then cleans up leftover short-lived branches whose linked issues are all
     closed and which have no open PRs.

A branch is kept while any linked issue is open, while it has an open pull request,
or when it has no linked issue at all. Issues themselves are closed, never deleted.

Usage (via make targets in the repository Makefile; values are read from the environment):
    PR=NUMBER make lifecycle-pr
    ISSUE=NUMBER make lifecycle-issue
    REF=BRANCH_NAME make lifecycle-deleted-ref
    make lifecycle-sweep

Or directly: python3 .github/branch_lifecycle.py --pr NUMBER [--repo OWNER/REPO] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired, run
from typing import Pattern
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "gitflow.toml"
URL_REF = re.compile(
    r"^https?://github\.com/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(?P<number>\d+)$"
)
SHORT_REF = re.compile(
    r"^(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?#(?P<number>\d+)$"
)


@dataclass(frozen=True)
class IssueRef:
    repo: str
    number: int


@dataclass
class LifecycleReport:
    closed_issues: list[int] = field(default_factory=list)
    deleted_branches: list[str] = field(default_factory=list)
    restored_branches: list[str] = field(default_factory=list)


class LifecycleRules:
    def __init__(
        self,
        closing_patterns: list[Pattern[str]],
        branch_issue_patterns: list[Pattern[str]],
        short_lived_patterns: list[Pattern[str]],
        protected: list[str],
    ) -> None:
        self.closing_patterns = closing_patterns
        self.branch_issue_patterns = branch_issue_patterns
        self.short_lived_patterns = short_lived_patterns
        self.protected = protected

    @classmethod
    def from_file(cls, path: Path) -> LifecycleRules:
        with path.open("rb") as fh:
            rules = tomllib.load(fh)
        closing: list[Pattern[str]] = []
        for pattern in rules.get("pull_request", {}).get("closing_patterns", []):
            compiled = re.compile(pattern)
            if "ref" not in compiled.groupindex:
                raise SystemExit(f"closing pattern is missing a named group 'ref': {pattern}")
            closing.append(compiled)
        branch_issue: list[Pattern[str]] = []
        for pattern in rules.get("lifecycle", {}).get("branch_issue_patterns", []):
            compiled = re.compile(pattern)
            if "ref" not in compiled.groupindex:
                raise SystemExit(f"branch issue pattern is missing a named group 'ref': {pattern}")
            branch_issue.append(compiled)
        branches = rules.get("branches", {})
        short_lived = [
            re.compile(t["pattern"])
            for t in branches.get("types", [])
            if t.get("short_lived") and t.get("pattern")
        ]
        return cls(closing, branch_issue, short_lived, list(branches.get("protected", [])))

    def is_short_lived(self, branch: str) -> bool:
        if branch in self.protected:
            return False
        return any(p.fullmatch(branch) for p in self.short_lived_patterns)


class RefFinder:
    def __init__(self, rules: LifecycleRules) -> None:
        self.rules = rules

    def from_body(self, body: str) -> list[IssueRef]:
        refs: list[IssueRef] = []
        for pattern in self.rules.closing_patterns:
            for match in pattern.finditer(body or ""):
                ref = self.parse(match.group("ref"))
                if ref is not None and ref not in refs:
                    refs.append(ref)
        return refs

    def from_branch(self, branch: str) -> list[int]:
        numbers: list[int] = []
        for pattern in self.rules.branch_issue_patterns:
            for match in pattern.finditer(branch):
                number = int(match.group("ref"))
                if number not in numbers:
                    numbers.append(number)
        return numbers

    def parse(self, ref: str) -> IssueRef | None:
        url = URL_REF.match(ref)
        if url:
            return IssueRef(url.group("repo"), int(url.group("number")))
        short = SHORT_REF.match(ref)
        if short:
            return IssueRef(short.group("repo") or "", int(short.group("number")))
        return None


class GitHubGateway:
    def __init__(self, cwd: Path, repo: str | None) -> None:
        self.cwd = cwd
        self.repo = repo

    def gh(self, *args: str) -> CompletedProcess[str]:
        try:
            return run(["gh", *args], cwd=self.cwd, text=True, capture_output=True, timeout=120)
        except TimeoutExpired:
            return CompletedProcess(["gh", *args], 124, "", "gh command timed out after 120s")
        except OSError as exc:
            return CompletedProcess(["gh", *args], 127, "", str(exc))

    def repo_name(self) -> str:
        if self.repo:
            return self.repo
        result = self.gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
        if result.returncode != 0:
            raise SystemExit(f"cannot determine repository: {result.stderr.strip()}")
        self.repo = result.stdout.strip()
        return self.repo

    def pr(self, number: int) -> dict | None:
        result = self.gh(
            "pr", "view", str(number), "--repo", self.repo_name(),
            "--json", "number,state,mergedAt,headRefName,headRefOid,baseRefName,body,isCrossRepository",
        )
        if result.returncode != 0:
            print(f"warning: cannot read PR #{number}: {result.stderr.strip()}", file=sys.stderr)
            return None
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            return None

    def closed_prs(self, limit: int = 1000) -> list[dict]:
        result = self.gh(
            "pr", "list", "--repo", self.repo_name(), "--state", "all", "--limit", str(limit),
            "--json", "number,state,mergedAt,headRefName,headRefOid,baseRefName,body,isCrossRepository",
        )
        if result.returncode != 0:
            raise SystemExit(f"cannot list non-open PRs, aborting before any branch deletion: {result.stderr.strip()}")
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid PR list JSON from GitHub, aborting: {exc}") from exc
        if not isinstance(data, list):
            raise SystemExit("unexpected non-list PR list response from GitHub, aborting")
        return [pr for pr in data if pr.get("state") != "OPEN"]

    def open_prs(self) -> list[dict]:
        result = self.gh(
            "pr", "list", "--repo", self.repo_name(), "--state", "open", "--limit", "500",
            "--json", "number,state,mergedAt,headRefName,headRefOid,baseRefName,body,isCrossRepository",
        )
        if result.returncode != 0:
            raise SystemExit(f"cannot list open PRs, aborting before any branch deletion: {result.stderr.strip()}")
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid open PR list JSON from GitHub, aborting: {exc}") from exc
        if not isinstance(data, list):
            raise SystemExit("unexpected non-list open PR response from GitHub, aborting")
        return data

    def prs_for_head(self, branch: str, limit: int = 100) -> list[dict]:
        result = self.gh(
            "pr", "list", "--repo", self.repo_name(), "--head", branch, "--state", "all",
            "--limit", str(limit),
            "--json", "number,state,mergedAt,headRefName,headRefOid,baseRefName,body,isCrossRepository",
        )
        if result.returncode != 0:
            raise SystemExit(f"cannot list PRs for branch {branch}, aborting: {result.stderr.strip()}")
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid PR list JSON for branch {branch}, aborting: {exc}") from exc
        if not isinstance(data, list):
            raise SystemExit(f"unexpected non-list PR list for branch {branch}, aborting")
        return data

    def open_pr_numbers_for_head(self, branch: str, open_prs: list[dict]) -> list[int]:
        return [
            int(p["number"]) for p in open_prs
            if p.get("headRefName") == branch and not p.get("isCrossRepository", False)
        ]

    def issue_state(self, number: int) -> str | None:
        result = self.gh("issue", "view", str(number), "--repo", self.repo_name(), "--json", "state", "--jq", ".state")
        if result.returncode != 0:
            return None
        state = result.stdout.strip()
        return state if state in ("OPEN", "CLOSED") else None

    def close_issue(self, number: int, comment: str) -> bool:
        result = self.gh("issue", "close", str(number), "--repo", self.repo_name(), "--comment", comment)
        if result.returncode != 0:
            print(f"warning: failed to close #{number}: {result.stderr.strip()}", file=sys.stderr)
            return False
        return True

    def issue_has_marker(self, number: int, marker: str) -> bool:
        result = self.gh(
            "api", f"repos/{self.repo_name()}/issues/{number}/comments?per_page=100", "--jq", ".[].body"
        )
        if result.returncode != 0:
            return False
        return marker in result.stdout

    def comment_issue(self, number: int, body: str) -> None:
        self.gh("issue", "comment", str(number), "--repo", self.repo_name(), "--body", body)

    def branch_exists(self, branch: str) -> bool:
        encoded = quote(branch, safe="")
        result = self.gh("api", f"repos/{self.repo_name()}/branches/{encoded}", "--jq", ".name")
        return result.returncode == 0

    def branch_tip(self, branch: str) -> str | None:
        encoded = quote(branch, safe="")
        result = self.gh("api", f"repos/{self.repo_name()}/commits/{encoded}", "--jq", ".sha")
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip()

    def list_remote_branches(self) -> list[str]:
        result = self.gh(
            "api", f"repos/{self.repo_name()}/branches?per_page=100", "--paginate",
            "--jq", ".[].name",
        )
        if result.returncode != 0:
            raise SystemExit(f"cannot list remote branches, aborting before any branch deletion: {result.stderr.strip()}")
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def restore_branch(self, branch: str, sha: str) -> bool:
        result = self.gh(
            "api", "-X", "POST", f"repos/{self.repo_name()}/git/refs",
            "-f", f"ref=refs/heads/{branch}", "-f", f"sha={sha}",
        )
        return result.returncode == 0

    def delete_branch(self, branch: str) -> CompletedProcess[str]:
        encoded = quote(branch, safe="")
        return self.gh("api", "-X", "DELETE", f"repos/{self.repo_name()}/git/refs/heads/{encoded}")


class BranchLifecycle:
    def __init__(self, gateway: GitHubGateway, rules: LifecycleRules, dry_run: bool = False) -> None:
        self.gateway = gateway
        self.rules = rules
        self.finder = RefFinder(rules)
        self.dry_run = dry_run
        self.report = LifecycleReport()
        self.issue_states: dict[int, str | None] = {}
        self.branch_tips: dict[str, str | None] = {}
        self.head_prs: dict[str, list[dict]] = {}
        self.failed_closes: list[int] = []
        self.failed_restores: list[str] = []

    def reset_cache(self) -> None:
        self.issue_states = {}
        self.branch_tips = {}
        self.head_prs = {}

    def prs_of_head(self, branch: str) -> list[dict]:
        if branch not in self.head_prs:
            self.head_prs[branch] = self.gateway.prs_for_head(branch)
        return self.head_prs[branch]

    def local_open_numbers(self, branch: str) -> list[int]:
        return [
            int(p["number"]) for p in self.prs_of_head(branch)
            if p.get("state") == "OPEN" and self.is_local_pr(p)
        ]

    def state_of(self, number: int) -> str | None:
        if number not in self.issue_states:
            self.issue_states[number] = self.gateway.issue_state(number)
        return self.issue_states[number]

    def tip_of(self, branch: str) -> str | None:
        if branch not in self.branch_tips:
            self.branch_tips[branch] = self.gateway.branch_tip(branch)
        return self.branch_tips[branch]

    def is_local_pr(self, pr: dict) -> bool:
        return not pr.get("isCrossRepository", False)

    def local_issue_numbers(self, refs: list[IssueRef]) -> set[int]:
        repo = self.gateway.repo_name().lower()
        numbers: set[int] = set()
        for ref in refs:
            if ref.repo and ref.repo.lower() != repo:
                print(f"skip #{ref.number}: belongs to {ref.repo}, not {self.gateway.repo_name()}")
                continue
            numbers.add(ref.number)
        return numbers

    def close_issue_number(self, number: int, comment: str) -> bool:
        state = self.state_of(number)
        if state is None or state == "CLOSED":
            return False
        if self.dry_run:
            print(f"[dry-run] would close issue #{number}")
            return False
        if self.gateway.close_issue(number, comment):
            self.issue_states[number] = "CLOSED"
            if number not in self.report.closed_issues:
                self.report.closed_issues.append(number)
            print(f"closed issue #{number}")
            return True
        if number not in self.failed_closes:
            self.failed_closes.append(number)
        return False

    def close_linked_issues(self, pr: dict) -> set[int]:
        numbers = self.local_issue_numbers(self.finder.from_body(pr.get("body") or ""))
        if not pr.get("mergedAt"):
            print(f"PR #{pr['number']} was closed without merging; linked issues are left open")
            return set()
        for number in sorted(numbers):
            comment = f"Closed automatically: linked pull request #{pr['number']} was merged."
            self.close_issue_number(number, comment)
        return numbers

    def close_merged_pr_issues(self, closed_prs: list[dict], remote_branches: list[str]) -> None:
        present = set(remote_branches)
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        for pr in closed_prs:
            if not pr.get("mergedAt") or not self.is_local_pr(pr):
                continue
            try:
                merged_at = datetime.fromisoformat(str(pr["mergedAt"]).replace("Z", "+00:00"))
            except ValueError:
                continue
            if merged_at < cutoff:
                continue
            head = pr.get("headRefName") or ""
            if head not in present or pr.get("headRefOid") != self.tip_of(head):
                continue
            numbers = self.local_issue_numbers(self.finder.from_body(pr.get("body") or ""))
            for number in sorted(numbers):
                comment = f"Closed automatically: linked pull request #{pr['number']} was merged."
                self.close_issue_number(number, comment)

    def issues_for_branch(
        self, branch: str, check_tip: bool = True, expected_sha: str | None = None
    ) -> set[int]:
        numbers = set(self.finder.from_branch(branch))
        candidates = [
            pr for pr in self.prs_of_head(branch)
            if pr.get("headRefName") == branch and self.is_local_pr(pr)
        ]
        non_open = [pr for pr in candidates if pr.get("state") != "OPEN"]
        target_sha = expected_sha if expected_sha is not None else (
            self.tip_of(branch) if non_open else None
        )
        if check_tip and non_open and not target_sha:
            raise SystemExit(f"cannot read tip of branch {branch}, aborting before any branch deletion")
        for pr in candidates:
            if check_tip and pr.get("state") != "OPEN" and (not target_sha or pr.get("headRefOid") != target_sha):
                continue
            numbers |= self.local_issue_numbers(self.finder.from_body(pr.get("body") or ""))
        return numbers

    def cleanup_branch(self, branch: str) -> None:
        if not self.rules.is_short_lived(branch):
            print(f"skip branch {branch}: not a short-lived branch")
            return
        if not self.gateway.branch_exists(branch):
            print(f"skip branch {branch}: already deleted")
            return
        open_numbers = self.local_open_numbers(branch)
        if open_numbers:
            print(f"keep branch {branch}: still used by open PR(s) {open_numbers}")
            return
        linked = self.issues_for_branch(branch)
        if not linked:
            print(f"keep branch {branch}: no linked issue found")
            return
        open_issues = [n for n in sorted(linked) if self.state_of(n) != "CLOSED"]
        if open_issues:
            print(f"keep branch {branch}: linked issue(s) still open: {open_issues}")
            return
        if self.dry_run:
            print(f"[dry-run] would delete branch {branch} (issues {sorted(linked)} closed)")
            return
        result = self.gateway.delete_branch(branch)
        if result.returncode != 0:
            print(f"warning: failed to delete branch {branch}: {result.stderr.strip()}", file=sys.stderr)
            return
        self.report.deleted_branches.append(branch)
        print(f"deleted branch {branch}")
        for number in sorted(linked):
            marker = f"<!-- branch-lifecycle:deleted:{branch} -->"
            if not self.gateway.issue_has_marker(number, marker):
                self.gateway.comment_issue(
                    number,
                    f"{marker}\nShort-lived branch `{branch}` was deleted automatically because its linked issue(s) are closed.",
                )

    def all_prs(self, open_prs: list[dict], closed_prs: list[dict]) -> list[dict]:
        seen: set[int] = set()
        combined: list[dict] = []
        for pr in [*open_prs, *closed_prs]:
            number = pr.get("number")
            if number is None or number in seen:
                continue
            seen.add(int(number))
            combined.append(pr)
        return combined

    def run_for_pr(self, pr_number: int) -> LifecycleReport:
        self.reset_cache()
        pr = self.gateway.pr(pr_number)
        if pr is None:
            return self.report
        if pr.get("state") not in ("CLOSED", "MERGED"):
            print(f"PR #{pr_number} is {pr.get('state')}; lifecycle cleanup runs on closed or merged PRs")
            return self.report
        focus_issues = self.close_linked_issues(pr)
        head = pr.get("headRefName") or ""
        if self.rules.is_short_lived(head):
            self.cleanup_branch(head)
        if focus_issues:
            for branch in self.gateway.list_remote_branches():
                if branch == head or not self.rules.is_short_lived(branch):
                    continue
                if self.issues_for_branch(branch) & focus_issues:
                    self.cleanup_branch(branch)
        return self.report

    def run_for_issue(self, issue_number: int) -> LifecycleReport:
        self.reset_cache()
        if self.state_of(issue_number) != "CLOSED":
            print(f"issue #{issue_number} is {self.issue_states.get(issue_number)}; nothing to clean")
            return self.report
        return self.run_sweep(focus={issue_number}, _fresh=False)

    def run_sweep(self, focus: set[int] | None = None, _fresh: bool = True) -> LifecycleReport:
        if _fresh:
            self.reset_cache()
        remote_branches = self.gateway.list_remote_branches()
        self.close_merged_pr_issues(self.gateway.closed_prs(), remote_branches)
        if focus is None:
            self.restore_missing_open_pr_branches(remote_branches)
        candidates = [branch for branch in remote_branches if self.rules.is_short_lived(branch)]
        for branch in sorted(candidates):
            if focus is not None and not (self.issues_for_branch(branch) & focus):
                continue
            self.cleanup_branch(branch)
        return self.report

    def restore_missing_open_pr_branches(self, remote_branches: list[str]) -> None:
        present = set(remote_branches)
        seen: set[str] = set()
        for pr in self.gateway.open_prs():
            if not self.is_local_pr(pr):
                continue
            head = pr.get("headRefName") or ""
            if not head or head in present or head in seen or not self.rules.is_short_lived(head):
                continue
            seen.add(head)
            self.run_for_deleted_ref(head)

    def run_for_deleted_ref(self, branch: str) -> LifecycleReport:
        self.reset_cache()
        if not self.rules.is_short_lived(branch):
            print(f"deleted ref {branch} is not a short-lived branch; ignoring")
            return self.report
        prs = self.prs_of_head(branch)
        local_open = sorted(
            (p for p in prs if p.get("state") == "OPEN" and self.is_local_pr(p)),
            key=lambda p: int(p.get("number") or 0),
            reverse=True,
        )
        sha = next((p.get("headRefOid") for p in local_open if p.get("headRefOid")), None)
        if not sha:
            local_prs = sorted(
                (
                    p for p in prs
                    if p.get("headRefName") == branch and p.get("headRefOid") and self.is_local_pr(p)
                ),
                key=lambda p: int(p.get("number") or 0),
                reverse=True,
            )
            sha = next((p.get("headRefOid") for p in local_prs), None)
        linked = self.issues_for_branch(branch, check_tip=bool(sha), expected_sha=sha)
        if any(self.state_of(n) is None for n in linked):
            unknown = [n for n in sorted(linked) if self.state_of(n) is None]
            print(f"warning: issue state unknown for {unknown} on deleted branch {branch}; skipping restore", file=sys.stderr)
            return self.report
        open_issues = [n for n in sorted(linked) if self.state_of(n) == "OPEN"]
        if not open_issues:
            print(f"deleted branch {branch} has no open linked issues ({sorted(linked)}); leaving it deleted")
            return self.report
        if not sha:
            print(f"deleted branch {branch} had open issues {open_issues} but no PR commit SHA is available; nothing to restore")
            return self.report
        if self.dry_run:
            print(f"[dry-run] would restore branch {branch} at {sha}")
            return self.report
        if self.gateway.restore_branch(branch, sha):
            self.report.restored_branches.append(branch)
            print(f"restored manually deleted branch {branch} at {sha[:8]}")
            marker = f"<!-- branch-lifecycle:restored:{branch}:{sha[:12]} -->"
            for number in open_issues:
                if not self.gateway.issue_has_marker(number, marker):
                    self.gateway.comment_issue(
                        number,
                        f"{marker}\nShort-lived branch `{branch}` was manually deleted while this issue is still open, "
                        f"so it was restored automatically at `{sha[:12]}`. Branches are removed by closing their linked issue.",
                    )
        else:
            print(f"warning: failed to restore deleted branch {branch} at {sha[:8]}", file=sys.stderr)
            if branch not in self.failed_restores:
                self.failed_restores.append(branch)
        return self.report


class Cli:
    def parse(self, argv: list[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Close linked issues and clean up their short-lived branches.")
        parser.add_argument("--config", default=str(DEFAULT_CONFIG))
        source = parser.add_mutually_exclusive_group(required=True)
        source.add_argument("--pr", type=int, help="closed pull request number")
        source.add_argument("--issue", type=int, help="closed issue number")
        source.add_argument("--deleted-ref", help="branch name that was just deleted on GitHub")
        source.add_argument("--sweep", action="store_true", help="clean up all eligible leftover short-lived branches")
        parser.add_argument("--repo", help="OWNER/REPO (default: current repository)")
        parser.add_argument("--dry-run", action="store_true", help="print actions without changing anything")
        return parser.parse_args(argv)

    def execute(self, argv: list[str] | None) -> int:
        args = self.parse(argv)
        rules = LifecycleRules.from_file(Path(args.config))
        lifecycle = BranchLifecycle(GitHubGateway(ROOT, args.repo), rules, args.dry_run)
        if args.pr is not None:
            lifecycle.run_for_pr(args.pr)
        elif args.issue is not None:
            lifecycle.run_for_issue(args.issue)
        elif args.deleted_ref is not None:
            lifecycle.run_for_deleted_ref(args.deleted_ref)
        else:
            lifecycle.run_sweep()
        return 1 if (lifecycle.failed_closes or lifecycle.failed_restores) else 0


def main(argv: list[str] | None = None) -> int:
    return Cli().execute(argv)


if __name__ == "__main__":
    sys.exit(main())
