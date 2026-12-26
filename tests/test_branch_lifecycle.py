from __future__ import annotations

import importlib.util
import io
import json as jsonlib
import os
import re
import shutil
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from subprocess import CompletedProcess, run
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
LINT_GIT_PATH = ROOT / ".githooks" / "lib" / "lint_git.py"
LIFECYCLE_PATH = ROOT / ".github" / "branch_lifecycle.py"
BOOTSTRAP_PATH = ROOT / ".github" / "bootstrap_repo.py"
PRE_PUSH_PATH = ROOT / ".githooks" / "pre-push"
ZERO_SHA = "0" * 40


class ModuleLoader:
    def load(self, name: str, path: Path) -> object:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


lint_git = ModuleLoader().load("lint_git", LINT_GIT_PATH)
branch_lifecycle = ModuleLoader().load("branch_lifecycle", LIFECYCLE_PATH)
bootstrap_repo = ModuleLoader().load("bootstrap_repo", BOOTSTRAP_PATH)


class TemporaryRepository:
    """A throwaway repository carrying the checked-in task scripts, hooks and Makefile."""

    def __init__(self, root: Path) -> None:
        self.root = root
        run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
        self.git("config", "user.email", "test@example.org")
        self.git("config", "user.name", "Test")
        for name in ("Makefile", "gitflow.toml", "python-rules.toml"):
            shutil.copy2(ROOT / name, root / name)
        shutil.copytree(
            ROOT / ".githooks", root / ".githooks", ignore=shutil.ignore_patterns("__pycache__")
        )
        (root / ".github").mkdir()
        for script in ("bootstrap_repo.py", "branch_lifecycle.py"):
            shutil.copy2(ROOT / ".github" / script, root / ".github" / script)

    def git(self, *args: str) -> str:
        return run(["git", *args], cwd=self.root, check=True, text=True, capture_output=True).stdout

    def commit(self, message: str, files: dict[str, str]) -> None:
        for name, content in files.items():
            (self.root / name).write_text(content, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "--no-verify", "-qm", message)

    def hook(self, name: str, *args: str, input_text: str | None = None) -> CompletedProcess[str]:
        return run(
            ["sh", str(self.root / ".githooks" / name), *args],
            cwd=self.root,
            input=input_text,
            text=True,
            capture_output=True,
        )

    def make(self, target: str, env: dict[str, str] | None = None) -> CompletedProcess[str]:
        merged = dict(os.environ)
        if env:
            merged.update(env)
        return run(["make", "-s", target], cwd=self.root, env=merged, text=True, capture_output=True)


class StubGitClient:
    def __init__(self, current: str | None = "feature/good", message: str = "feat: ok") -> None:
        self.current = current
        self.message = message

    def current_branch(self) -> str:
        if self.current is None:
            raise lint_git.LintError("HEAD is detached; pass an explicit branch name")
        return self.current

    def resolve_ref(self, ref: str) -> str | None:
        return ref if ref == "develop" else None

    def run(self, *args: str) -> str:
        if args[0] == "merge-base":
            return "abc123\n"
        if args[0] == "rev-list":
            return "1\n"
        if args[0] == "log":
            return "\x1e" + "a" * 40 + "\x00" + self.message + "\n"
        raise AssertionError(args)


class HookEnforcementTest(unittest.TestCase):
    def test_make_help_lists_every_phony_target(self) -> None:
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        block = re.search(r"(?m)^\.PHONY:(.*?)(?=^\S)", makefile, re.S)
        self.assertIsNotNone(block)
        targets = [
            token
            for token in block.group(0).replace("\\", " ").split()
            if token != ".PHONY:"
        ]
        output = run(["make", "help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        listed = {line.split()[0] for line in output.splitlines() if line.strip()}
        for target in targets:
            self.assertIn(target, listed, f"make help does not list {target}")

    def test_make_targets_pass_free_form_values_as_literal_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TemporaryRepository(Path(tmp))
            message = repo.root / 'msg$(shell touch PWNED_MSG)";.txt'
            message.write_text("feat(test): add thing\n", encoding="utf-8")
            result = repo.hook("commit-msg", str(message))
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertFalse((repo.root / "PWNED_MSG").exists())

            ref = 'feature/x";$(shell touch PWNED_REF)'
            result = repo.make("lifecycle-deleted-ref", env={"REF": ref})
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertFalse((repo.root / "PWNED_REF").exists())
            self.assertIn(ref, result.stdout)

    def test_make_hooks_delegates_to_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TemporaryRepository(Path(tmp))
            result = repo.make("hooks")
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(".githooks\n", repo.git("config", "--get", "core.hooksPath"))

    def test_commit_msg_hook_enforces_conventional_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TemporaryRepository(Path(tmp))
            bad = repo.root / "bad.txt"
            bad.write_text("bad message\n", encoding="utf-8")
            result = repo.hook("commit-msg", str(bad))
            self.assertNotEqual(0, result.returncode)
            self.assertIn("Conventional Commits", result.stderr)

            good = repo.root / "good.txt"
            good.write_text("feat(test): add thing\n", encoding="utf-8")
            result = repo.hook("commit-msg", str(good))
            self.assertEqual(0, result.returncode, result.stderr)

    def test_pre_commit_hook_enforces_branch_and_python_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TemporaryRepository(Path(tmp))
            repo.commit("chore: init", {"base.txt": "base\n"})
            repo.git("checkout", "-q", "-b", "feature/hook-test")
            (repo.root / "clean.py").write_text("class Clean:\n    pass\n", encoding="utf-8")
            repo.git("add", "clean.py")
            result = repo.hook("pre-commit")
            self.assertEqual(0, result.returncode, result.stderr)

            (repo.root / "bad.py").write_text("def bad():\n    pass\n", encoding="utf-8")
            repo.git("add", "bad.py")
            result = repo.hook("pre-commit")
            self.assertNotEqual(0, result.returncode)
            self.assertIn("PY101", result.stderr)

            repo.git("reset", "-q", "--", "bad.py")
            (repo.root / "bad.py").unlink()
            repo.git("checkout", "-q", "-b", "not-a-gitflow-branch")
            result = repo.hook("pre-commit")
            self.assertNotEqual(0, result.returncode)
            self.assertIn("not a Git Flow branch name", result.stderr)

    def test_pre_push_hook_gates_current_branch_and_protected_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TemporaryRepository(Path(tmp))
            repo.commit("chore: init", {"base.txt": "base\n"})
            repo.git("branch", "develop")
            repo.git("checkout", "-q", "-b", "feature/good")
            repo.commit("feat: good", {"good.txt": "good\n"})
            push = "refs/heads/feature/good {sha} refs/heads/feature/good {zero}\n"
            line = push.format(sha="a" * 40, zero="0" * 40)
            result = repo.hook("pre-push", input_text=line)
            self.assertEqual(0, result.returncode, result.stderr)

            repo.commit("bad message", {"bad.txt": "bad\n"})
            result = repo.hook("pre-push", input_text=line)
            self.assertNotEqual(0, result.returncode)
            self.assertIn("Conventional Commits", result.stderr)

            repo.git("checkout", "-q", "-b", "feature/other", "develop")
            result = repo.hook("pre-push", input_text=line)
            self.assertEqual(0, result.returncode, result.stderr)

            protected = "refs/heads/main {sha} refs/heads/main {zero}\n".format(
                sha="b" * 40, zero="0" * 40
            )
            result = repo.hook("pre-push", input_text=protected)
            self.assertEqual(0, result.returncode, result.stderr)

    def test_pre_push_unit_covers_deletion_and_non_deletion(self) -> None:
        with (ROOT / "gitflow.toml").open("rb") as fh:
            rules = tomllib.load(fh)
        zero = "0" * 40
        one = "1" * 40
        deletion = f"delete {zero} refs/heads/{{branch}} {one}\n"
        branch_push = (
            f"refs/heads/feature/good {one} refs/heads/feature/good {zero}\n"
        )
        cases = [
            (deletion.format(branch="release/0.1.0"), "feature/good", "feat: ok", 1),
            (deletion.format(branch="support/1.x"), "feature/good", "feat: ok", 0),
            (branch_push, "feature/good", "feat: ok", 0),
            (branch_push, "feature/good", "bad message", 1),
            (branch_push, "feature/other", "bad message", 0),
            (branch_push, None, "bad message", 0),
            (
                f"refs/heads/main {one} refs/heads/main {zero}\n",
                "feature/good",
                "bad message",
                0,
            ),
        ]
        for stdin_text, current, message, expected in cases:
            linter = lint_git.Linter(rules, StubGitClient(current, message))
            with (
                mock.patch.object(sys, "stdin", io.StringIO(stdin_text)),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                rc = linter.pre_push(lint_git.argparse.Namespace())
            self.assertEqual(expected, rc, (stdin_text, current, message))


class InMemoryGitHubGateway:
    def __init__(self, issues: dict[int, str], prs: list[dict], branches: list[str]) -> None:
        self.issues = dict(issues)
        self.prs = [dict(p) for p in prs]
        self.branches = set(branches)
        self.tips: dict[str, str] = {}
        self.deleted: list[str] = []
        self.restored: list[tuple[str, str]] = []
        self.comments: list[tuple[int, str]] = []

    def repo_name(self) -> str:
        return "owner/repo"

    def pr(self, number: int) -> dict | None:
        return next((dict(p) for p in self.prs if p["number"] == number), None)

    def closed_prs(self, limit: int = 1000) -> list[dict]:
        return [dict(p) for p in self.prs if p["state"] != "OPEN"][:limit]

    def open_prs(self) -> list[dict]:
        return [dict(p) for p in self.prs if p["state"] == "OPEN"]

    def open_pr_numbers_for_head(self, branch: str, open_prs: list[dict]) -> list[int]:
        return [
            int(p["number"]) for p in open_prs
            if p.get("headRefName") == branch and not p.get("isCrossRepository", False)
        ]

    def prs_for_head(self, branch: str, limit: int = 100) -> list[dict]:
        return [dict(p) for p in self.prs if p.get("headRefName") == branch][:limit]

    def issue_state(self, number: int) -> str | None:
        return self.issues.get(number)

    def close_issue(self, number: int, comment: str) -> bool:
        self.issues[number] = "CLOSED"
        return True

    def issue_has_marker(self, number: int, marker: str) -> bool:
        return any(n == number and marker in body for n, body in self.comments)

    def comment_issue(self, number: int, body: str) -> None:
        self.comments.append((number, body))

    def branch_exists(self, branch: str) -> bool:
        return branch in self.branches

    def branch_tip(self, branch: str) -> str | None:
        if branch in self.tips:
            return self.tips[branch]
        pr = next(
            (p for p in self.prs if p.get("headRefName") == branch and not p.get("isCrossRepository", False)),
            None,
        )
        return pr.get("headRefOid") if pr else None

    def list_remote_branches(self) -> list[str]:
        return sorted(self.branches)

    def restore_branch(self, branch: str, sha: str) -> bool:
        self.branches.add(branch)
        self.restored.append((branch, sha))
        return True

    def delete_branch(self, branch: str) -> CompletedProcess[str]:
        self.branches.discard(branch)
        self.deleted.append(branch)
        return CompletedProcess(["gh"], 0, "", "")


class BranchRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        with (ROOT / "gitflow.toml").open("rb") as fh:
            self.rules = tomllib.load(fh)

    def test_manual_deletion_blocked_for_short_lived_and_protected(self) -> None:
        rules = lint_git.BranchRules(self.rules)
        for branch in ("main", "develop", "feature/login", "release/0.1.0", "hotfix/0.1.1"):
            self.assertNotEqual([], rules.check_deletion(branch), branch)
        self.assertEqual([], rules.check_deletion("support/1.x"))

    def test_pre_push_rejects_deleting_release_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
            (root / "Makefile").write_text((ROOT / "Makefile").read_text(encoding="utf-8"), encoding="utf-8")
            lib_dir = root / ".githooks" / "lib"
            lib_dir.mkdir(parents=True)
            (lib_dir / "lint_git.py").write_text(LINT_GIT_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            (root / "gitflow.toml").write_text((ROOT / "gitflow.toml").read_text(encoding="utf-8"), encoding="utf-8")
            hook = root / ".githooks" / "pre-push"
            hook.write_text(PRE_PUSH_PATH.read_text(encoding="utf-8"), encoding="utf-8")

            for branch in ("release/0.1.0", "feature/old-name", "main"):
                stdin = f"delete {ZERO_SHA} refs/heads/{branch} {'1' * 40}\n"
                rc = run(["sh", str(hook)], cwd=root, input=stdin, text=True, capture_output=True)
                self.assertNotEqual(0, rc.returncode, f"deletion of {branch} should be rejected: {rc.stdout}")

            stdin = f"delete {ZERO_SHA} refs/heads/support/1.x {'1' * 40}\n"
            rc = run(["sh", str(hook)], cwd=root, input=stdin, text=True, capture_output=True)
            self.assertEqual(0, rc.returncode, rc.stderr)

            multi_blocked = (
                f"delete {ZERO_SHA} refs/heads/feature/login {'1' * 40}\n"
                f"delete {ZERO_SHA} refs/heads/support/1.x {'1' * 40}\n"
            )
            rc = run(["sh", str(hook)], cwd=root, input=multi_blocked, text=True, capture_output=True)
            self.assertEqual(1, rc.returncode, rc.stderr)

            multi_ok = (
                f"delete {ZERO_SHA} refs/heads/support/1.x {'1' * 40}\n"
                f"delete {ZERO_SHA} refs/heads/support/2.x {'1' * 40}\n"
            )
            rc = run(["sh", str(hook)], cwd=root, input=multi_ok, text=True, capture_output=True)
            self.assertEqual(0, rc.returncode, rc.stderr)

    def test_linter_cli_deletion_and_sync_pr(self) -> None:
        rc = run(
            [sys.executable, str(LINT_GIT_PATH), "--config", str(ROOT / "gitflow.toml"), "deletion", "release/0.1.0"],
            capture_output=True, text=True,
        )
        self.assertEqual(1, rc.returncode)

        sync_ok = run(
            [sys.executable, str(LINT_GIT_PATH), "pull-request", "main", "develop", "--body", "Sync main back into develop. Ref https://github.com/o/r/issues/3"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(0, sync_ok.returncode, sync_ok.stderr)

        sync_no_link = run(
            [sys.executable, str(LINT_GIT_PATH), "pull-request", "main", "develop", "--body", "Sync without issue link"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(1, sync_no_link.returncode)

        bad_target = run(
            [sys.executable, str(LINT_GIT_PATH), "pull-request", "release/0.1.0", "develop", "--body", "Closes #3"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(1, bad_target.returncode)


class BranchLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lifecycle_rules = branch_lifecycle.LifecycleRules.from_file(ROOT / "gitflow.toml")

    def make_pr(self, number: int, head: str, body: str, state: str | None = None, merged: bool = True) -> dict:
        effective_state = state if state is not None else ("MERGED" if merged else "CLOSED")
        return {
            "number": number,
            "headRefName": head,
            "headRefOid": f"sha-{number}",
            "baseRefName": "develop",
            "body": body,
            "state": effective_state,
            "mergedAt": "2026-01-01T00:00:00Z" if merged else None,
        }

    def engine(self, gateway: InMemoryGitHubGateway) -> object:
        return branch_lifecycle.BranchLifecycle(gateway, self.lifecycle_rules, dry_run=False)

    def test_release_branch_deleted_only_after_its_issue_closes(self) -> None:
        prs = [
            self.make_pr(10, "feature/one", "Closes #1"),
            self.make_pr(4, "release/0.1.0", "Closes #3", state="CLOSED", merged=True),
        ]
        gateway = InMemoryGitHubGateway(
            {1: "CLOSED", 3: "OPEN"},
            prs,
            ["feature/one", "release/0.1.0"],
        )
        engine = self.engine(gateway)
        engine.run_for_pr(10)
        self.assertEqual(["feature/one"], gateway.deleted)
        self.assertIn("release/0.1.0", gateway.branches)

        gateway.issues[3] = "CLOSED"
        engine.run_for_issue(3)
        self.assertEqual(["feature/one", "release/0.1.0"], gateway.deleted)
        self.assertEqual(set(), gateway.branches)

    def test_unmerged_release_pr_close_does_not_close_issue_so_branch_stays(self) -> None:
        prs = [self.make_pr(4, "release/0.1.0", "Closes #3", state="CLOSED", merged=False)]
        gateway = InMemoryGitHubGateway({3: "OPEN"}, prs, ["release/0.1.0"])
        engine = self.engine(gateway)
        engine.run_for_pr(4)
        self.assertEqual("OPEN", gateway.issues[3])
        self.assertIn("release/0.1.0", gateway.branches)

    def test_multi_issue_branch_waits_for_all_linked_issues(self) -> None:
        prs = [self.make_pr(20, "feature/issue-8-multi", "Closes #7")]
        gateway = InMemoryGitHubGateway({7: "CLOSED", 8: "OPEN"}, prs, ["feature/issue-8-multi"])
        engine = self.engine(gateway)
        engine.run_for_issue(7)
        self.assertIn("feature/issue-8-multi", gateway.branches)

        gateway.issues[8] = "CLOSED"
        engine.run_for_issue(8)
        self.assertIn("feature/issue-8-multi", gateway.deleted)

    def test_branch_kept_while_open_pr_or_unlinked(self) -> None:
        prs = [
            self.make_pr(30, "feature/open-pr", "Closes #30"),
            self.make_pr(31, "feature/no-issue", "some description", state="CLOSED", merged=False),
        ]
        gateway = InMemoryGitHubGateway(
            {30: "CLOSED", 31: "CLOSED"},
            prs + [self.make_pr(32, "feature/open-pr", "Closes #30", state="OPEN", merged=False)],
            ["feature/open-pr", "feature/no-issue", "support/1.x"],
        )
        engine = self.engine(gateway)
        engine.run_for_issue(30)
        engine.run_for_issue(31)
        self.assertEqual([], gateway.deleted)

    def test_branch_issue_number_pattern_and_dedup_comment(self) -> None:
        prs = [self.make_pr(40, "feature/issue-55-login", "Ref #55", state="CLOSED", merged=False)]
        gateway = InMemoryGitHubGateway({55: "CLOSED"}, prs, ["feature/issue-55-login"])
        engine = self.engine(gateway)
        engine.run_for_issue(55)
        engine.run_for_issue(55)
        self.assertEqual(1, gateway.deleted.count("feature/issue-55-login"))
        self.assertEqual(1, len(gateway.comments))

    def test_release_branch_bound_via_pr_body_deleted_once_issue_closed_and_pr_merged(self) -> None:
        open_pr = self.make_pr(4, "release/0.1.0", "Closes #3", state="OPEN", merged=False)
        gateway = InMemoryGitHubGateway({3: "OPEN"}, [open_pr], ["release/0.1.0"])

        self.engine(gateway).run_for_issue(3)
        self.assertIn("release/0.1.0", gateway.branches)
        self.assertEqual("OPEN", gateway.issues[3])

        gateway.issues[3] = "CLOSED"
        self.engine(gateway).run_for_issue(3)
        self.assertIn("release/0.1.0", gateway.branches)

        gateway.prs[0]["state"] = "MERGED"
        gateway.prs[0]["mergedAt"] = "2026-12-24T00:00:00Z"
        gateway.prs[0]["baseRefName"] = "main"
        self.engine(gateway).run_for_pr(4)
        self.assertEqual(["release/0.1.0"], gateway.deleted)

    def test_sweep_cleans_leftover_branches_with_closed_issues_only(self) -> None:
        prs = [
            self.make_pr(50, "release/0.1.0", "Closes #3"),
            self.make_pr(51, "feature/done", "Closes #50"),
        ]
        gateway = InMemoryGitHubGateway(
            {3: "CLOSED", 50: "CLOSED", 51: "OPEN"},
            prs + [self.make_pr(52, "feature/done", "Closes #51", state="OPEN", merged=False)],
            ["release/0.1.0", "feature/done", "main", "develop"],
        )
        self.engine(gateway).run_sweep()
        self.assertEqual(["release/0.1.0"], gateway.deleted)
        self.assertIn("feature/done", gateway.branches)
        self.assertIn("main", gateway.branches)

    def test_manual_deletion_on_github_restored_when_issue_open(self) -> None:
        prs = [
            self.make_pr(60, "feature/live", "Closes #60", state="OPEN", merged=False),
            self.make_pr(61, "feature/finished", "Closes #61"),
        ]
        gateway = InMemoryGitHubGateway(
            {60: "OPEN", 61: "CLOSED"},
            prs,
            [],  # branches were deleted on GitHub already
        )
        engine = self.engine(gateway)
        engine.run_for_deleted_ref("feature/live")
        self.assertIn("feature/live", gateway.branches)
        self.assertEqual([("feature/live", "sha-60")], gateway.restored)
        self.assertEqual(1, len(gateway.comments))

        engine.run_for_deleted_ref("feature/finished")
        self.assertNotIn("feature/finished", gateway.branches)

    def test_merged_pr_state_is_merged_not_closed(self) -> None:
        pr = self.make_pr(70, "feature/real-gh-state", "Closes #70")
        self.assertEqual("MERGED", pr["state"])
        gateway = InMemoryGitHubGateway({70: "OPEN"}, [pr], ["feature/real-gh-state"])
        engine = self.engine(gateway)
        engine.run_for_pr(70)
        self.assertEqual("CLOSED", gateway.issues[70])
        self.assertIn("feature/real-gh-state", gateway.deleted)

    def test_lint_pr_missing_issue_reports_link_violation_once(self) -> None:
        rc = run(
            [sys.executable, str(LINT_GIT_PATH), "pull-request", "feature/thing", "develop", "--body", "no link here", "--range", "HEAD..HEAD"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(1, rc.returncode)
        self.assertEqual(1, rc.stderr.count("pull request description must link an issue"), rc.stderr)

    def test_deleted_ref_restores_from_closed_pr_when_only_unrelated_open_prs_exist(self) -> None:
        prs = [
            self.make_pr(80, "feature/old", "Closes #80"),
            self.make_pr(81, "feature/unrelated", "Closes #81", state="OPEN", merged=False),
        ]
        gateway = InMemoryGitHubGateway({80: "OPEN", 81: "OPEN"}, prs, [])
        self.engine(gateway).run_for_deleted_ref("feature/old")
        self.assertIn("feature/old", gateway.branches)
        self.assertEqual([("feature/old", "sha-80")], gateway.restored)

    def test_failed_open_pr_lookup_aborts_without_deleting_branch(self) -> None:
        prs = [self.make_pr(90, "feature/done", "Closes #90")]
        gateway = InMemoryGitHubGateway({90: "CLOSED"}, prs, ["feature/done"])

        def raise_outage(branch: str, limit: int = 100) -> list[dict]:
            raise SystemExit("cannot list PRs for branch, aborting: simulated outage")

        gateway.prs_for_head = raise_outage  # type: ignore[method-assign]
        engine = self.engine(gateway)
        with self.assertRaises(SystemExit):
            engine.run_for_issue(90)
        with self.assertRaises(SystemExit):
            engine.run_sweep()
        self.assertIn("feature/done", gateway.branches)
        self.assertEqual([], gateway.deleted)

    def test_real_gateway_pr_list_failure_raises_system_exit(self) -> None:
        gateway = branch_lifecycle.GitHubGateway(ROOT, "owner/repo")

        def failing_gh(*args: str) -> CompletedProcess[str]:
            return CompletedProcess(args, 1, "", "HTTP 502")

        gateway.gh = failing_gh
        with self.assertRaises(SystemExit):
            gateway.open_prs()
        with self.assertRaises(SystemExit):
            gateway.closed_prs()
        with self.assertRaises(SystemExit):
            gateway.prs_for_head("feature/x")

    def test_issue_state_rejects_non_state_output(self) -> None:
        gateway = branch_lifecycle.GitHubGateway(ROOT, "owner/repo")
        gateway.gh = lambda *args: CompletedProcess(args, 0, "ok\n", "")
        self.assertIsNone(gateway.issue_state(1))

        prs = [self.make_pr(111, "feature/weird", "Closes #111")]
        weird_gw = InMemoryGitHubGateway({111: "UNKNOWN_OUTPUT"}, prs, ["feature/weird"])
        self.engine(weird_gw).run_sweep()
        self.assertIn("feature/weird", weird_gw.branches)
        self.assertEqual([], weird_gw.deleted)

    def test_fork_open_pr_does_not_occupysame_named_local_branch(self) -> None:
        merged = self.make_pr(112, "feature/local", "Closes #112")
        fork_open = self.make_pr(113, "feature/local", "Closes #113", state="OPEN", merged=False)
        fork_open["isCrossRepository"] = True
        gateway = InMemoryGitHubGateway({112: "CLOSED", 113: "OPEN"}, [merged, fork_open], ["feature/local"])
        self.engine(gateway).run_sweep()
        self.assertEqual(["feature/local"], gateway.deleted)

    def test_close_issue_failure_sets_failed_closes_for_nonzero_exit(self) -> None:
        pr = self.make_pr(114, "feature/failclose", "Closes #114")
        gateway = InMemoryGitHubGateway({114: "OPEN"}, [pr], ["feature/failclose"])
        gateway.close_issue = lambda number, comment: False  # type: ignore[method-assign]
        lifecycle = self.engine(gateway)
        lifecycle.run_for_pr(114)
        self.assertEqual([114], lifecycle.failed_closes)
        self.assertIn("feature/failclose", gateway.branches)

    def test_unmerged_pr_close_event_keeps_other_branch_with_open_pr_alive(self) -> None:
        pr_shared = self.make_pr(115, "feature/shared", "Closes #115")
        pr_other = self.make_pr(116, "feature/other", "Closes #115", state="OPEN", merged=False)
        gateway = InMemoryGitHubGateway({115: "CLOSED"}, [pr_shared, pr_other], ["feature/shared", "feature/other"])
        engine = self.engine(gateway)
        engine.run_for_issue(115)
        self.assertNotIn("feature/shared", gateway.branches)
        self.assertIn("feature/other", gateway.branches)

        pr_shared["state"] = "CLOSED"
        pr_other["state"] = "CLOSED"
        gateway.prs = [p for p in gateway.prs if p["number"] != 116]
        closed_other = dict(pr_other, number=117, state="CLOSED", mergedAt=None)
        gateway.prs.append(closed_other)
        gateway.issues[115] = "CLOSED"
        engine.run_for_pr(117)
        self.assertNotIn("feature/other", gateway.branches)

    def test_reused_branch_name_with_new_tip_is_not_linked_to_old_closed_pr(self) -> None:
        prs = [self.make_pr(100, "feature/login", "Closes #100")]
        gateway = InMemoryGitHubGateway({100: "CLOSED"}, prs, ["feature/login"])
        gateway.tips["feature/login"] = "brand-new-unmerged-commit"
        self.engine(gateway).run_sweep()
        self.assertIn("feature/login", gateway.branches)
        self.assertEqual([], gateway.deleted)

    def test_fork_pr_body_does_not_bind_or_delete_local_branch(self) -> None:
        local_pr = self.make_pr(101, "release/1.2.3", "Refs #101", state="OPEN", merged=False)
        fork_pr = self.make_pr(102, "release/1.2.3", "Closes #101", state="CLOSED", merged=False)
        fork_pr["isCrossRepository"] = True
        gateway = InMemoryGitHubGateway({101: "CLOSED"}, [local_pr, fork_pr], ["release/1.2.3"])
        self.engine(gateway).run_sweep()
        self.assertIn("release/1.2.3", gateway.branches)

    def test_unknown_issue_state_skips_restore_without_comment(self) -> None:
        prs = [self.make_pr(103, "feature/mystery", "Closes #103")]
        gateway = InMemoryGitHubGateway({}, prs, [])
        self.engine(gateway).run_for_deleted_ref("feature/mystery")
        self.assertNotIn("feature/mystery", gateway.branches)
        self.assertEqual([], gateway.restored)
        self.assertEqual([], gateway.comments)

    def test_sweep_closes_leftover_issues_of_merged_prs(self) -> None:
        pr = self.make_pr(104, "feature/backfill", "Closes #104")
        pr["mergedAt"] = datetime.now(timezone.utc).isoformat()
        gateway = InMemoryGitHubGateway({104: "OPEN"}, [pr], ["feature/backfill"])
        report = self.engine(gateway).run_sweep()
        self.assertEqual("CLOSED", gateway.issues[104])
        self.assertIn(104, report.closed_issues)
        self.assertIn("feature/backfill", gateway.deleted)

    def test_sweep_does_not_close_issue_when_branch_tip_moved_or_merge_old(self) -> None:
        moved = self.make_pr(107, "feature/moved", "Closes #107")
        moved["mergedAt"] = datetime.now(timezone.utc).isoformat()
        old = self.make_pr(108, "feature/oldtip", "Closes #108")
        old["mergedAt"] = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        gateway = InMemoryGitHubGateway(
            {107: "OPEN", 108: "OPEN"}, [moved, old], ["feature/moved", "feature/oldtip"]
        )
        gateway.tips["feature/moved"] = "recreated-commit"
        self.engine(gateway).run_sweep()
        self.assertEqual("OPEN", gateway.issues[107])
        self.assertEqual("OPEN", gateway.issues[108])
        self.assertEqual([], gateway.deleted)

    def test_list_remote_branches_failure_raises_system_exit(self) -> None:
        gateway = branch_lifecycle.GitHubGateway(ROOT, "owner/repo")
        gateway.gh = lambda *args: CompletedProcess(args, 1, "", "HTTP 502")
        with self.assertRaises(SystemExit):
            gateway.list_remote_branches()

    def test_unreadable_branch_tip_aborts_without_deleting_branch(self) -> None:
        prs = [self.make_pr(117, "feature/notip", "Closes #117")]
        gateway = InMemoryGitHubGateway({117: "CLOSED"}, prs, ["feature/notip"])
        gateway.tips["feature/notip"] = None  # type: ignore[assignment]
        with self.assertRaises(SystemExit):
            self.engine(gateway).run_sweep()
        self.assertIn("feature/notip", gateway.branches)
        self.assertEqual([], gateway.deleted)

    def test_failed_restore_is_reported_and_sweep_restores_missing_open_pr_branch(self) -> None:
        pr = self.make_pr(118, "feature/lost", "Closes #118", state="OPEN", merged=False)
        gateway = InMemoryGitHubGateway({118: "OPEN"}, [pr], [])
        gateway.restore_branch = lambda branch, sha: False  # type: ignore[method-assign]
        engine = self.engine(gateway)
        engine.run_for_deleted_ref("feature/lost")
        self.assertEqual(["feature/lost"], engine.failed_restores)

        gateway2 = InMemoryGitHubGateway({118: "OPEN"}, [pr], [])
        engine2 = self.engine(gateway2)
        engine2.run_sweep()
        self.assertIn("feature/lost", gateway2.branches)
        self.assertEqual([], engine2.failed_restores)

    def test_restore_fallback_ignores_fork_prs(self) -> None:
        fork_pr = self.make_pr(105, "feature/forked", "Closes #105", state="CLOSED", merged=False)
        fork_pr["isCrossRepository"] = True
        local_pr = self.make_pr(106, "feature/forked", "Closes #105", state="CLOSED", merged=True)
        gateway = InMemoryGitHubGateway({105: "OPEN"}, [fork_pr, local_pr], [])
        self.engine(gateway).run_for_deleted_ref("feature/forked")
        self.assertEqual([("feature/forked", "sha-106")], gateway.restored)

    def test_no_delete_restore_flapping_when_stale_pr_has_open_issue(self) -> None:
        stale_pr = self.make_pr(109, "feature/login", "Closes #107", state="CLOSED", merged=False)
        merged_pr = self.make_pr(110, "feature/login", "Closes #108")
        prs = [stale_pr, merged_pr]
        gateway = InMemoryGitHubGateway({107: "OPEN", 108: "CLOSED"}, prs, ["feature/login"])
        gateway.tips["feature/login"] = "sha-110"
        engine = self.engine(gateway)
        engine.run_for_pr(110)
        self.assertNotIn("feature/login", gateway.branches)

        engine.run_for_deleted_ref("feature/login")
        self.assertNotIn("feature/login", gateway.branches)
        self.assertEqual([], gateway.restored)


class BootstrapSettingsTest(unittest.TestCase):
    def test_ruleset_fingerprint_changes_and_repo_settings_disables_auto_delete(self) -> None:
        with mock.patch.object(bootstrap_repo.Bootstrapper, "load_state", return_value={}):
            b = bootstrap_repo.Bootstrapper(auto=True, dry_run=False)
        fp1 = b.ruleset_fingerprint()
        self.assertEqual(64, len(fp1))

        calls: list[tuple[str, ...]] = []

        def fake_gh(*args: str, env: object = None, input_text: str | None = None) -> CompletedProcess[str]:
            calls.append(args)
            if "--jq" in args:
                return CompletedProcess(args, 0, "true\n", "")
            return CompletedProcess(args, 0, "", "")

        b.gh = fake_gh  # type: ignore[method-assign]
        b.step_repo_settings()
        self.assertTrue(b.done.get("repo_settings"))
        self.assertTrue(any("-X" in c and "PATCH" in c for c in calls))

    def test_subset_matches_ignores_defaults_and_order_but_detects_changes(self) -> None:
        with mock.patch.object(bootstrap_repo.Bootstrapper, "load_state", return_value={}):
            b = bootstrap_repo.Bootstrapper(auto=True, dry_run=False)
        expected = {
            "enforcement": "active",
            "rules": [
                {"type": "deletion"},
                {"type": "pull_request", "parameters": {"required_approving_review_count": 1}},
            ],
        }
        remote = {
            "enforcement": "active",
            "bypass_actors": [],
            "rules": [
                {"type": "pull_request", "parameters": {"required_approving_review_count": 1, "dismiss_stale_reviews_on_push": False}},
                {"type": "deletion"},
            ],
        }
        self.assertTrue(b.subset_matches(expected, remote))
        missing = {"enforcement": "active", "rules": [{"type": "deletion"}]}
        self.assertFalse(b.subset_matches(expected, missing))
        changed = {
            "enforcement": "active",
            "rules": [
                {"type": "deletion"},
                {"type": "pull_request", "parameters": {"required_approving_review_count": 2}},
            ],
        }
        self.assertFalse(b.subset_matches(expected, changed))
        self.assertFalse(b.subset_matches({**expected, "extra": True}, remote))

    def test_ruleset_hash_gates_resync_and_repo_settings_skips_when_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            bootstrap_repo.Bootstrapper, "load_state", return_value={}
        ):
            rules_dir = Path(tmp)
            spec = {
                "name": "custom",
                "target": "branch",
                "enforcement": "active",
                "rules": [{"type": "deletion"}],
            }
            (rules_dir / "custom.json").write_text(jsonlib.dumps(spec), encoding="utf-8")
            calls: list[tuple[str, ...]] = []

            def fake_gh(*args: str, env: object = None, input_text: str | None = None) -> CompletedProcess[str]:
                calls.append(args)
                if args[:2] == ("api", "repos/{owner}/{repo}/rulesets"):
                    return CompletedProcess(args, 0, jsonlib.dumps([{"name": "custom", "id": 7}]), "")
                if args[:2] == ("api", "repos/{owner}/{repo}/rulesets/7") and "-X" not in args:
                    remote = {**spec, "rules": [{"type": "deletion", "parameters": {}}]}
                    return CompletedProcess(args, 0, jsonlib.dumps(remote), "")
                if "--jq" in args:
                    return CompletedProcess(args, 0, "false\n", "")
                return CompletedProcess(args, 0, "", "")

            with mock.patch.object(bootstrap_repo, "RULESET_DIR", rules_dir):
                b = bootstrap_repo.Bootstrapper(auto=True, dry_run=False)
                b.gh = fake_gh  # type: ignore[method-assign]
                b.step_rulesets()
                self.assertEqual(b.ruleset_fingerprint(), b.done.get("rulesets_hash"))
                self.assertFalse(any("PUT" in c for c in calls))

                (rules_dir / "custom.json").write_text(
                    jsonlib.dumps({**spec, "enforcement": "disabled"}), encoding="utf-8"
                )
                b2 = bootstrap_repo.Bootstrapper(auto=True, dry_run=False)
                b2.done = dict(b.done)
                b2.gh = fake_gh  # type: ignore[method-assign]
                b2.step_rulesets()
                self.assertTrue(any("PUT" in c for c in calls))

            calls.clear()
            b.step_repo_settings()
            self.assertFalse(any("PATCH" in c for c in calls))
            self.assertTrue(any("--jq" in c for c in calls))

    def test_step_repo_settings_records_warning_on_failure(self) -> None:
        with mock.patch.object(bootstrap_repo.Bootstrapper, "load_state", return_value={}):
            b = bootstrap_repo.Bootstrapper(auto=True, dry_run=False)
            b.gh = lambda *args, env=None, input_text=None: CompletedProcess(args, 1, "", "403 Forbidden")  # type: ignore[method-assign]
        b.step_repo_settings()
        self.assertFalse(b.done.get("repo_settings", False))
        self.assertTrue(b.warnings)


if __name__ == "__main__":
    unittest.main()
