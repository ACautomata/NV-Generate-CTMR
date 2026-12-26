"""Exercise the PR review autofix watcher, Claude Code hooks and task commands."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".github"
sys.path.insert(0, str(SCRIPTS))
import review_autofix
from review import autofix
from review.github import GitHub
from review.model import Review
sys.path.pop(0)

HEADS = ["a" * 40, "c" * 40, "d" * 40, "e" * 40]
REPO = "owner/ordo"
BLOCKER = {
    "cause": "missing-close",
    "scope": "loader",
    "behavior": "release-on-error",
    "severity": "blocker",
    "path": "loader.py",
    "line": 1,
    "evidence": "On failure a handle leaks",
    "also": ["other.py:2"],
    "acceptance": "Close all handles",
}
NOTE = {**BLOCKER, "severity": "suggestion", "cause": "note-cause"}
THREAD = {
    "id": "PRRT_1",
    "path": "a.py",
    "line": 3,
    "outdated": False,
    "comments": [{"author": "sam", "body": "please fix this"}],
}


class ReviewFactory:
    def summary(
        self,
        heads: list[str],
        findings: list[tuple[dict, str]] | tuple = (),
        *,
        both_clear: bool = False,
        cycle: int = 1,
        last_command: int = 0,
    ) -> str:
        entries = {}
        for index, (item, status) in enumerate(findings, 1):
            entries[f"F{index:03}"] = {**item, "status": status, "proof": ""}
        review = Review(
            cycle=cycle,
            heads=list(heads),
            start="b" * 40,
            scope="full",
            findings=entries,
            last_command=last_command,
            both_clear=both_clear,
        )
        return review.render()


class FakeGateway:
    def __init__(self) -> None:
        self.repo = REPO
        self.number = 7
        self.pr = {
            "number": 7,
            "state": "open",
            "draft": False,
            "headRefName": "feature/test",
            "head": {"sha": HEADS[0], "repo": {"full_name": REPO}},
        }
        self.summary_body: str | None = None
        self.thread_list: list[dict] = []
        self.run_list: list[dict] = []
        self.comments: list[str] = []
        self.replies: list[tuple[str, str]] = []
        self.resolved: list[str] = []

    def pull(self) -> dict:
        return deepcopy(self.pr)

    def summary(self) -> dict | None:
        if self.summary_body is None:
            return None
        return {"id": 55, "body": self.summary_body}

    def threads(self) -> list[dict]:
        return deepcopy(self.thread_list)

    def runs(self, head: str) -> list[dict]:
        return deepcopy(self.run_list)

    def comment(self, body: str) -> dict:
        self.comments.append(body)
        return {"id": 900 + len(self.comments), "body": body}

    def reply_thread(self, thread: str, body: str) -> None:
        self.replies.append((thread, body))

    def resolve_thread(self, thread: str) -> None:
        self.resolved.append(thread)


class WatchStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", "-b", "feature/test"], cwd=self.root, check=True)

    def test_state_round_trips_validates_and_clears(self) -> None:
        store = autofix.WatchStore(self.root)
        self.assertIsNone(store.load())
        watch = autofix.Watch(repo=REPO, number=7, branch="feature/test", session="s1", delivered="fp")
        store.save(watch)
        self.assertEqual(watch, autofix.WatchStore(self.root).load())
        store.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            store.load()
        store.path.write_text(json.dumps({"version": 1, "repo": REPO}), encoding="utf-8")
        with self.assertRaises(ValueError):
            store.load()
        store.clear()
        self.assertIsNone(store.load())

    def test_lock_is_exclusive_until_released(self) -> None:
        store = autofix.WatchStore(self.root)
        with store.lock() as first:
            self.assertTrue(first)
            with autofix.WatchStore(self.root).lock() as second:
                self.assertFalse(second)
        with store.lock() as again:
            self.assertTrue(again)

    def test_not_a_git_repository_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                autofix.WatchStore(Path(temp))


class CommandTriggersTest(unittest.TestCase):
    def test_pr_creation_and_review_triggers(self) -> None:
        for command in ("gh pr create --fill", "git push && gh pr create --title x"):
            self.assertTrue(autofix.CommandTriggers(command).creates_pr(), command)
        for command in ("gh pr view 7", "git status", "echo gh pr created"):
            self.assertFalse(autofix.CommandTriggers(command).creates_pr(), command)
        for command in (
            "git push",
            "git -C repo push origin HEAD",
            "git -C \"my repo\" --no-pager push origin HEAD",
            "git status && git push",
            "gh pr ready",
            "gh pr comment 7 --body '/review restart'",
            "make review-restart",
            "make review-watch",
        ):
            self.assertTrue(autofix.CommandTriggers(command).triggers_review(), command)
        for command in (
            "git status",
            "git commit -m \"fix push handling\"",
            "git log --grep push",
            "git log -grep push",
            "gh pr view",
            "make review-resolve",
            "make test",
        ):
            self.assertFalse(autofix.CommandTriggers(command).triggers_review(), command)


class AutofixTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        subprocess.run(["git", "init", "-q", "-b", "feature/test"], cwd=self.root, check=True)
        self.enterContext(chdir(self.root))
        self.reviews = ReviewFactory()
        self.gateway = FakeGateway()
        connect = mock.patch.object(autofix.Autofix, "connect", return_value=self.gateway)
        connect.start()
        self.addCleanup(connect.stop)
        locate = mock.patch.object(autofix.Autofix, "locate", return_value=self.gateway)
        locate.start()
        self.addCleanup(locate.stop)
        self.store = autofix.WatchStore(self.root)
        self.autofix = autofix.Autofix(interval=0.0, timeout=5.0, sleep=lambda seconds: None)

    def activate(self, session: str = "s1") -> None:
        self.store.save(autofix.Watch(repo=REPO, number=7, branch="feature/test", session=session))
    def test_tool_hook_activates_on_pr_create_and_delivers_result(self) -> None:
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        hook = {
            "cwd": str(self.root),
            "session_id": "s1",
            "tool_input": {"command": "gh pr create --fill --base develop"},
        }
        message = self.autofix.hook_tool(hook)
        self.assertIsNotNone(message)
        self.assertIn("F001", message)
        self.assertIn("missing-close", message)
        self.assertIn("loader.py:1", message)
        self.assertIn("Review autofix rules", message)
        self.assertIn("make review-dismiss", message)
        self.assertIn("make review-resolve", message)
        state = self.store.load()
        self.assertEqual((REPO, 7, "feature/test", "s1"), (state.repo, state.number, state.branch, state.session))
        self.assertNotEqual("", state.delivered)
        self.assertIsNone(self.autofix.hook_tool({**hook, "tool_input": {"command": "git status"}}))
        self.assertIsNone(self.autofix.hook_tool({**hook, "tool_input": {"command": "git push"}}))
        self.assertIsNone(self.autofix.hook_tool({**hook, "tool_input": {"command": "gh pr create"}}))

    def test_creating_another_pr_switches_the_watch(self) -> None:
        self.activate()
        self.gateway.number = 8
        self.gateway.pr["number"] = 8
        self.gateway.pr["headRefName"] = "feature/second"
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        message = self.autofix.hook_tool(
            {
                "cwd": str(self.root),
                "session_id": "s1",
                "tool_input": {"command": "gh pr create --fill"},
            }
        )
        self.assertIn("PR #8", message)
        self.assertEqual(8, self.store.load().number)

    def test_unrelated_tool_calls_without_watch_do_nothing(self) -> None:
        hook = {"cwd": str(self.root), "session_id": "s1", "tool_input": {"command": "git status"}}
        self.assertIsNone(self.autofix.hook_tool(hook))
        self.assertIsNone(self.store.load())

    def test_corrupt_tool_input_does_not_activate(self) -> None:
        hook = {"cwd": str(self.root), "session_id": "s1", "tool_input": "not-a-dict"}
        self.assertIsNone(self.autofix.hook_tool(hook))
        self.assertIsNone(self.store.load())

    def test_push_waits_for_new_head_result(self) -> None:
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        self.activate()
        hook = {"cwd": str(self.root), "session_id": "s1", "tool_input": {"command": "git push"}}
        first = self.autofix.hook_tool(hook)
        self.assertIn(HEADS[0][:10], first)
        self.gateway.pr["head"]["sha"] = HEADS[1]
        self.gateway.run_list = [{"status": "in_progress", "conclusion": None}]
        sleeps: list[float] = []

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            if len(sleeps) == 1:
                self.gateway.run_list = [{"status": "completed", "conclusion": "success"}]
                self.gateway.summary_body = self.reviews.summary(
                    [HEADS[0], HEADS[1]], [(BLOCKER, "open")]
                )

        self.autofix.sleep = sleeper
        second = self.autofix.hook_tool({**hook, "tool_input": {"command": "git push origin HEAD"}})
        self.assertEqual([0.0], sleeps)
        self.assertIn(HEADS[1][:10], second)
        self.assertIn("F001", second)

    def test_clean_review_is_quiet_and_unresolved_threads_are_reported(self) -> None:
        self.activate()
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [], both_clear=True)
        self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
        self.assertEqual(f"clean:{HEADS[0]}", self.store.load().delivered)
        self.gateway.thread_list = [THREAD]
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("PRRT_1", message)
        self.assertIn("please fix this", message)
        self.assertIn("No actionable AI review findings remain", message)
        self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))

    def test_suggestion_finding_is_delivered_and_incomplete_deep_review_is_reported(self) -> None:
        self.activate()
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(NOTE, "open")])
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("F001", message)
        self.assertIn("suggestion", message)
        self.gateway.summary_body = self.reviews.summary([HEADS[1]], [], both_clear=False)
        self.gateway.pr["head"]["sha"] = HEADS[1]
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("awaiting review", message)
        self.assertIn("deep review may not have published", message)

    def test_restart_after_pause_waits_for_new_cycle(self) -> None:
        self.gateway.pr["head"]["sha"] = HEADS[2]
        self.gateway.summary_body = self.reviews.summary(HEADS[:3], [(BLOCKER, "open")])
        self.activate()
        paused = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("paused", paused)
        self.assertIn("make review-restart", paused)
        self.gateway.pr["head"]["sha"] = HEADS[3]
        reminder = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("has not been reviewed", reminder)
        self.assertIn("make review-restart", reminder)
        restart = self.autofix.restart()
        self.assertIn("/review restart", restart)
        self.assertEqual(["/review restart"], self.gateway.comments)
        state = self.store.load()
        self.assertGreater(state.command, 0)
        self.assertEqual("", state.delivered)
        self.assertEqual("wait", self.autofix.inspect(state).kind)
        self.gateway.summary_body = self.reviews.summary(
            [HEADS[3]], [(BLOCKER, "open")], cycle=2, last_command=state.command
        )
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("cycle 2", message)
        self.assertIn("F001", message)
        self.assertEqual(0, self.store.load().command)

    def test_restart_review_is_redelivered_when_same_head_gets_new_cycle(self) -> None:
        self.gateway.summary_body = self.reviews.summary(HEADS[:3], [(BLOCKER, "open")])
        self.gateway.pr["head"]["sha"] = HEADS[2]
        self.activate()
        self.assertIn("paused", self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
        self.autofix.restart()
        state = self.store.load()
        self.gateway.summary_body = self.reviews.summary(
            [HEADS[2]], [(BLOCKER, "open")], cycle=2, last_command=state.command
        )
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("cycle 2", message)
        self.assertIn(HEADS[2][:10], message)

    def test_session_start_redelivers_for_new_session_and_reports_status(self) -> None:
        self.activate()
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        hook = {"cwd": str(self.root), "session_id": "s1"}
        self.assertIsNotNone(self.autofix.hook_watch(hook))
        self.assertIsNone(self.autofix.hook_watch(hook))
        status = json.loads(self.autofix.hook_session({"cwd": str(self.root)}))
        self.assertIn("watching PR #7", status["hookSpecificOutput"]["additionalContext"])
        restarted = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s2"})
        self.assertIsNotNone(restarted)
        self.assertIn("F001", restarted)
        self.assertEqual("s2", self.store.load().session)

    def test_session_start_waits_for_pending_review_after_restart(self) -> None:
        self.activate()
        self.gateway.pr["head"]["sha"] = HEADS[0]
        self.gateway.summary_body = self.reviews.summary([HEADS[1]], [(BLOCKER, "open")])
        self.gateway.run_list = [{"status": "queued", "conclusion": None}]

        def sleeper(seconds: float) -> None:
            self.gateway.run_list = []
            self.gateway.summary_body = self.reviews.summary(
                [HEADS[1], HEADS[0]], [(BLOCKER, "open")]
            )

        self.autofix.sleep = sleeper
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s2"})
        self.assertIn(HEADS[0][:10], message)
        self.assertIn("F001", message)

    def test_failed_review_timeout_and_closed_pr(self) -> None:
        self.activate()
        self.gateway.run_list = [{"status": "completed", "conclusion": "failure"}]
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("failure", message)
        self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
        self.gateway.run_list = []
        quick = autofix.Autofix(interval=0.0, timeout=0.0, sleep=lambda seconds: None)
        timeout = quick.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertIn("still waiting", timeout)
        self.assertIn(HEADS[0][:10], timeout)
        self.gateway.pr["state"] = "closed"
        self.assertIsNone(quick.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
        self.assertIsNone(self.store.load())

    def test_no_session_start_hook_output_without_watch(self) -> None:
        self.assertIsNone(self.autofix.hook_session({"cwd": str(self.root)}))
        self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))

    def test_draft_pr_waits_until_ready(self) -> None:
        self.activate()
        self.gateway.pr["draft"] = True
        self.assertEqual("draft", self.autofix.inspect(self.store.load()).kind)
        sleeps: list[float] = []

        def sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            self.gateway.pr["draft"] = False
            self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])

        self.autofix.sleep = sleeper
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertEqual([0.0], sleeps)
        self.assertIn("F001", message)

    def test_unwatch_cancels_a_waiting_watcher(self) -> None:
        self.activate()
        self.gateway.run_list = [{"status": "in_progress", "conclusion": None}]

        def sleeper(seconds: float) -> None:
            self.assertIn("stopped watching", self.autofix.unwatch())

        self.autofix.sleep = sleeper
        self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
        self.assertIsNone(self.store.load())

    def test_switching_the_watched_pr_adopts_the_new_watch(self) -> None:
        self.activate()
        self.gateway.run_list = [{"status": "in_progress", "conclusion": None}]
        sleeps: list[int] = []

        def sleeper(seconds: float) -> None:
            sleeps.append(1)
            if len(sleeps) == 1:
                self.gateway.number = 8
                self.gateway.pr["number"] = 8
                self.store.save(
                    autofix.Watch(repo=REPO, number=8, branch="feature/second", session="s1")
                )
            else:
                self.gateway.run_list = []
                self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])

        self.autofix.sleep = sleeper
        message = self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"})
        self.assertEqual(2, len(sleeps))
        self.assertIn("PR #8", message)
        self.assertEqual(8, self.store.load().number)

    def test_stop_hook_reminds_once_about_delivered_unhandled_items(self) -> None:
        self.activate()
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        self.gateway.thread_list = [THREAD]
        hook = {"cwd": str(self.root), "session_id": "s1"}
        self.assertIsNone(autofix.Autofix().hook_stop(hook))
        self.assertIsNotNone(self.autofix.hook_watch(hook))
        decision = json.loads(self.autofix.hook_stop({**hook, "stop_hook_active": False}))
        self.assertEqual("block", decision["decision"])
        self.assertIn("F001", decision["reason"])
        self.assertIn("PRRT_1", decision["reason"])
        self.assertIn("make review-dismiss", decision["reason"])
        self.assertIn("make review-resolve", decision["reason"])
        self.assertIn("Not repeated", decision["reason"])
        self.assertIsNone(self.autofix.hook_stop({**hook, "stop_hook_active": True}))
        self.assertIsNone(self.autofix.hook_stop({**hook, "session_id": "other"}))
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [], both_clear=True)
        self.gateway.thread_list = []
        self.assertIsNone(self.autofix.hook_stop(hook))

    def test_locked_watcher_makes_duplicate_hooks_exit_quietly(self) -> None:
        self.activate()
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [(BLOCKER, "open")])
        with self.store.watching() as active:
            self.assertTrue(active)
            self.assertIsNone(self.autofix.hook_watch({"cwd": str(self.root), "session_id": "s1"}))
            self.assertIsNone(
                self.autofix.hook_tool(
                    {"cwd": str(self.root), "session_id": "s1", "tool_input": {"command": "git push"}}
                )
            )
            self.assertIn("stopped watching", self.autofix.unwatch())


    def test_threads_resolve_and_dismiss(self) -> None:
        self.activate()
        self.gateway.thread_list = [THREAD]
        listing = self.autofix.threads()
        self.assertIn("PRRT_1", listing)
        self.assertIn("a.py:3", listing)
        self.assertIn("@sam", listing)
        resolved = self.autofix.resolve("PRRT_1", "Fixed in abc123")
        self.assertEqual([("PRRT_1", "Fixed in abc123")], self.gateway.replies)
        self.assertEqual(["PRRT_1"], self.gateway.resolved)
        self.assertIn("replied to and resolved", resolved)
        self.gateway.thread_list = []
        self.assertIn("no unresolved review threads", self.autofix.threads())
        with self.assertRaises(ValueError):
            self.autofix.resolve("PRRT_2", "")
        text = self.autofix.dismiss(" F001 ", "  not a leak\n because X closes  ")
        self.assertEqual(["/review dismiss F001: not a leak because X closes"], self.gateway.comments)
        self.assertIn("F001", text)
        for finding, reason in (("bad", "reason"), ("F001", "   "), ("F001", "x" * 501)):
            with self.assertRaises(ValueError):
                self.autofix.dismiss(finding, reason)
        with self.assertRaises(ValueError):
            self.autofix.resolve("", "x")
        with self.assertRaises(ValueError):
            self.autofix.resolve("PRRT_1", "x" * 4001)

    def test_restart_without_watch_registers_watch(self) -> None:
        text = self.autofix.restart()
        self.assertEqual(["/review restart"], self.gateway.comments)
        state = self.store.load()
        self.assertEqual((REPO, 7, "feature/test"), (state.repo, state.number, state.branch))
        self.assertGreater(state.command, 0)
        self.assertIn("/review restart", text)
        self.gateway.pr["state"] = "closed"
        with self.assertRaises(ValueError):
            self.autofix.restart()

    def test_activate_unwatch_and_manual_wait(self) -> None:
        text = self.autofix.activate()
        self.assertIn("watching PR #7", text)
        self.assertEqual(7, self.store.load().number)
        self.assertIn("stopped watching PR #7", self.autofix.unwatch())
        self.assertIsNone(self.store.load())
        self.assertIn("no active watch", self.autofix.unwatch())
        self.gateway.summary_body = self.reviews.summary([HEADS[0]], [], both_clear=True)
        text = self.autofix.manual_wait()
        self.assertIn("is clean", text)
        self.assertEqual(f"clean:{HEADS[0]}", self.store.load().delivered)
        self.gateway.pr["state"] = "closed"
        text = self.autofix.manual_wait()
        self.assertIn("closed or merged", text)
        self.assertIsNone(self.store.load())

    def test_activate_requires_open_pr(self) -> None:
        with mock.patch.object(autofix.Autofix, "locate", return_value=None):
            with self.assertRaises(ValueError):
                self.autofix.activate()
        self.gateway.pr["state"] = "closed"
        with self.assertRaises(ValueError):
            self.autofix.activate()
        with mock.patch.object(autofix.Autofix, "locate", return_value=None):
            with self.assertRaises(ValueError):
                self.autofix.threads()


class GitHubGatewayTest(unittest.TestCase):
    def test_current_resolves_repository_and_number(self) -> None:
        ok = subprocess.CompletedProcess(
            ["gh"], 0, '{"number": 7, "url": "https://github.com/owner/ordo/pull/7"}', ""
        )
        with mock.patch.object(subprocess, "run", return_value=ok):
            github = GitHub.current()
        self.assertEqual((REPO, 7), (github.repo, github.number))
        failed = subprocess.CompletedProcess(["gh"], 1, "", "no pull request")
        with mock.patch.object(subprocess, "run", return_value=failed):
            self.assertIsNone(GitHub.current())
        foreign = subprocess.CompletedProcess(
            ["gh"], 0, '{"number": 7, "url": "https://example.com/owner/ordo/pull/7"}', ""
        )
        with mock.patch.object(subprocess, "run", return_value=foreign):
            self.assertIsNone(GitHub.current())

    def test_threads_query_normalizes_unresolved_threads(self) -> None:
        github = GitHub(REPO, 7)
        payload = {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [
                            {
                                "id": "PRRT_2",
                                "isResolved": True,
                                "isOutdated": False,
                                "path": "b.py",
                                "line": 2,
                                "originalLine": 2,
                                "comments": {"nodes": []},
                            },
                            {
                                "id": "PRRT_1",
                                "isResolved": False,
                                "isOutdated": True,
                                "path": "a.py",
                                "line": None,
                                "originalLine": 9,
                                "comments": {
                                    "nodes": [{"databaseId": 5, "author": None, "body": "hi"}]
                                },
                            },
                        ]
                    }
                }
            }
        }
        with mock.patch.object(github, "graphql", return_value=payload) as graph:
            threads = github.threads()
        self.assertEqual(
            [
                {
                    "id": "PRRT_1",
                    "path": "a.py",
                    "line": 9,
                    "outdated": True,
                    "comments": [{"author": "unknown", "body": "hi"}],
                }
            ],
            threads,
        )
        self.assertEqual({"owner": "owner", "name": "ordo", "number": 7}, graph.call_args.kwargs)

    def test_mutations_comment_runs_and_graphql_errors(self) -> None:
        github = GitHub(REPO, 7)
        with mock.patch.object(github, "graphql", return_value={}) as graph:
            github.reply_thread("PRRT_1", "done")
            github.resolve_thread("PRRT_1")
        self.assertEqual({"thread": "PRRT_1", "body": "done"}, graph.call_args_list[0].kwargs)
        self.assertEqual({"thread": "PRRT_1"}, graph.call_args_list[1].kwargs)
        with mock.patch.object(github, "api", return_value={"id": 9}) as api:
            github.comment("/review restart")
        api.assert_called_once_with("issues/7/comments", "POST", body="/review restart")
        runs = {
            "workflow_runs": [
                {"name": "AI review", "event": "pull_request_target", "status": "completed"},
                {"name": "AI review", "event": "issue_comment", "status": "completed"},
                {"name": "git-flow lint", "event": "pull_request_target", "status": "completed"},
            ]
        }
        with mock.patch.object(github, "api", return_value=runs) as api:
            filtered = github.runs(HEADS[0])
        self.assertEqual(
            [{"name": "AI review", "event": "pull_request_target", "status": "completed"}], filtered
        )
        api.assert_called_once_with(f"actions/runs?head_sha={HEADS[0]}&per_page=50")
        failed = subprocess.CompletedProcess(["gh"], 0, '{"errors": [{"message": "nope"}]}', "")
        with mock.patch.object(subprocess, "run", return_value=failed) as runner:
            with self.assertRaises(ValueError):
                github.graphql("query")
        self.assertEqual(["gh", "api", "graphql", "--input", "-"], runner.call_args.args[0])
        ok = subprocess.CompletedProcess(["gh"], 0, '{"data": {"ok": 1}}', "")
        with mock.patch.object(subprocess, "run", return_value=ok):
            self.assertEqual({"ok": 1}, github.graphql("query", x=1))


class AutofixCliTest(unittest.TestCase):
    def test_cli_dispatches_commands_and_reports_errors(self) -> None:
        cli = review_autofix.AutofixCli()
        with mock.patch.object(autofix.Autofix, "resolve", return_value="resolved") as resolve:
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(0, cli.run(["resolve", "PRRT_1", "fixed"]))
            resolve.assert_called_once_with("PRRT_1", "fixed")
        self.assertEqual("resolved\n", out.getvalue())
        with mock.patch.object(autofix.Autofix, "dismiss", side_effect=ValueError("REASON is required")):
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(1, cli.run(["dismiss", "F001", ""]))
        self.assertIn("REASON is required", err.getvalue())
        hook_payload = json.dumps(
            {"cwd": str(Path.cwd()), "session_id": "s1", "tool_input": {"command": "gh pr create"}}
        )
        with mock.patch.object(autofix.Autofix, "hook_tool", return_value="message") as hook:
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(hook_payload)), redirect_stdout(out):
                self.assertEqual(0, cli.run(["hook-tool"]))
            self.assertEqual("gh pr create", hook.call_args.args[0]["tool_input"]["command"])
        self.assertEqual("message\n", out.getvalue())
        with mock.patch.object(autofix.Autofix, "hook_stop", return_value='{"decision": "block"}') as stop:
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(hook_payload)), redirect_stdout(out):
                self.assertEqual(0, cli.run(["hook-stop"]))
            self.assertEqual("s1", stop.call_args.args[0]["session_id"])
        self.assertEqual('{"decision": "block"}\n', out.getvalue())
        with mock.patch.object(autofix.Autofix, "hook_session", return_value=None):
            err = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO("not json")), redirect_stderr(err):
                self.assertEqual(1, cli.run(["hook-session"]))
        self.assertIn("Ordo autofix:", err.getvalue())


class AutofixHookEndToEndTest(unittest.TestCase):
    GH_SHIM = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
log = Path(os.environ["FAKE_GH_LOG"])


def record(item):
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item) + "\\n")


record(args)
if args[:2] == ["pr", "view"]:
    print(json.dumps({"number": 7, "url": "https://github.com/owner/ordo/pull/7"}))
    raise SystemExit(0)
if args[:2] == ["api", "graphql"]:
    payload = json.load(sys.stdin)
    if "reviewThreads" in payload.get("query", ""):
        print(json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": {"nodes": []}}}}}))
    else:
        record(payload)
        print(json.dumps({"data": {"ok": True}}))
    raise SystemExit(0)
path = args[1]
if path.endswith("pulls/7"):
    print(json.dumps({
        "number": 7,
        "state": "open",
        "draft": False,
        "headRefName": "feature/test",
        "head": {"sha": os.environ["FAKE_GH_HEAD"]},
    }))
elif "issues/7/comments?per_page=100" in path:
    body = Path(os.environ["FAKE_GH_SUMMARY"]).read_text(encoding="utf-8")
    print(json.dumps([[{"id": 55, "user": {"login": "github-actions[bot]", "type": "Bot"}, "body": body}]]))
elif "actions/runs" in path:
    print(json.dumps({"workflow_runs": []}))
elif path.endswith("issues/7/comments") and "POST" in args:
    body = json.load(sys.stdin)
    record({"comment": body})
    print(json.dumps({"id": 99, "body": body.get("body", "")}))
else:
    raise SystemExit("unexpected gh call: " + " ".join(args))
"""

    def test_hook_scripts_make_targets_and_fake_github(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", "-b", "feature/test"], cwd=root, check=True)
            shutil.copy2(ROOT / "Makefile", root / "Makefile")
            shutil.copytree(
                ROOT / ".github" / "review",
                root / ".github" / "review",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            for name in ("review_autofix.py", "branch_lifecycle.py"):
                shutil.copy2(ROOT / ".github" / name, root / ".github" / name)
            shutil.copytree(
                ROOT / ".claude" / "hooks",
                root / ".claude" / "hooks",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            fakebin = root / "fakebin"
            fakebin.mkdir()
            gh = fakebin / "gh"
            gh.write_text(self.GH_SHIM, encoding="utf-8")
            gh.chmod(0o755)
            summary = root / "summary.txt"
            summary.write_text(
                ReviewFactory().summary([HEADS[0]], [(BLOCKER, "open")]), encoding="utf-8"
            )
            log = root / "gh.log"
            env = dict(os.environ)
            env.update(
                {
                    "PATH": f"{fakebin}:{os.environ['PATH']}",
                    "CLAUDE_PROJECT_DIR": str(root),
                    "FAKE_GH_LOG": str(log),
                    "FAKE_GH_SUMMARY": str(summary),
                    "FAKE_GH_HEAD": HEADS[0],
                    "ORDO_AUTOFIX_POLL_SECONDS": "1",
                    "ORDO_AUTOFIX_WAIT_SECONDS": "5",
                }
            )
            hook = {
                "session_id": "s1",
                "cwd": str(root),
                "tool_input": {"command": "gh pr create --fill --base develop"},
            }
            result = subprocess.run(
                ["bash", str(root / ".claude" / "hooks" / "review-autofix-tool.sh")],
                cwd=root,
                env=env,
                input=json.dumps(hook),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(2, result.returncode, result.stderr)
            self.assertIn("F001", result.stderr)
            self.assertIn(HEADS[0][:10], result.stderr)
            state = json.loads((root / ".git" / "ordo-autofix.json").read_text(encoding="utf-8"))
            self.assertEqual((7, "s1", REPO), (state["number"], state["session"], state["repo"]))

            session = subprocess.run(
                ["bash", str(root / ".claude" / "hooks" / "review-autofix-session.sh")],
                cwd=root,
                env=env,
                input=json.dumps({"session_id": "s1", "cwd": str(root)}),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(0, session.returncode)
            context = json.loads(session.stdout)
            self.assertIn("watching PR #7", context["hookSpecificOutput"]["additionalContext"])

            restarted = subprocess.run(
                ["bash", str(root / ".claude" / "hooks" / "review-autofix-watch.sh")],
                cwd=root,
                env=env,
                input=json.dumps({"session_id": "s2", "cwd": str(root)}),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(2, restarted.returncode, restarted.stderr)
            self.assertIn("F001", restarted.stderr)

            stopped = subprocess.run(
                ["bash", str(root / ".claude" / "hooks" / "review-autofix-stop.sh")],
                cwd=root,
                env=env,
                input=json.dumps({"session_id": "s2", "cwd": str(root), "stop_hook_active": False}),
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(0, stopped.returncode)
            decision = json.loads(stopped.stdout)
            self.assertEqual("block", decision["decision"])
            self.assertIn("F001", decision["reason"])

            reply = "Fixed in abc123; $(id) `x`"
            resolved = subprocess.run(
                ["make", "-s", "review-resolve"],
                cwd=root,
                env={**env, "THREAD": "PRRT_1", "REPLY": reply},
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(0, resolved.returncode, resolved.stderr)
            reason = "not reproducible; $(touch PWNED) #77"
            dismissed = subprocess.run(
                ["make", "-s", "review-dismiss"],
                cwd=root,
                env={**env, "FINDING": "F001", "REASON": reason},
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(0, dismissed.returncode, dismissed.stderr)
            self.assertFalse((root / "PWNED").exists())

            records = [
                json.loads(line)
                for line in log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            mutations = [item for item in records if isinstance(item, dict) and "query" in item]
            self.assertTrue(
                any(item["variables"].get("body") == reply for item in mutations), mutations
            )
            self.assertTrue(
                any(
                    "resolveReviewThread" in item["query"]
                    and item["variables"]["thread"] == "PRRT_1"
                    for item in mutations
                ),
                mutations,
            )
            comments = [
                item["comment"]["body"] for item in records if isinstance(item, dict) and "comment" in item
            ]
            self.assertEqual([f"/review dismiss F001: {reason}"], comments)


if __name__ == "__main__":
    unittest.main()
