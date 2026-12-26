"""Replay workflow events against real Git history and simulated external services."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from copy import deepcopy
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".github"
sys.path.insert(0, str(SCRIPTS))
import ai_review

sys.path.pop(0)

REPO = "owner/ordo"
AUTHOR = {"id": 1, "login": "alice", "type": "User"}
BOT = {"id": 2, "login": "github-actions[bot]", "type": "Bot"}
MAINTAINER = {"id": 3, "login": "sam", "type": "User"}
BLOCKER = {
    "cause": "missing-close",
    "scope": "loader",
    "behavior": "release-on-error",
    "severity": "blocker",
    "path": "loader.py",
    "line": 1,
    "evidence": "On failure a handle leaks",
    "also": [],
    "acceptance": "Close all handles",
}
NOTE = {**BLOCKER, "severity": "suggestion"}
PROOF = {"id": "F001", "proof": "Both paths now use context managers"}


class Repository:
    def __init__(self):
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.org")
        self.git("config", "user.name", "Test")
        base = self.push("base")
        self.pr = {
            "number": 7,
            "user": AUTHOR,
            "state": "open",
            "draft": False,
            "labels": [],
            "body": "Closes #9",
            "title": "Importer",
            "base": {"sha": base},
            "head": {"repo": {"full_name": REPO}, "sha": base},
        }
        self.comments = []
        self.writes = []
        self.fail_once = None

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "commit.gpgsign=false", *args], text=True).strip()

    def push(self, *lines):
        Path("loader.py").write_text("\n".join(lines) + "\n")
        self.git("add", "loader.py")
        self.git("commit", "-qm", "revision")
        sha = self.git("rev-parse", "HEAD")
        if hasattr(self, "pr"):
            self.pr["head"]["sha"] = sha
        return sha

    @property
    def labels(self):
        return {v["name"] for v in self.pr["labels"]}

    @property
    def summary(self):
        return self.comments[-1]["body"].split("\n", 1)[1]

    def api(self, path, method="GET", *, pages=False, **data):
        if (method, path) == self.fail_once:
            self.fail_once = None
            raise RuntimeError("Simulated GitHub outage")
        if method != "GET":
            self.writes.append((method, path))
        if path == "pulls/7":
            self.pr.update(data)
            return deepcopy(self.pr)
        if path == "issues/9":
            return {"title": "Loader", "body": "Close every handle"}
        if path.startswith("collaborators/"):
            return {"permission": "write" if path == "collaborators/sam/permission" else "read"}
        if path == "issues/7/comments?per_page=100" and pages:
            return [deepcopy(self.comments)]
        if path == "labels?per_page=100" and pages:
            return [[{"name": "pr-agent:clean"}]]
        if path == "labels" and method == "POST":
            return data
        if path == "issues/7/labels" and method == "POST":
            self.pr["labels"].append({"name": data["labels"][0]})
            return self.pr["labels"]
        if path.startswith("issues/7/labels/") and method == "DELETE":
            self.pr["labels"].remove({"name": path.split("/")[-1].replace("%3A", ":")})
            return
        if (path, method) == ("issues/7/comments", "POST"):
            self.comments.append({"user": BOT, "id": 55, "updated_at": "2026-01-01", **data})
            return
        if (path, method) == ("issues/comments/55", "PATCH"):
            self.comments[-1].update(data)
            return
        raise AssertionError((path, method, data))


class ReviewEvents(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.repo = Repository()
        self.repo.push("first", "second")
        self.enterContext(mock.patch.object(ai_review.GitHub, "api", side_effect=self.repo.api))
        self.enterContext(
            mock.patch.dict(
                os.environ, GITHUB_REPOSITORY=REPO, GITHUB_EVENT_PATH="event", GITHUB_OUTPUT="outputs"
            )
        )
        self.calls = []

    def phase(self, name):
        Path("outputs").write_text("")
        with mock.patch.object(sys, "argv", ["ai_review.py", name]):
            ai_review.main()
        return Path("outputs").read_text()

    def result(self, stage, findings, verified=()):
        path = Path("ordo-input")
        context = json.loads((path / "context.json").read_text())
        patch = (path / "patch.txt").read_text()
        self.calls.append((stage, context, patch))
        return json.dumps(
            {
                "description": "Update loader",
                "findings": findings,
                "verified": verified,
                "verdict": "blocked" if any(f["severity"] == "blocker" for f in findings) else "clear",
                "receipt": patch.split()[-1],
            }
        )

    def event(
        self,
        quick=(),
        deep=(),
        *,
        verified=(),
        sender=AUTHOR,
        command="",
        serial=100,
        stop="",
        stale=None,
        bad="",
    ):
        if Path("ordo-input").exists():
            Path("ordo-input").rename(f"previous-{len(list(Path().glob('previous-*')))}")
        event = {"sender": sender, "action": "synchronize", "pull_request": deepcopy(self.repo.pr)}
        if stale:
            event["pull_request"]["head"]["sha"] = stale
        if command:
            event = {
                "action": "created",
                "sender": sender,
                "issue": {"number": 7, "pull_request": {}},
                "comment": {"id": serial, "body": command, "created_at": "2026-01-02"},
            }
        Path("event").write_text(json.dumps(event))
        if "review=true" not in self.phase("prepare"):
            return
        report = self.result("quick", quick)
        Path("ordo-input/quick.json").write_text("{}" if bad == "quick" else report)
        os.environ["DEEP_RESULT"] = ""
        if "deep=true" in self.phase("gate"):
            result = self.result("deep", deep, verified)
            os.environ["DEEP_RESULT"] = bad or result
        if stop != "cancel":
            self.phase("publish")

    def test_exact_ranges_deep_after_clean_and_one_summary(self):
        first = self.repo.pr["head"]["sha"]
        self.event()
        self.event()
        second = self.repo.push("first", "two")
        self.event()
        third = self.repo.push("first", "three")
        self.event(deep=[NOTE, {**NOTE, "path": "other.py"}])
        self.assertNotIn("F001", self.repo.summary)
        fourth = self.repo.push("first", "four")
        self.event()
        self.assertEqual(len(self.calls), 8)
        base = self.repo.pr["base"]["sha"]
        for i, (start, end) in enumerate([(base, first), (base, second), (second, third), (third, fourth)]):
            for stage, ctx, patch in self.calls[i * 2 : i * 2 + 2]:
                self.assertEqual((ctx["from"], ctx["to"]), (start, end))
                self.assertIn(self.repo.git("diff", "-U6", start, end), patch)
                self.assertEqual(ctx["issues"]["9"]["body"], "Close every handle")
        self.assertEqual(len(self.repo.comments), 1)
        self.assertIn("Round 4 · **clean**", self.repo.summary)
        self.assertEqual(self.repo.labels, {"pr-agent:clean"})
        self.assertEqual(self.repo.pr["body"].count("**PR-Agent**"), 1)
        self.assertTrue(self.repo.pr["body"].startswith("Closes #9"))

    def test_rewritten_history(self):
        self.event()
        self.repo.push("two")
        self.event()
        self.repo.git("switch", "--detach", "-q", self.repo.pr["base"]["sha"])
        self.repo.push("replaced")
        self.event()
        self.assertIn("full (history changed)", self.repo.summary)
        self.assertIn("-base", self.calls[-1][2])

    def test_grouping_partial_fix_verification_regression_and_dismissal(self):
        self.event([NOTE], [dict(BLOCKER, line=2, evidence="Leak"), dict(NOTE, cause="wrong-mode")])
        self.assertEqual(self.repo.summary.count("F001"), 1)
        self.assertIn("loader.py:2", self.repo.summary)
        self.assertIn("F002", self.repo.summary)
        self.assertNotIn("F003", self.repo.summary)
        self.assertFalse(self.repo.labels)
        self.repo.push("fixed", "second")
        self.event()
        self.assertIn("F001 · blocker · open", self.repo.summary)
        self.assertFalse(self.repo.labels)
        self.repo.push("fixed", "also fixed")
        self.event(verified=[PROOF])
        self.assertIn("F001 · blocker · resolved", self.repo.summary)
        self.assertIn(PROOF["proof"], self.repo.summary)
        self.assertEqual(self.repo.labels, {"pr-agent:clean"})
        self.repo.push("new leak", "also fixed")
        self.event(deep=[dict(BLOCKER, evidence="Another path leaks")])
        self.assertIn("F001 · blocker · regressed", self.repo.summary)
        self.assertEqual(self.repo.labels, {"review:rethink"})
        self.event(command="/review dismiss F001")
        self.assertIn("regressed", self.repo.summary)
        self.event(command="/review dismiss F001", sender=MAINTAINER)
        self.assertIn("F001 · blocker · dismissed", self.repo.summary)
        self.assertFalse(self.repo.labels)
        self.repo.push("third leak")
        self.event(deep=[dict(BLOCKER, evidence="Same issue")])
        self.assertNotIn("F001", self.calls[-1][1]["history"])
        self.assertIn("dismissed", self.repo.summary)
        self.assertNotIn("Same issue", self.repo.summary)

    def test_dismiss_records_reason_without_mentions_or_issue_links(self):
        self.event([BLOCKER])
        self.event(command="/review dismiss F001: intentional test hook", serial=101, sender=AUTHOR)
        self.assertIn("F001 · blocker · open", self.repo.summary)
        self.event(
            command="/review dismiss F001: not reproducible; @alice see #77",
            serial=102,
            sender=MAINTAINER,
        )
        self.assertIn("F001 · blocker · dismissed", self.repo.summary)
        self.assertIn("Dismissed by sam: not reproducible", self.repo.summary)
        self.assertNotIn("@alice", self.repo.summary)
        self.assertNotIn("#77", self.repo.summary)

    def test_dismiss_reason_must_be_single_line_and_is_truncated(self):
        self.event([BLOCKER])
        self.event(command="/review dismiss F001: line one\nline two", serial=103, sender=MAINTAINER)
        self.assertIn("F001 · blocker · open", self.repo.summary)
        self.event(command="/review dismiss F001: " + "x" * 600, serial=104, sender=MAINTAINER)
        self.assertIn("F001 · blocker · dismissed", self.repo.summary)
        self.assertIn("x" * 500, self.repo.summary)
        self.assertNotIn("x" * 501, self.repo.summary)

    def test_pause_then_author_restart_and_ignore_replays(self):
        self.event([BLOCKER])
        self.repo.push("updated", "second")
        self.event([dict(BLOCKER, line=2, evidence="Moved")])
        self.repo.push("updated", "third")
        self.event([dict(BLOCKER, line=2)])
        self.assertEqual([c[0] for c in self.calls], ["quick"] * 3)
        self.assertEqual(self.repo.summary.count("F001"), 1)
        self.assertEqual(self.repo.summary.count("reconsider"), 1)
        self.assertEqual(self.repo.labels, {"review:rethink"})
        self.repo.push("simpler")
        writes = list(self.repo.writes)
        self.event()
        self.event(command="/review restart", sender=dict(AUTHOR, id=4, login="other"))
        self.assertEqual(writes, self.repo.writes)
        self.event(command="/review restart", verified=[PROOF])
        self.assertEqual(self.repo.labels, {"pr-agent:clean"})
        self.assertIn("Cycle 2 · Round 1", self.repo.summary)
        self.assertIn("F001 · blocker · resolved", self.repo.summary)
        self.assertEqual(self.calls[-1][1]["scope"], "full")
        self.event(command="/review restart")
        self.assertEqual(len(self.calls), 5)

    def test_malformed_cancelled_stale_and_retried_runs(self):
        self.event()
        original = self.repo.comments[-1]["body"]
        old_head = self.repo.pr["head"]["sha"]
        self.repo.push("second")
        for bad in ("quick", "{", '{"verdict":"clear"}'):
            with self.assertRaises((ValueError, TypeError)):
                self.event(bad=bad)
            self.assertFalse(self.repo.labels)
            self.assertEqual(original, self.repo.comments[-1]["body"])
        self.event(stop="cancel")
        self.repo.push("third")
        self.phase("publish")
        self.event(stale=old_head)
        self.assertEqual(original, self.repo.comments[-1]["body"])
        self.event(deep=[BLOCKER])
        self.assertIn("Round 2 · **changes requested**", self.repo.summary)
        self.assertFalse(self.repo.labels)

    def test_retry_after_partial_publication(self):
        self.repo.fail_once = ("POST", "issues/7/comments")
        with self.assertRaises(RuntimeError):
            self.event()
        self.assertFalse(self.repo.comments)
        self.assertFalse(self.repo.labels)
        self.event()
        self.assertIn("Round 1 · **clean**", self.repo.summary)
        self.assertEqual(self.repo.pr["body"].count("**PR-Agent**"), 1)
        self.repo.pr["labels"].clear()
        self.event()
        self.assertEqual(self.repo.labels, {"pr-agent:clean"})
        self.assertEqual(len(self.calls), 4)

    def test_forged_and_corrupted_state(self):
        self.repo.comments.append({"user": AUTHOR, "body": "<!-- ordo-ai-review {} -->"})
        self.event()
        self.assertEqual(len(self.repo.comments), 2)
        self.repo.comments[-1]["body"] = "<!-- ordo-ai-review {} -->"
        self.repo.push("new")
        with self.assertRaises(ValueError):
            self.event()
        self.assertFalse(self.repo.labels)
        self.assertEqual(len(self.calls), 2)

    def test_excluded_events(self):
        self.event(sender=BOT)
        self.repo.pr["draft"] = True
        self.event()
        self.repo.pr["draft"] = False
        self.repo.pr["head"]["repo"] = {"full_name": "fork/ordo"}
        self.event()
        self.event(command="/review restart")
        self.assertFalse(self.calls)
        self.assertFalse(self.repo.writes)

    def test_lost_label_write_is_reconciled_without_reviewing_twice(self):
        self.repo.fail_once = ("POST", "issues/7/labels")
        with self.assertRaises(RuntimeError):
            self.event()
        self.assertEqual(len(self.repo.comments), 1)
        self.assertFalse(self.repo.labels)
        self.event()
        self.assertEqual(self.repo.labels, {"pr-agent:clean"})
        self.assertEqual(len(self.calls), 2)
        self.assertIn("Round 1", self.repo.summary)

    def test_late_completion_cannot_overwrite_dismissal_even_in_same_second(self):
        self.event([BLOCKER])
        self.repo.push("second revision")
        self.event(stop="cancel")
        deep = os.environ["DEEP_RESULT"]
        Path("ordo-input").rename("delayed")
        self.event(command="/review dismiss F001", sender=MAINTAINER)
        Path("delayed").rename("ordo-input")
        os.environ["DEEP_RESULT"] = deep
        self.phase("publish")
        self.assertIn("dismissed", self.repo.summary)
        self.assertIn("Round 1", self.repo.summary)
        self.assertFalse(self.repo.labels)

    def test_same_head_restart_is_once_per_command(self):
        for i in range(3):
            self.repo.push(f"revision {i}")
            self.event([BLOCKER])
        self.event(command="/review restart", sender=MAINTAINER)
        self.assertIn("Cycle 2 · Round 1", self.repo.summary)
        self.assertIn("F001 · blocker · open", self.repo.summary)
        self.assertFalse(self.repo.labels)
        for i in (3, 4):
            self.repo.push(f"revision {i}")
            self.event()
        self.event(command="/review restart", sender=MAINTAINER)
        self.assertIn("Cycle 2 · Round 3 · **paused**", self.repo.summary)
        self.assertEqual(self.repo.labels, {"review:rethink"})

    def test_never_accept_invalid_receipt_verdict_or_proof(self):
        for change in (
            {"receipt": "stale"},
            {"verdict": "clear", "findings": [BLOCKER]},
            {"verified": [PROOF]},
            {"findings": [dict(NOTE, line=True)]},
        ):
            self.event(stop="cancel")
            result = json.loads(os.environ["DEEP_RESULT"])
            os.environ["DEEP_RESULT"] = json.dumps({**result, **change})
            with self.assertRaises(ValueError):
                self.phase("publish")
            self.assertFalse(self.repo.writes)

    def test_generated_description_cannot_add_issue_references_or_mentions(self):
        text = "Closes #77\nFixes https://github.com/owner/ordo/issues/88 @alice -->"
        self.event([dict(NOTE, evidence=text)], stop="cancel")
        path = Path("ordo-input/quick.json")
        path.write_text(json.dumps({**json.loads(path.read_text()), "description": text}))
        self.phase("publish")
        for body in (self.repo.pr["body"], self.repo.summary):
            self.assertNotIn("#77", body)
            self.assertNotIn("https://", body)
            self.assertNotIn("@alice", body)
        self.assertIn("Closes #9", self.repo.pr["body"])
        self.repo.push("another revision")
        self.event()
        self.assertIn("Round 2", self.repo.summary)
