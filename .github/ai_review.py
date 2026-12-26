"""One GitHub Actions event, split only where the two external reviewers run."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

from review.github import CLEAN, PAUSE, GitHub, Patch
from review.model import KEY, Report, Review

DISMISS = re.compile(r"/review dismiss (F[0-9]{3,})(?::\s*(.+))?")
MAX_REASON = 500


@dataclass
class Workflow:
    github: GitHub
    directory: Path

    def prepare(self, event: dict) -> bool:
        sender = event["sender"]
        if sender["type"] != "User":
            return False
        message = event.get("comment")
        if message:
            if event["action"] != "created" or "pull_request" not in event["issue"]:
                return False
            command = message["body"].strip()
            dismiss = DISMISS.fullmatch(command)
            if command != "/review restart" and dismiss is None:
                return False
        elif event["action"] not in ("opened", "ready_for_review", "reopened", "synchronize"):
            return False

        pr = self.github.pull()
        head = pr["head"]["sha"]
        if not self.github.eligible(pr) or (not message and event["pull_request"]["head"]["sha"] != head):
            return False
        if message:
            author_restart = command == "/review restart" and sender["id"] == pr["user"]["id"]
            if not author_restart and not self.github.maintainer(sender["login"]):
                return False

        try:
            comment = self.github.summary()
            review = Review.load(comment["body"]) if comment else Review()
        except Exception:
            self.github.label(pr, CLEAN, False)
            raise

        if message:
            if review.last_command == message["id"]:
                self.labels(pr, review)
                return False
            if (
                not comment
                or message["id"] < review.last_command
                or message["created_at"] < comment["updated_at"]
            ):
                return False
            review.last_command = message["id"]
            if dismiss:
                entry = review.findings.get(dismiss.group(1))
                if entry and entry["status"] in ("open", "regressed"):
                    proof = f"Dismissed by {sender['login']}"
                    reason = (dismiss.group(2) or "").strip()
                    if reason:
                        proof += f": {reason[:MAX_REASON]}"
                    entry.update(status="dismissed", proof=proof)
                    self.commit(pr, comment, review)
                return False
            if review.verdict != "paused":
                return False
            review.cycle += 1
            review.heads.clear()
        elif review.verdict == "paused" or head in review.heads:
            self.labels(pr, review)
            return False

        self.github.label(pr, CLEAN, False)
        patch = Patch.read(pr["base"]["sha"], head, review.heads)
        receipt = secrets.token_hex(8)
        self.directory.mkdir()
        self.write(
            "plan",
            {
                "head": head,
                "base": pr["base"]["sha"],
                "receipt": receipt,
                "command": review.last_command,
                "cycle": review.cycle,
                "comment": self.revision(comment),
                "start": patch.start,
                "scope": patch.scope,
                "changed": patch.changed_lines(),
            },
        )
        self.write(
            "context",
            {
                **self.github.context(pr),
                "from": patch.start,
                "to": head,
                "scope": patch.scope,
                "history": review.history(),
            },
        )
        (self.directory / "patch.txt").write_text(f"{patch.text}\nEnd of patch. Receipt: {receipt}\n")
        return True

    def write(self, name: str, content: dict) -> None:
        (self.directory / f"{name}.json").write_text(json.dumps(content, indent=2, ensure_ascii=False))

    def read(self, name: str) -> dict:
        return json.loads((self.directory / f"{name}.json").read_text())

    @staticmethod
    def revision(comment: dict | None) -> list | None:
        if not comment:
            return None
        # GitHub timestamps only have second resolution.
        return [comment["id"], hashlib.sha256(comment["body"].encode()).hexdigest()]

    def quick(self) -> Report:
        result = Report(**self.read("quick"))
        result.validate(self.read("plan")["receipt"])
        return result

    def gate(self) -> bool:
        quick = self.quick()
        if quick.verdict == "blocked":
            return False
        # Share only identity keys for matching, not the quick review's conclusions.
        self.write("keys", {"suggestions": [{k: f[k] for k in KEY} for f in quick.findings]})
        return True

    def finish(self, deep: str) -> None:
        plan = self.read("plan")
        reports = [self.quick()]
        if reports[0].verdict == "clear":
            report = Report(**json.loads(deep))
            report.validate(plan["receipt"])
            reports.append(report)

        comment = self.github.summary()
        if self.revision(comment) != plan["comment"]:
            return
        review = Review.load(comment["body"]) if comment else Review()
        if review.cycle != plan["cycle"]:
            review.heads.clear()
            review.cycle = plan["cycle"]
        review.last_command = plan["command"]
        review.start, review.scope = plan["start"], plan["scope"]
        review.heads.append(plan["head"])
        review.apply(reports, plan["changed"])
        pr = self.github.pull()
        if (
            not self.github.eligible(pr)
            or pr["head"]["sha"] != plan["head"]
            or pr["base"]["sha"] != plan["base"]
        ):
            return
        self.github.describe(pr, reports[0].description)
        self.commit(pr, comment, review)

    def commit(self, pr: dict, comment: dict | None, review: Review) -> None:
        latest = self.github.pull()
        if (
            not self.github.eligible(latest)
            or latest["head"]["sha"] != pr["head"]["sha"]
            or latest["base"]["sha"] != pr["base"]["sha"]
        ):
            return
        # The single comment is the commit point. Labels can be reconciled on
        # redelivery, including when a write succeeded but its response was lost.
        self.github.publish(comment, review)
        self.labels(self.github.pull(), review)

    def labels(self, pr: dict, review: Review) -> None:
        self.github.label(pr, PAUSE, review.verdict == "paused")
        clean = (
            review.verdict == "clean" and pr["head"]["sha"] == review.heads[-1] and self.github.eligible(pr)
        )
        self.github.label(pr, CLEAN, clean)


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    number = (event.get("pull_request") or event["issue"])["number"]
    workflow = Workflow(GitHub(os.environ["GITHUB_REPOSITORY"], number), Path("ordo-input"))
    phase = sys.argv[1]
    if phase == "publish":
        workflow.finish(os.environ.get("DEEP_RESULT", ""))
        return
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        if phase == "prepare" and workflow.prepare(event):
            print("review=true", file=output)
            workflow.write("schema", Report.schema())
        elif phase == "gate" and workflow.gate():
            print("deep=true", file=output)
            print("schema=" + json.dumps(Report.schema()), file=output)


if __name__ == "__main__":
    main()
