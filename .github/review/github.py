"""Read trusted Git objects and publish the PR's single review summary."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from urllib.parse import quote

from branch_lifecycle import DEFAULT_CONFIG, LifecycleRules, RefFinder
from review.model import SHA, Review

CLEAN = "pr-agent:clean"
PAUSE = "review:rethink"
DESCRIPTION = "<!-- ordo-ai-description -->"
AI_REVIEW_WORKFLOW = "AI review"
THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100) {
        nodes {
          id
          isResolved
          isOutdated
          path
          line
          originalLine
          comments(first: 50) {
            nodes { databaseId author { login } body }
          }
        }
      }
    }
  }
}
"""
REPLY_MUTATION = """
mutation($thread: ID!, $body: String!) {
  addPullRequestReviewThreadReply(
    input: {pullRequestReviewThreadId: $thread, body: $body}
  ) { comment { id } }
}
"""
RESOLVE_MUTATION = """
mutation($thread: ID!) {
  resolveReviewThread(input: {threadId: $thread}) { thread { id isResolved } }
}
"""


@dataclass
class Patch:
    start: str
    scope: str
    text: str
    paths: list[str]

    @classmethod
    def read(cls, base: str, head: str, heads: list[str]) -> Patch:
        if not SHA.fullmatch(base) or not SHA.fullmatch(head):
            raise ValueError("Invalid comparison SHA")
        scope = "full"
        start = subprocess.check_output(["git", "merge-base", base, head], text=True).strip()
        if len(heads) >= 2:
            if (
                subprocess.run(
                    ["git", "merge-base", "--is-ancestor", heads[-1], head], check=False
                ).returncode
                == 0
            ):
                start, scope = heads[-1], "incremental"
            else:
                scope = "full (history changed)"

        # Use NUL-separated paths rather than parsing Git's quoted filename headers.
        args = ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", start, head]
        paths = subprocess.check_output([*args, "--name-only", "-z", "--"]).decode().split("\0")[:-1]
        patch = subprocess.check_output([*args, "-U6", "--"]).decode(errors="replace")
        return cls(start, scope, patch, paths)

    def changed_lines(self) -> dict[str, list]:
        changed = {p: [] for p in self.paths}
        files = iter(self.paths)
        hunk = False
        for line in self.text.split("\n"):
            if line.startswith("diff --git "):
                path = next(files)
                hunk = False
            elif match := re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line):
                old, new = map(int, match.groups())
                hunk = True
            elif hunk:
                if line.startswith(("+", "-")):
                    number = new if line.startswith("+") else old
                    ranges = changed[path]
                    if ranges and ranges[-1][1] + 1 == number:
                        ranges[-1][1] = number
                    else:
                        ranges.append([number, number])
                old += line.startswith((" ", "-"))
                new += line.startswith((" ", "+"))
        return changed


@dataclass
class GitHub:
    repo: str
    number: int

    def api(self, path: str, method: str = "GET", *, pages: bool = False, **data):
        args = ["gh", "api", f"repos/{self.repo}/{path}", "--method", method]
        if pages:
            args.extend(["--paginate", "--slurp"])
        if data:
            args.extend(["--input", "-"])
        result = subprocess.run(
            args,
            input=json.dumps(data) if data else None,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            timeout=90,
        )
        return json.loads(result.stdout) if result.stdout else None

    def pull(self) -> dict:
        return self.api(f"pulls/{self.number}")

    def eligible(self, pr: dict) -> bool:
        return (
            pr["state"] == "open"
            and not pr["draft"]
            and (pr["head"]["repo"] or {}).get("full_name") == self.repo
        )

    def maintainer(self, login: str) -> bool:
        user = self.api(f"collaborators/{quote(login, safe='')}/permission")
        return user["permission"] in ("admin", "maintain", "write")

    def summary(self) -> dict | None:
        pages = self.api(f"issues/{self.number}/comments?per_page=100", pages=True)
        matches = [
            c
            for page in pages
            for c in page
            if c["user"]["login"] == "github-actions[bot]"
            and c["user"]["type"] == "Bot"
            and c["body"].startswith("<!-- ordo-ai-review")
        ]
        if len(matches) > 1:
            raise ValueError("Multiple AI review summaries")
        return matches[0] if matches else None

    def context(self, pr: dict) -> dict:
        body = pr["body"] or ""
        refs = RefFinder(LifecycleRules.from_file(DEFAULT_CONFIG)).from_body(body)
        issues = {}
        for ref in refs:
            if not ref.repo or ref.repo.lower() == self.repo.lower():
                issue = self.api(f"issues/{ref.number}")
                issues[ref.number] = {"title": issue["title"], "body": issue["body"]}
        return {"title": pr["title"], "description": body, "issues": issues}

    def label(self, pr: dict, name: str, wanted: bool) -> None:
        if any(label["name"] == name for label in pr["labels"]) == wanted:
            return
        path = f"issues/{self.number}/labels"
        if wanted:
            pages = self.api("labels?per_page=100", pages=True)
            if not any(label["name"] == name for page in pages for label in page):
                self.api("labels", "POST", name=name, color="0e8a16" if name == CLEAN else "d93f0b")
            result = self.api(path, "POST", labels=[name])
            if not any(label["name"] == name for label in result):
                raise ValueError(f"Missing label {name}")
        else:
            self.api(f"{path}/{quote(name, safe='')}", "DELETE")

    def describe(self, pr: dict, text: str) -> None:
        body = pr["body"] or ""
        block = f"{DESCRIPTION}\n**PR-Agent** · {Review.plain(text)}\n{DESCRIPTION}"
        if DESCRIPTION in body:
            before, previous, after = body.split(DESCRIPTION)
            previous = previous.replace("\r\n", "\n")
            if not previous.startswith("\n**PR-Agent** · ") or previous.strip().count("\n"):
                raise ValueError("Unexpected PR description block")
            updated = before + block + after
        else:
            updated = body + "\n\n" + block
        if updated != body:
            self.api(f"pulls/{self.number}", "PATCH", body=updated)

    def publish(self, comment: dict | None, review: Review) -> None:
        body = review.render()
        if len(body) > 65536:
            raise ValueError("AI review exceeds the GitHub comment limit")
        if comment:
            self.api(f"issues/comments/{comment['id']}", "PATCH", body=body)
        else:
            self.api(f"issues/{self.number}/comments", "POST", body=body)

    @classmethod
    def current(cls) -> GitHub | None:
        result = subprocess.run(
            ["gh", "pr", "view", "--json", "number,url"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout)
        match = re.match(r"https?://github\.com/([^/]+/[^/]+)/pull/(\d+)", data.get("url", ""))
        if not match:
            return None
        return cls(match.group(1), int(match.group(2)))

    def graphql(self, query: str, **variables):
        result = subprocess.run(
            ["gh", "api", "graphql", "--input", "-"],
            input=json.dumps({"query": query, "variables": variables}),
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            timeout=90,
        )
        payload = json.loads(result.stdout)
        if payload.get("errors"):
            messages = [str(error.get("message", error)) for error in payload["errors"]]
            raise ValueError("; ".join(messages))
        return payload["data"]

    def threads(self) -> list[dict]:
        owner, name = self.repo.split("/", 1)
        data = self.graphql(THREADS_QUERY, owner=owner, name=name, number=self.number)
        nodes = data["repository"]["pullRequest"]["reviewThreads"]["nodes"]
        threads = []
        for node in nodes:
            if node["isResolved"]:
                continue
            line = node["line"] if node.get("line") is not None else node.get("originalLine")
            threads.append(
                {
                    "id": node["id"],
                    "path": node["path"],
                    "line": line,
                    "outdated": bool(node.get("isOutdated")),
                    "comments": [
                        {
                            "author": (comment.get("author") or {}).get("login") or "unknown",
                            "body": comment.get("body") or "",
                        }
                        for comment in node["comments"]["nodes"]
                    ],
                }
            )
        return sorted(threads, key=lambda thread: thread["id"])

    def reply_thread(self, thread: str, body: str) -> None:
        self.graphql(REPLY_MUTATION, thread=thread, body=body)

    def resolve_thread(self, thread: str) -> None:
        self.graphql(RESOLVE_MUTATION, thread=thread)

    def comment(self, body: str) -> dict:
        return self.api(f"issues/{self.number}/comments", "POST", body=body)

    def runs(self, head: str) -> list[dict]:
        data = self.api(f"actions/runs?head_sha={head}&per_page=50")
        return [
            run
            for run in data.get("workflow_runs", [])
            if run.get("name") == AI_REVIEW_WORKFLOW
            and run.get("event") == "pull_request_target"
        ]
