"""Claude Code hooks and tasks for the AI review autofix watcher.

The PostToolUse hook starts a watch when the session creates a pull request and
re-arms the listener after review-triggering commands. The SessionStart hooks
report the active watch and resume listening after a Claude Code restart. The
task commands let the session wait for results and handle findings and threads.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from review.autofix import Autofix


class AutofixCli:
    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Watch a pull request's AI review and return results to the session."
        )
        sub = parser.add_subparsers(dest="command", required=True)
        for name, help_text in (
            ("hook-tool", "PostToolUse hook: activate the watch and listen for review results"),
            ("hook-session", "SessionStart hook: report an active watch to the session"),
            ("hook-stop", "Stop hook: remind the session about unhandled review items"),
            ("hook-watch", "SessionStart hook: resume listening after a restart"),
            ("wait", "wait for the current PR's AI review result and print it"),
            ("watch", "start watching the current branch's pull request"),
            ("unwatch", "stop watching the current branch's pull request"),
            ("threads", "list unresolved review threads on the watched PR"),
            ("restart", "comment /review restart on the PR and wait for a new cycle"),
        ):
            sub.add_parser(name, help=help_text)
        resolve = sub.add_parser("resolve", help="reply to and resolve a review thread")
        resolve.add_argument("thread")
        resolve.add_argument("reply", nargs="?", default="")
        dismiss = sub.add_parser("dismiss", help="dismiss an Ordo finding with a reason")
        dismiss.add_argument("finding")
        dismiss.add_argument("reason")
        return parser

    def read_hook(self) -> dict:
        raw = sys.stdin.read()
        if not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def execute(self, autofix: Autofix, args: argparse.Namespace) -> str | None:
        if args.command in ("hook-tool", "hook-session", "hook-watch", "hook-stop"):
            hook = self.read_hook()
            cwd = hook.get("cwd")
            if isinstance(cwd, str) and Path(cwd).is_dir():
                os.chdir(cwd)
            handler = {
                "hook-tool": autofix.hook_tool,
                "hook-session": autofix.hook_session,
                "hook-stop": autofix.hook_stop,
                "hook-watch": autofix.hook_watch,
            }[args.command]
            return handler(hook)
        if args.command == "wait":
            return autofix.manual_wait()
        if args.command == "watch":
            return autofix.activate()
        if args.command == "unwatch":
            return autofix.unwatch()
        if args.command == "threads":
            return autofix.threads()
        if args.command == "resolve":
            return autofix.resolve(args.thread, args.reply)
        if args.command == "dismiss":
            return autofix.dismiss(args.finding, args.reason)
        return autofix.restart()

    def run(self, argv: list[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            output = self.execute(Autofix(), args)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            print(f"Ordo autofix: {error}", file=sys.stderr)
            return 1
        if output:
            print(output)
        return 0


def main() -> None:
    sys.exit(AutofixCli().run())


if __name__ == "__main__":
    main()
