"""Enforce the repository task-runner layout: make targets, no path calls, no scripts/."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECT_PYTHON = re.compile(
    r"(?<![\w-])(?:python3?|bash|sh)\s+[^\n]*?(?:\.github|\.githooks)/[^\s'\"]+\.py"
)
HOOK_COMMAND = re.compile(r"bash \"\$CLAUDE_PROJECT_DIR/([^\"]+\.sh)\"")


class RepoLayoutTest(unittest.TestCase):
    def layout_errors(self, root: Path) -> list[str]:
        errors: list[str] = []
        for path in root.rglob("scripts"):
            relative = path.relative_to(root)
            if path.is_dir() and ".git" not in relative.parts and ".claude" not in relative.parts:
                errors.append(f"scripts/ directory is forbidden: {relative}")
        hooks = [path for path in sorted((root / ".githooks").glob("*")) if path.is_file()]
        hooks += sorted((root / ".claude" / "hooks").glob("*.sh"))
        for hook in hooks:
            text = hook.read_text(encoding="utf-8")
            if "make" not in text:
                errors.append(f"{hook.name}: hook must call a make target")
            if DIRECT_PYTHON.search(text):
                errors.append(f"{hook.name}: hook calls task code by file path instead of make")
        for workflow in sorted((root / ".github" / "workflows").glob("*.yml")):
            if DIRECT_PYTHON.search(workflow.read_text(encoding="utf-8")):
                errors.append(f"{workflow.name}: workflow calls task code by file path instead of make")
        for document in [root / "README.md", root / "AGENTS.md", *sorted((root / "docs").rglob("*.md"))]:
            if document.is_file() and DIRECT_PYTHON.search(document.read_text(encoding="utf-8")):
                errors.append(f"{document.relative_to(root)}: docs call task code by file path instead of make")
        settings = json.loads((root / ".claude" / "settings.json").read_text(encoding="utf-8"))
        for groups in settings.get("hooks", {}).values():
            for group in groups:
                for hook in group.get("hooks", []):
                    command = hook.get("command", "")
                    match = HOOK_COMMAND.search(command)
                    if match is None:
                        errors.append(f"hook command must run a .claude/hooks script: {command}")
                    elif not (root / match.group(1)).is_file():
                        errors.append(f"missing hook script: {match.group(1)}")
        return errors

    def test_repository_follows_task_runner_layout(self) -> None:
        self.assertEqual([], self.layout_errors(ROOT))

    def test_layout_check_detects_real_violations(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".githooks").mkdir()
            (root / ".githooks" / "pre-commit").write_text(
                "#!/bin/sh\npython3 .github/task.py\n", encoding="utf-8"
            )
            (root / ".claude" / "hooks").mkdir(parents=True)
            (root / ".claude" / "hooks" / "hook.sh").write_text(
                "#!/bin/sh\nmake -s hook\n", encoding="utf-8"
            )
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / ".github" / "workflows" / "ci.yml").write_text(
                "run: python3 .github/task.py\n", encoding="utf-8"
            )
            (root / "docs").mkdir()
            (root / "docs" / "guide.md").write_text(
                "Run `python3 .githooks/lib/lint_git.py check`.\n", encoding="utf-8"
            )
            (root / "scripts").mkdir()
            (root / ".claude" / "settings.json").write_text(
                json.dumps(
                    {
                        "hooks": {
                            "Stop": [
                                {
                                    "hooks": [
                                        {
                                            "type": "command",
                                            "command": 'bash "$CLAUDE_PROJECT_DIR/.claude/hooks/missing.sh"',
                                        }
                                    ]
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            errors = self.layout_errors(root)
            self.assertTrue(any("scripts/ directory" in error for error in errors), errors)
            self.assertTrue(any("pre-commit" in error and "file path" in error for error in errors), errors)
            self.assertTrue(any("ci.yml" in error for error in errors), errors)
            self.assertTrue(any("guide.md" in error for error in errors), errors)
            self.assertTrue(any("missing hook script" in error for error in errors), errors)
            self.assertFalse(any("hook.sh" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
