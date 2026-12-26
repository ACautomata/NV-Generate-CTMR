#!/usr/bin/env python3
"""Idempotently bootstrap a repository created from this template.

GitHub's "Use this template" copies only git files and branches, not rulesets,
labels, Actions secrets, local git hooksPath, or Claude plugins. This script
reconciles them on GitHub and locally from files in the repository.

Usage:
    make bootstrap            # bootstrap now
    make bootstrap-auto       # non-interactive (SessionStart)
    make bootstrap-dry-run    # preview actions
    make hooks                # enable local git hooks only (--hooks-only)

Secrets are write-only on GitHub: the value for ANTHROPIC_API_KEY is read from
the process environment or a gitignored `.env` file at the repo root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULESET_DIR = ROOT / ".github" / "rulesets"
TRIAGE_DOC = ROOT / "docs" / "agents" / "triage-labels.md"
ENV_FILE = ROOT / ".env"

LABEL_SPECS = [
    ("needs-triage", "e4e669", "Maintainer needs to evaluate this issue"),
    ("needs-info", "d876e3", "Waiting on reporter for more information"),
    ("ready-for-agent", "0e8a16", "Fully specified, ready for an AFK agent"),
    ("ready-for-human", "1d76db", "Requires human implementation"),
    ("wontfix", "ffffff", "Will not be actioned"),
    ("pr-agent:clean", "0e8a16", "Both reviewers cleared this revision"),
    ("review:rethink", "d93f0b", "AI review paused for reconsideration"),
]

PLUGINS = [
    ("mattpocock/skills", "mattpocock-skills@mattpocock"),
    ("cursor/plugins", "pstack@cursor-plugins"),
]

RULESET_COMPARE_KEYS = ("target", "enforcement", "conditions", "rules", "bypass_actors")


class Bootstrapper:
    def __init__(self, *, auto: bool = False, dry_run: bool = False) -> None:
        self.auto = auto
        self.dry_run = dry_run
        self.actions: list[str] = []
        self.warnings: list[str] = []
        self.timeout = 15 if auto else 60
        self.done: dict[str, object] = {} if dry_run else self.load_state()

    def run_cmd(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        input_text: str | None = None,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        try:
            return subprocess.run(
                cmd,
                cwd=ROOT,
                env=merged_env,
                input=input_text,
                text=True,
                capture_output=True,
                timeout=timeout or self.timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(cmd, 127, "", str(exc))

    def gh(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return self.run_cmd(["gh", *args], env=env, input_text=input_text)

    def state_path(self) -> Path | None:
        result = self.run_cmd(["git", "rev-parse", "--git-common-dir"])
        if result.returncode != 0:
            return None
        git_dir = Path(result.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = ROOT / git_dir
        return git_dir / "template-bootstrap-state.json"

    def load_state(self) -> dict[str, bool]:
        path = self.state_path()
        if path is None or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def save_state(self) -> None:
        if self.dry_run or not self.auto:
            return
        path = self.state_path()
        if path is not None:
            path.write_text(json.dumps(self.done, indent=2) + "\n", encoding="utf-8")

    def admin_env(self) -> dict[str, str] | None:
        token = os.environ.get("GH_ADMIN_TOKEN") or self.env_file_values().get("GH_ADMIN_TOKEN")
        if token:
            return {"GH_TOKEN": token, "GITHUB_TOKEN": token}
        return None

    def env_file_values(self) -> dict[str, str]:
        values: dict[str, str] = {}
        if not ENV_FILE.is_file():
            return values
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip().removeprefix("export ")] = value.strip().strip("'\"")
        return values

    def triage_labels(self) -> list[str]:
        labels: list[str] = []
        if TRIAGE_DOC.is_file():
            for line in TRIAGE_DOC.read_text(encoding="utf-8").splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) < 2 or cells[1].startswith("-") or cells[1].startswith("Label"):
                    continue
                label = cells[1].strip("`")
                if label and label not in labels:
                    labels.append(label)
        return labels or [label for label, _, _ in LABEL_SPECS[:5]]

    def step_hooks(self) -> None:
        current = self.run_cmd(["git", "config", "--get", "core.hooksPath"]).stdout.strip()
        if current == ".githooks":
            return
        if self.dry_run:
            self.actions.append(f"would set core.hooksPath=.githooks (currently {current or 'unset'})")
            return
        result = self.run_cmd(["git", "config", "core.hooksPath", ".githooks"])
        if result.returncode == 0:
            self.actions.append("enabled git hooks (core.hooksPath = .githooks)")
        else:
            self.warnings.append(f"could not set core.hooksPath: {result.stderr.strip()}")

    def step_develop(self) -> None:
        if self.done.get("develop"):
            return
        remote = self.run_cmd(["git", "ls-remote", "--heads", "origin", "develop"])
        if remote.returncode != 0:
            self.warnings.append("cannot reach origin; skipping develop branch setup")
            return
        if "refs/heads/develop" in remote.stdout:
            self.done["develop"] = True
            if not self.dry_run:
                self.run_cmd(["git", "fetch", "origin", "+refs/heads/develop:refs/remotes/origin/develop"])
            return
        if self.dry_run:
            self.actions.append("would create and push develop branch")
            return
        base = self.gh("repo", "view", "--json", "defaultBranchRef", "--jq", ".defaultBranchRef.name")
        default_branch = base.stdout.strip() if base.returncode == 0 and base.stdout.strip() else "main"
        pushed = self.run_cmd(["git", "push", "origin", f"{default_branch}:refs/heads/develop"])
        if pushed.returncode != 0:
            self.warnings.append(f"could not push {default_branch} to develop: {pushed.stderr.strip()}")
            return
        self.run_cmd(["git", "fetch", "origin", "+refs/heads/develop:refs/remotes/origin/develop"])
        self.done["develop"] = True
        self.actions.append("created and pushed develop branch")

    def step_labels(self) -> None:
        if self.done.get("labels"):
            return
        env = self.admin_env()
        listed = self.gh("label", "list", "--limit", "200", "--json", "name", env=env)
        if listed.returncode != 0:
            self.warnings.append(
                f"could not list labels: {listed.stderr.strip()} "
                "(token needs Issues/Labels write access; set GH_ADMIN_TOKEN in .env if `gh auth token` lacks permission)"
            )
            return
        existing = {item["name"] for item in json.loads(listed.stdout or "[]")}
        colors = {label: (color, desc) for label, color, desc in LABEL_SPECS}
        wanted = list(dict.fromkeys([*self.triage_labels(), "pr-agent:clean", "review:rethink"]))
        missing = [label for label in wanted if label not in existing]
        if not missing:
            self.done["labels"] = True
            return
        failed = False
        for label in missing:
            color, desc = colors.get(label, ("ededed", ""))
            if self.dry_run:
                self.actions.append(f"would create label {label}")
                continue
            created = self.gh("label", "create", label, "--color", color, "--description", desc, env=env)
            if created.returncode == 0:
                self.actions.append(f"created label {label}")
            else:
                failed = True
                self.warnings.append(f"could not create label {label}: {created.stderr.strip()}")
        if not failed and not self.dry_run:
            self.done["labels"] = True

    def subset_matches(self, expected: object, actual: object) -> bool:
        if isinstance(expected, dict) and isinstance(actual, dict):
            return all(key in actual and self.subset_matches(val, actual[key]) for key, val in expected.items())
        if isinstance(expected, list) and isinstance(actual, list):
            if len(expected) != len(actual):
                return False
            if all(isinstance(item, dict) and "type" in item for item in expected):
                by_type = {item["type"]: item for item in actual if isinstance(item, dict) and "type" in item}
                return all(item["type"] in by_type and self.subset_matches(item, by_type[item["type"]]) for item in expected)
            return all(any(self.subset_matches(e, a) for a in actual) for e in expected)
        return expected == actual

    def ruleset_matches(self, spec: dict, ruleset_id: int, env: dict[str, str] | None) -> bool:
        remote = self.gh("api", f"repos/{{owner}}/{{repo}}/rulesets/{ruleset_id}", env=env)
        if remote.returncode != 0:
            return False
        try:
            data = json.loads(remote.stdout)
        except json.JSONDecodeError:
            return False
        return all(self.subset_matches(spec[key], data.get(key)) for key in RULESET_COMPARE_KEYS if key in spec)

    def ruleset_fingerprint(self) -> str:
        parts = [
            f"{path.name}:{path.read_text(encoding='utf-8')}"
            for path in sorted(RULESET_DIR.glob("*.json"))
        ]
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    def step_repo_settings(self) -> None:
        env = self.admin_env()
        current = self.gh("api", "repos/{owner}/{repo}", "--jq", ".delete_branch_on_merge", env=env)
        if current.returncode != 0:
            self.warnings.append(
                "could not read repository merge settings (token needs Administration access); "
                "ensure `delete_branch_on_merge` is false so branches are deleted only by issue lifecycle"
            )
            return
        if current.stdout.strip() == "false":
            self.done["repo_settings"] = True
            return
        if self.dry_run:
            self.actions.append("would disable delete_branch_on_merge")
            return
        updated = self.gh(
            "api", "-X", "PATCH", "repos/{owner}/{repo}", "-F", "delete_branch_on_merge=false", env=env
        )
        if updated.returncode == 0:
            self.done["repo_settings"] = True
            self.actions.append("disabled automatic head-branch deletion on merge (issue lifecycle manages it)")
        else:
            self.warnings.append(f"could not update delete_branch_on_merge: {updated.stderr.strip()}")

    def step_rulesets(self) -> None:
        fingerprint = self.ruleset_fingerprint()
        if self.done.get("rulesets_hash") == fingerprint or not RULESET_DIR.is_dir():
            return
        env = self.admin_env()
        listed = self.gh("api", "repos/{owner}/{repo}/rulesets", env=env)
        if listed.returncode != 0:
            self.warnings.append(
                "cannot access repository rulesets (token needs repo Administration access, and "
                "private repos on personal Free accounts need GitHub Pro or public visibility). "
                "Set GH_ADMIN_TOKEN in .env if `gh auth token` lacks permission."
            )
            return
        current = {item["name"]: item["id"] for item in json.loads(listed.stdout or "[]")}
        ok = True
        for path in sorted(RULESET_DIR.glob("*.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            name = spec["name"]
            if name not in current:
                if self.dry_run:
                    self.actions.append(f"would create ruleset {name}")
                    continue
                created = self.gh(
                    "api", "-X", "POST", "repos/{owner}/{repo}/rulesets",
                    "--input", "-", env=env, input_text=json.dumps(spec),
                )
                if created.returncode == 0:
                    self.actions.append(f"created ruleset {name}")
                else:
                    ok = False
                    self.warnings.append(f"could not create ruleset {name}: {created.stderr.strip()}")
            elif not self.ruleset_matches(spec, current[name], env):
                if self.dry_run:
                    self.actions.append(f"would update ruleset {name}")
                    continue
                updated = self.gh(
                    "api", "-X", "PUT", f"repos/{{owner}}/{{repo}}/rulesets/{current[name]}",
                    "--input", "-", env=env, input_text=json.dumps(spec),
                )
                if updated.returncode == 0:
                    self.actions.append(f"updated ruleset {name}")
                else:
                    ok = False
                    self.warnings.append(f"could not update ruleset {name}: {updated.stderr.strip()}")
        if ok and not self.dry_run:
            self.done["rulesets"] = True
            self.done["rulesets_hash"] = fingerprint

    def step_secrets(self) -> None:
        if self.done.get("secrets"):
            return
        env = self.admin_env()
        listed = self.gh("secret", "list", "--app", "actions", "--json", "name", env=env)
        if listed.returncode != 0:
            self.warnings.append(
                f"could not list Actions secrets: {listed.stderr.strip()} "
                "(token needs Secrets access; set GH_ADMIN_TOKEN in .env if `gh auth token` lacks permission)"
            )
            return
        existing = {item["name"] for item in json.loads(listed.stdout or "[]")}
        if "ANTHROPIC_API_KEY" in existing:
            self.done["secrets"] = True
            return
        values = self.env_file_values()
        secret_value = os.environ.get("ANTHROPIC_API_KEY") or values.get("ANTHROPIC_API_KEY")
        if not secret_value:
            self.warnings.append(
                "Actions secret ANTHROPIC_API_KEY is missing. Add it to a gitignored .env file "
                "(`echo 'ANTHROPIC_API_KEY=<key>' >> .env`), then run "
                "`make bootstrap` (or `gh secret set ANTHROPIC_API_KEY`)."
            )
            return
        if self.dry_run:
            self.actions.append("would set Actions secret ANTHROPIC_API_KEY")
            return
        result = self.gh(
            "secret", "set", "ANTHROPIC_API_KEY", "--app", "actions", env=env, input_text=secret_value
        )
        if result.returncode == 0:
            self.done["secrets"] = True
            self.actions.append("set Actions secret ANTHROPIC_API_KEY")
        else:
            self.warnings.append(f"could not set ANTHROPIC_API_KEY: {result.stderr.strip()}")

    def step_plugins(self) -> None:
        if self.done.get("plugins"):
            return
        listed = self.run_cmd(["claude", "plugin", "list", "--json"])
        if listed.returncode != 0:
            self.warnings.append("could not list Claude plugins (is `claude` CLI on PATH?)")
            return
        try:
            data = json.loads(listed.stdout or "[]")
        except json.JSONDecodeError:
            data = []
        items = data if isinstance(data, list) else data.get("plugins", []) if isinstance(data, dict) else []
        statuses: dict[str, bool] = {}
        for item in items:
            if isinstance(item, dict):
                pid = item.get("id") or item.get("pluginId") or item.get("name")
                if pid and pid not in statuses:
                    statuses[pid] = item.get("enabled") is not False
        ok = True
        for repo, plugin_id in PLUGINS:
            state = statuses.get(plugin_id)
            if state is True:
                continue
            if self.dry_run:
                self.actions.append(f"would {'enable' if state is False else 'install'} Claude plugin {plugin_id}")
                continue
            if state is False:
                result = self.run_cmd(["claude", "plugin", "enable", plugin_id])
            else:
                self.run_cmd(["claude", "plugin", "marketplace", "add", repo])
                result = self.run_cmd(["claude", "plugin", "install", plugin_id, "--yes"], timeout=90)
            if result.returncode == 0:
                self.actions.append(f"enabled Claude plugin {plugin_id}")
            else:
                ok = False
                self.warnings.append(f"could not enable {plugin_id}: {result.stderr.strip() or result.stdout.strip()}")
        if ok and not self.dry_run:
            self.done["plugins"] = True

    def enable_hooks(self) -> int:
        self.step_hooks()
        for action in self.actions:
            print(action)
        for warning in self.warnings:
            print(f"Template bootstrap needs attention: {warning}", file=sys.stderr)
        return 1 if self.warnings else 0

    def execute(self) -> int:
        self.step_hooks()
        self.step_develop()
        self.step_repo_settings()
        self.step_labels()
        self.step_rulesets()
        self.step_secrets()
        self.step_plugins()
        self.save_state()

        if self.auto and not (self.actions or self.warnings):
            return 0

        lines: list[str] = []
        if self.actions:
            prefix = "[dry-run] " if self.dry_run else ""
            lines.append("Template bootstrap:")
            lines.extend(f"- {prefix}{item}" for item in self.actions)
        if self.warnings:
            lines.append("Template bootstrap needs attention:")
            lines.extend(f"- {item}" for item in self.warnings)
        print("\n".join(lines))
        if self.auto:
            return 0
        return 0 if not self.warnings else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap a repository from this template.")
    parser.add_argument("--auto", action="store_true", help="non-interactive mode; always exits 0")
    parser.add_argument("--dry-run", action="store_true", help="print actions without applying")
    parser.add_argument("--hooks-only", action="store_true", help="only enable local git hooks")
    args = parser.parse_args(argv)
    if args.hooks_only:
        return Bootstrapper(auto=True, dry_run=args.dry_run).enable_hooks()
    return Bootstrapper(auto=args.auto, dry_run=args.dry_run).execute()


if __name__ == "__main__":
    sys.exit(main())
