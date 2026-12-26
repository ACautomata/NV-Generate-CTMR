#!/usr/bin/env python3
"""Deterministic architecture checker for adapter dependency direction (standard library only).

    AD001  adapter layer imports an upper-layer module

Dependency direction is inward-only: business modules under ``src/nvgenerate/``
(``mask``, ``image``, ``controlnet``, ``training``, ``evaluation``) may import
``nvgenerate.adapter.*``, but files under ``src/nvgenerate/adapter/`` may only
import the standard library, third-party packages, or ``nvgenerate.adapter.*``.
Any import that points at another ``nvgenerate`` package is a violation, including
future upper layers (for example a hypothetical ``nvgenerate.model`` or
``nvgenerate.application``): every non-``adapter`` top-level package is upper layer.

Usage:
    .githooks/lib/lint_architecture.py                        # check this repository
    .githooks/lib/lint_architecture.py --root PATH            # check another repository root
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "nvgenerate"
ADAPTER_LAYER = "adapter"
SOURCE_DIRECTORY = Path("src") / PACKAGE
ADAPTER_DIRECTORY = SOURCE_DIRECTORY / ADAPTER_LAYER
RULE_CODE = "AD001"


@dataclass(frozen=True)
class ArchitectureViolation:
    """One forbidden adapter import, formatted as ``path:line: code message``."""

    path: str
    line: int
    code: str
    message: str

    def format(self) -> str:
        """Render the violation for command-line output."""
        return f"{self.path}:{self.line}: {self.code} {self.message}"


class ImportTargetScanner:
    """Collect the absolute module targets referenced by one module's import statements."""

    def targets(self, tree: ast.Module, package_name: str) -> list[tuple[int, str]]:
        """Return ``(line, absolute target module)`` for every import in ``tree``."""
        targets: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    targets.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                targets.extend(self.import_from_targets(node, package_name))
        return targets

    def import_from_targets(self, node: ast.ImportFrom, package_name: str) -> list[tuple[int, str]]:
        """Expand a ``from X import Y`` statement into absolute module targets."""
        base = node.module or ""
        if node.level:
            base = self.relative_base(package_name, node.level, base)
        targets: list[tuple[int, str]] = []
        for alias in node.names:
            if alias.name == "*" or not base:
                targets.append((node.lineno, base or alias.name))
            else:
                targets.append((node.lineno, f"{base}.{alias.name}"))
        return targets

    def relative_base(self, package_name: str, level: int, module: str) -> str:
        """Resolve a relative ``from ..x`` base against the importing file's package."""
        parts = package_name.split(".") if package_name else []
        keep = len(parts) - (level - 1)
        if keep <= 0:
            return module
        base = ".".join(parts[:keep])
        if base and module:
            return f"{base}.{module}"
        return base or module


class ArchitectureLinter:
    """Scan ``src/nvgenerate`` and report adapter imports that point at upper layers."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.source_root = self.root / SOURCE_DIRECTORY
        self.adapter_root = self.root / ADAPTER_DIRECTORY
        self.scanner = ImportTargetScanner()
        self.checked_files = 0

    def lint(self) -> list[ArchitectureViolation]:
        """Scan every source file, linting adapter files, and return all violations."""
        violations: list[ArchitectureViolation] = []
        self.checked_files = 0
        for path in self.python_files():
            self.checked_files += 1
            if path.is_relative_to(self.adapter_root):
                violations.extend(self.lint_file(path))
        return violations

    def python_files(self) -> list[Path]:
        """List all Python files under ``src/nvgenerate`` (empty when absent)."""
        if not self.source_root.is_dir():
            return []
        return sorted(self.source_root.rglob("*.py"))

    def lint_file(self, path: Path) -> list[ArchitectureViolation]:
        """Return AD001 violations for one adapter source file."""
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations: list[ArchitectureViolation] = []
        for line, target in self.scanner.targets(tree, self.package_name(path)):
            if self.is_upper_layer_target(target):
                violations.append(
                    ArchitectureViolation(
                        self.display_path(path),
                        line,
                        RULE_CODE,
                        f"adapter module imports upper-layer module '{target}'; "
                        "adapter files may only import stdlib, third-party packages or nvgenerate.adapter.*",
                    )
                )
        return violations

    def is_upper_layer_target(self, target: str) -> bool:
        """Return True when ``target`` is ``nvgenerate`` or a non-adapter subpackage."""
        if target == PACKAGE:
            return True
        if not target.startswith(PACKAGE + "."):
            return False
        return target.split(".")[1] != ADAPTER_LAYER

    def package_name(self, path: Path) -> str:
        """Return the dotted package that contains ``path``."""
        relative = path.relative_to(self.source_root)
        parts = list(relative.with_suffix("").parts)[:-1]
        return ".".join([PACKAGE, *parts])

    def display_path(self, path: Path) -> str:
        """Return the root-relative POSIX path used in violation output."""
        return path.relative_to(self.root).as_posix()


def main(argv: list[str] | None = None) -> int:
    """Run the architecture lint; return 0 when clean and 1 on violations."""
    parser = argparse.ArgumentParser(description="Deterministic adapter dependency-direction checker.")
    parser.add_argument("--root", default=str(ROOT), help="repository root to scan (default: this repository)")
    args = parser.parse_args(argv)
    linter = ArchitectureLinter(Path(args.root))
    violations = linter.lint()
    if not violations:
        print(f"architecture lint: OK ({linter.checked_files} files)")
        return 0
    for violation in violations:
        print(violation.format(), file=sys.stderr)
    print(f"architecture lint: {len(violations)} violation(s)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
