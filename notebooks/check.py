"""Static checks for the tutorial notebooks.

Run with ``make notebook-check``. Verifies JSON validity, code-cell syntax
(ignoring IPython magic lines), banned legacy snippets, kernelspec metadata and
that ``nvgenerate``/``notebooks`` imports resolve to existing symbols without
importing torch or MONAI.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from notebooks.workspace import Workspace

BANNED_SNIPPETS = (
    "scripts.",
    "from scripts",
    "import scripts",
    "!pip",
    "%pip",
    "os.getcwd()",
    "sys.path.append",
    "./configs",
    "./temp_work_dir",
    "./figures",
)
KERNEL_NAME = "python3"
KERNEL_DISPLAY_NAME = "Python 3"
TRACKED_PREFIXES = ("nvgenerate", "notebooks")


class NotebookChecker:
    """Validate tutorial notebooks and the Workspace path contract."""

    def __init__(self, workspace: Workspace | None = None) -> None:
        self.workspace = workspace if workspace is not None else Workspace()
        self._exports: dict[str, set[str]] = {}

    def check_all(self, notebooks: list[Path] | None = None) -> list[str]:
        """Return every static-check error for the given notebooks (default: all *.ipynb)."""
        errors = self.check_workspace()
        paths = notebooks if notebooks is not None else sorted(self.workspace.notebooks_dir.glob("*.ipynb"))
        if not paths:
            errors.append(f"no notebooks found under {self.workspace.notebooks_dir}")
        for path in paths:
            errors.extend(self.check_notebook(path))
        return errors

    def notebooks(self) -> list[Path]:
        """List all tutorial notebook files."""
        return sorted(self.workspace.notebooks_dir.glob("*.ipynb"))

    def check_workspace(self) -> list[str]:
        """Check that Workspace resolves the repository paths independently of the CWD."""
        expected_root = Path(__file__).resolve().parents[1]
        errors: list[str] = []
        checks = (
            ("repo_root", self.workspace.repo_root, expected_root),
            ("configs_dir", self.workspace.configs_dir, expected_root / "configs"),
            ("figures_dir", self.workspace.figures_dir, expected_root / "figures"),
            ("data_dir", self.workspace.data_dir, expected_root / "notebooks" / "data"),
            ("notebooks_dir", self.workspace.notebooks_dir, expected_root / "notebooks"),
            ("output_dir", self.workspace.output_dir, expected_root / "temp_work_dir"),
            ("config_path", self.workspace.config_path("config_infer.json"), expected_root / "configs" / "config_infer.json"),
            ("path", self.workspace.path("configs", "config_infer.json"), expected_root / "configs" / "config_infer.json"),
        )
        for label, actual, expected in checks:
            if actual != expected:
                errors.append(f"workspace.{label}: expected {expected}, got {actual}")
        if not self.workspace.config_path("config_infer.json").is_file():
            errors.append("workspace.config_path('config_infer.json') does not exist")
        return errors

    def check_notebook(self, path: Path) -> list[str]:
        """Validate one notebook JSON file."""
        errors: list[str] = []
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            return [f"{path}: invalid JSON: {error}"]
        kernelspec = notebook.get("metadata", {}).get("kernelspec", {})
        if kernelspec.get("name") != KERNEL_NAME or kernelspec.get("display_name") != KERNEL_DISPLAY_NAME:
            errors.append(f"{path}: kernelspec must be name={KERNEL_NAME!r}, display_name={KERNEL_DISPLAY_NAME!r}, got {kernelspec!r}")
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            errors.extend(self.check_code_cell(path, index, source))
        return errors

    def check_code_cell(self, path: Path, index: int, source: str) -> list[str]:
        """Check banned snippets, Python syntax and import targets of one code cell."""
        errors: list[str] = []
        for snippet in BANNED_SNIPPETS:
            if snippet in source:
                errors.append(f"{path}[{index}]: banned snippet {snippet!r}")
        code = self.python_source(source)
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            errors.append(f"{path}[{index}]: syntax error: {error}")
            return errors
        errors.extend(self.check_imports(path, index, tree))
        return errors

    def python_source(self, source: str) -> str:
        """Drop IPython magic/shell lines so the rest can be parsed as Python."""
        kept: list[str] = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("%", "!", "?")):
                continue
            kept.append(line)
        return "\n".join(kept)

    def check_imports(self, path: Path, index: int, tree: ast.AST) -> list[str]:
        """Check that nvgenerate/notebooks imports resolve to existing modules and names."""
        errors: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if self.is_tracked(alias.name) and self.module_file(alias.name) is None:
                        errors.append(f"{path}[{index}]: cannot resolve import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    errors.append(f"{path}[{index}]: relative import is not allowed")
                    continue
                module = node.module or ""
                if not self.is_tracked(module):
                    continue
                if self.module_file(module) is None:
                    errors.append(f"{path}[{index}]: cannot resolve module {module}")
                    continue
                exports = self.module_exports(module)
                for alias in node.names:
                    if alias.name != "*" and alias.name not in exports:
                        errors.append(f"{path}[{index}]: {module} has no symbol {alias.name}")
        return errors

    def is_tracked(self, module: str) -> bool:
        """Return True for packages statically checked against the source tree."""
        return any(module == prefix or module.startswith(prefix + ".") for prefix in TRACKED_PREFIXES)

    def module_file(self, module: str) -> Path | None:
        """Return the source file for a module, or None when it does not exist."""
        base = self.workspace.repo_root / "src" if module == "nvgenerate" or module.startswith("nvgenerate.") else self.workspace.repo_root
        relative = Path(*module.split("."))
        for candidate in (base / relative.with_suffix(".py"), base / relative / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None

    def module_exports(self, module: str) -> set[str]:
        """Collect top-level names defined or imported by a module without importing it."""
        cached = self._exports.get(module)
        if cached is not None:
            return cached
        names: set[str] = set()
        path = self.module_file(module)
        if path is not None:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        names.add(alias.asname or alias.name)
        self._exports[module] = names
        return names


def main(argv: list[str] | None = None) -> int:
    """Run the notebook static checks; exit non-zero on any error."""
    parser = argparse.ArgumentParser(description="Static checks for the tutorial notebooks")
    parser.add_argument("notebooks", nargs="*", help="Notebook paths (default: every notebooks/*.ipynb)")
    args = parser.parse_args(argv)
    checker = NotebookChecker()
    paths = [Path(item) for item in args.notebooks] if args.notebooks else None
    errors = checker.check_all(paths)
    for error in errors:
        print(error)
    if errors:
        print(f"notebook-check: {len(errors)} error(s)")
        return 1
    print(f"notebook-check: OK ({len(paths) if paths is not None else len(checker.notebooks())} notebooks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
