"""Verify the AD001 adapter dependency-direction scanner with synthetic package trees."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
LINTER_PATH = ROOT / ".githooks" / "lib" / "lint_architecture.py"


class ArchitectureLintTest(unittest.TestCase):
    """Exercise AD001 on compliant and violating adapter imports."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "src" / "nvgenerate").mkdir(parents=True)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def linter_module(self) -> ModuleType:
        """Load the lint script as a module without executing its CLI entry point."""
        name = "lint_architecture_under_test"
        spec = importlib.util.spec_from_file_location(name, LINTER_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def write_module(self, relative: str, source: str) -> Path:
        """Write ``relative`` under the temporary ``src/nvgenerate`` tree."""
        path = self.root / "src" / "nvgenerate" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def lint(self, root: Path | None = None) -> tuple[int, str, str]:
        """Run the script's ``main`` against ``root`` and capture exit code and output."""
        module = self.linter_module()
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = module.main(["--root", str(root if root is not None else self.root)])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_adapter_importing_upper_layers_is_rejected(self) -> None:
        self.write_module(
            "adapter/bridge.py",
            "from nvgenerate.mask.labels import LabelRemapper\n"
            "import nvgenerate.image.unconditional\n"
            "from nvgenerate import mask\n"
            "from nvgenerate import model\n",
        )
        code, stdout, stderr = self.lint()
        self.assertEqual(1, code)
        self.assertEqual("", stdout)
        self.assertIn("src/nvgenerate/adapter/bridge.py:1: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/bridge.py:2: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/bridge.py:3: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/bridge.py:4: AD001", stderr)
        self.assertEqual(4, stderr.count("AD001"))

    def test_business_and_adapter_sibling_imports_are_allowed(self) -> None:
        self.write_module(
            "image/consumer.py",
            "from nvgenerate.adapter.config import RepositoryLayout\nfrom nvgenerate.mask.labels import LabelRemapper\n",
        )
        self.write_module(
            "adapter/config.py",
            "from nvgenerate.adapter.runtime import DistributedRuntime\n"
            "from nvgenerate.adapter import output\n"
            "import nvgenerate.adapter.model_builder\n"
            "from nvgenerate import adapter as adapter_package\n",
        )
        code, stdout, stderr = self.lint()
        self.assertEqual(0, code)
        self.assertEqual("", stderr)
        self.assertIn("architecture lint: OK (2 files)", stdout)

    def test_stdlib_third_party_and_relative_sibling_imports_are_allowed(self) -> None:
        self.write_module(
            "adapter/sub/loader.py",
            "import json\nimport torch\nfrom monai.transforms import Compose\nfrom . import sibling\nfrom .sibling import SomeClass\n",
        )
        self.write_module(
            "adapter/__init__.py",
            "from . import config\n",
        )
        code, stdout, stderr = self.lint()
        self.assertEqual(0, code)
        self.assertEqual("", stderr)
        self.assertIn("architecture lint: OK", stdout)

    def test_relative_and_nested_imports_are_still_checked(self) -> None:
        self.write_module(
            "adapter/sub/loader.py",
            "from ...mask import labels\n"
            "class Loader:\n"
            "    def load(self):\n"
            "        from nvgenerate.mask.labels import LabelRemapper\n"
            "        return LabelRemapper\n",
        )
        self.write_module(
            "adapter/__init__.py",
            "from .. import image\nfrom nvgenerate import *\n",
        )
        code, stdout, stderr = self.lint()
        self.assertEqual(1, code)
        self.assertEqual("", stdout)
        self.assertIn("src/nvgenerate/adapter/sub/loader.py:1: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/sub/loader.py:4: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/__init__.py:1: AD001", stderr)
        self.assertIn("src/nvgenerate/adapter/__init__.py:2: AD001", stderr)
        self.assertEqual(4, stderr.count("AD001"))

    def test_business_modules_are_not_restricted(self) -> None:
        self.write_module(
            "image/consumer.py",
            "from nvgenerate.mask.labels import LabelRemapper\nfrom nvgenerate.adapter.config import RepositoryLayout\n",
        )
        code, stdout, stderr = self.lint()
        self.assertEqual(0, code)
        self.assertEqual("", stderr)
        self.assertIn("architecture lint: OK (1 files)", stdout)

    def test_missing_source_tree_is_ok(self) -> None:
        missing = self.root / "empty"
        missing.mkdir()
        code, stdout, stderr = self.lint(missing)
        self.assertEqual(0, code)
        self.assertEqual("", stderr)
        self.assertIn("architecture lint: OK (0 files)", stdout)

    def test_repository_source_tree_is_clean(self) -> None:
        result = subprocess.run(
            [sys.executable, str(LINTER_PATH)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("architecture lint: OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
