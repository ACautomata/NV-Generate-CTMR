"""Unit tests for the notebooks Workspace path resolver."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from notebooks.workspace import Workspace
from nvgenerate.adapter.config import REPO_ROOT_ENV_VAR

REPO_ROOT = Path(__file__).resolve().parents[1]


class WorkspacePathTest(unittest.TestCase):
    """Resolve repository paths independently of the process working directory."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_explicit_root_anchors_every_directory(self) -> None:
        workspace = Workspace(self.root)
        self.assertEqual(self.root, workspace.repo_root)
        self.assertEqual(self.root / "configs", workspace.configs_dir)
        self.assertEqual(self.root / "figures", workspace.figures_dir)
        self.assertEqual(self.root / "notebooks" / "data", workspace.data_dir)
        self.assertEqual(self.root / "notebooks", workspace.notebooks_dir)
        self.assertEqual(self.root / "temp_work_dir", workspace.output_dir)

    def test_config_path_resolves_relative_and_passes_absolute_through(self) -> None:
        workspace = Workspace(self.root)
        absolute = self.root / "custom" / "model.json"
        self.assertEqual(self.root / "configs" / "config_maisi.json", workspace.config_path("config_maisi.json"))
        self.assertEqual(absolute, workspace.config_path(absolute))

    def test_path_and_resolve_anchor_at_repository_root(self) -> None:
        workspace = Workspace(self.root)
        absolute = self.root / "abs" / "file.nii.gz"
        self.assertEqual(self.root / "a" / "b", workspace.path("a", "b"))
        self.assertEqual(self.root / "rel" / "file.nii.gz", workspace.resolve("rel/file.nii.gz"))
        self.assertEqual(absolute, workspace.resolve(absolute))

    def test_ensure_directories_creates_and_returns_them(self) -> None:
        workspace = Workspace(self.root)
        output_dir = workspace.ensure_output_dir()
        data_dir = workspace.ensure_data_dir()
        self.assertEqual(self.root / "temp_work_dir", output_dir)
        self.assertTrue(output_dir.is_dir())
        self.assertEqual(self.root / "notebooks" / "data", data_dir)
        self.assertTrue(data_dir.is_dir())

    def test_environment_variable_overrides_discovered_root(self) -> None:
        with mock.patch.dict(os.environ, {REPO_ROOT_ENV_VAR: str(self.root)}):
            workspace = Workspace()
        self.assertEqual(self.root, workspace.repo_root)

    def test_default_discovery_finds_repository_root(self) -> None:
        environment = os.environ.copy()
        environment.pop(REPO_ROOT_ENV_VAR, None)
        with mock.patch.dict(os.environ, environment, clear=True):
            workspace = Workspace()
        self.assertTrue((workspace.repo_root / "pyproject.toml").is_file())
        self.assertEqual(workspace.repo_root / "configs", workspace.configs_dir)
        self.assertEqual(REPO_ROOT, workspace.repo_root)


if __name__ == "__main__":
    unittest.main()
