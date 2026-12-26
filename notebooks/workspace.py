"""Workspace path resolver shared by the tutorial notebooks.

The resolver anchors every notebook path at the repository root, independently of
the current working directory, and reuses the same layout rules as
``nvgenerate.adapter.config.RepositoryLayout``. Set ``NVGENERATE_REPO_ROOT`` to
override the discovered repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

from nvgenerate.adapter.config import REPO_ROOT_ENV_VAR, RepositoryLayout


class Workspace:
    """Resolve repository paths (configs, figures, notebook data, outputs) for notebooks.

    The repository root is discovered by walking up from the ``notebooks`` package
    location (looking for ``pyproject.toml`` and ``configs/``), with the
    ``NVGENERATE_REPO_ROOT`` environment variable taking precedence. Paths are
    always resolved against the repository root, never the process CWD.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        resolved = Path(root).expanduser().resolve() if root is not None else self._discover_root()
        self._layout = RepositoryLayout(resolved)

    @property
    def repo_root(self) -> Path:
        """Repository root directory."""
        return self._layout.root

    @property
    def configs_dir(self) -> Path:
        """Directory holding editable JSON configuration files (``configs/``)."""
        return self._layout.configs_dir

    @property
    def figures_dir(self) -> Path:
        """Directory holding images displayed by the tutorials (``figures/``)."""
        return self._layout.root / "figures"

    @property
    def data_dir(self) -> Path:
        """Directory for notebook-specific sample data (``notebooks/data/``)."""
        return self._layout.root / "notebooks" / "data"

    @property
    def notebooks_dir(self) -> Path:
        """Directory holding the tutorial notebooks (``notebooks/``)."""
        return self._layout.root / "notebooks"

    @property
    def output_dir(self) -> Path:
        """Default working/output directory for notebook runs (``temp_work_dir/``)."""
        return self._layout.root / "temp_work_dir"

    def config_path(self, name: str | Path) -> Path:
        """Resolve a configuration file name inside ``configs/`` (absolute paths pass through)."""
        return self._layout.config_path(name)

    def path(self, *parts: str) -> Path:
        """Join ``parts`` onto the repository root."""
        return self._layout.root.joinpath(*parts)

    def resolve(self, path: str | Path) -> Path:
        """Resolve a repository-relative path against the repository root (absolute paths pass through)."""
        return self._layout.resolve(path)

    def ensure_output_dir(self) -> Path:
        """Create ``temp_work_dir/`` if needed and return it."""
        directory = self.output_dir
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def ensure_data_dir(self) -> Path:
        """Create ``notebooks/data/`` if needed and return it."""
        directory = self.data_dir
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _discover_root(self) -> Path:
        override = os.environ.get(REPO_ROOT_ENV_VAR)
        if override:
            return Path(override).expanduser().resolve()
        package_dir = Path(__file__).resolve().parent
        for candidate in (package_dir.parent, *package_dir.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "configs").is_dir():
                return candidate
        return RepositoryLayout().root
