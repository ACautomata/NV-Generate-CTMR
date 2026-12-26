# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path
from typing import Any

REPO_ROOT_ENV_VAR = "NVGENERATE_REPO_ROOT"


class RepositoryLayout:
    """Resolve repository paths independently of the current working directory.

    The repository root is taken from an explicit ``root``, then from the
    ``NVGENERATE_REPO_ROOT`` environment variable, and finally by walking up
    from this adapter module (``src/nvgenerate/adapter/config.py``) to the
    repository root. ``configs/`` and label JSON files stay at the repository
    root and are addressed through this resolver.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self._root = Path(root).expanduser().resolve() if root is not None else self._discover_root()

    @property
    def root(self) -> Path:
        """Repository root directory."""
        return self._root

    @property
    def configs_dir(self) -> Path:
        """Directory holding editable JSON configuration files."""
        return self._root / "configs"

    def config_path(self, name: str | Path) -> Path:
        """Resolve a file name inside ``configs/`` (absolute paths pass through)."""
        candidate = Path(name).expanduser()
        return candidate if candidate.is_absolute() else self.configs_dir / candidate

    def resolve(self, path: str | Path) -> Path:
        """Resolve a repository-relative path against the repository root."""
        candidate = Path(path).expanduser()
        return candidate if candidate.is_absolute() else self._root / candidate

    def resolve_attributes(self, namespace: Namespace, keys: tuple[str, ...]) -> None:
        """Resolve string (or list-of-string) path values on ``namespace`` against the repository root."""
        for key in keys:
            value = getattr(namespace, key, None)
            if isinstance(value, str):
                setattr(namespace, key, str(self.resolve(value)))
            elif isinstance(value, list):
                setattr(namespace, key, [str(self.resolve(item)) if isinstance(item, str) else item for item in value])

    def _discover_root(self) -> Path:
        override = os.environ.get(REPO_ROOT_ENV_VAR)
        if override:
            return Path(override).expanduser().resolve()
        return Path(__file__).resolve().parents[3]


class ExperimentConfigLoader:
    """Read JSON config files and merge them into one namespace."""

    def load(self, env_config_path: str | Path, model_config_path: str | Path, model_def_path: str | Path) -> Namespace:
        """Load three JSON config files in order; later files override earlier keys."""
        args = Namespace()
        for config_path in (env_config_path, model_config_path, model_def_path):
            self.apply_file(args, config_path)
        return args

    def read(self, config_path: str | Path) -> dict[str, Any]:
        """Read one JSON config file into a mapping."""
        with Path(config_path).open(encoding="utf-8") as handle:
            return json.load(handle)

    def apply(self, args: Namespace, values: dict[str, Any]) -> None:
        """Copy config mapping entries onto an argument namespace."""
        for key, value in values.items():
            setattr(args, key, value)

    def apply_file(self, args: Namespace, config_path: str | Path) -> None:
        """Read a JSON config file and copy its entries onto an argument namespace."""
        self.apply(args, self.read(config_path))
