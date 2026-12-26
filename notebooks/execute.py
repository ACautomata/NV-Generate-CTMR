"""Execute one tutorial notebook in place with nbclient.

Run with ``make notebook-execute NOTEBOOK=notebooks/<name>.ipynb`` in an
environment that has the ``dev`` extra installed (``make setup``) plus GPU/model
weights as required by the notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from notebooks.workspace import Workspace


class NotebookExecutor:
    """Execute a single tutorial notebook against this repository workspace."""

    def __init__(self, workspace: Workspace | None = None, timeout: int = 3600) -> None:
        self.workspace = workspace if workspace is not None else Workspace()
        self.timeout = timeout

    def resolve_path(self, notebook: str) -> Path:
        """Resolve a notebook name/path relative to ``notebooks/`` or the repository root."""
        candidate = Path(notebook).expanduser()
        if candidate.is_absolute():
            return candidate
        local = self.workspace.notebooks_dir / candidate
        return local if local.is_file() else self.workspace.resolve(candidate)

    def execute(self, notebook: str) -> Path:
        """Execute the notebook with the python3 kernel and save outputs back to the file."""
        path = self.resolve_path(notebook)
        if not path.is_file():
            raise FileNotFoundError(f"Notebook not found: {notebook}")
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=self.timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        nbformat.write(nb, path)
        return path


def main(argv: list[str] | None = None) -> int:
    """Execute one notebook (``make notebook-execute NOTEBOOK=...``)."""
    parser = argparse.ArgumentParser(description="Execute a tutorial notebook with nbclient")
    parser.add_argument("notebook", help="Notebook file name under notebooks/ or a path")
    parser.add_argument("--timeout", type=int, default=3600, help="Cell execution timeout in seconds")
    args = parser.parse_args(argv)
    path = NotebookExecutor(timeout=args.timeout).execute(args.notebook)
    print(f"Executed notebook: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
