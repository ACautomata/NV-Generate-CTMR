from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download


@dataclass(frozen=True)
class ModelAsset:
    """One Hugging Face repository file and its local destination."""

    repo_id: str
    filename: str
    path: str


class ModelAssetCatalog:
    """Model and dataset file lists for each supported generate version."""

    def files_for(
        self,
        generate_version: str,
        root_dir: str,
        model_only: bool = False,
        model_root: str | Path | None = None,
    ) -> list[ModelAsset]:
        """Return the download assets for ``generate_version``.

        Dataset files are placed under ``root_dir``. Model files keep their
        historical relative paths unless ``model_root`` is given, in which case
        they are placed under ``model_root`` so callers do not depend on CWD.
        """
        if generate_version == "rflow-mr-brain":
            files = [
                self._asset("nvidia/NV-Generate-CT", "models/autoencoder_v1.pt"),
                self._asset("nvidia/NV-Generate-MR-Brain", "models/diff_unet_3d_rflow-mr-brain_v1.pt"),
            ]
        elif generate_version == "ddpm-ct" or generate_version == "rflow-ct":
            files = [
                self._asset("nvidia/NV-Generate-CT", "models/autoencoder_v1.pt"),
                self._asset("nvidia/NV-Generate-CT", "models/mask_generation_autoencoder.pt"),
                self._asset("nvidia/NV-Generate-CT", "models/mask_generation_diffusion_unet_v2.pt"),
            ]
            if not model_only:
                files += [
                    self._asset("nvidia/NV-Generate-CT", "datasets/all_anatomy_size_conditions.json"),
                    self._asset("nvidia/NV-Generate-CT", "datasets/all_masks_flexible_size_and_spacing_4000.zip"),
                ]
        elif generate_version == "rflow-mr":
            files = [
                self._asset("nvidia/NV-Generate-MR", "models/autoencoder_v2.pt"),
                self._asset("nvidia/NV-Generate-MR", "models/diff_unet_3d_rflow-mr.pt"),
            ]
        else:
            raise ValueError(f"generate_version has to be chosen from ['ddpm-ct', 'rflow-ct', 'rflow-mr'], yet got {generate_version}.")
        if generate_version == "ddpm-ct":
            files += [
                self._asset("nvidia/NV-Generate-CT", "models/diff_unet_3d_ddpm-ct.pt"),
                self._asset("nvidia/NV-Generate-CT", "models/controlnet_3d_ddpm-ct.pt"),
            ]
            if not model_only:
                files += [
                    self._asset("nvidia/NV-Generate-CT", "datasets/candidate_masks_flexible_size_and_spacing_3000.json"),
                ]
        elif generate_version == "rflow-ct":
            files += [
                self._asset("nvidia/NV-Generate-CT", "models/diff_unet_3d_rflow-ct.pt"),
                self._asset("nvidia/NV-Generate-CT", "models/controlnet_3d_rflow-ct.pt"),
            ]
            if not model_only:
                files += [
                    self._asset("nvidia/NV-Generate-CT", "datasets/candidate_masks_flexible_size_and_spacing_4000.json"),
                ]
        resolved: list[ModelAsset] = []
        for asset in files:
            if "datasets/" in asset.path:
                path = os.path.join(root_dir, asset.path)
            elif model_root is not None:
                path = os.path.join(str(model_root), asset.path)
            else:
                path = asset.path
            resolved.append(ModelAsset(repo_id=asset.repo_id, filename=asset.filename, path=path))
        return resolved

    def _asset(self, repo_id: str, filename: str) -> ModelAsset:
        return ModelAsset(repo_id=repo_id, filename=filename, path=filename)


class HuggingFaceDownloader:
    """Download and locally copy files from Hugging Face Hub with optional tracking ping."""

    def __init__(self, revision: str = "main", token: str | None = None, track_download: bool = True) -> None:
        self.revision = revision
        self.token = token
        self.track_download = track_download

    def ensure_hf_download_tracked(self, repo_id: str) -> str:
        """Force a request to config.json so Hugging Face generic download tracking registers it."""
        return hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            revision=self.revision,
            token=self.token,
        )

    def fetch(self, assets: list[ModelAsset], overwrite: bool = False) -> list[str]:
        """Download every asset and copy it to its local path; return saved local paths."""
        saved: list[str] = []
        tracked_repos: set[str] = set()
        for asset in assets:
            repo_id = asset.repo_id
            repo_file = asset.filename
            dst = Path(asset.path)
            dst.parent.mkdir(parents=True, exist_ok=True)

            if self.track_download and repo_id not in tracked_repos:
                try:
                    self.ensure_hf_download_tracked(repo_id)
                except Exception as exc:
                    print(f"Warning: failed to fetch config.json for tracking from {repo_id}: {exc}")
                tracked_repos.add(repo_id)

            if dst.exists() and not overwrite:
                saved.append(str(dst))
                continue

            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                revision=self.revision,
                token=self.token,
            )

            if dst.exists() and overwrite:
                dst.unlink()

            shutil.copy2(cached_path, dst)
            saved.append(str(dst))
        return saved


class ModelDataDownloader:
    """Resolve a generate version's asset list and download it into the local layout."""

    def __init__(self, downloader: HuggingFaceDownloader, catalog: ModelAssetCatalog | None = None) -> None:
        self.downloader = downloader
        self.catalog = catalog if catalog is not None else ModelAssetCatalog()

    def download(
        self,
        generate_version: str,
        root_dir: str,
        model_only: bool = False,
        model_root: str | Path | None = None,
    ) -> list[str]:
        """Download model weights (and datasets unless ``model_only``) for ``generate_version``."""
        assets = self.catalog.files_for(generate_version, root_dir=root_dir, model_only=model_only, model_root=model_root)
        saved = self.downloader.fetch(assets, overwrite=False)
        print("saved to:", saved)
        return saved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Model downloading")
    parser.add_argument(
        "--version",
        type=str,
        default="rflow-ct",
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default="./",
    )
    parser.add_argument("--model_only", dest="model_only", action="store_true", help="Download model only, not any dataset")
    args = parser.parse_args(argv)
    ModelDataDownloader(HuggingFaceDownloader()).download(args.version, args.root_dir, args.model_only)


if __name__ == "__main__":
    main()
