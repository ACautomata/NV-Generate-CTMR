# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.

"""Distributed 2.5D FID evaluation CLI (replaces the old ``compute_fid_2-5d_ct`` script).

Launch with torchrun, for example::

    torchrun --nproc_per_node=2 -m nvgenerate.adapter.cli.fid_evaluation \\
        --model_name "radimagenet_resnet50" \\
        --real_dataset_root "path/to/datasetA" \\
        --real_filelist "path/to/filelistA.txt" \\
        --real_features_dir "datasetA" \\
        --synth_dataset_root "path/to/datasetB" \\
        --synth_filelist "path/to/filelistB.txt" \\
        --synth_features_dir "datasetB" \\
        --enable_center_slices_ratio 0.4 \\
        --enable_padding True \\
        --enable_center_cropping True \\
        --enable_resampling_spacing "1.0x1.0x1.0" \\
        --ignore_existing True \\
        --num_images 100 \\
        --output_root "./features/features-512x512x512" \\
        --target_shape "512x512x512"

The CLI loads two 3D medical datasets (real vs. synthetic), extracts 2.5D features
along the XY/YZ/ZX planes, gathers them across ranks and computes the Frechet
Inception Distance (FID) on rank 0.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import monai
import torch
import torch.distributed as dist

from nvgenerate.adapter.config import RepositoryLayout
from nvgenerate.adapter.evaluation import DistributedFeatureCollector, FeatureNetworkLoader, FidTransformBuilder
from nvgenerate.adapter.runtime import DistributedRuntime
from nvgenerate.evaluation.fid import LOGGER, Feature2p5dExtractor, FidScoreReporter

FID_PATH_KEYS = ("real_dataset_root", "real_filelist", "synth_dataset_root", "synth_filelist", "output_root")


class BooleanFlagConverter:
    """Convert legacy string boolean values (``"True"``/``"False"``) into booleans for argparse."""

    def __call__(self, value: str | bool) -> bool:
        if isinstance(value, bool):
            return value
        return value.lower() == "true"


class FidEvaluationCommand:
    """Parse the FID CLI, extract/gather per-rank features and report FID on rank 0."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()

    def run(self, argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(
            prog="nv-generate-fid",
            description="Compute 2.5D FID between real and synthetic 3D medical datasets using distributed GPU processing.",
        )
        parser.add_argument("--real_dataset_root", type=str, default="path/to/datasetA", help="Root folder for the real dataset.")
        parser.add_argument("--real_filelist", type=str, default="path/to/filelistA.txt", help="Text file listing 3D images for the real dataset.")
        parser.add_argument("--real_features_dir", type=str, default="datasetA", help="Subdirectory (under output_root) to store real feature files.")
        parser.add_argument("--synth_dataset_root", type=str, default="path/to/datasetB", help="Root folder for the synthetic dataset.")
        parser.add_argument(
            "--synth_filelist", type=str, default="path/to/filelistB.txt", help="Text file listing 3D images for the synthetic dataset."
        )
        parser.add_argument(
            "--synth_features_dir", type=str, default="datasetB", help="Subdirectory (under output_root) to store synthetic feature files."
        )
        parser.add_argument(
            "--enable_center_slices_ratio",
            type=float,
            default=None,
            help="If set, only slices around this center ratio are used (None keeps all slices).",
        )
        boolean_flags = {
            "nargs": "?",
            "const": True,
            "type": BooleanFlagConverter(),
        }
        parser.add_argument("--enable_padding", default=True, help="Whether to pad images to target_shape.", **boolean_flags)
        parser.add_argument("--enable_center_cropping", default=True, help="Whether to center-crop images to target_shape.", **boolean_flags)
        parser.add_argument(
            "--enable_resampling_spacing",
            type=str,
            default=None,
            help="If set, resample images to this voxel spacing (e.g. '1.0x1.0x1.0').",
        )
        parser.add_argument("--ignore_existing", default=False, help="If True, ignore existing .pt feature files and re-extract.", **boolean_flags)
        parser.add_argument(
            "--model_name",
            type=str,
            default="radimagenet_resnet50",
            help="Model identifier. Typically 'radimagenet_resnet50' or 'squeezenet1_1'.",
        )
        parser.add_argument("--num_images", type=int, default=100, help="Max number of images to process from each dataset.")
        parser.add_argument("--output_root", type=str, default="./features/features-512x512x512", help="Folder for features, logs and results.")
        parser.add_argument("--target_shape", type=str, default="512x512x512", help='Target shape as "XxYxZ".')
        args = parser.parse_args(argv)
        self._execute(args)

    def _execute(self, args: argparse.Namespace) -> None:
        if not LOGGER.handlers:
            logging.basicConfig(stream=sys.stdout, level=logging.INFO)
        LOGGER.setLevel(logging.INFO)

        local_rank, world_size, device = DistributedRuntime().join_torchrun()
        LOGGER.info(f"[INFO] Running process on {device} of total {world_size} ranks.")

        self.layout.resolve_attributes(args, FID_PATH_KEYS)

        # Merge logic for center slices and resampling
        enable_center_slices = args.enable_center_slices_ratio is not None
        enable_resampling = args.enable_resampling_spacing is not None

        # Print out some flags on rank 0
        if local_rank == 0:
            LOGGER.info(f"Real dataset root: {args.real_dataset_root}")
            LOGGER.info(f"Synth dataset root: {args.synth_dataset_root}")
            LOGGER.info(f"enable_center_slices_ratio: {args.enable_center_slices_ratio}")
            LOGGER.info(f"enable_center_slices: {enable_center_slices}")
            LOGGER.info(f"enable_padding: {args.enable_padding}")
            LOGGER.info(f"enable_center_cropping: {args.enable_center_cropping}")
            LOGGER.info(f"enable_resampling_spacing: {args.enable_resampling_spacing}")
            LOGGER.info(f"enable_resampling: {enable_resampling}")
            LOGGER.info(f"ignore_existing: {args.ignore_existing}")

        # Load feature extraction model
        feature_network = FeatureNetworkLoader(args.model_name).load(device)

        # Parse shape/spacings
        target_shape_tuple = tuple(int(x) for x in args.target_shape.split("x"))

        if enable_resampling:
            rs_spacing_tuple = tuple(float(x) for x in args.enable_resampling_spacing.split("x"))
            if local_rank == 0:
                LOGGER.info(f"Resampling spacing: {rs_spacing_tuple}")
        else:
            rs_spacing_tuple = (1.0, 1.0, 1.0)

        # Use the ratio if provided, otherwise 1.0
        center_slices_ratio_final = args.enable_center_slices_ratio if enable_center_slices else 1.0
        if local_rank == 0:
            LOGGER.info(f"center_slices_ratio: {center_slices_ratio_final}")

        output_root_real = os.path.join(args.output_root, args.real_features_dir)
        output_root_synth = os.path.join(args.output_root, args.synth_features_dir)

        # Prepare Real and Synthetic datasets
        real_filenames = self._prepare_files(args.real_dataset_root, args.real_filelist, args.num_images, world_size, local_rank)
        synth_filenames = self._prepare_files(args.synth_dataset_root, args.synth_filelist, args.num_images, world_size, local_rank)

        # Build MONAI transforms
        transforms = FidTransformBuilder().build(
            target_shape_tuple,
            resampling_spacing=rs_spacing_tuple if enable_resampling else None,
            enable_padding=args.enable_padding,
            enable_center_cropping=args.enable_center_cropping,
        )

        # Create DataLoaders
        real_loader = monai.data.DataLoader(
            monai.data.Dataset(data=real_filenames, transform=transforms),
            num_workers=6,
            batch_size=1,
            shuffle=False,
        )
        synth_loader = monai.data.DataLoader(
            monai.data.Dataset(data=synth_filenames, transform=transforms),
            num_workers=6,
            batch_size=1,
            shuffle=False,
        )

        extractor = Feature2p5dExtractor(feature_network)
        real_features = self._extract_split(
            "Real",
            real_loader,
            args.real_dataset_root,
            output_root_real,
            extractor,
            args,
            device,
            local_rank,
            enable_center_slices,
            center_slices_ratio_final,
        )
        synth_features = self._extract_split(
            "Synth",
            synth_loader,
            args.synth_dataset_root,
            output_root_synth,
            extractor,
            args,
            device,
            local_rank,
            enable_center_slices,
            center_slices_ratio_final,
        )

        # All-reduce / gather features across ranks
        features = [*real_features, *synth_features]
        all_tensors_list = DistributedFeatureCollector().gather(features, device)

        # On rank 0, compute FID
        if local_rank == 0:
            real_xy = torch.vstack(all_tensors_list[0])
            real_yz = torch.vstack(all_tensors_list[1])
            real_zx = torch.vstack(all_tensors_list[2])
            synth_xy = torch.vstack(all_tensors_list[3])
            synth_yz = torch.vstack(all_tensors_list[4])
            synth_zx = torch.vstack(all_tensors_list[5])
            FidScoreReporter().report((real_xy, real_yz, real_zx), (synth_xy, synth_yz, synth_zx), output_root_real, output_root_synth)

        dist.destroy_process_group()

    def _prepare_files(self, dataset_root: str, filelist_path: str, num_images: int, world_size: int, local_rank: int) -> list[dict]:
        with open(filelist_path) as handle:
            lines = [line.strip() for line in handle.readlines()]
        lines.sort()
        lines = lines[:num_images]

        filenames = [{"image": os.path.join(dataset_root, entry)} for entry in lines]
        return monai.data.partition_dataset(data=filenames, shuffle=False, num_partitions=world_size, even_divisible=False)[local_rank]

    def _extract_split(
        self,
        split_name: str,
        loader,
        dataset_root: str,
        output_root_split: str,
        extractor: Feature2p5dExtractor,
        args: argparse.Namespace,
        device: torch.device,
        local_rank: int,
        enable_center_slices: bool,
        center_slices_ratio_final: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features_xy, features_yz, features_zx = [], [], []
        for idx, batch_data in enumerate(loader, start=1):
            img = batch_data["image"].to(device)
            filename = img.meta["filename_or_obj"][0]
            LOGGER.info(f"[Rank {local_rank}] {split_name} data {idx}/{len(loader.dataset)}: {filename}")

            out_fp = filename.replace(dataset_root, output_root_split).replace(".nii.gz", ".pt")
            out_fp = Path(out_fp)
            out_fp.parent.mkdir(parents=True, exist_ok=True)

            if (not args.ignore_existing) and os.path.isfile(out_fp):
                feats = torch.load(out_fp, weights_only=True)
            else:
                img_t = img.as_tensor()
                LOGGER.info(f"image shape: {tuple(img_t.shape)}")
                feats = extractor.extract(
                    img_t,
                    center_slices=enable_center_slices,
                    center_slices_ratio=center_slices_ratio_final,
                    xy_only=False,
                )
                LOGGER.info(f"feats shapes: {feats[0].shape}, {feats[1].shape}, {feats[2].shape}")
                torch.save(feats, out_fp)

            features_xy.append(feats[0])
            features_yz.append(feats[1])
            features_zx.append(feats[2])

        features_xy_t = torch.vstack(features_xy)
        features_yz_t = torch.vstack(features_yz)
        features_zx_t = torch.vstack(features_zx)
        LOGGER.info(f"{split_name} feature shapes: {features_xy_t.shape}, {features_yz_t.shape}, {features_zx_t.shape}")
        return features_xy_t, features_yz_t, features_zx_t


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-fid`` (launch with torchrun)."""
    FidEvaluationCommand().run(argv)


if __name__ == "__main__":
    main()
