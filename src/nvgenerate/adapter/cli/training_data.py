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

"""CLI entry point for creating diffusion training data (VAE latents + sidecar metadata)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.runtime import DistributedRuntime, LoggerConfigurator
from nvgenerate.adapter.training_data import LatentEmbeddingFileProcessor
from nvgenerate.adapter.training_models import AutoencoderCheckpointLoader
from nvgenerate.training.encoding import LatentVolumeEncoder
from nvgenerate.training.preprocessing import DimensionRounder
from nvgenerate.training.transforms import TrainingDataTransformFactory

TRAINING_DATA_PATH_KEYS = (
    "trained_autoencoder_path",
    "embedding_base_dir",
    "data_base_dir",
    "json_data_list",
)


class TrainingDataGenerationCommand:
    """Parse CLI arguments and VAE-encode each training image into ``<image>_emb.nii.gz``."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(description="Diffusion Model Training Data Creation")
        parser.add_argument(
            "-e",
            "--env_config",
            type=str,
            default="./configs/environment_maisi_diff_model_train.json",
            help="Path to environment configuration file",
        )
        parser.add_argument(
            "-c",
            "--model_config",
            type=str,
            default="./configs/config_maisi_diff_model_train.json",
            help="Path to model training/inference configuration",
        )
        parser.add_argument("-t", "--model_def", type=str, default="./configs/config_maisi.json", help="Path to model definition file")
        parser.add_argument("-g", "--num_gpus", type=int, default=1, help="Number of GPUs to use for training")

        args = parser.parse_args(argv)
        self.diff_model_create_training_data(args.env_config, args.model_config, args.model_def, args.num_gpus)

    @torch.inference_mode()
    def diff_model_create_training_data(self, env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int) -> None:
        """Encode all assigned training images with the autoencoder and save latent NIfTIs."""
        env_path = self.layout.resolve(env_config_path)
        model_path = self.layout.resolve(model_config_path)
        def_path = self.layout.resolve(model_def_path)
        # Load merged config (env + model + definitions).
        args = self.config_loader.load(env_path, model_path, def_path)
        self.layout.resolve_attributes(args, TRAINING_DATA_PATH_KEYS)

        # Initialize (potential) distributed environment; returns rank/world/device.
        local_rank, world_size, device = DistributedRuntime().initialize(num_gpus=num_gpus)

        # Configure logger.
        logger = LoggerConfigurator().configure("creating training data")
        logger.info(f"Using device {device}")

        # Instantiate autoencoder per config and load weights.
        autoencoder = AutoencoderCheckpointLoader(args).load(device)

        # Ensure the embeddings output base directory exists.
        Path(args.embedding_base_dir).mkdir(parents=True, exist_ok=True)

        # Discover all training image file paths from JSON list.
        json_data = self.config_loader.read(args.json_data_list)
        # Expecting a MONAI-style list dict with "training": [{"image": "..."}]
        files_raw = json_data["training"]

        logger.info(f"filenames_raw: {files_raw}")

        # Baseline transforms (no resizing) to probe original metadata and orientation.
        transform_factory = TrainingDataTransformFactory()
        plain_transforms = transform_factory.create(dim=None)

        encoder = LatentVolumeEncoder(autoencoder, device)
        processor = LatentEmbeddingFileProcessor(
            encoder,
            args.data_base_dir,
            args.embedding_base_dir,
            plain_transforms,
            logger,
        )
        dimension_rounder = DimensionRounder()

        # Static work partitioning over files: each rank processes files where idx % world_size == local_rank.
        for _iter in range(len(files_raw)):
            if _iter % world_size != local_rank:
                continue

            filepath = files_raw[_iter]["image"]
            modality = files_raw[_iter]["modality"]

            # Compute rounded target dims (multiples of 128) from the original image metadata.
            new_dim = tuple(
                dimension_rounder.round_to_multiple(
                    int(plain_transforms({"image": os.path.join(args.data_base_dir, filepath)})["image"].meta["dim"][_i])
                )
                for _i in range(1, 4)
            )

            # Build the transform pipeline that includes resizing to new_dim.
            logger.info(f"Generate embddings assuming the data is {modality}")
            new_transforms = transform_factory.create(new_dim, modality)

            # Run the per-file preprocessing + autoencoder encoding + NIfTI saving.
            processor.process(filepath, new_transforms)

        # Tear down distributed state if it was initialized.
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-create-training-data``."""
    TrainingDataGenerationCommand().run(argv)


if __name__ == "__main__":
    main()
