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

"""CLI entry point for latent diffusion UNet training (single GPU or DDP via torchrun)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
from monai.data import partition_dataset
from torch.amp import GradScaler

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.dataloader import LatentDiffusionDataLoaderBuilder
from nvgenerate.adapter.model_builder import MonaiModelFactory
from nvgenerate.adapter.output import DiffusionTrainingCheckpointWriter
from nvgenerate.adapter.runtime import DistributedRuntime, LoggerConfigurator
from nvgenerate.adapter.training_models import DiffusionTrainingModelLoader
from nvgenerate.training.optimization import DiffusionOptimizationFactory, LatentScaleFactorCalculator
from nvgenerate.training.trainer import LatentDiffusionEpochTrainer

DIFFUSION_TRAINING_PATH_KEYS = (
    "model_dir",
    "embedding_base_dir",
    "json_data_list",
    "data_base_dir",
    "modality_mapping_path",
    "existing_ckpt_filepath",
    "trained_autoencoder_path",
)


class DiffusionTrainingCommand:
    """Parse CLI arguments and run latent diffusion UNet training."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(description="Diffusion Model Training")
        parser.add_argument(
            "-e",
            "--env_config_path",
            type=str,
            default="./configs/environment_maisi_diff_model.json",
            help="Path to environment configuration file",
        )
        parser.add_argument(
            "-c",
            "--model_config_path",
            type=str,
            default="./configs/config_maisi_diff_model.json",
            help="Path to model training/inference configuration",
        )
        parser.add_argument("-t", "--model_def_path", type=str, default="./configs/config_maisi.json", help="Path to model definition file")
        parser.add_argument("-g", "--num_gpus", type=int, default=1, help="Number of GPUs to use for training")
        parser.add_argument("--no_amp", dest="amp", action="store_false", help="Disable automatic mixed precision training")

        args = parser.parse_args(argv)
        self.diff_model_train(args.env_config_path, args.model_config_path, args.model_def_path, args.num_gpus, args.amp)

    def diff_model_train(self, env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int, amp: bool = True) -> None:
        """Train the latent diffusion UNet as configured by the three JSON files."""
        env_path = self.layout.resolve(env_config_path)
        model_path = self.layout.resolve(model_config_path)
        def_path = self.layout.resolve(model_def_path)
        args = self.config_loader.load(env_path, model_path, def_path)
        self.layout.resolve_attributes(args, DIFFUSION_TRAINING_PATH_KEYS)

        local_rank, world_size, device = DistributedRuntime().initialize(num_gpus)
        logger = LoggerConfigurator().configure("training")

        logger.info(f"Using {device} of {world_size}")

        if local_rank == 0:
            logger.info(f"[config] ckpt_folder -> {args.model_dir}.")
            logger.info(f"[config] data_root -> {args.embedding_base_dir}.")
            logger.info(f"[config] data_list -> {args.json_data_list}.")
            logger.info(f"[config] lr -> {args.diffusion_unet_train['lr']}.")
            logger.info(f"[config] num_epochs -> {args.diffusion_unet_train['n_epochs']}.")
            logger.info(f"[config] num_train_timesteps -> {args.noise_scheduler['num_train_timesteps']}.")

            Path(args.model_dir).mkdir(parents=True, exist_ok=True)

        unet = DiffusionTrainingModelLoader(args, device, logger).load_unet()
        noise_scheduler = MonaiModelFactory(args).define_instance("noise_scheduler")
        include_body_region = unet.include_top_region_index_input
        include_modality = unet.num_class_embeds is not None
        if include_modality:
            args.modality_mapping = self.config_loader.read(args.modality_mapping_path)
        else:
            args.modality_mapping = None

        builder = LatentDiffusionDataLoaderBuilder()
        filenames_train = builder.load_filenames(args.json_data_list)
        if local_rank == 0:
            logger.info(f"num_files_train: {len(filenames_train)}")

        train_files = builder.collect_files(
            filenames_train,
            args.embedding_base_dir,
            include_body_region=include_body_region,
            include_modality=include_modality,
        )
        if dist.is_initialized():
            train_files = partition_dataset(data=train_files, shuffle=True, num_partitions=dist.get_world_size(), even_divisible=True)[local_rank]

        train_loader = builder.build(
            train_files,
            device,
            args.diffusion_unet_train["cache_rate"],
            batch_size=args.diffusion_unet_train["batch_size"],
            include_body_region=include_body_region,
            include_modality=include_modality,
            modality_mapping=args.modality_mapping,
        )

        scale_factor = LatentScaleFactorCalculator().calculate(train_loader, device, logger)
        optimization_factory = DiffusionOptimizationFactory()
        optimizer = optimization_factory.create_optimizer(unet, args.diffusion_unet_train["lr"])

        total_steps = (args.diffusion_unet_train["n_epochs"] * len(train_loader.dataset)) / args.diffusion_unet_train["batch_size"]
        lr_scheduler = optimization_factory.create_lr_scheduler(optimizer, total_steps)
        scaler = GradScaler("cuda")

        torch.set_float32_matmul_precision("highest")
        logger.info("torch.set_float32_matmul_precision -> highest.")

        trainer = LatentDiffusionEpochTrainer(
            unet,
            train_loader,
            optimizer,
            lr_scheduler,
            scaler,
            scale_factor,
            noise_scheduler,
            device,
            logger,
        )
        checkpoint_writer = DiffusionTrainingCheckpointWriter(args.model_dir, args.model_filename)

        for epoch in range(args.diffusion_unet_train["n_epochs"]):
            loss_torch = trainer.train_epoch(
                epoch,
                local_rank,
                args.noise_scheduler["num_train_timesteps"],
                amp=amp,
            )

            loss_torch = loss_torch.tolist()
            if torch.cuda.device_count() == 1 or local_rank == 0:
                loss_torch_epoch = loss_torch[0] / loss_torch[1]
                logger.info(f"epoch {epoch + 1} average loss: {loss_torch_epoch:.4f}.")

                checkpoint_writer.save(
                    epoch,
                    unet,
                    loss_torch_epoch,
                    args.noise_scheduler["num_train_timesteps"],
                    scale_factor,
                )

        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-train-diffusion``."""
    DiffusionTrainingCommand().run(argv)


if __name__ == "__main__":
    main()
