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

"""CLI entry point for ControlNet training (single GPU or DDP via torchrun)."""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from monai.utils import RankFilter
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.dataloader import ControlNetDataLoaderBuilder
from nvgenerate.adapter.model_builder import MonaiModelFactory
from nvgenerate.adapter.output import ControlNetCheckpointWriter
from nvgenerate.adapter.runtime import DistributedRuntime
from nvgenerate.adapter.training_models import ControlNetTrainingModelLoader
from nvgenerate.controlnet.training import (
    ControlNetForwardPass,
    ControlNetLossCalculator,
    ControlNetTrainingSettingsLoader,
    RegionOfInterestRemover,
)

CONTROLNET_PATH_KEYS = (
    "model_dir",
    "trained_autoencoder_path",
    "trained_diffusion_path",
    "existing_ckpt_filepath",
    "data_base_dir",
    "json_data_list",
    "modality_mapping_path",
    "tfevent_path",
    "output_dir",
)


class ControlNetTrainingCommand:
    """Parse CLI arguments and run ControlNet training."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> None:
        parser = argparse.ArgumentParser(description="ControlNet Model Training")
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

        args = parser.parse_args(argv)
        self.train_controlnet(args.env_config_path, args.model_config_path, args.model_def_path, args.num_gpus)

    def train_controlnet(self, env_config_path: str, model_config_path: str, model_def_path: str, num_gpus: int) -> None:
        """Train the ControlNet as configured by the three JSON files."""
        # Step 0: configuration
        logger = logging.getLogger("maisi.controlnet.training")
        # whether to use distributed data parallel
        use_ddp = num_gpus > 1
        if use_ddp:
            rank = int(os.environ["LOCAL_RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            device = DistributedRuntime().setup_process_group(rank, world_size)
            logger.addFilter(RankFilter())
        else:
            rank = 0
            world_size = 1
            device = torch.device(f"cuda:{rank}")

        torch.cuda.set_device(device)
        logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
        logger.info(f"World_size: {world_size}")

        env_path = self.layout.resolve(env_config_path)
        model_path = self.layout.resolve(model_config_path)
        def_path = self.layout.resolve(model_def_path)
        args = self.config_loader.load(env_path, model_path, def_path)
        self.layout.resolve_attributes(args, CONTROLNET_PATH_KEYS)

        settings = ControlNetTrainingSettingsLoader().load(args.controlnet_train, str(model_path))
        args.use_region_contrasive_loss = settings.use_region_contrasive_loss

        logger.info(f"use_region_contrasive_loss: {args.use_region_contrasive_loss}")
        if args.use_region_contrasive_loss:
            logger.warning(f"User sets 'use_region_contrasive_loss' as true in {model_path}.")
            logger.warning("********************")
            logger.warning(
                "Please check RegionOfInterestRemover in nvgenerate.controlnet.training to ensure ROI is removed as intended; "
                "default logic will not match your requirement."
            )
            logger.warning("********************")

        # initialize tensorboard writer
        tensorboard_writer = None
        if rank == 0:
            tensorboard_path = os.path.join(args.tfevent_path, args.exp_name)
            Path(tensorboard_path).mkdir(parents=True, exist_ok=True)
            tensorboard_writer = SummaryWriter(tensorboard_path)

        # Step 2: define diffusion model and controlnet
        models = ControlNetTrainingModelLoader(args, device, logger).load(env_config_path=str(env_path))
        unet = models.unet
        controlnet = models.controlnet
        scale_factor = models.scale_factor
        include_body_region = models.include_body_region
        include_modality = models.include_modality
        noise_scheduler = MonaiModelFactory(args).define_instance("noise_scheduler")

        if use_ddp:
            controlnet = DistributedDataParallel(controlnet, device_ids=[device], output_device=rank, find_unused_parameters=True)

        # set data loader
        if include_modality:
            modality_mapping_path = args.modality_mapping_path
            if modality_mapping_path is not None:
                if not os.path.exists(modality_mapping_path):
                    raise ValueError(f"Please check if {modality_mapping_path} exist.")
            else:
                raise ValueError(f"'modality_mapping_path' in {env_path} cannot be null")
            args.modality_mapping = self.config_loader.read(modality_mapping_path)
        else:
            args.modality_mapping = None

        train_loader, _ = ControlNetDataLoaderBuilder().build(
            json_data_list=args.json_data_list,
            data_base_dir=args.data_base_dir,
            rank=rank,
            world_size=world_size,
            batch_size=settings.batch_size,
            cache_rate=settings.cache_rate,
            fold=settings.fold,
            modality_mapping=args.modality_mapping,
        )

        # Step 3: training config
        optimizer = torch.optim.AdamW(params=controlnet.parameters(), lr=settings.lr)
        total_steps = (settings.n_epochs * len(train_loader.dataset)) / settings.batch_size
        logger.info(f"total number of training steps: {total_steps}.")

        lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)

        # Step 4: training
        n_epochs = settings.n_epochs
        scaler = GradScaler("cuda")
        total_step = 0
        best_loss = 1e4

        if settings.weighted_loss > 1.0:
            logger.info(f"apply weighted loss = {settings.weighted_loss} on labels: {settings.weighted_loss_label}")

        controlnet.train()
        unet.eval()
        prev_time = time.time()
        forward_pass = ControlNetForwardPass(noise_scheduler, controlnet, unet)
        roi_remover = RegionOfInterestRemover()
        loss_calculator = ControlNetLossCalculator(noise_scheduler, forward_pass, roi_remover, settings)
        checkpoint_writer = ControlNetCheckpointWriter(args.model_dir, args.exp_name)

        for epoch in range(n_epochs):
            epoch_loss_ = 0
            for step, batch in enumerate(train_loader):
                # get image embedding and label mask and scale image embedding by the provided scale_factor
                images = batch["image"].to(device) * scale_factor
                labels = batch["label"].to(device)
                if labels.shape[1] != 1:
                    raise ValueError(f"We expect labels with shape [B,1,X,Y,Z], yet got {labels.shape}")
                # get corresponding conditions
                spacing_tensor = batch["spacing"].to(device)
                top_region_index_tensor = None
                bottom_region_index_tensor = None
                modality_tensor = None
                if include_body_region:
                    top_region_index_tensor = batch["top_region_index"].to(device)
                    bottom_region_index_tensor = batch["bottom_region_index"].to(device)
                # We trained with only CT in this version
                if include_modality:
                    modality_tensor = batch["modality"].to(device)

                optimizer.zero_grad(set_to_none=True)

                loss = loss_calculator.compute(
                    images,
                    labels,
                    spacing_tensor,
                    modality_tensor,
                    top_region_index_tensor,
                    bottom_region_index_tensor,
                    device,
                    logger,
                )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                lr_scheduler.step()
                total_step += 1

                if rank == 0:
                    # write train loss for each batch into tensorboard
                    tensorboard_writer.add_scalar("train/train_controlnet_loss_iter", loss.detach().cpu().item(), total_step)
                    batches_done = step + 1
                    batches_left = len(train_loader) - batches_done
                    time_left = timedelta(seconds=batches_left * (time.time() - prev_time))
                    prev_time = time.time()
                    logger.info(
                        f"\r[Epoch {epoch + 1}/{n_epochs}] [Batch {step + 1}/{len(train_loader)}] "
                        f"[LR: {lr_scheduler.get_last_lr()[0]:.8f}] [loss: {loss.detach().cpu().item():.4f}] ETA: {time_left} "
                    )
                epoch_loss_ += loss.detach()

            epoch_loss = epoch_loss_ / (step + 1)

            if use_ddp:
                dist.barrier()
                dist.all_reduce(epoch_loss, op=torch.distributed.ReduceOp.AVG)

            if rank == 0:
                tensorboard_writer.add_scalar("train/train_controlnet_loss_epoch", epoch_loss.cpu().item(), total_step)
                # save controlnet only on master GPU (rank 0)
                controlnet_state_dict = controlnet.module.state_dict() if world_size > 1 else controlnet.state_dict()
                checkpoint_writer.save_current(epoch, epoch_loss, controlnet_state_dict)
                logger.info(f"Save trained model to {args.model_dir}/{args.exp_name}_current.pt")

                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    logger.info(f"best loss -> {best_loss}.")
                    checkpoint_writer.save_best(epoch, best_loss, controlnet_state_dict)
                    logger.info(f"Save trained model to {args.model_dir}/{args.exp_name}_best.pt")

            torch.cuda.empty_cache()
        if use_ddp:
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-train-controlnet``."""
    ControlNetTrainingCommand().run(argv)


if __name__ == "__main__":
    main()
