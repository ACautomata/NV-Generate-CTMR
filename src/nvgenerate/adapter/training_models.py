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

"""Checkpoint loading for unconditional image inference and diffusion/ControlNet training."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from monai.networks.utils import copy_model_state
from torch.nn.parallel import DistributedDataParallel

from nvgenerate.adapter.model_builder import MonaiModelFactory


@dataclass
class DiffusionInferenceModels:
    """Image autoencoder, diffusion UNet, scale factor and noise scheduler for mask-free inference."""

    autoencoder: Any
    diffusion_unet: Any
    scale_factor: Any
    noise_scheduler: Any


@dataclass
class ControlNetTrainingModels:
    """Frozen diffusion UNet, trainable ControlNet, scale factor and conditioning flags."""

    unet: Any
    controlnet: Any
    scale_factor: Any
    include_body_region: bool
    include_modality: bool


class ImageDiffusionModelLoader:
    """Load the image autoencoder and diffusion UNet used by mask-free image inference."""

    def __init__(self, args, device: torch.device, logger: logging.Logger | None = None) -> None:
        self.args = args
        self.device = device
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.model_factory = MonaiModelFactory(args)

    def load(self, low_vram: bool = False) -> DiffusionInferenceModels:
        """Load ``trained_autoencoder_path`` and ``model_dir/model_filename`` checkpoints."""
        args = self.args
        model_device = torch.device("cpu") if low_vram else self.device
        autoencoder = self.model_factory.define_instance("autoencoder_def").to(model_device)
        checkpoint_autoencoder = torch.load(args.trained_autoencoder_path, map_location=model_device, weights_only=False)
        if "unet_state_dict" in checkpoint_autoencoder.keys():
            checkpoint_autoencoder = checkpoint_autoencoder["unet_state_dict"]
        autoencoder.load_state_dict(checkpoint_autoencoder)
        del checkpoint_autoencoder
        self.logger.info(f"checkpoints {args.trained_autoencoder_path} loaded.")

        unet = self.model_factory.define_instance("diffusion_unet_def").to(model_device)
        checkpoint = torch.load(f"{args.model_dir}/{args.model_filename}", map_location=model_device, weights_only=False)
        unet.load_state_dict(checkpoint["unet_state_dict"], strict=False)
        self.logger.info(f"checkpoints {args.model_dir}/{args.model_filename} loaded.")

        scale_factor = checkpoint["scale_factor"].to(model_device)
        del checkpoint
        self.logger.info(f"scale_factor -> {scale_factor}.")
        noise_scheduler = self.model_factory.define_instance("noise_scheduler")
        return DiffusionInferenceModels(
            autoencoder=autoencoder,
            diffusion_unet=unet,
            scale_factor=scale_factor,
            noise_scheduler=noise_scheduler,
        )


class AutoencoderCheckpointLoader:
    """Load the autoencoder checkpoint used to encode training images into latents."""

    def __init__(self, args) -> None:
        self.args = args
        self.model_factory = MonaiModelFactory(args)

    def load(self, device: torch.device) -> torch.nn.Module:
        """Instantiate ``autoencoder_def`` and load ``trained_autoencoder_path`` weights."""
        autoencoder = self.model_factory.define_instance("autoencoder_def").to(device)
        checkpoint_autoencoder = torch.load(self.args.trained_autoencoder_path, weights_only=False)
        if "unet_state_dict" in checkpoint_autoencoder.keys():
            checkpoint_autoencoder = checkpoint_autoencoder["unet_state_dict"]
        autoencoder.load_state_dict(checkpoint_autoencoder)
        return autoencoder


class DiffusionTrainingModelLoader:
    """Load the diffusion UNet for latent diffusion training (single-GPU or DDP)."""

    def __init__(self, args, device: torch.device, logger: logging.Logger | None = None) -> None:
        self.args = args
        self.device = device
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.model_factory = MonaiModelFactory(args)

    def load_unet(self) -> torch.nn.Module:
        """Build the UNet, convert batch norm, wrap in DDP when initialized and load ``existing_ckpt_filepath``."""
        unet = self.model_factory.define_instance("diffusion_unet_def").to(self.device)
        unet = torch.nn.SyncBatchNorm.convert_sync_batchnorm(unet)

        if dist.is_initialized():
            unet = DistributedDataParallel(unet, device_ids=[self.device], find_unused_parameters=True)

        if self.args.existing_ckpt_filepath is None:
            self.logger.info("Training from scratch.")
        else:
            checkpoint_unet = torch.load(f"{self.args.existing_ckpt_filepath}", map_location=self.device, weights_only=False)

            if dist.is_initialized():
                unet.module.load_state_dict(checkpoint_unet["unet_state_dict"], strict=False)
            else:
                unet.load_state_dict(checkpoint_unet["unet_state_dict"], strict=False)
            self.logger.info(f"Pretrained checkpoint {self.args.existing_ckpt_filepath} loaded.")

        return unet


class ControlNetTrainingModelLoader:
    """Load the frozen diffusion UNet and the trainable ControlNet for ControlNet training."""

    def __init__(self, args, device: torch.device, logger: logging.Logger | None = None) -> None:
        self.args = args
        self.device = device
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.model_factory = MonaiModelFactory(args)

    def load(self, env_config_path: str | None = None) -> ControlNetTrainingModels:
        """Load the diffusion UNet checkpoint, copy weights into ControlNet and freeze the UNet."""
        args = self.args
        device = self.device
        logger = self.logger

        unet = self.model_factory.define_instance("diffusion_unet_def").to(device)
        include_body_region = unet.include_top_region_index_input
        include_modality = unet.num_class_embeds is not None

        # load trained diffusion model
        if args.trained_diffusion_path is not None:
            if not os.path.exists(args.trained_diffusion_path):
                raise ValueError(f"Please download the trained diffusion unet checkpoint to {args.trained_diffusion_path}.")
            diffusion_model_ckpt = torch.load(args.trained_diffusion_path, map_location=device, weights_only=False)
            unet.load_state_dict(diffusion_model_ckpt["unet_state_dict"], strict=False)
            # load scale factor from diffusion model checkpoint
            scale_factor = diffusion_model_ckpt["scale_factor"]
            logger.info(f"Load trained diffusion model from {args.trained_diffusion_path}.")
            logger.info(f"loaded scale_factor from diffusion model ckpt -> {scale_factor}.")
        else:
            raise ValueError(f"'trained_diffusion_path' in {env_config_path} cannot be null.")

        # define ControlNet
        controlnet = self.model_factory.define_instance("controlnet_def").to(device)
        # copy weights from the DM to the controlnet
        copy_model_state(controlnet, unet.state_dict())
        # load trained controlnet model if it is provided
        if args.existing_ckpt_filepath is not None:
            if not os.path.exists(args.existing_ckpt_filepath):
                raise ValueError("Please download the trained ControlNet checkpoint.")
            controlnet.load_state_dict(torch.load(args.existing_ckpt_filepath, map_location=device, weights_only=False)["controlnet_state_dict"])
            logger.info(f"load trained controlnet model from {args.existing_ckpt_filepath}")
        else:
            logger.info("train controlnet model from scratch.")
        # we freeze the parameters of the diffusion model.
        for parameter in unet.parameters():
            parameter.requires_grad = False

        return ControlNetTrainingModels(
            unet=unet,
            controlnet=controlnet,
            scale_factor=scale_factor,
            include_body_region=include_body_region,
            include_modality=include_modality,
        )
