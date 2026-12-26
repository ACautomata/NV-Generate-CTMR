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

from argparse import Namespace
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from monai.networks.utils import copy_model_state

from nvgenerate.adapter.model_builder import MonaiModelFactory


@dataclass
class ImageInferenceModels:
    """Image-side networks and scheduler loaded from disk."""

    autoencoder: Any
    diffusion_unet: Any
    controlnet: Any
    scale_factor: Any
    noise_scheduler: Any


@dataclass
class MaskInferenceModels:
    """Mask-side networks and scheduler loaded from disk."""

    autoencoder: Any
    diffusion_unet: Any
    scale_factor: Any
    noise_scheduler: Any


class ModelDeviceMover:
    """Move inference models between devices and release cached CUDA blocks when offloading."""

    def move(self, models: Iterable[torch.nn.Module], device: torch.device | str) -> None:
        """Move every model to ``device`` and clear CUDA cache when moving to CPU."""
        for model in models:
            model.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()


class InferenceModelLoader:
    """Load image, mask or paired inference networks from checkpoints with optional low-VRAM staging.

    When ``low_vram`` is true weights are loaded on CPU; callers move each network to the
    inference device only for the stage that needs it.
    """

    def __init__(self, args: Namespace, device: torch.device, low_vram: bool = False) -> None:
        self.args = args
        self.device = device
        self.low_vram = low_vram
        self.model_factory = MonaiModelFactory(args)

    @property
    def model_device(self) -> torch.device:
        """Device where checkpoints are initially loaded."""
        return torch.device("cpu") if self.low_vram else self.device

    def load_image_models(self) -> ImageInferenceModels:
        """Load the image AE, image DM, ControlNet and image noise scheduler.

        Requires config keys: ``trained_autoencoder_path``, ``trained_diffusion_path``,
        ``trained_controlnet_path`` plus ``autoencoder_def``, ``diffusion_unet_def``,
        ``controlnet_def`` and ``noise_scheduler``.
        """
        model_device = self.model_device
        autoencoder = self.model_factory.define_instance("autoencoder_def").to(model_device)
        ckpt = torch.load(self.args.trained_autoencoder_path, map_location=model_device, weights_only=False)
        if "unet_state_dict" in ckpt:
            ckpt = ckpt["unet_state_dict"]
        autoencoder.load_state_dict(ckpt)
        del ckpt

        diffusion_unet = self.model_factory.define_instance("diffusion_unet_def").to(model_device)
        ckpt_dm = torch.load(self.args.trained_diffusion_path, map_location=model_device, weights_only=False)
        diffusion_unet.load_state_dict(ckpt_dm["unet_state_dict"], strict=False)
        scale_factor = ckpt_dm["scale_factor"].to(model_device)
        del ckpt_dm

        controlnet = self.model_factory.define_instance("controlnet_def").to(model_device)
        ckpt_cn = torch.load(self.args.trained_controlnet_path, map_location=model_device, weights_only=False)
        copy_model_state(controlnet, diffusion_unet.state_dict())
        controlnet.load_state_dict(ckpt_cn["controlnet_state_dict"], strict=False)
        del ckpt_cn

        noise_scheduler = self.model_factory.define_instance("noise_scheduler")

        autoencoder.eval()
        diffusion_unet.eval()
        controlnet.eval()
        return ImageInferenceModels(
            autoencoder=autoencoder,
            diffusion_unet=diffusion_unet,
            controlnet=controlnet,
            scale_factor=scale_factor,
            noise_scheduler=noise_scheduler,
        )

    def load_mask_models(self) -> MaskInferenceModels:
        """Load the mask AE, mask DM and mask noise scheduler.

        Requires config keys: ``trained_mask_generation_autoencoder_path``,
        ``trained_mask_generation_diffusion_path``, ``mask_generation_autoencoder_def``,
        ``mask_generation_diffusion_def`` and ``mask_generation_noise_scheduler``.
        """
        model_device = self.model_device
        mask_autoencoder = self.model_factory.define_instance("mask_generation_autoencoder_def").to(model_device)
        ckpt_mae = torch.load(self.args.trained_mask_generation_autoencoder_path, map_location=model_device, weights_only=True)
        mask_autoencoder.load_state_dict(ckpt_mae)
        del ckpt_mae

        mask_diffusion_unet = self.model_factory.define_instance("mask_generation_diffusion_def").to(model_device)
        # Legacy paired inference (scripts/inference.py) loaded this checkpoint with
        # weights_only=False; keep that so checkpoints carrying non-tensor metadata still load.
        ckpt_mdm = torch.load(self.args.trained_mask_generation_diffusion_path, map_location=model_device, weights_only=False)
        mask_diffusion_unet.load_state_dict(ckpt_mdm["unet_state_dict"])
        mask_scale_factor = ckpt_mdm["scale_factor"].to(model_device)
        del ckpt_mdm

        mask_noise_scheduler = self.model_factory.define_instance("mask_generation_noise_scheduler")

        mask_autoencoder.eval()
        mask_diffusion_unet.eval()
        return MaskInferenceModels(
            autoencoder=mask_autoencoder,
            diffusion_unet=mask_diffusion_unet,
            scale_factor=mask_scale_factor,
            noise_scheduler=mask_noise_scheduler,
        )

    def load_paired_inference_models(self) -> dict[str, Any]:
        """Load all image-side and mask-side networks for paired image+mask inference.

        Returns a dict whose keys match the keyword arguments of ``LDMSampler``.
        """
        image = self.load_image_models()
        mask = self.load_mask_models()
        return {
            "autoencoder": image.autoencoder,
            "diffusion_unet": image.diffusion_unet,
            "controlnet": image.controlnet,
            "scale_factor": image.scale_factor,
            "noise_scheduler": image.noise_scheduler,
            "mask_generation_autoencoder": mask.autoencoder,
            "mask_generation_diffusion_unet": mask.diffusion_unet,
            "mask_generation_scale_factor": mask.scale_factor,
            "mask_generation_noise_scheduler": mask.noise_scheduler,
            "low_vram": self.low_vram,
        }
