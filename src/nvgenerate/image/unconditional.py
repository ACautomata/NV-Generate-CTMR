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

"""Unconditional (mask-free) image diffusion inference: conditioning packing and denoising loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from monai.inferers.inferer import SlidingWindowInferer
from monai.networks.schedulers import RFlowScheduler
from tqdm import tqdm

from nvgenerate.image.decoding import ReconModel
from nvgenerate.image.inference import DynamicInferrer


@dataclass
class UnconditionalConditioning:
    """Half-precision per-sample conditioning tensors for the image diffusion model."""

    top_region_index: torch.Tensor
    bottom_region_index: torch.Tensor
    spacing: torch.Tensor
    modality: torch.Tensor


class UnconditionalConditioningPreparer:
    """Pack the scalar lists of ``diffusion_unet_inference`` config into conditioning tensors."""

    def prepare(self, inference_config: dict, device: torch.device) -> UnconditionalConditioning:
        """Scale spacing/body-region lists by 1e2, cast to half and wrap in batch tensors."""
        top_region_index_tensor = np.array(inference_config["top_region_index"]).astype(float) * 1e2
        bottom_region_index_tensor = np.array(inference_config["bottom_region_index"]).astype(float) * 1e2
        spacing_tensor = np.array(inference_config["spacing"]).astype(float) * 1e2

        top_region_index = torch.from_numpy(top_region_index_tensor[np.newaxis, :]).half().to(device)
        bottom_region_index = torch.from_numpy(bottom_region_index_tensor[np.newaxis, :]).half().to(device)
        spacing = torch.from_numpy(spacing_tensor[np.newaxis, :]).half().to(device)
        modality = inference_config["modality"] * torch.ones((len(spacing)), dtype=torch.long).to(device)
        return UnconditionalConditioning(
            top_region_index=top_region_index,
            bottom_region_index=bottom_region_index,
            spacing=spacing,
            modality=modality,
        )


class UnconditionalImageDiffusionSampler:
    """Run the image-DM denoising loop without a ControlNet and decode the latent to an image."""

    def __init__(self, autoencoder, diffusion_unet, noise_scheduler, scale_factor, device: torch.device) -> None:
        self.autoencoder = autoencoder
        self.diffusion_unet = diffusion_unet
        self.noise_scheduler = noise_scheduler
        self.scale_factor = scale_factor
        self.device = device

    def sample(
        self,
        conditioning: UnconditionalConditioning,
        latent_shape: tuple[int, ...],
        num_inference_steps: int,
        cfg_guidance_scale: float,
        logger: logging.Logger,
        sliding_window_roi_size: tuple[int, int, int] = (80, 80, 80),
        sliding_window_overlap: float = 0.4,
        low_vram: bool = False,
    ) -> np.ndarray:
        """Generate one synthetic image and map it to the modality intensity range (int16)."""
        device = self.device
        include_body_region = self.diffusion_unet.include_top_region_index_input
        include_modality = self.diffusion_unet.num_class_embeds is not None

        noise = torch.randn((1, *latent_shape), device=device)
        logger.info(f"noise: {noise.device}, {noise.dtype}, {type(noise)}")

        image = noise
        if isinstance(self.noise_scheduler, RFlowScheduler):
            self.noise_scheduler.set_timesteps(
                num_inference_steps=num_inference_steps,
                input_img_size_numel=torch.prod(torch.tensor(noise.shape[2:])),
            )
        else:
            self.noise_scheduler.set_timesteps(num_inference_steps=num_inference_steps)

        if low_vram:
            self._move_models((self.diffusion_unet,), device)
        self.autoencoder.eval()
        self.diffusion_unet.eval()

        all_timesteps = self.noise_scheduler.timesteps
        all_next_timesteps = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))
        progress_bar = tqdm(
            zip(all_timesteps, all_next_timesteps),
            total=min(len(all_timesteps), len(all_next_timesteps)),
        )

        with torch.amp.autocast("cuda", enabled=True):
            for t, next_t in progress_bar:
                unet_inputs = {
                    "x": image,
                    "timesteps": torch.Tensor((t,)).to(device),
                    "spacing_tensor": conditioning.spacing,
                }

                if include_body_region:
                    unet_inputs.update(
                        {
                            "top_region_index_tensor": conditioning.top_region_index,
                            "bottom_region_index_tensor": conditioning.bottom_region_index,
                        }
                    )

                if include_modality:
                    unet_inputs.update(
                        {
                            "class_labels": conditioning.modality,
                        }
                    )

                if cfg_guidance_scale > 0:
                    for key in unet_inputs.keys():
                        if key != "class_labels":
                            unet_inputs[key] = torch.cat([unet_inputs[key]] * 2)
                        else:
                            unet_inputs[key] = torch.cat([unet_inputs[key], torch.zeros_like(conditioning.modality)])
                if cfg_guidance_scale == 0:
                    model_output = self.diffusion_unet(**unet_inputs)
                else:
                    model_t, model_uncond = self.diffusion_unet(**unet_inputs).chunk(2)
                    model_output = model_uncond + cfg_guidance_scale * (model_t - model_uncond)

                if not isinstance(self.noise_scheduler, RFlowScheduler):
                    image, _ = self.noise_scheduler.step(model_output, t, image)
                else:
                    image, _ = self.noise_scheduler.step(model_output, t, image, next_t)

            inferer = SlidingWindowInferer(
                roi_size=list(sliding_window_roi_size),
                sw_batch_size=1,
                progress=True,
                mode="gaussian",
                overlap=sliding_window_overlap,
                sw_device=device,
                device=device,
            )
            if low_vram:
                self._move_models((self.diffusion_unet,), torch.device("cpu"))
                self._move_models((self.autoencoder,), device)
            scale_factor = self.scale_factor
            if isinstance(scale_factor, torch.Tensor):
                scale_factor = scale_factor.to(device)
            recon_model = ReconModel(autoencoder=self.autoencoder, scale_factor=scale_factor).to(device)
            synthetic_images = DynamicInferrer().infer(inferer, recon_model, image)
            data = synthetic_images.squeeze().cpu().detach().numpy()
            modality = int(conditioning.modality.cpu().item())
            if modality >= 8:
                a_min, a_max, b_min, b_max = 0, 1000, 0, 1  # MR
                data = (data - b_min) / (b_max - b_min) * (a_max - a_min) + a_min
                data = np.clip(data, a_min, None)
            else:
                a_min, a_max, b_min, b_max = -1000, 1000, 0, 1  # CT
                data = (data - b_min) / (b_max - b_min) * (a_max - a_min) + a_min
                data = np.clip(data, a_min, a_max)
            return np.int16(data)

    def _move_models(self, models, device: torch.device | str) -> None:
        for model in models:
            model.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
