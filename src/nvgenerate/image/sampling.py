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

import gc
import logging
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from monai.inferers.inferer import SlidingWindowInferer
from monai.networks.schedulers import DDPMScheduler, RFlowScheduler
from tqdm import tqdm

from nvgenerate.image.decoding import ReconModel
from nvgenerate.image.inference import DynamicInferrer
from nvgenerate.image.noise import NoiseLatentInitializer


@dataclass
class ControlNetConditioning:
    """Pre-prepared per-sample conditioning tensors for ControlNet-conditioned image DM sampling."""

    controlnet_cond: torch.Tensor
    spacing: torch.Tensor
    top_region_index: torch.Tensor | None = None
    bottom_region_index: torch.Tensor | None = None
    modality: torch.Tensor | None = None
    controlnet_uncond: torch.Tensor | None = None


class ControlNetImageDiffusionSampler:
    """Run the ControlNet-conditioned image-DM denoising loop plus autoencoder decode.

    Conditioning-modality-agnostic: the caller supplies a pre-prepared
    ``controlnet_cond`` tensor (and optionally ``controlnet_uncond`` for
    classifier-free guidance). The mask-conditioned wrapper lives in the
    inference workflow; future ControlNet variants trained on other conditioning
    modalities can reuse this core.
    """

    def __init__(
        self,
        autoencoder,
        diffusion_unet,
        controlnet,
        noise_scheduler,
        scale_factor,
        device: torch.device,
    ) -> None:
        self.autoencoder = autoencoder
        self.diffusion_unet = diffusion_unet
        self.controlnet = controlnet
        self.noise_scheduler = noise_scheduler
        self.scale_factor = scale_factor
        self.device = device

    def sample(
        self,
        conditioning: ControlNetConditioning,
        latent_shape: tuple[int, ...],
        noise_factor: float,
        num_inference_steps: int = 1000,
        autoencoder_sliding_window_infer_size: tuple[int, int, int] = (96, 96, 96),
        autoencoder_sliding_window_infer_overlap: float = 0.6667,
        cfg_guidance_scale: float = 0.0,
        low_vram: bool = False,
    ) -> torch.Tensor:
        """Generate a synthetic image from the conditioning tensors and decode it.

        Args:
            conditioning: ControlNet conditioning (and optional unconditional counterpart).
            latent_shape: ``(C_latent, H_lat, W_lat, D_lat)``.
            noise_factor: Multiplier on the initial noise (typically 1.0).
            num_inference_steps: RFlow -> 30; DDPM -> 1000 (required).
            autoencoder_sliding_window_infer_size: AE-decode sliding window size.
            autoencoder_sliding_window_infer_overlap: AE-decode sliding window overlap.
            cfg_guidance_scale: Classifier-free guidance scale; 0 disables CFG.
            low_vram: Move networks to ``device`` only for their inference stage.

        Returns:
            Synthetic image in HU/MR intensity range, shape ``(B, 1, H_out, W_out, D_out)`` on CPU.
        """
        if cfg_guidance_scale > 0 and conditioning.controlnet_uncond is None:
            raise ValueError(
                "cfg_guidance_scale > 0 requires controlnet_uncond_tensor "
                "(caller must supply a modality-appropriate unconditional "
                "ControlNet conditioning tensor)."
            )

        modality_tensor = conditioning.modality
        if modality_tensor is not None and modality_tensor <= 7:
            # CT image intensity range
            a_min, a_max = -1000, 1000
        else:
            # MRI image intensity range
            a_min, a_max = 0, 1000
        # autoencoder output intensity range
        b_min, b_max = 0.0, 1.0

        include_body_region = self.diffusion_unet.include_top_region_index_input
        include_modality = self.diffusion_unet.num_class_embeds is not None

        if low_vram:
            self._move_models((self.diffusion_unet, self.controlnet), self.device)

        with torch.no_grad(), torch.amp.autocast("cuda"):
            latents = self._generate_latents(
                conditioning=conditioning,
                latent_shape=latent_shape,
                noise_factor=noise_factor,
                num_inference_steps=num_inference_steps,
                cfg_guidance_scale=cfg_guidance_scale,
                include_body_region=include_body_region,
                include_modality=include_modality,
                low_vram=low_vram,
            )
            synthetic_images = self._decode_latents(
                latents=latents,
                modality_tensor=modality_tensor,
                sliding_window_size=autoencoder_sliding_window_infer_size,
                sliding_window_overlap=autoencoder_sliding_window_infer_overlap,
                low_vram=low_vram,
                a_min=a_min,
                a_max=a_max,
                b_min=b_min,
                b_max=b_max,
            )
        return synthetic_images

    def _generate_latents(
        self,
        conditioning: ControlNetConditioning,
        latent_shape: tuple[int, ...],
        noise_factor: float,
        num_inference_steps: int,
        cfg_guidance_scale: float,
        include_body_region: bool,
        include_modality: bool,
        low_vram: bool,
    ) -> torch.Tensor:
        logging.info("---- Start generating latent features... ----")
        start_time = time.time()

        latents = NoiseLatentInitializer().initialize(latent_shape, self.device) * noise_factor

        if isinstance(self.noise_scheduler, RFlowScheduler):
            self.noise_scheduler.set_timesteps(
                num_inference_steps=num_inference_steps,
                input_img_size_numel=torch.prod(torch.tensor(latents.shape[-3:])),
            )
        else:
            self.noise_scheduler.set_timesteps(num_inference_steps=num_inference_steps)

        if isinstance(self.noise_scheduler, DDPMScheduler) and num_inference_steps < self.noise_scheduler.num_train_timesteps:
            warnings.warn(
                "**************************************************************\n"
                "* WARNING: Image noise_scheduler is a DDPMScheduler.\n"
                "* We expect num_inference_steps = noise_scheduler.num_train_timesteps"
                f" = {self.noise_scheduler.num_train_timesteps}.\n"
                f"* Yet got num_inference_steps = {num_inference_steps}.\n"
                "* The generated image quality is not guaranteed.\n"
                "**************************************************************"
            )

        all_timesteps = self.noise_scheduler.timesteps
        all_next_timesteps = torch.cat((all_timesteps[1:], torch.tensor([0], dtype=all_timesteps.dtype)))
        progress_bar = tqdm(
            zip(all_timesteps, all_next_timesteps),
            total=min(len(all_timesteps), len(all_next_timesteps)),
        )

        for t, next_t in progress_bar:
            controlnet_inputs = self._build_controlnet_inputs(
                latents=latents,
                t=t,
                conditioning=conditioning,
                cfg_guidance_scale=cfg_guidance_scale,
                include_modality=include_modality,
            )
            down_block_res_samples, mid_block_res_sample = self.controlnet(**controlnet_inputs)

            unet_inputs = self._build_unet_inputs(
                latents=latents,
                t=t,
                conditioning=conditioning,
                down_block_res_samples=down_block_res_samples,
                mid_block_res_sample=mid_block_res_sample,
                cfg_guidance_scale=cfg_guidance_scale,
                include_body_region=include_body_region,
                include_modality=include_modality,
            )

            if cfg_guidance_scale == 0:
                model_output = self.diffusion_unet(**unet_inputs)
            else:
                model_t, model_uncond = self.diffusion_unet(**unet_inputs).chunk(2)
                model_output = model_uncond + cfg_guidance_scale * (model_t - model_uncond)

            if not isinstance(self.noise_scheduler, RFlowScheduler):
                latents, _ = self.noise_scheduler.step(model_output, t, latents)
            else:
                latents, _ = self.noise_scheduler.step(model_output, t, latents, next_t)

        end_time = time.time()
        logging.info(f"---- DM/ControlNet Latent features generation time: {end_time - start_time} seconds ----")

        del unet_inputs, controlnet_inputs, model_output, down_block_res_samples, mid_block_res_sample
        gc.collect()
        if low_vram:
            self._move_models((self.diffusion_unet, self.controlnet), torch.device("cpu"))
            self._move_models((self.autoencoder,), self.device)
        else:
            torch.cuda.empty_cache()
        return latents

    def _decode_latents(
        self,
        latents: torch.Tensor,
        modality_tensor: torch.Tensor | None,
        sliding_window_size: tuple[int, int, int],
        sliding_window_overlap: float,
        low_vram: bool,
        a_min: int,
        a_max: int,
        b_min: float,
        b_max: float,
    ) -> torch.Tensor:
        logging.info("---- Start decoding latent features into images... ----")
        start_time = time.time()
        scale_factor = self.scale_factor
        if isinstance(scale_factor, torch.Tensor):
            scale_factor = scale_factor.to(self.device)
        recon_model = ReconModel(autoencoder=self.autoencoder, scale_factor=scale_factor).to(self.device)
        inferer = SlidingWindowInferer(
            roi_size=list(sliding_window_size),
            sw_batch_size=1,
            progress=True,
            mode="gaussian",
            overlap=sliding_window_overlap,
            sw_device=self.device,
            device=torch.device("cpu"),
        )
        synthetic_images = DynamicInferrer().infer(inferer, recon_model, latents)
        # modality_tensor can be scalar (single mask) or shape (B,) (batch infer).
        # Use the first element so a >1-batch boolean tensor doesn't blow up in `if`.
        # All batch items share the same modality in our call sites.
        if modality_tensor is not None and int(modality_tensor.flatten()[0]) <= 7:
            synthetic_images = torch.clip(synthetic_images, b_min, b_max).cpu()
        else:
            synthetic_images = torch.clip(synthetic_images, b_min, None).cpu()
        end_time = time.time()
        logging.info(f"---- Image VAE decoding time: {end_time - start_time} seconds ----")

        # HU range mapping (modality-agnostic post-process)
        synthetic_images = (synthetic_images - b_min) / (b_max - b_min)
        synthetic_images = synthetic_images * (a_max - a_min) + a_min
        if low_vram:
            self._move_models((self.autoencoder,), torch.device("cpu"))
        else:
            torch.cuda.empty_cache()
        return synthetic_images

    def _build_controlnet_inputs(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        conditioning: ControlNetConditioning,
        cfg_guidance_scale: float,
        include_modality: bool,
    ) -> dict[str, Any]:
        controlnet_inputs: dict[str, Any] = {
            "x": latents,
            "timesteps": torch.Tensor((t,)).to(self.device),
            "controlnet_cond": conditioning.controlnet_cond,
        }
        if include_modality:
            controlnet_inputs["class_labels"] = conditioning.modality
        if cfg_guidance_scale > 0:
            for key in list(controlnet_inputs.keys()):
                if key == "class_labels":
                    controlnet_inputs[key] = torch.cat([conditioning.modality, torch.zeros_like(conditioning.modality)])
                elif key == "controlnet_cond":
                    controlnet_inputs[key] = torch.cat([conditioning.controlnet_cond, conditioning.controlnet_uncond])
                else:
                    controlnet_inputs[key] = torch.cat([controlnet_inputs[key]] * 2)
        return controlnet_inputs

    def _build_unet_inputs(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        conditioning: ControlNetConditioning,
        down_block_res_samples: Any,
        mid_block_res_sample: Any,
        cfg_guidance_scale: float,
        include_body_region: bool,
        include_modality: bool,
    ) -> dict[str, Any]:
        unet_inputs: dict[str, Any] = {
            "x": latents,
            "timesteps": torch.Tensor((t,)).to(self.device),
            "spacing_tensor": conditioning.spacing,
            "down_block_additional_residuals": down_block_res_samples,
            "mid_block_additional_residual": mid_block_res_sample,
        }
        if include_body_region:
            unet_inputs.update(
                {
                    "top_region_index_tensor": conditioning.top_region_index,
                    "bottom_region_index_tensor": conditioning.bottom_region_index,
                }
            )
        if include_modality:
            unet_inputs["class_labels"] = conditioning.modality
        if cfg_guidance_scale > 0:
            for key in list(unet_inputs.keys()):
                if key in ("down_block_additional_residuals", "mid_block_additional_residual"):
                    pass
                elif key != "class_labels":
                    unet_inputs[key] = torch.cat([unet_inputs[key]] * 2)
                else:
                    unet_inputs[key] = torch.cat([unet_inputs[key], torch.zeros_like(conditioning.modality)])
        return unet_inputs

    def _move_models(self, models: Iterable[torch.nn.Module], device: torch.device | str) -> None:
        for model in models:
            model.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
