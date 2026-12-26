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

"""
**Mask-conditioned** image-from-mask inference module.

This is the mask-specific wrapper around the modality-agnostic core in
``nvgenerate.image.sampling.ControlNetImageDiffusionSampler``. It does the
mask-specific preprocessing (binarize labels, tumor-free CFG branch) and
post-processing (crop background to the modality floor), while the denoising
loop and AE decode are delegated to the generic ControlNet sampler.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from nvgenerate.controlnet.conditioning import BinaryLabelEncoder
from nvgenerate.image.sampling import ControlNetConditioning, ControlNetImageDiffusionSampler
from nvgenerate.mask.augmentation import TumorRemover


class MaskConditionedImageSampler:
    """Generate a CT/MR image from a 3D label mask via the ControlNet-conditioned image LDM."""

    def __init__(
        self,
        autoencoder,
        diffusion_unet,
        controlnet,
        noise_scheduler,
        scale_factor,
        device,
        label_encoder: BinaryLabelEncoder | None = None,
        tumor_remover: TumorRemover | None = None,
    ) -> None:
        self.device = device
        self.label_encoder = label_encoder if label_encoder is not None else BinaryLabelEncoder()
        self.tumor_remover = tumor_remover if tumor_remover is not None else TumorRemover()
        self.diffusion_sampler = ControlNetImageDiffusionSampler(
            autoencoder=autoencoder,
            diffusion_unet=diffusion_unet,
            controlnet=controlnet,
            noise_scheduler=noise_scheduler,
            scale_factor=scale_factor,
            device=device,
        )
        autoencoder.eval()
        diffusion_unet.eval()
        controlnet.eval()

    def sample(
        self,
        combine_label_or: Tensor,
        spacing_tensor: Tensor,
        latent_shape,
        output_size,
        noise_factor: float,
        top_region_index_tensor: Tensor | None = None,
        bottom_region_index_tensor: Tensor | None = None,
        modality_tensor: Tensor | None = None,
        num_inference_steps: int = 1000,
        autoencoder_sliding_window_infer_size=(96, 96, 96),
        autoencoder_sliding_window_infer_overlap: float = 0.6667,
        cfg_guidance_scale: float = 0.0,
        low_vram: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Generate a CT/MR image from a 3D label mask.

        Pre-processes the mask into ControlNet conditioning (and, when CFG is
        enabled, a tumor-free unconditional counterpart), runs the shared
        ControlNet image sampler, and regularizes background voxels to the
        modality floor.

        Args:
            combine_label_or: Label mask tensor ``(B, 1, H, W, D)``.
            spacing_tensor: per-axis spacing tensor (scaled by 1e2).
            latent_shape: ``(C_latent, H_lat, W_lat, D_lat)``.
            output_size: ``(H_out, W_out, D_out)``.
            noise_factor: multiplier on the initial noise (typically 1.0).
            top_region_index_tensor, bottom_region_index_tensor: one-hot body-region tensors.
            modality_tensor: integer modality code per sample.
            num_inference_steps: RFlow -> 30; DDPM -> 1000 (required).
            autoencoder_sliding_window_infer_size: AE-decode sliding window size.
            autoencoder_sliding_window_infer_overlap: AE-decode sliding window overlap.
            cfg_guidance_scale: classifier-free guidance scale. 0 disables CFG.
            low_vram: move networks to ``device`` only for their inference stage.

        Returns:
            tuple[Tensor, Tensor]: ``(synthetic_images, combine_label)``.
        """
        # modality_tensor can be scalar (single mask) or shape (B,) (batch infer);
        # collapse to a single int so `if` doesn't choke on a multi-element bool tensor.
        if modality_tensor is not None and int(modality_tensor.flatten()[0]) <= 7:
            a_min = -1000  # CT background floor
        else:
            a_min = 0  # MR background floor

        combine_label = combine_label_or.to(self.device)
        if output_size[0] != combine_label.shape[2] or output_size[1] != combine_label.shape[3] or output_size[2] != combine_label.shape[4]:
            logging.info(
                "output_size is not a desired value. Need to interpolate the mask to match with output_size. The result image will be very low quality."
            )
            combine_label = torch.nn.functional.interpolate(combine_label, size=output_size, mode="nearest")

        # ── Mask-specific pre-processing ───────────────────────────────────────────
        # NOTE (modality-specific): the next line converts mask -> ControlNet
        # conditioning. A future image-conditioned ControlNet would replace this
        # with image normalization in its own wrapper module.
        controlnet_cond_tensor = self.label_encoder.encode(combine_label.as_tensor().long()).half()

        controlnet_uncond_tensor = None
        if cfg_guidance_scale > 0:
            # Mask-specific unconditional branch: same mask with tumors removed.
            combine_label_no_tumor = torch.nn.functional.interpolate(
                self.tumor_remover.remove(combine_label.squeeze(0)).unsqueeze(0).float(),
                size=output_size,
                mode="nearest",
            ).to(combine_label.dtype)
            controlnet_uncond_tensor = self.label_encoder.encode(combine_label_no_tumor.as_tensor().long()).half()
            del combine_label_no_tumor

        conditioning = ControlNetConditioning(
            controlnet_cond=controlnet_cond_tensor,
            spacing=spacing_tensor,
            top_region_index=top_region_index_tensor,
            bottom_region_index=bottom_region_index_tensor,
            modality=modality_tensor,
            controlnet_uncond=controlnet_uncond_tensor,
        )
        synthetic_images = self.diffusion_sampler.sample(
            conditioning=conditioning,
            latent_shape=latent_shape,
            noise_factor=noise_factor,
            num_inference_steps=num_inference_steps,
            autoencoder_sliding_window_infer_size=autoencoder_sliding_window_infer_size,
            autoencoder_sliding_window_infer_overlap=autoencoder_sliding_window_infer_overlap,
            cfg_guidance_scale=cfg_guidance_scale,
            low_vram=low_vram,
        )

        # ── Mask-specific post-processing ──────────────────────────────────────────
        synthetic_images = self.crop_to_body(synthetic_images, combine_label, a_min=a_min)
        return synthetic_images, combine_label

    def crop_to_body(self, synthetic_images: Tensor, combine_label: Tensor, a_min: float = -1000) -> Tensor:
        """Regularize background voxels (mask == 0) of the synthetic image to ``a_min``."""
        synthetic_images[combine_label == 0] = a_min
        return synthetic_images
