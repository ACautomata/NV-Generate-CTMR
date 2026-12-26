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
Mask generation module (v2: AdaGN, 19-d conditioning, RFlow + CFG).

Generates a 3D body-region label mask from scratch using a rectified-flow
latent diffusion model conditioned on a 19-d vector:
  slots 0-8  : organ sizes  (liver, spleen, stomach, pancreas, colon,
                              left kidney, right kidney, lung, gallbladder)
  slots 9-13 : tumor sizes  (lung tumor, pancreatic tumor, hepatic tumor,
                              colon cancer primaries, bone lesion)
  slots 14-18: demographics (age, sex, weight, bmi, height) — normalized

Unspecified slots use the sentinel -1 (no conditioning).  CFG (classifier-free
guidance) is applied at every step: conditioning = uncond + scale*(cond - uncond).
"""

from __future__ import annotations

import logging

import torch
from monai.inferers.inferer import SlidingWindowInferer

from nvgenerate.image.decoding import ReconModel
from nvgenerate.image.inference import DynamicInferrer
from nvgenerate.image.noise import NoiseLatentInitializer
from nvgenerate.mask.conditioning import N_COND, TumorConditionTargetResolver
from nvgenerate.mask.labels import LabelRemapper
from nvgenerate.mask.postprocess import MaskGenerationPostProcessor


class MaskDiffusionSampler:
    """Generate a single v2 synthetic mask with the AdaGN latent-diffusion model."""

    def __init__(
        self,
        autoencoder,
        diffusion_unet,
        noise_scheduler,
        scale_factor,
        device,
        label_remapper: LabelRemapper,
        postprocessor: MaskGenerationPostProcessor,
    ) -> None:
        self.autoencoder = autoencoder
        self.diffusion_unet = diffusion_unet
        self.noise_scheduler = noise_scheduler
        self.scale_factor = scale_factor
        self.device = device
        self.label_remapper = label_remapper
        self.postprocessor = postprocessor
        self.autoencoder.eval()
        self.diffusion_unet.eval()
        self.target_tumor_resolver = TumorConditionTargetResolver()

    def sample(
        self,
        conditioning,
        latent_shape,
        num_inference_steps: int = 100,
        cfg_guidance_scale: float = 2.0,
        spacing=None,
        autoencoder_sliding_window_infer_size=(96, 96, 96),
        autoencoder_sliding_window_infer_overlap: float = 0.6667,
        low_vram: bool = False,
    ) -> torch.Tensor:
        """Generate a single synthetic mask from a 19-d conditioning vector.

        Args:
            conditioning (list): 19-d conditioning vector [anatomy(14) | demographics(5)].
                Unspecified slots should be -1.
            latent_shape (tuple): shape of the mask latent, e.g. (4, 64, 64, 64).
            num_inference_steps (int): RFlow denoising steps. Default 100.
            cfg_guidance_scale (float): classifier-free guidance scale. 0 disables CFG.
            spacing (list|None): voxel spacing in mm, e.g. [1.5, 1.5, 1.5]. Used for
                the UNet's spacing embedding (SPACING_SCALE = 1e2 applied internally).
                Defaults to [1.5, 1.5, 1.5].
            autoencoder_sliding_window_infer_size: AE decode sliding window size.
            autoencoder_sliding_window_infer_overlap: AE decode sliding window overlap.
            low_vram: move networks to ``device`` only while they run.

        Returns:
            torch.Tensor: generated mask with MAISI 132-class labels + body=200.
        """
        device = self.device
        if low_vram:
            self._move_models((self.diffusion_unet,), device)

        if spacing is None:
            spacing = [1.5, 1.5, 1.5]

        recon_model = ReconModel(autoencoder=self.autoencoder, scale_factor=self.scale_factor).to(device)

        # Build conditioning tensors — shape (1, 1, 19) for cross-attention
        cond = torch.tensor(conditioning, dtype=torch.float32, device=device).view(1, 1, N_COND).half()
        uncond = torch.full((1, 1, N_COND), -1.0, dtype=torch.float16, device=device)

        # Spacing tensor (scaled by 1e2 to match training normalisation); shape (1, 3)
        spacing_tensor = torch.tensor(spacing, dtype=torch.float32, device=device).view(1, 3).half() * 1e2

        with torch.no_grad(), torch.amp.autocast("cuda"):
            latents = NoiseLatentInitializer().initialize(latent_shape, device)

            # latent spatial size for RFlow timestep transform (64³ for the 256³ mask model)
            lat_numel = int(latent_shape[1]) * int(latent_shape[2]) * int(latent_shape[3])
            self.noise_scheduler.set_timesteps(num_inference_steps=num_inference_steps, input_img_size_numel=lat_numel)

            timesteps = self.noise_scheduler.timesteps
            for i, t in enumerate(timesteps):
                next_t = timesteps[i + 1] if i + 1 < len(timesteps) else None
                t_batch = t.unsqueeze(0).to(device)
                if cfg_guidance_scale > 0:
                    x_in = torch.cat([latents, latents])
                    t_in = t_batch.expand(2)
                    c_in = torch.cat([cond, uncond])
                    sp_in = torch.cat([spacing_tensor, spacing_tensor])
                    mo_all = self.diffusion_unet(x=x_in, timesteps=t_in, context=c_in, spacing_tensor=sp_in)
                    mo_c, mo_u = mo_all.chunk(2)
                    mo = mo_u + cfg_guidance_scale * (mo_c - mo_u)
                else:
                    mo = self.diffusion_unet(x=latents, timesteps=t_batch, context=cond, spacing_tensor=spacing_tensor)
                out = self.noise_scheduler.step(mo, t, latents, next_timestep=next_t)
                latents = out[0] if isinstance(out, tuple | list) else out

            inferer = SlidingWindowInferer(
                roi_size=autoencoder_sliding_window_infer_size,
                sw_batch_size=1,
                progress=True,
                mode="gaussian",
                overlap=autoencoder_sliding_window_infer_overlap,
                sw_device=device,
                device=torch.device("cpu"),
            )
            if low_vram:
                self._move_models((self.diffusion_unet,), torch.device("cpu"))
                self._move_models((self.autoencoder,), device)
            scale_factor = self.scale_factor
            if isinstance(scale_factor, torch.Tensor):
                scale_factor = scale_factor.to(device)
            recon_model = ReconModel(autoencoder=self.autoencoder, scale_factor=scale_factor).to(device)
            synthetic_mask = DynamicInferrer().infer(inferer, recon_model, latents)
            synthetic_mask = torch.softmax(synthetic_mask, dim=1)
            synthetic_mask = torch.argmax(synthetic_mask, dim=1, keepdim=True)
            synthetic_mask = self.label_remapper.remap(synthetic_mask)

            data = synthetic_mask.squeeze().cpu().detach().numpy()

            # Tumor slot indices in v2: 9=lung tumor, 10=pancreatic tumor, 11=hepatic tumor,
            # 12=colon cancer primaries, 13=bone lesion (MAISI labels: 23, 24, 26, 27, 128)
            target_tumor_label = self.target_tumor_resolver.resolve(conditioning)
            logging.info(f"target_tumor_label for postprocess: {target_tumor_label}")
            data = self.postprocessor.post_process(data, target_tumor_label=target_tumor_label)
            synthetic_mask = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).to(device)

            if low_vram:
                self._move_models((self.autoencoder,), torch.device("cpu"))

        return synthetic_mask

    def _move_models(self, models, device) -> None:
        for model in models:
            model.to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
