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

"""Encode preprocessed volumes into VAE latent embeddings for diffusion training."""

from __future__ import annotations

import torch
from monai.inferers.inferer import SlidingWindowInferer

from nvgenerate.image.inference import DynamicInferrer


class LatentVolumeEncoder:
    """Run the autoencoder encoder (posterior mean) over a volume with sliding-window inference."""

    def __init__(self, autoencoder, device: torch.device) -> None:
        self.autoencoder = autoencoder
        self.device = device

    def encode(self, volume_nda) -> torch.Tensor:
        """Encode a NumPy volume (C, X, Y, Z) under AMP and return the posterior-mean latent ``z_mu``."""
        device = self.device
        with torch.amp.autocast("cuda"):
            # Move preprocessed volume to device, add batch and channel dims -> [1,1,X,Y,Z]
            pt_nda = torch.from_numpy(volume_nda).float().to(device).unsqueeze(0).unsqueeze(0)

            # Forward through autoencoder encoder to get the posterior mean z_mu.
            # encode() returns (z_mu, z_sigma); we store z_mu only so the diffusion
            # model trains on a deterministic target instead of a noisy sample
            # (encode_stage_2_inputs would add sigma*eps, raising the L1 floor).
            inferer = SlidingWindowInferer(
                roi_size=[320, 320, 160],
                sw_batch_size=1,
                progress=True,
                mode="gaussian",
                overlap=0.4,
                sw_device=device,
                device=device,
            )
            return DynamicInferrer().infer(inferer, lambda x: self.autoencoder.encode(x)[0], pt_nda)
