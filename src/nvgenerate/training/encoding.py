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

"""Encode preprocessed volumes into VAE latent embeddings for diffusion training and save them as NIfTI files."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers.inferer import SlidingWindowInferer
from monai.transforms import Compose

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


class LatentEmbeddingFileProcessor:
    """Encode one image file with the VAE and write the latent alongside the input stem."""

    def __init__(
        self,
        encoder: LatentVolumeEncoder,
        data_base_dir: str,
        embedding_base_dir: str,
        plain_transforms: Compose,
        logger: logging.Logger,
    ) -> None:
        self.encoder = encoder
        self.data_base_dir = data_base_dir
        self.embedding_base_dir = embedding_base_dir
        self.plain_transforms = plain_transforms
        self.logger = logger

    def process(self, filepath: str, new_transforms: Compose) -> None:
        """Encode ``filepath`` (relative to ``data_base_dir``) and save the latent NIfTI."""
        logger = self.logger

        # Build output embedding filename alongside input stem; skip if it already exists.
        out_filename_base = filepath.replace(".gz", "").replace(".nii", "")
        out_filename_base = os.path.join(self.embedding_base_dir, out_filename_base)
        out_filename = out_filename_base + "_emb.nii.gz"

        if os.path.isfile(out_filename):
            return

        test_data = {"image": os.path.join(self.data_base_dir, filepath)}

        # Apply baseline transforms to read metadata like dim/spacing from original.
        transformed_data = self.plain_transforms(test_data)
        nda = transformed_data["image"]

        # Original volume size (dim) and spacing from nib/affine metadata.
        dim = [int(nda.meta["dim"][_i]) for _i in range(1, 4)]
        spacing = [float(nda.meta["pixdim"][_i]) for _i in range(1, 4)]

        logger.info(f"old dim: {dim}, old spacing: {spacing}")

        # Apply the full preprocessing (including resize if requested).
        new_data = new_transforms(test_data)
        nda_image = new_data["image"]

        # Keep the affine from the transformed image; convert to NumPy array for nibabel.
        new_affine = nda_image.meta["affine"].numpy()
        nda_image = nda_image.numpy().squeeze()  # [C, X, Y, Z] -> [X, Y, Z] since C=1

        logger.info(f"new dim: {nda_image.shape}, new affine: {new_affine}")

        try:
            # Ensure output directory exists.
            out_path = Path(out_filename)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(f"out_filename: {out_filename}")

            # Encode the volume with the VAE; mixed precision is handled by the encoder.
            z = self.encoder.encode(nda_image)
            logger.info(f"z: {z.size()}, {z.dtype}")

            # Convert latent to NumPy, permute to [X,Y,Z,C], and save as NIfTI with the new affine.
            out_nda = z.squeeze().cpu().detach().numpy().transpose(1, 2, 3, 0)
            out_img = nib.Nifti1Image(np.float32(out_nda), affine=new_affine)
            nib.save(out_img, out_filename)
        except Exception as e:
            # Log and continue; do not crash the whole job on a single failure.
            logger.error(f"Error processing {filepath}: {e}")
