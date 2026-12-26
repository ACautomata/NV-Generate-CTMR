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

"""Write generated image/label pairs to NIfTI files."""

from __future__ import annotations

import logging
import os

import nibabel as nib
import numpy as np
import torch
import torch.distributed as dist
from monai.data import MetaTensor
from monai.transforms import SaveImage


class GeneratedPairWriter:
    """Save a generated image/label pair as files with the historical ``sample_`` prefix."""

    def __init__(self, output_dir: str, image_output_ext: str = ".nii.gz", label_output_ext: str = ".nii.gz") -> None:
        self.output_dir = output_dir
        self.image_output_ext = image_output_ext
        self.label_output_ext = label_output_ext

    def save(self, synthetic_images, synthetic_labels, output_postfix: str) -> tuple[str, str]:
        """Save the image and label tensors; return ``(image_filename, label_filename)``."""
        synthetic_labels.meta["filename_or_obj"] = "sample.nii.gz"
        synthetic_images = MetaTensor(synthetic_images, meta=synthetic_labels.meta)
        img_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_image",
            output_ext=self.image_output_ext,
            separate_folder=False,
        )
        img_saver(synthetic_images[0])
        synthetic_images_filename = os.path.join(self.output_dir, "sample_" + output_postfix + "_image" + self.image_output_ext)
        label_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_label",
            output_ext=self.label_output_ext,
            separate_folder=False,
        )
        label_saver(synthetic_labels[0])
        synthetic_labels_filename = os.path.join(self.output_dir, "sample_" + output_postfix + "_label" + self.label_output_ext)
        return synthetic_images_filename, synthetic_labels_filename


class BatchSampleWriter:
    """Save a generated image and decollated label from batch image-from-mask inference."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = output_dir

    def save(self, synthetic_images, synthetic_labels, output_postfix: str) -> None:
        """Write the image and label NIfTIs under ``output_dir`` with ``sample_``-prefixed names."""
        synthetic_labels.meta["filename_or_obj"] = "sample.nii.gz"
        synthetic_images = MetaTensor(synthetic_images.squeeze(0), meta=synthetic_labels.meta)
        img_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_image",
            separate_folder=False,
        )
        img_saver(synthetic_images)
        label_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_label",
            separate_folder=False,
        )
        label_saver(synthetic_labels)


class NiftiVolumeWriter:
    """Save a NumPy volume as a NIfTI file with a diagonal spacing affine."""

    def save(self, data: np.ndarray, out_spacing: tuple, output_path: str, logger: logging.Logger | None = None) -> None:
        """Write ``data`` to ``output_path`` using ``out_spacing`` (mm) on the affine diagonal."""
        out_affine = np.eye(4)
        for axis in range(3):
            out_affine[axis, axis] = out_spacing[axis]

        new_image = nib.Nifti1Image(data, affine=out_affine)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        nib.save(new_image, output_path)
        if logger is not None:
            logger.info(f"Saved {output_path}.")


class DiffusionTrainingCheckpointWriter:
    """Persist the latent diffusion UNet training checkpoint."""

    def __init__(self, output_dir: str, model_filename: str) -> None:
        self.output_dir = output_dir
        self.model_filename = model_filename

    def save(self, epoch: int, unet: torch.nn.Module, loss: float, num_train_timesteps: int, scale_factor: torch.Tensor) -> None:
        """Save ``unet_state_dict`` (unwrapped when DDP), loss, timesteps and scale factor."""
        unet_state_dict = unet.module.state_dict() if dist.is_initialized() else unet.state_dict()
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss,
                "num_train_timesteps": num_train_timesteps,
                "scale_factor": scale_factor,
                "unet_state_dict": unet_state_dict,
            },
            f"{self.output_dir}/{self.model_filename}",
        )


class ControlNetCheckpointWriter:
    """Persist current and best ControlNet training checkpoints."""

    def __init__(self, output_dir: str, exp_name: str) -> None:
        self.output_dir = output_dir
        self.exp_name = exp_name

    def save_current(self, epoch: int, loss: torch.Tensor, controlnet_state_dict: dict) -> None:
        """Write ``<output_dir>/<exp_name>_current.pt``."""
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss,
                "controlnet_state_dict": controlnet_state_dict,
            },
            f"{self.output_dir}/{self.exp_name}_current.pt",
        )

    def save_best(self, epoch: int, loss: torch.Tensor, controlnet_state_dict: dict) -> None:
        """Write ``<output_dir>/<exp_name>_best.pt``."""
        torch.save(
            {
                "epoch": epoch + 1,
                "loss": loss,
                "controlnet_state_dict": controlnet_state_dict,
            },
            f"{self.output_dir}/{self.exp_name}_best.pt",
        )
