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

"""ControlNet training building blocks: settings, ROI removal, forward pass and batch loss."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from monai.transforms.utils_morphological_ops import dilate

from nvgenerate.controlnet.conditioning import BinaryLabelEncoder
from nvgenerate.controlnet.loss import RegionContrastiveLoss
from nvgenerate.mask.augmentation import TumorRemover


@dataclass
class ControlNetTrainingSettings:
    """Training hyper-parameters read from a ``controlnet_train`` config block."""

    batch_size: int
    cache_rate: float
    fold: int
    lr: float
    n_epochs: int
    weighted_loss: float
    weighted_loss_label: list
    use_region_contrasive_loss: bool
    region_contrasive_loss_delta: float
    region_contrasive_loss_weight: float


class ControlNetTrainingSettingsLoader:
    """Read ``controlnet_train`` options and validate the optional region-contrastive settings."""

    def load(self, controlnet_train: dict, model_config_path: str | None = None) -> ControlNetTrainingSettings:
        """Return typed training settings; raise if region-contrastive keys are incomplete."""
        if "use_region_contrasive_loss" not in controlnet_train.keys():
            use_region_contrasive_loss = False
        else:
            use_region_contrasive_loss = controlnet_train["use_region_contrasive_loss"]
            for key in ["region_contrasive_loss_delta", "region_contrasive_loss_weight"]:
                if key not in controlnet_train.keys():
                    raise ValueError(
                        f"Since 'use_region_contrasive_loss' is in 'controlnet_train' of {model_config_path}, we need 'region_contrasive_loss_delta' and 'region_contrasive_loss_weight' also be in it."
                    )
        return ControlNetTrainingSettings(
            batch_size=controlnet_train["batch_size"],
            cache_rate=controlnet_train["cache_rate"],
            fold=controlnet_train["fold"],
            lr=controlnet_train["lr"],
            n_epochs=controlnet_train["n_epochs"],
            weighted_loss=controlnet_train["weighted_loss"],
            weighted_loss_label=controlnet_train["weighted_loss_label"],
            use_region_contrasive_loss=use_region_contrasive_loss,
            region_contrasive_loss_delta=controlnet_train.get("region_contrasive_loss_delta", 2),
            region_contrasive_loss_weight=controlnet_train.get("region_contrasive_loss_weight", 0.0),
        )


class RegionOfInterestRemover:
    """Remove ROI voxels from each item of a label batch for the contrastive loss."""

    def __init__(self, tumor_remover: TumorRemover | None = None) -> None:
        self.tumor_remover = tumor_remover if tumor_remover is not None else TumorRemover()

    def remove(self, labels: torch.Tensor) -> torch.Tensor:
        """Remove ROI voxels from a label tensor of shape ``[B, ...]``.

        Users need to define their own function of remove_roi if their ROI
        differs from tumours; the default uses ``TumorRemover`` (MAISI tumour labels).
        """
        labels_roi_free = []
        for batch_index in range(labels.shape[0]):
            labels_roi_free_b = self.tumor_remover.remove(labels[batch_index, ...])
            labels_roi_free.append(labels_roi_free_b)
        return torch.cat(labels_roi_free, dim=0)


class ControlNetForwardPass:
    """Run ControlNet + U-Net to obtain the denoising network output for a noisy latent."""

    def __init__(self, noise_scheduler, controlnet: torch.nn.Module, unet: torch.nn.Module, label_encoder=None) -> None:
        self.noise_scheduler = noise_scheduler
        self.controlnet = controlnet
        self.unet = unet
        self.label_encoder = label_encoder if label_encoder is not None else BinaryLabelEncoder()

    def run(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        noise: torch.Tensor,
        timesteps,
        spacing_tensor: torch.Tensor,
        modality_tensor: torch.Tensor | None = None,
        top_region_index_tensor: torch.Tensor | None = None,
        bottom_region_index_tensor: torch.Tensor | None = None,
        return_controlnet_blocks: bool = False,
    ):
        """Return ``(model_output, down_block_res_samples, mid_block_res_sample)``.

        Pipeline: binarize labels into the ControlNet condition, add noise to
        ``images`` at ``timesteps``, pass noisy latent and conditions to the
        ControlNet, then feed residuals and conditioning into the U-Net.
        """
        include_modality = modality_tensor is not None
        include_body_region = (top_region_index_tensor is not None) and (bottom_region_index_tensor is not None)

        # use binary encoding to encode segmentation mask
        controlnet_cond = self.label_encoder.encode(labels.as_tensor().to(torch.long)).float()

        # create noisy latent
        noisy_latent = self.noise_scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)

        controlnet_inputs = {
            "x": noisy_latent,
            "timesteps": timesteps,
            "controlnet_cond": controlnet_cond,
        }
        if include_modality:
            controlnet_inputs.update(
                {
                    "class_labels": modality_tensor,
                }
            )
        down_block_res_samples, mid_block_res_sample = self.controlnet(**controlnet_inputs)

        unet_inputs = {
            "x": noisy_latent,
            "timesteps": timesteps,
            "spacing_tensor": spacing_tensor,
            "down_block_additional_residuals": down_block_res_samples,
            "mid_block_additional_residual": mid_block_res_sample,
        }
        if include_body_region:
            unet_inputs.update(
                {
                    "top_region_index_tensor": top_region_index_tensor,
                    "bottom_region_index_tensor": bottom_region_index_tensor,
                }
            )
        if include_modality:
            unet_inputs.update(
                {
                    "class_labels": modality_tensor,
                }
            )
        model_output = self.unet(**unet_inputs)
        if return_controlnet_blocks:
            return model_output, down_block_res_samples, mid_block_res_sample
        return model_output, None, None


class ControlNetLossCalculator:
    """Compute the ControlNet training loss for one batch (weighted L1 + optional region-contrastive term)."""

    def __init__(
        self, noise_scheduler, forward_pass: ControlNetForwardPass, roi_remover: RegionOfInterestRemover, settings: ControlNetTrainingSettings
    ) -> None:
        self.noise_scheduler = noise_scheduler
        self.forward_pass = forward_pass
        self.roi_remover = roi_remover
        self.settings = settings
        self.contrastive_loss = RegionContrastiveLoss()

    def compute(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        spacing_tensor: torch.Tensor,
        modality_tensor: torch.Tensor | None,
        top_region_index_tensor: torch.Tensor | None,
        bottom_region_index_tensor: torch.Tensor | None,
        device: torch.device,
        logger: logging.Logger,
    ) -> torch.Tensor:
        """Sample noise/timesteps and return the training loss for the batch."""
        labels_roi_free = self.roi_remover.remove(labels) if self.settings.use_region_contrasive_loss else None

        with torch.amp.autocast("cuda", enabled=True):
            noise_shape = list(images.shape)
            noise = torch.randn(noise_shape, dtype=images.dtype).to(device)
            if isinstance(self.noise_scheduler, RFlowScheduler):
                timesteps = self.noise_scheduler.sample_timesteps(images)
            else:
                timesteps = torch.randint(0, self.noise_scheduler.num_train_timesteps, (images.shape[0],), device=images.device).long()
            model_output, _, _ = self.forward_pass.run(
                images,
                labels,
                noise,
                timesteps,
                spacing_tensor,
                modality_tensor,
                top_region_index_tensor,
                bottom_region_index_tensor,
                return_controlnet_blocks=False,
            )
            if self.settings.use_region_contrasive_loss:
                model_output_roi_free, _, _ = self.forward_pass.run(
                    images,
                    labels_roi_free,
                    noise,
                    timesteps,
                    spacing_tensor,
                    modality_tensor,
                    top_region_index_tensor,
                    bottom_region_index_tensor,
                    return_controlnet_blocks=False,
                )

            model_gt = self._training_target(images=images, noise=noise, timesteps=timesteps)

            if self.settings.weighted_loss > 1.0:
                weights = torch.ones_like(images).to(images.device)
                roi = torch.zeros([noise_shape[0]] + [1] + noise_shape[2:]).to(images.device)
                interpolate_label = F.interpolate(labels, size=images.shape[2:], mode="nearest")
                # assign larger weights for ROI (tumor)
                for label in self.settings.weighted_loss_label:
                    roi[interpolate_label == label] = 1
                weights[roi.repeat(1, images.shape[1], 1, 1, 1) == 1] = self.settings.weighted_loss
                loss = (F.l1_loss(model_output.float(), model_gt.float(), reduction="none") * weights).mean()
            else:
                loss = F.l1_loss(model_output.float(), model_gt.float())

            if self.settings.use_region_contrasive_loss:
                roi_contrastive = (labels_roi_free != labels).to(torch.uint8)  # 0/1 mask
                roi_contrastive_bg = 1 - dilate(roi_contrastive, filter_size=3).to(torch.uint8)
                loss_region_contrasive, loss_region_bg = self.contrastive_loss.compute(
                    model_output,
                    model_output_roi_free,
                    model_gt,
                    roi_contrastive,
                    roi_contrastive_bg,
                    max_region_contrasive_loss=self.settings.region_contrasive_loss_delta,
                    loss_contrastive=torch.nn.L1Loss(reduction="none"),
                )
                final_loss_region_contrasive = loss_region_contrasive + loss_region_bg
                logger.info(f"loss_region_contrasive: {loss_region_contrasive}")
                logger.info(f"loss_region_bg: {loss_region_bg}")
                loss += self.settings.region_contrasive_loss_weight * final_loss_region_contrasive
        return loss

    def _training_target(self, images: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if isinstance(self.noise_scheduler, RFlowScheduler):
            return images - noise
        if self.noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
            return noise
        if self.noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
            return images
        if self.noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
            return self.noise_scheduler.get_velocity(images, noise, timesteps)
        raise ValueError(
            "noise scheduler prediction type has to be chosen from ",
            f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
        )
