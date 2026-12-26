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

"""One-epoch training loop for the latent diffusion UNet (RFlow and DDPM)."""

from __future__ import annotations

import logging
from datetime import datetime

import torch
import torch.distributed as dist
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType

from nvgenerate.training.modality import ModalityLabelAugmenter


class LatentDiffusionEpochTrainer:
    """Train the latent diffusion UNet for one epoch and return the summed ``[loss, count]`` tensor."""

    def __init__(
        self,
        unet: torch.nn.Module,
        train_loader,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.PolynomialLR,
        scaler,
        scale_factor: torch.Tensor,
        noise_scheduler,
        device: torch.device,
        logger: logging.Logger,
    ) -> None:
        self.unet = unet
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.scaler = scaler
        self.scale_factor = scale_factor
        self.noise_scheduler = noise_scheduler
        self.device = device
        self.logger = logger

    def train_epoch(self, epoch: int, local_rank: int, num_train_timesteps: int, amp: bool = True) -> torch.Tensor:
        """Train one epoch; supports RFlow velocity and DDPM epsilon/sample/v-prediction targets."""
        include_body_region = self.unet.include_top_region_index_input
        include_modality = self.unet.num_class_embeds is not None

        if local_rank == 0:
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(f"Epoch {epoch + 1}, lr {current_lr}.")

        _iter = 0
        loss_torch = torch.zeros(2, dtype=torch.float, device=self.device)
        loss_pt = torch.nn.L1Loss()
        modality_augmenter = ModalityLabelAugmenter()

        self.unet.train()
        for train_data in self.train_loader:
            current_lr = self.optimizer.param_groups[0]["lr"]

            _iter += 1
            images = train_data["image"].to(self.device)
            images = images * self.scale_factor

            if include_body_region:
                top_region_index_tensor = train_data["top_region_index"].to(self.device)
                bottom_region_index_tensor = train_data["bottom_region_index"].to(self.device)
            if include_modality:
                modality_tensor = train_data["modality"].to(self.device)
                modality_tensor = modality_augmenter.augment(modality_tensor).to(self.device)

            spacing_tensor = train_data["spacing"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp):
                noise = torch.randn_like(images)

                if isinstance(self.noise_scheduler, RFlowScheduler):
                    timesteps = self.noise_scheduler.sample_timesteps(images)
                else:
                    timesteps = torch.randint(0, num_train_timesteps, (images.shape[0],), device=images.device).long()

                noisy_latent = self.noise_scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)

                unet_inputs = {
                    "x": noisy_latent,
                    "timesteps": timesteps,
                    "spacing_tensor": spacing_tensor,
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

                model_gt = self._training_target(images=images, noise=noise, timesteps=timesteps)
                loss = loss_pt(model_output.float(), model_gt.float())

            if amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            self.lr_scheduler.step()

            loss_torch[0] += loss.item()
            loss_torch[1] += 1.0

            if local_rank == 0:
                self.logger.info(
                    f"[{str(datetime.now())[:19]}] epoch {epoch + 1}, iter {_iter}/{len(self.train_loader)}, loss: {loss.item():.4f}, lr: {current_lr:.12f}."
                )

        if dist.is_initialized():
            dist.all_reduce(loss_torch, op=torch.distributed.ReduceOp.SUM)

        return loss_torch

    def _training_target(self, images: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if isinstance(self.noise_scheduler, RFlowScheduler):
            # Rectified flow: velocity target along the linear path (not DDPM prediction_type).
            return images - noise
        if self.noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
            return noise
        if self.noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
            return images
        if self.noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
            # DDPM v-objective (RFlow uses prediction_type v too but is handled above)
            return self.noise_scheduler.get_velocity(images, noise, timesteps)
        raise ValueError(
            "noise scheduler prediction type has to be chosen from ",
            f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
        )
