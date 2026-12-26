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

"""Latent scaling, optimizer and LR-scheduler setup for latent diffusion training."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
from monai.utils import first


class LatentScaleFactorCalculator:
    """Compute the global latent scale factor (1 / std) used to normalize diffusion training targets."""

    def calculate(self, train_loader, device: torch.device, logger: logging.Logger) -> torch.Tensor:
        """Derive the scale factor from the first training batch and average it across ranks."""
        check_data = first(train_loader)
        z = check_data["image"].to(device)
        scale_factor = 1 / torch.std(z)
        logger.info(f"Scaling factor set to {scale_factor}.")

        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(scale_factor, op=torch.distributed.ReduceOp.AVG)
        logger.info(f"scale_factor -> {scale_factor}.")
        return scale_factor


class DiffusionOptimizationFactory:
    """Create the Adam optimizer and polynomial LR scheduler for diffusion UNet training."""

    def create_optimizer(self, model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
        """Create the Adam optimizer used for diffusion UNet training."""
        return torch.optim.Adam(params=model.parameters(), lr=lr)

    def create_lr_scheduler(self, optimizer: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.PolynomialLR:
        """Create the polynomial LR scheduler used for diffusion UNet training."""
        return torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)
