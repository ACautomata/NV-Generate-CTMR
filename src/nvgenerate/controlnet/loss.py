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

"""Region-wise contrastive loss used by optional ControlNet training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class RegionContrastiveLoss:
    """Compute region-wise contrastive losses between model outputs with and without ROIs.

    The loss has two parts:
      1) ``loss_region_contrasive``: encourages the model output to differ from
         its ROI-free counterpart *inside* the ROI (foreground). Implemented as
         a (negative) masked L1 reduced by the foreground voxel count and then
         clipped by a ReLU window around ``max_region_contrasive_loss``.
      2) ``loss_region_bg``: encourages *similarity* in the background
         (outside ROI) between the ROI-free output and the original output,
         implemented as masked L1 reduced by background voxel count.
    """

    def compute(
        self,
        model_output: torch.Tensor,
        model_output_roi_free: torch.Tensor,
        model_gt: torch.Tensor,
        roi_contrastive: torch.Tensor,
        roi_contrastive_bg: torch.Tensor,
        max_region_contrasive_loss: float = 2,
        loss_contrastive=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(loss_region_contrasive, loss_region_bg)``.

        Args:
            model_output: Network output with ROI present. Shape ``[B, C, X, Y, Z]``.
            model_output_roi_free: Network output for ROI-removed labels (same shape/device).
            model_gt: Training target for the output.
            roi_contrastive: Foreground ROI mask (1 inside ROI, 0 outside); resized to
                ``model_output.shape[2:]`` with nearest-neighbor and multiplied as weights.
            roi_contrastive_bg: Background mask (1 outside ROI, 0 inside); resized to
                ``model_output.shape[2:]`` and repeated over channels.
            max_region_contrasive_loss: Upper-window parameter bounding the foreground loss
                via ``relu(loss + max) - max``.
            loss_contrastive: Elementwise regression loss with ``reduction='none'``
                (defaults to L1).
        """
        if loss_contrastive is None:
            loss_contrastive = torch.nn.L1Loss(reduction="none")
        if roi_contrastive.shape[1] != 1 or roi_contrastive_bg.shape[1] != 1:
            raise ValueError(
                f"Assert roi_contrastive.shape[1]==1 or roi_contrastive_bg.shape[1]==1, yet got {roi_contrastive.shape} and {roi_contrastive_bg.shape}."
            )

        roi_contrastive = F.interpolate(roi_contrastive, size=model_output.shape[2:], mode="nearest")
        roi_contrastive = roi_contrastive.repeat(1, model_output.shape[1], 1, 1, 1)
        loss_region_contrasive = -(loss_contrastive(model_output, model_output_roi_free) * roi_contrastive).sum() / (
            torch.sum(roi_contrastive > 0) + 1e-5
        )
        loss_region_contrasive = (
            F.relu(loss_region_contrasive + max_region_contrasive_loss) - max_region_contrasive_loss
        )  # we do not need it to be extreme

        roi_contrastive_bg = F.interpolate(roi_contrastive_bg, size=model_output.shape[2:], mode="nearest").to(torch.long)
        roi_contrastive_bg = roi_contrastive_bg.repeat(1, model_output.shape[1], 1, 1, 1)
        loss_region_bg = (loss_contrastive(model_output_roi_free, model_gt) * roi_contrastive_bg).sum() / (torch.sum(roi_contrastive_bg > 0) + 1e-5)
        return loss_region_contrasive, loss_region_bg
