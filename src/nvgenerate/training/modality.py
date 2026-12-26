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

"""Modality-label augmentation for latent diffusion training."""

from __future__ import annotations

import torch


class ModalityLabelAugmenter:
    """Randomly coarsen modality labels during training to improve robustness."""

    def augment(self, modality_tensor: torch.Tensor, prob: float = 0.1) -> torch.Tensor:
        """Augment the modality tensor by randomly modifying certain elements based on a given probability.

        - A proportion of elements (determined by ``prob``) are randomly set to 0.
        - Elements equal to 2 or 3 are randomly set to 1 with a probability defined by ``prob``.
        - Elements between 9 and 12 are randomly set to 8 with a probability defined by ``prob``.

        Args:
            modality_tensor: A tensor containing modality labels.
            prob: The probability of modifying certain elements (should be between 0 and 1).

        Returns:
            The modified modality tensor with the applied augmentations.
        """
        # Randomly set elements that are smaller than 8 with probability `prob`
        mask_ct = (modality_tensor < 8) & (modality_tensor >= 2)
        prob_ct = torch.rand(modality_tensor.size(), device=modality_tensor.device) < prob
        modality_tensor[mask_ct & prob_ct] = 1

        # Randomly set elements larger than 9 with probability `prob`
        mask_mri = modality_tensor >= 9
        prob_mri = torch.rand(modality_tensor.size(), device=modality_tensor.device) < prob
        modality_tensor[mask_mri & prob_mri] = 8

        # Randomly set a proportion (prob) of the elements to 0
        mask_zero = torch.rand(modality_tensor.size(), device=modality_tensor.device) > prob
        modality_tensor = modality_tensor * mask_zero.long()

        return modality_tensor
