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

"""Resample masks to a target output size and spacing, checking required labels."""

from __future__ import annotations

import logging

import torch
from monai.transforms import ResizeWithPadOrCrop, Spacing


class MaskResampler:
    """Resample a mask tensor to a target spacing/output size, keeping nearest-label semantics."""

    def __init__(self, spacing, output_size, required_labels=None) -> None:
        self.spacing = spacing
        self.output_size = output_size
        self.required_labels = list(required_labels) if required_labels is not None else []

    def ensure(self, labels, check_contains_target_labels: bool = True) -> torch.Tensor:
        """Resample ``labels`` to this resampler's spacing and output size when they differ.

        Args:
            labels: Input label tensor (MetaTensor carrying an affine).
            check_contains_target_labels: Whether to check the resampled mask keeps
                every required label.

        Returns:
            torch.Tensor: Resampled label tensor.

        Raises:
            ValueError: If the resampled mask doesn't contain required class labels.
        """
        current_spacing = [labels.affine[0, 0], labels.affine[1, 1], labels.affine[2, 2]]
        current_shape = list(labels.squeeze().shape)

        need_resample = False
        # check spacing
        for i, j in zip(current_spacing, self.spacing):
            if i != j:
                need_resample = True
        # check output size
        for i, j in zip(current_shape, self.output_size):
            if i != j:
                need_resample = True
        # resample to target size and spacing
        if need_resample:
            logging.info("Resampling mask to target shape and spacing")
            logging.info(f"Resize Spacing: {current_spacing} -> {self.spacing}")
            logging.info(f"Output size: {current_shape} -> {self.output_size}")
            spacing = Spacing(pixdim=tuple(self.spacing), mode="nearest")
            pad_crop = ResizeWithPadOrCrop(spatial_size=tuple(self.output_size))
            labels = pad_crop(spacing(labels.squeeze(0))).unsqueeze(0).to(labels.dtype)

            contained_labels = torch.unique(labels)
            if check_contains_target_labels:
                # check if the resampled mask still contains those target labels
                for anatomy_label in self.required_labels:
                    if anatomy_label not in contained_labels:
                        raise ValueError(
                            f"Resampled mask does not contain required class labels {anatomy_label}. Please tune spacing and output size."
                        )
        return labels
