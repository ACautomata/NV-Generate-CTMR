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

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
from monai.transforms.utils_morphological_ops import dilate as monai_dilate
from monai.transforms.utils_morphological_ops import erode as monai_erode
from skimage.measure import label as connected_components_label
from torch import Tensor


class MaskMorphology:
    """Morphological and connected-component operations on 3D label volumes."""

    def __init__(self, device: str | torch.device = "cuda:0") -> None:
        self.device = device

    def index_array(self, img: np.ndarray) -> np.ndarray:
        """Generate a 3D array of coordinate indices for ``img``."""
        return np.moveaxis(
            np.moveaxis(
                np.stack(np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), np.arange(img.shape[2]))),
                0,
                3,
            ),
            0,
            1,
        )

    def suppress_non_largest_components(
        self,
        img: np.ndarray,
        target_label: list[int],
        default_val: int = 0,
    ) -> tuple[np.ndarray, int]:
        """Suppress all components except the largest one(s) for the given target labels."""
        index_arr = self.index_array(img)
        img_mod = copy.deepcopy(img)
        new_background = np.zeros(img.shape, dtype=np.bool_)
        for label in target_label:
            label_cc = connected_components_label(img == label, connectivity=3)
            uv, uc = np.unique(label_cc, return_counts=True)
            dominant_vals = uv[np.argsort(uc)[::-1][:2]]
            if len(dominant_vals) >= 2:  # Case: no predictions
                new_background = np.logical_or(
                    new_background,
                    np.logical_not(np.logical_or(label_cc == dominant_vals[0], label_cc == dominant_vals[1])),
                )

        for voxel in index_arr[new_background]:
            img_mod[tuple(voxel)] = default_val
        diff = np.sum((img - img_mod) > 0)
        return img_mod, diff

    def erode(self, mask_t: Tensor, filter_size: int | Sequence[int] = 3, pad_value: float = 1.0) -> Tensor:
        """Erode a 2D/3D binary mask tensor, keeping the input shape via padding."""
        return (
            monai_erode(
                mask_t.float().unsqueeze(0).unsqueeze(0),
                filter_size,
                pad_value=pad_value,
            )
            .squeeze(0)
            .squeeze(0)
        )

    def dilate(self, mask_t: Tensor, filter_size: int | Sequence[int] = 3, pad_value: float = 0.0) -> Tensor:
        """Dilate a 2D/3D binary mask tensor, keeping the input shape via padding."""
        return (
            monai_dilate(
                mask_t.float().unsqueeze(0).unsqueeze(0),
                filter_size,
                pad_value=pad_value,
            )
            .squeeze(0)
            .squeeze(0)
        )

    def fill_by_closing(
        self,
        data: np.ndarray,
        target_label: int,
        close_times: int = 2,
        filter_size: int = 3,
        pad_value: float = 0.0,
    ) -> np.ndarray:
        """Fill holes in an organ mask using repeated morphological closing."""
        mask = (data == target_label).astype(np.long)
        mask = torch.from_numpy(mask).to(self.device)
        for _ in range(close_times):
            mask = self.dilate(mask, filter_size=filter_size, pad_value=pad_value)
            mask = self.erode(mask, filter_size=filter_size, pad_value=pad_value)
        return mask.cpu().numpy().astype(np.bool_)

    def fill_by_removed_mask(self, data: np.ndarray, target_label: int, remove_mask: np.ndarray) -> np.ndarray:
        """Dilate a target organ three times and intersect with ``remove_mask``."""
        mask = (data == target_label).astype(np.long)
        mask = self.dilate(torch.from_numpy(mask).to(self.device), filter_size=3, pad_value=0.0)
        mask = self.dilate(mask, filter_size=3, pad_value=0.0)
        roi_organ_mask = self.dilate(mask, filter_size=3, pad_value=0.0).cpu().numpy()
        return (roi_organ_mask * remove_mask).astype(np.bool_)
