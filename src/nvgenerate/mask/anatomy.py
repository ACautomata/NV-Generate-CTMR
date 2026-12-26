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

import numpy as np
from torch import Tensor


class BodyRegionIndexer:
    """Map MAISI anatomy labels in a mask to one-hot top and bottom body-region indices."""

    def index_from_mask(self, input_mask: Tensor) -> tuple[list[int], list[int]]:
        """Return ``(top_region_index, bottom_region_index)`` one-hot lists for the mask."""
        region_indices: dict[str, list[int]] = {}
        # head and neck
        region_indices["region_0"] = [22, 120]
        # thorax
        region_indices["region_1"] = [28, 29, 30, 31, 32]
        # abdomen
        region_indices["region_2"] = [1, 2, 3, 4, 5, 14]
        # pelvis and lower
        region_indices["region_3"] = [93, 94]

        nda = input_mask.cpu().numpy().squeeze()
        unique_elements = list(np.unique(nda))
        overlap_array = np.zeros(len(region_indices), dtype=np.long)
        for j in range(len(region_indices)):
            overlap = any(element in region_indices[f"region_{j}"] for element in unique_elements)
            overlap_array[j] = np.long(overlap)
        overlap_array_indices = np.nonzero(overlap_array)[0]
        top_region_index = np.eye(len(region_indices), dtype=np.long)[np.amin(overlap_array_indices), ...]
        top_list = [int(k) for k in top_region_index]
        bottom_region_index = np.eye(len(region_indices), dtype=np.long)[np.amax(overlap_array_indices), ...]
        bottom_list = [int(k) for k in bottom_region_index]
        return top_list, bottom_list
