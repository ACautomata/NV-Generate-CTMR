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

import torch

from nvgenerate.mask.anatomy import BodyRegionIndexer


class ConditioningTensorBuilder:
    """Pack per-case auxiliary tensors (spacing, body-region indices, modality) for image DM sampling."""

    def __init__(self, body_region_indexer: BodyRegionIndexer | None = None) -> None:
        self.body_region_indexer = body_region_indexer if body_region_indexer is not None else BodyRegionIndexer()

    def build(
        self,
        label_or_image: torch.Tensor,
        spacing: tuple,
        modality: int,
        include_body_region: bool,
        device: torch.device,
    ) -> tuple:
        """Return ``(spacing_tensor, top_region_index_tensor, bottom_region_index_tensor, modality_tensor)``.

        For mask conditioning ``label_or_image`` is the label volume and body-region indices are
        derived from it; for image conditioning callers can derive them elsewhere or set
        ``include_body_region`` to False.
        """
        spacing_tensor = torch.FloatTensor(list(spacing)).unsqueeze(0).half().to(device) * 1e2

        if include_body_region:
            top_idx, bottom_idx = self.body_region_indexer.index_from_mask(label_or_image.squeeze(0))
            top_region_index_tensor = torch.FloatTensor(top_idx).unsqueeze(0).half().to(device) * 1e2
            bottom_region_index_tensor = torch.FloatTensor(bottom_idx).unsqueeze(0).half().to(device) * 1e2
        else:
            top_region_index_tensor = None
            bottom_region_index_tensor = None

        modality_tensor = modality * torch.ones((1,), dtype=torch.long).to(device)
        return spacing_tensor, top_region_index_tensor, bottom_region_index_tensor, modality_tensor
