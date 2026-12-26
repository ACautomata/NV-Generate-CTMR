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

"""FID evaluation adapters: feature-network loading, MONAI transforms and distributed feature gathering."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torchvision
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
)

from nvgenerate.evaluation.fid import FeatureTensorPadder


class FeatureNetworkLoader:
    """Load the 2D feature-extraction network used for FID evaluation."""

    def __init__(self, model_name: str = "radimagenet_resnet50") -> None:
        self.model_name = model_name

    def load(self, device: torch.device) -> torch.nn.Module:
        """Load ``radimagenet_resnet50`` (torch.hub) or ``squeezenet1_1`` (torchvision) onto ``device`` in eval mode."""
        if self.model_name == "radimagenet_resnet50":
            feature_network = torch.hub.load("Warvito/radimagenet-models", model="radimagenet_resnet50", verbose=True, trust_repo=True)
        else:
            feature_network = torchvision.models.squeezenet1_1(pretrained=True)
        feature_network.to(device)
        feature_network.eval()
        return feature_network


class FidTransformBuilder:
    """Build the MONAI preprocessing transforms applied before 2.5D FID feature extraction."""

    def build(
        self,
        target_shape: tuple,
        resampling_spacing: tuple | None = None,
        enable_padding: bool = True,
        enable_center_cropping: bool = True,
    ) -> Compose:
        """Compose load/orient/spacing/pad/crop/scale transforms matching the FID CLI flags."""
        transform_list = [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
        ]
        if resampling_spacing is not None:
            transform_list.append(Spacingd(keys=["image"], pixdim=resampling_spacing, mode=["bilinear"]))
        if enable_padding:
            transform_list.append(SpatialPadd(keys=["image"], spatial_size=target_shape, mode="constant", value=-1000))
        if enable_center_cropping:
            transform_list.append(CenterSpatialCropd(keys=["image"], roi_size=target_shape))
        transform_list.append(ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=1000, b_min=-1000, b_max=1000, clip=True))
        return Compose(transform_list)


class DistributedFeatureCollector:
    """Pad and all-gather per-rank feature tensors across the process group, trimming back to real sizes."""

    def __init__(self, padder: FeatureTensorPadder | None = None) -> None:
        self.padder = padder if padder is not None else FeatureTensorPadder()

    def gather(self, features: list[torch.Tensor], device: torch.device) -> list[list[torch.Tensor]]:
        """Return, for each feature tensor, the list of per-rank tensors gathered in rank order."""
        world_size = dist.get_world_size()

        # 1) Gather local feature sizes across ranks
        local_sizes = []
        for ft_idx in range(len(features)):
            local_size = torch.tensor([features[ft_idx].shape[0]], dtype=torch.int64, device=device)
            local_sizes.append(local_size)

        all_sizes = []
        for ft_idx in range(len(features)):
            rank_sizes = [torch.tensor([0], dtype=torch.int64, device=device) for _ in range(world_size)]
            dist.all_gather(rank_sizes, local_sizes[ft_idx])
            all_sizes.append(rank_sizes)

        # 2) Pad and gather all features
        all_tensors_list = []
        for ft_idx, ft in enumerate(features):
            max_size = max(all_sizes[ft_idx]).item()
            ft_padded = self.padder.pad(ft, max_size)

            gather_list = [torch.empty_like(ft_padded) for _ in range(world_size)]
            dist.all_gather(gather_list, ft_padded)

            # Trim each gather back to the real size
            for rk in range(world_size):
                gather_list[rk] = gather_list[rk][: all_sizes[ft_idx][rk], :]

            all_tensors_list.append(gather_list)
        return all_tensors_list
