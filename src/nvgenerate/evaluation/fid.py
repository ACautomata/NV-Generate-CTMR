# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.

"""2.5D FID evaluation: slice filtering, intensity normalisation, 2.5D feature extraction, network loading and scoring."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision
from monai.metrics.fid import FIDMetric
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

LOGGER = logging.getLogger("fid_2-5d_ct")
LOGGER.setLevel(logging.INFO)


class EmptySliceFilter:
    """Decide which 2D slices to keep by checking whether their maximum intensity is below a threshold."""

    def drop(self, slices, empty_threshold: float) -> list[bool]:
        """Return a keep-mask for ``slices`` (each ``(B, C, H, W)``) below ``empty_threshold``."""
        outputs = []
        n_drop = 0
        for s in slices:
            largest_unique = torch.max(torch.unique(s))
            if largest_unique < empty_threshold:
                outputs.append(False)
                n_drop += 1
            else:
                outputs.append(True)

        LOGGER.info(f"Empty slice drop rate {round((n_drop / len(slices)) * 100, 1)}%")
        return outputs


class FeatureMapSpatialAverager:
    """Average out the spatial dimensions of a feature map to produce a 1D feature vector."""

    def average(self, x: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
        """Average ``x`` over its trailing spatial dimensions according to its rank (2D to 5D)."""
        dim = len(x.shape)
        # 2D -> no average
        if dim == 2:
            return x
        # 3D -> average over last dim
        if dim == 3:
            return x.mean([2], keepdim=keepdim)
        # 4D -> average over H,W
        if dim == 4:
            return x.mean([2, 3], keepdim=keepdim)
        # 5D -> average over H,W,D
        if dim == 5:
            return x.mean([2, 3, 4], keepdim=keepdim)
        return x


class MedicalnetIntensityNormaliser:
    """Intensity normalisation approach from MedicalNet: (volume - mean) / (std + 1e-5)."""

    def normalise(self, volume: torch.Tensor) -> torch.Tensor:
        """Normalise ``(B, C, H, W)`` or ``(B, C, H, W, D)`` volumes across spatial dims."""
        dim = len(volume.shape)
        if dim == 4:
            mean = volume.mean([2, 3], keepdim=True)
            std = volume.std([2, 3], keepdim=True)
        elif dim == 5:
            mean = volume.mean([2, 3, 4], keepdim=True)
            std = volume.std([2, 3, 4], keepdim=True)
        else:
            return volume
        return (volume - mean) / (std + 1e-5)


class RadimagenetIntensityNormaliser:
    """Intensity normalisation for ``radimagenet_resnet`` (optionally per 2D slice)."""

    def normalise(self, volume: torch.Tensor, norm2d: bool = False) -> torch.Tensor:
        """Normalise ``(B, C, H, W)`` or ``(B, C, H, W, D)`` volumes and subtract the ImageNet mean."""
        LOGGER.info(f"norm2d: {norm2d}")
        dim = len(volume.shape)
        # If norm2d is True, only meaningful for 4D data (B, C, H, W):
        if dim == 4 and norm2d:
            max2d, _ = torch.max(volume, dim=2, keepdim=True)
            max2d, _ = torch.max(max2d, dim=3, keepdim=True)
            min2d, _ = torch.min(volume, dim=2, keepdim=True)
            min2d, _ = torch.min(min2d, dim=3, keepdim=True)
            # Scale each slice to 0..1
            volume = (volume - min2d) / (max2d - min2d + 1e-10)
            # Subtract channel mean
            return self._subtract_mean(volume)
        elif dim == 4:
            # 4D but no per-slice normalization
            max3d = torch.max(volume)
            min3d = torch.min(volume)
            volume = (volume - min3d) / (max3d - min3d + 1e-10)
            return self._subtract_mean(volume)
        # Fallback for e.g. 5D data is simply a min-max over entire volume
        if dim == 5:
            maxval = torch.max(volume)
            minval = torch.min(volume)
            volume = (volume - minval) / (maxval - minval + 1e-10)
            return self._subtract_mean(volume)
        return volume

    def _subtract_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Subtract per-channel means (ImageNet-like: [0.406, 0.456, 0.485]) from a 4D or 5D tensor."""
        mean = [0.406, 0.456, 0.485]
        x[:, 0, ...] -= mean[0]
        x[:, 1, ...] -= mean[1]
        x[:, 2, ...] -= mean[2]
        return x


class Feature2p5dExtractor:
    """Extract 2.5D features from a 3D image by slicing it along the XY, YZ and ZX planes."""

    def __init__(self, feature_network: torch.nn.Module, intensity_normaliser=None, empty_slice_filter=None) -> None:
        self.feature_network = feature_network
        self.intensity_normaliser = intensity_normaliser if intensity_normaliser is not None else RadimagenetIntensityNormaliser()
        self.empty_slice_filter = empty_slice_filter if empty_slice_filter is not None else EmptySliceFilter()
        self.spatial_averager = FeatureMapSpatialAverager()

    def extract(
        self,
        image: torch.Tensor,
        center_slices: bool = False,
        center_slices_ratio: float = 1.0,
        sample_every_k: int = 1,
        xy_only: bool = True,
        drop_empty: bool = False,
        empty_threshold: float = -700,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Extract 2.5D features from a 3D image via XY, YZ and ZX slicing.

        Args:
            image: Input 5D tensor in shape (B, C, H, W, D).
            center_slices: Whether to slice only the center portion of each axis.
            center_slices_ratio: Ratio of slices to keep in the center if ``center_slices`` is True.
            sample_every_k: Downsampling factor along each axis when slicing.
            xy_only: If True, return only the XY-plane features.
            drop_empty: Drop slices that are deemed "empty" below ``empty_threshold``.
            empty_threshold: Threshold to decide emptiness of slices.

        Returns:
            tuple of ``(XY_features, YZ_features, ZX_features)``, with ``None`` entries when not computed.
        """
        LOGGER.info(f"center_slices: {center_slices}, ratio: {center_slices_ratio}")

        # If there's only 1 channel, replicate to 3 channels
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1, 1)

        # Convert from 'RGB'→(R,G,B) to (B,G,R)
        image = image[:, [2, 1, 0], ...]

        _, _, height, width, depth = image.size()
        with torch.no_grad():
            # ---------------------- XY-plane slicing along D ----------------------
            if center_slices:
                start_d = int((1.0 - center_slices_ratio) / 2.0 * depth)
                end_d = int((1.0 + center_slices_ratio) / 2.0 * depth)
                slices = torch.unbind(image[:, :, :, :, start_d:end_d:sample_every_k], dim=-1)
            else:
                slices = torch.unbind(image, dim=-1)

            if drop_empty:
                mapping_index = self.empty_slice_filter.drop(slices, empty_threshold)
            else:
                mapping_index = [True for _ in range(len(slices))]

            images_2d = torch.cat(slices, dim=0)
            images_2d = self.intensity_normaliser.normalise(images_2d)
            images_2d = images_2d[mapping_index]

            feature_image_xy = self.feature_network.forward(images_2d)
            feature_image_xy = self.spatial_averager.average(feature_image_xy, keepdim=False)
            if xy_only:
                return feature_image_xy, None, None

            # ---------------------- YZ-plane slicing along H ----------------------
            if center_slices:
                start_h = int((1.0 - center_slices_ratio) / 2.0 * height)
                end_h = int((1.0 + center_slices_ratio) / 2.0 * height)
                slices = torch.unbind(image[:, :, start_h:end_h:sample_every_k, :, :], dim=2)
            else:
                slices = torch.unbind(image, dim=2)

            if drop_empty:
                mapping_index = self.empty_slice_filter.drop(slices, empty_threshold)
            else:
                mapping_index = [True for _ in range(len(slices))]

            images_2d = torch.cat(slices, dim=0)
            images_2d = self.intensity_normaliser.normalise(images_2d)
            images_2d = images_2d[mapping_index]

            feature_image_yz = self.feature_network.forward(images_2d)
            feature_image_yz = self.spatial_averager.average(feature_image_yz, keepdim=False)

            # ---------------------- ZX-plane slicing along W ----------------------
            if center_slices:
                start_w = int((1.0 - center_slices_ratio) / 2.0 * width)
                end_w = int((1.0 + center_slices_ratio) / 2.0 * width)
                slices = torch.unbind(image[:, :, :, start_w:end_w:sample_every_k, :], dim=3)
            else:
                slices = torch.unbind(image, dim=3)

            if drop_empty:
                mapping_index = self.empty_slice_filter.drop(slices, empty_threshold)
            else:
                mapping_index = [True for _ in range(len(slices))]

            images_2d = torch.cat(slices, dim=0)
            images_2d = self.intensity_normaliser.normalise(images_2d)
            images_2d = images_2d[mapping_index]

            feature_image_zx = self.feature_network.forward(images_2d)
            feature_image_zx = self.spatial_averager.average(feature_image_zx, keepdim=False)

        return feature_image_xy, feature_image_yz, feature_image_zx


class FeatureTensorPadder:
    """Zero-pad a 2D feature map or other tensor along the first dimension to a specified size."""

    def pad(self, tensor: torch.Tensor, max_size: int, padding_value: float = 0.0) -> torch.Tensor:
        """Pad ``tensor`` along dim=0 to ``max_size`` with ``padding_value``."""
        pad_size = [0, 0] * (len(tensor.shape) - 1) + [0, max_size - tensor.shape[0]]
        return F.pad(tensor, pad_size, "constant", padding_value)


class FidScoreReporter:
    """Compute and log the three-plane FID scores and their average on the gathering rank."""

    def report(self, real_features: tuple, synth_features: tuple, output_root_real: str, output_root_synth: str) -> None:
        """Log shapes and FID scores for the XY/YZ/ZX feature sets."""
        real_xy, real_yz, real_zx = real_features
        synth_xy, synth_yz, synth_zx = synth_features
        LOGGER.info(f"Final Real shapes: {real_xy.shape}, {real_yz.shape}, {real_zx.shape}")
        LOGGER.info(f"Final Synth shapes: {synth_xy.shape}, {synth_yz.shape}, {synth_zx.shape}")

        fid = FIDMetric()
        LOGGER.info(f"Computing FID for: {output_root_real} | {output_root_synth}")
        fid_res_xy = fid(synth_xy, real_xy)
        fid_res_yz = fid(synth_yz, real_yz)
        fid_res_zx = fid(synth_zx, real_zx)

        LOGGER.info(f"FID XY: {fid_res_xy}")
        LOGGER.info(f"FID YZ: {fid_res_yz}")
        LOGGER.info(f"FID ZX: {fid_res_zx}")
        fid_avg = (fid_res_xy + fid_res_yz + fid_res_zx) / 3.0
        LOGGER.info(f"FID Avg: {fid_avg}")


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
