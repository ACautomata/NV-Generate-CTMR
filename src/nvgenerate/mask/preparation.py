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

"""Prepare real masks (Path B): read, resample, augment and attach conditioning tensors."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, Lambdad, LoadImage, LoadImaged, Orientationd

from nvgenerate.mask.anatomy import BodyRegionIndexer
from nvgenerate.mask.augmentation import MaskAugmentor
from nvgenerate.mask.resampling import MaskResampler
from nvgenerate.mask.retrieval import MaskCandidateSelector, MaskDatabaseFinder


@dataclass
class PreparedMask:
    """A prepared mask volume plus the conditioning tensors consumed by the image sampler."""

    label: torch.Tensor
    spacing_tensor: torch.Tensor
    top_region_index_tensor: torch.Tensor | None
    bottom_region_index_tensor: torch.Tensor | None
    modality_tensor: torch.Tensor


@dataclass
class RealMaskSettings:
    """Settings used by the real-mask (Path B) retrieval and preparation flow."""

    body_region: list[str]
    anatomy_labels: list[int]
    spacing: list[float]
    output_size: list[int]
    modality: int
    random_seed: int | None = None
    max_try_time: int = 2
    all_mask_files_json: str = "./configs/database.json"
    all_mask_files_base_dir: str = "./datasets/masks/"


@dataclass
class RealMaskPlan:
    """Selected mask entries and whether they need resampling to the target size/spacing."""

    selected_items: list[dict]
    need_resample: bool


class MaskFileReader:
    """Read stored mask files with the MONAI transforms expected by the image pipeline."""

    def __init__(self, device, include_body_region: bool) -> None:
        self.device = device
        self.val_transforms = self._build_transforms(include_body_region)

    def _build_transforms(self, include_body_region: bool) -> Compose:
        val_transforms_list = [
            LoadImaged(keys=["pseudo_label"]),
            EnsureChannelFirstd(keys=["pseudo_label"]),
            Orientationd(keys=["pseudo_label"], axcodes="RAS"),
            EnsureTyped(keys=["pseudo_label"], dtype=torch.long),
            Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
            Lambdad(keys="spacing", func=lambda x: x * 1e2),
        ]
        if include_body_region:
            val_transforms_list += [
                Lambdad(keys="top_region_index", func=lambda x: torch.FloatTensor(x)),
                Lambdad(keys="bottom_region_index", func=lambda x: torch.FloatTensor(x)),
                Lambdad(keys="top_region_index", func=lambda x: x * 1e2),
                Lambdad(keys="bottom_region_index", func=lambda x: x * 1e2),
            ]
        return Compose(val_transforms_list)

    def read(self, mask_file):
        """Read a candidate mask dict and return ``(label, top, bottom, spacing)`` tensors."""
        val_data = self.val_transforms(mask_file)

        for key in ["pseudo_label", "spacing", "top_region_index", "bottom_region_index"]:
            if isinstance(val_data[key], torch.Tensor):
                val_data[key] = val_data[key].unsqueeze(0).to(self.device)
            else:
                val_data[key] = None

        return (
            val_data["pseudo_label"],
            val_data["top_region_index"],
            val_data["bottom_region_index"],
            val_data["spacing"],
        )


class ClosestMaskResolver:
    """Fallback retrieval: pick candidates closest in FOV/dim/spacing and verify organs survive resampling."""

    def __init__(
        self,
        finder: MaskDatabaseFinder,
        resampler: MaskResampler,
        body_region_indexer: BodyRegionIndexer,
        settings: RealMaskSettings,
    ) -> None:
        self.finder = finder
        self.resampler = resampler
        self.body_region_indexer = body_region_indexer
        self.settings = settings

    def find(self, num_img: int) -> list[dict]:
        """Find the closest matching masks from the database."""
        settings = self.settings
        # first check the database based on anatomy list
        candidates = self.finder.find(
            settings.body_region,
            settings.anatomy_labels,
            settings.spacing,
            settings.output_size,
            False,
            settings.all_mask_files_json,
            settings.all_mask_files_base_dir,
        )

        if len(candidates) < num_img:
            raise ValueError(f"candidate masks are less than {num_img}).")

        # loop through the database and find closest combinations
        new_candidates = []
        for c in candidates:
            diff = 0
            include_c = True
            for axis in range(3):
                if abs(c["dim"][axis]) <= settings.output_size[axis] - 128:
                    # we cannot upsample the mask too much
                    include_c = False
                    break
                # check diff in FOV, major metric
                diff += abs((abs(c["dim"][axis] * c["spacing"][axis]) - settings.output_size[axis] * settings.spacing[axis]) / 10)
                # check diff in dim
                diff += abs((abs(c["dim"][axis]) - settings.output_size[axis]) / 100)
                # check diff in spacing
                diff += abs(abs(c["spacing"][axis]) - settings.spacing[axis])
            if include_c:
                new_candidates.append((c, diff))

        # choose top-2*num_img candidates (at least 5)
        num_candidates = max(settings.max_try_time * num_img, 5)
        new_candidates = sorted(new_candidates, key=lambda x: x[1])

        final_candidates = []
        # check top-2*num_img candidates and update spacing after resampling
        for c, _ in new_candidates:
            c = self._resample_mask_check_organ_list(c)
            if c is not None:
                final_candidates.append(c)
            if len(final_candidates) >= num_candidates:
                break
        if len(final_candidates) == 0:
            raise ValueError("Cannot find body region with given organ list.")
        return final_candidates

    def _resample_mask_check_organ_list(self, mask: dict) -> dict | None:
        """Resample a candidate mask and return it when all required organs survive, else None."""
        image_loader = LoadImage(image_only=True, ensure_channel_first=True)
        label = image_loader(mask["pseudo_label"])
        try:
            label = self.resampler.ensure(label.unsqueeze(0))
        except ValueError as e:
            if "Resampled mask does not contain required class labels" in str(e):
                return None
            else:
                raise e
        # get region_index after resample
        top_region_index, bottom_region_index = self.body_region_indexer.index_from_mask(label)
        mask["top_region_index"] = top_region_index
        mask["bottom_region_index"] = bottom_region_index
        mask["spacing"] = self.settings.spacing
        mask["dim"] = self.settings.output_size
        return mask


class RealMaskProvider:
    """Plan the Path B mask lookup and prepare each selected real mask for the image sampler."""

    def __init__(
        self,
        finder: MaskDatabaseFinder,
        closest_resolver: ClosestMaskResolver,
        selector: MaskCandidateSelector,
        reader: MaskFileReader,
        augmentor: MaskAugmentor,
        resampler: MaskResampler,
        settings: RealMaskSettings,
        device,
    ) -> None:
        self.finder = finder
        self.closest_resolver = closest_resolver
        self.selector = selector
        self.reader = reader
        self.augmentor = augmentor
        self.resampler = resampler
        self.settings = settings
        self.device = device

    def plan(self, num_img: int) -> RealMaskPlan:
        """Find candidates, fall back to closest matches and select mask entries."""
        settings = self.settings
        candidate_mask_files = self.finder.find(
            settings.body_region,
            settings.anatomy_labels,
            settings.spacing,
            settings.output_size,
            True,
            settings.all_mask_files_json,
            settings.all_mask_files_base_dir,
        )
        need_resample = False
        if len(candidate_mask_files) < num_img:
            # if we cannot find enough masks based on the exact match of anatomy list, spacing, and output size,
            # then we will try to find the closest mask in terms of spacing, and output size.
            logging.info("Resample mask file to get desired output size and spacing")
            candidate_mask_files = self.closest_resolver.find(num_img)
            need_resample = True

        selected_mask_files = self.selector.select(candidate_mask_files, num_img)
        logging.info(f"Images will be generated based on {selected_mask_files}.")
        if len(selected_mask_files) < num_img:
            raise ValueError(
                f"len(selected_mask_files) ({len(selected_mask_files)}) < num_img ({num_img}). "
                "This should not happen. Please revisit function select_mask(self, candidate_mask_files, num_img)."
            )
        return RealMaskPlan(selected_items=selected_mask_files, need_resample=need_resample)

    def prepare(self, item: dict, need_resample: bool) -> PreparedMask:
        """Read one selected mask, resample/augment it and attach conditioning tensors."""
        mask_file = item["mask_file"]
        if_aug = item["if_aug"]
        (
            combine_label_or,
            top_region_index_tensor,
            bottom_region_index_tensor,
            spacing_tensor,
        ) = self.reader.read(mask_file)
        if need_resample:
            combine_label_or = self.resampler.ensure(combine_label_or)
        # mask augmentation
        if if_aug:
            combine_label_or = self.augmentor.augment(combine_label_or, self.settings.output_size, self.settings.random_seed)
        modality_tensor = self.settings.modality * torch.ones((1,), dtype=torch.long).to(self.device)
        return PreparedMask(
            label=combine_label_or,
            spacing_tensor=spacing_tensor,
            top_region_index_tensor=top_region_index_tensor,
            bottom_region_index_tensor=bottom_region_index_tensor,
            modality_tensor=modality_tensor,
        )
