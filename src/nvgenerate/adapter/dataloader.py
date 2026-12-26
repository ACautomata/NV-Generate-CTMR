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
import json
import os
from typing import Any

import torch
from monai.data import CacheDataset, DataLoader, partition_dataset
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, Lambdad, LoadImaged, Orientationd


class ControlNetDataLoaderBuilder:
    """Build MONAI train/validation dataloaders for MAISI ControlNet training and batch inference."""

    def build(
        self,
        json_data_list: list[str] | str,
        data_base_dir: list[str] | str,
        batch_size: int = 1,
        fold: int = 0,
        cache_rate: float = 0.0,
        rank: int = 0,
        world_size: int = 1,
        modality_mapping: dict[Any, Any] | None = None,
    ) -> tuple[DataLoader, DataLoader]:
        """Prepare train and validation dataloaders from JSON data-list files.

        Args:
            json_data_list: JSON file (or list of JSON files) listing the data.
            data_base_dir: Base directory (or list of directories) of the files.
            batch_size: Samples per batch.
            fold: Cross-validation fold index.
            cache_rate: Fraction of data cached in memory.
            rank: Current distributed rank.
            world_size: Number of distributed processes.
            modality_mapping: Mapping applied to the ``modality`` field when present.

        Returns:
            A ``(train_loader, val_loader)`` tuple.
        """
        use_ddp = world_size > 1
        if isinstance(json_data_list, list):
            assert isinstance(data_base_dir, list)
            list_train = []
            list_valid = []
            for data_list, data_root in zip(json_data_list, data_base_dir):
                with open(data_list) as f:
                    json_data = json.load(f)["training"]
                train, val = self.add_data_dir_to_paths(json_data, data_root, fold)
                list_train += train
                list_valid += val
        else:
            with open(json_data_list) as f:
                json_data = json.load(f)["training"]
            list_train, list_valid = self.add_data_dir_to_paths(json_data, data_base_dir, fold)

        common_transform = [
            LoadImaged(keys=["image", "label"], image_only=True, ensure_channel_first=True),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            EnsureTyped(keys=["label"], dtype=torch.long, track_meta=True),
            Lambdad(keys="top_region_index", func=lambda x: torch.FloatTensor(x), allow_missing_keys=True),
            Lambdad(keys="bottom_region_index", func=lambda x: torch.FloatTensor(x), allow_missing_keys=True),
            Lambdad(keys="spacing", func=lambda x: torch.FloatTensor(x)),
            Lambdad(keys=["top_region_index", "bottom_region_index", "spacing"], func=lambda x: x * 1e2, allow_missing_keys=True),
            Lambdad(keys=["modality"], func=lambda x: modality_mapping[x], allow_missing_keys=True),
            EnsureTyped(keys=["modality"], dtype=torch.long, allow_missing_keys=True),
        ]
        train_transforms, val_transforms = Compose(common_transform), Compose(common_transform)

        if use_ddp:
            list_train = partition_dataset(
                data=list_train,
                shuffle=True,
                num_partitions=world_size,
                even_divisible=True,
            )[rank]
        train_ds = CacheDataset(data=list_train, transform=train_transforms, cache_rate=cache_rate, num_workers=8)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
        if use_ddp:
            list_valid = partition_dataset(
                data=list_valid,
                shuffle=True,
                num_partitions=world_size,
                even_divisible=False,
            )[rank]
        val_ds = CacheDataset(
            data=list_valid,
            transform=val_transforms,
            cache_rate=cache_rate,
            num_workers=8,
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
        return train_loader, val_loader

    def add_data_dir_to_paths(
        self,
        list_files: list[dict[str, Any]],
        data_dir: str,
        fold: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Join ``data_dir`` onto image/label entries and optionally split by fold."""
        new_list_files = copy.deepcopy(list_files)
        if fold is not None:
            new_list_files_train: list[dict[str, Any]] = []
            new_list_files_val: list[dict[str, Any]] = []
        for entry in new_list_files:
            entry["image"] = os.path.join(data_dir, entry["image"])

            if "label" in entry:
                entry["label"] = os.path.join(data_dir, entry["label"])
            if fold is not None:
                if entry["fold"] == fold:
                    new_list_files_val.append(copy.deepcopy(entry))
                else:
                    new_list_files_train.append(copy.deepcopy(entry))
        if fold is not None:
            return new_list_files_train, new_list_files_val
        return new_list_files, []


class LatentDiffusionDataLoaderBuilder:
    """Build MONAI train data loaders for latent diffusion UNet training from a JSON data list."""

    def load_filenames(self, data_list_path: str) -> list[str]:
        """Load the ``training`` image list from ``data_list_path`` and map to ``_emb.nii.gz`` latent names."""
        with open(data_list_path) as file:
            json_data = json.load(file)
        filenames_train = json_data["training"]
        return [entry["image"].replace(".nii.gz", "_emb.nii.gz") for entry in filenames_train]

    def collect_files(
        self,
        filenames_train: list[str],
        embedding_base_dir: str,
        include_body_region: bool = False,
        include_modality: bool = True,
    ) -> list[dict[str, Any]]:
        """Build dataset entries for existing embeddings plus their sidecar JSON metadata paths."""
        train_files: list[dict[str, Any]] = []
        for filename in filenames_train:
            str_img = os.path.join(embedding_base_dir, filename)
            if not os.path.exists(str_img):
                continue

            str_info = os.path.join(embedding_base_dir, filename) + ".json"
            train_files_i: dict[str, Any] = {"image": str_img, "spacing": str_info}
            if include_body_region:
                train_files_i["top_region_index"] = str_info
                train_files_i["bottom_region_index"] = str_info
            if include_modality:
                train_files_i["modality"] = str_info
            train_files.append(train_files_i)
        return train_files

    def build(
        self,
        train_files: list[dict[str, Any]],
        device,
        cache_rate: float,
        num_workers: int = 2,
        batch_size: int = 1,
        include_body_region: bool = False,
        include_modality: bool = True,
        modality_mapping: dict | None = None,
    ) -> DataLoader:
        """Create the cache dataset and shuffled training data loader.

        Sidecar JSON files supply ``spacing``, ``top_region_index``,
        ``bottom_region_index`` and ``modality``; spacing and region indices are
        scaled by 1e2 and modality is mapped through ``modality_mapping``.
        """
        train_transforms_list = [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Lambdad(keys="spacing", func=lambda x: self._load_data_from_file(x, "spacing")),
            Lambdad(keys="spacing", func=lambda x: x * 1e2),
        ]
        if include_body_region:
            train_transforms_list += [
                Lambdad(keys="top_region_index", func=lambda x: self._load_data_from_file(x, "top_region_index")),
                Lambdad(keys="bottom_region_index", func=lambda x: self._load_data_from_file(x, "bottom_region_index")),
                Lambdad(keys="top_region_index", func=lambda x: x * 1e2),
                Lambdad(keys="bottom_region_index", func=lambda x: x * 1e2),
            ]
        if include_modality:
            train_transforms_list += [
                Lambdad(keys="modality", func=lambda x: modality_mapping[self._load_data_from_file(x, "modality", False)]),
                EnsureTyped(keys=["modality"], dtype=torch.long),
            ]
        train_transforms = Compose(train_transforms_list)

        train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_rate=cache_rate, num_workers=num_workers)
        return DataLoader(train_ds, num_workers=6, batch_size=batch_size, shuffle=True)

    def _load_data_from_file(self, file_path: str, key: str, convert_to_float: bool = True):
        with open(file_path) as file:
            if convert_to_float:
                return torch.FloatTensor(json.load(file)[key])
            return json.load(file)[key]
