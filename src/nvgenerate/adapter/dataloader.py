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
from monai.transforms import Compose, EnsureTyped, Lambdad, LoadImaged, Orientationd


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
