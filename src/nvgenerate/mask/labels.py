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

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from monai.config import DtypeLike, NdarrayOrTensor
from monai.utils import TransformBackends, convert_data_type, convert_to_dst_type, get_equivalent_dtype
from torch import Tensor


class MapLabelValue:
    """Map label values to another set of values.

    For example, map [3, 2, 1] to [0, 1, 2], [1, 2, 3] -> [0.5, 1.5, 2.5], ["label3", "label2", "label1"] -> [0, 1, 2],
    [3.5, 2.5, 1.5] -> ["label0", "label1", "label2"], etc.
    The label data must be numpy array or array-like data and the output data will be numpy array.
    """

    backend = [TransformBackends.NUMPY, TransformBackends.TORCH]

    def __init__(self, orig_labels: Sequence, target_labels: Sequence, dtype: DtypeLike = np.float32) -> None:
        """
        Args:
            orig_labels: original labels that map to others.
            target_labels: expected label values, 1: 1 map to the `orig_labels`.
            dtype: convert the output data to dtype, default to float32.
                if dtype is from PyTorch, the transform will use the pytorch backend, else with numpy backend.
        """
        if len(orig_labels) != len(target_labels):
            raise ValueError("orig_labels and target_labels must have the same length.")

        self.orig_labels = orig_labels
        self.target_labels = target_labels
        self.pair = tuple((o, t) for o, t in zip(self.orig_labels, self.target_labels) if o != t)
        type_dtype = type(dtype)
        if getattr(type_dtype, "__module__", "") == "torch":
            self.use_numpy = False
            self.dtype = get_equivalent_dtype(dtype, data_type=torch.Tensor)
        else:
            self.use_numpy = True
            self.dtype = get_equivalent_dtype(dtype, data_type=np.ndarray)

    def __call__(self, img: NdarrayOrTensor) -> NdarrayOrTensor:
        """Apply the label mapping to the input image."""
        if self.use_numpy:
            img_np, *_ = convert_data_type(img, np.ndarray)
            _out_shape = img_np.shape
            img_flat = img_np.flatten()
            try:
                out_flat = img_flat.astype(self.dtype)
            except ValueError:
                # can't copy unchanged labels as the expected dtype is not supported, must map all the label values
                out_flat = np.zeros(shape=img_flat.shape, dtype=self.dtype)
            for o, t in self.pair:
                out_flat[img_flat == o] = t
            out_t = out_flat.reshape(_out_shape)
        else:
            img_t, *_ = convert_data_type(img, torch.Tensor)
            out_t = img_t.detach().clone().to(self.dtype)  # type: ignore
            for o, t in self.pair:
                out_t[img_t == o] = t
        out, *_ = convert_to_dst_type(src=out_t, dst=img, dtype=self.dtype)
        return out


class LabelRemapper:
    """Remap a batched label tensor using ``(orig, target)`` label pairs."""

    def __init__(self, pairs: Sequence[tuple[int, int]]) -> None:
        self.mapper = MapLabelValue(
            orig_labels=[pair[0] for pair in pairs],
            target_labels=[pair[1] for pair in pairs],
            dtype=torch.long,
        )

    def remap(self, mask: Tensor) -> Tensor:
        """Return the remapped ``mask`` (shape [B, C, ...]) on the original device."""
        return self.mapper(mask[0, ...])[None, ...].to(mask.device)


class OrganLabelFilterer:
    """Filter a mask to keep only the specified anatomy label ids."""

    def filter(self, combine_label: Tensor, anatomy_list: Sequence[int]) -> Tensor:
        """Zero all labels not in ``anatomy_list`` and fold the rest into 1..N ids."""
        combine_label = combine_label.long()
        for i in range(len(anatomy_list)):
            organ = anatomy_list[i]
            combine_label[combine_label == organ] = -(i + 1)
        combine_label[combine_label > 0] = 0
        combine_label = -combine_label
        return combine_label


class LabelMappingFile:
    """Read a MAISI label-remap JSON file (name -> [orig_label, target_label])."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_pairs(self) -> list[tuple[int, int]]:
        """Return the ``(orig, target)`` label pairs stored in the JSON file."""
        with self.path.open(encoding="utf-8") as handle:
            mapping_dict = json.load(handle)
        return [(int(pair[0]), int(pair[1])) for pair in mapping_dict.values()]

    def build_remapper(self) -> LabelRemapper:
        """Build a label remapper from the JSON file."""
        return LabelRemapper(self.load_pairs())
