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

"""19-d mask conditioning: anatomy size slots, demographic slots and their validation helpers."""

from __future__ import annotations

import logging

import torch

# v2 anatomy conditioning slot order (14 slots: 9 organs + 5 tumors).
# Matches ANATOMY_ORGANS in the training diff_model_train.py.
ANATOMY_SIZE_IDX = {
    "liver": 0,
    "spleen": 1,
    "stomach": 2,
    "pancreas": 3,
    "colon": 4,
    "left kidney": 5,
    "right kidney": 6,
    "lung": 7,
    "gallbladder": 8,
    "lung tumor": 9,
    "pancreatic tumor": 10,
    "hepatic tumor": 11,
    "colon cancer primaries": 12,
    "bone lesion": 13,
}
N_ANATOMY = 14  # 9 organs + 5 tumors
N_DEMOG = 5  # age, sex, weight, bmi, height
N_COND = N_ANATOMY + N_DEMOG  # 19

# Fixed demographics normalization ranges (lo=0, hi listed below). Must match
# the training demographics_transform.py DEFAULT_RANGES / build_manifest.py NORM_RANGE.
DEMOGRAPHICS_MAX = {"age": 120.0, "weight": 200.0, "bmi": 75.0, "height": 200.0}
DEMOGRAPHICS_SLOTS = {"age": 0, "sex": 1, "weight": 2, "bmi": 3, "height": 4}

# Tumor conditioning slots 9-13 -> MAISI tumour labels (23, 24, 26, 27, 128).
TUMOR_SLOT_LABELS = ((9, 23), (10, 24), (11, 26), (12, 27), (13, 128))


class MaskConditioningBuilder:
    """Build the 19-d mask conditioning vector ``[anatomy(14) | demographics(5)]``."""

    def validate_controllable_anatomy(self, controllable_anatomy_size) -> None:
        """Raise when a controllable-anatomy name is not a v2 conditioning slot name."""
        for organ_and_size in controllable_anatomy_size:
            organ = organ_and_size[0]
            if organ not in ANATOMY_SIZE_IDX:
                valid = sorted(ANATOMY_SIZE_IDX.keys())
                raise ValueError(f"controllable_anatomy_size organ '{organ}' is not a valid conditioning name. Valid names: {valid}")

    def labels_for(self, controllable_anatomy_size, label_dict) -> list[int]:
        """Return label ints to verify in the generated mask for the requested conditioning."""
        return [label_dict[organ_and_size[0]] for organ_and_size in controllable_anatomy_size if organ_and_size[0] in label_dict]

    def build(self, controllable_anatomy_size, controllable_demographics=None) -> list[float]:
        """Build the 19-d conditioning vector from user anatomy-size and demographic inputs.

        Args:
            controllable_anatomy_size: list with at most one ``[organ_name, size]`` pair.
            controllable_demographics: list of ``[name, value]`` demographics in original
                units, or None.

        Returns:
            list: 19-d conditioning vector (unspecified slots are -1.0).
        """
        anatomy_vec = [-1.0] * N_ANATOMY
        logging.info(f"controllable_anatomy_size: {controllable_anatomy_size}")
        for element in controllable_anatomy_size:
            anatomy_name, anatomy_size = element
            anatomy_vec[ANATOMY_SIZE_IDX[anatomy_name]] = float(anatomy_size)

        demog_vec = [-1.0] * N_DEMOG
        for pair in controllable_demographics or []:
            name, value = pair[0], pair[1]
            slot = DEMOGRAPHICS_SLOTS[name]
            if name == "sex":
                demog_vec[slot] = 1.0 if str(value).upper() == "M" else 0.0
            else:
                demog_vec[slot] = float(min(1.0, max(0.0, value / DEMOGRAPHICS_MAX[name])))

        conditioning = anatomy_vec + demog_vec
        logging.info(f"mask conditioning 19-d: {[round(v, 3) for v in conditioning]}")
        return conditioning


class TumorConditionTargetResolver:
    """Resolve the MAISI target-tumour label encoded by conditioning slots 9-13."""

    def resolve(self, conditioning) -> int | None:
        """Return the requested tumour label, or None when all tumour slots are unspecified."""
        if isinstance(conditioning, torch.Tensor):
            values = conditioning.squeeze().float().cpu()
        else:
            values = torch.tensor(conditioning, dtype=torch.float32)
        target_tumor_label = None
        for idx, maisi_label in TUMOR_SLOT_LABELS:
            if values[idx].item() != -1.0:
                target_tumor_label = maisi_label
        return target_tumor_label
