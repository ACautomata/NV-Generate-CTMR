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
import torch
from scipy import stats

from nvgenerate.mask.morphology import MaskMorphology


class MaskGenerationPostProcessor:
    """Refine a generated mask volume: body mask, tumor and organ post-processing."""

    def __init__(self, morphology: MaskMorphology) -> None:
        self.morphology = morphology

    def post_process(self, volume_t: np.ndarray, target_tumor_label: int | None = None) -> np.ndarray:
        """Post-process a generated ``(H, W, D)`` label volume.

        Args:
            volume_t: Input volume containing organ and tumor labels.
            target_tumor_label: Label of the target tumor, if any.

        Returns:
            Post-processed volume with refined organ and tumor labels.
        """
        device = self.morphology.device
        morphology = self.morphology
        # assume volume_t is np array with shape (H,W,D)
        hepatic_vessel = volume_t == 25
        airway = volume_t == 132

        # ------------ refine body mask pred
        body_region_mask = morphology.erode(torch.from_numpy(volume_t > 0).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
        body_region_mask, _ = morphology.suppress_non_largest_components(body_region_mask, [1])
        body_region_mask = (
            morphology.dilate(torch.from_numpy(body_region_mask).to(device), filter_size=3, pad_value=0.0).cpu().numpy().astype(np.long)
        )
        volume_t = volume_t * body_region_mask

        # ------------ refine tumor pred
        tumor_organ_dict = {23: 28, 24: 4, 26: 1, 27: 62, 128: 200}
        for t in [23, 24, 26, 27, 128]:
            if t != target_tumor_label:
                volume_t[volume_t == t] = tumor_organ_dict[t]
            else:
                volume_t[morphology.fill_by_closing(volume_t, target_label=t)] = t
                volume_t[morphology.fill_by_closing(volume_t, target_label=t)] = t
        # we only keep the largest connected componet for tumors except hepatic tumor and bone lesion
        if target_tumor_label != 26 and target_tumor_label != 128:
            volume_t, _ = morphology.suppress_non_largest_components(volume_t, [target_tumor_label], default_val=200)
        target_tumor = volume_t == target_tumor_label

        # ------------ remove undesired organ pred
        # general post-process non-largest components suppression
        # process 4 ROI organs + spleen + 2 kidney + 5 lung lobes + duodenum + inferior vena cava
        oran_list = [1, 4, 10, 12, 3, 28, 29, 30, 31, 32, 5, 14, 13, 6, 7, 8, 9, 10]
        if target_tumor_label != 128:
            oran_list += list(range(33, 60))  # + list(range(63,87))
        data, _ = morphology.suppress_non_largest_components(volume_t, oran_list, default_val=200)  # 200 is body region
        organ_remove_mask = (volume_t - data).astype(np.bool_)
        # process intestinal system (stomach 12, duodenum 13, small bowel 19, colon 62)
        intestinal_mask_ = (data == 12).astype(np.long) + (data == 13).astype(np.long) + (data == 19).astype(np.long) + (data == 62).astype(np.long)
        intestinal_mask, _ = morphology.suppress_non_largest_components(intestinal_mask_, [1], default_val=0)
        # process small bowel 19
        small_bowel_remove_mask = (data == 19).astype(np.long) - (data == 19).astype(np.long) * intestinal_mask
        # process colon 62
        colon_remove_mask = (data == 62).astype(np.long) - (data == 62).astype(np.long) * intestinal_mask
        intestinal_remove_mask = (small_bowel_remove_mask + colon_remove_mask).astype(np.bool_)
        data[intestinal_remove_mask] = 200

        # ------------ full correponding organ in removed regions
        for organ_label in oran_list:
            data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label

        if target_tumor_label == 23 and np.sum(target_tumor) > 0:
            # speical process for cases with lung tumor
            dia_lung_tumor_mask = morphology.dilate(torch.from_numpy(data == 23).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
            tmp = (data * (dia_lung_tumor_mask.astype(np.long) - (data == 23).astype(np.long))).astype(np.float32).flatten()
            tmp[tmp == 0] = float("nan")
            mode = int(stats.mode(tmp.flatten(), nan_policy="omit")[0])
            if mode in [28, 29, 30, 31, 32]:
                dia_lung_tumor_mask = morphology.dilate(torch.from_numpy(dia_lung_tumor_mask).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
                lung_remove_mask = dia_lung_tumor_mask.astype(np.long) - (data == 23).astype(np.long).astype(np.long)
                data[morphology.fill_by_removed_mask(data, target_label=mode, remove_mask=lung_remove_mask)] = mode
            dia_lung_tumor_mask = morphology.dilate(torch.from_numpy(dia_lung_tumor_mask).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
            data[
                morphology.fill_by_removed_mask(
                    data,
                    target_label=23,
                    remove_mask=dia_lung_tumor_mask * organ_remove_mask,
                )
            ] = 23
            for organ_label in [28, 29, 30, 31, 32]:
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label

        if target_tumor_label == 26 and np.sum(target_tumor) > 0:
            # speical process for cases with hepatic tumor
            # process liver 1
            data[morphology.fill_by_removed_mask(data, target_label=1, remove_mask=intestinal_remove_mask)] = 1
            data[morphology.fill_by_removed_mask(data, target_label=1, remove_mask=intestinal_remove_mask)] = 1
            # process spleen 2
            data[morphology.fill_by_removed_mask(data, target_label=3, remove_mask=organ_remove_mask)] = 3
            data[morphology.fill_by_removed_mask(data, target_label=3, remove_mask=organ_remove_mask)] = 3
            dia_tumor_mask = (
                morphology.dilate(
                    torch.from_numpy(data == target_tumor_label).to(device),
                    filter_size=3,
                    pad_value=0.0,
                )
                .cpu()
                .numpy()
            )
            dia_tumor_mask = morphology.dilate(torch.from_numpy(dia_tumor_mask).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
            data[
                morphology.fill_by_removed_mask(
                    data,
                    target_label=target_tumor_label,
                    remove_mask=dia_tumor_mask * organ_remove_mask,
                )
            ] = target_tumor_label
            # refine hepatic tumor
            hepatic_tumor_vessel_liver_mask_ = (data == 26).astype(np.long) + (data == 25).astype(np.long) + (data == 1).astype(np.long)
            hepatic_tumor_vessel_liver_mask_ = (hepatic_tumor_vessel_liver_mask_ > 1).astype(np.long)
            hepatic_tumor_vessel_liver_mask, _ = morphology.suppress_non_largest_components(
                hepatic_tumor_vessel_liver_mask_,
                [1],
                default_val=0,
            )
            removed_region = (hepatic_tumor_vessel_liver_mask_ - hepatic_tumor_vessel_liver_mask).astype(np.bool_)
            data[removed_region] = 200
            target_tumor = (target_tumor * hepatic_tumor_vessel_liver_mask).astype(np.bool_)
            # refine liver
            data[morphology.fill_by_closing(data, target_label=1)] = 1
            data[morphology.fill_by_closing(data, target_label=1)] = 1
            data[morphology.fill_by_closing(data, target_label=1)] = 1

        if target_tumor_label == 27 and np.sum(target_tumor) > 0:
            # speical process for cases with colon tumor
            dia_tumor_mask = (
                morphology.dilate(
                    torch.from_numpy(data == target_tumor_label).to(device),
                    filter_size=3,
                    pad_value=0.0,
                )
                .cpu()
                .numpy()
            )
            dia_tumor_mask = morphology.dilate(torch.from_numpy(dia_tumor_mask).to(device), filter_size=3, pad_value=0.0).cpu().numpy()
            data[
                morphology.fill_by_removed_mask(
                    data,
                    target_label=target_tumor_label,
                    remove_mask=dia_tumor_mask * organ_remove_mask,
                )
            ] = target_tumor_label

        if target_tumor_label == 129 and np.sum(target_tumor) > 0:
            # speical process for cases with kidney tumor
            for organ_label in [5, 14]:
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label
                data[morphology.fill_by_closing(data, target_label=organ_label)] = organ_label
        # TODO: current model does not support hepatic vessel by size control.
        # we treat it as liver for better visiaulization
        print(
            "Current model does not support hepatic vessel by size control, "
            "so we treat generated hepatic vessel as part of liver for better visiaulization."
        )
        data[hepatic_vessel] = 1
        data[airway] = 132
        if target_tumor_label is not None:
            data[target_tumor] = target_tumor_label

        return data
