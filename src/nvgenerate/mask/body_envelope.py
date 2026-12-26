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
from monai.transforms.utils import get_largest_connected_component_mask
from scipy import ndimage

from nvgenerate.mask.morphology import MaskMorphology


class BodyEnvelopeBuilder:
    """Add the body envelope label (default 200) to a segmentation mask.

    The released MAISI CT ControlNet expects every body voxel that is NOT
    labeled by a specific organ to carry label 200 (the "body" / outer-body
    label). nv-segment-ct produces ~117 organ labels in the MAISI vocabulary
    but never the body envelope, so users must add it before running
    ``ldm_conditional_sample_one_image_from_mask``.

    Steps (find-air-then-invert with a two-stage bed/table cleanup):

      1. **Air mask**: largest connected component of voxels with
         ``CT < hu_threshold`` (default -800 HU). Closed via dilate->erode
         so air pockets internal to organs don't fragment it.
      2. **Force-not-air**: labeled voxels (``seg_mask > 0``) are removed
         from the air mask -- they're body, not air.
      3. **Body = NOT air**.
      4. **Bed/table cleanup**: erode (shrinks body away from the bed),
         take largest CC (drops the bed), dilate back (restores body size).
      5. **Internal-hole close**: dilate->erode to seal small gas pockets.
      6. **Force-include labels**: labeled voxels are forced inside body.
      7. **Fill**: every voxel inside the silhouette that the segmentation
         didn't already label is set to ``body_label``.
      8. **Table detection** (safety net): if the air-density CT table leaked
         into the body, it shows up as connected components of body voxels
         that are actually air (``CT < hu_threshold``); drop EVERY such
         component that is ``>= table_frac_thresh`` of the body.
    """

    def __init__(
        self,
        body_label: int = 200,
        hu_threshold: float = -800.0,
        closing_kernel: int = 3,
        bed_cleanup_kernel: int = 5,
        table_frac_thresh: float = 0.05,
        seg_has_lung: bool = True,
        morphology: MaskMorphology | None = None,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.body_label = body_label
        self.hu_threshold = hu_threshold
        self.closing_kernel = closing_kernel
        self.bed_cleanup_kernel = bed_cleanup_kernel
        self.table_frac_thresh = table_frac_thresh
        self.seg_has_lung = seg_has_lung
        self.morphology = morphology if morphology is not None else MaskMorphology(device)

    def add_envelope(self, seg_mask: np.ndarray | torch.Tensor, ct_image: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return a copy of ``seg_mask`` with non-organ body voxels labeled ``body_label``.

        ``seg_mask`` and ``ct_image`` are ``(H, W, D)`` volumes (numpy ndarray or torch Tensor);
        ``ct_image`` is in HU. When ``seg_has_lung`` is False the table-detection step is skipped.
        """
        device = self.morphology.device
        seg_np = seg_mask.detach().cpu().numpy() if isinstance(seg_mask, torch.Tensor) else np.asarray(seg_mask)
        ct_np = ct_image.detach().cpu().numpy() if isinstance(ct_image, torch.Tensor) else np.asarray(ct_image)
        if seg_np.shape != ct_np.shape:
            raise ValueError(f"seg_mask and ct_image must have the same shape; got {seg_np.shape} vs {ct_np.shape}")
        orig_dtype = seg_np.dtype

        seg_t = torch.from_numpy(seg_np > 0).to(device)

        # 1. Air mask: largest CC of (CT < hu_threshold), closed.
        air_np = get_largest_connected_component_mask(
            (ct_np < self.hu_threshold).astype(np.float32),
            connectivity=None,
            num_components=1,
        )
        air_t = torch.from_numpy(np.asarray(air_np, dtype=np.float32)).to(device)
        air_t = self.morphology.dilate(air_t, filter_size=self.closing_kernel, pad_value=0.0)
        air_t = self.morphology.erode(air_t, filter_size=self.closing_kernel, pad_value=1.0)

        # 2. Force labeled voxels to be not-air.
        air_t[seg_t] = 0.0

        # 3. Body = NOT air.
        body_t = 1.0 - air_t

        # 4. Bed/table cleanup: erode -> largest CC -> dilate.
        body_t = self.morphology.erode(body_t, filter_size=self.bed_cleanup_kernel, pad_value=0.0)
        body_np = (body_t.detach().cpu().numpy() > 0.5).astype(np.float32)
        body_np = get_largest_connected_component_mask(body_np, connectivity=None, num_components=1)
        body_t = torch.from_numpy(np.asarray(body_np, dtype=np.float32)).to(device)
        body_t = self.morphology.dilate(body_t, filter_size=self.bed_cleanup_kernel, pad_value=0.0)

        # 5. Close remaining internal cavities (lungs / bowel gas) with dilate -> erode.
        body_t = self.morphology.dilate(body_t, filter_size=self.closing_kernel, pad_value=0.0)
        body_t = self.morphology.erode(body_t, filter_size=self.closing_kernel, pad_value=1.0)

        # 6. Force labeled voxels to be inside body.
        body_t[seg_t] = 1.0

        # 7. Fill: every voxel inside the silhouette that's not already labeled
        #    becomes body_label.
        body_np = body_t.detach().cpu().numpy() > 0.5
        out = seg_np.copy()
        out[body_np & (out == 0)] = self.body_label

        # 8. Table detection. The find-air-invert steps above can still leak the air-density CT table into the body —
        #    the air trapped between patient and table is a SEPARATE component from the exterior air, so it reads as
        #    "not air" -> body. Detect it as connected components of body voxels that are actually AIR
        #    (``air_hu = CT < hu_threshold``); since the seg labels the lungs, no legitimate air region is table-sized,
        #    so EVERY air-in-body component >= ``table_frac_thresh`` of the body is table. There can be MORE THAN ONE
        #    (a split table, separate side rails, or a table broken by the patient silhouette), so remove ALL of them.
        if self.seg_has_lung:  # only safe when lungs are labeled (lung air would otherwise look like the table)
            air_hu = ct_np < self.hu_threshold
            air_body = (out == self.body_label) & air_hu
            n_body = int((out == self.body_label).sum())
            if air_body.any() and n_body:
                lbl, ncc = ndimage.label(air_body)
                if ncc:
                    sizes = np.bincount(lbl.ravel())
                    sizes[0] = 0
                    table_ids = np.nonzero(sizes >= self.table_frac_thresh * n_body)[0]
                    if table_ids.size:
                        out[np.isin(lbl, table_ids)] = 0
                        fracs = [round(float(100.0 * sizes[i] / n_body), 1) for i in table_ids]
                        print(
                            f"[add_body_envelope] table detected ({table_ids.size} component(s): {fracs}% of body) -> removed",
                            flush=True,
                        )
        return out.astype(orig_dtype)
