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

"""Validation rules for user-provided masks fed to the mask-conditioned image LDM."""

from __future__ import annotations

VALID_DIM_XY = (256, 384, 512)
VALID_DIM_Z = (128, 256, 384, 512, 640, 768)
VALID_SPACING_XY_RANGE = (0.5, 3.0)
VALID_SPACING_Z_RANGE = (0.5, 5.0)
# MAISI 132-class label vocabulary — values that should appear in a valid mask.
MAISI_VALID_LABELS = frozenset(range(0, 133)) | {200}  # 0..132 + body=200


class UserMaskTargetValidator:
    """Check user-mask shape/spacing against the model grid and snap it to the nearest valid target.

    The masked image LDM only accepts a square in-plane shape with an in-plane
    spacing of 0.5-3.0 mm and a z spacing of 0.5-5.0 mm. Masks outside that set
    are auto-resampled to the closest valid target so the field of view stays
    close to the user's input.
    """

    def is_valid(self, shape, spacing) -> bool:
        """Return True when ``shape`` and ``spacing`` already satisfy the model constraints."""
        return (
            shape[0] == shape[1]
            and shape[0] in VALID_DIM_XY
            and shape[2] in VALID_DIM_Z
            and abs(spacing[0] - spacing[1]) < 1e-6
            and VALID_SPACING_XY_RANGE[0] <= spacing[0] <= VALID_SPACING_XY_RANGE[1]
            and VALID_SPACING_Z_RANGE[0] <= spacing[2] <= VALID_SPACING_Z_RANGE[1]
        )

    def suggest(self, current_shape: tuple[int, int, int], current_spacing: tuple[float, float, float]):
        """Snap a user's (shape, spacing) to the closest valid target the model accepts.

        Picks the closest valid dim per axis (so the FOV stays close to the user's),
        then picks a spacing that keeps the original FOV as best it can within the
        allowed range.
        """
        # Snap dim XY: dim[0]==dim[1], both in VALID_DIM_XY
        dim_xy = self._closest((current_shape[0] + current_shape[1]) / 2, VALID_DIM_XY)
        dim_z = self._closest(current_shape[2], VALID_DIM_Z)

        # Match FOV: keep original_fov = original_dim x original_spacing roughly constant.
        original_fov_xy = (current_shape[0] * current_spacing[0] + current_shape[1] * current_spacing[1]) / 2
        original_fov_z = current_shape[2] * current_spacing[2]

        spacing_xy = self._clip(original_fov_xy / dim_xy, *VALID_SPACING_XY_RANGE)
        spacing_z = self._clip(original_fov_z / dim_z, *VALID_SPACING_Z_RANGE)

        return (dim_xy, dim_xy, dim_z), (spacing_xy, spacing_xy, spacing_z)

    def unknown_labels(self, label_values) -> list[int]:
        """Return the sorted label values outside the MAISI 132-class vocabulary."""
        unique = sorted({int(value) for value in label_values})
        return [value for value in unique if value not in MAISI_VALID_LABELS]

    def _closest(self, value: float, allowed) -> float:
        return min(allowed, key=lambda candidate: abs(candidate - value))

    def _clip(self, value: float, low: float, high: float) -> float:
        return max(low, min(high, value))
