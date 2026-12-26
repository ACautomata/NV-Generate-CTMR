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

"""Validation rules and loading for user-provided masks fed to the mask-conditioned image LDM."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from monai.data import MetaTensor
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    ResizeWithPadOrCrop,
    Spacing,
)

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


USER_MASK_FORMAT_WARNING = """\

╔══════════════════════════════════════════════════════════════════════════════╗
║  USER-PROVIDED MASK FORMAT REQUIREMENTS                                      ║
╚══════════════════════════════════════════════════════════════════════════════╝

Your mask MUST follow the MAISI label format for the generated image to be
meaningful. The CLI will warn (not error) on most violations and try to fix
them, but the output quality depends on the mask matching these rules:

  1. File format     : NIfTI (.nii or .nii.gz), 1-channel, integer dtype
  2. Label vocabulary: MAISI 132-class (see configs/label_dict.json).
                       Common values:  0=background, 1=liver, 3=spleen,
                       4=pancreas, 5=right kidney, 14=left kidney,
                       28-32=lung lobes, 33-57=vertebrae, 132=airway,
                       200=body (special anomalous value)
  3. Shape (dim)     : dim[0]==dim[1], dim[0] in {256, 384, 512},
                       dim[2] in {128, 256, 384, 512, 640, 768}
  4. Spacing (mm)    : spacing[0]==spacing[1] in [0.5, 3.0],
                       spacing[2] in [0.5, 5.0]
  5. Orientation     : will be reoriented to RAS internally; any input OK

If your mask comes from NV-Segment-CTMR/TotalSegmentator with different label
values, you'll need to remap it first. See
nvgenerate.mask.augmentation.TensorLabelRemapper and
configs/label_dict_124_to_132.json.

If shape/spacing don't match the constraints above, the CLI will auto-resample
to the nearest valid target — this degrades label boundary quality. Pre-
resampling your mask yourself to a valid target gives the best results.
"""


@dataclass
class ValidatedUserMask:
    """A user-provided mask tensor together with the target shape and spacing it was validated against."""

    label: MetaTensor
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    source_path: str


class UserMaskLoader:
    """Load a user mask NIfTI, validate its labels/shape/spacing and resample it to a valid grid if needed."""

    def __init__(self, target_validator: UserMaskTargetValidator | None = None) -> None:
        self.target_validator = target_validator if target_validator is not None else UserMaskTargetValidator()

    def load(self, label_path: str | Path) -> ValidatedUserMask:
        """Load + validate a user-provided mask NIfTI and return the (possibly resampled) tensor."""
        path = Path(label_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Mask file not found: {path}")

        # Load as a MetaTensor with RAS orientation + integer dtype.
        transforms = Compose(
            [
                LoadImaged(keys=["label"], image_only=True),
                EnsureChannelFirstd(keys=["label"]),
                Orientationd(keys=["label"], axcodes="RAS"),
                EnsureTyped(keys=["label"], dtype=torch.long),
            ]
        )
        data = transforms({"label": str(path)})
        label = data["label"]  # shape (1, H, W, D)

        current_shape = tuple(label.shape[1:])
        # L2 norm of each affine column gives true voxel spacing regardless of any
        # residual rotation in the affine — Orientationd reorders/flips axes but
        # does not strip rotation for oblique acquisitions, so affine[i, i] alone
        # underestimates spacing for oblique scans.
        current_spacing = tuple(float(torch.norm(label.affine[:3, i])) for i in range(3))
        print(f"[validate] loaded {path.name}: shape={current_shape}, spacing={current_spacing}", file=sys.stderr)

        # Check label vocabulary
        unique_labels = torch.unique(label).tolist()
        unique_label_ints = {int(value) for value in unique_labels}
        unknown = self.target_validator.unknown_labels(unique_labels)
        if unknown:
            print(
                f"[validate] ⚠️  mask contains {len(unknown)} label value(s) outside the MAISI 132-class vocabulary: "
                f"{unknown[:10]}{'...' if len(unknown) > 10 else ''}",
                file=sys.stderr,
            )
            print(
                "[validate]    These will be passed through unchanged — generated image quality on unknown labels is unpredictable.",
                file=sys.stderr,
            )
        else:
            print(f"[validate] ✓ all {len(unique_labels)} unique label values are in the MAISI 132-class vocabulary.", file=sys.stderr)

        # The released CT ControlNet expects label 200 (body envelope) for every body
        # voxel not labeled with a specific organ. Missing it is the single most common
        # mistake — see nvgenerate.mask.body_envelope.BodyEnvelopeBuilder.
        if 200 not in unique_label_ints:
            print(
                "[validate] ⚠️  mask does NOT contain label 200 (body envelope). The released CT "
                "ControlNet expects label 200 on every body voxel not assigned a specific organ. "
                "Generated image quality will be poor without it — add the body envelope "
                "(nvgenerate.mask.body_envelope.BodyEnvelopeBuilder) to the mask first. "
                "See skills/infer_image-from-mask.md.",
                file=sys.stderr,
            )

        # Check shape + spacing constraints
        if self.target_validator.is_valid(current_shape, current_spacing):
            print("[validate] ✓ shape + spacing already match a valid target — no resample needed.", file=sys.stderr)
            target_shape = current_shape
            target_spacing = current_spacing
            resampled = label
        else:
            target_shape, target_spacing = self.target_validator.suggest(current_shape, current_spacing)
            print(
                f"[validate] ⚠️  shape/spacing not in the model's valid set. Auto-resampling:\n"
                f"           shape    {current_shape} → {target_shape}\n"
                f"           spacing  {current_spacing} → {target_spacing}\n"
                f"[validate]    Auto-resampling degrades label boundaries; pre-resampling yourself gives better results.",
                file=sys.stderr,
            )
            resampled = Spacing(pixdim=tuple(target_spacing), mode="nearest")(label)
            resampled = ResizeWithPadOrCrop(spatial_size=tuple(target_shape))(resampled)

        # Add batch dim: (1, H, W, D) → (1, 1, H, W, D)
        if resampled.ndim == 4:
            resampled = resampled.unsqueeze(0)

        return ValidatedUserMask(
            label=resampled,
            shape=tuple(target_shape),
            spacing=tuple(target_spacing),
            source_path=str(path),
        )
