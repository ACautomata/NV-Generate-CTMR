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

"""Input validation rules for CT and MR mask generation."""

from __future__ import annotations

import logging

from nvgenerate.mask.conditioning import DEMOGRAPHICS_MAX


class CtMaskInputValidator:
    """Validate input parameters for CT mask generation (v2 model)."""

    def validate(
        self,
        body_region,
        anatomy_list,
        label_dict,
        output_size,
        spacing,
        controllable_anatomy_size=(),
        controllable_demographics=None,
    ) -> None:
        """Validate CT mask/RG generation inputs against the v2 model constraints.

        Args:
            body_region (list): Body regions for Path B (mask DB lookup).
            anatomy_list (list): Required anatomy label names.
            label_dict (dict): Label dictionary mapping anatomy names to label ids.
            output_size (tuple): Output volume shape.
            spacing (tuple): Voxel spacing in mm.
            controllable_anatomy_size (list): At most ONE ``[organ_name, size]`` pair
                that triggers Path A (diffusion from scratch). Empty -> Path B.
            controllable_demographics (list|None): Optional list of ``[name, value]``
                demographics in original units: age (yr), weight (kg), height (cm),
                bmi (kg/m²), sex ("M"/"F"). None or [] -> no demographic conditioning.
        """
        if output_size[0] != output_size[1]:
            raise ValueError(f"The first two components of output_size need to be equal, yet got {output_size}.")
        if (output_size[0] not in [256, 384, 512]) or (output_size[2] not in [128, 256, 384, 512, 640, 768]):
            raise ValueError(f"output_size[0] must be in [256, 384, 512] and output_size[2] in [128, 256, 384, 512, 640, 768], got {output_size}.")
        if spacing[0] != spacing[1]:
            raise ValueError(f"The first two components of spacing need to be equal, yet got {spacing}.")
        if spacing[0] < 0.5 or spacing[0] > 3.0 or spacing[2] < 0.5 or spacing[2] > 5.0:
            raise ValueError(f"spacing[0] must be in [0.5, 3.0] mm and spacing[2] in [0.5, 5.0] mm, got {spacing}.")
        if output_size[0] * spacing[0] < 256:
            fov = [output_size[axis] * spacing[axis] for axis in range(3)]
            raise ValueError(
                f"spacing ({spacing} mm) × output_size ({output_size}) gives FOV {fov} mm. Recommend FOV ≥ 256 mm in x/y (≥ 384 mm for abdomen)."
            )

        # Validate controllable_demographics (optional; None/[] = no demographic conditioning).
        # weight and bmi must not both be given — they come from disjoint training datasets.
        if controllable_demographics:
            available_demographics = ["age", "sex", "weight", "bmi", "height"]
            demographics_max = DEMOGRAPHICS_MAX
            demographics_observed = {"age": (19, 87), "weight": (22, 144), "bmi": (18, 63), "height": (160, 190)}
            seen_demographics = []
            for demographics_pair in controllable_demographics:
                name, value = demographics_pair[0], demographics_pair[1]
                if name not in available_demographics:
                    raise ValueError(f"controllable_demographics name must be one of {available_demographics}, got {name!r}.")
                if name in seen_demographics:
                    raise ValueError(f"Duplicate controllable_demographics field: {name!r}.")
                if name == "sex":
                    if str(value).upper() not in ("M", "F"):
                        raise ValueError(f"controllable_demographics 'sex' must be 'M' or 'F', got {value!r}.")
                else:
                    if value < 0 or value > demographics_max[name]:
                        units = {"age": "yr", "weight": "kg", "bmi": "kg/m²", "height": "cm"}[name]
                        raise ValueError(f"controllable_demographics '{name}'={value} is outside [0, {demographics_max[name]:g}] {units}.")
                    obs_lo, obs_hi = demographics_observed[name]
                    if value < obs_lo or value > obs_hi:
                        logging.warning(
                            f"controllable_demographics '{name}'={value} is outside the training range [{obs_lo}, {obs_hi}]; the model may extrapolate."
                        )
                seen_demographics.append(name)
            if "weight" in seen_demographics and "bmi" in seen_demographics:
                raise ValueError("Provide only ONE of 'weight' or 'bmi' in controllable_demographics — they co-occur in <0.4% of training data.")
            if "height" in seen_demographics:
                logging.warning(
                    "'height' is present in only ~0.4% of training data; its conditioning effect is unreliable. Prefer age/sex/weight/bmi."
                )
            if controllable_anatomy_size and len(seen_demographics) >= 3:
                logging.warning(
                    f"controllable_anatomy_size set together with {len(seen_demographics)} demographics "
                    f"({seen_demographics}): this is heavily constrained and out-of-distribution. "
                    "Generation quality is not guaranteed."
                )

        if controllable_anatomy_size is None:
            logging.info("`controllable_anatomy_size` is not provided.")
            return

        # v2: single-target model — at most ONE [organ_name, size] pair accepted.
        if len(controllable_anatomy_size) > 1:
            raise ValueError(
                f"controllable_anatomy_size accepts at most ONE entry (one organ OR one tumor) "
                f"for the v2 mask model, got {len(controllable_anatomy_size)}: {controllable_anatomy_size}."
            )

        available_controllable_organ = [
            "liver",
            "spleen",
            "stomach",
            "pancreas",
            "colon",
            "left kidney",
            "right kidney",
            "lung",
            "gallbladder",
        ]
        available_controllable_tumor = [
            "lung tumor",
            "pancreatic tumor",
            "hepatic tumor",
            "colon cancer primaries",
            "bone lesion",
        ]
        available_controllable_anatomy = available_controllable_organ + available_controllable_tumor

        for pair in controllable_anatomy_size:
            if pair[0] not in available_controllable_anatomy:
                raise ValueError(f"controllable_anatomy must be one of {available_controllable_anatomy}, got {pair[0]!r}.")
            size = pair[1]
            if size != -1 and (size < 0 or size > 1.0):
                raise ValueError(f"Controllable size must be in [0, 1] or -1, got {size}.")

        if len(controllable_anatomy_size) > 0:
            logging.info(
                f"`controllable_anatomy_size` is set: Path A (diffusion) with {controllable_anatomy_size}. body_region and anatomy_list will be ignored."
            )
        else:
            logging.info(f"`controllable_anatomy_size` is empty: Path B (real mask DB) with body_region={body_region}, anatomy_list={anatomy_list}.")
            available_body_region = ["head", "chest", "thorax", "abdomen", "pelvis", "lower"]
            for region in body_region:
                if region not in available_body_region:
                    raise ValueError(f"body_region components must be in {available_body_region}, got {region!r}.")
            for anatomy in anatomy_list:
                if anatomy not in label_dict.keys():
                    raise ValueError(f"anatomy_list components must be in label_dict keys, got {anatomy!r}.")
        logging.info(f"Output: spacing={spacing} mm, size={output_size}.")


class MrMaskInputValidator:
    """Validate input parameters for MR image generation."""

    def validate(
        self,
        body_region,
        anatomy_list,
        label_dict,
        output_size,
        spacing,
        controllable_anatomy_size=(("pancreas", 0.5),),
    ) -> None:
        """Validate MR image generation inputs against the model constraints.

        Args:
            body_region (list): List of body regions.
            anatomy_list (list): List of anatomical structure names.
            label_dict (dict): Label dictionary mapping anatomy names to label ids.
            output_size (tuple): Desired output size of the image.
            spacing (tuple): Desired voxel spacing.
            controllable_anatomy_size (list): Kept for signature parity; not used by MR validation.

        Raises:
            ValueError: If any input parameter is invalid.
        """
        if output_size[0] != output_size[1] and output_size[0] != output_size[2] and output_size[2] != output_size[1]:
            raise ValueError(f"At least two components of output_size need to be equal, yet got {output_size}.")
        if output_size[2] == 128:
            if output_size[0] != output_size[1]:
                raise ValueError(f"Two first components of output_size need to be equal when the third size is 128, yet got {output_size}.")
            if output_size[0] not in [128, 256, 384, 512]:
                raise ValueError(f"The output_size[0] have to be chosen from [128, 256, 384, 512] when output_size[2]=128, yet got {output_size}.")
        elif output_size[2] == 256:
            if (
                (output_size[0] == 128 and output_size[1] == 256)
                or (output_size[0] == 256 and output_size[1] == 128)
                or (output_size[0] == 256 and output_size[1] == 256)
            ):
                pass
            else:
                raise ValueError(
                    f"The output_size can only be [128,256,256] or [256,128,256], or [256,256,256] when output_size[2]=256, yet got {output_size}."
                )
        else:
            raise ValueError(f"The output_size[2] have to be chosen from [128, 256], yet got {output_size}.")

        if any(s < 0.4 for s in spacing) or any(s > 5.0 for s in spacing):
            raise ValueError(f"spacing have to be between 0.4 and 5.0 mm, yet got {spacing}.")

        for anatomy in anatomy_list:
            if anatomy not in label_dict.keys():
                raise ValueError(f"The components in anatomy_list have to be chosen from {label_dict.keys()}, yet got {anatomy}.")
        logging.info(f"The generate results will have voxel size to be {spacing}mm, volume size to be {output_size}.")
