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

"""Intensity transforms and the MAISI VAE transform pipeline (training/validation)."""

from __future__ import annotations

import warnings

import torch
from monai.transforms import (
    Compose,
    DivisiblePadd,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    Orientationd,
    RandAdjustContrastd,
    RandBiasFieldd,
    RandFlipd,
    RandGibbsNoised,
    RandHistogramShiftd,
    RandRotate90d,
    RandRotated,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    RandZoomd,
    Resized,
    ResizeWithPadOrCropd,
    ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd,
    SelectItemsd,
    Spacingd,
    SpatialPadd,
)

SUPPORT_MODALITIES = ["ct", "mri"]


class FixedIntensityTransformFactory:
    """Create fixed (modality-specific) intensity transforms."""

    def create(self, modality: str, image_keys: list[str] | None = None) -> list:
        """Define fixed intensity transforms based on the modality.

        Args:
            modality: The imaging modality, either 'ct' or 'mri'.
            image_keys: List of image keys. Defaults to ["image"].

        Returns:
            list: A list of intensity transforms.
        """
        image_keys = ["image"] if image_keys is None else image_keys
        if modality not in SUPPORT_MODALITIES:
            warnings.warn(
                f"Intensity transform only support {SUPPORT_MODALITIES}. Got {modality}. Will not do any intensity transform and will use original intensities."
            )

        modality = modality.lower()  # Normalize modality to lowercase

        intensity_transforms = {
            "mri": [ScaleIntensityRangePercentilesd(keys=image_keys, lower=0.0, upper=99.5, b_min=0.0, b_max=1, clip=False)],
            "ct": [ScaleIntensityRanged(keys=image_keys, a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True)],
        }

        if modality not in intensity_transforms:
            return []

        return intensity_transforms[modality]


class RandomIntensityTransformFactory:
    """Create random intensity augmentation transforms for MRI training."""

    def create(self, modality: str, image_keys: list[str] | None = None) -> list:
        """Define random intensity transforms based on the modality.

        Args:
            modality: The imaging modality, either 'ct' or 'mri'.
            image_keys: List of image keys. Defaults to ["image"].

        Returns:
            list: A list of random intensity transforms.
        """
        image_keys = ["image"] if image_keys is None else image_keys
        modality = modality.lower()  # Normalize modality to lowercase
        if modality not in SUPPORT_MODALITIES:
            warnings.warn(
                f"Intensity transform only support {SUPPORT_MODALITIES}. Got {modality}. Will not do any intensity transform and will use original intensities."
            )

        if modality == "ct":
            return []  # CT HU intensity is stable across different datasets
        elif modality == "mri":
            return [
                RandBiasFieldd(keys=image_keys, prob=0.3, coeff_range=(0.0, 0.3)),
                RandGibbsNoised(keys=image_keys, prob=0.3, alpha=(0.5, 1.0)),
                RandAdjustContrastd(keys=image_keys, prob=0.3, gamma=(0.5, 2.0)),
                RandHistogramShiftd(keys=image_keys, prob=0.05, num_control_points=10),
            ]
        else:
            return []


class VaeTransformBuilder:
    """Build the MAISI VAE transform pipeline for training or validation."""

    def __init__(
        self,
        fixed_intensity_factory: FixedIntensityTransformFactory | None = None,
        random_intensity_factory: RandomIntensityTransformFactory | None = None,
    ) -> None:
        self.fixed_intensity_factory = fixed_intensity_factory if fixed_intensity_factory is not None else FixedIntensityTransformFactory()
        self.random_intensity_factory = random_intensity_factory if random_intensity_factory is not None else RandomIntensityTransformFactory()

    def build(
        self,
        is_train: bool,
        modality: str,
        random_aug: bool,
        k: int = 4,
        patch_size: list[int] | None = None,
        val_patch_size: list[int] | None = None,
        output_dtype: torch.dtype = torch.float32,
        spacing_type: str = "original",
        spacing: list[float] | None = None,
        image_keys: list[str] | None = None,
        label_keys: list[str] | None = None,
        additional_keys: list[str] | None = None,
        select_channel: int = 0,
    ) -> Compose:
        """Build the MAISI VAE transform pipeline.

        Args:
            is_train: Whether it's for training or not. If True, the output transform will consider
                random_aug and crop with "patch_size"; if False, it will always treat "random_aug"
                as False and use "val_patch_size" for central cropping.
            modality: The imaging modality, either 'ct' or 'mri'.
            random_aug: Whether to apply random data augmentation.
            k: Patches should be divisible by k.
            patch_size: Size of the training patches. Defaults to [128, 128, 128].
            val_patch_size: Size of validation patches. None uses the whole volume.
            output_dtype: Output data type. Defaults to torch.float32.
            spacing_type: Type of spacing. Defaults to "original". Choose from ["original", "fixed", "rand_zoom"].
            spacing: Spacing values. Defaults to None.
            image_keys: List of image keys. Defaults to ["image"].
            label_keys: List of label keys. Defaults to [].
            additional_keys: List of additional keys. Defaults to [].
            select_channel: Channel to select for multi-channel MRI. Defaults to 0.

        Returns:
            Compose: Composed train or val transforms depending on ``is_train``.
        """
        patch_size = [128, 128, 128] if patch_size is None else patch_size
        image_keys = ["image"] if image_keys is None else image_keys
        label_keys = [] if label_keys is None else label_keys
        additional_keys = [] if additional_keys is None else additional_keys

        modality = modality.lower()  # Normalize modality to lowercase
        if modality not in SUPPORT_MODALITIES:
            warnings.warn(
                f"Intensity transform only support {SUPPORT_MODALITIES}. Got {modality}. Will not do any intensity transform and will use original intensities."
            )

        if spacing_type not in ["original", "fixed", "rand_zoom"]:
            raise ValueError(f"spacing_type has to be chosen from ['original', 'fixed', 'rand_zoom']. Got {spacing_type}.")

        keys = image_keys + label_keys + additional_keys
        interp_mode = ["bilinear"] * len(image_keys) + ["nearest"] * len(label_keys)

        common_transform = [
            SelectItemsd(keys=keys, allow_missing_keys=True),
            LoadImaged(keys=keys, allow_missing_keys=True),
            EnsureChannelFirstd(keys=keys, allow_missing_keys=True),
            Orientationd(keys=keys, axcodes="RAS", allow_missing_keys=True),
        ]

        if modality == "mri":
            common_transform.append(Lambdad(keys=image_keys, func=lambda x: x[select_channel : select_channel + 1, ...]))

        common_transform.extend(self.fixed_intensity_factory.create(modality, image_keys=image_keys))

        if spacing_type == "fixed":
            common_transform.append(Spacingd(keys=image_keys + label_keys, allow_missing_keys=True, pixdim=spacing, mode=interp_mode))

        random_transform = []
        if is_train and random_aug:
            random_transform.extend(self.random_intensity_factory.create(modality, image_keys=image_keys))
            random_transform.extend(
                [RandFlipd(keys=keys, allow_missing_keys=True, prob=0.5, spatial_axis=axis) for axis in range(3)]
                + [RandRotate90d(keys=keys, allow_missing_keys=True, prob=0.5, spatial_axes=axes) for axes in [(0, 1), (1, 2), (0, 2)]]
                + [
                    RandScaleIntensityd(keys=image_keys, allow_missing_keys=True, prob=0.3, factors=(0.9, 1.1)),
                    RandShiftIntensityd(keys=image_keys, allow_missing_keys=True, prob=0.3, offsets=0.05),
                ]
            )

            if spacing_type == "rand_zoom":
                random_transform.extend(
                    [
                        RandZoomd(
                            keys=image_keys + label_keys,
                            allow_missing_keys=True,
                            prob=0.3,
                            min_zoom=0.5,
                            max_zoom=1.5,
                            keep_size=False,
                            mode=interp_mode,
                        ),
                        RandRotated(
                            keys=image_keys + label_keys,
                            allow_missing_keys=True,
                            prob=0.3,
                            range_x=0.1,
                            range_y=0.1,
                            range_z=0.1,
                            keep_size=True,
                            mode=interp_mode,
                        ),
                    ]
                )

        if is_train:
            train_crop = [
                SpatialPadd(keys=keys, spatial_size=patch_size, allow_missing_keys=True),
                RandSpatialCropd(keys=keys, roi_size=patch_size, allow_missing_keys=True, random_size=False, random_center=True),
            ]
        else:
            val_crop = (
                [DivisiblePadd(keys=keys, allow_missing_keys=True, k=k)]
                if val_patch_size is None
                else [ResizeWithPadOrCropd(keys=keys, allow_missing_keys=True, spatial_size=val_patch_size)]
            )

        final_transform = [EnsureTyped(keys=keys, dtype=output_dtype, allow_missing_keys=True)]

        if is_train:
            train_transforms = Compose(
                common_transform + random_transform + train_crop + final_transform if random_aug else common_transform + train_crop + final_transform
            )
            return train_transforms
        else:
            val_transforms = Compose(common_transform + val_crop + final_transform)
            return val_transforms


class VAETransform:
    """Handle MAISI VAE transformations for CT and MRI modalities."""

    def __init__(
        self,
        is_train: bool,
        random_aug: bool,
        k: int = 4,
        patch_size: list[int] | None = None,
        val_patch_size: list[int] | None = None,
        output_dtype: torch.dtype = torch.float32,
        spacing_type: str = "original",
        spacing: list[float] | None = None,
        image_keys: list[str] | None = None,
        label_keys: list[str] | None = None,
        additional_keys: list[str] | None = None,
        select_channel: int = 0,
    ) -> None:
        """Initialize the VAE transform for both CT and MRI modalities.

        See :meth:`VaeTransformBuilder.build` for the argument semantics.
        """
        if spacing_type not in ["original", "fixed", "rand_zoom"]:
            raise ValueError(f"spacing_type has to be chosen from ['original', 'fixed', 'rand_zoom']. Got {spacing_type}.")

        self.is_train = is_train
        self.transform_dict = {}
        builder = VaeTransformBuilder()

        for modality in ["ct", "mri"]:
            self.transform_dict[modality] = builder.build(
                is_train=is_train,
                modality=modality,
                random_aug=random_aug,
                k=k,
                patch_size=patch_size,
                val_patch_size=val_patch_size,
                output_dtype=output_dtype,
                spacing_type=spacing_type,
                spacing=spacing,
                image_keys=image_keys,
                label_keys=label_keys,
                additional_keys=additional_keys,
                select_channel=select_channel,
            )

    def __call__(self, img: dict, fixed_modality: str | None = None) -> dict:
        """Apply the modality-appropriate transform to the input image.

        Args:
            img: Input image dictionary.
            fixed_modality: Fixed modality to use instead of ``img["class"]``. Defaults to None.

        Returns:
            Transformed image dictionary.
        """
        modality = fixed_modality or img["class"]
        modality = modality.lower()  # Normalize modality to lowercase
        if modality not in ["ct", "mri"]:
            warnings.warn(
                f"Intensity transform only support {SUPPORT_MODALITIES}. Got {modality}. Will not do any intensity transform and will use original intensities."
            )

        transform = self.transform_dict[modality]
        return transform(img)


class TrainingDataTransformFactory:
    """Build the MONAI preprocessing pipeline used to create diffusion training data."""

    def __init__(self, fixed_intensity_factory: FixedIntensityTransformFactory | None = None) -> None:
        self.fixed_intensity_factory = fixed_intensity_factory if fixed_intensity_factory is not None else FixedIntensityTransformFactory()

    def create(self, dim: tuple | None = None, modality: str = "unknown") -> Compose:
        """Create a set of MONAI transforms for preprocessing an image into the model's input format.

        Args:
            dim: New dimensions for resizing. Defaults to None (no resize).
            modality: Imaging modality string (for example ``"ct"`` or ``"mri"``).

        Returns:
            Composed MONAI transforms.
        """
        if "mri" in modality:
            modality = "mri"
        if "ct" in modality:
            modality = "ct"

        if modality in SUPPORT_MODALITIES:
            intensity_transforms = self.fixed_intensity_factory.create(modality=modality)
        else:
            intensity_transforms = []

        if dim:
            return Compose(
                [
                    LoadImaged(keys="image"),
                    EnsureChannelFirstd(keys="image"),
                    Orientationd(keys="image", axcodes="RAS"),
                    EnsureTyped(keys="image", dtype=torch.float32),
                ]
                + intensity_transforms
                + [
                    Resized(keys="image", spatial_size=dim, mode="trilinear"),
                ]
            )
        return Compose(
            [
                LoadImaged(keys="image"),
                EnsureChannelFirstd(keys="image"),
                Orientationd(keys="image", axcodes="RAS"),
            ]
            + intensity_transforms
        )
