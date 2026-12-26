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

"""Paired mask + image generation use case (replaces the old ``LDMSampler`` orchestrator)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import torch
from monai.data import MetaTensor
from monai.utils import set_determinism

from nvgenerate.image.conditioning import ConditioningTensorBuilder
from nvgenerate.image.mask_conditioned import MaskConditionedImageSampler
from nvgenerate.mask.conditioning import MaskConditioningBuilder
from nvgenerate.mask.generation import MaskDiffusionSampler
from nvgenerate.mask.labels import OrganLabelFilterer
from nvgenerate.mask.preparation import PreparedMask, RealMaskProvider
from nvgenerate.mask.quality import CtImageQualityGate
from nvgenerate.mask.resampling import MaskResampler


class GeneratedPairSink(Protocol):
    """Destination that writes a generated image/label pair and returns its file paths."""

    def save(self, synthetic_images: torch.Tensor, synthetic_labels: torch.Tensor, output_postfix: str) -> tuple[str, str]: ...


@dataclass
class PairedSamplingSettings:
    """Settings controlling the paired mask + image generation workflow."""

    anatomy_labels: list[int]
    output_size: list[int]
    controllable_anatomy_size: list
    controllable_demographics: list
    controllable_anatomy_labels: list[int]
    latent_shape: list[int]
    mask_generation_latent_shape: list[int]
    num_inference_steps: int = 1000
    mask_generation_num_inference_steps: int = 1000
    autoencoder_sliding_window_infer_size: list[int] | tuple[int, int, int] = (96, 96, 96)
    autoencoder_sliding_window_infer_overlap: float = 0.6667
    cfg_guidance_scale: float = 0.0
    mask_generation_cfg_guidance_scale: float = 2.0
    random_seed: int | str | None = None
    low_vram: bool = False


@dataclass
class MaskGenerationOptions:
    """Settings for the Path A synthetic mask generation step."""

    spacing: list[float]
    modality: int
    latent_shape: list[int]
    num_inference_steps: int
    cfg_guidance_scale: float
    sliding_window_size: list[int] | tuple[int, int, int]
    sliding_window_overlap: float
    low_vram: bool


class PairedSamplingSettingsValidator:
    """Validate paired sampling settings against the model constraints."""

    def validate(self, settings: PairedSamplingSettings) -> None:
        """Raise ValueError when sliding-window size or overlap are invalid."""
        if any(size % 16 != 0 for size in settings.autoencoder_sliding_window_infer_size):
            raise ValueError(f"autoencoder_sliding_window_infer_size must be divisible by 16.\n Got {settings.autoencoder_sliding_window_infer_size}")
        if not (0 <= settings.autoencoder_sliding_window_infer_overlap <= 1):
            raise ValueError(
                f"Value of autoencoder_sliding_window_infer_overlap must be between 0 and 1.\n Got {settings.autoencoder_sliding_window_infer_overlap}"
            )


class SyntheticMaskPreparer:
    """Generate a synthetic mask (Path A) and build the image conditioning tensors for it."""

    def __init__(
        self,
        mask_sampler: MaskDiffusionSampler,
        resampler: MaskResampler,
        tensor_builder: ConditioningTensorBuilder,
        options: MaskGenerationOptions,
        device,
    ) -> None:
        self.mask_sampler = mask_sampler
        self.resampler = resampler
        self.tensor_builder = tensor_builder
        self.options = options
        self.device = device

    def prepare(self, conditioning) -> PreparedMask:
        """Generate one mask, resample it to the target grid and attach conditioning tensors."""
        combine_label_or = self.mask_sampler.sample(
            conditioning=conditioning,
            latent_shape=self.options.latent_shape,
            num_inference_steps=self.options.num_inference_steps,
            cfg_guidance_scale=self.options.cfg_guidance_scale,
            spacing=self.options.spacing,
            autoencoder_sliding_window_infer_size=self.options.sliding_window_size,
            autoencoder_sliding_window_infer_overlap=self.options.sliding_window_overlap,
            low_vram=self.options.low_vram,
        )
        affine = torch.zeros((4, 4))
        affine[0, 0] = self.options.spacing[0]
        affine[1, 1] = self.options.spacing[1]
        affine[2, 2] = self.options.spacing[2]
        affine[3, 3] = 1.0
        combine_label_or = MetaTensor(combine_label_or, affine=affine)
        combine_label_or = self.resampler.ensure(combine_label_or, check_contains_target_labels=False)

        spacing_tensor, top_region_index_tensor, bottom_region_index_tensor, modality_tensor = self.tensor_builder.build(
            combine_label_or,
            self.options.spacing,
            self.options.modality,
            True,
            self.device,
        )
        return PreparedMask(
            label=combine_label_or,
            spacing_tensor=spacing_tensor,
            top_region_index_tensor=top_region_index_tensor,
            bottom_region_index_tensor=bottom_region_index_tensor,
            modality_tensor=modality_tensor,
        )


class PairedImageMaskSampler:
    """Generate synthetic image/label pairs, dispatching mask stage A (diffusion) or B (real DB)."""

    def __init__(
        self,
        settings: PairedSamplingSettings,
        synthetic_mask_preparer: SyntheticMaskPreparer,
        real_mask_provider: RealMaskProvider,
        image_sampler: MaskConditionedImageSampler,
        quality_gate: CtImageQualityGate,
        pair_sink: GeneratedPairSink,
        conditioning_builder: MaskConditioningBuilder,
        label_filter: OrganLabelFilterer | None = None,
    ) -> None:
        PairedSamplingSettingsValidator().validate(settings)
        conditioning_builder.validate_controllable_anatomy(settings.controllable_anatomy_size)
        if settings.random_seed is not None:
            set_determinism(seed=settings.random_seed)
        self.settings = settings
        self.synthetic_mask_preparer = synthetic_mask_preparer
        self.real_mask_provider = real_mask_provider
        self.image_sampler = image_sampler
        self.quality_gate = quality_gate
        self.pair_sink = pair_sink
        self.conditioning_builder = conditioning_builder
        self.label_filter = label_filter if label_filter is not None else OrganLabelFilterer()
        logging.info("LDM sampler initialized.")

    def sample_multiple_images(self, num_img: int) -> list[list[str]]:
        """Generate multiple synthetic image/label pairs.

        Args:
            num_img: Number of images to generate.

        Returns:
            list[list[str]]: ``[image_filename, label_filename]`` per saved pair.
        """
        settings = self.settings
        output_filenames = []
        use_diffusion = len(settings.controllable_anatomy_size) > 0 or len(settings.controllable_demographics) > 0
        need_resample = False
        anatomy_size_condition = None
        if use_diffusion:
            # we will use mask generation instead of finding candidate masks
            # create a dummy selected_mask_files for placeholder
            selected_mask_files = list(range(num_img))
            # prepare organ size conditions (19-d: anatomy + demographics)
            anatomy_size_condition = self.conditioning_builder.build(
                settings.controllable_anatomy_size,
                settings.controllable_demographics,
            )
        else:
            plan = self.real_mask_provider.plan(num_img)
            selected_mask_files = plan.selected_items
            need_resample = plan.need_resample

        num_generated_img = 0
        for index_s in range(len(selected_mask_files)):
            item = selected_mask_files[index_s]
            if num_generated_img >= num_img:
                break
            logging.info("---- Start preparing masks... ----")
            start_time = time.time()
            if use_diffusion:
                # generate a synthetic mask; retry if conditioned organs are absent
                _max_mask_retries = 5
                prepared = None
                for _attempt in range(_max_mask_retries):
                    prepared = self.synthetic_mask_preparer.prepare(anatomy_size_condition)
                    if not settings.controllable_anatomy_labels:
                        break  # demographics-only — no label check needed
                    _contained = torch.unique(prepared.label)
                    _missing = [lb for lb in settings.controllable_anatomy_labels if lb not in _contained]
                    if not _missing:
                        break
                    if _attempt < _max_mask_retries - 1:
                        logging.warning(f"Conditioned labels {_missing} absent from generated mask, retry {_attempt + 1}/{_max_mask_retries}")
                    else:
                        logging.warning(
                            f"Conditioned labels {_missing} still absent after {_max_mask_retries} attempts, proceeding. "
                            "The saved label file may not contain the requested organ/tumor."
                        )
            else:
                prepared = self.real_mask_provider.prepare(item, need_resample)
            end_time = time.time()
            logging.info(f"---- Mask preparation time: {end_time - start_time} seconds ----")
            torch.cuda.empty_cache()
            # start generation
            synthetic_images, synthetic_labels = self.image_sampler.sample(
                combine_label_or=prepared.label,
                spacing_tensor=prepared.spacing_tensor,
                latent_shape=settings.latent_shape,
                output_size=settings.output_size,
                noise_factor=1.0,
                top_region_index_tensor=prepared.top_region_index_tensor,
                bottom_region_index_tensor=prepared.bottom_region_index_tensor,
                modality_tensor=prepared.modality_tensor,
                num_inference_steps=settings.num_inference_steps,
                autoencoder_sliding_window_infer_size=settings.autoencoder_sliding_window_infer_size,
                autoencoder_sliding_window_infer_overlap=settings.autoencoder_sliding_window_infer_overlap,
                cfg_guidance_scale=settings.cfg_guidance_scale,
                low_vram=settings.low_vram,
            )
            # synthetic image quality check
            pass_quality_check = self.quality_gate.passes(
                synthetic_images.cpu().detach().numpy(),
                prepared.label.cpu().detach().numpy(),
                perform_quality_check=(prepared.modality_tensor <= 7 and prepared.modality_tensor >= 1),
            )
            if pass_quality_check or (num_img - num_generated_img) >= (len(selected_mask_files) - index_s):
                if not pass_quality_check:
                    logging.info(
                        "Generated image/label pair did not pass quality check, but will still save them. "
                        "Please consider changing spacing and output_size to facilitate a more realistic setting."
                    )
                num_generated_img = num_generated_img + 1
                # save image/label pairs
                output_postfix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                # Path B: filter saved label to anatomy_list so the paired label reflects the requested organs.
                # Path A (diffusion) saves the full 132-label mask unchanged.
                labels_to_save = synthetic_labels if use_diffusion else self.label_filter.filter(synthetic_labels, settings.anatomy_labels)
                saved = self.pair_sink.save(synthetic_images, labels_to_save, output_postfix)
                output_filenames.append([saved[0], saved[1]])
            else:
                logging.info("Generated image/label pair did not pass quality check, will re-generate another pair.")
        return output_filenames
