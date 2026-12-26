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

"""CLI entry point for paired CT image/mask generation (replaces ``python -m scripts.inference``)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile

import torch
from monai.utils import set_determinism

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.download import HuggingFaceDownloader, ModelDataDownloader
from nvgenerate.adapter.labels import LabelMappingFile
from nvgenerate.adapter.model_loading import InferenceModelLoader
from nvgenerate.adapter.output import GeneratedPairWriter
from nvgenerate.image.conditioning import ConditioningTensorBuilder
from nvgenerate.image.mask_conditioned import MaskConditionedImageSampler
from nvgenerate.image.paired_generation import (
    MaskGenerationOptions,
    PairedImageMaskSampler,
    PairedSamplingSettings,
    SyntheticMaskPreparer,
)
from nvgenerate.mask.anatomy import BodyRegionIndexer
from nvgenerate.mask.augmentation import MaskAugmentor
from nvgenerate.mask.conditioning import MaskConditioningBuilder
from nvgenerate.mask.generation import MaskDiffusionSampler
from nvgenerate.mask.labels import OrganLabelFilterer
from nvgenerate.mask.morphology import MaskMorphology
from nvgenerate.mask.postprocess import MaskGenerationPostProcessor
from nvgenerate.mask.preparation import (
    ClosestMaskResolver,
    MaskFileReader,
    RealMaskProvider,
    RealMaskSettings,
)
from nvgenerate.mask.quality import CtImageQualityGate
from nvgenerate.mask.resampling import MaskResampler
from nvgenerate.mask.retrieval import MaskCandidateSelector, MaskDatabaseFinder
from nvgenerate.mask.validation import CtMaskInputValidator, MrMaskInputValidator

RESOLVED_PATH_KEYS = (
    "trained_autoencoder_path",
    "trained_diffusion_path",
    "trained_controlnet_path",
    "trained_mask_generation_autoencoder_path",
    "trained_mask_generation_diffusion_path",
    "all_mask_files_json",
    "all_mask_files_base_dir",
    "label_dict_json",
    "label_dict_remap_json",
    "output_dir",
)


class PairedInferenceCommand:
    """Parse CLI arguments, load configuration/models and run paired mask + image sampling."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> None:
        """Run the paired inference CLI."""
        parser = argparse.ArgumentParser(description="maisi.controlnet.training")
        parser.add_argument(
            "-e",
            "--environment-file",
            default="./configs/environment.json",
            help="environment json file that stores environment path",
        )
        parser.add_argument(
            "-t",
            "--config-file",
            default="./configs/config_maisi.json",
            help="config json file that stores network hyper-parameters",
        )
        parser.add_argument(
            "-i",
            "--inference-file",
            default="./configs/config_infer.json",
            help="config json file that stores inference hyper-parameters",
        )
        parser.add_argument(
            "-x",
            "--extra-config-file",
            default=None,
            help="config json file that stores inference extra parameters",
        )
        parser.add_argument(
            "-s",
            "--random-seed",
            default=None,
            help="random seed, can be None or int",
        )
        parser.add_argument(
            "--version",
            default="rflow-ct",
            type=str,
            help="generate_version, choose from ['ddpm-ct', 'rflow-ct']",
        )
        parser.add_argument("--low-vram", action="store_true", help="Move inactive models to CPU between inference stages.")
        args = parser.parse_args(argv)

        logging.basicConfig(
            stream=sys.stdout,
            level=logging.INFO,
            format="[%(asctime)s.%(msecs)03d][%(levelname)5s](%(name)s) - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        logger = logging.getLogger("maisi.inference")
        torch.cuda.reset_peak_memory_stats()

        self._execute(args, logger)

        peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)  # Convert to GB
        print(f"Peak GPU memory usage: {peak_memory_gb:.2f} GB")

    def _execute(self, args: argparse.Namespace, logger: logging.Logger) -> None:
        # Step 0: configuration
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")
        generate_version = args.version

        # ## Set deterministic training for reproducibility
        if args.random_seed is not None:
            set_determinism(seed=args.random_seed)

        # ## Setup data directory
        # You can specify a directory with the `MONAI_DATA_DIRECTORY` environment variable.
        # This allows you to save results and reuse downloads.
        # If not specified a temporary directory will be used.
        directory = os.environ.get("MONAI_DATA_DIRECTORY")
        if directory is not None:
            directory = str(self.layout.resolve(directory))
            os.makedirs(directory, exist_ok=True)
        root_dir = tempfile.mkdtemp() if directory is None else directory
        logger.info(f"Data directory: {root_dir}")

        self._apply_configuration(args, root_dir, logger)

        # Path A (diffusion) does not need the mask database — skip that download.
        # Path B (real-mask lookup) does need it, so download everything.
        infer_cfg = self.config_loader.read(args.inference_file) if os.path.exists(args.inference_file) else {}
        path_a = bool(infer_cfg.get("controllable_anatomy_size") or infer_cfg.get("controllable_demographics"))
        ModelDataDownloader(HuggingFaceDownloader()).download(
            generate_version,
            root_dir,
            model_only=path_a,
            model_root=self.layout.root,
        )

        self._apply_configuration_files(args, logger)

        for key in RESOLVED_PATH_KEYS:
            value = getattr(args, key, None)
            if isinstance(value, str):
                setattr(args, key, str(self.layout.resolve(value)))

        label_dict = self.config_loader.read(args.label_dict_json)
        self._validate_inputs(args, label_dict)

        latent_shape = [args.latent_channels, args.output_size[0] // 4, args.output_size[1] // 4, args.output_size[2] // 4]
        logger.info("Network definition and inference inputs have been loaded.")

        device = torch.device("cuda")
        model_loader = InferenceModelLoader(args, device, low_vram=args.low_vram)
        image_models = model_loader.load_image_models()
        mask_models = model_loader.load_mask_models()
        logger.info("All the trained model weights have been loaded.")

        sampler = self._build_sampler(args, label_dict, latent_shape, image_models, mask_models, device)
        logger.info(f"The generated image/mask pairs will be saved in {args.output_dir}.")
        sampler.sample_multiple_images(args.num_output_samples)
        logger.info("MAISI image/mask generation finished")

    def _apply_configuration(self, args: argparse.Namespace, root_dir: str, logger: logging.Logger) -> None:
        args.environment_file = str(self.layout.resolve(args.environment_file))
        args.config_file = str(self.layout.resolve(args.config_file))
        args.inference_file = str(self.layout.resolve(args.inference_file))

        # ## Read in environment setting, including data directory, model directory, and output directory
        # The information for data directory, model directory, and output directory are saved in ./configs/environment.json
        env_dict = self.config_loader.read(args.environment_file)
        env_values = {}
        for key, value in env_dict.items():
            # Update the path to the downloaded dataset in MONAI_DATA_DIRECTORY
            resolved = value if "datasets/" not in value else os.path.join(root_dir, value)
            env_values[key] = resolved
        self.config_loader.apply(args, env_values)
        for key, value in env_values.items():
            logger.info(f"{key}: {value}")
        logger.info("Global config variables have been loaded.")

    def _apply_configuration_files(self, args: argparse.Namespace, logger: logging.Logger) -> None:
        # ## Read in configuration setting, including network definition, body region and anatomy to generate, etc.
        #
        # The information for the inference input, like body region and anatomy to generate, is stored in "./configs/config_infer.json".
        # Please refer to README.md for the details.
        config_dict = self.config_loader.read(args.config_file)
        self.config_loader.apply(args, config_dict)

        # check the format of inference inputs
        config_infer_dict = self.config_loader.read(args.inference_file)
        # override num_split if asked
        if "autoencoder_tp_num_splits" in config_infer_dict:
            args.autoencoder_def["num_splits"] = config_infer_dict["autoencoder_tp_num_splits"]
            args.mask_generation_autoencoder_def["num_splits"] = config_infer_dict["autoencoder_tp_num_splits"]
        for key, value in config_infer_dict.items():
            setattr(args, key, value)
            logger.info(f"{key}: {value}")
        if not hasattr(args, "cfg_guidance_scale"):
            args.cfg_guidance_scale = 0.0
            logger.info("cfg_guidance_scale: 0.0 (default)")

        # ## Read in optional extra configuration setting - typically acceleration options (TRT)
        if args.extra_config_file is not None:
            args.extra_config_file = str(self.layout.resolve(args.extra_config_file))
            extra_config_dict = self.config_loader.read(args.extra_config_file)
            for key, value in extra_config_dict.items():
                setattr(args, key, value)
                logger.info(f"{key}: {value}")
        if not hasattr(args, "controllable_demographics"):
            args.controllable_demographics = None
        if not hasattr(args, "mask_generation_cfg_guidance_scale"):
            args.mask_generation_cfg_guidance_scale = 2.0

    def _validate_inputs(self, args: argparse.Namespace, label_dict: dict) -> None:
        if 1 <= args.modality <= 7:
            CtMaskInputValidator().validate(
                args.body_region,
                args.anatomy_list,
                label_dict,
                args.output_size,
                args.spacing,
                args.controllable_anatomy_size,
                args.controllable_demographics,
            )
        elif 8 <= args.modality <= 20:
            MrMaskInputValidator().validate(
                args.body_region,
                args.anatomy_list,
                label_dict,
                args.output_size,
                args.spacing,
                args.controllable_anatomy_size,
            )

    def _build_sampler(self, args, label_dict, latent_shape, image_models, mask_models, device) -> PairedImageMaskSampler:
        anatomy_labels = [label_dict[organ] for organ in args.anatomy_list]
        spacing = list(args.spacing)
        output_size = list(args.output_size)
        controllable_anatomy_size = list(args.controllable_anatomy_size or [])
        controllable_demographics = args.controllable_demographics or []
        num_inference_steps = args.num_inference_steps if args.num_inference_steps is not None else 1000
        mask_generation_num_inference_steps = (
            args.mask_generation_num_inference_steps if args.mask_generation_num_inference_steps is not None else 1000
        )

        conditioning_builder = MaskConditioningBuilder()
        controllable_anatomy_labels = conditioning_builder.labels_for(controllable_anatomy_size, label_dict)
        body_region_indexer = BodyRegionIndexer()
        resampler = MaskResampler(spacing, output_size, required_labels=anatomy_labels)

        morphology = MaskMorphology(device)
        label_remapper = LabelMappingFile(args.label_dict_remap_json).build_remapper()
        mask_sampler = MaskDiffusionSampler(
            mask_models.autoencoder,
            mask_models.diffusion_unet,
            mask_models.noise_scheduler,
            mask_models.scale_factor,
            device,
            label_remapper,
            MaskGenerationPostProcessor(morphology),
        )
        mask_generation_options = MaskGenerationOptions(
            spacing=spacing,
            modality=args.modality,
            latent_shape=args.mask_generation_latent_shape,
            num_inference_steps=mask_generation_num_inference_steps,
            cfg_guidance_scale=args.mask_generation_cfg_guidance_scale,
            sliding_window_size=args.autoencoder_sliding_window_infer_size,
            sliding_window_overlap=args.autoencoder_sliding_window_infer_overlap,
            low_vram=args.low_vram,
        )
        synthetic_mask_preparer = SyntheticMaskPreparer(
            mask_sampler,
            resampler,
            ConditioningTensorBuilder(body_region_indexer),
            mask_generation_options,
            device,
        )

        finder = MaskDatabaseFinder()
        real_mask_settings = RealMaskSettings(
            body_region=args.body_region,
            anatomy_labels=anatomy_labels,
            spacing=spacing,
            output_size=output_size,
            modality=args.modality,
            random_seed=args.random_seed,
            max_try_time=2,
            all_mask_files_json=args.all_mask_files_json,
            all_mask_files_base_dir=args.all_mask_files_base_dir,
        )
        closest_resolver = ClosestMaskResolver(finder, resampler, body_region_indexer, real_mask_settings)
        real_mask_provider = RealMaskProvider(
            finder,
            closest_resolver,
            MaskCandidateSelector(),
            MaskFileReader(device, include_body_region=image_models.diffusion_unet.include_top_region_index_input),
            MaskAugmentor(),
            resampler,
            real_mask_settings,
            device,
        )

        image_sampler = MaskConditionedImageSampler(
            image_models.autoencoder,
            image_models.diffusion_unet,
            image_models.controlnet,
            image_models.noise_scheduler,
            image_models.scale_factor,
            device,
        )
        median_statistics = self.config_loader.read(self.layout.config_path("image_median_statistics_ct.json"))
        quality_gate = CtImageQualityGate(median_statistics)
        pair_sink = GeneratedPairWriter(args.output_dir, args.image_output_ext, args.label_output_ext)
        settings = PairedSamplingSettings(
            anatomy_labels=anatomy_labels,
            output_size=output_size,
            controllable_anatomy_size=controllable_anatomy_size,
            controllable_demographics=controllable_demographics,
            controllable_anatomy_labels=controllable_anatomy_labels,
            latent_shape=latent_shape,
            mask_generation_latent_shape=args.mask_generation_latent_shape,
            num_inference_steps=num_inference_steps,
            mask_generation_num_inference_steps=mask_generation_num_inference_steps,
            autoencoder_sliding_window_infer_size=args.autoencoder_sliding_window_infer_size,
            autoencoder_sliding_window_infer_overlap=args.autoencoder_sliding_window_infer_overlap,
            cfg_guidance_scale=args.cfg_guidance_scale,
            mask_generation_cfg_guidance_scale=args.mask_generation_cfg_guidance_scale,
            random_seed=args.random_seed,
            low_vram=args.low_vram,
        )
        return PairedImageMaskSampler(
            settings,
            synthetic_mask_preparer,
            real_mask_provider,
            image_sampler,
            quality_gate,
            pair_sink,
            conditioning_builder,
            OrganLabelFilterer(),
        )


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-infer`` (equivalent to the old ``python -m scripts.inference``)."""
    PairedInferenceCommand().run(argv)


if __name__ == "__main__":
    main()
