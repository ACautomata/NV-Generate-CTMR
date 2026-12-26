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

"""CLI entry point for mask-free image diffusion inference (CT, MR and MR-brain)."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime

import torch
import torch.distributed as dist

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.download import HuggingFaceDownloader, ModelDataDownloader
from nvgenerate.adapter.output import NiftiVolumeWriter
from nvgenerate.adapter.runtime import DeterminismSeeder, DistributedRuntime, LoggerConfigurator
from nvgenerate.adapter.training_models import ImageDiffusionModelLoader
from nvgenerate.image.unconditional import UnconditionalConditioningPreparer, UnconditionalImageDiffusionSampler
from nvgenerate.mask.validation import CtMaskInputValidator

DIFF_INFERENCE_PATH_KEYS = ("trained_autoencoder_path", "model_dir", "output_dir")


class ImageDiffusionInferenceCommand:
    """Run unconditional image diffusion inference and save one NIfTI per rank."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> list[str] | None:
        """Parse CLI arguments and run the inference; returns the saved paths when called as a library."""
        parser = argparse.ArgumentParser(description="Diffusion Model Inference")
        parser.add_argument("-e", "--env_config", type=str, required=True)
        parser.add_argument("-c", "--model_config", type=str, required=True)
        parser.add_argument("-t", "--model_def", type=str, required=True)
        parser.add_argument("-g", "--num_gpus", type=int, default=1, help="Number of GPUs to use for training")
        parser.add_argument("--low-vram", action="store_true", help="Move inactive models to CPU between inference stages.")
        parser.add_argument(
            "--version",
            default=None,
            type=str,
            help="Model variant to download before inference: 'rflow-ct', 'ddpm-ct', 'rflow-mr', or 'rflow-mr-brain'. "
            "If omitted, weights are not downloaded and the checkpoint paths in the config are used as-is.",
        )

        args = parser.parse_args(argv)
        return self.diff_model_infer(args.env_config, args.model_config, args.model_def, args.num_gpus, args.low_vram, args.version)

    @torch.inference_mode()
    def diff_model_infer(
        self,
        env_config_path: str,
        model_config_path: str,
        model_def_path: str,
        num_gpus: int,
        low_vram: bool = False,
        generate_version: str | None = None,
    ) -> list[str]:
        """Load configuration/weights, run distributed inference and return the saved paths."""
        root_dir = None
        if generate_version is not None:
            directory = os.environ.get("MONAI_DATA_DIRECTORY")
            if directory is not None:
                directory = str(self.layout.resolve(directory))
                os.makedirs(directory, exist_ok=True)
            root_dir = tempfile.mkdtemp() if directory is None else directory
            ModelDataDownloader(HuggingFaceDownloader()).download(
                generate_version,
                root_dir,
                model_only=True,
                model_root=self.layout.root,
            )

        env_path = self.layout.resolve(env_config_path)
        model_path = self.layout.resolve(model_config_path)
        def_path = self.layout.resolve(model_def_path)
        args = self.config_loader.load(env_path, model_path, def_path)
        if root_dir is not None:
            for key, value in vars(args).items():
                if isinstance(value, str) and "datasets/" in value:
                    setattr(args, key, os.path.join(root_dir, value))
        self.layout.resolve_attributes(args, DIFF_INFERENCE_PATH_KEYS)

        local_rank, world_size, device = DistributedRuntime().initialize(num_gpus)
        logger = LoggerConfigurator().configure("inference")
        seed = args.diffusion_unet_inference["random_seed"] + local_rank if "random_seed" in args.diffusion_unet_inference.keys() else None
        random_seed = DeterminismSeeder().apply(seed)
        logger.info(f"Using {device} of {world_size} with random seed: {random_seed}")

        output_size = tuple(args.diffusion_unet_inference["dim"])
        out_spacing = tuple(args.diffusion_unet_inference["spacing"])
        output_prefix = args.output_prefix
        ckpt_filepath = f"{args.model_dir}/{args.model_filename}"

        if local_rank == 0:
            logger.info(f"[config] ckpt_filepath -> {ckpt_filepath}.")
            logger.info(f"[config] random_seed -> {random_seed}.")
            logger.info(f"[config] output_prefix -> {output_prefix}.")
            logger.info(f"[config] output_size -> {output_size}.")
            logger.info(f"[config] out_spacing -> {out_spacing}.")

        modality = args.diffusion_unet_inference["modality"]
        if modality >= 1 and modality <= 7:
            CtMaskInputValidator().validate(None, None, None, output_size, out_spacing, None)
        args.cfg_guidance_scale = args.diffusion_unet_inference["cfg_guidance_scale"]

        models = ImageDiffusionModelLoader(args, device, logger).load(low_vram=low_vram)
        num_downsample_level = max(
            1,
            (
                len(args.diffusion_unet_def["num_channels"])
                if isinstance(args.diffusion_unet_def["num_channels"], list)
                else len(args.diffusion_unet_def["attention_levels"])
            ),
        )
        divisor = 2 ** (num_downsample_level - 2)
        logger.info(f"num_downsample_level -> {num_downsample_level}, divisor -> {divisor}.")

        conditioning = UnconditionalConditioningPreparer().prepare(args.diffusion_unet_inference, device)
        latent_shape = (
            args.latent_channels,
            output_size[0] // divisor,
            output_size[1] // divisor,
            output_size[2] // divisor,
        )
        sampler = UnconditionalImageDiffusionSampler(
            models.autoencoder,
            models.diffusion_unet,
            models.noise_scheduler,
            models.scale_factor,
            device,
        )
        data = sampler.sample(
            conditioning=conditioning,
            latent_shape=latent_shape,
            num_inference_steps=args.diffusion_unet_inference["num_inference_steps"],
            cfg_guidance_scale=args.cfg_guidance_scale,
            logger=logger,
            low_vram=low_vram,
        )

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        output_path = (
            f"{args.output_dir}/{output_prefix}_seed{random_seed}"
            f"_size{output_size[0]:d}x{output_size[1]:d}x{output_size[2]:d}"
            f"_spacing{out_spacing[0]:.2f}x{out_spacing[1]:.2f}x{out_spacing[2]:.2f}"
            f"_{timestamp}_rank{local_rank}_modality{modality}.nii.gz"
        )
        NiftiVolumeWriter().save(data, out_spacing, output_path, logger=logger)

        # ---- gather & persist ----
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            world = dist.get_world_size()
            paths: list = [None] * world
            dist.all_gather_object(paths, output_path)
        else:
            paths = [output_path]

        if dist.is_initialized():
            dist.destroy_process_group()
        return paths


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``nv-generate-diff-infer``."""
    ImageDiffusionInferenceCommand().run(argv)


if __name__ == "__main__":
    main()
