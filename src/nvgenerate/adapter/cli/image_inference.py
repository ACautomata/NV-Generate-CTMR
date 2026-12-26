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

"""CLI entry point for single-sample image-from-mask inference.

Replaces the old ``infer_image_from_mask`` script CLI: validates + resamples the
user mask, loads the image models, runs the ControlNet-conditioned image LDM and
saves the generated NIfTI.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import torch
from monai.data import MetaTensor
from monai.networks.schedulers import DDPMScheduler
from monai.transforms import SaveImage
from monai.utils import set_determinism

from nvgenerate.adapter.config import ExperimentConfigLoader, RepositoryLayout
from nvgenerate.adapter.model_loading import InferenceModelLoader
from nvgenerate.adapter.user_mask import USER_MASK_FORMAT_WARNING, UserMaskLoader
from nvgenerate.image.conditioning import ConditioningTensorBuilder
from nvgenerate.image.mask_conditioned import MaskConditionedImageSampler

IMAGE_INFERENCE_PATH_KEYS = ("trained_autoencoder_path", "trained_diffusion_path", "trained_controlnet_path", "output_dir")


class ImageFromMaskCommand:
    """Parse CLI arguments, validate the user mask, load models and generate one CT/MR image."""

    def __init__(self) -> None:
        self.layout = RepositoryLayout()
        self.config_loader = ExperimentConfigLoader()

    def run(self, argv: list[str] | None = None) -> int:
        """Run the single-sample image-from-mask CLI and return the process exit code."""
        parser = argparse.ArgumentParser(
            prog="nv-generate-image-infer",
            description=(
                "Generate a CT/MR image from a user-provided 3D label mask via the "
                "ControlNet-conditioned image LDM. See the prominent format-requirements "
                "banner that prints at startup."
            ),
        )
        parser.add_argument("--mask", required=True, help="Path to the user-provided mask NIfTI file.")
        parser.add_argument(
            "-t",
            "--config-file",
            required=True,
            help="Config json file that stores network hyper-parameters (e.g. ./configs/config_network_rflow.json).",
        )
        parser.add_argument(
            "-e",
            "--environment-file",
            required=True,
            help="Environment json file that stores environment paths (e.g. ./configs/environment_rflow-ct.json).",
        )
        parser.add_argument(
            "-i",
            "--inference-file",
            required=True,
            help=(
                "Config json file that stores inference hyper-parameters (e.g. "
                "./configs/config_infer.json). Source of modality, num_inference_steps, "
                "autoencoder_sliding_window_infer_size/overlap, cfg_guidance_scale."
            ),
        )
        parser.add_argument("--random-seed", type=int, default=0)
        parser.add_argument("--low-vram", action="store_true", help="Move inactive models to CPU between inference stages.")

        args = parser.parse_args(argv)
        set_determinism(seed=args.random_seed)

        self._print_mask_format_warning()

        # ── Resolve config paths ────────────────────────────────────────────────
        mask_path = self.layout.resolve(args.mask)
        environment_file = self.layout.resolve(args.environment_file)
        config_file = self.layout.resolve(args.config_file)
        inference_file = self.layout.resolve(args.inference_file)
        for path in (mask_path, environment_file, config_file, inference_file):
            if not Path(path).exists():
                print(f"[error] file not found: {path}", file=sys.stderr)
                return 2

        # ── Step 1: validate + load the user's mask ─────────────────────────────
        print("[step 1/4] validating user mask...", file=sys.stderr)
        mask_info = UserMaskLoader().load(mask_path)

        # ── Step 2: load models ─────────────────────────────────────────────────
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[step 2/4] loading models on {device}...", file=sys.stderr)

        # cfg now carries every config key from env + inference + network configs:
        # output_dir, modality, num_inference_steps,
        # autoencoder_sliding_window_infer_size/overlap, cfg_guidance_scale, etc.
        cfg = self.config_loader.load(environment_file, inference_file, config_file)
        self.layout.resolve_attributes(cfg, IMAGE_INFERENCE_PATH_KEYS)
        image_models = InferenceModelLoader(cfg, device, low_vram=args.low_vram).load_image_models()

        include_body_region = image_models.diffusion_unet.include_top_region_index_input
        include_modality = image_models.diffusion_unet.num_class_embeds is not None
        if include_modality:
            print(f"[step 2/4] image DM uses modality conditioning; passing modality={cfg.modality}.", file=sys.stderr)
        if include_body_region:
            print("[step 2/4] image DM uses body-region conditioning; will derive top/bottom_region_index from mask.", file=sys.stderr)

        # ── Step 3: prepare conditioning tensors ────────────────────────────────
        label = mask_info.label.to(device)
        shape = mask_info.shape
        spacing = mask_info.spacing
        latent_channels = cfg.latent_channels
        latent_shape = (latent_channels, shape[0] // 4, shape[1] // 4, shape[2] // 4)
        print(f"[step 3/4] preparing conditioning tensors (latent_shape={latent_shape})...", file=sys.stderr)

        spacing_tensor, top_region_index_tensor, bottom_region_index_tensor, modality_tensor = ConditioningTensorBuilder().build(
            label,
            spacing,
            cfg.modality,
            include_body_region,
            device,
        )

        # ── Step 4: inference ───────────────────────────────────────────────────
        num_inference_steps = int(cfg.num_inference_steps)
        if isinstance(image_models.noise_scheduler, DDPMScheduler) and num_inference_steps != 1000:
            print(
                f"[warn] DDPM scheduler typically requires num_inference_steps=1000; got {num_inference_steps}. Output quality not guaranteed.",
                file=sys.stderr,
            )

        print(f"[step 4/4] running inference (steps={num_inference_steps}, cfg={cfg.cfg_guidance_scale})...", file=sys.stderr)
        sampler = MaskConditionedImageSampler(
            image_models.autoencoder,
            image_models.diffusion_unet,
            image_models.controlnet,
            image_models.noise_scheduler,
            image_models.scale_factor,
            device,
        )
        synthetic_image, returned_label = sampler.sample(
            combine_label_or=label,
            spacing_tensor=spacing_tensor,
            latent_shape=latent_shape,
            output_size=shape,
            noise_factor=1.0,
            top_region_index_tensor=top_region_index_tensor,
            bottom_region_index_tensor=bottom_region_index_tensor,
            modality_tensor=modality_tensor,
            num_inference_steps=num_inference_steps,
            autoencoder_sliding_window_infer_size=cfg.autoencoder_sliding_window_infer_size,
            autoencoder_sliding_window_infer_overlap=cfg.autoencoder_sliding_window_infer_overlap,
            cfg_guidance_scale=cfg.cfg_guidance_scale,
            low_vram=args.low_vram,
        )

        # ── Save output ─────────────────────────────────────────────────────────
        self._save_output(cfg, synthetic_image, returned_label, label, args.mask)
        return 0

    def _save_output(self, cfg: argparse.Namespace, synthetic_image, returned_label, label, mask_argument: str) -> None:
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        src_stem = Path(mask_argument).name.replace(".nii.gz", "").replace(".nii", "")

        label_metatensor = returned_label.cpu().detach()
        if not hasattr(label_metatensor, "meta") or "filename_or_obj" not in label_metatensor.meta:
            label_metatensor = MetaTensor(label_metatensor, meta=getattr(label, "meta", {}))
        label_metatensor.meta["filename_or_obj"] = f"{src_stem}.nii.gz"

        synthetic_metatensor = MetaTensor(synthetic_image.squeeze(0), meta=label_metatensor.meta)

        img_saver = SaveImage(
            output_dir=str(output_dir),
            output_postfix=f"{timestamp}_image",
            output_ext=".nii.gz",
            separate_folder=False,
        )
        img_saver(synthetic_metatensor)

        out_path = output_dir / f"{src_stem}_{timestamp}_image.nii.gz"
        print(f"\n[done] generated image saved to: {out_path}", file=sys.stderr)
        print(f"[done] source mask was: {mask_argument}", file=sys.stderr)

    def _print_mask_format_warning(self) -> None:
        """Print the prominent format-requirements banner at startup."""
        print(USER_MASK_FORMAT_WARNING, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: ``nv-generate-image-infer``."""
    return ImageFromMaskCommand().run(argv)


if __name__ == "__main__":
    sys.exit(main())
