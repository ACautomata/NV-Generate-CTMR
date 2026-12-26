---
name: download-models
description: How to download pretrained checkpoints (CT, MR, MR-Brain variants) and optional auxiliary data (mask database, anatomy-size-conditions JSON) for NV-Generate-CTMR inference. Trigger when the user asks "where are the checkpoints", "how do I download the model weights", "what does the model download command do", or hits a missing-checkpoint error.
---

# Downloading pretrained models + auxiliary data

This skill covers `python -m nvgenerate.adapter.download` (`nvgenerate.adapter.download`) — the entry point for fetching everything you need before running inference.

## TL;DR

```bash
python -m nvgenerate.adapter.download --version <VARIANT> --root_dir "./" [--model_only]
```

Where `<VARIANT>` is one of `rflow-ct`, `ddpm-ct`, `rflow-mr`, `rflow-mr-brain`.

Files land under `./models/` (weights) and `./datasets/` (optional auxiliary data).

## What gets downloaded per variant

Source: HuggingFace Hub via `huggingface_hub.hf_hub_download`. The downloader also pings each repo's `config.json` once so HuggingFace's download counter ticks.

### `rflow-ct` (CT, Rectified Flow — recommended for CT)

Always downloaded (`models/`):

- `autoencoder_v1.pt` (image AE) — from `nvidia/NV-Generate-CT`
- `mask_generation_autoencoder.pt` — from `nvidia/NV-Generate-CT`
- `mask_generation_diffusion_unet_v2.pt` — from `nvidia/NV-Generate-CT`
- `diff_unet_3d_rflow-ct.pt` (image DM) — from `nvidia/NV-Generate-CT`
- `controlnet_3d_rflow-ct.pt` — from `nvidia/NV-Generate-CT`

If **`--model_only` is NOT set**, also downloads (`datasets/`):

- `all_anatomy_size_conditions.json` — anatomy-size conditions database (Path A in mask-image paired inference)
- `all_masks_flexible_size_and_spacing_4000.zip` — training-mask database for `MaskDatabaseFinder().find(...)` (Path B)
- `candidate_masks_flexible_size_and_spacing_4000.json` — index for the mask DB

### `ddpm-ct` (CT, DDPM — slower but supports body_region input)

Same as `rflow-ct` but swaps:

- `diff_unet_3d_ddpm-ct.pt` + `controlnet_3d_ddpm-ct.pt` (instead of the rflow variants)

And uses `candidate_masks_flexible_size_and_spacing_3000.json` (smaller mask index).

### `rflow-mr-brain` (Brain MRI, Rectified Flow)

Only the image-DM stack (no mask DM, no ControlNet):

- `autoencoder_v1.pt` — from `nvidia/NV-Generate-CT` (yes, MR-Brain reuses the CT image AE)
- `diff_unet_3d_rflow-mr-brain_v1.pt` — from `nvidia/NV-Generate-MR-Brain`

### `rflow-mr` (Other MRI, Rectified Flow)

- `autoencoder_v2.pt` — from `nvidia/NV-Generate-MR`
- `diff_unet_3d_rflow-mr.pt` — from `nvidia/NV-Generate-MR`

## Output layout

```text
./
├── models/
│   ├── autoencoder_v1.pt                      # image AE (CT + MR-Brain)
│   ├── autoencoder_v2.pt                      # image AE (MR)
│   ├── mask_generation_autoencoder.pt         # mask AE (CT only)
│   ├── mask_generation_diffusion_unet_v2.pt   # mask DM v2 (CT only)
│   ├── diff_unet_3d_<variant>.pt              # image DM
│   └── controlnet_3d_<variant>.pt             # ControlNet (CT only)
└── datasets/
    ├── all_anatomy_size_conditions.json       # CT infer_mask-only database
    ├── all_masks_flexible_size_and_spacing_4000.zip
    └── candidate_masks_flexible_size_and_spacing_4000.json
```

The paths above are exactly what the `environment_<variant>.json` configs expect, so as long as you run `python -m nvgenerate.adapter.download` from the repo root with `--root_dir "./"`, no path edits are needed.

## When to use `--model_only`

- **Image-only inference** (`nv-generate-diff-infer`, no mask stage): pass `--model_only`. Neither the mask database nor `all_anatomy_size_conditions.json` are needed.
- **Path A mask generation** (`controllable_anatomy_size` or `controllable_demographics` non-empty): pass `--model_only`. Path A builds its conditioning vector entirely from the 19-d slot map; it does not read `all_anatomy_size_conditions.json`.
- **Path B mask generation** (`anatomy_list` + real-mask DB): **do NOT use `--model_only`**. Path B requires the mask database zip and index.
- **Full download (default)**: omit `--model_only` only when Path B runs.

## License gating

Some HuggingFace repos require you to accept their license terms before downloading. If you hit a 403, visit the repo page and accept terms:

- [nvidia/NV-Generate-CT](https://huggingface.co/nvidia/NV-Generate-CT) — NVIDIA Open Model License
- [nvidia/NV-Generate-MR](https://huggingface.co/nvidia/NV-Generate-MR) — NVIDIA Non-Commercial
- [nvidia/NV-Generate-MR-Brain](https://huggingface.co/nvidia/NV-Generate-MR-Brain) — NVIDIA Open Model License

After accepting, set `HF_TOKEN` in the environment.

## Failure modes and retries

| Symptom | Cause | Fix |
|---|---|---|
| `huggingface_hub.errors.GatedRepoError` | License not accepted | Visit repo page, accept terms, retry |
| `requests.exceptions.ConnectionError` | Network drop | Just re-run — `hf_hub_download` resumes from cache |
| Partial file (size mismatch) | Interrupted download | Delete the partial file in `./models/` or `./datasets/` and re-run |
| Wrong checkpoint shape at inference | Stale cached checkpoint after a model update | Manually delete the local file and re-run |

## Related code

| Module | Role |
|---|---|
| `src/nvgenerate/adapter/download.py` (`python -m nvgenerate.adapter.download`) | CLI for this skill. Contains `ModelDataDownloader.download`, the HF download loop (`HuggingFaceDownloader.fetch`) and the per-repo counter ping (`HuggingFaceDownloader.ensure_hf_download_tracked`). |

## Related skills

- [`infer_image-only`](infer_image-only.md) — uses the image DM only (no ControlNet, no mask DM). Run with `--model_only`.
- [`infer_mask-image-paired`](infer_mask-image-paired.md) — needs the full set (mask AE + mask DM + image DM + ControlNet). Run without `--model_only` if you'll use Path B.
- [`infer_mask-only`](infer_mask-only.md) — mask-stage details.
- [`infer_image-from-mask`](infer_image-from-mask.md) — image-stage details.
