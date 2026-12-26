# Setup and Installation

## Prerequisites

- Python 3.11+
- NVIDIA GPU with at least 16GB VRAM (see [GPU requirements](#gpu-requirements) below)
- CUDA 11.8+ or CUDA 12.x

## Installation

### From source

```bash
git clone https://github.com/nvidia-medtech/NV-Generate-CTMR.git
cd NV-Generate-CTMR
make setup   # editable install with dev/notebook tools (pip install -e ".[dev]")
```

`make setup` installs the `nvgenerate` package and the `nv-generate-*` command-line entry points. All project tasks run through the root `Makefile` (`make help` lists them).

### Repository layout

The installable package is `nv-generate-ctmr` (import name `nvgenerate`, `src/nvgenerate/`). The business modules `mask/`, `image/`, `controlnet/`, `training/` and `evaluation/` hold the domain logic and own their CLI entry points; `adapter/` is the outer technology layer (config loading, model construction, download, IO, runtime). Business modules may import `nvgenerate.adapter.*`, while `adapter` must not import any business module; `make lint-architecture` checks this (see `docs/adr/0005` and `docs/adr/0006`).

### Key Dependencies

| Package | Version | Notes |
|---------|---------|-------|
| `torch` | >=2.1.0,<2.16.0 | PyTorch with CUDA support (2.16 breaks MONAI's import) |
| `monai` | >=1.5.0 | Required for MR support; CT works with >=1.3.2 |
| `numpy` | >=1.24.0 | Numerical computing |
| `scipy` | >=1.10.0 | Scientific computing |
| `scikit-image` | >=0.20.0 | Image processing utilities |
| `nibabel` | >=5.0.0 | NIfTI file I/O |
| `matplotlib` | >=3.7.0 | Visualization |
| `einops` | >=0.7.0 | Tensor operations for model architecture |
| `huggingface_hub` | >=0.20.0 | Model weight download |
| `tqdm` | >=4.65.0 | Progress bars |
| `torchvision` | >=0.16.0 | Feature extractor for FID evaluation |
| `tensorboard` | >=2.14.0 | Training logging |

### MONAI Version Requirements

- **For CT generation only (`ddpm-ct`, `rflow-ct`)**: `monai>=1.3.2`
- **For MR generation (`rflow-mr`)**: `monai>=1.5.0`

`pyproject.toml` specifies `monai>=1.5.0` to cover both CT and MR use cases. It is the single source for dependencies (`[project] dependencies`); development and notebook tools (`ruff`, `nbclient`, `nbformat`, `ipykernel`) live in the optional `dev` extra installed by `make setup`.

## GPU Requirements

GPU requirement depends on the size of the images you want to generate:

- **512x512x128**: minimum 16GB GPU memory for both training and inference
- **512x512x512**: minimum 40GB for training, 24GB for inference

See [docs/inference.md](inference.md) for detailed GPU memory usage tables by output size and configuration.

## Downloading Model Weights

Model weights are automatically downloaded from HuggingFace when running inference. You can also download them manually:

```bash
# Download CT models (rflow-ct)
python -m nvgenerate.adapter.download --version rflow-ct --root_dir "./" --model_only

# Download MR models (rflow-mr)
python -m nvgenerate.adapter.download --version rflow-mr --root_dir "./" --model_only

# Download legacy CT models (ddpm-ct)
python -m nvgenerate.adapter.download --version ddpm-ct --root_dir "./" --model_only
```

Model weights are hosted on HuggingFace:

- [nvidia/NV-Generate-CT](https://huggingface.co/nvidia/NV-Generate-CT) -- CT image generation (ddpm-ct, rflow-ct)
- [nvidia/NV-Generate-MR](https://huggingface.co/nvidia/NV-Generate-MR) -- MR image generation (rflow-mr)

## Development Hooks

Enable the Git Flow and Python-rule hooks for this clone:

```bash
make hooks
```

Run the same checks locally with `make lint` (Git Flow, Python rules, architecture, Ruff and Markdown), `make test`, and `make check` (lint + tests + notebook check); format Python with `make format`. `make test` runs the CPU unit tests without model weights; CI installs CPU-only PyTorch wheels before running them. GitHub labels, rulesets and secrets are managed by `make bootstrap` (see `docs/agents/git-flow.md`).

The tutorials live in `notebooks/` (for example `notebooks/inference_tutorial.ipynb`). Check them statically with `make notebook-check`, or execute one with `make notebook-execute NOTEBOOK=notebooks/<name>.ipynb` (requires the dev extra installed by `make setup`; not run in CI).

For GitHub AI review, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`; `make bootstrap` uploads it to the repository Actions secret. Do not commit the key.
