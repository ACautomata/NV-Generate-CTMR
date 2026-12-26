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

from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import tempfile
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from monai.utils import RankFilter, set_determinism


class DeterminismSeeder:
    """Seed MONAI/Torch determinism from an optional user seed (random seed when omitted)."""

    def apply(self, seed: int | None = None) -> int:
        """Set determinism with ``seed`` (or a random seed in ``0..99999``) and return the chosen seed."""
        random_seed = random.randint(0, 99999) if seed is None else seed
        set_determinism(random_seed)
        return random_seed


class LoggerConfigurator:
    """Configure process logging with the project log format and rank filtering."""

    def configure(self, logger_name: str = "") -> logging.Logger:
        """Return a logger configured with the shared format and DDP rank filter."""
        logger = logging.getLogger(logger_name)
        if dist.is_initialized():
            logger.addFilter(RankFilter())
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s.%(msecs)03d][%(levelname)5s](%(name)s) - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        return logger


class DistributedRuntime:
    """Initialize torch.distributed process groups for training and batch inference."""

    def initialize(self, num_gpus: int) -> tuple[int, int, torch.device]:
        """Initialize NCCL when multiple GPUs are requested; return local rank, world size and device."""
        if torch.cuda.is_available() and num_gpus > 1:
            dist.init_process_group(backend="nccl", init_method="env://")
            local_rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            local_rank = 0
            world_size = 1
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return local_rank, world_size, device

    def join_torchrun(self, timeout_seconds: int = 7200) -> tuple[int, int, torch.device]:
        """Join an existing torchrun process group via env:// with the given NCCL timeout."""
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(seconds=timeout_seconds))

        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(dist.get_world_size())
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return local_rank, world_size, device

    def setup_process_group(self, rank: int, world_size: int) -> torch.device:
        """Initialize the DDP process group for the given rank and world size."""
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(seconds=36000),
            rank=rank,
            world_size=world_size,
        )
        dist.barrier()
        return torch.device(f"cuda:{rank}")


class TorchrunLauncher:
    """Launch a Python module with torchrun and collect its per-rank output index."""

    def run(self, module: str, module_args: list[str], num_gpus: int = 1) -> Any:
        """Run ``torchrun -m <module>`` with args and return the JSON written to ``--out_index``."""
        num_nodes = 1
        with tempfile.TemporaryDirectory() as tmpd:
            out_index = os.path.join(tmpd, "outputs.json")
            full_args = [*module_args, "--out_index", out_index]
            cmd = [
                "torchrun",
                "--nproc_per_node",
                str(num_gpus),
                "--nnodes",
                str(num_nodes),
                "-m",
                module,
                *full_args,
            ]
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
            try:
                for line in iter(proc.stdout.readline, ""):
                    if not line and proc.poll() is not None:
                        break
                    if line:
                        print(line.rstrip())
            finally:
                stdout, stderr = proc.communicate()
                if stdout:
                    print(stdout, end="")
                if stderr:
                    print(stderr, end="")
            if os.path.exists(out_index):
                with open(out_index) as handle:
                    return json.load(handle)
            return None
