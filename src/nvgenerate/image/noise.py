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

import torch


class NoiseLatentInitializer:
    """Initialize float16 random-noise latent tensors for image or mask generation."""

    def initialize(self, latent_shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Return a ``(1, *latent_shape)`` float16 random tensor on ``device``."""
        return torch.randn([1] + list(latent_shape)).half().to(device)
