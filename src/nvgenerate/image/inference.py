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

import math

import torch


class DynamicInferrer:
    """Call a model directly for small volumes and use a MONAI sliding-window inferer otherwise."""

    def infer(self, inferer, model, images: torch.Tensor) -> torch.Tensor:
        """Run ``model`` on ``images``, clamping the inferer ROI to the image spatial shape.

        Args:
            inferer: An inference object such as a MONAI ``SlidingWindowInferer``.
            model: Callable model (or ``torch.nn.Module``) used for inference.
            images: Input tensor of shape [N,C,H,W,D] or [N,C,H,W].

        Returns:
            Output from the model or the inferer depending on the input size.
        """
        if torch.numel(images[0:1, 0:1, ...]) <= math.prod(inferer.roi_size):
            return model(images)
        spatial_dims = images.shape[2:]
        orig_roi = inferer.roi_size
        if len(orig_roi) != len(spatial_dims):
            raise ValueError(f"ROI length ({len(orig_roi)}) does not match spatial dimensions ({len(spatial_dims)}).")
        adjusted_roi = [min(roi_dim, img_dim) for roi_dim, img_dim in zip(orig_roi, spatial_dims)]
        inferer.roi_size = adjusted_roi
        output = inferer(network=model, inputs=images)
        inferer.roi_size = orig_roi
        return output
