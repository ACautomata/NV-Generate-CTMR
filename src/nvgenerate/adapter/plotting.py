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

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from monai.transforms import AsDiscrete


class SliceVisualizer:
    """Visualize 3D image and label volumes as 2D orthogonal slices."""

    def find_label_center_loc(self, x: torch.Tensor) -> list[torch.Tensor | None]:
        """Find the center location of non-zero elements in a binary mask.

        Args:
            x: Binary mask tensor. Expected shape: [H, W, D] or [C, H, W, D].

        Returns:
            Center locations for each dimension. Each element is either the middle
            index of non-zero locations or None if no non-zero elements exist.
        """
        label_loc = torch.where(x != 0)
        center_loc: list[torch.Tensor | None] = []
        for loc in label_loc:
            unique_loc = torch.unique(loc)
            if len(unique_loc) == 0:
                center_loc.append(None)
            else:
                center_loc.append(unique_loc[len(unique_loc) // 2])
        return center_loc

    def normalize_label_to_uint8(self, colorize: torch.Tensor, label: torch.Tensor, n_label: int) -> np.ndarray:
        """Normalize and colorize a label tensor to a uint8 image.

        Args:
            colorize: Weight tensor for colorization, shape [3, n_label, 1, 1].
            label: Input label tensor, shape [1, H, W].
            n_label: Number of unique labels.

        Returns:
            Normalized and colorized image as uint8 numpy array, shape [H, W, 3].
        """
        with torch.no_grad():
            post_label = AsDiscrete(to_onehot=n_label)
            label = post_label(label).permute(1, 0, 2, 3)
            label = F.conv2d(label, weight=colorize)
            label = torch.clip(label, 0, 1).squeeze().permute(1, 2, 0).cpu().numpy()
        draw_img = (label * 255).astype(np.uint8)
        return draw_img

    def visualize_one_slice_in_3d(
        self,
        image: torch.Tensor,
        axis: int = 2,
        center: int | None = None,
        mask_bool: bool = True,
        n_label: int = 105,
        colorize: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Extract and visualize a 2D slice from a 3D image or label tensor.

        Args:
            image: Input 3D image or label tensor, shape [1, H, W, D].
            axis: Axis along which to extract the slice (0, 1, or 2).
            center: Index of the slice to extract; the middle slice is used when None.
            mask_bool: If True, treat the input as a label mask and normalize it.
            n_label: Number of labels in the mask, used only when ``mask_bool`` is True.
            colorize: Colorization weights, shape [3, n_label, 1, 1], when provided.

        Returns:
            2D slice of the input: uint8 [3, H, W] for masks, float32 [3, H, W] otherwise.

        Raises:
            ValueError: If the specified axis is not 0, 1, or 2.
        """
        if center is None:
            center = image.shape[2:][axis] // 2
        if axis == 0:
            draw_img = image[..., center, :, :]
        elif axis == 1:
            draw_img = image[..., :, center, :]
        elif axis == 2:
            draw_img = image[..., :, :, center]
        else:
            raise ValueError("axis should be in [0,1,2]")
        if mask_bool:
            draw_img = self.normalize_label_to_uint8(colorize, draw_img, n_label)
        else:
            draw_img = draw_img.squeeze().cpu().numpy().astype(np.float32)
            draw_img = np.stack((draw_img,) * 3, axis=-1)
        return draw_img

    def show_image(self, image: np.ndarray, title: str = "mask") -> None:
        """Plot and display an input image."""
        plt.figure("check", (24, 12))
        plt.subplot(1, 2, 1)
        plt.title(title)
        plt.imshow(image)
        plt.show()

    def to_shape(self, a: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
        """Zero-pad a 3D array to the desired shape, centered with odd padding at the end."""
        x_, y_, z_ = shape
        x, y, z = a.shape
        x_pad = x_ - x
        y_pad = y_ - y
        z_pad = z_ - z
        return np.pad(
            a,
            (
                (x_pad // 2, x_pad // 2 + x_pad % 2),
                (y_pad // 2, y_pad // 2 + y_pad % 2),
                (z_pad // 2, z_pad // 2 + z_pad % 2),
            ),
            mode="constant",
        )

    def get_xyz_plot(
        self,
        image: torch.Tensor,
        center_loc_axis: list[int],
        mask_bool: bool = True,
        n_label: int = 105,
        colorize: torch.Tensor | None = None,
        target_class_index: int = 0,
    ) -> np.ndarray:
        """Generate a concatenated XYZ plot of 2D slices from a 3D image.

        Args:
            image: Input 3D image tensor, shape [1, H, W, D].
            center_loc_axis: Center locations for each of the three axes.
            mask_bool: Whether to apply mask normalization.
            n_label: Number of labels for visualization.
            colorize: Colorization weights, shape [3, n_label, 1, 1], when provided.
            target_class_index: Index of the target class.

        Returns:
            Concatenated 2D image of the three orthogonal slices.
        """
        target_shape = list(image.shape[1:])
        img_list = []

        for axis in range(3):
            center = center_loc_axis[axis]
            img = self.visualize_one_slice_in_3d(
                torch.flip(image.unsqueeze(0), [-3, -2, -1]),
                axis,
                center=center,
                mask_bool=mask_bool,
                n_label=n_label,
                colorize=colorize,
            )
            img = img.transpose([2, 1, 0])
            img = self.to_shape(img, (3, max(target_shape), max(target_shape)))
            img_list.append(img)
            img = np.concatenate(img_list, axis=2).transpose([1, 2, 0])
        return img
