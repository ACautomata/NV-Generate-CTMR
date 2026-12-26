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

"""Write generated image/label pairs to NIfTI files."""

from __future__ import annotations

import os

from monai.data import MetaTensor
from monai.transforms import SaveImage


class GeneratedPairWriter:
    """Save a generated image/label pair as files with the historical ``sample_`` prefix."""

    def __init__(self, output_dir: str, image_output_ext: str = ".nii.gz", label_output_ext: str = ".nii.gz") -> None:
        self.output_dir = output_dir
        self.image_output_ext = image_output_ext
        self.label_output_ext = label_output_ext

    def save(self, synthetic_images, synthetic_labels, output_postfix: str) -> tuple[str, str]:
        """Save the image and label tensors; return ``(image_filename, label_filename)``."""
        synthetic_labels.meta["filename_or_obj"] = "sample.nii.gz"
        synthetic_images = MetaTensor(synthetic_images, meta=synthetic_labels.meta)
        img_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_image",
            output_ext=self.image_output_ext,
            separate_folder=False,
        )
        img_saver(synthetic_images[0])
        synthetic_images_filename = os.path.join(self.output_dir, "sample_" + output_postfix + "_image" + self.image_output_ext)
        label_saver = SaveImage(
            output_dir=self.output_dir,
            output_postfix=output_postfix + "_label",
            output_ext=self.label_output_ext,
            separate_folder=False,
        )
        label_saver(synthetic_labels[0])
        synthetic_labels_filename = os.path.join(self.output_dir, "sample_" + output_postfix + "_label" + self.label_output_ext)
        return synthetic_images_filename, synthetic_labels_filename
