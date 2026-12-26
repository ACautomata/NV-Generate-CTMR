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

"""Outlier and intensity quality checks for generated CT images."""

from __future__ import annotations

import logging

import numpy as np

QUALITY_LABEL_GROUPS = {
    "liver": [1],
    "spleen": [3],
    "pancreas": [4],
    "kidney": [5, 14],
    "lung": [28, 29, 30, 31, 31],
    "brain": [22],
    "hepatic tumor": [26],
    "bone lesion": [128],
    "lung tumor": [23],
    "colon cancer primaries": [27],
    "pancreatic tumor": [24],
    "bone": list(range(33, 57)) + list(range(63, 98)) + [120, 122, 127],
}


class MaskedRegionExtractor:
    """Extract image voxels inside specified label values from a 3D volume."""

    def extract(self, label_data, image_data, labels) -> np.ndarray:
        """Extract and return image data corresponding to the given labels.

        Args:
            label_data (np.ndarray): Label volume.
            image_data (np.ndarray): Image volume with the same shape as ``label_data``.
            labels (list of int): Label values selecting the voxels.

        Returns:
            np.ndarray: Selected voxels from ``image_data`` (empty when no labels).

        Raises:
            ValueError: If ``image_data`` and ``label_data`` do not have the same shape.
        """
        if image_data.shape != label_data.shape:
            raise ValueError(
                f"Shape mismatch: image_data has shape {image_data.shape}, but label_data has shape {label_data.shape}. They must be the same."
            )

        if not labels:
            return np.array([])

        labels = list(set(labels))

        # Optimize performance based on the number of labels
        num_label_acceleration_thresh = 3
        if len(labels) >= num_label_acceleration_thresh:
            mask = np.isin(label_data, labels)
        else:
            mask = np.zeros_like(label_data, dtype=bool)
            for label in labels:
                mask = np.logical_or(mask, label_data == label)

        return image_data[mask.astype(bool)]


class ImageOutlierChecker:
    """Compare per-label median intensities with precomputed thresholds."""

    def __init__(self, region_extractor: MaskedRegionExtractor | None = None) -> None:
        self.region_extractor = region_extractor if region_extractor is not None else MaskedRegionExtractor()

    def check(self, statistics, image_data, label_data, label_int_dict) -> dict:
        """Return per-label outlier results with median value and thresholds."""
        outlier_results = {}

        for label_name, stats in statistics.items():
            low_thresh = min(stats["sigma_6_low"], stats["percentile_0_5"])
            high_thresh = max(stats["sigma_6_high"], stats["percentile_99_5"])

            if label_name == "bone":
                high_thresh = 1000.0

            labels = label_int_dict.get(label_name, [])
            masked_data = self.region_extractor.extract(label_data, image_data, labels)
            masked_data = masked_data[~np.isnan(masked_data)]

            if len(masked_data) == 0 or masked_data.size == 0:
                outlier_results[label_name] = {
                    "is_outlier": False,
                    "median_value": None,
                    "low_thresh": low_thresh,
                    "high_thresh": high_thresh,
                }
                continue

            median_value = np.nanmedian(masked_data)

            if np.isnan(median_value):
                median_value = None
                is_outlier = False
            else:
                is_outlier = median_value < low_thresh or median_value > high_thresh

            outlier_results[label_name] = {
                "is_outlier": is_outlier,
                "median_value": median_value,
                "low_thresh": low_thresh,
                "high_thresh": high_thresh,
            }

        return outlier_results


class CtImageQualityGate:
    """Gate generated CT image/label pairs on per-organ intensity statistics."""

    def __init__(self, median_statistics, label_int_dict=None, outlier_checker: ImageOutlierChecker | None = None) -> None:
        self.median_statistics = median_statistics
        self.label_int_dict = QUALITY_LABEL_GROUPS if label_int_dict is None else label_int_dict
        self.outlier_checker = outlier_checker if outlier_checker is not None else ImageOutlierChecker()

    def passes(self, image_data, label_data, perform_quality_check=True) -> bool:
        """Return True when the image passes the quality check or checking is disabled."""
        if not perform_quality_check:
            return True
        outlier_results = self.outlier_checker.check(self.median_statistics, image_data, label_data, self.label_int_dict)
        for label, result in outlier_results.items():
            if result.get("is_outlier", False):
                logging.info(
                    f"Generated image quality check for label '{label}' failed: median value {result['median_value']} is outside the acceptable range ({result['low_thresh']} - {result['high_thresh']})."
                )
                return False
        return True
