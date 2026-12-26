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

"""Shape rounding helper for diffusion training-data preparation."""

from __future__ import annotations


class DimensionRounder:
    """Round volume dimensions to the nearest multiple of a base (minimum one base)."""

    def round_to_multiple(self, number: int, base_number: int = 128) -> int:
        """Round ``number`` to a multiple of ``base_number`` with a minimum value of ``base_number``.

        Args:
            number: Number to be rounded.
            base_number: Number to be common divisor.

        Returns:
            Rounded number.
        """
        # Convert to float, divide by base, round to nearest integer, clamp to >= 1*base, and multiply back.
        new_number = max(round(float(number) / float(base_number)), 1.0) * float(base_number)
        return int(new_number)
