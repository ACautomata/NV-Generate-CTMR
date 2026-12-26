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
from pathlib import Path

from nvgenerate.mask.labels import LabelRemapper


class LabelMappingFile:
    """Read a MAISI label-remap JSON file (name -> [orig_label, target_label])."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_pairs(self) -> list[tuple[int, int]]:
        """Return the ``(orig, target)`` label pairs stored in the JSON file."""
        with self.path.open(encoding="utf-8") as handle:
            mapping_dict = json.load(handle)
        return [(int(pair[0]), int(pair[1])) for pair in mapping_dict.values()]

    def build_remapper(self) -> LabelRemapper:
        """Build a label remapper from the JSON file."""
        return LabelRemapper(self.load_pairs())
