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

from argparse import Namespace
from typing import Any

from monai.bundle import ConfigParser


class MonaiModelFactory:
    """Instantiate networks and schedulers defined in MONAI bundle config namespaces."""

    def __init__(self, args: Namespace) -> None:
        self.args = args

    def define_instance(self, instance_def_key: str) -> Any:
        """Parse the config namespace and instantiate the object at ``instance_def_key``."""
        parser = ConfigParser(vars(self.args))
        parser.parse(True)
        return parser.get_parsed_content(instance_def_key, instantiate=True)
