#  Copyright (c) 2022 GradsFlow. All rights reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import logging
import os
from pathlib import Path

import pandas as pd

from gradsflow.callbacks.base import Callback
from gradsflow.utility.common import to_item

logger = logging.getLogger(__name__)


class CSVLogger(Callback):
    """
    Saves Model training metrics as CSV
    Args:
        filename: filename of the csv
        path: folder path location of the csv
        verbose: Whether to show output
    """

    _name = "CSVLogger"

    def __init__(self, filename: str = "./experiment.csv", path: str = os.getcwd(), verbose: bool = False):
        super().__init__(model=None)
        self.filename = filename
        self.path = path
        self._dst = Path(path) / Path(filename)
        self._logs = []
        self.verbose = verbose

