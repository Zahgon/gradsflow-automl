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

import os

os.environ["COMET_DISABLE_AUTO_LOGGING"] = "1"
from typing import TYPE_CHECKING, Optional

BaseExperiment = None
if TYPE_CHECKING:
    from comet_ml import BaseExperiment

from gradsflow.callbacks.base import Callback
from gradsflow.utility.imports import requires

CURRENT_FILE = os.path.dirname(os.path.realpath(__file__))


class CometCallback(Callback):
    """
    [Comet](https://www.comet.ml/) Logging callback.
    This callback requires `comet-ml` to be pre-installed (`pip install comet-ml`).
    Automatically log your Experiment to Comet logging platform. You need to provide API key either by setting
    environment variable `COMET_API_KEY` or directly pass as an argument to the callback.
    Checkout the documentation for more examples.

    Args:
        project_name: Name of the Project
        api_key: project API key
        offline: log experiment offline
    """

    def __init__(
        self,
        project_name: str = "awesome-project",
        workspace: Optional[str] = None,
        experiment_id: Optional[str] = None,
        api_key: Optional[str] = os.environ.get("COMET_API_KEY"),
        code_file: str = CURRENT_FILE,
        offline: bool = False,
        **kwargs,
    ):
        super().__init__(
            model=None,
        )
        self._code_file = code_file
        self._experiment_id = experiment_id
        self.experiment = self._create_experiment(
            project_name=project_name,
            workspace=workspace,
            api_key=api_key,
            offline=offline,
            experiment_id=experiment_id,
            **kwargs,
        )
        self._train_prefix = "train"
        self._val_prefix = "val"








