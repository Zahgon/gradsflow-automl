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
from typing import Dict, List, Optional

from gradsflow.callbacks.base import Callback
from gradsflow.utility.imports import is_installed, requires

logger = logging.getLogger(__name__)

if is_installed("wandb"):
    import wandb

CURRENT_FILE = os.path.dirname(os.path.realpath(__file__))




class WandbCallback(Callback):
    """
    [Weights & Biases](https://www.wandb.com/) Logging callback. To use this callback `pip install wandb`.
    Any metric that contains `epoch` will be plotted with `epoch` and all the other metrics will be plotted against
    `global_step` which is total training steps. You can change the default axis by providing `default_step_metric`.

    Args:
        log_model: Whether to upload model artifact to Wandb
        code_file: path of the code you want to upload as artifact to Wandb
        default_step_metric: Metrics will be plotted against the `default_step_metric`. Default value is `global_step`.

    ```python
    from gradsflow.callbacks import WandbCallback
    from timm import create_model

    cnn = create_model("resnet18", pretrained=False, num_classes=1)
    model = Model(cnn)
    model.compile()
    cb = WandbCallback()
    autodataset = None  # create your dataset
    model.fit(autodataset, callbacks=cb)
    ```
    """

    @requires("wandb", "WandbCallback requires wandb to be installed!")
    def __init__(self, log_model: bool = False, code_file: Optional[str] = None, default_step_metric="global_step"):
        super().__init__()
        if wandb.run is None:
            logger.warning("wandb.init() was not called before initializing WandbCallback()" "Calling wandb.init()")
            wandb.init()
        self._code_file = code_file
        self._train_prefix = "train"
        self._val_prefix = "val"
        self._log_model = log_model
        self._setup(default_step_metric)





