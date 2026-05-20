#  Copyright (c) 2021 GradsFlow. All rights reserved.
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
import inspect
import logging
import os
from enum import Enum
from typing import Any, Dict, Optional, Union

import ray
from ray import tune
from ray.tune.search.sample import Domain
from torch import nn

from gradsflow.data import AutoDataset
from gradsflow.models import Model
from gradsflow.models.constants import LEARNER
from gradsflow.models.model import METRICS_TYPE
from gradsflow.tuner.tuner import ComplexObject, Tuner

logger = logging.getLogger(__name__)


class State(Enum):
    TUNER = "tuner"


class AutoModelV2:
    """Search Hyperparameter for your `Model`

    Examples:
        ```python
        tuner = Tuner()
        cnns = tuner.suggest_complex("learner", cnn1, cnn2)
        optimizers = tuner.choice("optimizer", "adam", "sgd")
        loss = "crossentropyloss"
        model = AutoModelV2(cnns)
        model.hp_tune(tuner, autodataset, max_epochs=10)
        ```

    Args:
        learner: tuner.
        optimization_metric: metric on which to optimize model on
        mode: max or min for optimization_metric

    """

    TEST = os.environ.get("GF_CI", "false").lower() == "true"

    def __init__(
        self,
        learner: Union[ComplexObject, nn.Module],
        optimization_metric: Optional[str] = None,
        mode: Optional[str] = None,
    ):
        self.tuner: Tuner = Tuner()
        self.learner = self._register_model(LEARNER, learner)
        self.optimization_metric = optimization_metric or "train_loss"
        self.mode = mode or "min"
        self.analysis = None
        self._non_domain_config = {"compile": {}}


    # skipcq: PYL-W0613
    def compile(
        self,
        loss: Union[str, Domain] = None,
        optimizer: Union[str, Domain] = None,
        learning_rate: Union[float, Domain] = 3e-4,
        optimizer_config: Union[Dict[str, Domain], None] = None,
        metrics: METRICS_TYPE = None,
    ) -> None:
        compile_config = locals()
        for k, v in compile_config.items():
            logger.debug(f"compile: {k}, {v}")
            if k in ("self", "compile"):
                continue
            if isinstance(v, Domain):
                self.tuner.update_search_space(k, v)
            else:
                self._non_domain_config["compile"][k] = v

    def _get_learner(self, hparams, tuner):
        """Fetch learner from tuner or self.learner"""
        pass

    def build_model(self, hparams, tuner) -> Model:
        """build and compile Model"""
        pass


