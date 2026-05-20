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
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from rich import box
from rich.table import Table

from gradsflow.core.base import TrackingValues
from gradsflow.utility.common import GDict, to_item

logger = logging.getLogger(__name__)


@dataclass(init=False)
class BaseTracker:
    global_step: int = 0  # Global training steps
    max_epochs: int = 0
    current_epoch: int = 0  # current train current_epoch
    steps_per_epoch: Optional[int] = None
    train: TrackingValues = TrackingValues()
    val: TrackingValues = TrackingValues()


class Tracker(BaseTracker):
    """
    Tracks loss, accuracy and model weights during model.fit()
    """

    def __init__(self):
        self.train.metrics = GDict()
        self.val.metrics = GDict()
        self.logs: List[Dict] = []

    def __getitem__(self, key: str):  # skipcq: PYL-R1705
        """
        1. key= `train | val` then return respective `TrackingValues` object
        2. key=`metrics` then return a dictionary of metrics
        3. key=`loss` then return a dictionary of losses
        Args:
            key: train, val, metrics or loss

        Returns:
            `TrackingValues` or a Dictionary
        """
        if key in ("train", "val"):
            return self.mode(key)
        elif key == "metrics":
            return {"train": self.train_metrics, "val": self.val_metrics}
        elif key == "loss":
            return {"train": self.train_loss, "val": self.val_loss}

        raise KeyError(f"key {key} is not implemented!")






    def _append_logs(self, key, value):
        """Append Key Value pairs to `Tracker.logs`"""
        pass

    def track_loss(self, loss: float, mode: str):
        """Tracks loss by adding to `Tracker.logs` and maintaining average loss in a single Epoch with `TrackingValues`.
        Update loss with `TrackingValues.update_loss(loss)` which is called with `TrainEvalCallback` at `*_step_end`.
        Args:
            loss: Step Loss
            mode: can be train | val
        """
        pass

    def track_metrics(self, metric: Dict[str, float], mode: str):
        """Tracks metrics by adding to `Tracker.logs` and maintaining average metric in a single Epoch with `TrackingValues`.
        Update  metrics with `TrackingValues.update_metrics(metrics)` which is called with `TrainEvalCallback` at `*_step_end`.
        Args:
            metric: Step metric
            mode: can be train | val
        """
        pass


    def reset(self):
        """Resets epochs, logs and train & val `TrackingValues`."""
        pass
