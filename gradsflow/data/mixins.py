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
from typing import Dict, List, Tuple, Union

import torch

from gradsflow.utility import default_device


class DataMixin:
    INPUT_KEY = 0  # other common value - inputs, images, text
    OUTPUT_KEY = 1  # other common values - target, ground
    device = default_device()



    @classmethod
    def send_to_device(cls, data: Union[List, Dict, Tuple, torch.Tensor, int, float]):
        """Send data to be device"""
        pass
