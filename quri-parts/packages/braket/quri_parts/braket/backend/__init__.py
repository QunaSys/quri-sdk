# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Braket sampling backends (:mod:`quri_parts.braket.backend`)
==============================================================

Sampling backends for executing QURI Parts circuits on Amazon Braket
devices and simulators, including a variant that records raw execution
data and can later replay it without re-running the device.

Key classes / functions (for quick orientation):

- :class:`BraketSamplingBackend` -- runs circuits via ``braket.devices.Device.run``
- :class:`BraketSamplingJob` -- job wrapper around a ``braket.tasks.QuantumTask``
- :class:`BraketSamplingResult` -- result wrapper around a \
``braket.tasks.GateModelQuantumTaskResult``
- :class:`BraketSavedDataSamplingBackend` -- replays previously saved sampling data
- :class:`BraketSavedDataSamplingJob` -- job wrapper for a replayed saved sampling result
- :class:`BraketSavedDataSamplingResult` -- result wrapper around saved raw counts data
- :func:`device_connectivity_graph` -- build a qubit connectivity graph for a device
"""

from .device import device_connectivity_graph
from .sampling import BraketSamplingBackend, BraketSamplingJob, BraketSamplingResult
from .saved_sampling import (
    BraketSavedDataSamplingBackend,
    BraketSavedDataSamplingJob,
    BraketSavedDataSamplingResult,
)

__all__ = [
    "BraketSamplingBackend",
    "BraketSamplingJob",
    "BraketSamplingResult",
    "device_connectivity_graph",
    "BraketSavedDataSamplingBackend",
    "BraketSavedDataSamplingJob",
    "BraketSavedDataSamplingResult",
]
