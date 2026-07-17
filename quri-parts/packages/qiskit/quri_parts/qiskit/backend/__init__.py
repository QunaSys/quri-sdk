# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qiskit sampling backends (:mod:`quri_parts.qiskit.backend`)
==============================================================

Public entry point for the Qiskit sampling backends: submit circuits to a
local Qiskit backend, an IBM Quantum Runtime device, or replay previously
saved sampling data, plus a helper to inspect a device's qubit connectivity.

Key classes / functions (for quick orientation):

- :class:`QiskitSamplingBackend` -- sample circuits directly on a Qiskit
  ``qiskit.providers.backend.Backend``
- :class:`QiskitRuntimeSamplingBackend` -- sample circuits on IBM Quantum via
  the Qiskit Runtime SamplerV2 primitive
- :class:`QiskitSavedDataSamplingBackend` -- replay previously recorded
  sampling data instead of executing on hardware
- :class:`Tracker` -- track billable execution time of Qiskit Runtime
  sampling jobs
- :func:`device_connectivity_graph` -- build a networkx graph of a backend's
  qubit coupling map
"""

from .connectivity import device_connectivity_graph
from .primitive import (
    QiskitRuntimeSamplingBackend,
    QiskitRuntimeSamplingJob,
    QiskitRuntimeSamplingResult,
)
from .sampling import QiskitSamplingBackend, QiskitSamplingJob, QiskitSamplingResult
from .saved_sampling import (
    QiskitSavedDataSamplingBackend,
    QiskitSavedDataSamplingJob,
    QiskitSavedDataSamplingResult,
)
from .tracker import Tracker
from .utils import (
    convert_qiskit_sampling_count_to_qp_sampling_count,
    distribute_backend_shots,
    get_backend_min_max_shot,
    get_job_mapper_and_circuit_transpiler,
)

__all__ = [
    "QiskitSamplingBackend",
    "QiskitSamplingJob",
    "QiskitSamplingResult",
    "QiskitRuntimeSamplingBackend",
    "QiskitRuntimeSamplingJob",
    "QiskitRuntimeSamplingResult",
    "device_connectivity_graph",
    "QiskitSavedDataSamplingJob",
    "QiskitSavedDataSamplingResult",
    "QiskitSavedDataSamplingBackend",
    "get_job_mapper_and_circuit_transpiler",
    "get_backend_min_max_shot",
    "distribute_backend_shots",
    "convert_qiskit_sampling_count_to_qp_sampling_count",
    "Tracker",
]
