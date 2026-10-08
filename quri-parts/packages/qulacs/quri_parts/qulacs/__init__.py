# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Qulacs backend (:mod:`quri_parts.qulacs`)
=========================================

Qulacs-based simulator backend for QURI Parts providing statevector and
density-matrix simulation with support for noise models.

Contents:

- :func:`create_qulacs_general_vector_estimator`: create a general estimator using
  Qulacs vector simulation
- :func:`create_qulacs_general_density_matrix_estimator`: create a general estimator
  using Qulacs density-matrix simulation
- :func:`create_qulacs_general_vector_sampler`: create a :class:`GeneralSampler` using
  Qulacs vector simulation
- :func:`create_qulacs_density_matrix_general_sampler`: create a :class:`GeneralSampler`
  that samples from a noisy density matrix
- :func:`evaluate_state_to_vector`: apply a state's circuit to its initial vector and
  return the result
"""

from .estimator import (
    create_qulacs_general_density_matrix_estimator,
    create_qulacs_general_vector_estimator,
)
from .sampler import (
    create_qulacs_density_matrix_general_sampler,
    create_qulacs_general_vector_sampler,
)
from .simulator import evaluate_state_to_vector
from .types import QulacsParametricStateT, QulacsStateT

__all__ = [
    "QulacsStateT",
    "QulacsParametricStateT",
    "create_qulacs_general_density_matrix_estimator",
    "create_qulacs_general_vector_estimator",
    "create_qulacs_density_matrix_general_sampler",
    "create_qulacs_general_vector_sampler",
    "evaluate_state_to_vector",
]
