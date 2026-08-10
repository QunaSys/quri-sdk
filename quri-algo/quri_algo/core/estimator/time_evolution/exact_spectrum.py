# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact spectrum (:mod:`quri_algo.core.estimator.time_evolution.exact_spectrum`)
=================================================================================

Exact time-evolution estimator using full matrix
exponentiation of the Hamiltonian spectrum.

Key classes / functions (for quick orientation):

- :class:`ExactTimeEvolutionExpectationValueEstimator` -- Estimate with matrix multiplication.
"""


from typing import NamedTuple, Optional, cast

import numpy as np
import numpy.typing as npt
from quri_parts.circuit.transpile import CircuitTranspiler
from quri_parts.core.estimator import Estimate
from quri_parts.core.utils.deprecation import deprecated_shots_kwarg
from quri_parts.qulacs.simulator import evaluate_state_to_vector

from quri_algo.core.estimator import State
from quri_algo.problem import Hamiltonian

from .interface import TimeEvolutionExpectationValueEstimator


class _Estimate(NamedTuple):
    value: complex
    error: float = np.nan


class ExactTimeEvolutionExpectationValueEstimator(
    TimeEvolutionExpectationValueEstimator[State]
):
    """Estimate with matrix multiplication."""

    def __init__(
        self,
        hamiltonian: Hamiltonian,
        eigenvalues: npt.NDArray[np.complex128],
        eigenvectors: npt.NDArray[np.complex128],
        *,
        transpiler: CircuitTranspiler | None = None
    ):
        self.hamiltonian = hamiltonian
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.transpiler = transpiler

    @deprecated_shots_kwarg
    def __call__(
        self, state: State, evolution_time: float, shots: Optional[int] = None
    ) -> Estimate[complex]:
        vector = evaluate_state_to_vector(state).vector
        pi = np.abs(vector.conj() @ self.eigenvectors) ** 2
        exp = np.exp(-1j * evolution_time * self.eigenvalues)
        return _Estimate(value=cast(complex, pi @ exp))
