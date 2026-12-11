# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from quri_parts.circuit import ImmutableQuantumCircuit
from quri_parts.core.state import ClassicalState

from . import MeasurementCounts, Sampler, StateSampler


def _classical_state_sampler(state: ClassicalState, shots: int) -> MeasurementCounts:
    return state.sample(shots)


def _classical_sampler(
    circuit: ImmutableQuantumCircuit, shots: int
) -> MeasurementCounts:
    return ClassicalState(circuit.qubit_count, circuit).sample(shots)


def create_classical_sampler() -> Sampler:
    """Returns a :class:`~quri_parts.core.sampling.Sampler` that samples a
    circuit with :func:`~quri_parts.circuit.simulate_classical_circuit`.

    The circuit may only contain the gates that
    :func:`~quri_parts.circuit.simulate_classical_circuit` supports. Every shot
    gives the same bit string.
    """
    return _classical_sampler


def create_classical_state_sampler() -> StateSampler[ClassicalState]:
    """Returns a :class:`~quri_parts.core.sampling.StateSampler` that samples a
    :class:`~quri_parts.core.state.ClassicalState`."""
    return _classical_state_sampler
