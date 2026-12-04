# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Callable, cast

from quri_parts.circuit import QuantumCircuit, X
from quri_parts.core.sampling import MeasurementCounts
from quri_parts.core.sampling.classical import (
    create_classical_sampler,
    create_classical_state_sampler,
)
from quri_parts.core.state import ClassicalState


def test_classical_sampler() -> None:
    circuit = QuantumCircuit(3)
    circuit.add_X_gate(0)
    circuit.add_CNOT_gate(0, 2)
    sampler = create_classical_sampler()
    assert sampler(circuit, 5) == {0b101: 5}
    assert sampler(circuit, 0) == {}
    kw_sampler = cast(Callable[..., MeasurementCounts], sampler)
    assert kw_sampler(circuit, shots=5) == {0b101: 5}


def test_classical_state_sampler() -> None:
    state = ClassicalState(2).with_gates_applied([X(1)])
    sampler = create_classical_state_sampler()
    assert sampler(state, 3) == {0b10: 3}
    assert sampler(state, 0) == {}
    kw_sampler = cast(Callable[..., MeasurementCounts], sampler)
    assert kw_sampler(state, shots=3) == {0b10: 3}
