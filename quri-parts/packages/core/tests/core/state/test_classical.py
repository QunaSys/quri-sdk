# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from quri_parts.circuit import CNOT, H, QuantumCircuit, X
from quri_parts.core.state import CircuitQuantumState, ClassicalState


class TestClassicalState:
    def test_is_circuit_quantum_state(self) -> None:
        assert isinstance(ClassicalState(2), CircuitQuantumState)

    def test_init_with_circuit(self) -> None:
        circuit = QuantumCircuit(2)
        circuit.add_X_gate(1)
        state = ClassicalState(2, circuit)
        assert state.qubit_count == 2
        assert state.circuit == circuit.freeze()

    def test_init_qubit_count_mismatch(self) -> None:
        with pytest.raises(ValueError):
            ClassicalState(2, QuantumCircuit(3))

    def test_with_gates_applied(self) -> None:
        state = ClassicalState(3)
        applied = state.with_gates_applied([X(0), CNOT(0, 2)])
        assert isinstance(applied, ClassicalState)
        assert applied.qubit_count == 3
        assert state.circuit.gates == ()
        assert applied.sample(10) == {0b101: 10}

    def test_sample_empty_circuit(self) -> None:
        assert ClassicalState(2).sample(5) == {0: 5}

    def test_sample_zero_shots(self) -> None:
        assert ClassicalState(2).with_gates_applied([X(0)]).sample(0) == {}

    def test_sample_unsupported_gate(self) -> None:
        state = ClassicalState(1).with_gates_applied([H(0)])
        with pytest.raises(ValueError, match="simulate_classical_circuit"):
            state.sample(1)
