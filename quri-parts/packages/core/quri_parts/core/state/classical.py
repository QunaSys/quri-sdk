# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import Counter
from typing import Mapping, Optional, Union

from quri_parts.circuit import (
    GateSequence,
    ImmutableQuantumCircuit,
    simulate_classical_circuit,
)

from .state import CircuitQuantumState, CircuitQuantumStateMixin


class ClassicalState(CircuitQuantumStateMixin, CircuitQuantumState):
    r"""ClassicalState represents a state given as a result of applying a
    classical circuit to \|00...0> state.

    The circuit may only contain the gates supported by
    :func:`~quri_parts.circuit.simulate_classical_circuit`. The state is then a
    single computational basis state up to a phase, and it is sampled without a
    quantum simulator.

    Args:
        n_qubits: The number of qubits.
        circuit: The circuit to apply. If omitted, an empty circuit is used.
    """

    def __init__(
        self, n_qubits: int, circuit: Optional[ImmutableQuantumCircuit] = None
    ) -> None:
        self._n_qubits: int = n_qubits
        CircuitQuantumStateMixin.__init__(self, n_qubits, circuit)

    def __repr__(self) -> str:
        return "{}(n_qubits={}, circuit={})".format(
            self.__class__.__name__,
            self._n_qubits,
            self.circuit,
        )

    @property
    def qubit_count(self) -> int:
        """The number of qubits."""
        return self._n_qubits

    def with_gates_applied(self, gates: GateSequence) -> "ClassicalState":
        """Returns a new state with the gates applied.

        The original state is not changed.

        Args:
            gates: The gates to apply.

        Returns:
            A new :class:`ClassicalState` whose circuit has the gates appended.
        """
        circuit = self.circuit + gates
        return ClassicalState(self._n_qubits, circuit)

    def sample(self, shots: int) -> Mapping[int, Union[int, float]]:
        """Samples the state.

        Args:
            shots: The number of shots.

        Returns:
            A mapping from the output bit string to ``shots``, or an empty mapping
            if ``shots`` is 0.

        Raises:
            ValueError: If the circuit contains a gate that
                :func:`~quri_parts.circuit.simulate_classical_circuit` does not
                support.
        """
        bits = simulate_classical_circuit(self.circuit)
        return Counter({bits: shots}) if shots else Counter()
