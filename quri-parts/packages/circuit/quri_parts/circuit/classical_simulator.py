# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from . import gate_names
from .circuit import ImmutableQuantumCircuit
from .gate import QuantumGate

# Gates that flip the target bit when all control bits are 1. Y flips the bit
# like X and only adds a phase.
_CONTROLLED_FLIP_GATES = frozenset(
    {
        gate_names.X,
        gate_names.Y,
        gate_names.CNOT,
        gate_names.TOFFOLI,
        gate_names.MCX,
        gate_names.MCY,
    }
)

# Gates that are diagonal in the computational basis: they only add a phase.
_DIAGONAL_GATES = frozenset(
    {
        gate_names.Identity,
        gate_names.Z,
        gate_names.S,
        gate_names.Sdag,
        gate_names.T,
        gate_names.Tdag,
        gate_names.RZ,
        gate_names.U1,
        gate_names.CZ,
        gate_names.MCZ,
        gate_names.MCS,
        gate_names.MCSdag,
        gate_names.MCT,
        gate_names.MCTdag,
        gate_names.MCRZ,
        gate_names.MCU1,
        gate_names.Measurement,
    }
)


def simulate_classical_circuit(circuit: ImmutableQuantumCircuit) -> int:
    r"""Returns the bit string that a circuit outputs from \|00...0> state.

    Every gate in the circuit must map each computational basis state to another
    one up to a phase. The output is then a single computational basis state, and
    it is computed without a quantum simulator. The supported gates are:

    - Bit flips: ``X``, ``Y``, ``CNOT``, ``SWAP``, ``TOFFOLI``, ``MCX``, ``MCY``,
      and ``Pauli``.
    - Gates diagonal in the computational basis, which leave the bits unchanged:
      ``Identity``, ``Z``, ``S``, ``Sdag``, ``T``, ``Tdag``, ``RZ``, ``U1``, ``CZ``,
      ``MCZ``, ``MCS``, ``MCSdag``, ``MCT``, ``MCTdag``, ``MCRZ``, ``MCU1``, and
      ``Measurement``.

    Args:
        circuit: The circuit to simulate.

    Returns:
        The output bit string as an integer, where bit ``i`` is the value of
        qubit ``i``.

    Raises:
        ValueError: If the circuit contains an unsupported gate.
    """
    bits = 0
    for gate in circuit.gates:
        bits = _apply_gate(gate, bits)
    return bits


def _apply_gate(gate: QuantumGate, bits: int) -> int:
    if gate.name in _DIAGONAL_GATES:
        return bits
    if gate.name in _CONTROLLED_FLIP_GATES:
        if all(bits >> c & 1 for c in gate.control_indices):
            bits ^= 1 << gate.target_indices[0]
        return bits
    if gate.name == gate_names.SWAP:
        i, j = gate.target_indices
        if (bits >> i & 1) != (bits >> j & 1):
            bits ^= (1 << i) | (1 << j)
        return bits
    if gate.name == gate_names.Pauli:
        for index, pauli_id in zip(gate.target_indices, gate.pauli_ids):
            if pauli_id in (1, 2):  # X or Y
                bits ^= 1 << index
        return bits
    raise ValueError(f"{gate.name} is not supported by simulate_classical_circuit.")
