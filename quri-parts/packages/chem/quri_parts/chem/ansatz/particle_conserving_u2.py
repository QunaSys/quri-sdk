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
Particle-conserving U2 (:mod:`quri_parts.chem.ansatz.particle_conserving_u2`)
=============================================================================

Particle-conserving U2 ansatz.

Provides a parametric quantum circuit that conserves particle number
and spin under the Jordan-Wigner mapping, using per-qubit RZ rotations
and controlled RX exchange gates.

Reference: P. Kl. Barkoutsos et al., Phys. Rev. A 98, 022322 (2018),
`arXiv:1805.04340 <https://arxiv.org/abs/1805.04340>`_.

Contents:

- :class:`ParticleConservingU2`: the U2 parametric circuit
"""

from typing import Sequence

from quri_parts.circuit import (
    ImmutableLinearMappedParametricQuantumCircuit,
    LinearMappedParametricQuantumCircuit,
)
from quri_parts.circuit.utils.controlled_rotations import add_controlled_RX_gate


class ParticleConservingU2(ImmutableLinearMappedParametricQuantumCircuit):
    """Parametric quantum circuit that conserves the number of particles. Note
    that this circuit conserves the particle number and spins only if the state
    applied to is represented based on the Jordan-Wigner transformation.

    Ref.
        P. Kl. Barkoutsos et al.,
        Quantum algorithms for electronic structure calculations: particle/hole
        Hamiltonian and optimized wavefunction expansions,
        Phys. Rev. A 98, 022322

        See also PennyLane's documentations,
        `qml.ParticleConservingU2 <https://docs.pennylane.ai/en/latest/code/api/
        pennylane.ParticleConservingU2.html>`_

    Args:
        n_spin_orbitals: Number of spin orbitals.
        n_layers: Number of layers :math:`D`.
    """

    def __init__(self, n_spin_orbitals: int, n_layers: int):
        circuit = LinearMappedParametricQuantumCircuit(n_spin_orbitals)

        block_gate_qindices = [(i, i + 1) for i in range(0, n_spin_orbitals - 1, 2)]
        block_gate_qindices += [(i, i + 1) for i in range(1, n_spin_orbitals - 1, 2)]

        for i in range(n_layers):
            for j in range(n_spin_orbitals):
                theta = circuit.add_parameter(f"theta_{i}_{j}")
                circuit.add_ParametricRZ_gate(j, {theta: 1.0})
            for qidx1, qidx2 in block_gate_qindices:
                circuit.extend(_u2_ex_gate(n_spin_orbitals, i, (qidx1, qidx2)))

        super().__init__(circuit)


def _u2_ex_gate(
    qubit_count: int, layer_index: int, qubit_indices: Sequence[int]
) -> LinearMappedParametricQuantumCircuit:
    circuit = LinearMappedParametricQuantumCircuit(qubit_count)
    phi = circuit.add_parameter(f"phi_{layer_index}_{qubit_indices[0]}")
    circuit.add_CNOT_gate(qubit_indices[0], qubit_indices[1])

    add_controlled_RX_gate(circuit, qubit_indices[1], qubit_indices[0], {phi: 2.0})

    circuit.add_CNOT_gate(qubit_indices[0], qubit_indices[1])

    return circuit
