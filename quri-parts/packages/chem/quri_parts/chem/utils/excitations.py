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
Excitations (:mod:`quri_parts.chem.utils.excitations`)
======================================================

Excitation index enumeration and particle-conserving circuit builders.

Provides helpers to enumerate single and double excitations given a
number of spin orbitals and fermions, and functions to append the
corresponding Givens-rotation gates to a parametric circuit.

Contents:

- :func:`excitations`: enumerate single and double excitation indices
- :func:`add_single_excitation_circuit`: Givens rotation gate
- :func:`add_double_excitation_circuit`: extended Givens rotation gate
- :data:`SingleExcitation`: type alias for a single excitation (2 indices)
- :data:`DoubleExcitation`: type alias for a double excitation (4 indices)
"""

from typing import Optional, Sequence, cast

from typing_extensions import TypeAlias

from quri_parts.circuit import (
    LinearMappedParametricQuantumCircuit,
    Parameter,
    ParameterOrLinearFunction,
)
from quri_parts.circuit.utils.controlled_rotations import add_controlled_RY_gate

#: Alias of ``tuple[int, int]`` which represents the set of orbital indices involved in
#: excitation. The first element is the index of an occupied orbital and the second
#: element is the index of an unoccupied index.
SingleExcitation: TypeAlias = tuple[int, int]

#: Alias of ``tuple[int, int, int, int]`` which represents the set of orbital indices
#: involved in excitation. The first and second element is the indices of occupied
#: orbitals and the third and fourth element is the indices of unoccupied orbitals.
DoubleExcitation: TypeAlias = tuple[int, int, int, int]


def excitations(
    n_spin_orbitals: int,
    n_fermions: int,
    delta_sz: float = 0,
    occupied_indices: Optional[Sequence[int]] = None,
) -> tuple[Sequence[SingleExcitation], Sequence[DoubleExcitation]]:
    """Returns the list of excitation indices for :attr:`n_spin_orbitals` and
    :attr:`n_fermions` with :attr:`delta_sz` as a tuple of
    :attr:`SingleExcitation` and :class:`DoubleExcitation`.

    Even indices are spin up and odd indices are spin down.

    Args:
        n_spin_orbitals: Number of spin orbitals.
        n_fermions: Number of fermions.
        delta_sz: Change of the spin projection caused by each excitation.
        occupied_indices: Spin orbitals occupied in the reference state. Excitations
            go from these orbitals to the others. Defaults to the lowest
            :attr:`n_fermions` spin orbitals.
    """
    if occupied_indices is None:
        occupied_indices = range(n_fermions)
    occ_set = set(occupied_indices)
    if len(occ_set) != len(occupied_indices):
        raise ValueError(
            "occupied_indices must contain unique indices, but got "
            f"{list(occupied_indices)}."
        )
    if len(occ_set) != n_fermions:
        raise ValueError(
            f"occupied_indices must have {n_fermions} indices (n_fermions), "
            f"but got {len(occ_set)}."
        )
    if not all(0 <= i < n_spin_orbitals for i in occ_set):
        raise ValueError(
            f"occupied_indices must be in [0, {n_spin_orbitals}), but got "
            f"{list(occupied_indices)}."
        )
    occ = sorted(occ_set)
    vir = [i for i in range(n_spin_orbitals) if i not in occ_set]
    sz = [0.5 if (i % 2 == 0) else -0.5 for i in range(n_spin_orbitals)]
    singles = []
    doubles = []
    for r in occ:
        for p in vir:
            if sz[p] - sz[r] == delta_sz:
                singles.append((r, p))
    for i_s, s in enumerate(occ):
        for r in occ[i_s + 1 :]:
            for i_q, q in enumerate(vir):
                for p in vir[i_q + 1 :]:
                    if sz[p] + sz[q] - sz[r] - sz[s] == delta_sz:
                        doubles.append((s, r, q, p))

    return singles, doubles


def to_spin_symmetric_order(double_excitation: DoubleExcitation) -> DoubleExcitation:
    """Convert ΔSz=0 double excitation operators to make the indices of the
    ladder operators consistent with that of the following equation:

    .. math::
        \\begin{align}
            T &= T_1+T_2 \\\\
              &= \\sum_{I, A} \\left(
                    t_{I\\uparrow}^{A\\uparrow}
                    c_{A \\uparrow}^{\\dagger}c_{I\\uparrow} +
                    t_{I\\downarrow}^{A\\downarrow}
                    c_{A \\downarrow}^{\\dagger}c_{I\\downarrow}
                \\right) \\\\
              &\\quad + \\left[
                    \\sum_{I, J, A, B}
                        t_{I\\uparrow J\\downarrow}^{A\\uparrow B\\downarrow}
                        c_{A\\uparrow}^{\\dagger} c_{B\\downarrow}^{\\dagger}
                        c_{J\\downarrow}c_{I\\uparrow} +
                    \\sum_{I<J, A<B}
                    \\left(
                        t_{I\\uparrow J\\uparrow}^{A\\uparrow B\\uparrow}
                        c_{A\\uparrow}^{\\dagger} c_{B\\uparrow}^{\\dagger}
                        c_{J\\uparrow}c_{I\\uparrow} +
                        t_{I\\downarrow J\\downarrow}^{A\\downarrow B\\downarrow}
                        c_{A\\downarrow}^{\\dagger} c_{B\\downarrow}^{\\dagger}
                        c_{J\\downarrow}c_{I\\downarrow}
                    \\right)\\right]
        \\end{align}

    Ref:
        Abhinav Anand et al.,
        A Quantum Computing View on Unitary Coupled Cluster Theory,
        `<https://arxiv.org/abs/2109.15176>`_
    """
    sort_key = lambda x: (x % 2, x)  # noqa: E731
    occs, virs = double_excitation[:2], double_excitation[2:]
    sorted_occs = sorted(occs, key=sort_key)
    sorted_virs = sorted(virs, key=sort_key, reverse=True)
    return cast(DoubleExcitation, tuple(sorted_occs) + tuple(sorted_virs))


def add_single_excitation_circuit(
    circuit: LinearMappedParametricQuantumCircuit,
    excitation_indices: SingleExcitation,
    param_fn: ParameterOrLinearFunction,
) -> LinearMappedParametricQuantumCircuit:
    r"""Add a particle-conserving single excitation circuit to the given
    :attr:`circuit` implemented as a Givens rotation :math:`G(\theta)`

    .. math::
        \begin{align}
            G(\theta)|01\rangle &= \cos(\theta /2)|01\rangle + \sin(\theta /2)|10
            \rangle \\
            G(\theta)|10\rangle &= \cos(\theta /2)|10\rangle - \sin(\theta /2)|01
            \rangle \\
        \end{align}

    applied to the :attr:`excitation_indices`.
    """
    circuit.add_CNOT_gate(*excitation_indices)
    add_controlled_RY_gate(
        circuit, excitation_indices[1], excitation_indices[0], param_fn
    )
    circuit.add_CNOT_gate(*excitation_indices)
    return circuit


def add_double_excitation_circuit(
    circuit: LinearMappedParametricQuantumCircuit,
    excitation_indices: DoubleExcitation,
    param_fn: ParameterOrLinearFunction,
) -> LinearMappedParametricQuantumCircuit:
    r"""Add a particle-conserving double excitation circuit to the given
    :attr:`circuit` implemented as a extended Givens rotation :math:`G^2(\theta)` which
    acts on the space of 4 qubits and performs the :math:`U(2)` rotation on the
    subspace spanned by two states, e.g. :math:`|0011\rangle` and :math:`|1100\rangle`

    .. math::
        \begin{align}
            G^2(\theta)|0011\rangle &= \cos(\theta /2)|0011\rangle + \sin(\theta /2)
            |1100\rangle \\
            G^2(\theta)|1100\rangle &= \cos(\theta /2)|1100\rangle - \sin(\theta /2)
            |0011\rangle \\
        \end{align}

    applied to the :attr:`excitation_indices`.
    """
    if isinstance(param_fn, Parameter):
        p_fn = {param_fn: 0.125}
        inv_sign_p_fn = {param_fn: -0.125}
    else:
        p_fn = {param: 0.125 * val for param, val in param_fn.items()}
        inv_sign_p_fn = {param: -0.125 * val for param, val in param_fn.items()}

    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[3])
    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[2])
    circuit.add_H_gate(excitation_indices[3])
    circuit.add_H_gate(excitation_indices[0])
    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[3])
    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[1])

    circuit.add_ParametricRY_gate(excitation_indices[1], p_fn)
    circuit.add_ParametricRY_gate(excitation_indices[0], inv_sign_p_fn)

    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[3])
    circuit.add_H_gate(excitation_indices[3])
    circuit.add_CNOT_gate(excitation_indices[3], excitation_indices[1])

    circuit.add_ParametricRY_gate(excitation_indices[1], p_fn)
    circuit.add_ParametricRY_gate(excitation_indices[0], inv_sign_p_fn)

    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[1])
    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[0])

    circuit.add_ParametricRY_gate(excitation_indices[1], inv_sign_p_fn)
    circuit.add_ParametricRY_gate(excitation_indices[0], p_fn)

    circuit.add_CNOT_gate(excitation_indices[3], excitation_indices[1])
    circuit.add_H_gate(excitation_indices[3])
    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[3])

    circuit.add_ParametricRY_gate(excitation_indices[1], inv_sign_p_fn)
    circuit.add_ParametricRY_gate(excitation_indices[0], p_fn)

    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[1])
    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[0])
    circuit.add_H_gate(excitation_indices[0])
    circuit.add_H_gate(excitation_indices[3])
    circuit.add_CNOT_gate(excitation_indices[0], excitation_indices[2])
    circuit.add_CNOT_gate(excitation_indices[2], excitation_indices[3])

    return circuit
