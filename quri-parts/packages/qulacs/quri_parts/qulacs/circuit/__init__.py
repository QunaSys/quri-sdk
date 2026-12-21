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
Circuit conversion for Qulacs (:mod:`quri_parts.qulacs.circuit`)
================================================================

Converts QURI Parts gates and circuits to Qulacs objects and vice versa.

Contents:

- :func:`convert_gate`: convert a single gate to a Qulacs gate
- :func:`convert_circuit`: convert a non-parametric circuit to Qulacs
- :func:`convert_parametric_circuit`: convert a parametric circuit to Qulacs
- :func:`compile_circuit`: pre-compile a circuit for repeated Qulacs execution
- :func:`circuit_from_qulacs`: convert a Qulacs circuit back to QURI Parts
"""

from collections.abc import Mapping, Sequence
from typing import Callable, Union, cast

import qulacs
from numpy.typing import ArrayLike
from qulacs.gate import to_matrix_gate

# from quri_parts.rust.qulacs import convert_circuit
from typing_extensions import assert_never

from quri_parts.circuit import (
    ImmutableLinearMappedParametricQuantumCircuit,
    ImmutableParametricQuantumCircuit,
    NonParametricQuantumCircuit,
    ParametricQuantumCircuitProtocol,
    QuantumGate,
    gate_names,
)
from quri_parts.circuit.gate_names import (
    MCGateNameType,
    MultiQubitGateNameType,
    SingleQubitGateNameType,
    ThreeQubitGateNameType,
    TwoQubitGateNameType,
    is_gate_name,
    is_mc_gate_name,
    is_multi_qubit_gate_name,
    is_parametric_gate_name,
    is_permutation_gate_name,
    is_single_qubit_gate_name,
    is_three_qubit_gate_name,
    is_two_qubit_gate_name,
    is_unitary_matrix_gate_name,
)

from ..utils import cast_to_list
from .compiled_circuit import compile_circuit, compile_parametric_circuit
from .qulacs_circuit_converter import circuit_from_qulacs
from .transpile import transpile_ecr_gates

_single_qubit_gate_qulacs: Mapping[
    SingleQubitGateNameType, Callable[[int], qulacs.QuantumGateBase]
] = {
    gate_names.Identity: qulacs.gate.Identity,
    gate_names.X: qulacs.gate.X,
    gate_names.Y: qulacs.gate.Y,
    gate_names.Z: qulacs.gate.Z,
    gate_names.H: qulacs.gate.H,
    gate_names.S: qulacs.gate.S,
    gate_names.Sdag: qulacs.gate.Sdag,
    gate_names.SqrtX: qulacs.gate.sqrtX,
    gate_names.SqrtXdag: qulacs.gate.sqrtXdag,
    gate_names.SqrtY: qulacs.gate.sqrtY,
    gate_names.SqrtYdag: qulacs.gate.sqrtYdag,
    gate_names.T: qulacs.gate.T,
    gate_names.Tdag: qulacs.gate.Tdag,
}


def _u1_gate_qulacs(gate: QuantumGate) -> qulacs.QuantumGateBase:
    return cast(
        qulacs.QuantumGateBase,
        qulacs.gate.U1(*gate.target_indices, *gate.params),
    )


def _u2_gate_qulacs(gate: QuantumGate) -> qulacs.QuantumGateBase:
    return cast(
        qulacs.QuantumGateBase,
        qulacs.gate.U2(*gate.target_indices, *gate.params),
    )


def _u3_gate_qulacs(gate: QuantumGate) -> qulacs.QuantumGateBase:
    return cast(
        qulacs.QuantumGateBase,
        qulacs.gate.U3(*gate.target_indices, *gate.params),
    )


_single_qubit_reverse_rotation_gate_qulacs: Mapping[
    SingleQubitGateNameType, Callable[[int, float], qulacs.QuantumGateBase]
] = {
    gate_names.RX: qulacs.gate.RX,
    gate_names.RY: qulacs.gate.RY,
    gate_names.RZ: qulacs.gate.RZ,
}

_two_qubit_gate_qulacs: Mapping[
    TwoQubitGateNameType, Callable[[int, int], qulacs.QuantumGateBase]
] = {
    gate_names.CNOT: qulacs.gate.CNOT,
    gate_names.CZ: qulacs.gate.CZ,
    gate_names.SWAP: qulacs.gate.SWAP,
}

_three_qubit_gate_qulacs: Mapping[
    ThreeQubitGateNameType, Callable[[int, int, int], qulacs.QuantumGateBase]
] = {
    gate_names.TOFFOLI: qulacs.gate.TOFFOLI,
}

_multi_pauli_gate_qulacs: Mapping[
    MultiQubitGateNameType,
    Callable[[list[int], list[int]], qulacs.QuantumGateBase],
] = {
    gate_names.Pauli: qulacs.gate.Pauli,
}

_multi_pauli_rotation_gate_qulacs: Mapping[
    MultiQubitGateNameType,
    Callable[[list[int], list[int], float], qulacs.QuantumGateBase],
] = {
    gate_names.PauliRotation: qulacs.gate.PauliRotation,
}

_parametric_gate_qulacs = {
    gate_names.ParametricRX: qulacs.gate.ParametricRX,
    gate_names.ParametricRY: qulacs.gate.ParametricRY,
    gate_names.ParametricRZ: qulacs.gate.ParametricRZ,
    gate_names.ParametricPauliRotation: qulacs.gate.ParametricPauliRotation,
}

_mc_single_qubit_gate_qulacs: Mapping[
    MCGateNameType, Callable[[int], qulacs.QuantumGateBase]
] = {
    gate_names.MCX: qulacs.gate.X,
    gate_names.MCY: qulacs.gate.Y,
    gate_names.MCZ: qulacs.gate.Z,
    gate_names.MCH: qulacs.gate.H,
    gate_names.MCS: qulacs.gate.S,
    gate_names.MCSdag: qulacs.gate.Sdag,
    gate_names.MCT: qulacs.gate.T,
    gate_names.MCTdag: qulacs.gate.Tdag,
    gate_names.MCSqrtX: qulacs.gate.sqrtX,
    gate_names.MCSqrtXdag: qulacs.gate.sqrtXdag,
    gate_names.MCSqrtY: qulacs.gate.sqrtY,
    gate_names.MCSqrtYdag: qulacs.gate.sqrtYdag,
}

_mc_single_qubit_reverse_rotation_gate_qulacs: Mapping[
    MCGateNameType, Callable[[int, float], qulacs.QuantumGateBase]
] = {
    gate_names.MCRX: qulacs.gate.RX,
    gate_names.MCRY: qulacs.gate.RY,
    gate_names.MCRZ: qulacs.gate.RZ,
}


def _dense_matrix_gate_qulacs(
    t: Union[int, Sequence[int]], unitary_matrix: ArrayLike
) -> qulacs.QuantumGateBase:
    # We need to disable type check due to an error in qulacs type annotation
    # https://github.com/qulacs/qulacs/issues/537
    return cast(
        qulacs.QuantumGateBase,
        qulacs.gate.DenseMatrix(t, unitary_matrix),  # type: ignore
    )


def _permutation_gate_qulacs(gate: QuantumGate) -> qulacs.QuantumGateBase:
    # Qulacs sparse gates take no controls, so the controls are part of the matrix:
    # 2**(k + c) columns. This suits small gates only.
    import numpy as np
    from scipy.sparse import csc_matrix

    table = gate.permutation
    assert table is not None
    k = len(gate.target_indices)
    c = len(gate.control_indices)
    dim = 1 << (k + c)
    cols = np.arange(dim, dtype=np.int64)
    rows = cols.copy()
    data = np.ones(dim, dtype=np.complex128)
    cv = sum(v << j for j, v in enumerate(gate.control_values))
    active = cols[(cols >> k) == cv]
    out = (cv << k) | table.table[active & ((1 << k) - 1)].astype(np.int64)
    rows[active] = out
    if table.diagonal is not None:
        data[active] = table.diagonal[out & ((1 << k) - 1)]
    matrix = csc_matrix((data, (rows, cols)), shape=(dim, dim))
    indices = [*gate.target_indices, *gate.control_indices]
    return qulacs.gate.SparseMatrix(indices, matrix)  # type: ignore


def convert_gate(
    gate: QuantumGate,
) -> qulacs.QuantumGateBase:
    if not is_gate_name(gate.name):
        raise ValueError(f"Unknown gate name: {gate.name}")

    if is_mc_gate_name(gate.name):
        if gate.name in _mc_single_qubit_gate_qulacs:
            base_gate = _mc_single_qubit_gate_qulacs[gate.name](gate.target_indices[0])
            base_gate = to_matrix_gate(base_gate)
            for ctrl in gate.control_indices:
                assert isinstance(ctrl, int), f"ctrl should be int. actual={ctrl}"
                base_gate.add_control_qubit(ctrl, 1)
            return cast(qulacs.QuantumGateBase, base_gate)
        elif gate.name in _mc_single_qubit_reverse_rotation_gate_qulacs:
            base_gate = _mc_single_qubit_reverse_rotation_gate_qulacs[gate.name](
                gate.target_indices[0], -gate.params[0]
            )
            base_gate = to_matrix_gate(base_gate)
            for ctrl in gate.control_indices:
                assert isinstance(ctrl, int), f"ctrl should be int. actual={ctrl}"
                base_gate.add_control_qubit(ctrl, 1)
            return cast(qulacs.QuantumGateBase, base_gate)
        elif gate.name == gate_names.MCU1:
            base_gate = qulacs.gate.U1(*gate.target_indices, *gate.params)
            base_gate = to_matrix_gate(base_gate)
            for ctrl in gate.control_indices:
                assert isinstance(ctrl, int), f"ctrl should be int. actual={ctrl}"
                base_gate.add_control_qubit(ctrl, 1)
            return cast(qulacs.QuantumGateBase, base_gate)
        else:
            raise ValueError(f"Unimplemented gate: {gate.name}")
    elif is_single_qubit_gate_name(gate.name):
        if gate.name in _single_qubit_gate_qulacs:
            return _single_qubit_gate_qulacs[gate.name](
                *gate.target_indices, *gate.params
            )
        elif gate.name == gate_names.U1:
            return _u1_gate_qulacs(gate)
        elif gate.name == gate_names.U2:
            return _u2_gate_qulacs(gate)
        elif gate.name == gate_names.U3:
            return _u3_gate_qulacs(gate)
        elif gate.name in _single_qubit_reverse_rotation_gate_qulacs:
            neg_params = (-p for p in gate.params)
            return _single_qubit_reverse_rotation_gate_qulacs[gate.name](
                *gate.target_indices, *neg_params
            )
        else:
            assert False, "Unreachable"
    elif is_two_qubit_gate_name(gate.name):
        return _two_qubit_gate_qulacs[gate.name](
            *gate.control_indices, *gate.target_indices
        )
    elif is_three_qubit_gate_name(gate.name):
        return _three_qubit_gate_qulacs[gate.name](
            *gate.control_indices, *gate.target_indices
        )
    elif is_multi_qubit_gate_name(gate.name):
        # These cast are workaround for too strict type annotation of Qulacs
        target_indices = cast_to_list(gate.target_indices)
        pauli_ids = cast_to_list(gate.pauli_ids)
        if gate.name in _multi_pauli_gate_qulacs:
            return _multi_pauli_gate_qulacs[gate.name](target_indices, pauli_ids)
        elif gate.name in _multi_pauli_rotation_gate_qulacs:
            neg_params = (-p for p in gate.params)
            return _multi_pauli_rotation_gate_qulacs[gate.name](
                target_indices, pauli_ids, *neg_params
            )
        else:
            assert False, "Unreachable"
    elif is_unitary_matrix_gate_name(gate.name):
        return _dense_matrix_gate_qulacs(gate.target_indices, gate.unitary_matrix)
    elif is_permutation_gate_name(gate.name):
        return _permutation_gate_qulacs(gate)
    elif is_parametric_gate_name(gate.name):
        raise ValueError("Parametric gates are not supported")
    else:
        # It seems that currently assert_never does not work here
        # assert_never(gate.name)
        assert False, "Unreachable"


def convert_circuit(circuit: NonParametricQuantumCircuit) -> qulacs.QuantumCircuit:
    circuit = transpile_ecr_gates(circuit)
    qulacs_circuit = qulacs.QuantumCircuit(circuit.qubit_count)
    for gate in circuit.gates:
        qulacs_circuit.add_gate(convert_gate(gate))
    return qulacs_circuit


def convert_parametric_circuit(
    circuit: ParametricQuantumCircuitProtocol,
) -> tuple[
    qulacs.ParametricQuantumCircuit, Callable[[Sequence[float]], Sequence[float]]
]:
    param_circuit: ImmutableParametricQuantumCircuit
    param_mapper: Callable[[Sequence[float]], Sequence[float]]
    if isinstance(circuit, ImmutableLinearMappedParametricQuantumCircuit):
        param_mapping = circuit.param_mapping
        param_circuit = circuit.primitive_circuit()
        orig_param_mapper = param_mapping.seq_mapper

        def param_mapper(s: Sequence[float]) -> Sequence[float]:
            return tuple(-p for p in orig_param_mapper(s))

    elif isinstance(circuit, ImmutableParametricQuantumCircuit):
        param_circuit = circuit

        def param_mapper(s: Sequence[float]) -> Sequence[float]:
            return tuple(-p for p in s)

    else:
        raise ValueError(f"Unsupported parametric circuit type: {type(circuit)}")

    qulacs_circuit = qulacs.ParametricQuantumCircuit(circuit.qubit_count)
    for gate, _ in param_circuit._gates:
        if is_parametric_gate_name(gate.name):
            if gate.name == gate_names.ParametricRX:
                qulacs_circuit.add_parametric_RX_gate(gate.target_indices[0], 0)
            elif gate.name == gate_names.ParametricRY:
                qulacs_circuit.add_parametric_RY_gate(gate.target_indices[0], 0)
            elif gate.name == gate_names.ParametricRZ:
                qulacs_circuit.add_parametric_RZ_gate(gate.target_indices[0], 0)
            elif gate.name == gate_names.ParametricPauliRotation:
                # These cast are workaround for too strict type annotation of Qulacs
                target_indices = cast_to_list(gate.target_indices)
                pauli_ids = cast_to_list(gate.pauli_ids)
                qulacs_circuit.add_parametric_multi_Pauli_rotation_gate(
                    target_indices, pauli_ids, 0
                )
            else:
                assert_never(gate.name)
        else:
            assert isinstance(
                gate, QuantumGate
            ), f"gate should be a QuantumGate. actual={gate}"
            qulacs_circuit.add_gate(convert_gate(gate))

    return qulacs_circuit, param_mapper


__all__ = [
    "convert_gate",
    "convert_circuit",
    "convert_parametric_circuit",
    "compile_circuit",
    "compile_parametric_circuit",
    "circuit_from_qulacs",
]
