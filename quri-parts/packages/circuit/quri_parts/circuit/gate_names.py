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
Gate name constants and type guards (:mod:`quri_parts.circuit.gate_names`)
==========================================================================

Canonical string-literal gate names, grouped type aliases, and
:func:`~typing.TypeGuard` predicates used throughout the circuit layer
for gate identification and dispatch.

Contents:

- :data:`GATE_NAMES`: set of all gate name strings
- :func:`is_gate_name`: type-guard for any valid gate name
- :data:`SINGLE_QUBIT_GATE_NAMES`: set of 1-qubit gate name strings
- :func:`is_single_qubit_gate_name`: type-guard for 1-qubit gate names
- :data:`TWO_QUBIT_GATE_NAMES`: set of 2-qubit gate name strings
- :func:`is_two_qubit_gate_name`: type-guard for 2-qubit gate names
- :data:`THREE_QUBIT_GATE_NAMES`: set of 3-qubit gate name strings
- :func:`is_three_qubit_gate_name`: type-guard for 3-qubit gate names
- :data:`MULTI_QUBIT_GATE_NAMES`: set of multi-qubit gate name strings
- :func:`is_multi_qubit_gate_name`: type-guard for multi-qubit gate names
- :data:`PERMUTATION_GATE_NAMES`: set of permutation gate name strings
- :func:`is_permutation_gate_name`: type-guard for permutation gate names
- :data:`MC_GATE_NAMES`: set of multi-controlled gate name strings
- :func:`is_mc_gate_name`: type-guard for multi-controlled gate names
- :func:`is_non_parametric_gate_name`: type-guard for non-parametric gate names
- :data:`UNITARY_MATRIX_GATE_NAMES`: set of unitary matrix gate name strings
- :func:`is_unitary_matrix_gate_name`: type-guard for unitary matrix gate names
- :data:`PARAMETRIC_GATE_NAMES`: set of parametric gate name strings
- :func:`is_parametric_gate_name`: type-guard for parametric gate names
- :data:`MEASUREMENT_GATE_NAMES`: set of measurement gate name strings
- :data:`PAULI_NAMES`: set of Pauli gate name strings
- :func:`is_pauli_name`: type-guard for Pauli gate names
- :data:`CLIFFORD_GATE_NAMES`: set of Clifford gate name strings

The module also defines one string constant per gate name (for example
:data:`X` and :data:`CNOT`) and a ``*Type`` literal alias for each group.
"""

from typing import Literal, Union

from typing_extensions import TypeAlias, TypeGuard

SingleQubitGateNameType: TypeAlias = Literal[
    "Identity",
    "X",
    "Y",
    "Z",
    "H",
    "S",
    "Sdag",
    "SqrtX",
    "SqrtXdag",
    "SqrtY",
    "SqrtYdag",
    "T",
    "Tdag",
    "RX",
    "RY",
    "RZ",
    "U1",
    "U2",
    "U3",
]

MCGateNameType: TypeAlias = Literal[
    "MCX",
    "MCY",
    "MCZ",
    "MCH",
    "MCRX",
    "MCRY",
    "MCRZ",
    "MCU1",
    "MCS",
    "MCSdag",
    "MCT",
    "MCTdag",
    "MCSqrtX",
    "MCSqrtXdag",
    "MCSqrtY",
    "MCSqrtYdag",
]

MCX: Literal["MCX"] = "MCX"
MCY: Literal["MCY"] = "MCY"
MCZ: Literal["MCZ"] = "MCZ"
MCH: Literal["MCH"] = "MCH"
MCRX: Literal["MCRX"] = "MCRX"
MCRY: Literal["MCRY"] = "MCRY"
MCRZ: Literal["MCRZ"] = "MCRZ"
MCS: Literal["MCS"] = "MCS"
MCSdag: Literal["MCSdag"] = "MCSdag"
MCT: Literal["MCT"] = "MCT"
MCTdag: Literal["MCTdag"] = "MCTdag"
MCSqrtX: Literal["MCSqrtX"] = "MCSqrtX"
MCSqrtXdag: Literal["MCSqrtXdag"] = "MCSqrtXdag"
MCSqrtY: Literal["MCSqrtY"] = "MCSqrtY"
MCSqrtYdag: Literal["MCSqrtYdag"] = "MCSqrtYdag"
MCU1: Literal["MCU1"] = "MCU1"

Identity: Literal["Identity"] = "Identity"
X: Literal["X"] = "X"
Y: Literal["Y"] = "Y"
Z: Literal["Z"] = "Z"
H: Literal["H"] = "H"
S: Literal["S"] = "S"
Sdag: Literal["Sdag"] = "Sdag"
SqrtX: Literal["SqrtX"] = "SqrtX"
SqrtXdag: Literal["SqrtXdag"] = "SqrtXdag"
SqrtY: Literal["SqrtY"] = "SqrtY"
SqrtYdag: Literal["SqrtYdag"] = "SqrtYdag"
T: Literal["T"] = "T"
Tdag: Literal["Tdag"] = "Tdag"
RX: Literal["RX"] = "RX"
RY: Literal["RY"] = "RY"
RZ: Literal["RZ"] = "RZ"
U1: Literal["U1"] = "U1"
U2: Literal["U2"] = "U2"
U3: Literal["U3"] = "U3"

#: Multi-controlled gate names.
MC_GATE_NAMES: set[MCGateNameType] = {
    MCX,
    MCY,
    MCZ,
    MCH,
    MCS,
    MCSdag,
    MCT,
    MCTdag,
    MCSqrtX,
    MCSqrtXdag,
    MCSqrtY,
    MCSqrtYdag,
    MCRX,
    MCRY,
    MCRZ,
    MCU1,
}


def is_mc_gate_name(gate_name: str) -> TypeGuard[MCGateNameType]:
    """Check whether the name identifies a multi-controlled gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`MC_GATE_NAMES`.
    """
    return gate_name in MC_GATE_NAMES


#: Single-qubit gate names.
SINGLE_QUBIT_GATE_NAMES: set[SingleQubitGateNameType] = {
    Identity,
    X,
    Y,
    Z,
    H,
    S,
    Sdag,
    SqrtX,
    SqrtXdag,
    SqrtY,
    SqrtYdag,
    T,
    Tdag,
    RX,
    RY,
    RZ,
    U1,
    U2,
    U3,
}


def is_single_qubit_gate_name(gate_name: str) -> TypeGuard[SingleQubitGateNameType]:
    """Check whether the name identifies a single-qubit gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`SINGLE_QUBIT_GATE_NAMES`.
    """
    return gate_name in SINGLE_QUBIT_GATE_NAMES


TwoQubitGateNameType: TypeAlias = Literal[
    "CNOT",
    "CZ",
    "SWAP",
]

CNOT: Literal["CNOT"] = "CNOT"
CZ: Literal["CZ"] = "CZ"
SWAP: Literal["SWAP"] = "SWAP"

#: Two-qubit gate names.
TWO_QUBIT_GATE_NAMES: set[TwoQubitGateNameType] = {CNOT, CZ, SWAP}


def is_two_qubit_gate_name(gate_name: str) -> TypeGuard[TwoQubitGateNameType]:
    """Check whether the name identifies a two-qubit gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`TWO_QUBIT_GATE_NAMES`.
    """
    return gate_name in TWO_QUBIT_GATE_NAMES


ThreeQubitGateNameType: TypeAlias = Literal["TOFFOLI"]

TOFFOLI: Literal["TOFFOLI"] = "TOFFOLI"

#: Three-qubit gate names.
THREE_QUBIT_GATE_NAMES: set[ThreeQubitGateNameType] = {TOFFOLI}


def is_three_qubit_gate_name(gate_name: str) -> TypeGuard[ThreeQubitGateNameType]:
    """Check whether the name identifies a three-qubit gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`THREE_QUBIT_GATE_NAMES`.
    """
    return gate_name in THREE_QUBIT_GATE_NAMES


MultiQubitGateNameType: TypeAlias = Literal[
    "Pauli",
    "PauliRotation",
]

Pauli: Literal["Pauli"] = "Pauli"
PauliRotation: Literal["PauliRotation"] = "PauliRotation"

#: Multi-qubit gate names.
MULTI_QUBIT_GATE_NAMES: set[MultiQubitGateNameType] = {
    Pauli,
    PauliRotation,
}


def is_multi_qubit_gate_name(gate_name: str) -> TypeGuard[MultiQubitGateNameType]:
    """Check whether the name identifies a Pauli product or rotation.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`MULTI_QUBIT_GATE_NAMES`.
    """
    return gate_name in MULTI_QUBIT_GATE_NAMES


PermutationGateNameType: TypeAlias = Literal["Permutation"]

Permutation: Literal["Permutation"] = "Permutation"

#: Permutation gate names.
PERMUTATION_GATE_NAMES: set[PermutationGateNameType] = {Permutation}


def is_permutation_gate_name(gate_name: str) -> TypeGuard[PermutationGateNameType]:
    """Check whether the name identifies a permutation gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`PERMUTATION_GATE_NAMES`.
    """
    return gate_name in PERMUTATION_GATE_NAMES


#: Valid non-parametric gate names.
NonParametricGateNameType: TypeAlias = Union[
    SingleQubitGateNameType,
    TwoQubitGateNameType,
    ThreeQubitGateNameType,
    MultiQubitGateNameType,
    PermutationGateNameType,
]


def is_non_parametric_gate_name(gate_name: str) -> TypeGuard[NonParametricGateNameType]:
    """Check whether the name identifies a non-parametric gate.

    This excludes names in :data:`UNITARY_MATRIX_GATE_NAMES`,
    :data:`MEASUREMENT_GATE_NAMES`, and :data:`MC_GATE_NAMES`.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name belongs to :data:`NonParametricGateNameType`.
    """
    return gate_name in (
        SINGLE_QUBIT_GATE_NAMES
        | TWO_QUBIT_GATE_NAMES
        | THREE_QUBIT_GATE_NAMES
        | MULTI_QUBIT_GATE_NAMES
        | PERMUTATION_GATE_NAMES
    )


UnitaryMatrixGateNameType: TypeAlias = Literal["UnitaryMatrix"]

UnitaryMatrix: Literal["UnitaryMatrix"] = "UnitaryMatrix"

#: Unitary matrix gate names.
UNITARY_MATRIX_GATE_NAMES: set[UnitaryMatrixGateNameType] = {
    UnitaryMatrix,
}


def is_unitary_matrix_gate_name(gate_name: str) -> TypeGuard[UnitaryMatrixGateNameType]:
    """Check whether the name identifies a unitary matrix gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`UNITARY_MATRIX_GATE_NAMES`.
    """
    return gate_name in UNITARY_MATRIX_GATE_NAMES


ParametricGateNameType: TypeAlias = Literal[
    "ParametricRX",
    "ParametricRY",
    "ParametricRZ",
    "ParametricPauliRotation",
]

ParametricRX: Literal["ParametricRX"] = "ParametricRX"
ParametricRY: Literal["ParametricRY"] = "ParametricRY"
ParametricRZ: Literal["ParametricRZ"] = "ParametricRZ"
ParametricPauliRotation: Literal["ParametricPauliRotation"] = "ParametricPauliRotation"

#: Parametric gate names.
PARAMETRIC_GATE_NAMES: set[ParametricGateNameType] = {
    ParametricRX,
    ParametricRY,
    ParametricRZ,
    ParametricPauliRotation,
}


def is_parametric_gate_name(gate_name: str) -> TypeGuard[ParametricGateNameType]:
    """Check whether the name identifies a parametric gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`PARAMETRIC_GATE_NAMES`.
    """
    return gate_name in PARAMETRIC_GATE_NAMES


MeasurementGateNameType: TypeAlias = Literal["Measurement"]
Measurement: Literal["Measurement"] = "Measurement"

#: Measurement gate names.
MEASUREMENT_GATE_NAMES: set[MeasurementGateNameType] = {Measurement}


#: Valid Pauli gate names.
PauliNameType: TypeAlias = Literal["X", "Y", "Z", "Pauli"]

#: Pauli gate names.
PAULI_NAMES: set[PauliNameType] = {
    X,
    Y,
    Z,
    Pauli,
}


def is_pauli_name(gate_name: str) -> TypeGuard[PauliNameType]:
    """Check whether the name identifies a Pauli gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`PAULI_NAMES`.
    """
    return gate_name in PAULI_NAMES


CliffordGateNameType: TypeAlias = Literal[
    "Identity",
    "X",
    "Y",
    "Z",
    "H",
    "S",
    "Sdag",
    "SqrtX",
    "SqrtXdag",
    "SqrtY",
    "SqrtYdag",
    "CNOT",
    "CZ",
    "SWAP",
    "Pauli",
]

#: Clifford gate names.
CLIFFORD_GATE_NAMES: set[CliffordGateNameType] = {
    Identity,
    X,
    Y,
    Z,
    H,
    S,
    Sdag,
    SqrtX,
    SqrtXdag,
    SqrtY,
    SqrtYdag,
    CNOT,
    CZ,
    SWAP,
    Pauli,
}

#: Valid gate names
GateNameType: TypeAlias = Literal[
    SingleQubitGateNameType,
    TwoQubitGateNameType,
    ThreeQubitGateNameType,
    MultiQubitGateNameType,
    UnitaryMatrixGateNameType,
    ParametricGateNameType,
    MeasurementGateNameType,
    MCGateNameType,
    PermutationGateNameType,
]

#: All valid gate names.
GATE_NAMES: set[GateNameType] = (
    SINGLE_QUBIT_GATE_NAMES
    | TWO_QUBIT_GATE_NAMES
    | THREE_QUBIT_GATE_NAMES
    | MULTI_QUBIT_GATE_NAMES
    | UNITARY_MATRIX_GATE_NAMES
    | PARAMETRIC_GATE_NAMES
    | MEASUREMENT_GATE_NAMES
    | MC_GATE_NAMES
    | PERMUTATION_GATE_NAMES
)


def is_gate_name(gate_name: str) -> TypeGuard[GateNameType]:
    """Check whether the name identifies a known QURI Parts gate.

    Args:
        gate_name: Name to check.

    Returns:
        ``True`` if the name is in :data:`GATE_NAMES`.
    """
    return gate_name in GATE_NAMES
