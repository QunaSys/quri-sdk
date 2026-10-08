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
Quantinuum circuit transpilers (:mod:`quri_parts.quantinuum.circuit.transpile`)
===============================================================================

Transpilers that convert an arbitrary QURI Parts circuit into the Quantinuum
hardware-native gate set (U1q, RZ, ZZ, RZZ), along with the individual
gate-decomposition transpilers used to build that pipeline.

Contents:

- :data:`QuantinuumSetTranspiler`: full pipeline transpiling a circuit to the Quantinuum
  native gate set
- :class:`RX2U1qTranspiler`, :class:`RY2U1qTranspiler`: decompose RX or RY gates
  into U1q gates
- :class:`H2U1qRZTranspiler`: decomposes H gates into U1q and RZ gates
- :class:`CNOT2U1qZZRZTranspiler`: decomposes CNOT gates into U1q, RZ, and ZZ gates
- :class:`CZ2RZZZTranspiler`: decomposes CZ gates into RZ and ZZ gates
- :class:`CNOTRZ2RZZTranspiler`: fuses CNOT-RZ-CNOT sequences into RZZ
- :class:`U1qNormalizeWithRZTranspiler`: normalizes U1q angles to 0, pi/2, or pi
"""

from typing import Callable

from quri_parts.circuit import gate_names
from quri_parts.circuit.transpile import (
    CircuitTranspiler,
    GateSetConversionTranspiler,
    ParallelDecomposer,
    SequentialTranspiler,
)

from .quantinuum_native_transpiler import (
    CNOT2U1qZZRZTranspiler,
    CNOTRZ2RZZTranspiler,
    CZ2RZZZTranspiler,
    H2U1qRZTranspiler,
    RX2U1qTranspiler,
    RY2U1qTranspiler,
    U1qNormalizeWithRZTranspiler,
)

#: CircuitTranspiler to transpile a QuantumCircuit into another
#: QuantumCircuit containing only U1q, RZ, ZZ, and RZZ gates.
#: Note that the converted circuit contains Quantinuum native gates.
QuantinuumSetTranspiler: Callable[[], CircuitTranspiler] = lambda: SequentialTranspiler(
    [
        CZ2RZZZTranspiler(),
        GateSetConversionTranspiler(
            [gate_names.RX, gate_names.RY, gate_names.RZ, gate_names.CNOT],
            validation=False,
        ),
        CNOTRZ2RZZTranspiler(),
        ParallelDecomposer(
            [
                RX2U1qTranspiler(),
                RY2U1qTranspiler(),
                CNOT2U1qZZRZTranspiler(),
            ]
        ),
        U1qNormalizeWithRZTranspiler(),
    ]
)


__all__ = [
    "QuantinuumSetTranspiler",
    "CNOT2U1qZZRZTranspiler",
    "CNOTRZ2RZZTranspiler",
    "CZ2RZZZTranspiler",
    "H2U1qRZTranspiler",
    "RX2U1qTranspiler",
    "RY2U1qTranspiler",
    "U1qNormalizeWithRZTranspiler",
]
