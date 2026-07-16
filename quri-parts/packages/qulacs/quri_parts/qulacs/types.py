"""Type aliases (:mod:`quri_parts.qulacs.types`)
================================================

Type aliases for the QURI Parts state classes supported by the
Qulacs estimators and samplers.

Key classes / functions (for quick orientation):

- :data:`QulacsStateT` -- circuit or state-vector states
- :data:`QulacsParametricStateT` -- parametric circuit or state-vector states
"""

from typing import Union

from typing_extensions import TypeAlias

from quri_parts.core.state import (
    CircuitQuantumState,
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

#: A type alias for state classes supported by Qulacs estimators.
#: Qulacs estimators support both of circuit states and state vectors.
QulacsStateT: TypeAlias = Union[CircuitQuantumState, QuantumStateVector]

#: A type alias for parametric state classes supported by Qulacs estimators.
#: Qulacs estimators support both of circuit states and state vectors.
QulacsParametricStateT: TypeAlias = Union[
    ParametricCircuitQuantumState, ParametricQuantumStateVector
]
