# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Operator conversion (:mod:`quri_parts.openfermion.operator`)
===============================================================

Conversions between OpenFermion operators and QURI Parts operators.

Re-exports:

- :func:`operator_from_openfermion_op` -- QubitOperator to Operator
- :func:`fermion_operator_from_openfermion_op` -- wrap FermionOperator
- :class:`FermionOperator` -- thin wrapper with hermitian_conjugated
- :func:`has_particle_number_symmetry` -- symmetry check
"""

from .conversions import operator_from_openfermion_op
from .fermion_operator import (
    FermionOperator,
    fermion_operator_from_openfermion_op,
    has_particle_number_symmetry,
)

__all__ = [
    "fermion_operator_from_openfermion_op",
    "has_particle_number_symmetry",
    "operator_from_openfermion_op",
    "FermionOperator",
]
