# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cirq circuit conversion (:mod:`quri_parts.cirq.circuit`)
===========================================================

Converts between QURI Parts circuits/gates and ``cirq.Circuit``/
``cirq.Operation`` objects in both directions, and defines the transpiler
used to prepare circuits for Cirq's supported gate set.

Key classes / functions (for quick orientation):

- :data:`CirqSetTranspiler` -- factory for a transpiler decomposing Pauli \
and Pauli-rotation gates for Cirq
- :func:`convert_gate` -- convert a :class:`~quri_parts.circuit.QuantumGate` \
to a ``cirq.Operation``
- :func:`convert_circuit` -- convert a QURI Parts circuit to a ``cirq.Circuit``
- :func:`circuit_from_cirq` -- convert a ``cirq.Circuit`` to a QURI Parts \
:class:`~quri_parts.circuit.ImmutableQuantumCircuit`
"""

from .circuit_converter import CirqSetTranspiler, convert_circuit, convert_gate
from .cirq_circuit_converter import circuit_from_cirq

__all__ = [
    "convert_gate",
    "convert_circuit",
    "CirqSetTranspiler",
    "circuit_from_cirq",
]
