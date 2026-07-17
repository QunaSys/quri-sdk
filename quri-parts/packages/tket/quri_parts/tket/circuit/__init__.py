# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tket circuit conversion (:mod:`quri_parts.tket.circuit`)
===========================================================

Re-exports the gate and circuit conversion functions between QURI Parts and
``pytket.Circuit``.

Key functions (for quick orientation):

- :func:`convert_gate` -- convert a single gate to a `pytket` `Op`
- :func:`convert_circuit` -- convert a circuit to a ``pytket.Circuit``
- :func:`circuit_from_tket` -- convert a ``pytket.Circuit`` back to a QURI
  Parts circuit
"""

from .circuit_converter import convert_circuit, convert_gate
from .tket_circuit_converter import circuit_from_tket

__all__ = ["convert_gate", "convert_circuit", "circuit_from_tket"]
