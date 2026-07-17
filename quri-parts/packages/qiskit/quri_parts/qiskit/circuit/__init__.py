# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Circuit conversion for Qiskit (:mod:`quri_parts.qiskit.circuit`)
===================================================================

Converts QURI Parts gates and circuits to Qiskit objects and back,
re-exporting the package's gate/circuit converter functions and the
Qiskit-to-QURI-Parts circuit importer.

Key classes / functions (for quick orientation):

- :data:`QiskitCircuitConverter` -- type alias for a circuit-conversion
  callable
- :func:`convert_gate` -- convert a single gate to a Qiskit
  ``qiskit.circuit.Gate``
- :func:`convert_circuit` -- convert a QURI Parts circuit to a Qiskit
  ``qiskit.circuit.QuantumCircuit``
- :func:`circuit_from_qiskit` -- convert a Qiskit
  ``qiskit.circuit.QuantumCircuit`` to a QURI Parts circuit
"""

from .circuit_converter import QiskitCircuitConverter, convert_circuit, convert_gate
from .qiskit_circuit_converter import circuit_from_qiskit

__all__ = [
    "QiskitCircuitConverter",
    "convert_gate",
    "convert_circuit",
    "circuit_from_qiskit",
]
