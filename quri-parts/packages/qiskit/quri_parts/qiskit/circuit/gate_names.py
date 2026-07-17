# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qiskit-specific gate names (:mod:`quri_parts.qiskit.circuit.gate_names`)
===========================================================================

Defines gate-name types and a constant for the ECR (echoed cross-resonance)
gate, a two-qubit gate native to IBM Qiskit hardware that has no equivalent
in QURI Parts' core gate-name set: :data:`QiskitGateNameType` and
:data:`QiskitTwoQubitGateNameType` are type aliases, and :data:`ECR` is the
literal gate-name value.
"""

from typing import Literal

from typing_extensions import TypeAlias

QiskitGateNameType: TypeAlias = Literal["ECR"]

QiskitTwoQubitGateNameType: TypeAlias = Literal["ECR"]

ECR: Literal["ECR"] = "ECR"
