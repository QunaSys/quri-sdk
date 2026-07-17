# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""IonQ gate name constants (:mod:`quri_parts.ionq.circuit.gate_names`)
=======================================================================

Defines the string literal identifiers used to name IonQ's native gates
(GPi, GPi2, XX, MS) within QURI Parts gate objects.

Key classes / functions (for quick orientation):

- :data:`GPi` -- name of the native single-qubit GPi gate
- :data:`GPi2` -- name of the native single-qubit GPi2 gate
- :data:`XX` -- name of the native two-qubit XX gate
- :data:`MS` -- name of the native two-qubit MS gate
"""

from typing import Literal

GPi: Literal["GPi"] = "GPi"
GPi2: Literal["GPi2"] = "GPi2"

XX: Literal["XX"] = "XX"
MS: Literal["MS"] = "MS"
