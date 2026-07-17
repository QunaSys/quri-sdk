# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Quantinuum native gate names (:mod:`quri_parts.quantinuum.circuit.gate_names`)
=================================================================================

String-literal names identifying the Quantinuum hardware-native gates, used
to recognize these gates by name elsewhere in the Quantinuum backend.

Key items (for quick orientation):

- :data:`U1q` -- name of the native single-qubit rotation gate
- :data:`ZZ` -- name of the native fixed-angle two-qubit ZZ gate
- :data:`RZZ` -- name of the native arbitrary-angle two-qubit ZZ gate
"""

from typing import Literal

U1q: Literal["U1q"] = "U1q"
ZZ: Literal["ZZ"] = "ZZ"
RZZ: Literal["RZZ"] = "RZZ"
