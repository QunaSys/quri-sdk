# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OpenQASM backend (:mod:`quri_parts.openqasm`)
================================================

Package root for the OpenQASM 3 circuit-conversion backend; re-exports the
circuit-to-string conversion entry point.

Key functions (for quick orientation):

- :func:`convert_to_qasm_str` -- convert a circuit to an OpenQASM 3 program string
"""

from .circuit import convert_to_qasm_str

__all__ = [
    "convert_to_qasm_str",
]
