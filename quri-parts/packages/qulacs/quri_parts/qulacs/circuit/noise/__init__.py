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
Noisy circuit conversion (:mod:`quri_parts.qulacs.circuit.noise`)
=================================================================

Re-exports the Rust-accelerated noise-model circuit converter.

Contents:

- :func:`convert_circuit_with_noise_model`: convert a circuit and a noise model into a
  noisy Qulacs circuit
"""

from quri_parts.rust.qulacs import convert_circuit_with_noise_model

__all__ = [
    "convert_circuit_with_noise_model",
]
