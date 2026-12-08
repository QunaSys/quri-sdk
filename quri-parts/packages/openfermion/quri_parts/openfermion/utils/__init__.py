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
UCC utilities (:mod:`quri_parts.openfermion.utils`)
===================================================

Utility functions for building UCC-style circuits with OpenFermion.

Contents:

- :func:`add_exp_excitation_gates_trotter_decomposition`: add Pauli rotation gates for
  the Trotterized exponentials of excitations to a circuit
- :func:`create_anti_hermitian_sd_excitation_operator`: create the anti-Hermitian
  operator for a single or double excitation
"""

from .add_exp_excitation_gates_trotter_decomposition import (
    add_exp_excitation_gates_trotter_decomposition,
    create_anti_hermitian_sd_excitation_operator,
)

__all__ = [
    "add_exp_excitation_gates_trotter_decomposition",
    "create_anti_hermitian_sd_excitation_operator",
]
