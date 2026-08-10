# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adiabatic state preparation (:mod:`quri_algo.state.adiabatic_state_preparation`)
===================================================================================

Adiabatic state-preparation protocols that evolve an initial
state toward a target ground state via a time-dependent Hamiltonian.
"""


from .adiabatic_state_preparation import (
    AdiabaticTimeEvolutionStateFactory,
    get_linear_hamiltonian_mapping,
)

__all__ = ["AdiabaticTimeEvolutionStateFactory", "get_linear_hamiltonian_mapping"]
