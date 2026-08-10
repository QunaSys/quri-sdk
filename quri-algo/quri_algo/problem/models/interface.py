# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Interface (:mod:`quri_algo.problem.models.interface`)
========================================================

Abstract base class for physical system models that expose
a Hamiltonian.

Key classes / functions (for quick orientation):

- :class:`HamiltonianMixin` -- exposes fermionic and qubit Hamiltonian accessors
"""


from abc import ABC, abstractmethod
from typing import Any

from quri_algo.problem.operators.hamiltonian import (
    FermionicHamiltonian,
    QubitHamiltonian,
)


class HamiltonianMixin(ABC):
    @abstractmethod
    def get_qubit_hamiltonian(self, *args: Any) -> QubitHamiltonian:
        ...

    @abstractmethod
    def get_fermionic_hamiltonian(self, *args: Any) -> FermionicHamiltonian:
        ...
