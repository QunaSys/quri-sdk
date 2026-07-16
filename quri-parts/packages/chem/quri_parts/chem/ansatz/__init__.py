# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chemistry ansatze (:mod:`quri_parts.chem.ansatz`)
====================================================

Chemistry-motivated parametric quantum circuit ansatze.

Key classes (for quick orientation):

- :class:`AllSinglesDoubles` -- all singles-and-doubles excitation ansatz
- :class:`GateFabric` -- gate-fabric ansatz with orbital rotations
- :class:`ParticleConservingU1` -- particle-conserving U1 ansatz
- :class:`ParticleConservingU2` -- particle-conserving U2 ansatz
"""

from .all_singles_doubles import AllSinglesDoubles
from .gate_fabric import GateFabric
from .particle_conserving_u1 import ParticleConservingU1
from .particle_conserving_u2 import ParticleConservingU2

__all__ = [
    "AllSinglesDoubles",
    "GateFabric",
    "ParticleConservingU1",
    "ParticleConservingU2",
]
