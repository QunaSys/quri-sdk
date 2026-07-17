# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""IonQ native gate factories (:mod:`quri_parts.ionq.circuit`)
==============================================================

Re-exports the IonQ native single- and two-qubit gate factories used to
build circuits directly in IonQ's native gate set.

Key functions (for quick orientation):

- :func:`GPi` -- factory for the single-qubit native GPi(phi) gate
- :func:`GPi2` -- factory for the single-qubit native GPi2(phi) gate
- :func:`XX` -- factory for the two-qubit native XX(phi) gate
- :func:`MS` -- factory for the two-qubit native MS(phi0, phi1) gate
"""

from .gates import MS, XX, GPi, GPi2

__all__ = [
    "GPi",
    "GPi2",
    "XX",
    "MS",
]
