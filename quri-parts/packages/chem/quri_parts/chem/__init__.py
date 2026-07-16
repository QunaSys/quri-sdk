# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""QURI Parts Chemistry (:mod:`quri_parts.chem`)
================================================

Top-level package for quantum chemistry support in QURI Parts.

Re-exports the :func:`cas` convenience constructor for active spaces.
"""

from .mol import cas

__all__ = [
    "cas",
]
