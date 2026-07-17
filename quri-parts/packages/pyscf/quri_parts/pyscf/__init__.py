# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PySCF chemistry interop (:mod:`quri_parts.pyscf`)
====================================================

Package root for the PySCF chemistry backend; re-exports the entry point for computing
molecular-orbital electron integrals from a ``pyscf.gto.Mole``.

Key functions (for quick orientation):

- :func:`get_spin_mo_integrals_from_mole` -- compute spin MO electron integrals from a
  ``pyscf.gto.Mole``
"""

from .mol import get_spin_mo_integrals_from_mole

__all__ = [
    "get_spin_mo_integrals_from_mole",
]
