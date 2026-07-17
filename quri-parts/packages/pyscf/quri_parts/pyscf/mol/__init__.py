# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PySCF molecular integrals (:mod:`quri_parts.pyscf.mol`)
==========================================================

Re-exports the molecular-orbital data model and the AO/MO electron-integral computation
routines built on PySCF.

Key classes / functions (for quick orientation):

- :class:`PySCFMolecularOrbitals` -- molecular orbitals backed by a ``pyscf.gto.Mole`` and
  MO coefficients
- :func:`get_nuc_energy` -- nuclear repulsion energy of a molecule
- :class:`PySCFAOeIntSet` -- AO 1- and 2-electron integrals plus the nuclear constant
- :func:`get_ao_eint_set` -- compute AO electron integrals for a molecule
- :func:`get_active_space_spatial_integrals` -- active-space spatial MO integrals via
  CASCI
- :func:`get_active_space_spin_integrals` -- active-space spin MO integrals via CASCI
- :func:`get_spin_mo_integrals_from_mole` -- spin MO integrals directly from a
  ``pyscf.gto.Mole``
"""

from .model import PySCFMolecularOrbitals, get_nuc_energy
from .non_relativistic import (
    PySCFAO1eInt,
    PySCFAO2eInt,
    PySCFAOeIntSet,
    PySCFSpatialMO1eInt,
    PySCFSpatialMO2eInt,
    PySCFSpinMO1eInt,
    PySCFSpinMO2eInt,
    get_active_space_spatial_integrals,
    get_active_space_spin_integrals,
    get_ao_1eint,
    get_ao_2eint,
    get_ao_eint_set,
    get_spin_mo_integrals_from_mole,
)

__all__ = [
    "PySCFMolecularOrbitals",
    "get_nuc_energy",
    "MolecularHamiltonianProtocol",
    "MolecularHamiltonian",
    "PySCFAOeIntSet",
    "PySCFMolecularHamiltonian",
    "PySCFAO1eInt",
    "PySCFAO2eInt",
    "PySCFSpatialMO1eInt",
    "PySCFSpatialMO2eInt",
    "PySCFSpinMO1eInt",
    "PySCFSpinMO2eInt",
    "get_ao_1eint",
    "get_ao_2eint",
    "get_ao_eint_set",
    "get_active_space_spatial_integrals",
    "get_active_space_spin_integrals",
    "get_spin_mo_integrals_from_mole",
]
