# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""UCC ansatze (:mod:`quri_parts.openfermion.ansatz`)
=====================================================

UCC-family ansatze built on OpenFermion operator mappings.

Re-exports:

- :class:`KUpCCGSD` -- k-UpCCGSD ansatz
- :class:`TrotterUCCSD` -- Trotterised UCCSD ansatz
"""

from .kupccgsd import KUpCCGSD
from .uccsd import TrotterUCCSD

__all__ = ["KUpCCGSD", "TrotterUCCSD"]
