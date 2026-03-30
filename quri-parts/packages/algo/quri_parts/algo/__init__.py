# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""QURI Parts algo (:mod:`quri_parts.algo`)
============================================

Top-level package for quantum algorithm building blocks.

Re-exports the most commonly used ansatz circuits and the
L-BFGS optimizer for convenience.
"""

from .ansatz import (
    HardwareEfficient,
    HardwareEfficientReal,
    SymmetryPreserving,
    SymmetryPreservingReal,
    TwoLocal,
)
from .optimizer import LBFGS

__all__ = [
    "TwoLocal",
    "HardwareEfficient",
    "HardwareEfficientReal",
    "SymmetryPreserving",
    "SymmetryPreservingReal",
    "LBFGS",
]
