# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Time evolution (:mod:`quri_algo.core.estimator.time_evolution`)
==================================================================

Time-evolution expectation-value estimators computing
<exp(-iHt)> via exact, Trotter, and Hadamard-test methods.
"""


from .exact_spectrum import ExactTimeEvolutionExpectationValueEstimator
from .exact_unitary import ExactUnitaryTimeEvolutionHadamardTest
from .interface import (
    TimeEvolutionExpectationValueEstimator,
    TimeEvolutionHadamardTest,
    TimeEvolutionPowerEstimator,
)
from .trotter import TrotterTimeEvolutionHadamardTest

__all__ = [
    "ExactTimeEvolutionExpectationValueEstimator",
    "ExactUnitaryTimeEvolutionHadamardTest",
    "TimeEvolutionExpectationValueEstimator",
    "TimeEvolutionHadamardTest",
    "TimeEvolutionPowerEstimator",
    "TrotterTimeEvolutionHadamardTest",
]
