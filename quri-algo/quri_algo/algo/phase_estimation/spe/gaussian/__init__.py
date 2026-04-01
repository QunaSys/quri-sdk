# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gaussian SPE (:mod:`quri_algo.algo.phase_estimation.spe.gaussian`)
=====================================================================

Re-exports for Gaussian-fitting statistical phase estimation.
"""

from .fitting import GaussianFitter, GaussianFittingGSEE, GaussianFittingPhaseEstimation
from .param_choice import get_recommended_gaussian_parameter

__all__ = [
    "GaussianFitter",
    "GaussianFittingGSEE",
    "GaussianFittingPhaseEstimation",
    "get_recommended_gaussian_parameter",
]
