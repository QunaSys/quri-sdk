# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fourier (:mod:`quri_algo.algo.phase_estimation.spe.utils.fourier`)
=====================================================================

Fourier-coefficient samplers for statistical phase estimation.
"""


from .coefficient import SPEFourierCoefficient
from .gaussian_coefficient import GaussianSampler
from .step_func_coefficient import StepFunctionSampler

__all__ = ["StepFunctionSampler", "GaussianSampler", "SPEFourierCoefficient"]
