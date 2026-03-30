# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convergence tolerances (:mod:`quri_parts.algo.optimizer.tolerance`)
=======================================================================

Factory functions that return convergence-check callables used by
the optimizers to decide when to stop iterating.

Key functions (for quick orientation):

- :func:`ftol` -- cost-function tolerance (relative change)
- :func:`gtol` -- gradient tolerance (infinity norm)
"""

from typing import TYPE_CHECKING, Callable, cast

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt  # noqa: F401


def ftol(ftol: float) -> Callable[[float, float], bool]:
    """Returns a function evaluating cost function tolerance.

    The return value is True when the cost function difference is less than ``ftol``;
    specifically ``|cost_prev - cost| <= 0.5 * ftol * (|cost_prev| + |cost|) + 1e-20``.
    """

    def fn(cost: float, cost_prev: float) -> bool:
        return (
            2.0 * abs(cost - cost_prev) <= ftol * (abs(cost) + abs(cost_prev)) + 1e-20
        )

    return fn


def gtol(gtol: float) -> Callable[["npt.NDArray[np.float64]"], bool]:
    """Returns a function evaluating gradient function tolerance.

    The return value is True when ``amax(abs(grad)) <= gtol``.
    """

    def fn(grad: "npt.NDArray[np.float64]") -> bool:
        return cast(float, np.amax(np.abs(grad))) <= gtol

    return fn
