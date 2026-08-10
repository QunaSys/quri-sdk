# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Interface (:mod:`quri_algo.problem.interface`)
=================================================

Abstract problem protocol that all algorithm targets
must implement.

Key classes (for quick orientation):

- :class:`Problem` -- protocol for algorithm target problems
"""


from typing import Protocol, TypeVar


class Problem(Protocol):
    """Defines a problem."""


ProblemT = TypeVar("ProblemT", bound="Problem")
