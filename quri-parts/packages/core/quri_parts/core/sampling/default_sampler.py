# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Default sampler (:mod:`quri_parts.core.sampling.default_sampler`)
====================================================================

The default sampler instance used when no sampler is explicitly
provided, backed by the Qulacs vector simulator.

Key items (for quick orientation):

- :data:`DEFAULT_SAMPLER` -- default Qulacs-based sampler instance
"""


from quri_parts.qulacs.sampler import create_qulacs_general_vector_sampler

DEFAULT_SAMPLER = create_qulacs_general_vector_sampler()
