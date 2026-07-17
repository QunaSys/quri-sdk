# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tensor-network estimators (:mod:`quri_parts.tensornetwork.estimator`)
========================================================================

Expectation-value estimation via tensor-network contraction: converts an
operator and a circuit-based quantum state into tensor-network form and
contracts them to obtain the expectation value, optionally compressing the
operator into a matrix product operator (MPO) first.

Key functions (for quick orientation):

- :func:`create_tensornetwork_estimator` -- build a tensor-network-backed :class:`~QuantumEstimator`
- :func:`tensor_network_estimate` -- contract an operator and state into an :class:`~Estimate`
"""

from typing import NamedTuple, Optional, Union

from quri_parts.core.estimator import Estimate, QuantumEstimator
from quri_parts.core.operator import Operator, PauliLabel
from quri_parts.core.state import CircuitQuantumState
from quri_parts.tensornetwork.operator import TensorNetworkOperator, operator_to_tensor
from quri_parts.tensornetwork.state import TensorNetworkState, convert_state


class _Estimate(NamedTuple):
    value: complex
    error: float = 0.0


def tensor_network_estimate(
    operator: TensorNetworkOperator, state: TensorNetworkState
) -> Estimate[complex]:
    contracted_node = operator.contract_with(state)

    return _Estimate(
        value=contracted_node.tensor.item(),
    )


def create_tensornetwork_estimator(
    backend: str = "numpy",
    matrix_product_operator: bool = True,
    max_bond_dimension: Optional[int] = None,
    max_truncation_err: Optional[float] = None,
) -> QuantumEstimator[CircuitQuantumState]:
    """This creates an estimator using the tensornetwork backend.

    Args:
        backend - the computational backend to use. Currently supports numpy.
        max_bond_dimension - the bond dimension of the MPO
        max_truncation_error - the maximum allowed truncation error when
            performing the SVD on the MPO
    """

    def estimate(
        operator: Union[Operator, PauliLabel], state: CircuitQuantumState
    ) -> Estimate[complex]:
        tn_operator = operator_to_tensor(
            operator,
            convert_to_mpo=matrix_product_operator,
            max_bond_dimension=max_bond_dimension,
            max_truncation_err=max_truncation_err,
            backend=backend,
        )
        tn_state = convert_state(
            state,
            backend=backend,
        )
        return tensor_network_estimate(tn_operator, tn_state)

    return estimate
