# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://mit-license.org/
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# NOTE: This module has a deprecated counterpart at
# quri_algo/qsub/time_evolution/trotter_time_evo.py which re-exports from here.

"""
Trotter time evolution (:mod:`quri_algo.circuit_lib.time_evolution.trotter_time_evo`)
=====================================================================================

First-order and higher-order Trotter-Suzuki decomposition of
Hamiltonian time evolution into Pauli-rotation gates.

Contents:

- :data:`TrotterTimeEvo`: sub-routine factory for Trotterized time evolution
- :data:`TrotterTimeEvoSub`: the underlying Sub definition
"""

from typing import Any, Sequence

from quri_parts.core.operator import PAULI_IDENTITY, trotter_suzuki_decomposition
from quri_parts.qsub.lib.std import PauliRotation
from quri_parts.qsub.op import Op
from quri_parts.qsub.opsub import ParamUnitarySubDef, param_opsub
from quri_parts.qsub.qubit import Qubit
from quri_parts.qsub.sub import SubBuilder

from quri_algo.problem import QubitHamiltonian

__all__ = ["TrotterTimeEvo", "TrotterTimeEvoSub"]


class _TrotterTimeEvo(ParamUnitarySubDef[QubitHamiltonian, float, int, int]):
    name = "TrotterTimeEvolution"

    def qubit_count_fn(self, h: QubitHamiltonian, *_: Any) -> int:
        return h.n_qubit

    def sub(
        self,
        builder: SubBuilder,
        h: QubitHamiltonian,
        t: float,
        n_trotter: int = 1,
        order: int = 1,
    ) -> None:
        if order == 1:
            hamiltonian_items = h.qubit_hamiltonian.items()
            pauli_coef_pairs = [
                (op, 2 * t * coeff / n_trotter) for op, coeff in hamiltonian_items
            ]
        else:
            assert order % 2 == 0, "Trotter order must be 1 or an even number."
            exp_list = trotter_suzuki_decomposition(
                h.qubit_hamiltonian, 2 * t / n_trotter, order // 2
            )
            pauli_coef_pairs = [(op, coeff) for op, coeff in exp_list]
        op_q_list: list[tuple[Op, Sequence[Qubit]]] = []
        for p, c in pauli_coef_pairs:
            if p == PAULI_IDENTITY:
                continue
            else:
                qubits, pauli_ids = p.index_and_pauli_id_list
                op_q_list.append(
                    (
                        # Operator coefficients are typed complex.
                        PauliRotation(tuple(pauli_ids), c),  # type: ignore[arg-type]
                        tuple(builder.qubits[q] for q in qubits),
                    )
                )
        for _ in range(n_trotter):
            for op, q in op_q_list:
                builder.add_op(op, q)


__trottertimeevo_result = param_opsub(_TrotterTimeEvo)
#: TrotterTimeEvo subroutine factory.
TrotterTimeEvo = __trottertimeevo_result[0]
TrotterTimeEvoSub = __trottertimeevo_result[1]

# Fix __module__ so Sphinx autodoc picks up factory objects
TrotterTimeEvo.__module__ = __name__
TrotterTimeEvoSub.__module__ = __name__
