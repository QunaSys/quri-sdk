# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Scoped AND-computation helpers (:mod:`quri_parts.qsub.lib.std.logic`)
=====================================================================

Context managers that allocate an auxiliary qubit, compute the logical
AND of two input qubits into it, and automatically uncompute on exit.

Contents:

- :func:`scoped_and`: Toffoli-based compute/uncompute
- :func:`scoped_and_clifford_t`: Clifford+T decomposition variant
- :func:`scoped_and_single_toffoli`: measure-and-correct variant
"""

from contextlib import contextmanager
from typing import Generator

from quri_parts.qsub.op import Op
from quri_parts.qsub.qubit import Qubit
from quri_parts.qsub.sub import SubBuilder

from .cnot import CNOT
from .conditional import conditional
from .cz import CZ
from .measure import M
from .single_clifford import H, Sdag, X
from .t import T, Tdag
from .toffoli import Toffoli


@contextmanager
def scoped_and(
    builder: SubBuilder, i0: Qubit, i1: Qubit
) -> Generator[Qubit, None, None]:
    a = builder.add_aux_qubit()
    builder.add_op(Toffoli, (i0, i1, a))
    yield a
    builder.add_op(Toffoli, (i0, i1, a))


#: Ops of the Clifford+T AND with their positions in ``(i0, i1, a)``. They map ``a``
#: from :math:`|0\rangle` to the AND of ``i0`` and ``i1``.
CLIFFORD_T_AND_OPS: tuple[tuple[Op, tuple[int, ...]], ...] = (
    (H, (2,)),
    (T, (2,)),
    (CNOT, (1, 2)),
    (Tdag, (2,)),
    (CNOT, (0, 2)),
    (T, (2,)),
    (CNOT, (1, 2)),
    (Tdag, (2,)),
    (H, (2,)),
    (Sdag, (2,)),
)


# https://arxiv.org/abs/1709.06648
# https://arxiv.org/abs/1805.03662
@contextmanager
def scoped_and_clifford_t(
    builder: SubBuilder, i0: Qubit, i1: Qubit
) -> Generator[Qubit, None, None]:
    a = builder.add_aux_qubit()  # a is a qubit
    qubits = (i0, i1, a)
    for op, positions in CLIFFORD_T_AND_OPS:
        builder.add_op(op, tuple(qubits[pos] for pos in positions))
    yield a
    builder.add_op(H, (a,))
    r = builder.add_aux_register()
    builder.add_op(M, (a,), (r,))
    with conditional(builder, r):
        builder.add_op(CZ, (i0, i1))
        # M leaves a in |r>; reset it so the released aux qubit is |0> again.
        builder.add_op(X, (a,))


@contextmanager
def scoped_and_single_toffoli(
    builder: SubBuilder, i0: Qubit, i1: Qubit
) -> Generator[Qubit, None, None]:
    a = builder.add_aux_qubit()
    builder.add_op(Toffoli, (i0, i1, a))
    yield a
    builder.add_op(H, (a,))
    r = builder.add_aux_register()
    builder.add_op(M, (a,), (r,))
    with conditional(builder, r):
        builder.add_op(CZ, (i0, i1))
        # M leaves a in |r>; reset it so the released aux qubit is |0> again.
        builder.add_op(X, (a,))
