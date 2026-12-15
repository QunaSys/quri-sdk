from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager

import numpy as np
import numpy.typing as npt
import pytest

from quri_parts.core.state import QuantumStateVector
from quri_parts.qsub.compile import compile_sub
from quri_parts.qsub.eval.quriparts import QURIPartsEvaluatorHooks
from quri_parts.qsub.evaluate import Evaluator
from quri_parts.qsub.lib.std import (
    CNOT,
    CZ,
    Cbz,
    H,
    Label,
    M,
    Sdag,
    T,
    Tdag,
    Toffoli,
    X,
    scoped_and,
    scoped_and_clifford_t,
    scoped_and_single_toffoli,
)
from quri_parts.qsub.op import Op
from quri_parts.qsub.primitive import SimulatorBasicSet
from quri_parts.qsub.qubit import Qubit
from quri_parts.qsub.register import Register
from quri_parts.qsub.sub import Sub, SubBuilder
from quri_parts.qulacs.simulator import evaluate_state_to_vector


def test_scoped_and() -> None:
    builder = SubBuilder(arg_qubits_count=3)
    q0, q1, q2 = builder.qubits
    with scoped_and(builder, q0, q1) as a:
        builder.add_op(CNOT, (a, q2))
    sub = builder.build()

    assert len(sub.aux_qubits) == 1
    a = sub.aux_qubits[0]
    assert sub.operations == (
        (Toffoli, (q0, q1, a), ()),
        (CNOT, (a, q2), ()),
        (Toffoli, (q0, q1, a), ()),
    )


def _clifford_t_and(
    q0: Qubit, q1: Qubit, a: Qubit
) -> Sequence[tuple[Op, Sequence[Qubit], Sequence[Register]]]:
    return (
        (H, (a,), ()),
        (T, (a,), ()),
        (CNOT, (q1, a), ()),
        (Tdag, (a,), ()),
        (CNOT, (q0, a), ()),
        (T, (a,), ()),
        (CNOT, (q1, a), ()),
        (Tdag, (a,), ()),
        (H, (a,), ()),
        (Sdag, (a,), ()),
    )


def _clifford_t_uncompute_and(
    q0: Qubit, q1: Qubit, a: Qubit, r: Register, l0: Register
) -> Sequence[tuple[Op, Sequence[Qubit], Sequence[Register]]]:
    return (
        (H, (a,), ()),
        (M, (a,), (r,)),
        (Cbz, (), (r, l0)),
        (CZ, (q0, q1), ()),
        (X, (a,), ()),
        (Label, (), (l0,)),
    )


def test_scoped_and_clifford_t() -> None:
    """Measured AND must reset its ancilla."""
    builder = SubBuilder(arg_qubits_count=3)
    q0, q1, q2 = builder.qubits
    with scoped_and_clifford_t(builder, q0, q1) as a:
        builder.add_op(CNOT, (a, q2))
    sub = builder.build()

    assert len(sub.aux_qubits) == 1
    a = sub.aux_qubits[0]
    assert len(sub.aux_registers) == 2
    r, l0 = sub.aux_registers
    assert sub.operations == (
        *_clifford_t_and(q0, q1, a),
        (CNOT, (a, q2), ()),
        *_clifford_t_uncompute_and(q0, q1, a, r, l0),
    )


def test_scoped_and_single_toffoli_resets_aux_qubit() -> None:
    # M leaves the aux qubit in |r>, so the r = 1 branch must flip it back to |0>.
    builder = SubBuilder(arg_qubits_count=3)
    q0, q1, q2 = builder.qubits
    with scoped_and_single_toffoli(builder, q0, q1) as a:
        builder.add_op(CNOT, (a, q2))
    sub = builder.build()

    a = sub.aux_qubits[0]
    r, l0 = sub.aux_registers
    assert sub.operations == (
        (Toffoli, (q0, q1, a), ()),
        (CNOT, (a, q2), ()),
        (H, (a,), ()),
        (M, (a,), (r,)),
        (Cbz, (), (r, l0)),
        (CZ, (q0, q1), ()),
        (X, (a,), ()),
        (Label, (), (l0,)),
    )


def _apply_op(
    vec: npt.NDArray[np.complex128], op: Op, idx: Sequence[int]
) -> npt.NDArray[np.complex128]:
    n = int(np.log2(len(vec)))
    b = SubBuilder(n)
    b.add_op(op, tuple(b.qubits[i] for i in idx))
    circuit = Evaluator(QURIPartsEvaluatorHooks()).run(
        compile_sub(b.build(), SimulatorBasicSet)
    )
    state = QuantumStateVector(n, vec).with_gates_applied(circuit)
    return np.asarray(evaluate_state_to_vector(state).vector)


def _run_with_outcome(
    sub: Sub, vec: npt.NDArray[np.complex128], outcome: int
) -> npt.NDArray[np.complex128]:
    """Run ``sub`` on ``vec``, forcing every ``M`` to return ``outcome``."""
    index = {q: i for i, q in enumerate((*sub.qubits, *sub.aux_qubits))}
    values: dict[Register, int] = {}
    skip_to: Register | None = None
    for op, qs, rs in sub.operations:
        if skip_to is not None:
            skip_to = None if (op, rs) == (Label, (skip_to,)) else skip_to
        elif op == M:
            bit = (np.arange(len(vec)) >> index[qs[0]]) & 1
            vec = np.where(bit == outcome, vec, 0)
            vec = vec / np.linalg.norm(vec)
            values[rs[0]] = outcome
        elif op == Cbz:
            skip_to = rs[1] if values[rs[0]] == 0 else None
        elif op != Label:
            vec = _apply_op(vec, op, [index[q] for q in qs])
    return vec


@pytest.mark.parametrize(
    "scoped_and_measured", [scoped_and_clifford_t, scoped_and_single_toffoli]
)
@pytest.mark.parametrize("outcome", [0, 1])
def test_scoped_and_measured_final_state(
    scoped_and_measured: Callable[
        [SubBuilder, Qubit, Qubit], AbstractContextManager[Qubit]
    ],
    outcome: int,
) -> None:
    # AND, CNOT onto q2, measured uncompute acts as Toffoli on the data and
    # must hand back the ancilla in |0> for either measurement outcome.
    builder = SubBuilder(arg_qubits_count=3)
    q0, q1, q2 = builder.qubits
    with scoped_and_measured(builder, q0, q1) as a:
        builder.add_op(CNOT, (a, q2))
    sub = builder.build()

    rng = np.random.default_rng(0)
    data = rng.normal(size=8) + 1j * rng.normal(size=8)
    data /= np.linalg.norm(data)
    init = np.concatenate([data, np.zeros(8)])  # ancilla is the top bit
    expected = init.copy()
    expected[[0b011, 0b111]] = init[[0b111, 0b011]]  # Toffoli(q0, q1 -> q2)

    final = _run_with_outcome(sub, init, outcome)

    assert np.allclose(final[8:], 0)  # ancilla back in |0>
    assert np.isclose(abs(np.vdot(expected, final)), 1)
