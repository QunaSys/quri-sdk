# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import gc
import pickle
import weakref
from typing import Any, Optional

import numpy as np
import numpy.typing as npt
import pytest

from quri_parts.circuit import (
    CNOT,
    TOFFOLI,
    Permutation,
    PermutationTable,
    QuantumCircuit,
    QuantumGate,
    UnboundParametricQuantumCircuit,
    X,
    inverse_circuit,
    inverse_gate,
)
from quri_parts.circuit.gates import MCX
from quri_parts.circuit.transpile import (
    CircuitTranspiler,
    CNOTHCNOTFusingTranspiler,
    FuseRotationTranspiler,
    GateSetConversionTranspiler,
    IdentityInsertionTranspiler,
    QubitRemappingTranspiler,
    RZ2RXRYTranspiler,
)

RNG = np.random.default_rng(7)


def random_table(k: int, phases: bool = True) -> PermutationTable:
    d = np.exp(1j * RNG.uniform(0, 2 * np.pi, 2**k)) if phases else None
    return PermutationTable(RNG.permutation(2**k), d)


class TestPermutationTable:
    def test_arrays(self) -> None:
        t = PermutationTable([1, 2, 3, 0], [1, 1j, -1, -1j])
        assert t.qubit_count == 2
        assert t.table.tolist() == [1, 2, 3, 0]
        assert t.inverse.tolist() == [3, 0, 1, 2]
        assert t.diagonal is not None
        assert not t.table.flags.writeable
        assert not t.inverse.flags.writeable
        assert not t.diagonal.flags.writeable
        assert t.table.dtype == np.uint32
        arrays: list[Optional[npt.NDArray[Any]]] = [
            t.table,
            t.inverse,
            t.diagonal,
            t.inverted().diagonal,
        ]
        for a in arrays:
            assert a is not None
            a.shape = (2, 2)
        fresh: list[Optional[npt.NDArray[Any]]] = [
            t.table,
            t.inverse,
            t.diagonal,
            t.inverted().diagonal,
        ]
        assert all(a is not None and a.shape == (4,) for a in fresh)

    @pytest.mark.parametrize(
        "table, diagonal",
        [
            ([0, 1, 2], None),
            ([0, 0, 1, 2], None),
            ([0, 1, 2, 4], None),
            ([0, -1, 2, 3], None),
            ([0.0, 1.0], None),
            ([0, 1], [1, 2]),
            ([0, 1], [1, 1.00001]),
            ([0, 1], [1, np.nan]),
            ([0, 1], [1]),
        ],
    )
    def test_rejects_invalid(self, table: list[float], diagonal: object) -> None:
        with pytest.raises(ValueError):
            PermutationTable(table, diagonal)  # type: ignore[arg-type]

    def test_inverted(self) -> None:
        t = random_table(4)
        inv = t.inverted()
        assert inv.inverted() is t
        # The inverse shares the arrays of t.
        assert np.shares_memory(inv.table, t.inverse)
        u = _dense(t)
        np.testing.assert_allclose(_dense(inv) @ u, np.eye(16), atol=1e-12)

    def test_diagonal_is_normalized(self) -> None:
        d = np.exp(1j * RNG.uniform(0, 2 * np.pi, 8))
        exact = PermutationTable(np.arange(8), d)
        assert exact.diagonal is not None
        np.testing.assert_array_equal(exact.diagonal, d)
        t = PermutationTable(np.arange(8), d.astype(np.complex64))
        assert t.diagonal is not None
        np.testing.assert_allclose(np.abs(t.diagonal), 1, rtol=0, atol=1e-15)
        assert pickle.loads(pickle.dumps(t)) == t

    def test_signed_zeros_are_equal(self) -> None:
        inv = PermutationTable([1, 0], [1, -1]).inverted()
        same = PermutationTable([1, 0], [-1, 1])
        assert inv == same and hash(inv) == hash(same)

    def test_inverted_makes_no_reference_cycle(self) -> None:
        t = random_table(2)
        inv = t.inverted()
        ref = weakref.ref(t)
        gc.disable()
        try:
            del t
            assert ref() is None
        finally:
            gc.enable()
        # The inverse still works alone.
        assert inv.inverted().inverted() is inv
        np.testing.assert_allclose(
            _dense(inv.inverted()) @ _dense(inv), np.eye(4), atol=1e-12
        )

    def test_eq_hash_pickle(self) -> None:
        t = random_table(3)
        same = PermutationTable(t.table.copy(), t.diagonal)
        assert t == same and hash(t) == hash(same)
        assert t != PermutationTable(t.table, None)
        assert pickle.loads(pickle.dumps(t)) == t


def _dense(t: PermutationTable) -> npt.NDArray[np.complex128]:
    n = t.table.size
    u = np.zeros((n, n), dtype=complex)
    d = np.ones(n) if t.diagonal is None else t.diagonal
    u[t.table, np.arange(n)] = d[t.table]
    return u


class TestPermutationGate:
    def test_fields(self) -> None:
        t = random_table(2)
        g = Permutation((3, 1), t, control_indices=(0, 2), control_values=(1, 0))
        assert g.name == "Permutation"
        assert g.target_indices == (3, 1)
        assert g.control_indices == (0, 2)
        assert g.control_values == (1, 0)
        assert g.permutation is t
        assert "PermutationTable(qubit_count=2" in repr(g)

    def test_default_control_values(self) -> None:
        g = Permutation((1,), random_table(1), control_indices=(0, 2))
        assert g.control_values == (1, 1)

    def test_control_values_array(self) -> None:
        t = random_table(1)
        g = Permutation((1,), t, (0,), np.array([0]))  # type: ignore[arg-type]
        assert g.control_values == (0,)
        g = Permutation((1,), t, (0, 2), np.array([0, 1]))  # type: ignore[arg-type]
        assert g.control_values == (0, 1)

    def test_control_values_must_match_controls(self) -> None:
        t = random_table(1)
        with pytest.raises(ValueError, match="one 0 or 1 per control"):
            Permutation((1,), t, (0,), ())
        with pytest.raises(ValueError, match="one 0 or 1 per control"):
            QuantumGate("Permutation", (1,), (0,), permutation=t)

    @pytest.mark.parametrize("controls", [(), (0,)])
    def test_rejects_zero_targets(self, controls: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="at least one target"):
            Permutation((), PermutationTable([0], [1j]), controls)

    def test_rejects_other_table_types(self) -> None:
        class Duck:
            qubit_count = 1

        with pytest.raises(TypeError, match="PermutationTable"):
            Permutation((0,), Duck())  # type: ignore[arg-type]

    def test_other_gates_have_no_permutation(self) -> None:
        assert X(0).permutation is None
        assert X(0).control_values == ()

    @pytest.mark.parametrize("gate", [CNOT(0, 1), TOFFOLI(0, 1, 2), MCX(0, (1, 2, 3))])
    def test_other_gates_report_controls_on_one(self, gate: QuantumGate) -> None:
        assert gate.control_values == (1,) * len(gate.control_indices)
        rebuilt = QuantumGate(
            gate.name,
            gate.target_indices,
            gate.control_indices,
            control_values=gate.control_values,
        )
        assert rebuilt == gate and hash(rebuilt) == hash(gate)
        with pytest.raises(ValueError, match="only control_values of 1"):
            QuantumGate(
                gate.name,
                gate.target_indices,
                gate.control_indices,
                control_values=[0] * len(gate.control_indices),
            )

    def test_name_guards(self) -> None:
        t = random_table(1)
        with pytest.raises(ValueError):
            QuantumGate("Permutation", (0,))
        with pytest.raises(ValueError):
            QuantumGate("X", (0,), permutation=t)
        with pytest.raises(ValueError):
            QuantumGate("X", (0,), control_values=[1])
        with pytest.raises(ValueError):
            Permutation((0, 1), t)
        with pytest.raises(ValueError):
            Permutation((0,), t, control_indices=(1,), control_values=(2,))
        with pytest.raises(ValueError):
            Permutation((0, 0), random_table(2))
        with pytest.raises(ValueError):
            Permutation((0,), t, control_indices=(0,))

    def test_eq_hash(self) -> None:
        t = random_table(2)
        g = Permutation((0, 1), t, (2, 3), (1, 0))
        assert g == Permutation((0, 1), t, (3, 2), (0, 1))
        assert hash(g) == hash(Permutation((0, 1), t, (3, 2), (0, 1)))
        assert {g} == {Permutation((0, 1), t, (3, 2), (0, 1))}
        assert hash(g) == hash(Permutation((0, 1), t, (2, 3), (1, 0)))
        assert g != Permutation((1, 0), t, (2, 3), (1, 0))
        assert g != Permutation((0, 1), t, (2, 3), (1, 1))
        assert g != Permutation((0, 1), random_table(2), (2, 3), (1, 0))

    def test_unhashable_table(self) -> None:
        class Unhashable(PermutationTable):
            __hash__ = None  # type: ignore[assignment]

        g = Permutation((0,), Unhashable([1, 0]))
        c = QuantumCircuit(1)
        c.add_gate(g)
        with pytest.raises(TypeError):
            hash(g)
        with pytest.raises(TypeError):
            hash(c.freeze())

    def test_pickle_shares_table(self) -> None:
        t = random_table(2)
        gs = [Permutation((0, 1), t), Permutation((1, 2), t)]
        g0, g1 = pickle.loads(pickle.dumps(gs))
        assert g0 == gs[0] and g1 == gs[1]
        assert g0.permutation is g1.permutation

    def test_circuit_shares_table(self) -> None:
        t = random_table(2)
        c = QuantumCircuit(3)
        c.add_gate(Permutation((0, 1), t))
        c.add_gate(Permutation((1, 2), t, (0,), (0,)))
        assert all(g.permutation is t for g in c.gates)

    def test_inverse_gate(self) -> None:
        t = random_table(2)
        g = Permutation((0, 1), t, (2,), (0,))
        inv = inverse_gate(g)
        assert inv.permutation is t.inverted()
        assert inv.control_values == (0,)
        assert inverse_gate(inv) == g

    def test_inverse_circuit(self) -> None:
        t = random_table(2)
        c = QuantumCircuit(3)
        c.add_gate(Permutation((0, 1), t))
        assert inverse_circuit(c).gates[0].permutation is t.inverted()

    def test_qubit_remapping(self) -> None:
        t = random_table(2)
        c = QuantumCircuit(3)
        c.add_gate(Permutation((0, 1), t, (2,), (0,)))
        (g,) = QubitRemappingTranspiler({0: 2, 1: 0, 2: 1})(c).gates
        assert g == Permutation((2, 0), t, (1,), (0,))

    def test_parametric_circuit(self) -> None:
        t = random_table(1)
        c = UnboundParametricQuantumCircuit(2)
        c.add_ParametricRX_gate(0)
        c.add_gate(Permutation((1,), t, (0,)))
        bound = c.bind_parameters([0.1])
        assert bound.gates[1].permutation is t

    @pytest.mark.parametrize(
        "transpiler",
        [
            RZ2RXRYTranspiler(),
            FuseRotationTranspiler(),
            CNOTHCNOTFusingTranspiler(),
            IdentityInsertionTranspiler(),
            GateSetConversionTranspiler(["H", "CNOT", "RX", "RY", "Permutation"]),
        ],
        ids=lambda t: type(t).__name__,
    )
    def test_transpilers_keep_gate(self, transpiler: CircuitTranspiler) -> None:
        t = random_table(2)
        g = Permutation((0, 1), t, (2,), (0,))
        c = QuantumCircuit(3)
        c.extend([X(0), g, X(2), CNOT(0, 1)])
        c.add_RZ_gate(2, 0.3)
        (out,) = [h for h in transpiler(c).gates if h.name == "Permutation"]
        assert out == g and out.permutation is t

    def test_gate_set_conversion_rejects_gate(self) -> None:
        c = QuantumCircuit(3)
        c.add_gate(Permutation((0, 1), random_table(2)))
        with pytest.raises(ValueError, match="cannot be converted"):
            GateSetConversionTranspiler(["H", "CNOT", "RZ"])(c)
