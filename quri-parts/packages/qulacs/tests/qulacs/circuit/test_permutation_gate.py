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

import numpy as np
import numpy.typing as npt
import pytest

from quri_parts.circuit import (
    Permutation,
    PermutationTable,
    QuantumCircuit,
    QuantumGate,
    UnboundParametricQuantumCircuit,
    inverse_circuit,
)
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import ParametricCircuitQuantumState, quantum_state
from quri_parts.qulacs.circuit.noise import convert_circuit_with_noise_model
from quri_parts.qulacs.estimator import (
    create_qulacs_density_matrix_concurrent_estimator,
    create_qulacs_density_matrix_concurrent_parametric_estimator,
    create_qulacs_density_matrix_estimator,
)
from quri_parts.qulacs.sampler import (
    create_qulacs_density_matrix_sampler,
    create_qulacs_noisesimulator_sampler,
)
from quri_parts.qulacs.simulator import evaluate_state_to_vector

N = 5
RNG = np.random.default_rng(11)


def reference(
    gate: QuantumGate, state: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]:
    """Apply ``gate`` amplitude by amplitude."""
    t = gate.permutation
    assert t is not None
    d = np.ones(t.table.size) if t.diagonal is None else t.diagonal
    out = np.zeros_like(state)
    for idx, amp in enumerate(state):
        ctrl = all(
            (idx >> q) & 1 == v
            for q, v in zip(gate.control_indices, gate.control_values)
        )
        if not ctrl:
            out[idx] += amp
            continue
        i = sum(((idx >> q) & 1) << j for j, q in enumerate(gate.target_indices))
        o = int(t.table[i])
        new = idx
        for j, q in enumerate(gate.target_indices):
            new = (new & ~(1 << q)) | (((o >> j) & 1) << q)
        out[new] += d[o] * amp
    return out


def random_state() -> npt.NDArray[np.complex128]:
    v = RNG.normal(size=2**N) + 1j * RNG.normal(size=2**N)
    return np.asarray(v / np.linalg.norm(v), dtype=np.complex128)


@pytest.mark.parametrize(
    "targets, controls, values, phases",
    [
        ((0,), (), None, False),
        ((2, 0), (), None, True),
        ((1, 3, 4), (0,), (0,), True),
        ((4, 1), (0, 2), (1, 0), True),
        ((3, 2), (4, 0), (0, 0), False),
    ],
)
def test_matches_reference(
    targets: tuple[int, ...],
    controls: tuple[int, ...],
    values: tuple[int, ...],
    phases: bool,
) -> None:
    k = len(targets)
    d = np.exp(1j * RNG.uniform(0, 2 * np.pi, 2**k)) if phases else None
    gate = Permutation(
        targets, PermutationTable(RNG.permutation(2**k), d), controls, values
    )
    init = random_state()
    circuit = QuantumCircuit(N)
    circuit.add_gate(gate)
    got = evaluate_state_to_vector(quantum_state(N, vector=init, circuit=circuit))
    np.testing.assert_allclose(got.vector, reference(gate, init), atol=1e-12)

    # The inverse circuit undoes the gate.
    circuit.extend(inverse_circuit(circuit))
    got = evaluate_state_to_vector(quantum_state(N, vector=init, circuit=circuit))
    np.testing.assert_allclose(got.vector, init, atol=1e-12)


def test_rust_converter() -> None:
    # The noise-model path converts gates in Rust.
    t = PermutationTable(RNG.permutation(4))
    circuit = QuantumCircuit(3)
    circuit.add_gate(Permutation((0, 2), t, (1,), (0,)))
    qc = convert_circuit_with_noise_model(circuit, NoiseModel())
    assert qc.get_gate_count() == 1


def test_density_matrix_not_supported() -> None:
    gate = Permutation((0,), PermutationTable([1, 0]))
    circuit = QuantumCircuit(1)
    circuit.add_gate(gate)
    state = quantum_state(1, circuit=circuit)
    parametric = UnboundParametricQuantumCircuit(1)
    parametric.add_gate(gate)
    param_state = ParametricCircuitQuantumState(1, parametric)
    op = Operator({pauli_label("Z0"): 1.0})
    model = NoiseModel()
    msg = "not supported in Qulacs density matrix"
    with pytest.raises(ValueError, match=msg):
        create_qulacs_density_matrix_sampler(model)(circuit, 10)
    with pytest.raises(ValueError, match=msg):
        create_qulacs_density_matrix_estimator(model)(op, state)
    with pytest.raises(ValueError, match=msg):
        create_qulacs_density_matrix_concurrent_estimator(model)([op, op], [state])
    with pytest.raises(ValueError, match=msg):
        create_qulacs_density_matrix_concurrent_parametric_estimator(model)(
            op, param_state, [[]]
        )


def test_noise_simulator() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_gate(Permutation((0,), PermutationTable([1, 0])))
    assert create_qulacs_noisesimulator_sampler(NoiseModel())(circuit, 10) == {1: 10}
