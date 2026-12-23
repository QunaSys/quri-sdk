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
Fuse (:mod:`quri_parts.circuit.transpile.fuse`)
===============================================

Transpilers that fuse, normalize, or eliminate rotation gates, and convert
rotation gates to named Clifford+T gates.

Contents:

- :class:`AdjacentGateFuser`: abstract base for gate-fusing passes
- :class:`CNOTHCNOTFusingTranspiler`: fuse CNOT-H-CNOT patterns
- :class:`FuseRotationTranspiler`: merge consecutive same-axis rotations
- :class:`NormalizeRotationTranspiler`: normalize rotation angles into a range (default
  0 to 4pi)
- :class:`RX2NamedTranspiler`, :class:`RY2NamedTranspiler`: convert RX or RY gates to
  equivalent named gates
- :class:`RZ2NamedTranspiler`: convert RZ gates to equivalent Z, S, Sdag, T, or Tdag
  gates
- :class:`Rotation2NamedTranspiler`: apply all three conversions above
- :class:`ZeroRotationEliminationTranspiler`: remove rotations with near-zero angles
"""


from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from quri_parts.circuit import (
    ImmutableQuantumCircuit,
    QuantumCircuit,
    QuantumGate,
    gate_names,
    gates,
)

from .transpiler import (
    CircuitTranspilerProtocol,
    GateKindDecomposer,
    SequentialTranspiler,
)


class AdjacentGateFuser(CircuitTranspilerProtocol, ABC):
    """Abstract base class of adjacent gates fusing transpilers."""

    @property
    @abstractmethod
    def target_gate_count(self) -> int:
        """Returns the number of adjacent gates a single fuse() call
        consumes."""
        ...

    @abstractmethod
    def is_target_sequence(self, seq: Sequence[QuantumGate]) -> bool:
        """Determine if a given gate sequence is subject to fusing."""
        ...

    @abstractmethod
    def fuse(self, seq: Sequence[QuantumGate]) -> Sequence[QuantumGate]:
        """Fuse a target gate sequence into a replacement gate sequence."""
        ...

    def __call__(self, circuit: ImmutableQuantumCircuit) -> ImmutableQuantumCircuit:
        """Applies the fuser to every matching adjacent gate sequence in the
        circuit."""
        # Keep the next gate at the end so advancing or replacing a match
        # does not shift the remaining gates.
        pending = list(reversed(circuit.gates))
        output: list[QuantumGate] = []

        while len(pending) >= self.target_gate_count:
            seq = pending[-self.target_gate_count :]
            seq.reverse()

            if self.is_target_sequence(seq):
                pending[-self.target_gate_count :] = reversed(self.fuse(seq))
            else:
                output.append(pending.pop())

        output.extend(reversed(pending))

        ret = QuantumCircuit(circuit.qubit_count)
        ret.extend(output)
        return ret


class CNOTHCNOTFusingTranspiler(AdjacentGateFuser):
    """A CircuitTranspiler that reduces the number of CNOT gates by replacing
    partial circuits that satisfy certain conditions with equivalent circuits.

    The number of Clifford gates (here H, S, Sdag) and the circuit depth will increase,
    but the number of CNOT gates will decrease, which is expected to help reduce the
    error rate of the circuit in typical NISQ devices.

    Ref:
        Joshua Goings, et al., Molecular Symmetry in VQE: A Dual Approach for
        Trapped-Ion Simulations of Benzene, arXiv:2308.00667v1, pp.3-4, (2023).
    """

    @property
    def target_gate_count(self) -> int:
        """Returns the number of adjacent gates a single fuse() call
        consumes."""
        return 3

    def is_target_sequence(self, seq: Sequence[QuantumGate]) -> bool:
        """Returns True if seq is a CNOT-H-CNOT sequence sharing a
        control/target qubit pair."""
        return (
            seq[0].name == gate_names.CNOT
            and seq[1].name == gate_names.H
            and seq[2].name == gate_names.CNOT
            and seq[0].control_indices == seq[2].control_indices
            and seq[0].target_indices == seq[2].target_indices
            and seq[0].control_indices == seq[1].target_indices
        )

    def fuse(self, seq: Sequence[QuantumGate]) -> Sequence[QuantumGate]:
        """Replace a CNOT-H-CNOT sequence with an equivalent, CNOT-count-
        reduced sequence."""
        q0, q1 = seq[0].control_indices[0], seq[0].target_indices[0]
        return [
            gates.S(q0),
            gates.H(q1),
            gates.CNOT(q1, q0),
            gates.Sdag(q0),
            gates.S(q1),
            gates.H(q0),
            gates.H(q1),
        ]


class FuseRotationTranspiler(AdjacentGateFuser):
    """CircuitTranspiler, which fuses consecutive rotation gates of the same
    kind acting on the same qubit."""

    @property
    def target_gate_count(self) -> int:
        """Returns the number of adjacent gates a single fuse() call
        consumes."""
        return 2

    def is_target_sequence(self, seq: Sequence[QuantumGate]) -> bool:
        """Returns True if seq is two consecutive rotation gates of the same
        kind on the same qubit."""
        left, right = seq
        return (
            left.name in [gate_names.RX, gate_names.RY, gate_names.RZ]
            and left.name == right.name
            and left.target_indices == right.target_indices
        )

    def fuse(self, seq: Sequence[QuantumGate]) -> Sequence[QuantumGate]:
        """Combine two consecutive same-axis rotation gates into one."""
        left, right = seq
        # RX/RY/RZ have period 4*PI as matrices (RX(t) = exp(-i*t/2*X), etc.),
        # not 2*PI: RX(t + 2*PI) = -RX(t). Reducing mod 2*PI here would silently
        # flip the sign of the fused gate's matrix whenever the sum needs an
        # odd number of 2*PI subtracted to come back into range.
        theta = (left.params[0] + right.params[0]) % (4.0 * np.pi)
        return [
            QuantumGate(
                name=left.name, target_indices=left.target_indices, params=(theta,)
            )
        ]


class NormalizeRotationTranspiler(GateKindDecomposer):
    """Normalize the parameters of the rotation gates (RX, RY, and RZ) so that
    they are in the specified range (0 to 4PI by default).

    RX, RY, and RZ have period 4PI as matrices (e.g. RX(t) = exp(-i*t/2*X)), not
    2PI: RX(t + 2*PI) = -RX(t). A cycle_range narrower than 4PI (e.g. the legacy
    default of width 2PI) therefore does not preserve the gate's matrix exactly,
    only up to a global phase of -1. Use a range of width 4PI (the default) to
    preserve the exact matrix.

    Args:
        cycle_range: Specify a range of width 4PI (or a multiple of 2PI, for
        callers that only need equivalence up to global phase) in the form of
        (lower limit, upper limit). Lower limit is inclusive and upper limit is
        exclusive.
    """

    def __init__(
        self,
        cycle_range: tuple[float, float] = (0.0, np.pi * 4.0),
        epsilon: float = 1.0e-9,
    ):
        """Validate cycle_range and store it for use by decompose()."""
        if not cycle_range[1] > cycle_range[0]:  # Do not accept 0 width.
            raise ValueError("Specify (lower limit, upper limit) for cycle_range.")
        width = cycle_range[1] - cycle_range[0]
        cycle = np.pi * 2.0
        if not np.isfinite(width):
            raise ValueError("The width of the cycle range must be a multiple of 2PI.")
        cycle_count = round(width / cycle)
        if cycle_count < 1 or abs(width - cycle_count * cycle) > epsilon:
            raise ValueError("The width of the cycle range must be a multiple of 2PI.")
        self._lower = cycle_range[0]
        self._width = cycle_count * cycle

    @property
    def target_gate_names(self) -> Sequence[str]:
        """Returns the set of gate names to be decomposed."""
        return [gate_names.RX, gate_names.RY, gate_names.RZ]

    def _normalize(self, theta: float) -> float:
        return ((theta - self._lower) % self._width) + self._lower

    def decompose(self, gate: QuantumGate) -> Sequence[QuantumGate]:
        """Replace gate with an equivalent one whose angle is normalized into
        cycle_range."""
        theta = self._normalize(gate.params[0])
        return [
            QuantumGate(
                gate.name,
                gate.target_indices,
                gate.control_indices,
                gate.classical_indices,
                (theta,),
                gate.pauli_ids,
                gate.unitary_matrix,
            )
        ]


class RX2NamedTranspiler(GateKindDecomposer):
    """Convert RX gate to Identity or X gate if it is equivalent to Identity,
    X, SqrtX, or SqrtXdag gate."""

    def __init__(self, epsilon: float = 1.0e-9):
        """Store the tolerance used to match angles to named-gate constants."""
        self._epsilon = epsilon

    @property
    def target_gate_names(self) -> Sequence[str]:
        """Returns the set of gate names to be decomposed."""
        return [gate_names.RX]

    def _is_close(self, a: float, b: float) -> bool:
        return abs(a - b) < self._epsilon

    def decompose(self, gate: QuantumGate) -> Sequence[QuantumGate]:
        """Replace gate with the named gate it matches (up to global phase), or
        leave it unchanged."""
        target = gate.target_indices[0]
        theta = gate.params[0] % (2.0 * np.pi)

        if self._is_close(theta, 0.0) or self._is_close(theta, 2.0 * np.pi):
            return [gates.Identity(target)]
        elif self._is_close(theta, np.pi / 2.0):
            return [gates.SqrtX(target)]
        elif self._is_close(theta, np.pi):
            return [gates.X(target)]
        elif self._is_close(theta, np.pi * 3.0 / 2.0):
            return [gates.SqrtXdag(target)]
        else:
            return [gate]


class RY2NamedTranspiler(GateKindDecomposer):
    """Convert RY gate to Identity or Y gate if it is equivalent to Identity,
    Y, SqrtY, or SqrtYdag gate."""

    def __init__(self, epsilon: float = 1.0e-9):
        """Store the tolerance used to match angles to named-gate constants."""
        self._epsilon = epsilon

    @property
    def target_gate_names(self) -> Sequence[str]:
        """Returns the set of gate names to be decomposed."""
        return [gate_names.RY]

    def _is_close(self, a: float, b: float) -> bool:
        return abs(a - b) < self._epsilon

    def decompose(self, gate: QuantumGate) -> Sequence[QuantumGate]:
        """Replace gate with the named gate it matches (up to global phase), or
        leave it unchanged."""
        target = gate.target_indices[0]
        theta = gate.params[0] % (2.0 * np.pi)

        if self._is_close(theta, 0.0) or self._is_close(theta, 2.0 * np.pi):
            return [gates.Identity(target)]
        elif self._is_close(theta, np.pi / 2.0):
            return [gates.SqrtY(target)]
        elif self._is_close(theta, np.pi):
            return [gates.Y(target)]
        elif self._is_close(theta, np.pi * 3.0 / 2.0):
            return [gates.SqrtYdag(target)]
        else:
            return [gate]


class RZ2NamedTranspiler(GateKindDecomposer):
    """Convert RZ gate to Identity, Z, S, Sdag, T, or Tdag gate if it is
    equivalent to a sequence of these gates."""

    def __init__(self, epsilon: float = 1.0e-9, allow_t_tdag: bool = True):
        """Store the matching tolerance and whether T/Tdag substitutions are
        allowed."""
        self._epsilon = epsilon
        self._allow_t_tdag = allow_t_tdag

    @property
    def target_gate_names(self) -> Sequence[str]:
        """Returns the set of gate names to be decomposed."""
        return [gate_names.RZ]

    def _is_close(self, a: float, b: float) -> bool:
        return abs(a - b) < self._epsilon

    def decompose(self, gate: QuantumGate) -> Sequence[QuantumGate]:
        """Replace gate with the named gate(s) it matches (up to global phase),
        or leave it unchanged."""
        target = gate.target_indices[0]
        theta = gate.params[0] % (2.0 * np.pi)

        if self._is_close(theta, 0.0) or self._is_close(theta, 2.0 * np.pi):
            return [gates.Identity(target)]
        elif self._is_close(theta, np.pi / 4.0):
            return [gates.T(target)] if self._allow_t_tdag else [gate]
        elif self._is_close(theta, np.pi / 2.0):
            return [gates.S(target)]
        elif self._is_close(theta, 3.0 * np.pi / 4.0):
            return [gates.S(target), gates.T(target)] if self._allow_t_tdag else [gate]
        elif self._is_close(theta, np.pi):
            return [gates.Z(target)]
        elif self._is_close(theta, 5.0 * np.pi / 4.0):
            return [gates.Z(target), gates.T(target)] if self._allow_t_tdag else [gate]
        elif self._is_close(theta, 3.0 * np.pi / 2.0):
            return [gates.Sdag(target)]
        elif self._is_close(theta, 7.0 * np.pi / 4.0):
            return [gates.Tdag(target)] if self._allow_t_tdag else [gate]
        else:
            return [gate]


class Rotation2NamedTranspiler(SequentialTranspiler):
    """Convert rotation gates (RX, RY, and RZ) to Identity, Z, S, Sdag, T, or
    Tdag gates if it is equivalent to a sequence of these gates."""

    def __init__(self, epsilon: float = 1.0e-9):
        """Chain the RX/RY/RZ-to-named-gate transpilers with a shared
        tolerance."""
        super().__init__(
            [
                RX2NamedTranspiler(epsilon),
                RY2NamedTranspiler(epsilon),
                RZ2NamedTranspiler(epsilon),
            ]
        )


class ZeroRotationEliminationTranspiler(GateKindDecomposer):
    """Remove rotation gates (RX, RY, and RZ) with rotation angles smaller than
    epsilon."""

    def __init__(self, epsilon: float = 1.0e-9):
        """Store the tolerance used to treat a rotation angle as zero."""
        self._epsilon = epsilon

    @property
    def target_gate_names(self) -> Sequence[str]:
        """Returns the set of gate names to be decomposed."""
        return [gate_names.RX, gate_names.RY, gate_names.RZ]

    def _is_close(self, a: float, b: float) -> bool:
        return abs(a - b) < self._epsilon

    def decompose(self, gate: QuantumGate) -> Sequence[QuantumGate]:
        """Drop gate if its angle is (equivalent to) zero, otherwise leave it
        unchanged."""
        # RX/RY/RZ have period 4*PI as matrices, not 2*PI (see
        # FuseRotationTranspiler.fuse above): an angle congruent to 2*PI is
        # -I, not I, and must not be dropped.
        theta = gate.params[0] % (4.0 * np.pi)
        if self._is_close(theta, 0.0) or self._is_close(theta, 4.0 * np.pi):
            return []
        else:
            return [gate]
