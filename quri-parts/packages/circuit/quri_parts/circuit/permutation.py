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

"""
Permutation tables (:mod:`quri_parts.circuit.permutation`)
==========================================================

A :class:`PermutationTable` stores a basis permutation and optional phases
for reuse across gates.
"""

import weakref
from typing import Any, Optional

import numpy as np
import numpy.typing as npt


class PermutationTable:
    """A permutation of basis states with optional phases, for the
    ``Permutation`` gate.

    On ``k`` qubits, the table maps ``|i>`` to ``diagonal[table[i]] |table[i]>``.
    The table, its inverse and the diagonal are stored once as read-only numpy
    arrays, and every gate made with this object shares them.

    Args:
        table: ``2**k`` integers, a permutation of ``0 .. 2**k - 1``.
        diagonal: ``2**k`` unit-modulus phases indexed by the output, or
            ``None`` for no phase. Entries whose modulus differs from 1 by up to
            1e-6 are normalized.

    Raises:
        ValueError: If ``table`` is not a permutation of a power-of-2 length,
            or ``diagonal`` has the wrong length or entries that are not unit
            phases.
    """

    __slots__ = (
        "_table",
        "_inverse",
        "_diagonal",
        "_hash",
        "_inverted",
        "_origin",
        "__weakref__",
    )

    _table: npt.NDArray[np.uint32]
    _inverse: npt.NDArray[np.uint32]
    _diagonal: Optional[npt.NDArray[np.complex128]]
    _hash: int
    _inverted: Optional["PermutationTable"]
    _origin: Optional["weakref.ref[PermutationTable]"]

    def __init__(
        self, table: npt.ArrayLike, diagonal: Optional[npt.ArrayLike] = None
    ) -> None:
        """Validate the permutation and compute its inverse.

        Args:
            table: Output index for each input basis state, in input order.
            diagonal: Optional phase for each output basis state.

        Raises:
            ValueError: If the table or phases violate the constraints in
                :class:`PermutationTable`.
        """
        t = np.asarray(table)
        size = t.size
        if t.ndim != 1 or size == 0 or size & (size - 1) or size > 2**32:
            raise ValueError("table length must be a power of 2, at most 2**32")
        if not np.issubdtype(t.dtype, np.integer):
            raise ValueError("table entries must be integers")
        if t.min() < 0 or t.max() >= size:
            raise ValueError("table is not a permutation")
        t = t.astype(np.uint32)
        identity = np.arange(size, dtype=np.uint32)
        inverse = np.empty(size, dtype=np.uint32)
        inverse[t] = identity
        if not np.array_equal(inverse[t], identity):
            raise ValueError("table is not a permutation")
        d = None
        if diagonal is not None:
            d = np.array(diagonal, dtype=np.complex128)
            modulus = np.abs(d)
            if d.shape != (size,) or not np.all(np.abs(modulus - 1) <= 1e-6):
                raise ValueError(f"diagonal must be {size} unit-modulus phases")
            # Entries that are already unit phases up to rounding stay bit-identical,
            # so a table rebuilt from its own arrays (pickle) compares equal.
            off = np.abs(modulus - 1) > 4 * np.finfo(np.float64).eps
            d[off] /= modulus[off]
        self._init(t, inverse, d)

    def _init(
        self,
        table: npt.NDArray[np.uint32],
        inverse: npt.NDArray[np.uint32],
        diagonal: Optional[npt.NDArray[np.complex128]],
    ) -> None:
        if diagonal is not None:
            diagonal = diagonal + 0.0  # -0.0 to 0.0: the hash uses the bytes
        for a in (table, inverse, diagonal):
            if a is not None:
                a.flags.writeable = False
        self._table = table
        self._inverse = inverse
        self._diagonal = diagonal
        self._hash = hash(
            (table.tobytes(), None if diagonal is None else diagonal.tobytes())
        )
        self._inverted = None
        self._origin = None

    @property
    def qubit_count(self) -> int:
        """The number of target qubits ``k``."""
        return int(self._table.size).bit_length() - 1

    @property
    def table(self) -> npt.NDArray[np.uint32]:
        """The permutation, as a new read-only view of the shared array."""
        view: npt.NDArray[np.uint32] = self._table.view()
        return view

    @property
    def inverse(self) -> npt.NDArray[np.uint32]:
        """The inverse permutation, as a new read-only view of the shared
        array."""
        view: npt.NDArray[np.uint32] = self._inverse.view()
        return view

    @property
    def diagonal(self) -> Optional[npt.NDArray[np.complex128]]:
        """The phases indexed by the output, as a new read-only view of the
        shared array, or ``None``."""
        return None if self._diagonal is None else self._diagonal.view()

    def inverted(self) -> "PermutationTable":
        """The table of the inverse gate.

        It shares the permutation arrays with this table. The result is
        cached, and ``t.inverted().inverted() is t`` while ``t`` is
        alive.
        """
        origin = None if self._origin is None else self._origin()
        if origin is not None:
            return origin
        if self._inverted is None:
            inv = PermutationTable.__new__(PermutationTable)
            d = None if self._diagonal is None else self._diagonal[self._table].conj()
            inv._init(self._inverse, self._table, d)
            # Weak, so the pair is no reference cycle and large tables are freed
            # as soon as they are unused.
            inv._origin = weakref.ref(self)
            self._inverted = inv
        return self._inverted

    def __eq__(self, other: object) -> bool:
        """Compare the permutation and the optional phases exactly.

        Args:
            other: Object to compare with this table.

        Returns:
            ``True`` if both tables have the same permutation and phases,
            ``False`` if they differ, or ``NotImplemented`` for other types.
        """
        if self is other:
            return True
        if not isinstance(other, PermutationTable):
            return NotImplemented
        if self._hash != other._hash or not np.array_equal(self._table, other._table):
            return False
        if self._diagonal is None or other._diagonal is None:
            return self._diagonal is None and other._diagonal is None
        return np.array_equal(self._diagonal, other._diagonal)

    def __hash__(self) -> int:
        """Hash the permutation and its optional phases.

        Returns:
            The hash computed when the table was created.
        """
        return self._hash

    def __repr__(self) -> str:
        """Summarize the table without printing its arrays.

        Returns:
            A string showing the qubit count and whether phases are present.
        """
        return (
            f"PermutationTable(qubit_count={self.qubit_count}, "
            f"diagonal={self._diagonal is not None})"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        """Provide the data needed to unpickle this table.

        Returns:
            The constructor and its arguments, omitting the cached inverse.
        """
        return (PermutationTable, (self._table, self._diagonal))
