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
Noisy circuit conversion (:mod:`quri_parts.qulacs.circuit.noise`)
=================================================================

Converters from a circuit and a noise model to a noisy Qulacs circuit.

Contents:

- :func:`convert_circuit_with_noise_model`: convert a circuit and a noise model into a
  noisy Qulacs circuit
- :func:`convert_circuit_for_density_matrix`: same conversion for a Qulacs
  ``DensityMatrix`` run, rejecting ``Permutation`` gates
"""

import qulacs

from quri_parts.circuit import ImmutableQuantumCircuit, gate_names
from quri_parts.circuit.noise import NoiseModel
from quri_parts.rust.qulacs import convert_circuit_with_noise_model


def convert_circuit_for_density_matrix(
    circuit: ImmutableQuantumCircuit, noise_model: NoiseModel
) -> qulacs.QuantumCircuit:
    """Convert a circuit with noise for a run on a Qulacs ``DensityMatrix``.

    Raises:
        ValueError: If ``circuit`` has a ``Permutation`` gate. Qulacs cannot apply
            sparse gates to density matrices.
    """
    if any(g.name == gate_names.Permutation for g in circuit.gates):
        raise ValueError(
            "Permutation gates are not supported in Qulacs density matrix simulation"
        )
    return convert_circuit_with_noise_model(circuit, noise_model)


__all__ = [
    "convert_circuit_for_density_matrix",
    "convert_circuit_with_noise_model",
]
