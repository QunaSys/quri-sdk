"""Rust-accelerated Qulacs conversion (:mod:`quri_parts.rust.qulacs`)
=====================================================================

Re-exports the Rust-implemented circuit-conversion functions used to turn
QURI Parts circuits into ``qulacs.QuantumCircuit`` objects, with and without a
noise model. At runtime this module is shadowed by the compiled extension
submodule registered in :mod:`quri_parts.rust`.

Key functions (for quick orientation):

- :func:`convert_circuit` -- convert a QURI Parts circuit to a
  ``qulacs.QuantumCircuit``
- :func:`convert_circuit_with_noise_model` -- convert a circuit while
  applying a `NoiseModel`
"""

from quri_parts.rust.qulacs import convert_circuit, convert_circuit_with_noise_model

__all__ = [
    "convert_circuit",
    "convert_circuit_with_noise_model",
]
