# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Braket sampling backend (:mod:`quri_parts.braket.backend.sampling`)
======================================================================

Implements a :class:`~quri_parts.backend.SamplingBackend` that submits QURI
Parts circuits to a Braket device or simulator, splitting/rounding shot
counts to respect device limits and optionally recording raw circuit/shot
data for later replay via :mod:`~quri_parts.braket.backend.saved_sampling`.

Key classes (for quick orientation):

- :class:`BraketSamplingBackend` -- runs circuits on a ``braket.devices.Device``
- :class:`BraketSamplingJob` -- wraps a ``braket.tasks.QuantumTask``
- :class:`BraketSamplingResult` -- converts a \
``braket.tasks.GateModelQuantumTaskResult`` into quri-parts sampling counts
"""

from collections import Counter
from collections.abc import Mapping
from typing import Any, Optional, Sequence, cast

import numpy as np
from braket.aws import AwsDevice
from braket.devices import Device
from braket.tasks import GateModelQuantumTaskResult, QuantumTask

from quri_parts.backend import (
    BackendError,
    CompositeSamplingJob,
    SamplingBackend,
    SamplingCounts,
    SamplingJob,
    SamplingResult,
)
from quri_parts.backend.qubit_mapping import BackendQubitMapping, QubitMappedSamplingJob
from quri_parts.braket.circuit import (
    BraketCircuitConverter,
    BraketSetTranspiler,
    convert_circuit,
)
from quri_parts.circuit import ImmutableQuantumCircuit
from quri_parts.circuit.transpile import CircuitTranspiler, SequentialTranspiler
from quri_parts.core.utils.deprecation import deprecated_shots_kwarg

from .saved_sampling import (
    BraketSavedDataSamplingJob,
    BraketSavedDataSamplingResult,
    encode_saved_data_job_sequence_to_json,
)
from .transpiler import AwsDeviceTranspiler


class BraketSamplingResult(SamplingResult):
    """A result of a Braket sampling job."""

    def __init__(self, braket_result: GateModelQuantumTaskResult):
        if not isinstance(braket_result, GateModelQuantumTaskResult):
            raise ValueError("Only GateModelQuantumTaskResult is supported")

        self._braket_result = braket_result

    @property
    def counts(self) -> SamplingCounts:
        measurements = self._braket_result.measurements
        if measurements is None:
            raise BackendError("No valid measurement results retrieved.")
        m_qubits = self._braket_result.measured_qubits
        digits = np.array([2**q for q in m_qubits])
        return Counter(int(np.dot(digits, m)) for m in measurements)


class BraketSamplingJob(SamplingJob):
    """A job for a Braket sampling measurement."""

    def __init__(self, braket_task: QuantumTask):
        self._braket_task = braket_task

    def result(self) -> SamplingResult:
        braket_result = self._braket_task.result()
        return BraketSamplingResult(braket_result)


class BraketSamplingBackend(SamplingBackend):
    """A Braket backend for a sampling measurement.

    Args:
        device: A Braket :class:`braket.devices.Device` for circuit execution.
        circuit_converter: A function converting \
            :class:`~quri_parts.circuit.ImmutableQuantumCircuit` to \
            a Braket :class:`braket.circuits.Circuit`.
        circuit_transpiler: A transpiler applied to the circuit before running it.
            :class:`~BraketSetTranspiler` is used when not specified.
        enable_shots_roundup: If True, when a number of shots specified to \
            :meth:`~sample` is smaller than the minimum number of shots supported by \
            the device, it is rounded up to the minimum. In this case, it is possible \
            that shots more than specified are used. If it is strictly not allowed to \
            exceed the specified shot count, set this argument to False.
        qubit_mapping: If specified, indices of qubits in the circuit are remapped \
            before running it on the backend. It can be used when you want to use \
            specific backend qubits, e.g. those with high fidelity. \
            The mapping should be specified with "from" qubit \
            indices as keys and "to" qubit indices as values. For example, if \
            you want to map qubits 0, 1, 2, 3 to backend qubits as 0 → 4, 1 → 2, \
            2 → 5, 3 → 0, then the ``qubit_mapping`` should be \
            ``{0: 4, 1: 2, 2: 5, 3: 0}``.
        run_kwargs: Additional keyword arguments for \
            :meth:`braket.devices.Device.run` method.
    """

    def __init__(
        self,
        device: Device,
        circuit_converter: BraketCircuitConverter = convert_circuit,
        circuit_transpiler: Optional[CircuitTranspiler] = BraketSetTranspiler(),
        enable_shots_roundup: bool = True,
        qubit_mapping: Optional[Mapping[int, int]] = None,
        run_kwargs: Mapping[str, Any] = {},
        save_data_while_sampling: bool = False,
    ):
        self._device = device
        self._circuit_converter = circuit_converter

        self._qubit_mapping = None
        if qubit_mapping is not None:
            self._qubit_mapping = BackendQubitMapping(qubit_mapping)

        if circuit_transpiler is None:
            circuit_transpiler = BraketSetTranspiler()
        if isinstance(device, AwsDevice):
            circuit_transpiler = SequentialTranspiler(
                [circuit_transpiler, AwsDeviceTranspiler(device)]
            )
        if self._qubit_mapping:
            circuit_transpiler = SequentialTranspiler(
                [circuit_transpiler, self._qubit_mapping.circuit_transpiler]
            )
        self._circuit_transpiler = circuit_transpiler

        self._enable_shots_roundup = enable_shots_roundup
        self._run_kwargs = run_kwargs

        self._min_shots = 1
        self._max_shots: Optional[int] = None
        if isinstance(device, AwsDevice):
            min, max = device.properties.service.shotsRange
            if min > 0:
                self._min_shots = min
            if max > 0:
                self._max_shots = max

        # saving mode
        self._save_data_while_sampling = save_data_while_sampling
        self._saved_data: list[tuple[str, int, BraketSamplingJob]] = []

    @deprecated_shots_kwarg
    def sample(self, circuit: ImmutableQuantumCircuit, shots: int) -> SamplingJob:
        if not shots >= 1:
            raise ValueError("shots should be a positive integer.")
        if self._max_shots is not None and shots > self._max_shots:
            shot_dist = [self._max_shots] * (shots // self._max_shots)
            remaining = shots % self._max_shots
            if remaining > 0:
                if remaining >= self._min_shots:
                    shot_dist.append(remaining)
                elif self._enable_shots_roundup:
                    shot_dist.append(self._min_shots)
        else:
            if shots >= self._min_shots or self._enable_shots_roundup:
                shot_dist = [max(shots, self._min_shots)]
            else:
                raise ValueError(
                    f"shots is smaller than minimum shot count ({self._min_shots}) "
                    "supported by the device. Try larger shots or use "
                    "enable_shots_roundup=True when creating the backend."
                )

        braket_circuit = self._circuit_converter(circuit, self._circuit_transpiler)
        braket_jobs: list[BraketSamplingJob] = []
        try:
            for s in shot_dist:
                braket_task = self._device.run(
                    braket_circuit, shots=s, **self._run_kwargs
                )
                braket_sampling_job = BraketSamplingJob(braket_task)
                braket_jobs.append(braket_sampling_job)
                if self._save_data_while_sampling:
                    circuit_program = braket_circuit.to_ir().json()
                    self._saved_data.append((circuit_program, s, braket_sampling_job))

        except Exception as e:
            for j in braket_jobs:
                try:
                    j._braket_task.cancel()
                except Exception:
                    # Ignore cancel errors
                    pass
            raise BackendError("Braket Device.run failed") from e

        jobs: list[SamplingJob] = (
            [QubitMappedSamplingJob(job, self._qubit_mapping) for job in braket_jobs]
            if self._qubit_mapping is not None
            else cast(list[SamplingJob], braket_jobs)
        )

        if len(jobs) == 1:
            return jobs[0]
        else:
            return CompositeSamplingJob(jobs)

    @property
    def jobs(self) -> Sequence[BraketSavedDataSamplingJob]:
        """Convert saved data to a list of BraketSavedDataSamplingJob
        objects."""
        job_list = []
        for circuit_program_str, n_shots, braket_sampling_job in self._saved_data:
            result = braket_sampling_job._braket_task.result()
            counter = result.measurement_counts
            saved_sampling_result = BraketSavedDataSamplingResult(raw_data=counter)
            saved_sampling_job = BraketSavedDataSamplingJob(
                circuit_program_str=circuit_program_str,
                n_shots=n_shots,
                saved_result=saved_sampling_result,
            )
            job_list.append(saved_sampling_job)
        return job_list

    @property
    def jobs_json(self) -> str:
        """Encodes the list of BraketSavedDataSamplingJob objects to a json
        string."""
        return encode_saved_data_job_sequence_to_json(self.jobs)
