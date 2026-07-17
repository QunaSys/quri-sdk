# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Braket device transpiler (:mod:`quri_parts.braket.backend.transpiler`)
=========================================================================

Provides a transpiler that adapts a circuit to the gate set actually
supported by a given Braket device, decomposing CZ and Identity gates when
the device's supported-operations list lacks them.

Key classes (for quick orientation):

- :class:`AwsDeviceTranspiler` -- conditionally decomposes CZ and Identity \
gates based on a ``braket.aws.AwsDevice``'s supported operations
"""

from braket.aws import AwsDevice

from quri_parts.circuit.transpile import (
    CircuitTranspiler,
    CZ2CNOTHTranspiler,
    Identity2RZTranspiler,
    SequentialTranspiler,
)


class AwsDeviceTranspiler(SequentialTranspiler):
    """CircuitTranspiler to convert a circuit configuration suitable for the
    AwsDevice.

    Args:
        device: Target AwsDevice Object.

    Note:
        This transpiler decomposes also CZ gates only if the device does not support
        CZ gates.
    """

    def __init__(self, device: AwsDevice):
        transpilers: list[CircuitTranspiler] = []
        device_action = device.properties.dict()["action"]
        if "braket.ir.jaqcd.program" in device_action.keys():
            device_operation = device_action["braket.ir.jaqcd.program"][
                "supportedOperations"
            ]
        else:
            device_operation = device_action["braket.ir.openqasm.program"][
                "supportedOperations"
            ]

        if "cz" not in device_operation:
            transpilers.append(CZ2CNOTHTranspiler())
        if "i" not in device_operation:
            transpilers.append(Identity2RZTranspiler())
        super().__init__(transpilers)
