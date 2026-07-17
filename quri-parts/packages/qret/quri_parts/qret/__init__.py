"""QRET backend interop (:mod:`quri_parts.qret`)
================================================

Package root for the QRET (Qsub-to-RET) backend; re-exports the qsub-to-Module conversion
entry point and the surface-code topology-generation helpers.

Key classes / functions (for quick orientation):

- :func:`create_module_from_qsub_op` -- lower a qsub :class:`~Op` into a pyqret `Module`
- :data:`QRETInstrSet` -- primitive instruction set supported by the QRET IR
- :data:`QRETInstrBaseIds` -- base ids of the instructions in :data:`QRETInstrSet`
- :class:`TopologySpec` -- sizing parameters for a generated surface-code plane topology
- :func:`generate_plane_topology_yaml` -- render a plane topology as YAML text
- :func:`write_generated_topology` -- write a generated plane topology YAML to a file
"""

from quri_parts.qret.convert_qsub import (
    QRETInstrBaseIds,
    QRETInstrSet,
    create_module_from_qsub_op,
)
from quri_parts.qret.topology_utils import (
    TopologySpec,
    generate_plane_topology_yaml,
    write_generated_topology,
)

__all__ = [
    "QRETInstrBaseIds",
    "QRETInstrSet",
    "create_module_from_qsub_op",
    "TopologySpec",
    "generate_plane_topology_yaml",
    "write_generated_topology",
]
