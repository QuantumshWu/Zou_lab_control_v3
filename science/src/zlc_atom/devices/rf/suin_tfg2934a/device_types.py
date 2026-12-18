"""The SUIN TFG2934A this bench can install, and how to find one."""

from __future__ import annotations

from typing import Any, Mapping

from zlc_atom.devices import discovered, underscored
from zlc_atom.devices.rf.scpi_generator import SCPI_GENERATOR_SCHEMA
from zlc_atom.devices.visa import identity_fields
from zlc_plugin import DeviceType, PhysicalOutput

from .source import SuinTfg2934aConfig, SuinTfg2934aRfSource


def _factory(key: str, values: Mapping[str, Any]) -> SuinTfg2934aRfSource:
    return SuinTfg2934aRfSource(SuinTfg2934aConfig.from_values(values))


def _discover(excluded: frozenset[str] = frozenset()) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...]]:
    """Every TFG2934A that names itself, by its serial when it gives one, else by its address."""

    from .source import discover_tfg2934a

    found = []
    for resource, identity in discover_tfg2934a(excluded=excluded):
        fields = identity_fields(identity)
        serial = fields[2] if len(fields) > 2 else ""
        found.append(discovered(f"tfg2934a_{underscored(serial or resource)}",
                                SCPI_GENERATOR_SCHEMA.project_values({"resource": resource})))
    return tuple(found), ()


DEVICE_TYPES = (
    DeviceType(
        "rf.suin_tfg2934a",
        "rf",
        SCPI_GENERATOR_SCHEMA,
        ("rf.source",),
        factory=_factory,
        identity="visa:{resource}",
        resources=("visa:{resource}",),
        label="SUIN TFG2934A",
        description=(
            "SUIN TFG2934A four-channel 300 MHz generator as an RF source over VISA SCPI: per channel "
            "frequency, power (dBm, Vpp, Vrms, W through its load), output and FSK hop "
            "frequency, each written then read back, inside the bench's policy window. Set every "
            "channel's Load to 50 ohm on the instrument: a High-Z load has no power."
        ),
        # Stop all turns each channel's output off (RfSourceBase.make_safe).
        physical_outputs=(PhysicalOutput("rf"),),
        discover=_discover,
    ),
)

__all__ = ["DEVICE_TYPES"]
