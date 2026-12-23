"""Rigol DG4000-series function generator as an RF source (``..scpi_generator``), and how to find one."""

from __future__ import annotations

from dataclasses import dataclass

from zlc_atom.devices import visa
from zlc_atom.devices.rf.scpi_generator import ScpiGeneratorConfig, ScpiGeneratorRfSource
from zlc_atom.devices.visa import PROBE_TIMEOUT_SECONDS, VisaResources, identity_fields


class RigolDg4000Config(ScpiGeneratorConfig):
    """Where one DG4000 is, and this bench's window on it."""


#: ``*IDN?`` answers ``manufacturer,model,serial,firmware``.  The driver is
#: written for the DG4000 series -- two channels, this SCPI vocabulary -- so
#: that is what it may claim to have found.
_IDENTITY_VENDOR = "RIGOL"
_IDENTITY_MODEL_PREFIX = "DG4"


def is_dg4000(identity: str) -> bool:
    """Whether this ``*IDN?`` answer is an instrument this driver can drive."""

    fields = identity_fields(identity)
    if len(fields) < 2:
        return False
    return (
        _IDENTITY_VENDOR in fields[0].upper()
        and fields[1].upper().startswith(_IDENTITY_MODEL_PREFIX)
    )


def _identity_serial(identity: str) -> str:
    fields = identity_fields(identity)
    return fields[2] if len(fields) > 2 else ""


@dataclass(frozen=True)
class Dg4000Sighting:
    """One instrument that answered, said what it was, and was let go."""

    resource: str
    identity: str

    @property
    def serial(self) -> str:
        return _identity_serial(self.identity)

    @property
    def model(self) -> str:
        fields = identity_fields(self.identity)
        return fields[1] if len(fields) > 1 else ""


def discover_dg4000(
    resources: VisaResources | None = None,
    *,
    timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
    excluded: frozenset[str] = frozenset(),
) -> tuple[Dg4000Sighting, ...]:
    """Every DG4000 attached to this machine, found by asking ``*IDN?``.

    A Lab Brick can be counted without being opened; a SCPI instrument
    cannot, so this opens and asks every listed resource in turn -- but
    none the apparatus binds (``excluded``).
    """

    return tuple(
        Dg4000Sighting(name, identity)
        for name, identity in visa.identify_resources(
            resources, timeout_seconds=timeout_seconds, excluded=excluded
        )
        if is_dg4000(identity)
    )


class RigolDg4000RfSource(ScpiGeneratorRfSource):
    #: Every DG4000 has two.
    CHANNELS = ("ch1", "ch2")
    FSK_NODE = "MOD:FSKey"
    LOAD_NODE = "IMPedance"

    def _ask_identity(self) -> str:
        identity = super()._ask_identity()
        if not is_dg4000(identity):
            raise RuntimeError(f"{self.config.resource} is no Rigol DG4000: it answered *IDN? with {identity!r}")
        return identity


__all__ = [
    "Dg4000Sighting",
    "PROBE_TIMEOUT_SECONDS",
    "RigolDg4000Config",
    "RigolDg4000RfSource",
    "discover_dg4000",
    "is_dg4000",
]
