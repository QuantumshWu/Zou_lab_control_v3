"""SUIN TFG2934A (300 MHz, four channels) as an RF source (``..scpi_generator``), and how to find one.

Where the commands come from: the TFG2900A user's guide leaves remote control
to the instrument's CD.  The spellings here are those of the PeakTech P 4046
Programmer's Guide (05/2023), a SUIN generator under another name -- its manual
lists the same built-in waveforms down to the misspellings (WiNaPulse,
SiPhaselCut, Tripagoda).  That guide is for two channels: ``:SOURce3``/``4`` and
``:OUTPut3``/``4`` continue its numbering.

Two of its rules shape this driver.  A frequency is always sent in plain hertz:
the instrument reads ``MHz`` as MILLIhertz (megahertz is ``MAHz``).  And every
command ends in a line feed alone.

A message takes it 0.30 s, whatever is in it (firmware V29.1.3.5 over USB-TMC,
measured 2026-12-25).  It answers a setting and its question in one,
``:SOURce2:FREQuency 1001;:SOURce2:FREQuency?``; two questions in one it does not.
"""

from __future__ import annotations

import logging

from zlc_atom.devices import visa
from zlc_atom.devices.rf.contract import FREQUENCY_FIELD
from zlc_atom.devices.rf.scpi_generator import ScpiGeneratorConfig, ScpiGeneratorRfSource
from zlc_atom.devices.visa import PROBE_TIMEOUT_SECONDS, VisaResources

_LOG = logging.getLogger(__name__)
_MODEL = "TFG2934"


class SuinTfg2934aConfig(ScpiGeneratorConfig):
    """Where one TFG2934A is, and this bench's window on it."""


def is_tfg2934a(identity: str) -> bool:
    """Whether this ``*IDN?`` answer names the instrument this driver drives."""

    return _MODEL in str(identity).upper()


def discover_tfg2934a(
    resources: VisaResources | None = None,
    *,
    timeout_seconds: float = PROBE_TIMEOUT_SECONDS,
    excluded: frozenset[str] = frozenset(),
) -> tuple[tuple[str, str], ...]:
    """(resource, ``*IDN?`` answer) of every TFG2934A attached to this machine and not bound (``excluded``)."""

    return tuple(
        (name, identity)
        for name, identity in visa.identify_resources(resources, timeout_seconds=timeout_seconds, excluded=excluded)
        if is_tfg2934a(identity)
    )


def _is_number(answer: str) -> bool:
    try:
        float(answer)
    except ValueError:
        return False
    return True


class SuinTfg2934aRfSource(ScpiGeneratorRfSource):
    CHANNELS = ("ch1", "ch2", "ch3", "ch4")
    FSK_NODE = "FSKey"
    LOAD_NODE = "LOAD"
    TERMINATION = "\n"
    SLOW = True
    #: User's guide 5.1.10: 10 Vpp up to 40 MHz, 5 to 100, 2 to 200, 1.5 to 300, into 50 ohm.
    AMPLITUDE_STEPS = (40e6, 100e6, 200e6, 300e6)

    def _ask_identity(self) -> str:
        """Its ``*IDN?``, or the address it was reached at: the guide does not list ``*IDN?``.

        An instrument that is not there at all fails on the first real query right after.
        """

        try:
            identity = self._link.query("*IDN?").strip()
        except Exception as error:  # noqa: BLE001 -- an unanswered question, not a failed open
            _LOG.info("it does not answer *IDN?: %s", error, extra={"device": self.config.resource})
            identity = ""
        return identity or self.config.resource

    def connected(self) -> bool:
        if self.identity != self.config.resource:
            return super().connected()
        # Any number passes for this answer, the late one of another question too.
        return self._link.answers(self._question("ch1", FREQUENCY_FIELD)[0], _is_number, telling=False)

    def device_info(self) -> dict[str, str]:
        if self.identity == self.config.resource:
            return {"resource": self.config.resource}
        return super().device_info()


__all__ = ["SuinTfg2934aConfig", "SuinTfg2934aRfSource", "discover_tfg2934a", "is_tfg2934a"]
