"""A bench function generator as an RF source, over SCPI: what every such driver shares.

The generators this bench has had (Rigol DG4000, SUIN TFG2900A) speak one
SCPI dialect for frequency, amplitude, amplitude unit, output and FSK; a
concrete driver states its channels and the few nodes its series spells its
own way (``ScpiGeneratorRfSource``'s class attributes).

The instrument speaks SCPI text over VISA (USB-TMC or LAN), and the driver
is written against a small link (``visa.ScpiLink``) so the transport is the
ONLY thing a test or a virtual bench has to stand in for -- the SCPI
vocabulary, the read-back discipline and the bound checks are all exercised
as shipped.

One message takes a DG4000 about 5 ms and a TFG2900A about 300 ms, whatever is
in it.  So the driver asks for what it does not know and no more.  With a series
that takes that long (``SLOW``) a setting and the question that reads it back are
one message (``_set``), and what it said before is not asked again to be sure of it.

Carrier and FSK hop frequencies are written and read in hertz; power's
canonical unit is dBm.  Connecting and explicit Refresh read what each channel
is set to: its frequencies, its amplitude with the unit, load and waveform it
is stated in, its output.  Apply uses those facts, writes the selected
quantity, and returns the instrument's actual readback.  External front-panel
changes are adopted by Refresh, not by probing the whole instrument before
every scan point.  A frequency's range is the waveform's, one for every
channel and for the FSK hop (both series' guides), asked once.

Explicit selected-unit Apply uses ``tune_in_unit``: it selects the channel's
native amplitude unit only when needed and writes volts directly. A raw
``read_tunable_in_unit`` snapshot lets Scan restore both number and unit.

Frequency-dependent amplitude limits and current become unknown after a
frequency write -- where the series' guide says which frequencies its largest
amplitude changes at (``AMPLITUDE_STEPS``), after one past any of those. They
are read again when the knobs are next shown; the driver does not undo a
requested frequency to counter the instrument's own amplitude limiting.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Sequence

from zlc_atom.devices.rf.contract import (
    FREQUENCY_FIELD,
    OUTPUT_FIELD,
    POWER_FIELD,
    PowerUndefined,
    WINDOW_AUTHORING_FIELDS,
    WINDOW_FIELDS,
    RfSourceBase,
    channel_field,
    validate_window_values,
)
from zlc_atom.devices import visa
from zlc_atom.devices.visa import ScpiLink, VisaScpiLink
from zlc_atom.authoring import AuthoringField, AuthoringSchema, TunableField
from zlc_data.units import DEFAULT_UNITS
from zlc_plugin.link import not_after_stop
from zlc_plugin.tunable import convert_tunable_field

_LOG = logging.getLogger(__name__)


#: Bounds are optional bench policy, not instrument facts.  Omitting an edge
#: means no policy limit on that side; it can still be set or cleared later in
#: Device Control through the same shared RF contract.
SCPI_GENERATOR_SCHEMA = AuthoringSchema(
    (
        AuthoringField(
            "resource",
            "str",
            "VISA resource",
            "",
            required=True,
        ),
        AuthoringField(
            "timeout_seconds",
            "float",
            "VISA timeout (s)",
            5.0,
            minimum=0.1,
            unit="s",
        ),
        *WINDOW_AUTHORING_FIELDS,
    ),
    validator=validate_window_values,
)


@dataclass(frozen=True)
class ScpiGeneratorConfig:
    """Where the instrument is and any policy window this bench imposes.

    Every edge is optional.  ``None`` delegates only to the instrument's own
    physical limits; setting an edge adds a bench policy limit and also gives
    the scan authoring surface that side of its finite range.
    """

    resource: str
    frequency_low_hz: float | None = None
    frequency_high_hz: float | None = None
    power_low_dbm: float | None = None
    power_high_dbm: float | None = None
    timeout_seconds: float = 5.0

    @classmethod
    def from_values(cls, values: Mapping[str, Any]) -> ScpiGeneratorConfig:
        """The config a row's authored values (``SCPI_GENERATOR_SCHEMA``) name."""

        return cls(
            resource=str(values["resource"]),
            timeout_seconds=float(values["timeout_seconds"]),
            frequency_low_hz=values["frequency_low_hz"],
            frequency_high_hz=values["frequency_high_hz"],
            power_low_dbm=values["power_low_dbm"],
            power_high_dbm=values["power_high_dbm"],
        )


#: The output frequency used while ordinary FSK is active.  It is not part of
#: the generic RF contract: a Lab Brick has no such register.
_FSK_HOP_FREQUENCY_FIELD = "fsk_hop_frequency"
#: The three amplitude units a channel can be displaying, and the shared registry's spelling of each.
_DBM = "DBM"
_VRMS = "VRMS"
_VPP = "VPP"
_SYMBOLS = {_DBM: "dBm", _VPP: "Vpp", _VRMS: "Vrms"}
#: What a channel states an amplitude in; what it says of its own: that and the number; and between
#: what numbers it can be set.
_STATED_IN = ("unit", "load", "waveform")
_AMPLITUDE = (*_STATED_IN, "current")
_AMPLITUDE_LIMITS = ("minimum", "maximum")
_NUMBERS = ("current", *_AMPLITUDE_LIMITS)
#: The edges of the frequencies its waveform can be played at.
_FREQUENCY_LIMITS = ("lowest", "highest")
#: How long the load and waveform a slow instrument said a channel has are taken for the ones it has when
#: a power is set through them.
_LOAD_STANDS_SECONDS = 10.0
#: One milliwatt, the reference the "dB" in dBm is measured from.
_MILLIWATT = 1e-3
#: The one waveform whose peak-to-peak/RMS ratio (2*sqrt(2)) this driver
#: knows; ``:FUNCtion?`` answers it as SIN (or its long form).
_SINE = "SIN"
_SINES = (_SINE, "SINE", "SINUSOID")
_SINE_VPP_PER_VRMS = 2.0 * math.sqrt(2.0)
#: The instrument spells high-Z as this out-of-range ohm count.
_HIGH_Z_OHMS = 1e6
#: The output impedance of these generators. Set to high-Z they state the open-circuit
#: voltage, twice what this same setting puts on a matched load.
_OUTPUT_OHMS = 50.0


def _unit_said(channel: str, answer: str) -> str:
    for unit in (_DBM, _VRMS, _VPP):
        if answer.upper().startswith(unit):
            return unit
    raise RuntimeError(
        f"channel {channel} answered its amplitude unit as {answer!r}, "
        f"which is none of {_DBM}, {_VRMS} or {_VPP}"
    )


def _ohms_said(channel: str, answer: str) -> float:
    """The load this channel is set to drive, in ohms (inf for high-Z)."""

    if answer.upper().startswith("INF"):
        return math.inf
    ohms = float(answer)
    # The instrument spells high-Z as its own out-of-range number.
    if not math.isfinite(ohms) or ohms >= _HIGH_Z_OHMS:
        return math.inf
    if ohms <= 0.0:
        raise RuntimeError(f"channel {channel} reports a load of {ohms!r} ohms")
    return ohms


def _switch_said(channel: str, answer: str) -> bool:
    on = {"ON": True, "1": True, "OFF": False, "0": False}.get(answer.upper())
    if on is None:
        raise RuntimeError(f"channel {channel} answered its output as {answer!r}, which is neither on nor off")
    return on


def _waveform_said(answer: str) -> str:
    waveform = answer.upper()
    return _SINE if waveform in _SINES else waveform


def _resolved(asked: float, unit: str) -> float:
    """How far from an amplitude that was set its reading may lie: these generators resolve 1 mVpp or
    three digits (a TFG2900A)."""

    return 0.1 if unit == _DBM else max(1e-3, 0.01 * abs(asked))


def _shifted(values: Sequence[float], source: str, target: str) -> list[float]:
    """The numbers in another prefix of their unit."""

    return [float(value) for value in DEFAULT_UNITS.convert_decimals(values, source, target)]


class ScpiGeneratorRfSource(RfSourceBase):
    """One SCPI function generator; a concrete driver states what its series spells its own way."""

    #: ch1 -> :SOURce1/:OUTPut1.  The channel NAMES are field-name prefixes
    #: (ch1_frequency), the numbers are SCPI's.  A fact about the series, so
    #: it is not authored: one instrument is one installed instance.
    CHANNELS: tuple[str, ...]
    #: The FSK node under ``:SOURce<n>``, and the load node under ``:OUTPut<n>``.
    FSK_NODE: str
    LOAD_NODE: str
    #: What ends a command and its answer; None leaves VISA's own.
    TERMINATION: str | None = None
    #: Whether a message takes this series so long that they are counted: what it said stands until a
    #: Refresh, whatever is changed at its panel meanwhile.
    SLOW = False
    #: The frequencies, in hertz, its guide has the largest amplitude change at; None: any other
    #: frequency may limit the amplitude.
    AMPLITUDE_STEPS: tuple[float, ...] | None = None

    #: A function generator's amplitude is read as a voltage swing.
    POWER_DISPLAY_UNIT = "Vpp"
    FREQUENCIES = {
        **RfSourceBase.FREQUENCIES,
        _FSK_HOP_FREQUENCY_FIELD: (
            "FSK hop frequency",
            "The alternate output frequency used by FSK; setting it does not select or enable FSK.",
        ),
    }

    def __init__(self, config: ScpiGeneratorConfig, *, link: ScpiLink | None = None) -> None:
        self.config = config
        # The authored half first, with nothing open: a window that cannot
        # be honoured is refused before a VISA session exists to leak.
        super().__init__(
            channels=self.CHANNELS,
            frequency_low_hz=config.frequency_low_hz,
            frequency_high_hz=config.frequency_high_hz,
            power_low_dbm=config.power_low_dbm,
            power_high_dbm=config.power_high_dbm,
        )
        #: What each channel last said of its amplitude (``_STATED_IN``, ``_NUMBERS``); a fact that is not
        #: there is not known now.
        self._amplitudes: dict[str, dict[str, Any]] = {channel: {} for channel in self._channels}
        #: The number each channel's amplitude was when it stopped being known.
        self._amplitudes_before: dict[str, float] = {}
        #: When a channel last said a fact of its amplitude (monotonic seconds).
        self._said_at: dict[tuple[str, str], float] = {}
        #: waveform -> the lowest and highest frequency it is played at.
        self._frequency_limits: dict[str, tuple[float, float]] = {}
        #: The knobs (channel, fact) seen to be set by a message that also reads them back, and the facts
        #: that are set and asked apart, one having failed to be (``_set``).
        self._read_back: set[tuple[str, str]] = set()
        self._apart: set[str] = set()
        #: What one message takes, as its ``*IDN?`` did.
        self._message_seconds = 0.0
        self._link = link if link is not None else VisaScpiLink(
            config.resource, timeout_seconds=config.timeout_seconds, termination=self.TERMINATION
        )
        # From here on the session is this object's to close: a failure
        # before the constructor returns has no other owner to hand it to.
        try:
            began = time.perf_counter()
            self._identity = self._ask_identity()
            self._message_seconds = time.perf_counter() - began
            self._attach(self._identity)
        except BaseException as error:
            try:
                self._link.close()
            except BaseException as close_error:
                error.add_note(
                    "closing the VISA session also reported: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise

    def _ask_identity(self) -> str:
        identity = self._link.query("*IDN?").strip()
        if not identity:
            raise RuntimeError("the instrument answered *IDN? with nothing")
        return identity

    def device_info(self) -> dict[str, str]:
        """What the generator said of itself when it opened (its ``*IDN?``)."""

        return visa.idn_device_info(self.identity, self.config.resource)

    def connected(self) -> bool:
        """Whether the instrument answers on this session (``zlc_plugin.link``)."""

        return self._link.answers("*IDN?", lambda answer: answer == self.identity)

    @staticmethod
    def _source(channel: str) -> str:
        return f":SOURce{channel[2:]}"

    @staticmethod
    def _output(channel: str) -> str:
        return f":OUTPut{channel[2:]}"

    # -------------------------------------------------------------- questions
    def _node(self, channel: str, kind: str) -> str:
        """The node of one of a channel's knobs."""

        source = self._source(channel)
        return {
            FREQUENCY_FIELD: f"{source}:FREQuency",
            _FSK_HOP_FREQUENCY_FIELD: f"{source}:{self.FSK_NODE}:FREQuency",
            POWER_FIELD: f"{source}:VOLTage",
            OUTPUT_FIELD: self._output(channel),
        }[kind]

    def _question(self, channel: str, fact: str) -> tuple[str, Callable[[str], Any]]:
        """How a fact of a channel is asked for, and what an answer says."""

        amplitude = self._node(channel, POWER_FIELD)
        if fact in self.FREQUENCIES:
            return f"{self._node(channel, fact)}?", float
        return {
            "lowest": (f"{self._node(channel, FREQUENCY_FIELD)}? MINimum", float),
            "highest": (f"{self._node(channel, FREQUENCY_FIELD)}? MAXimum", float),
            "unit": (f"{amplitude}:UNIT?", partial(_unit_said, channel)),
            "load": (f"{self._output(channel)}:{self.LOAD_NODE}?", partial(_ohms_said, channel)),
            "waveform": (f"{self._source(channel)}:FUNCtion?", _waveform_said),
            "current": (f"{amplitude}?", float),
            "minimum": (f"{amplitude}? MINimum", float),
            "maximum": (f"{amplitude}? MAXimum", float),
            OUTPUT_FIELD: (f"{self._node(channel, OUTPUT_FIELD)}?", partial(_switch_said, channel)),
        }[fact]

    def _ask_one(self, channel: str, fact: str, after: str = "", *, patience: float | None = None) -> Any:
        """What the instrument says of a channel's fact, asked in the message of the command it comes
        ``after``, if any.  Both start at the root (``:``), as a part that follows a ``;`` must."""

        question, read = self._question(channel, fact)
        return read(self._link.query(f"{after};{question}" if after else question, patience=patience).strip())

    def _patience(self, answered: bool) -> float | None:
        """How long to wait for the answer to a message of a kind that this instrument has ``answered``
        before (the session's own time-out), or may never."""

        return None if answered else min(visa.PROBE_TIMEOUT_SECONDS, max(0.5, 2.5 * self._message_seconds))

    def _set(self, channel: str, fact: str, command: str, asked: float, resolved: float, before: float | None) -> Any:
        """``command`` sent, and what the instrument then says of the ``fact`` it sets to ``asked``; it last
        said ``before`` (None: that is not known).

        A slow one is told and asked in one message, as the guide joins them (1.3).  Its answer is taken
        where it is within ``resolved`` of what was asked; but one that is still ``before``, though another
        was asked, only of a knob already seen to change this way.  Any other answer may be a limit of the
        instrument's, or a setting it never made: it is then told and asked apart as well.  Where that is
        answered otherwise, or a first try was not answered, this fact is told and asked apart from then on.
        """

        said = failed = None
        if self.SLOW and fact not in self._apart:
            seen = (channel, fact) in self._read_back
            try:
                said = self._ask_one(channel, fact, command, patience=self._patience(seen))
            except Exception as error:  # noqa: BLE001 -- told and asked apart, which says what is wrong
                if not self.connected():
                    raise
                failed = f"not answered ({type(error).__name__}: {error})"
                if not seen:
                    self._apart.add(fact)
            else:
                if abs(said - asked) <= resolved and (seen or said == asked or said != before):
                    if before not in (None, said):
                        self._read_back.add((channel, fact))
                    return said
            not_after_stop()
        # The command states a whole setting: one that already arrived is sent as it was.
        self._link.write(command)
        alone = self._ask_one(channel, fact)
        if said not in (None, alone):
            failed = f"answered with {said!r}, and apart with {alone!r}"
            self._apart.add(fact)
        if failed:
            _LOG.info("%s and its readback in one message were %s; sent apart%s", command, failed,
                      " from here on" if fact in self._apart else "", extra={"device": self.identity})
        return alone

    # -------------------------------------------------------------- readings
    def _learn(self, facts: Sequence[tuple[str, str]]) -> None:
        """Ask for ``facts`` and keep what each channel says."""

        asked, began = self._made_safe, time.monotonic()
        said = {(channel, fact): self._ask_one(channel, fact) for channel, fact in facts}
        self._said_at.update(dict.fromkeys(said, began))
        #: channel -> what of its amplitude is not known any more by what it said of the rest.
        moved: dict[str, tuple[str, ...]] = {}
        for (channel, fact), value in said.items():
            if fact in _FREQUENCY_LIMITS:
                continue
            if fact in (*_STATED_IN, *_NUMBERS):
                held = self._amplitudes[channel]
                if fact in _STATED_IN and held.get(fact, value) != value:
                    moved[channel] = _NUMBERS
                held[fact] = value
                continue
            before = self._current_values.get(channel_field(channel, fact), value)
            if fact in self.FREQUENCIES and before != value:
                moved[channel] = moved.get(channel) or self._limited_by(before, value)
            self._keep(channel, fact, value, asked)
        for channel, held in self._amplitudes.items():
            if (channel, "lowest") in said:
                self._frequency_limits[held["waveform"]] = (said[channel, "lowest"], said[channel, "highest"])
            # An amplitude and its limits follow what they are stated in and the channel's frequencies.
            self._forget(channel, *(fact for fact in moved.get(channel, ()) if (channel, fact) not in said))
            if ((channel, "current") in said and (channel, "unit") not in said
                    and held["current"] != self._amplitudes_before.get(channel, held["current"])):
                # Another number than it was: the instrument limited it, or states it in something else since,
                # and with it the edges that were not asked now.
                self._forget(channel, *_STATED_IN, *(edge for edge in _AMPLITUDE_LIMITS if (channel, edge) not in said))
            if any((channel, fact) in said for fact in _AMPLITUDE) and all(fact in held for fact in _AMPLITUDE):
                self._keep(channel, POWER_FIELD, self._power_or_none(channel, held["current"], held["unit"]), asked)

    def _forget(self, channel: str, *facts: str) -> None:
        """These facts of a channel's amplitude are not known from here on."""

        held = self._amplitudes[channel]
        if "current" in facts:
            self._current_values.pop(channel_field(channel, POWER_FIELD), None)
            if "current" in held:
                self._amplitudes_before[channel] = held["current"]
        for fact in facts:
            held.pop(fact, None)

    def _limited_by(self, before: float | None, after: float) -> tuple[str, ...]:
        """What of a channel's amplitude is not known any more when a frequency of its goes from ``before``
        (None: not known) to ``after``: the instrument may limit it there, and gives it another range."""

        if self.AMPLITUDE_STEPS is None:
            return _NUMBERS
        if before is None or any(min(before, after) <= step <= max(before, after) for step in self.AMPLITUDE_STEPS):
            return "current", "maximum"  # the least is the same at every frequency
        return ()

    def _read(self, knobs: Sequence[tuple[str, str]], *, limits: bool = False) -> None:
        amplitude = (*_STATED_IN, *_NUMBERS) if limits else _AMPLITUDE
        self._learn([(channel, fact) for channel, kind in knobs
                     for fact in (amplitude if kind == POWER_FIELD else (kind,))])

    def _unknown(self, *, limits: bool) -> list[tuple[str, str]]:
        """What this session does not know now of its knobs and, with ``limits``, of what bounds them.

        A number is asked with what it is stated in -- an amplitude with its unit, load and waveform, a
        waveform's frequencies with the waveform: any of these may have been changed at the panel since
        it was read.  A slow instrument is asked an amplitude alone, and those only where it is not the
        one it was (``_learn``).
        """

        unknown = []
        waveforms = set(self._frequency_limits)
        for channel in self._channels:
            held = self._amplitudes[channel]
            facts = [kind for kind in (*self.FREQUENCIES, OUTPUT_FIELD)
                     if channel_field(channel, kind) not in self._current_values]
            numbers = [fact for fact in (_NUMBERS if limits else ("current",)) if fact not in held]
            edges = _FREQUENCY_LIMITS if limits and held.get("waveform") not in (None, *waveforms) else ()
            if edges:
                waveforms.add(held["waveform"])
            again = _STATED_IN if numbers and not self.SLOW else ("waveform",) if edges else ()
            facts += [fact for fact in _STATED_IN if fact not in held or fact in again]
            unknown += [(channel, fact) for fact in (*facts, *numbers, *edges)]
        return unknown

    def _fill(self, *, limits: bool) -> None:
        # Again where the first answers are what tell what else to ask for.
        while unknown := self._unknown(limits=limits):
            self._learn(unknown)

    def refresh_tunable_fields(self, within: float | None = None) -> tuple[TunableField, ...]:
        """The knobs, everything about them read from the instrument again; or, of a slow one that takes
        longer than ``within`` seconds for that, as this session last read or set them."""

        with self._condition:
            if self.SLOW and within is not None and self._reading_seconds >= within:
                return self.tunable_fields()
            return super().refresh_tunable_fields()

    def _limits(self, channel: str, kind: str) -> tuple[float, float] | None:
        held = self._amplitudes[channel]
        if kind == POWER_FIELD:
            if any(edge not in held for edge in _AMPLITUDE_LIMITS):
                return None
            edges = [self._power_or_none(channel, held[edge], held["unit"]) for edge in _AMPLITUDE_LIMITS]
            return None if None in edges else (min(edges), max(edges))
        if self._stated_in(channel)["waveform"] not in self._frequency_limits:
            self._learn([(channel, fact) for fact in ("waveform", *_FREQUENCY_LIMITS)])
        return self._frequency_limits[held["waveform"]]

    # -------------------------------------------------------------- writes
    def _resolve_tune(self, name: str, value: Any, *, unit: str = "") -> Any:
        routed = self._routing.get(str(name))
        with self._condition:
            if routed is None or routed[1] != POWER_FIELD:
                return super()._resolve_tune(name, value, unit=unit)
            through_the_load = (self._native_unit(unit or "dBm") not in (_VPP, _VRMS)
                                or any(edge is not None for edge in self._power_bounds))
            if through_the_load:
                # Set, or held to the bench's window, through the channel's load and waveform: those it has
                # now.  By a load changed at the panel since it was read, it would be another power.
                self._say_again(routed[0], *(("load", "waveform") if self.SLOW else _STATED_IN))
            effective = super()._resolve_tune(name, value, unit=unit)
            if not (through_the_load or self.SLOW):
                # A voltage goes out as it was given, whatever the load; what it is in dBm is read, with
                # the load, when that is asked for.
                self._forget(routed[0], "current")
            return effective

    def _say_again(self, channel: str, *facts: str) -> None:
        """What a channel's amplitude is stated in, asked again; a slow instrument that said it moments
        ago is taken at its word, or a scan would ask at every point."""

        since = time.monotonic() - _LOAD_STANDS_SECONDS
        asked = [(channel, fact) for fact in facts
                 if not self.SLOW or self._said_at.get((channel, fact), -math.inf) < since]
        if asked:
            self._learn(asked)

    def _write_frequency(self, channel: str, kind: str, value_hz: float, before: float | None) -> float:
        self._forget(channel, *self._limited_by(before, value_hz))
        return self._set(channel, kind, f"{self._node(channel, kind)} {value_hz:.17g}",
                         value_hz, 1e-6 * max(1.0, value_hz), before)

    def _write_output(self, channel: str, enabled: bool) -> bool:
        return self._set(channel, OUTPUT_FIELD, f"{self._node(channel, OUTPUT_FIELD)} {'ON' if enabled else 'OFF'}",
                         enabled, 0.0, self._current_values.get(channel_field(channel, OUTPUT_FIELD)))

    def _all_off(self) -> dict[str, bool | Exception]:
        """Every channel told first -- a slow instrument in one message, and in one each where that did not
        do -- and only then asked, with nothing of another caller's in between; one by one where that did
        not end with all of them off."""

        off = [f"{self._node(channel, OUTPUT_FIELD)} OFF" for channel in self._channels]
        with self._link.turns:
            for messages in ([";".join(off)], off) if self.SLOW else (off,):
                try:
                    for message in messages:
                        self._link.write(message)
                    if not any(self._ask_one(channel, OUTPUT_FIELD) for channel in self._channels):
                        return dict.fromkeys(self._channels, False)
                except Exception:  # noqa: BLE001 -- said by the channel it is, below
                    if not self.connected():
                        raise
            return super()._all_off()

    def _write_power(self, channel: str, value_dbm: float) -> float:
        target = _SYMBOLS[self._stated_in(channel)["unit"]]
        amplitude = self._convert_amplitude(channel, value_dbm, "dBm", target)
        actual = self._write_power_in_unit(channel, amplitude, target)
        return self._convert_amplitude(channel, actual, target, "dBm")

    def _stated_in(self, channel: str) -> dict[str, Any]:
        """What the channel says of its amplitude, its unit, load and waveform known."""

        held = self._amplitudes[channel]
        unknown = [(channel, fact) for fact in _STATED_IN if fact not in held]
        if unknown:
            self._learn(unknown)
        return held

    @staticmethod
    def _native_unit(unit: str) -> str | None:
        """The amplitude unit of the instrument's that ``unit`` is a spelling of."""

        family, _prefix = DEFAULT_UNITS.family_and_prefix(unit)
        return next((native for native, symbol in _SYMBOLS.items() if symbol == family.symbol), None)

    def _check_policy_units(self, name: str, *units: str) -> None:
        policy_unit = next((unit for field, _label, unit, _config_name in WINDOW_FIELDS if field == name), None)
        if policy_unit is None or DEFAULT_UNITS.resolve(policy_unit).dimension != "power":
            return
        if any(unit and self._native_unit(unit) in (_VPP, _VRMS) for unit in units):
            raise ValueError(
                f"{name}: shared power policy has no single channel load; use dBm or W/mW, not voltage units"
            )

    def _convert_amplitude(self, channel: str, value: float, source: str, target: str) -> float:
        return self._convert_amplitudes(channel, (value,), source, target)[0]

    def _convert_amplitudes(self, channel: str, values: Sequence[float], source: str, target: str) -> list[float]:
        """Convert with the channel's load/waveform; prefixes never visit dBm."""
        source_native, target_native = self._native_unit(source), self._native_unit(target)
        if source == target or not values:
            return [float(value) for value in values]
        source_family, _ = DEFAULT_UNITS.family_and_prefix(source)
        target_family, _ = DEFAULT_UNITS.family_and_prefix(target)
        if source_family == target_family:
            return _shifted(values, source, target)
        if source_native is None:
            return self._convert_amplitudes(channel, DEFAULT_UNITS.convert(values, source, "dBm").tolist(), "dBm", target)
        if target_native is None:
            return DEFAULT_UNITS.convert(self._convert_amplitudes(channel, values, source, "dBm"), "dBm", target).tolist()
        raw = _shifted(values, source, _SYMBOLS[source_native])
        if source_native == _DBM:
            raw = [self._volts_from_dbm(channel, value, target_native) for value in raw]
        elif target_native == _DBM:
            raw = [self._dbm_from_volts(channel, value, source_native) for value in raw]
        elif source_native == _VPP:
            raw = [value / self._vpp_per_vrms(channel) for value in raw]
        else:
            raw = [value * self._vpp_per_vrms(channel) for value in raw]
        return _shifted(raw, _SYMBOLS[target_native], target)

    def convert_tunable_value(
        self, name: str, value: float | tuple | list, source_unit: str, target_unit: str
    ) -> float | tuple[float, ...]:
        """Read-only conversion through the same channel facts used by Apply."""
        routed = self._routing.get(str(name))
        if routed is None and str(name) not in {field[0] for field in WINDOW_FIELDS}:
            raise ValueError(f"device has no tunable field {name!r}")
        self._check_policy_units(str(name), source_unit, target_unit)
        several = isinstance(value, (tuple, list))
        values = value if several else (value,)
        with self._condition:
            if routed is not None and routed[1] == POWER_FIELD:
                converted = self._convert_amplitudes(routed[0], values, source_unit, target_unit)
            else:
                converted = _shifted(values, source_unit, target_unit)
        return tuple(converted) if several else converted[0]

    def read_tunable_in_unit(self, name: str, unit: str = "") -> TunableField:
        """Read a selected-unit view, retaining raw standing-unit readback."""
        routed = self._routing.get(str(name))
        self._check_policy_units(str(name), unit)
        with self._condition:
            if routed is None or routed[1] != POWER_FIELD:
                field = next((item for item in self.tunable_fields() if item.metadata.name == name), None)
                if field is None:
                    raise ValueError(f"device has no tunable field {name!r}")
                return convert_tunable_field(field, unit)
            channel = routed[0]
            held = self._stated_in(channel)
            standing_unit = _SYMBOLS[held["unit"]]
            target = unit or standing_unit
            raw = held.get("current")
            current = (raw if raw is None or target == standing_unit
                       else self._convert_amplitude(channel, raw, standing_unit, target))
            limits = None if any(edge not in held for edge in _AMPLITUDE_LIMITS) else self._instrument_limits(tuple(
                self._convert_amplitudes(channel, [held[edge] for edge in _AMPLITUDE_LIMITS], standing_unit, target)
            ), name=str(name), unit=target)
            edges = iter(self._convert_amplitudes(channel, [edge for edge in self._power_bounds if edge is not None], "dBm", target))
            policy = tuple(None if edge is None else next(edges) for edge in self._power_bounds)
            low, high = (policy if limits is None else
                         self._effective_range(policy, limits, name=str(name), unit=target))
            return TunableField(
                AuthoringField(str(name), "float", f"{self._channel_label(channel)}Power", None,
                               minimum=low, maximum=high, unit=target, display_unit=self.POWER_DISPLAY_UNIT),
                current, True, (str(name),), device_limits=limits,
            )

    def tune_in_unit(self, name: str, value: float, unit: str) -> float:
        routed = self._routing.get(str(name))
        if not unit or value is None:
            return self.tune(name, value)
        self._check_policy_units(str(name), unit)
        if routed is not None and routed[1] == POWER_FIELD:
            return self._tune_logged(name, value, unit=unit)
        native = self._unit_of(str(name)) or "1"
        if unit == native:
            return self.tune(name, value)
        requested = float(DEFAULT_UNITS.convert_decimal(value, unit, native))
        actual = self.tune(name, requested)
        return float(DEFAULT_UNITS.convert_decimal(actual, native, unit))

    def _write_power_in_unit(self, channel: str, value: float, unit: str) -> float:
        native = self._native_unit(unit)
        held = self._stated_in(channel)
        standing = held["unit"]
        if native is None or (native == _DBM != standing and math.isinf(held["load"])):
            # W/mW are no display mode of these generators, nor is dBm at a
            # high-Z load. Keep its mode and use the existing canonical
            # boundary, with this driver's load conversion.
            actual = self._write_power(channel, float(DEFAULT_UNITS.convert(value, unit, "dBm")))
            return float(DEFAULT_UNITS.convert(actual, "dBm", unit))
        node = self._node(channel, POWER_FIELD)
        requested = float(DEFAULT_UNITS.convert_decimal(value, unit, _SYMBOLS[native]))
        resolved = _resolved(requested, native)
        before = held.get("current")
        try:
            if native != standing:
                self._link.write(f"{node}:UNIT {native}")
            actual = self._set(channel, "current", f"{node} {requested:.17g}{native}", requested, resolved,
                               before if native == standing else None)
        except BaseException as error:
            # Control Apply also owns a complete command: a failed write
            # must not leave its temporary unit behind. Restore raw numbers,
            # never a dBm round trip, and preserve both failures if it cannot.
            self._forget(channel, *_STATED_IN, *_NUMBERS)
            if self.connected():
                for command in (*([f"{node}:UNIT {standing}"] if native != standing else []),
                                *([] if before is None else [f"{node} {before:.17g}{standing}"])):
                    try:
                        self._link.write(command)
                    except BaseException as restore_error:
                        error.add_note(f"restoring channel {channel} also failed: {restore_error}")
            raise
        if native != standing:
            try:
                held.update({edge: self._convert_amplitude(channel, held[edge], _SYMBOLS[standing], _SYMBOLS[native])
                             for edge in _AMPLITUDE_LIMITS if edge in held})
            except PowerUndefined:
                self._forget(channel, *_AMPLITUDE_LIMITS)
        held.update(unit=native, current=actual)
        if self.SLOW and abs(actual - requested) > resolved:
            # The instrument limited it, or was given another unit at the panel: whose number is this.
            self._said_at.pop((channel, "unit"), None)
            self._say_again(channel, *_STATED_IN)
            held["current"] = actual
        return self._convert_amplitude(channel, actual, _SYMBOLS[held["unit"]], unit)

    def _power_or_none(self, channel: str, amplitude: float, unit: str) -> float | None:
        """``amplitude`` in dBm, or None when it states no power."""

        if unit == _DBM:
            return amplitude
        try:
            return self._dbm_from_volts(channel, amplitude, unit)
        except PowerUndefined:
            return None

    # ---------------------------------------------- the channel's own units
    def _power_ohms(self, channel: str) -> float:
        """The R of P = Vrms^2 / R for the voltage this channel states.

        Into a stated load, that load. At high-Z the stated voltage is the
        open-circuit one, and the channel's power is what it delivers into a
        matched load, (V/2)^2 / R_out: the same output has the same dBm
        whichever load the channel is set to state its volts for.
        """

        load = float(self._stated_in(channel)["load"])
        return 4.0 * _OUTPUT_OHMS if math.isinf(load) else load

    def _vpp_per_vrms(self, channel: str) -> float:
        """The channel's peak-to-peak/RMS ratio, which is its waveform's.

        Refreshed with the unit/load: only a sine's ratio is known here; a square wave's
        depends on its duty cycle, a ramp's on its symmetry, and reading
        either through the sine ratio would state a power the channel is
        not delivering (3 dB off for a symmetric square wave).
        """

        answer = str(self._stated_in(channel)["waveform"])
        if answer == _SINE:
            return _SINE_VPP_PER_VRMS
        raise PowerUndefined(
            f"channel {channel} states its amplitude in {_VPP} while playing "
            f"a {answer or 'unknown'} waveform, whose peak-to-peak/RMS ratio "
            "this driver does not know; set the channel's amplitude unit to "
            f"{_VRMS} or {_DBM}, or its waveform to sine"
        )

    def _rms_from_volts(self, channel: str, amplitude: float, unit: str) -> float:
        return amplitude if unit == _VRMS else amplitude / self._vpp_per_vrms(channel)

    def _dbm_from_volts(self, channel: str, amplitude: float, unit: str) -> float:
        load = self._power_ohms(channel)
        rms = self._rms_from_volts(channel, amplitude, unit)
        watts = rms * rms / load
        if watts <= 0.0:
            raise PowerUndefined(
                f"channel {channel} reports an amplitude of {amplitude!r} "
                f"{unit}, which delivers no power to state in dBm"
            )
        return 10.0 * math.log10(watts / _MILLIWATT)

    def _volts_from_dbm(self, channel: str, value_dbm: float, unit: str) -> float:
        load = self._power_ohms(channel)
        watts = _MILLIWATT * 10.0 ** (value_dbm / 10.0)
        rms = math.sqrt(watts * load)
        return rms if unit == _VRMS else rms * self._vpp_per_vrms(channel)

    def close(self) -> None:
        self._link.close()


__all__ = ["SCPI_GENERATOR_SCHEMA", "ScpiGeneratorConfig", "ScpiGeneratorRfSource"]
