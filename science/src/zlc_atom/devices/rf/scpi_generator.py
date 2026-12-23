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

One question takes a DG4000 about 5 ms and a TFG2900A about 300 ms.  So the
driver asks for what it does not know and no more, and asks a slow instrument
several things in one message where it answers them (``_try_joined``).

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
frequency write. They are read again when the knobs are next shown; the
driver does not undo a requested frequency to counter the instrument's own
amplitude limiting.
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
#: What a channel states an amplitude in; then what it says of its own: that and the number, and
#: between what it can be set.
_STATED_IN = ("unit", "load", "waveform")
_AMPLITUDE = (*_STATED_IN, "current")
_AMPLITUDE_LIMITS = ("minimum", "maximum")
#: The edges of the frequencies its waveform can be played at.
_FREQUENCY_LIMITS = ("lowest", "highest")
#: The longest message these generators take (PeakTech P 4046 Programmer's Guide, 1.7).
_MESSAGE_CHARACTERS = 255
#: An instrument one question takes longer than this is tried with several in one message.
_SLOW_QUESTION_SECONDS = 0.05
#: One milliwatt, the reference the "dB" in dBm is measured from.
_MILLIWATT = 1e-3
#: The one waveform whose peak-to-peak/RMS ratio (2*sqrt(2)) this driver
#: knows; ``:FUNCtion?`` answers it as SIN (or its long form).
_SINE = "SIN"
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


def _messages(commands: Sequence[str], questions: Sequence[str]) -> list[tuple[str, int]]:
    """The commands and then the questions in as few messages as they fit, each with how many of its
    parts are questions.  Every part starts at the root (``:``), as one after a ``;`` must."""

    packed: list[tuple[str, int]] = []
    for part, asks in [*((command, 0) for command in commands), *((question, 1) for question in questions)]:
        if packed and len(packed[-1][0]) + 1 + len(part) <= _MESSAGE_CHARACTERS:
            packed[-1] = (f"{packed[-1][0]};{part}", packed[-1][1] + asks)
        else:
            packed.append((part, asks))
    return packed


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
        #: What each channel last said of its amplitude (``_AMPLITUDE``, ``_AMPLITUDE_LIMITS``); a fact
        #: that is not there is not known now.
        self._amplitudes: dict[str, dict[str, Any]] = {channel: {} for channel in self._channels}
        #: waveform -> the lowest and highest frequency it is played at.
        self._frequency_limits: dict[str, tuple[float, float]] = {}
        #: How long two questions in one message took (``_try_joined``); None: each is asked by itself.
        self._pair_seconds: float | None = None
        #: Whether a message of several has failed since: the next that does is the last.
        self._joined_failed = False
        self._link = link if link is not None else VisaScpiLink(
            config.resource, timeout_seconds=config.timeout_seconds, termination=self.TERMINATION
        )
        # From here on the session is this object's to close: a failure
        # before the constructor returns has no other owner to hand it to.
        try:
            began = time.perf_counter()
            self._identity = self._ask_identity()
            self._try_joined(time.perf_counter() - began)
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
            "waveform": (f"{self._source(channel)}:FUNCtion?", str.upper),
            "current": (f"{amplitude}?", float),
            "minimum": (f"{amplitude}? MINimum", float),
            "maximum": (f"{amplitude}? MAXimum", float),
            OUTPUT_FIELD: (f"{self._node(channel, OUTPUT_FIELD)}?", partial(_switch_said, channel)),
        }[fact]

    def _try_joined(self, seconds: float) -> None:
        """Whether several questions can go in one message: tried once, with an instrument whose one
        question took long enough (``seconds``) for it to matter.

        The guide says how commands are joined and nothing of how the answers then come, so the
        answers say: a unit and a number, in that order, or it is asked one by one.
        """

        if seconds <= _SLOW_QUESTION_SECONDS:
            return
        facts = [self._question(self._channels[0], fact) for fact in ("unit", FREQUENCY_FIELD)]
        began = time.perf_counter()
        try:
            self._ask_joined((), facts, patience=min(self.config.timeout_seconds,
                                                     max(visa.PROBE_TIMEOUT_SECONDS, 3.0 * seconds)))
            self._pair_seconds, how = time.perf_counter() - began, "it answers several in one message"
        except Exception as error:  # noqa: BLE001 -- an instrument that does not, however it says so
            if not self.connected():
                raise
            how = f"and it answers one at a time ({type(error).__name__}: {error})"
        _LOG.info("one question takes %.2f s; %s -- device=%s", seconds, how, self.identity)

    def _ask_joined(self, commands: Sequence[str], questions: Sequence[tuple[str, Callable[[str], Any]]],
                    *, patience: float | None = None) -> list[Any]:
        said: list[str] = []
        for message, count in _messages(commands, [text for text, _ in questions]):
            if count:
                # They come together, when the last is ready.
                said += self._link.ask(message, count, patience=patience if patience is not None else
                                       self.config.timeout_seconds + count * self._pair_seconds)
            else:
                self._link.write(message)
        return [read(answer) for (_, read), answer in zip(questions, said, strict=True)]

    def _ask(self, facts: Sequence[tuple[str, str]], commands: Sequence[str] = ()) -> list[Any]:
        """``commands`` sent, then what the instrument says of ``facts`` (channel, fact), in order."""

        questions = [self._question(channel, fact) for channel, fact in facts]
        if self._pair_seconds is not None and len(commands) + len(questions) > 1:
            try:
                return self._ask_joined(commands, questions)
            except Exception as error:  # noqa: BLE001 -- asked again one by one, which says what is wrong
                if not self.connected():
                    raise
                if self._joined_failed:
                    self._pair_seconds = None
                self._joined_failed = True
                _LOG.info("several questions in one message were not answered (%s: %s); asked one by one%s -- device=%s",
                          type(error).__name__, error, " from here on" if self._pair_seconds is None else "", self.identity)
        # Each command states a whole setting: one that already arrived in a joined message is sent as it was.
        for command in commands:
            self._link.write(command)
        return [read(self._link.query(text).strip()) for text, read in questions]

    # -------------------------------------------------------------- readings
    def _learn(self, facts: Sequence[tuple[str, str]]) -> None:
        """Ask for ``facts`` and keep what each channel says."""

        asked = self._made_safe
        said = dict(zip(facts, self._ask(facts), strict=True))
        moved: set[str] = set()
        for (channel, fact), value in said.items():
            if fact in _FREQUENCY_LIMITS:
                continue
            if fact in (*_AMPLITUDE, *_AMPLITUDE_LIMITS):
                held = self._amplitudes[channel]
                if fact in _STATED_IN and held.get(fact, value) != value:
                    moved.add(channel)
                held[fact] = value
                continue
            name = channel_field(channel, fact)
            if fact in self.FREQUENCIES and self._current_values.get(name, value) != value:
                moved.add(channel)
            self._keep(channel, fact, value, asked)
        for channel, held in self._amplitudes.items():
            if channel in moved:
                # An amplitude and its limits follow what they are stated in and the channel's frequencies.
                self._forget(channel, *(fact for fact in ("current", *_AMPLITUDE_LIMITS) if (channel, fact) not in said))
            if (channel, "lowest") in said:
                self._frequency_limits[held["waveform"]] = (said[channel, "lowest"], said[channel, "highest"])
            if any((channel, fact) in said for fact in _AMPLITUDE) and all(fact in held for fact in _AMPLITUDE):
                self._keep(channel, POWER_FIELD, self._power_or_none(channel, held["current"], held["unit"]), asked)

    def _forget(self, channel: str, *facts: str) -> None:
        """These facts of a channel's amplitude are not known from here on."""

        for fact in facts:
            self._amplitudes[channel].pop(fact, None)
        if "current" in facts:
            self._current_values.pop(channel_field(channel, POWER_FIELD), None)

    def _read(self, knobs: Sequence[tuple[str, str]], *, limits: bool = False) -> None:
        amplitude = (*_AMPLITUDE, *_AMPLITUDE_LIMITS) if limits else _AMPLITUDE
        self._learn([(channel, fact) for channel, kind in knobs
                     for fact in (amplitude if kind == POWER_FIELD else (kind,))])

    def _unknown(self, *, limits: bool) -> list[tuple[str, str]]:
        """What this session does not know now of its knobs and, with ``limits``, of what bounds them.

        A number is asked with what it is stated in -- an amplitude with its unit, load and waveform, a
        waveform's frequencies with the waveform: any of these may have been changed at the panel since
        it was read.
        """

        unknown = []
        waveforms = set(self._frequency_limits)
        for channel in self._channels:
            held = self._amplitudes[channel]
            facts = [kind for kind in (*self.FREQUENCIES, OUTPUT_FIELD)
                     if channel_field(channel, kind) not in self._current_values]
            numbers = [fact for fact in ("current", *(_AMPLITUDE_LIMITS if limits else ())) if fact not in held]
            edges = _FREQUENCY_LIMITS if limits and held.get("waveform") not in (None, *waveforms) else ()
            if edges:
                waveforms.add(held["waveform"])
            facts += [fact for fact in _STATED_IN if numbers or fact not in held or edges and fact == "waveform"]
            unknown += [(channel, fact) for fact in (*facts, *numbers, *edges)]
        return unknown

    def _fill(self, *, limits: bool) -> None:
        # Twice where the first answers are what tell which range to ask for.
        while unknown := self._unknown(limits=limits):
            self._learn(unknown)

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
                self._learn([(routed[0], fact) for fact in _STATED_IN])
            effective = super()._resolve_tune(name, value, unit=unit)
            if not through_the_load:
                # A voltage goes out as it was given, whatever the load; what it is in dBm is read, with
                # the load, when that is asked for.
                self._forget(routed[0], "current")
            return effective

    def _write_frequency(self, channel: str, kind: str, value_hz: float) -> float:
        self._forget(channel, "current", *_AMPLITUDE_LIMITS)
        return self._ask([(channel, kind)], [f"{self._node(channel, kind)} {value_hz:.17g}"])[0]

    def _write_output(self, channel: str, enabled: bool) -> bool:
        return self._ask([(channel, OUTPUT_FIELD)],
                         [f"{self._node(channel, OUTPUT_FIELD)} {'ON' if enabled else 'OFF'}"])[0]

    def _all_off(self) -> dict[str, bool | Exception]:
        """Every channel told first and only then asked, with nothing of another caller's in between;
        one by one where that did not end with all of them off."""

        with self._link.turns:
            try:
                on = self._ask([(channel, OUTPUT_FIELD) for channel in self._channels],
                               [f"{self._node(channel, OUTPUT_FIELD)} OFF" for channel in self._channels])
                if not any(on):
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
        """Convert with the channel's load/waveform; prefixes never visit dBm."""
        source_native, target_native = self._native_unit(source), self._native_unit(target)
        if source == target:
            return float(value)
        source_family, _ = DEFAULT_UNITS.family_and_prefix(source)
        target_family, _ = DEFAULT_UNITS.family_and_prefix(target)
        if source_family == target_family:
            return float(DEFAULT_UNITS.convert_decimal(value, source, target))
        if source_native is None:
            dbm = float(DEFAULT_UNITS.convert(value, source, "dBm"))
            return self._convert_amplitude(channel, dbm, "dBm", target)
        if target_native is None:
            dbm = self._convert_amplitude(channel, value, source, "dBm")
            return float(DEFAULT_UNITS.convert(dbm, "dBm", target))
        raw = float(DEFAULT_UNITS.convert_decimal(value, source, _SYMBOLS[source_native]))
        if source_native == _DBM:
            raw = self._volts_from_dbm(channel, raw, target_native)
        elif target_native == _DBM:
            raw = self._dbm_from_volts(channel, raw, source_native)
        elif source_native == _VPP:
            raw /= self._vpp_per_vrms(channel)
        else:
            raw *= self._vpp_per_vrms(channel)
        return float(DEFAULT_UNITS.convert_decimal(raw, _SYMBOLS[target_native], target))

    def convert_tunable_value(
        self, name: str, value: float | tuple | list, source_unit: str, target_unit: str
    ) -> float | tuple[float, ...]:
        """Read-only conversion through the same channel facts used by Apply."""
        routed = self._routing.get(str(name))
        if routed is None and str(name) not in {field[0] for field in WINDOW_FIELDS}:
            raise ValueError(f"device has no tunable field {name!r}")
        self._check_policy_units(str(name), source_unit, target_unit)
        with self._condition:
            def converted(item):
                if routed is not None and routed[1] == POWER_FIELD:
                    return self._convert_amplitude(routed[0], float(item), source_unit, target_unit)
                return float(DEFAULT_UNITS.convert_decimal(item, source_unit, target_unit))
            return tuple(converted(item) for item in value) if isinstance(value, (tuple, list)) else converted(value)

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
                self._convert_amplitude(channel, float(held[edge]), standing_unit, target)
                for edge in _AMPLITUDE_LIMITS
            ), name=str(name), unit=target)
            policy = tuple(None if edge is None else self._convert_amplitude(channel, edge, "dBm", target)
                           for edge in self._power_bounds)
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
        before = held.get("current")
        try:
            (actual,) = self._ask([(channel, "current")], [
                *([f"{node}:UNIT {native}"] if native != standing else []), f"{node} {requested:.17g}{native}"])
        except BaseException as error:
            # Control Apply also owns a complete command: a failed write
            # must not leave its temporary unit behind. Restore raw numbers,
            # never a dBm round trip, and preserve both failures if it cannot.
            self._forget(channel, *_AMPLITUDE, *_AMPLITUDE_LIMITS)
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
        return float(DEFAULT_UNITS.convert_decimal(actual, _SYMBOLS[native], unit))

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
        if answer.startswith(_SINE):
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
