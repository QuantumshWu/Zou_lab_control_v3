"""The device-independent RF source surface every implementation answers.

An RF source is, to this system, its TUNABLE SURFACE: every source has per
output channel a carrier frequency, a power and an output switch, and a
concrete source may declare further real knobs such as a DG4000's FSK hop.
All are read and written through the same duck-typed quartet every tunable
device speaks (``tunable_fields`` / ``tune`` / ``tunable_values`` /
``settings_provenance``).  A scan axis, the generic control panel and the
device-axis executor all consume exactly that quartet, so the capability
Protocol IS the quartet -- there is no second, RF-only vocabulary for a
consumer to learn.

CHANNELS ARE THE DEVICE'S OWN STRUCTURE.  One instrument is one installed
instance whatever its channel count -- a two-channel generator is not two
devices to manage, it is one device with both channels' knobs.  A
single-channel source keeps the bare field names (``frequency``); a
multi-channel one prefixes them with its own channel names
(``ch1_frequency``), so the add-axis combo and the control panel show every
knob of the one instrument under its one card.

TWO FENCES, ONE RANGE.  A knob is bounded by the instrument's own limits,
read from the device, and by an optional bench policy window, authored at
Init and adjustable on the control panel.  What
may be COMMANDED -- by the panel, by a notebook, by a scan -- is the
tighter of the two on each side, so a scan range exists whenever the
instrument has a range, and a missing policy edge never forbids a sweep.
The instrument's limits are exposed beside the effective bounds
(``TunableField.device_limits``) so the panel can show which fence bites.

What varies between instruments is the transport underneath (SCPI text over
VISA for a bench generator, a vendor DLL for a Lab Brick) and the value grid
the hardware quantizes to.  Both live in the concrete drivers; the shared
plumbing here owns the rules that must not fork per driver:

* a write is SET-THEN-READ-BACK, and ``tune`` returns what the instrument
  itself reports, never what was asked;
* a value is written as the instrument's nearest grid point and ``tune``
  reports the point it landed on: setpoint and readback are different facts
  the scan records apart (scan/devices.py), so a rounding is never a refusal
  -- a scan's coordinates carry binary noise (1234.56 MHz is
  1234559999.9999998 Hz) that no grid check may judge;
* a bound is met within that same noise: a value a rounding past an edge it
  was authored on is that edge;
* ``settings_epoch`` compares the actual write result with the session's
  latest known value. It requires no extra device query or saved history.
  Explicit Refresh adopts external front-panel changes;
* the instrument is asked for what is not known and no more: some take a third
  of a second for one question.  What a setting makes unknown (an amplitude its
  frequency moved) is dropped as it is written, and read when it is next shown.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import threading
import time
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
from uuid import uuid4

from zlc_atom.authoring import AuthoringField, TunableField, TuneRefused
from zlc_plugin.link import not_after_stop

FREQUENCY_FIELD = "frequency"
POWER_FIELD = "power"
OUTPUT_FIELD = "output_enabled"

#: The bench's safety window is a CONTROL knob, not an apparatus fact: the
#: operator adjusts it on the control panel (plain Apply, never live) or
#: through the same ``tune`` API, and nothing else may scan it.  It is
#: deliberately unbounded and non-live so scan_ports_for_devices never
#: offers it as an axis. (runtime name, label, unit, fixed-unit Init key).
WINDOW_FIELDS = (
    ("frequency_low", "Frequency low", "Hz", "frequency_low_hz"),
    ("frequency_high", "Frequency high", "Hz", "frequency_high_hz"),
    ("power_low", "Power low", "dBm", "power_low_dbm"),
    ("power_high", "Power high", "dBm", "power_high_dbm"),
)

#: The same optional policy fields are authored at Init and exposed again by
#: Device Control.  ``None`` has one meaning everywhere: this bench has not
#: imposed that edge.  Keeping the declarations here prevents real and
#: virtual RF families from inventing different defaults or units.
WINDOW_AUTHORING_FIELDS = tuple(
    AuthoringField(config_name, "float", label, None, unit=unit)
    for _name, label, unit, config_name in WINDOW_FIELDS
)


def validate_window_values(values: Mapping[str, object]) -> None:
    """Validate the optional RF policy edges in any device authoring schema."""

    for prefix in ("frequency", "power"):
        low = values[f"{prefix}_low_{'hz' if prefix == 'frequency' else 'dbm'}"]
        high = values[f"{prefix}_high_{'hz' if prefix == 'frequency' else 'dbm'}"]
        if low is not None and high is not None and float(low) >= float(high):
            raise ValueError(
                f"{prefix} low must be below {prefix} high when both are set"
            )

#: Interactions narrate HERE, in the contract, so every path that moves a
#: knob -- a scan's device axis, the control panel, a notebook, a remote
#: client -- leaves the same trace.  Each line is logged with its ``device``, the
#: identity, so a bench window can show one instrument's story and nobody else's.
_LOG = logging.getLogger(__name__)


class PowerUndefined(RuntimeError):
    """This channel's amplitude states no power now (a waveform whose RMS the driver does not know).

    Its power then reads None -- no reading -- and the source's other knobs go on.
    """


@runtime_checkable
class RfSource(Protocol):
    """What an installed ``rf.source`` capability answers."""

    def tunable_fields(self) -> tuple[TunableField, ...]: ...

    def tune(self, name: str, value: Any) -> Any: ...

    def tunable_values(self) -> Mapping[str, Any]: ...

    def settings_provenance(self) -> Mapping[str, Any]: ...

    def close(self) -> None: ...


def grid_steps(value: float, step: float, *, name: str) -> int:
    """How many of the instrument's ``step``s ``value`` is, to the nearest one.

    The instrument quantizes -- a Lab Brick holds frequency in 10 Hz units
    and power in quarter-dB units -- so a value is written as its nearest
    grid point and ``tune`` reports where it landed.  Only a value with no
    nearest point is refused.
    """

    if not math.isfinite(value):
        raise TuneRefused(f"{name} must be finite")
    return round(value / step)


#: How far past an edge binary noise may carry a value authored on it, relative
#: to the magnitudes compared: doubles hold 15-16 significant digits.
_EDGE_NOISE = 1e-12


def within(value: float, low: float | None, high: float | None, *, name: str, unit: str) -> float:
    """``value`` inside [low, high], a value a rounding past an edge being that edge; else refused."""

    slack = _EDGE_NOISE * max(abs(value), abs(low or 0.0), abs(high or 0.0), 1.0)
    if (low is not None and value < low - slack) or (high is not None and value > high + slack):
        raise ValueError(f"{name} must lie in [{low!r}, {high!r}] {unit}")
    if low is not None and value < low:
        return float(low)
    return float(high) if high is not None and value > high else value


def channel_field(channel: str, field: str) -> str:
    """The one spelling of a channel's field name, shared with consumers."""

    return f"{channel}_{field}" if channel else field


class RfSourceBase:
    """The shared half of every RF driver: channels, bounds, epochs, locking.

    A concrete driver names its channels ("" for the single-channel case,
    ``("ch1", "ch2")`` for a two-channel generator) and supplies the
    transport verbs, each taking the channel and returning the instrument's
    own read-back.  Everything the consumers see -- the tunable quartet --
    lives here once.

    Construction is two steps, because they are two different facts.
    ``__init__`` takes the AUTHORED half -- channels and the bench's policy
    window -- and touches no transport, so a window that cannot be honoured
    is refused before any instrument is opened.  Once the driver's transport
    is open it calls ``_attach`` with the instrument's own name, which reads
    what the instrument is set to; a driver whose attach fails closes its
    transport and raises, so nothing it opened is left without an owner.
    """

    #: The family each channel's power is shown in by default
    #: (AuthoringField.display_unit), the driver's own word; None for its
    #: unit's.  The power itself stays in dBm.
    POWER_DISPLAY_UNIT: str | None = None
    #: The frequencies a channel has (field name -> label, description), each
    #: held to the instrument's range and to the bench's frequency window.
    FREQUENCIES: Mapping[str, tuple[str, str]] = {FREQUENCY_FIELD: ("Frequency", "")}

    def __init__(
        self,
        *,
        channels: tuple[str, ...] = ("",),
        frequency_low_hz: float | None,
        frequency_high_hz: float | None,
        power_low_dbm: float | None,
        power_high_dbm: float | None,
    ) -> None:
        frequency_bounds = self._policy_window(
            frequency_low_hz,
            frequency_high_hz,
            name="frequency",
        )
        power_bounds = self._policy_window(
            power_low_dbm,
            power_high_dbm,
            name="power",
        )
        names = tuple(str(channel) for channel in channels)
        if not names or len(set(names)) != len(names):
            raise ValueError("rf channels must be non-empty and unique")
        if len(names) > 1 and any(not name for name in names):
            raise ValueError("a multi-channel source names every channel")
        self._identity = ""
        self._channels = names
        self._frequency_bounds = frequency_bounds
        self._power_bounds = power_bounds
        self._condition = threading.RLock()
        #: Held for one output's switching: ``make_safe`` comes beside the call the device is in,
        #: which holds ``_condition`` (reading four channels can take seconds), and waits for this alone.
        self._switching = threading.Lock()
        #: How often ``make_safe`` switched the outputs off.
        self._made_safe = 0
        self._settings_epoch = 0
        # One latest reading per knob, never a settings history. Metadata
        # projection and a write's epoch must not query the whole instrument.
        self._current_values: dict[str, Any] = {}
        #: How long the last reading of every knob took, and when it ended (Unix seconds).
        self._reading_seconds = 0.0
        self._read_at = 0.0
        # Minted per connection, never derived from the instrument: two
        # sessions over the same brick are two histories of settings, and a
        # risk acceptance bound to one must not survive into the other.
        self._device_session_id = uuid4().hex
        #: field name -> (channel, kind); the ONE table tune() resolves by,
        #: so a field's spelling cannot drift from its routing.
        self._routing: dict[str, tuple[str, str]] = {}
        for channel in names:
            for kind in (*self.FREQUENCIES, POWER_FIELD, OUTPUT_FIELD):
                self._routing[channel_field(channel, kind)] = (channel, kind)
        # OPENING IS READ-ONLY.  Connecting to an instrument is an act of
        # observation: whatever it was doing when the operator plugged in
        # is the experiment's state, and the app has no mandate to edit it
        # for having been asked to look.  The bench window bounds what may
        # be COMMANDED -- ``tune`` refuses outside it, and tightening an
        # edge past a live knob is refused by name rather than dragging the
        # knob -- so opening had a second, silent answer to the question
        # the rest of this class answers by refusing.  A knob idling
        # outside policy is now a reading the panel shows, which is the
        # only way the operator can find out.

    def _attach(self, identity: str) -> None:
        """Take charge of the instrument the transport now reaches: every knob is read.

        A bench window that leaves nothing of the instrument's range is
        refused here, by name, instead of surfacing later as a knob with an
        empty scan range.
        """

        self._identity = str(identity)
        self._read_settings()
        if any(edge is not None for edge in (*self._frequency_bounds, *self._power_bounds)):
            self.tunable_fields()

    @staticmethod
    def _optional_edge(value: object, *, name: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise TypeError(f"{name} must be a finite number or None")
        edge = float(value)
        if not math.isfinite(edge):
            raise ValueError(f"{name} must be finite or None")
        return edge

    @classmethod
    def _policy_window(
        cls,
        low: object,
        high: object,
        *,
        name: str,
    ) -> tuple[float | None, float | None]:
        lower = cls._optional_edge(low, name=f"{name} low")
        upper = cls._optional_edge(high, name=f"{name} high")
        if lower is not None and upper is not None and lower >= upper:
            raise ValueError(f"{name} bounds must be ordered when both are set")
        return lower, upper

    @staticmethod
    def _instrument_limits(
        limits: tuple[float, float], *, name: str, unit: str
    ) -> tuple[float, float]:
        """The instrument's answer, checked to be a range at all."""

        low, high = (float(edge) for edge in limits)
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise RuntimeError(
                f"the instrument reports {name} limits [{low!r}, {high!r}] "
                f"{unit}, which is not a range"
            )
        return low, high

    @staticmethod
    def _effective_range(
        window: tuple[float | None, float | None],
        limits: tuple[float, float],
        *,
        name: str,
        unit: str,
    ) -> tuple[float, float]:
        """What may be commanded: the tighter of window and limits, per side.

        The bench's window narrows what the instrument allows; it never has
        to exist for the instrument's range to, and it cannot widen it.  A
        window that excludes the whole instrument range is a contradiction,
        not a narrow fence, and is refused by name.
        """

        low, high = window
        limit_low, limit_high = limits
        lower = limit_low if low is None else max(float(low), limit_low)
        upper = limit_high if high is None else min(float(high), limit_high)
        if lower > upper:
            raise ValueError(
                f"{name}: the bench window [{low!r}, {high!r}] {unit} leaves "
                f"nothing of the instrument's own range "
                f"[{limit_low!r}, {limit_high!r}] {unit}"
            )
        return lower, upper

    def _checked_limits(self, channel: str, kind: str) -> tuple[float, float] | None:
        limits = self._limits(channel, kind)
        if limits is None:
            return None
        return self._instrument_limits(limits, name=channel_field(channel, kind), unit="dBm" if kind == POWER_FIELD else "Hz")

    def _frequency_range(self, channel: str, kind: str = FREQUENCY_FIELD) -> tuple[float, float]:
        return self._effective_range(
            self._frequency_bounds,
            self._checked_limits(channel, kind),
            name=channel_field(channel, kind),
            unit="Hz",
        )

    def _power_range(self, channel: str) -> tuple[float | None, float | None]:
        limits = self._checked_limits(channel, POWER_FIELD)
        if limits is None:
            return self._power_bounds
        return self._effective_range(
            self._power_bounds,
            limits,
            name=channel_field(channel, POWER_FIELD),
            unit="dBm",
        )

    # ------------------------------------------------------- transport verbs
    # Each write answers what the instrument then reads.
    def _write_frequency(self, channel: str, kind: str, value_hz: float, before: float | None) -> float:
        """``before``: where it stood as it was last read or set; None when that is not known."""

        raise NotImplementedError

    def _write_power(self, channel: str, value_dbm: float) -> float:
        raise NotImplementedError

    def _write_output(self, channel: str, enabled: bool) -> bool:
        raise NotImplementedError

    def _all_off(self) -> dict[str, bool | Exception]:
        """Every channel's output switched off: what each then reads, or why it cannot be said.  One
        that fails keeps none of the others on."""

        said: dict[str, bool | Exception] = {}
        for channel in self._channels:
            try:
                said[channel] = bool(self._write_output(channel, False))
            except Exception as error:  # noqa: BLE001 -- said with the others
                said[channel] = error
        return said

    def _read(self, knobs: Sequence[tuple[str, str]], *, limits: bool = False) -> None:
        """Read these knobs (channel, kind) from the instrument and ``_keep`` each; with ``limits``,
        read what bounds them again too, where that can change."""

        raise NotImplementedError

    def _limits(self, channel: str, kind: str) -> tuple[float, float] | None:
        """The instrument's own limits of a knob, in hertz or dBm.  A power's are None while they are
        not known, or its amplitude states no power (``PowerUndefined``)."""

        raise NotImplementedError

    def _fill(self, *, limits: bool) -> None:
        """Read the knobs this session does not know now and, with ``limits``, what bounds them."""

        del limits
        unread = [knob for name, knob in self._routing.items() if name not in self._current_values]
        if unread:
            self._read(unread)

    def close(self) -> None:
        raise NotImplementedError

    # -------------------------------------------------------------- contract
    def _channel_label(self, channel: str) -> str:
        return f"{channel.upper()} · " if channel else ""

    def _unit_of(self, name: str) -> str:
        """The unit a field is read and set in; "" for a switch, or a name that is none's."""

        routed = self._routing.get(name)
        if routed is not None:
            return {POWER_FIELD: "dBm", OUTPUT_FIELD: ""}.get(routed[1], "Hz")
        return next((unit for field, _label, unit, _config_name in WINDOW_FIELDS if field == name), "")

    def tunable_fields(self) -> tuple[TunableField, ...]:
        """Every knob as last read or set; one this session does not know now is read."""

        fields: list[TunableField] = []
        with self._condition:
            self._fill(limits=True)
            for channel in self._channels:
                label = self._channel_label(channel)
                for kind, (words, description) in self.FREQUENCIES.items():
                    name = channel_field(channel, kind)
                    low, high = self._frequency_range(channel, kind)
                    fields.append(
                        TunableField(
                            metadata=AuthoringField(
                                name,
                                "float",
                                f"{label}{words}",
                                # A live knob has no draft default: what it is
                                # right now is ``current``, and repeating the
                                # reading here would make a knob idling outside
                                # bench policy unstateable -- the field would
                                # refuse its own instrument.
                                None,
                                minimum=low,
                                maximum=high,
                                unit="Hz",
                                description=description,
                            ),
                            current=self._current_values.get(name),
                            live_write=True,
                            dependency_group=(name,),
                            device_limits=self._checked_limits(channel, kind),
                        )
                    )
                power_range = self._power_range(channel)
                power = self._current_values.get(channel_field(channel, POWER_FIELD))
                fields.append(
                    TunableField(
                        metadata=AuthoringField(
                            channel_field(channel, POWER_FIELD),
                            "float",
                            f"{label}Power",
                            None,
                            minimum=power_range[0],
                            maximum=power_range[1],
                            unit="dBm",
                            display_unit=self.POWER_DISPLAY_UNIT,
                        ),
                        current=power,
                        live_write=True,
                        dependency_group=(channel_field(channel, POWER_FIELD),),
                        device_limits=self._checked_limits(channel, POWER_FIELD),
                    )
                )
                # No bounds on purpose: a bool is a switch, not a scan axis,
                # and scan_ports_for_devices admits only bounded fields -- so
                # the output toggles appear on the control panel and never in
                # the add-axis combo.
                fields.append(
                    TunableField(
                        metadata=AuthoringField(
                            channel_field(channel, OUTPUT_FIELD),
                            "bool",
                            f"{label}Output enabled",
                            False,
                        ),
                        current=self._current_values.get(channel_field(channel, OUTPUT_FIELD)),
                        live_write=True,
                        dependency_group=(channel_field(channel, OUTPUT_FIELD),),
                    )
                )
            for name, label, unit, _config_name in WINDOW_FIELDS:
                current = self._window_value(name)
                fields.append(
                    TunableField(
                        metadata=AuthoringField(
                            name, "float", label, None, unit=unit
                        ),
                        current=current,
                        live_write=False,
                        dependency_group=(name,),
                    )
                )
        return tuple(fields)

    def _read_settings(self, *, limits: bool = False) -> None:
        """Every knob read from the instrument (``_condition`` held) and, with ``limits``, what bounds them."""

        began = time.monotonic()
        self._read(tuple(self._routing.values()), limits=limits)
        self._read_at = time.time()
        if not limits:
            self._reading_seconds = time.monotonic() - began

    def _keep(self, channel: str, kind: str, value: Any, asked: int) -> None:
        """A knob's reading.  An output's is passed over when ``make_safe`` came after it was
        ``asked`` for (``_made_safe`` then): what that read back is newer."""

        name = channel_field(channel, kind)
        if kind != OUTPUT_FIELD:
            self._current_values[name] = value
            return
        with self._switching:
            if asked == self._made_safe:
                self._current_values[name] = value

    def tunable_values(self) -> dict[str, Any]:
        with self._condition:
            self._read_settings()
            return self.known_settings()

    def refresh_tunable_fields(self) -> tuple[TunableField, ...]:
        """Explicit hardware refresh followed by the ordinary projection."""

        with self._condition:
            self._read_settings(limits=True)
            return self.tunable_fields()

    def snapshot(self, within: float | None = None) -> dict[str, Any]:
        """What a run records of the source: its channels' settings, and not the bench window, which
        is this program's.  Read from the instrument, or, where that takes longer than ``within``
        seconds, as this session last read or set them, with the time of the last reading of them
        all (``read_at``): none of them is older."""

        record: dict[str, Any] = {}
        if within is None or self._reading_seconds < within:
            values = self.tunable_values()
        else:
            if within > 0.0:  # none of it: a caller beside the call the device is in
                with self._condition:
                    self._fill(limits=False)
            values = self.known_settings()
            record["read_at"] = datetime.fromtimestamp(self._read_at, timezone.utc).isoformat(timespec="milliseconds")
        return {"values": {name: values[name] for name in self._routing},
                "units": {name: unit for name in self._routing if (unit := self._unit_of(name))},
                "provenance": {"device_session_id": self._device_session_id, "settings_epoch": self._settings_epoch},
                **record}

    # The device's link (zlc_plugin.link).
    #: The bench window is this program's, not the instrument's: a new session has the row's.
    session_settings = tuple(name for name, *_rest in WINDOW_FIELDS)

    def known_settings(self) -> dict[str, Any]:
        """Every knob as it was last read or set, nothing asked; None: it is not known now."""

        return {**dict.fromkeys(self._routing), **self._current_values,
                **{name: self._window_value(name) for name in self.session_settings}}

    @property
    def identity(self) -> str:
        """The instrument's own name, as its log lines are tagged."""

        return self._identity

    def settings_provenance(self) -> dict[str, object]:
        with self._condition:
            return {
                "device_session_id": self._device_session_id,
                "settings_epoch": self._settings_epoch,
            }

    def tune(self, name: str, value: Any) -> Any:
        return self._tune_logged(name, value)

    def make_safe(self, output: str) -> None:
        """Stop all's safe action for this source's RF: every channel's output off, and read back.

        It comes beside the call the device is in, waits for no more than that call's present
        exchange, and is the last word: an output being switched on is off once this returns.
        """

        del output
        failed: list[str] = []
        with self._switching:
            self._made_safe += 1
            try:
                said = self._all_off()
            except Exception as error:  # noqa: BLE001 -- every channel's: the instrument does not answer
                said = dict.fromkeys(self._channels, error)
            for channel, on in said.items():
                name = channel_field(channel, OUTPUT_FIELD)
                before = self._current_values.pop(name, None)
                if isinstance(on, Exception):
                    self._say_refused(name, False, "", on)
                    failed.append(f"{name}: {type(on).__name__}: {on}")
                    continue
                self._current_values[name] = on
                if on != before:
                    self._settings_epoch += 1
                self._say_tuned(name, False, on, "")
                if on:
                    failed.append(f"{name} still reads on")
        if failed:
            raise RuntimeError("; ".join(failed))

    def _switch(self, channel: str, enabled: bool) -> bool:
        """One output on or off, and read back."""

        name = channel_field(channel, OUTPUT_FIELD)
        with self._switching:
            if enabled:
                not_after_stop()
            before = self._current_values.get(name)
            try:
                on = bool(self._write_output(channel, enabled))
            except TuneRefused:
                raise
            except Exception:
                self._current_values.pop(name, None)
                raise
            self._current_values[name] = on
            if on != before:
                self._settings_epoch += 1
            return on

    def _say_tuned(self, name: str, value: Any, effective: Any, unit: str) -> None:
        _LOG.info(
            "TUNE field=%s value=%r effective=%r unit=%s",
            name,
            value,
            effective,
            unit or "canonical",
            extra={"device": self._identity},
        )

    def _say_refused(self, name: str, value: Any, unit: str, error: Exception) -> None:
        _LOG.info(
            "TUNE REFUSED field=%s value=%r unit=%s error=%s: %s",
            name,
            value,
            unit or "canonical",
            type(error).__name__,
            str(error).replace(chr(10), " "),
            extra={"device": self._identity},
        )

    def _tune_logged(self, name: str, value: Any, *, unit: str = "") -> Any:
        try:
            effective = self._resolve_tune(name, value, unit=unit)
        except Exception as error:
            self._say_refused(name, value, unit, error)
            raise
        self._say_tuned(name, value, effective, unit)
        return effective

    def _window_value(self, name: str) -> float | None:
        return {
            "frequency_low": self._frequency_bounds[0],
            "frequency_high": self._frequency_bounds[1],
            "power_low": self._power_bounds[0],
            "power_high": self._power_bounds[1],
        }[name]

    def _tune_window(self, selected: str, value: Any) -> float | None:
        """Move one edge of the bench's window, never a knob under it.

        A change that would strand a channel's CURRENT value outside the
        new window is refused by name: policy may fence a knob in, but
        silently dragging a set output to a new frequency is an output
        change nobody commanded.  Move the knob first, then the fence.  An
        edge that would leave nothing of the instrument's own range is
        refused the same way, because there is no knob position that
        could ever satisfy it.
        """

        requested = self._optional_edge(value, name=selected)
        with self._condition:
            frequency_low, frequency_high = self._frequency_bounds
            power_low, power_high = self._power_bounds
            window = {
                "frequency_low": (requested, frequency_high),
                "frequency_high": (frequency_low, requested),
                "power_low": (requested, power_high),
                "power_high": (power_low, requested),
            }
            low, high = window[selected]
            if low is not None and high is not None and low >= high:
                raise ValueError(
                    f"{selected}={requested!r} would leave an empty window "
                    f"[{low!r}, {high!r}]"
                )
            frequency_window = selected.startswith("frequency")
            unit = "Hz" if frequency_window else "dBm"
            knobs = [
                (channel, kind)
                for channel in self._channels
                for kind in (self.FREQUENCIES if frequency_window else (POWER_FIELD,))
            ]
            self._read(knobs)  # where they stand now, whoever moved them
            self._fill(limits=True)
            for channel, kind in knobs:
                knob = channel_field(channel, kind)
                limits = self._checked_limits(channel, kind)
                if limits is not None:
                    self._effective_range((low, high), limits, name=knob, unit=unit)
                current = self._current_values.get(knob)
                if current is None:
                    continue  # no power to strand; a write there is held to the window in its own unit
                below = low is not None and current < low
                above = high is not None and current > high
                if below or above:
                    raise ValueError(
                        f"{selected}={requested!r} would strand {knob} at "
                        f"{current:g}; move the knob inside the new window "
                        "first"
                    )
            previous = self._window_value(selected)
            if frequency_window:
                self._frequency_bounds = (low, high)
            else:
                self._power_bounds = (low, high)
            if requested != previous:
                self._settings_epoch += 1
            return requested

    def _resolve_tune(self, name: str, value: Any, *, unit: str = "") -> Any:
        selected = str(name)
        if any(selected == entry[0] for entry in WINDOW_FIELDS):
            return self._tune_window(selected, value)
        routed = self._routing.get(selected)
        if routed is None:
            offered = ", ".join(sorted(self._routing))
            raise ValueError(
                f"this RF source has no tunable field {selected!r}; it "
                f"offers {offered}"
            )
        channel, kind = routed
        with self._condition:
            if kind == OUTPUT_FIELD:
                if type(value) is not bool:
                    raise TypeError(f"{selected} takes a bool")
                return self._switch(channel, value)
            # Compare the actual result with this session's latest reading;
            # no extra before-query merely to count an epoch.
            #
            # Checked before anything is dropped: a value refused here never
            # reached the instrument, so the reading stays true.
            if kind == POWER_FIELD:
                reader = getattr(self, "read_tunable_in_unit", None)
                reading = reader(selected, unit or "dBm") if callable(reader) else None
                low, high = (
                    (reading.metadata.minimum, reading.metadata.maximum)
                    if reading is not None else self._power_range(channel)
                )
                requested = within(float(value), low, high, name=selected, unit=unit or "dBm")
            else:
                low, high = self._frequency_range(channel, kind)
                requested = within(float(value), low, high, name=selected, unit="Hz")
            # The reading is dropped for the duration of the write, because a
            # write that reaches the instrument and then loses its readback
            # leaves the knob somewhere this session cannot name -- and a
            # stale number is worse than none.  A refusal that never wrote
            # puts it back: see TuneRefused.
            before = self._current_values.get(selected)
            held = selected in self._current_values
            self._current_values.pop(selected, None)
            try:
                if kind == POWER_FIELD:
                    effective = float(
                        self._write_power_in_unit(channel, requested, unit)
                        if unit else self._write_power(channel, requested)
                    )
                else:
                    effective = float(self._write_frequency(channel, kind, requested, before))
            except TuneRefused:
                if held:
                    self._current_values[selected] = before
                raise
            try:
                canonical = (
                    self.convert_tunable_value(selected, effective, unit, "dBm")
                    if kind == POWER_FIELD and unit else effective
                )
            except PowerUndefined:
                canonical = None
            self._current_values[selected] = canonical
            if canonical != before:
                self._settings_epoch += 1
            return effective


__all__ = [
    "FREQUENCY_FIELD",
    "PowerUndefined",
    "TuneRefused",
    "OUTPUT_FIELD",
    "POWER_FIELD",
    "WINDOW_FIELDS",
    "WINDOW_AUTHORING_FIELDS",
    "validate_window_values",
    "RfSource",
    "RfSourceBase",
    "channel_field",
    "grid_steps",
    "within",
]
