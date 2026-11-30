"""One addressing card's configuration: two outputs, each a table of tones and their sequences.

The card (Biaozhang PXIED01GXZ, addressing firmware V2.1.x) plays, on each of its
two outputs AWG0 (DAC1) and AWG1 (DAC2), a sum of tones.  A tone is a fixed
frequency (Hz) with an initial amplitude and initial phase, and its own sequence of
up to 4096 segments, each a target amplitude and a phase change; every segment lasts
``segment_ticks`` x 4 ns and ``segment_count`` segments are played after a trigger
(the last one is held).  Every number here is the card's own code, as the vendor's
CSV table and DLL carry it: amplitude in 1/32767 of 1 Vpp, a segment's phase change
in 1/4096 of 90 degrees, and the initial phase as a raw code whose full scale the
vendor does not document (it is shown and kept as a code, never converted).

Everything here is data and its rules; nothing touches a card.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from typing import Any, Iterable, Mapping

#: One segment tick: ``awg_sequency_time_set``'s unit (vendor manual: "单位 x4ns").
TICK_NS = 4
#: The sum of one output's initial amplitudes may not exceed this (vendor manual).
AMPLITUDE_LIMIT = 32767
#: Segments one tone's sequence holds (vendor manual: "最大可设置 4096 段").
SEGMENT_LIMIT = 4096
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1

#: The tone modes ``setParams`` selects: value -> (its ssb_mode code, tones per output, label).
TONE_MODES: dict[str, tuple[int, int, str]] = {
    "2x64": (0, 64, "2 x 64 tones"),
    "1x128": (1, 128, "1 x 128 tones"),
}

#: The two outputs and the panel connectors that belong to them (vendor manual §2).
AWGS: tuple[dict[str, Any], ...] = (
    {"awg": 0, "label": "AWG0 (DAC1)", "trigger_input": "DIO7", "start_output": "DO0"},
    {"awg": 1, "label": "AWG1 (DAC2)", "trigger_input": "DIO8", "start_output": "DO1"},
)
#: The connector that triggers both outputs at once (vendor manual §2).
BOTH_TRIGGER_INPUT = "DIO6"

FORMAT = "zlc.addressing.configuration"
VERSION = 1


def integer(value: object, what: str) -> int:
    """``value`` as an int, refusing anything that is not a whole number (a bool included)."""

    if isinstance(value, bool):
        raise ValueError(f"{what} must be a whole number, not {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{what} must be a whole number, not {value!r}")


@dataclass(frozen=True)
class Tone:
    """One tone (one row of the vendor's table): the vendor calls it 子波, its index the channel (通道号)."""

    index: int
    frequency_hz: int = 0
    amplitude: int = 0
    #: Initial phase, as the card's raw code (full scale not documented by the vendor).
    phase: int = 0
    #: The sequence, one entry per segment: the vendor's 序列号, 幅度 (target amplitude) and 相位 (phase change);
    #: empty for a tone that holds its initial amplitude and phase.  The DLL's ra_en (the CSV's 重排使能) is not a
    #: fact of its own: it is whether the tone has a sequence.
    sequence_ids: tuple[int, ...] = ()
    sequence_amplitude: tuple[int, ...] = ()
    sequence_phase: tuple[int, ...] = ()
    #: The lattice site (row, column) this tone's waveguide addresses; v3's own, never sent to the card.
    site: tuple[int, int] | None = None

    @property
    def segments(self) -> int:
        return len(self.sequence_ids)

    @property
    def active(self) -> bool:
        """It plays at some time: its initial amplitude or one of its segments' is not zero (a tone is off at amplitude 0)."""

        return bool(self.amplitude or any(self.sequence_amplitude))

    def card_tuple(self) -> tuple[Any, ...]:
        """What the card is told of this tone (the site is not)."""

        return (self.index, self.frequency_hz, self.amplitude, self.phase,
                self.sequence_ids, self.sequence_amplitude, self.sequence_phase)


@dataclass(frozen=True)
class CsvLayout:
    """How a vendor CSV was laid out, so a table read from one is written back byte for byte."""

    bom: bool = True
    newline: str = "\r\n"
    final_newline: bool = True
    header: str = "重排使能,通道号,频率,幅度,初始相位,组数,序列号,幅度,相位"
    #: Every line padded with empty cells to this many (a table last saved by a spreadsheet); None: not padded.
    pad_to: int | None = None


DEFAULT_LAYOUT = CsvLayout()


@dataclass(frozen=True)
class AwgConfig:
    """One output: its tones (in the table's own order) and its sequence timing."""

    awg: int
    rows: tuple[Tone, ...] = ()
    #: ``awg_sequency_time_set``: each segment lasts this many 4 ns ticks.
    segment_ticks: int = 1
    #: Segments played after a trigger (the vendor's Sequency_Num); 0 when no tone has a sequence.
    segment_count: int = 0
    #: The CSV the table came from (its file name), for the operator; empty when built here.
    source: str = ""
    layout: CsvLayout = DEFAULT_LAYOUT

    def row(self, index: int) -> Tone | None:
        return next((tone for tone in self.rows if tone.index == index), None)

    @property
    def amplitude_sum(self) -> int:
        return sum(tone.amplitude for tone in self.rows)

    def amplitude_at(self, tone: Tone, segment: int | None) -> int:
        """``tone``'s amplitude before the trigger (``segment`` None) or while ``segment`` plays.

        A tone without a sequence keeps its initial amplitude (vendor manual §1: the
        sequence sets amplitude and phase constants per segment; a played sequence holds its last).
        """

        if segment is None or not tone.segments:
            return tone.amplitude
        return tone.sequence_amplitude[min(segment, tone.segments - 1)]

    def amplitude_peak(self) -> tuple[int, int | None]:
        """The largest sum of all tones' amplitudes at one time, and when: the segment (0-based), or None before the trigger.

        Each tone plays its own waveform, so the output does not clip only while the sum at
        every segment stays within the limit, not just the initial sum.
        """

        lengths = [tone.segments for tone in self.rows if tone.segments]
        played = min(self.segment_count, min(lengths)) if lengths else 0
        peak, when = sum(self.amplitude_at(tone, None) for tone in self.rows), None
        for segment in range(played):
            total = sum(self.amplitude_at(tone, segment) for tone in self.rows)
            if total > peak:
                peak, when = total, segment
        return peak, when

    def card_tuple(self) -> tuple[Any, ...]:
        rows = tuple(sorted((tone.card_tuple() for tone in self.rows), key=lambda item: item[0]))
        return (self.awg, rows, self.segment_ticks, self.segment_count)


def empty_awgs() -> tuple[AwgConfig, AwgConfig]:
    return AwgConfig(0), AwgConfig(1)


@dataclass(frozen=True)
class CardConfig:
    """Both outputs of one card."""

    awgs: tuple[AwgConfig, AwgConfig] = field(default_factory=empty_awgs)

    def awg(self, awg: int) -> AwgConfig:
        return self.awgs[awg_index(awg)]

    def with_awg(self, config: AwgConfig) -> "CardConfig":
        awgs = list(self.awgs)
        awgs[config.awg] = config
        return CardConfig((awgs[0], awgs[1]))

    def card_digest(self) -> str:
        """What the card holds when this is written: two configurations with one digest program it alike."""

        return _digest([awg.card_tuple() for awg in self.awgs])

    def digest(self) -> str:
        """The whole saved configuration: the card's part and v3's site map (the run record's identifier)."""

        sites = [[(tone.index, tone.site) for tone in sorted(awg.rows, key=lambda tone: tone.index) if tone.site]
                 for awg in self.awgs]
        return _digest([self.card_digest(), sites])


def _digest(value: object) -> str:
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=True, default=list)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def awg_index(awg: object) -> int:
    value = integer(awg, "awg")
    if value not in (0, 1):
        raise ValueError(f"awg must be 0 (AWG0, DAC1) or 1 (AWG1, DAC2), not {value}")
    return value


def tone_mode(mode: str) -> tuple[int, int, str]:
    if mode not in TONE_MODES:
        raise ValueError(f"tone mode must be one of {', '.join(TONE_MODES)}, not {mode!r}")
    return TONE_MODES[mode]


# ---------------------------------------------------------------- validation
def awg_issues(config: AwgConfig, channels: int) -> list[str]:
    """Why ``config`` may not be written to a card with ``channels`` tones per output (empty: it may).

    Refused, never cut down to fit: the operator is told and edits the table.
    """

    label = AWGS[config.awg]["label"]
    issues: list[str] = []
    seen: set[int] = set()
    for tone in config.rows:
        name = f"{label} tone {tone.index}"
        if tone.index in seen:
            issues.append(f"{name} appears twice")
        seen.add(tone.index)
        if not 0 <= tone.index < channels:
            issues.append(f"{name}: the tone number must be 0..{channels - 1} in this tone mode")
        if not 0 <= tone.frequency_hz <= INT32_MAX:
            issues.append(f"{name}: frequency must be 0..{INT32_MAX} Hz")
        if not 0 <= tone.amplitude <= AMPLITUDE_LIMIT:
            issues.append(f"{name}: amplitude must be 0..{AMPLITUDE_LIMIT}")
        if not INT32_MIN <= tone.phase <= INT32_MAX:
            issues.append(f"{name}: initial phase code is outside a 32-bit integer")
        lengths = {len(tone.sequence_ids), len(tone.sequence_amplitude), len(tone.sequence_phase)}
        if len(lengths) != 1:
            issues.append(f"{name}: its sequence numbers, amplitudes and phases differ in length")
        if tone.segments > SEGMENT_LIMIT:
            issues.append(f"{name}: {tone.segments} segments; the card holds at most {SEGMENT_LIMIT}")
        if any(not 0 <= value <= AMPLITUDE_LIMIT for value in tone.sequence_amplitude):
            issues.append(f"{name}: a segment amplitude is outside 0..{AMPLITUDE_LIMIT}")
        if any(not INT32_MIN <= value <= INT32_MAX for value in (*tone.sequence_ids, *tone.sequence_phase)):
            issues.append(f"{name}: a sequence number or phase change is outside a 32-bit integer")
    peak, when = config.amplitude_peak()
    if peak > AMPLITUDE_LIMIT:
        moment = "before the trigger (initial amplitudes)" if when is None else f"in segment {when}"
        issues.append(f"{label}: the tones' amplitudes add up to {peak} {moment}, more than {AMPLITUDE_LIMIT}")
    if not 1 <= config.segment_ticks <= INT32_MAX:
        issues.append(f"{label}: segment duration must be 1..{INT32_MAX} ticks of {TICK_NS} ns")
    lengths = [tone.segments for tone in config.rows if tone.segments]
    if lengths:
        # The vendor program caps its Sequency_Num at the shortest sequence the table loads.
        shortest = min(lengths)
        if not 1 <= config.segment_count <= min(shortest, SEGMENT_LIMIT):
            issues.append(f"{label}: segments played must be 1..{min(shortest, SEGMENT_LIMIT)} "
                          f"(the shortest loaded sequence has {shortest})")
    elif config.segment_count:
        issues.append(f"{label}: {config.segment_count} segments to play, but no tone has a sequence")
    return issues


def card_issues(config: CardConfig, channels: int) -> list[str]:
    return [issue for awg in config.awgs for issue in awg_issues(awg, channels)]


# --------------------------------------------------------------- persistence
def _tone_json(tone: Tone) -> dict[str, Any]:
    # Deviations only: a tone without a sequence or a site says nothing of them.
    item: dict[str, Any] = {"index": tone.index, "frequency_hz": tone.frequency_hz,
                            "amplitude": tone.amplitude, "phase": tone.phase}
    if tone.segments:
        item["sequence"] = {"ids": list(tone.sequence_ids), "amplitude": list(tone.sequence_amplitude),
                            "phase": list(tone.sequence_phase)}
    if tone.site is not None:
        item["site"] = list(tone.site)
    return item


def _layout_json(layout: CsvLayout) -> dict[str, Any]:
    return {name: getattr(layout, name) for name in ("bom", "newline", "final_newline", "header", "pad_to")
            if getattr(layout, name) != getattr(DEFAULT_LAYOUT, name)}


def config_json(config: CardConfig) -> dict[str, Any]:
    """The saved form: a readable JSON document."""

    awgs = []
    for awg in config.awgs:
        item: dict[str, Any] = {"awg": awg.awg, "segment_ticks": awg.segment_ticks, "segment_count": awg.segment_count,
                                "rows": [_tone_json(tone) for tone in awg.rows]}
        if awg.source:
            item["source"] = awg.source
        layout = _layout_json(awg.layout)
        if layout:
            item["csv_layout"] = layout
        awgs.append(item)
    return {"format": FORMAT, "version": VERSION, "awgs": awgs}


def _ints(values: object, what: str) -> tuple[int, ...]:
    if not isinstance(values, list):
        raise ValueError(f"{what} must be a list")
    return tuple(integer(value, what) for value in values)


def _known(item: Mapping[str, Any], names: Iterable[str], what: str) -> None:
    extra = set(item) - set(names)
    if extra:
        raise ValueError(f"{what} has unknown fields {sorted(extra)}")


def config_from_json(document: object) -> CardConfig:
    """The saved form read back; refuses anything it would not have written."""

    if not isinstance(document, dict) or document.get("format") != FORMAT or document.get("version") != VERSION:
        raise ValueError(f"not a {FORMAT} version {VERSION} document")
    _known(document, ("format", "version", "awgs"), "the configuration")
    items = document.get("awgs")
    if not isinstance(items, list) or len(items) != 2:
        raise ValueError("the configuration must hold both outputs")
    awgs = []
    for number, item in enumerate(items):
        if not isinstance(item, dict) or item.get("awg") != number:
            raise ValueError(f"output {number} is missing or out of order")
        _known(item, ("awg", "segment_ticks", "segment_count", "rows", "source", "csv_layout"), f"AWG{number}")
        rows = []
        for row in item.get("rows", []):
            if not isinstance(row, dict):
                raise ValueError(f"AWG{number} has a row that is not an object")
            _known(row, ("index", "frequency_hz", "amplitude", "phase", "sequence", "site"), f"AWG{number} row")
            sequence = row.get("sequence", {"ids": [], "amplitude": [], "phase": []})
            if not isinstance(sequence, dict):
                raise ValueError(f"AWG{number} row sequence must be an object")
            _known(sequence, ("ids", "amplitude", "phase"), f"AWG{number} row sequence")
            site = row.get("site")
            if site is not None:
                site = _ints(site, "site")
                if len(site) != 2:
                    raise ValueError("a site is (row, column)")
            rows.append(Tone(integer(row["index"], "index"), integer(row["frequency_hz"], "frequency_hz"),
                             integer(row["amplitude"], "amplitude"), integer(row["phase"], "phase"),
                             _ints(sequence.get("ids", []), "sequence ids"), _ints(sequence.get("amplitude", []), "sequence amplitude"),
                             _ints(sequence.get("phase", []), "sequence phase"), None if site is None else (site[0], site[1])))
        layout_items = item.get("csv_layout", {})
        if not isinstance(layout_items, dict):
            raise ValueError("csv_layout must be an object")
        _known(layout_items, ("bom", "newline", "final_newline", "header", "pad_to"), "csv_layout")
        layout = replace(DEFAULT_LAYOUT, **layout_items)
        awgs.append(AwgConfig(number, tuple(rows), integer(item["segment_ticks"], "segment_ticks"),
                              integer(item["segment_count"], "segment_count"), str(item.get("source", "")), layout))
    return CardConfig((awgs[0], awgs[1]))


__all__ = ["AMPLITUDE_LIMIT", "AWGS", "AwgConfig", "BOTH_TRIGGER_INPUT", "CardConfig", "CsvLayout", "DEFAULT_LAYOUT",
           "SEGMENT_LIMIT", "TICK_NS", "TONE_MODES", "Tone", "awg_index", "awg_issues", "card_issues", "config_from_json",
           "config_json", "integer", "tone_mode"]
