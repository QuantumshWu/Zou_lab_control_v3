"""One addressing card's configuration: per output a tone table and a program of periods, and one shape library.

The card (Biaozhang PXIED01GXZ, addressing firmware V2.1.x) plays, on each of its two
outputs AWG0 (DAC1) and AWG1 (DAC2), a sum of tones.  On the card each tone has a fixed
frequency, an initial amplitude (played until the trigger) and phase, and a sequence of up to 4096 segments (a
target amplitude and a phase change each, every segment a whole number of 4 ns ticks).

v3 does not keep those sequences: it keeps what they are made of (SPEC §1.2) --

* the tone table: each tone's frequency, idle amplitude and initial phase (codes), a label;
* the shape library (one per card, shared by both outputs): a shape is a few samples of
  normalised amplitude (0..1) and optionally phase, one every ``sample_ns``;
* the program: periods in order, end to end, and blocks of periods repeated N times.  A period holds gates
  (a gate plays a shape on some tones, scaled to a peak amplitude) that all start when the period starts; it
  lasts as long as its longest shape.  A period with no gates is a wait of its own ``duration_ns``.

:func:`~.compile.compile_awg` derives the grid from the program and places it there; writing, exporting,
previewing and checking all use that one result.  Every amplitude is the card's code
(1/32767 of 1 Vpp), a gate's phase is in the sequence's unit (1/4096 of 90 degrees),
and a tone's initial phase is a raw code whose full scale the vendor does not document.
Everything here is data; nothing touches a card.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from typing import Any, Iterable, Mapping

#: One segment tick: the segment length's unit (vendor manual: "单位 x4ns").
TICK_NS = 4
#: The sum of one output's amplitudes at any time may not exceed this (vendor manual).
AMPLITUDE_LIMIT = 32767
DEFAULT_IDLE_ON = 30
#: Segments one tone's sequence holds (vendor manual: "最大可设置 4096 段").
SEGMENT_LIMIT = 4096
#: Ticks one segment lasts at most.  The firmware keeps a segment's length in a 10-bit field and the played count
#: (segments minus one) in a 12-bit one (addressing firmware 2.1.3's debug signal table: awg_block_i/seq_clk_len[9:0],
#: awg0_seq_num[11:0]); the counter card's SDK writes the same value as a 10-bit "time_interval: 0-1023".  A larger
#: segment length is cut by the hardware (and, written through awg_sequency_time_set, spills into the mode bits).
SEGMENT_TICK_LIMIT = 1023
#: The longest sequence the card plays: 4096 segments of 1023 ticks (~16.76 ms).
LONGEST_SEQUENCE_NS = SEGMENT_LIMIT * SEGMENT_TICK_LIMIT * TICK_NS
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1

#: Tones per output: the card's 2 x 64 mode, the one the vendor program's PC path uses (it never calls setParams,
#: whose 1 x 128 mode v3 does not offer).
CHANNELS = 64

#: The two outputs and the panel connectors that belong to them (vendor manual §2).
AWGS: tuple[dict[str, Any], ...] = (
    {"awg": 0, "label": "AWG0 (DAC1)", "trigger_input": "DIO7"},
    {"awg": 1, "label": "AWG1 (DAC2)", "trigger_input": "DIO8"},
)
#: The input that triggers both outputs at once (vendor manual §2: DIO6, "两维同时重排"; the lab's trigger line).
BOTH_TRIGGER_INPUT = "DIO6"


def trigger_words(awgs: list[int]) -> str:
    """What starts these outputs, as the operator reads it: ``DIO7 (or DIO6: both outputs)``."""

    return " / ".join(AWGS[awg]["trigger_input"] for awg in awgs) + f" (or {BOTH_TRIGGER_INPUT}: both outputs)"

FORMAT = "zlc.addressing.configuration"
#: 2: the segment grid is derived from the program, no longer kept; 3: a tone's "amplitude" is "idle"; 4: no output
#: "repeat" (the card has no looping), and a tone's idle holds outside its gates too; 5: the program is periods (no gap,
#: no "with previous") (an older file is not read).
VERSION = 5


def integer(value: object, what: str) -> int:
    """``value`` as an int, refusing anything that is not a whole number (a bool included)."""

    if isinstance(value, bool):
        raise ValueError(f"{what} must be a whole number, not {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{what} must be a whole number, not {value!r}")


def fraction(value: object, what: str) -> float:
    """``value`` as a finite number in 0..1."""

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{what} must be a number in 0..1, not {value!r}")
    return float(value)


def amplitude_code(value: object, what: str) -> int:
    code = integer(value, what)
    if not 0 <= code <= AMPLITUDE_LIMIT:
        raise ValueError(f"{what} must be 0..{AMPLITUDE_LIMIT}, not {code}")
    return code


@dataclass(frozen=True)
class Tone:
    """One tone of an output: the vendor's 子波, its index the channel (通道号)."""

    index: int
    frequency_hz: int = 0
    #: Idle: the amplitude the tone holds outside its gates -- before the trigger (the DLL's ssb_param_set amp), between
    #: gates and after the last (compile.py) -- and all the time when no gate plays it; code.  0 by default: a tone is dark
    #: outside its gates; a value keeps it on (the vendor program's "always on").
    idle: int = 0
    #: Initial phase, the card's raw code (full scale not documented by the vendor).
    phase: int = 0
    #: What the operator calls it (an atom, a site): v3's own, never sent to the card.
    label: str = ""
    #: An empty mode on construction is a legacy numeric idle. Keep that representation readable.
    idle_mode: str = ""
    idle_custom: int | None = None

    def __post_init__(self) -> None:
        mode = self.idle_mode or ("custom" if self.idle else "off")
        if mode not in ("off", "on", "custom"):
            raise ValueError(f"idle_mode must be off, on or custom, not {mode!r}")
        custom = (self.idle if mode == "custom" else 0) if self.idle_custom is None else self.idle_custom
        object.__setattr__(self, "idle_mode", mode)
        object.__setattr__(self, "idle_custom", integer(custom, "idle_custom"))


@dataclass(frozen=True)
class Shape:
    """What a pulse looks like: normalised amplitude samples, optional phase samples, one every ``sample_ns``."""

    name: str
    samples_amplitude: tuple[float, ...]
    sample_ns: int
    #: Phase samples in the sequence's unit (1/4096 of 90 degrees), added to the gate's phase; None: flat.
    samples_phase: tuple[int, ...] | None = None
    #: The file it was read from (its name), for the operator.
    source: str = ""

    @property
    def duration_ns(self) -> int:
        return len(self.samples_amplitude) * self.sample_ns


@dataclass(frozen=True)
class Gate:
    """One shape played on some tones from the start of its period: scaled so its peak is ``scale``, phase-shifted by
    ``phase``.  After the shape the tones hold their idle until the period ends."""

    tones: tuple[int, ...]
    shape: str
    scale: int
    phase: int = 0


@dataclass(frozen=True)
class Period:
    """Gates that start together; the period lasts as long as its longest shape.  With no gates, a wait of
    ``duration_ns`` (every tone at its idle); a period with gates has no duration of its own (0)."""

    gates: tuple[Gate, ...] = ()
    duration_ns: int = 0


@dataclass(frozen=True)
class Repeat:
    """Periods played ``repeat`` times in a row (one level: a block holds periods only)."""

    repeat: int
    items: tuple[Period, ...]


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
    """One output: its tone table (in the table's own order) and its program; its grid is derived when compiled."""

    awg: int
    tones: tuple[Tone, ...] = ()
    program: tuple[Period | Repeat, ...] = ()
    #: The vendor CSV the table came from (its file name), for the operator; empty when built here.
    source: str = ""
    layout: CsvLayout = DEFAULT_LAYOUT
    idle_on: int = DEFAULT_IDLE_ON

    def __post_init__(self) -> None:
        amplitude_code(self.idle_on, "idle_on")
        tones = []
        for tone in self.tones:
            idle = {"off": 0, "on": self.idle_on, "custom": tone.idle_custom}[tone.idle_mode]
            tones.append(tone if tone.idle == idle else replace(tone, idle=idle))
        object.__setattr__(self, "tones", tuple(tones))

    def tone(self, index: int) -> Tone | None:
        return next((tone for tone in self.tones if tone.index == index), None)


def empty_awgs() -> tuple[AwgConfig, AwgConfig]:
    return AwgConfig(0), AwgConfig(1)


@dataclass(frozen=True)
class CardConfig:
    """Both outputs of one card and the shapes their programs use."""

    awgs: tuple[AwgConfig, AwgConfig] = field(default_factory=empty_awgs)
    shapes: tuple[Shape, ...] = ()

    def awg(self, awg: int) -> AwgConfig:
        return self.awgs[awg_index(awg)]

    def with_awg(self, config: AwgConfig) -> "CardConfig":
        awgs = list(self.awgs)
        awgs[config.awg] = config
        return replace(self, awgs=(awgs[0], awgs[1]))

    def shape(self, name: str) -> Shape | None:
        return next((shape for shape in self.shapes if shape.name == name), None)

    def digest(self) -> str:
        """The whole saved configuration (the run record's identifier)."""

        return digest(config_json(self))


def digest(value: object) -> str:
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=True, sort_keys=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def awg_index(awg: object) -> int:
    value = integer(awg, "awg")
    if value not in (0, 1):
        raise ValueError(f"awg must be 0 (AWG0, DAC1) or 1 (AWG1, DAC2), not {value}")
    return value


# ------------------------------------------------------------ program as data
_GATE_KEYS = ("tones", "shape", "scale", "phase")


def _known(item: Mapping[str, Any], names: Iterable[str], what: str) -> None:
    extra = set(item) - set(names)
    if extra:
        raise ValueError(f"{what} has unknown fields {sorted(extra)}")


def gate_from_json(item: object, what: str) -> Gate:
    if not isinstance(item, Mapping):
        raise ValueError(f"{what} must be an object")
    _known(item, _GATE_KEYS, what)
    for name in ("tones", "shape", "scale"):
        if name not in item:
            raise ValueError(f"{what} needs {name}")
    tones = item["tones"]
    if not isinstance(tones, (list, tuple)):
        raise ValueError(f"{what}: tones must be a list of tone numbers")
    numbers = tuple(integer(tone, f"{what} tone") for tone in tones)
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{what}: a tone is named twice")
    if not isinstance(item["shape"], str):
        raise ValueError(f"{what}: shape must be a shape's name")
    return Gate(numbers, item["shape"], integer(item["scale"], f"{what} scale"), integer(item.get("phase", 0), f"{what} phase"))


def period_from_json(item: object, what: str) -> Period:
    if not isinstance(item, Mapping):
        raise ValueError(f"{what} must be a period {{gates, duration_ns?}}")
    if "repeat" in item or "items" in item:
        raise ValueError(f"{what}: a repeat block holds periods only (blocks are not nested)")
    _known(item, ("gates", "duration_ns"), what)
    gates = item.get("gates", [])
    if not isinstance(gates, (list, tuple)):
        raise ValueError(f"{what}: gates must be a list")
    return Period(tuple(gate_from_json(gate, f"{what}, gate {k + 1}") for k, gate in enumerate(gates)),
                  integer(item.get("duration_ns", 0), f"{what} duration_ns"))


def program_from_json(items: object) -> tuple[Period | Repeat, ...]:
    """A program as the window sends it: periods ``{gates: [{tones, shape, scale, phase?}], duration_ns?}`` and blocks
    ``{repeat, items: [period, ...]}``; anything else is refused.  A gate with no tones or no shape yet, a period with
    no gates and no duration yet, or a block with no periods yet, is a draft the compiler lists, not a refusal here
    (SPEC §7.2)."""

    if not isinstance(items, (list, tuple)):
        raise ValueError("a program is a list of periods and repeat blocks")
    program: list[Period | Repeat] = []
    for number, item in enumerate(items):
        what = f"program row {number + 1}"
        if isinstance(item, Mapping) and "repeat" in item:
            _known(item, ("repeat", "items"), what)
            count = integer(item["repeat"], f"{what} repeat")
            inner = item.get("items")
            if not isinstance(inner, (list, tuple)):
                raise ValueError(f"{what}: a repeat block's items are a list of periods")
            program.append(Repeat(count, tuple(period_from_json(period, f"{what}, period {k + 1}") for k, period in enumerate(inner))))
        else:
            program.append(period_from_json(item, what))
    return tuple(program)


def gate_json(gate: Gate) -> dict[str, Any]:
    return {"tones": list(gate.tones), "shape": gate.shape, "scale": gate.scale, "phase": gate.phase}


def period_json(period: Period) -> dict[str, Any]:
    item: dict[str, Any] = {"gates": [gate_json(gate) for gate in period.gates]}
    if period.duration_ns:
        item["duration_ns"] = period.duration_ns
    return item


def program_json(program: tuple[Period | Repeat, ...]) -> list[dict[str, Any]]:
    return [{"repeat": item.repeat, "items": [period_json(period) for period in item.items]} if isinstance(item, Repeat)
            else period_json(item) for item in program]


def periods(item: Period | Repeat) -> tuple[Period, ...]:
    """The periods of one program row: a block's, or the row itself."""

    return item.items if isinstance(item, Repeat) else (item,)


def with_gates(item: Period | Repeat, change) -> Period | Repeat:
    """One program row with ``change`` applied to every gate in it."""

    def period(each: Period) -> Period:
        return replace(each, gates=tuple(change(gate) for gate in each.gates))

    return Repeat(item.repeat, tuple(period(each) for each in item.items)) if isinstance(item, Repeat) else period(item)


def shape_from_samples(name: object, amplitude: Iterable[object], sample_ns: object, phase: Iterable[object] | None = None,
                       source: str = "") -> Shape:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("a shape needs a name with no surrounding space")
    samples = tuple(fraction(value, f"shape {name!r} amplitude point") for value in amplitude)
    if not samples:
        raise ValueError(f"shape {name!r} has no points")
    spacing = integer(sample_ns, f"shape {name!r} sample_ns")
    if spacing <= 0 or spacing % TICK_NS:
        raise ValueError(f"shape {name!r}: {spacing} ns per point; the card's segments are whole numbers of "
                         f"{TICK_NS} ns, so the length per point must be a positive multiple of {TICK_NS} ns")
    phases = None if phase is None else tuple(integer(value, f"shape {name!r} phase point") for value in phase)
    if phases is not None and len(phases) != len(samples):
        raise ValueError(f"shape {name!r}: {len(phases)} phase points for {len(samples)} amplitude points")
    return Shape(name, samples, spacing, phases, str(source))


# --------------------------------------------------------------- persistence
def _tone_json(tone: Tone) -> dict[str, Any]:
    item: dict[str, Any] = {"index": tone.index, "frequency_hz": tone.frequency_hz, "idle": tone.idle, "phase": tone.phase}
    # A legacy numeric idle already represents Off (0) or Custom (>0). Keep its saved digest.
    if tone.idle_mode != ("custom" if tone.idle else "off"):
        item["idle_mode"] = tone.idle_mode
    if tone.idle_mode != "custom" and tone.idle_custom:
        item["idle_custom"] = tone.idle_custom
    if tone.label:
        item["label"] = tone.label
    return item


def _shape_json(shape: Shape) -> dict[str, Any]:
    item: dict[str, Any] = {"name": shape.name, "sample_ns": shape.sample_ns, "samples_amplitude": list(shape.samples_amplitude)}
    if shape.samples_phase is not None:
        item["samples_phase"] = list(shape.samples_phase)
    if shape.source:
        item["source"] = shape.source
    return item


def _layout_json(layout: CsvLayout) -> dict[str, Any]:
    return {name: getattr(layout, name) for name in ("bom", "newline", "final_newline", "header", "pad_to")
            if getattr(layout, name) != getattr(DEFAULT_LAYOUT, name)}


def config_json(config: CardConfig) -> dict[str, Any]:
    """The saved form: one self-contained JSON document (shapes included); defaults are left out."""

    awgs = []
    for awg in config.awgs:
        item: dict[str, Any] = {"awg": awg.awg,
                                "tones": [_tone_json(tone) for tone in awg.tones], "program": program_json(awg.program)}
        if awg.source:
            item["source"] = awg.source
        if awg.idle_on != DEFAULT_IDLE_ON:
            item["idle_on"] = awg.idle_on
        layout = _layout_json(awg.layout)
        if layout:
            item["csv_layout"] = layout
        awgs.append(item)
    return {"format": FORMAT, "version": VERSION, "shapes": [_shape_json(shape) for shape in config.shapes], "awgs": awgs}


def config_from_json(document: object) -> CardConfig:
    """The saved form read back; refuses anything it would not have written."""

    if not isinstance(document, dict) or document.get("format") != FORMAT or document.get("version") != VERSION:
        raise ValueError(f"not a {FORMAT} version {VERSION} document")
    _known(document, ("format", "version", "shapes", "awgs"), "the configuration")
    shapes = []
    for item in document.get("shapes", []):
        if not isinstance(item, dict):
            raise ValueError("a shape must be an object")
        _known(item, ("name", "sample_ns", "samples_amplitude", "samples_phase", "source"), "a shape")
        shapes.append(shape_from_samples(item.get("name"), item.get("samples_amplitude", []), item.get("sample_ns"),
                                         item.get("samples_phase"), str(item.get("source", ""))))
    items = document.get("awgs")
    if not isinstance(items, list) or len(items) != 2:
        raise ValueError("the configuration must hold both outputs")
    awgs = []
    for number, item in enumerate(items):
        if not isinstance(item, dict) or item.get("awg") != number:
            raise ValueError(f"output {number} is missing or out of order")
        _known(item, ("awg", "tones", "program", "source", "csv_layout", "idle_on"), f"AWG{number}")
        tones = []
        for row in item.get("tones", []):
            if not isinstance(row, dict):
                raise ValueError(f"AWG{number} has a tone that is not an object")
            _known(row, ("index", "frequency_hz", "idle", "phase", "label", "idle_mode", "idle_custom"), f"AWG{number} tone")
            tones.append(Tone(integer(row["index"], "index"), integer(row["frequency_hz"], "frequency_hz"),
                              integer(row["idle"], "idle"), integer(row["phase"], "phase"), str(row.get("label", "")),
                              row.get("idle_mode", ""), amplitude_code(row["idle_custom"], "idle_custom") if "idle_custom" in row else None))
        layout_items = item.get("csv_layout", {})
        if not isinstance(layout_items, dict):
            raise ValueError("csv_layout must be an object")
        _known(layout_items, ("bom", "newline", "final_newline", "header", "pad_to"), "csv_layout")
        awgs.append(AwgConfig(number, tuple(tones), program_from_json(item.get("program", [])), str(item.get("source", "")),
                              replace(DEFAULT_LAYOUT, **layout_items), amplitude_code(item.get("idle_on", DEFAULT_IDLE_ON), "idle_on")))
    return CardConfig((awgs[0], awgs[1]), tuple(shapes))


__all__ = ["AMPLITUDE_LIMIT", "AWGS", "AwgConfig", "BOTH_TRIGGER_INPUT", "CHANNELS", "LONGEST_SEQUENCE_NS", "SEGMENT_TICK_LIMIT", "CardConfig", "CsvLayout", "DEFAULT_LAYOUT", "Gate",
           "INT32_MAX", "INT32_MIN", "Period", "Repeat", "SEGMENT_LIMIT", "Shape", "TICK_NS", "Tone", "awg_index",
           "config_from_json", "config_json", "digest", "fraction", "gate_json", "integer", "period_from_json", "period_json", "periods",
           "program_from_json", "program_json", "with_gates",
           "shape_from_samples", "trigger_words"]
