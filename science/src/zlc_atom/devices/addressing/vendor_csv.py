"""The vendor's CSV table (the lab's existing waveforms): read into a configuration, written from a compiled one.

One line per tone after a header line the vendor program skips:
``重排使能,通道号,频率,幅度,初始相位,组数,`` then, per segment, ``序列号,幅度,相位``
(vendor manual §3.3).  A tone without a sequence leaves 组数 empty.  Segment
duration and the number of segments played are not in the file.

Importing does not take a second path (SPEC §1.2): the table becomes the output's
tone table, one shape per tone with a sequence (``<file>#<tone>``, amplitude
normalised to the row's peak, a sample per segment of the duration the operator
names) and one period holding a gate per such tone (scale = the row's peak).  Exporting
writes the compiled result.  The first column, 重排使能, is the DLL's ra_en (#13
"允许重排"): a tone has a sequence exactly when a gate plays it, so it is written as
whether the tone has one, and a row that carries segments under 重排使能 0 is a
sequence the card would not play: it is not loaded, and the import says so.

Files come UTF-8 with a BOM and CRLF lines, either with each line as long as its own
cells or, once a spreadsheet has saved them, every line padded with empty cells to the
longest; the layout read is kept (:class:`~.config.CsvLayout`), so a table imported and
exported unchanged is the same bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .compile import CompiledAwg, phases_from_card
from .config import TICK_NS, AwgConfig, CsvLayout, Gate, Period, Shape, Tone, shape_from_samples

_BOM = "﻿"
_INTEGER = re.compile(r"-?\d+")


@dataclass(frozen=True)
class VendorRow:
    """One line of the table as written."""

    enabled: int
    index: int
    frequency_hz: int
    amplitude: int
    phase: int
    ids: tuple[int, ...] = ()
    amplitudes: tuple[int, ...] = ()
    phases: tuple[int, ...] = ()


def _cell(cells: list[str], column: int, line: int, what: str) -> int:
    if column >= len(cells) or not _INTEGER.fullmatch(cells[column]):
        found = cells[column] if column < len(cells) else "nothing"
        raise ValueError(f"line {line}: {what} (column {column + 1}) must be a whole number, found {found!r}")
    return int(cells[column])


def _trailing_blanks(cells: list[str]) -> int:
    count = 0
    for cell in reversed(cells[1:]):
        if cell != "":
            break
        count += 1
    return count


def parse_csv(data: bytes) -> tuple[tuple[VendorRow, ...], CsvLayout]:
    """The rows of one vendor table as written, and how the file was laid out."""

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"the table is not UTF-8 text ({error})") from error
    bom = text.startswith(_BOM)
    if bom:
        text = text[1:]
    newline = "\r\n" if "\r\n" in text else "\n"
    final_newline = text.endswith(newline)
    lines = text.split(newline)
    if final_newline:
        lines.pop()
    if not lines or not lines[0].strip():
        raise ValueError("the table is empty: its first line is the header")
    header_cells = lines[0].split(",")
    if _INTEGER.fullmatch(header_cells[0].strip()):
        raise ValueError("the first line is data, but the vendor program skips the first line as the header")
    widths = [len(header_cells)]
    natural = [len(header_cells) - _trailing_blanks(header_cells)]
    rows: list[VendorRow] = []
    seen: set[int] = set()
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip(","):
            raise ValueError(f"line {number} is empty")
        cells = line.split(",")
        enabled = _cell(cells, 0, number, "重排使能 (sequence enable)")
        if enabled not in (0, 1):
            raise ValueError(f"line {number}: 重排使能 must be 0 or 1, found {enabled}")
        index = _cell(cells, 1, number, "通道号 (tone)")
        if index in seen:
            raise ValueError(f"line {number}: tone {index} appears twice")
        seen.add(index)
        frequency, amplitude = _cell(cells, 2, number, "频率 (frequency)"), _cell(cells, 3, number, "幅度 (amplitude)")
        phase = _cell(cells, 4, number, "初始相位 (initial phase)")
        count = 0 if len(cells) <= 5 or cells[5] == "" else _cell(cells, 5, number, "组数 (segments)")
        if count < 0:
            raise ValueError(f"line {number}: 组数 must not be negative")
        values = [_cell(cells, 6 + k, number, "a segment value") for k in range(3 * count)]
        used = 6 + 3 * count
        if any(cell != "" for cell in cells[used:]):
            raise ValueError(f"line {number}: cells after its {count} segments must be empty")
        widths.append(len(cells))
        natural.append(used)
        rows.append(VendorRow(enabled, index, frequency, amplitude, phase,
                              tuple(values[0::3]), tuple(values[1::3]), tuple(values[2::3])))
    width = max(widths)
    padded = all(item == width for item in widths) and width > min(natural)
    header = ",".join(header_cells[:natural[0]]) if padded else lines[0]
    return tuple(rows), CsvLayout(bom, newline, final_newline, header, width if padded else None)


def format_csv(rows: tuple[VendorRow, ...], layout: CsvLayout) -> bytes:
    """One vendor table, laid out as ``layout`` says (the vendor's own layout by default)."""

    lines = [layout.header.split(",")]
    for row in rows:
        cells = [str(row.enabled), str(row.index), str(row.frequency_hz), str(row.amplitude), str(row.phase),
                 str(len(row.ids)) if row.ids else ""]
        for item in zip(row.ids, row.amplitudes, row.phases):
            cells.extend(str(value) for value in item)
        lines.append(cells)
    if layout.pad_to is not None:
        width = max(layout.pad_to, *(len(cells) for cells in lines))
        lines = [cells + [""] * (width - len(cells)) for cells in lines]
    text = layout.newline.join(",".join(cells) for cells in lines)
    if layout.final_newline:
        text += layout.newline
    return ((_BOM if layout.bom else "") + text).encode("utf-8")


#: Said once when a table's 幅度 column holds a non-zero level that was not taken as idle.
IDLE_NOT_LOADED = ("the file's 幅度 column (pre-trigger level) was not loaded: idle is 0 for every tone; set Idle (outside "
                   "gates) by hand to keep a tone on outside its gates")


def import_table(data: bytes, awg: int, file_name: str,
                 segment_ns: int) -> tuple[AwgConfig, tuple[Shape, ...], dict[int, str], bool]:
    """A vendor table as one output's configuration: its tones, the shapes it brings, one period with a gate each.

    Also answers what was not taken from a row as written (tone -> why), and whether the table's 幅度 column (the
    level a tone plays before the trigger) held a non-zero value: it is never taken as idle, so every tone is dark
    outside its gates (a tone kept on is set by hand).
    """

    if segment_ns <= 0 or segment_ns % TICK_NS:
        raise ValueError(f"the segment duration must be a positive multiple of {TICK_NS} ns, not {segment_ns} ns")
    rows, layout = parse_csv(data)
    notes: dict[int, str] = {}
    shapes: list[Shape] = []
    gates: list[Gate] = []
    lengths = sorted({len(row.ids) for row in rows if row.ids and row.enabled})
    for row in rows:
        segments = len(row.ids)
        if segments and not row.enabled:
            notes[row.index] = (f"重排使能 is 0, so its {segments} segments were not loaded "
                                "(the card does not play a sequence that is not enabled)")
            continue
        if row.enabled and not segments:
            notes[row.index] = "重排使能 is 1 but the row has no segments: it is written back as 0"
            continue
        if not segments:
            continue
        said = []
        if row.ids != tuple(range(segments)):
            said.append(f"its 序列号 are not 0..{segments - 1}: they are written back as 0..{segments - 1}")
        if segments < lengths[-1]:
            said.append(f"its {segments} segments are fewer than the table's longest ({lengths[-1]}): "
                        "it plays amplitude 0 after them")
        if said:
            notes[row.index] = "; ".join(said)
        if any(value < 0 for value in row.amplitudes):
            raise ValueError(f"tone {row.index}: a segment amplitude is negative")
        peak = max(row.amplitudes)
        phases = phases_from_card(row.phases)
        name = f"{file_name}#{row.index}"
        shapes.append(shape_from_samples(name, (value / peak if peak else 0.0 for value in row.amplitudes), segment_ns,
                                         phases if any(phases) else None, file_name))
        gates.append(Gate((row.index,), name, peak))
    tones = tuple(Tone(row.index, row.frequency_hz, 0, row.phase) for row in rows)
    # The table's sequences all start at the trigger: one period, a gate per sequenced tone (each its own shape).
    program = (Period(tuple(gates)),) if gates else ()
    return (AwgConfig(awg, tones, program, file_name, layout), tuple(shapes), notes,
            any(row.amplitude for row in rows))


def export_table(compiled: CompiledAwg, layout: CsvLayout) -> bytes:
    """The compiled output as the vendor's table (重排使能 = whether the tone has a sequence, 幅度 = its idle)."""

    if not compiled.ok:
        raise ValueError("not exported: " + "; ".join(compiled.issues))
    rows = []
    for tone in compiled.tones:
        amplitudes, phases = compiled.sequences.get(tone.index, ((), ()))
        rows.append(VendorRow(1 if amplitudes else 0, tone.index, tone.frequency_hz, tone.idle, tone.phase,
                              tuple(range(len(amplitudes))), amplitudes, phases))
    return format_csv(tuple(rows), layout)


__all__ = ["IDLE_NOT_LOADED", "VendorRow", "export_table", "format_csv", "import_table", "parse_csv"]
