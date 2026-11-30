"""The vendor's CSV table (the lab's existing waveforms), read and written without loss.

One line per tone after a header line the vendor program skips:
``重排使能,通道号,频率,幅度,初始相位,组数,`` then, per segment, ``序列号,幅度,相位``
(vendor manual §3.3).  A tone without a sequence leaves 组数 empty.  Segment
duration and the number of segments played are not in the file (the vendor program
sets them on its own panel).

The first column, 重排使能, is the DLL's ra_en ("允许重排", DLL description #13), which
is not a fact of its own here: a tone plays a sequence exactly when it has one.  A
row that carries segments under 重排使能 0 is a sequence the card would not play: it
is not loaded, and the import says so for that row; a row with 重排使能 1 and no
segments is said too (it is written back as 0).

Files come UTF-8 with a BOM and CRLF lines, either with each line as long as its
own cells or, once a spreadsheet has saved them, every line padded with empty cells
to the longest; the layout read is kept (:class:`~.config.CsvLayout`) so a table
read and written again is the same bytes.
"""

from __future__ import annotations

import re

from .config import CsvLayout, Tone

_BOM = "﻿"
_INTEGER = re.compile(r"-?\d+")


def _cell(cells: list[str], column: int, line: int, what: str) -> int:
    if column >= len(cells) or not _INTEGER.fullmatch(cells[column]):
        found = cells[column] if column < len(cells) else "nothing"
        raise ValueError(f"line {line}: {what} (column {column + 1}) must be a whole number, found {found!r}")
    return int(cells[column])


def parse_csv(data: bytes) -> tuple[tuple[Tone, ...], CsvLayout, dict[int, str]]:
    """The tones of one vendor table, how the file was laid out, and what was not taken from a row as written (tone -> why)."""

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
    rows: list[Tone] = []
    notes: dict[int, str] = {}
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
        if count and not enabled:
            notes[index] = (f"line {number}: 重排使能 is 0, so its {count} segments were not loaded "
                            "(the card does not play a sequence that is not enabled)")
            values = []
        elif enabled and not count:
            notes[index] = f"line {number}: 重排使能 is 1 but the row has no segments; it is written back as 0"
        rows.append(Tone(index, frequency, amplitude, phase, tuple(values[0::3]), tuple(values[1::3]), tuple(values[2::3])))
    width = max(widths)
    padded = all(item == width for item in widths) and width > min(natural)
    header = ",".join(header_cells[:natural[0]]) if padded else lines[0]
    return tuple(rows), CsvLayout(bom, newline, final_newline, header, width if padded else None), notes


def _trailing_blanks(cells: list[str]) -> int:
    count = 0
    for cell in reversed(cells[1:]):
        if cell != "":
            break
        count += 1
    return count


def format_csv(rows: tuple[Tone, ...], layout: CsvLayout) -> bytes:
    """One vendor table, laid out as ``layout`` says (the vendor's own layout by default)."""

    lines = [layout.header.split(",")]
    for tone in rows:
        cells = ["1" if tone.segments else "0", str(tone.index), str(tone.frequency_hz), str(tone.amplitude), str(tone.phase),
                 str(tone.segments) if tone.segments else ""]
        for item in zip(tone.sequence_ids, tone.sequence_amplitude, tone.sequence_phase):
            cells.extend(str(value) for value in item)
        lines.append(cells)
    if layout.pad_to is not None:
        width = max(layout.pad_to, *(len(cells) for cells in lines))
        lines = [cells + [""] * (width - len(cells)) for cells in lines]
    text = layout.newline.join(",".join(cells) for cells in lines)
    if layout.final_newline:
        text += layout.newline
    return ((_BOM if layout.bom else "") + text).encode("utf-8")


__all__ = ["format_csv", "parse_csv"]
