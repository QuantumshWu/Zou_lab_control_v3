"""The one compiler: an output's program placed on its segment grid.

Writing to the card, exporting the vendor CSV, the editor's preview and its checks all
read :func:`compile_awg`'s result; nothing else turns a program into segments (SPEC §1.2).

The program is periods end to end: every gate of a period starts when the period starts, a period
lasts as long as its longest shape, and a period with no gates is a wait of its ``duration_ns``.

The grid is not a setting: it is derived (:func:`program_grid`).  Every period starts at a
sum of shape durations and waits and every sample lasts its shape's ``sample_ns``, so the
program is exactly representable on segments of ``g`` ns if and only if ``g`` divides every
``sample_ns`` of a shape the program plays and every wait.  The coarsest
such ``g`` is their greatest common divisor: a coarser grid cannot hold the program, a finer
one plays the same waveform with more segments of the card's 4096.  The card's own limits are
its 4 ns tick (every ``sample_ns`` and wait a whole number of ticks) and its longest segment,
1023 ticks (4092 ns: a 10-bit field in the firmware, ``config.SEGMENT_TICK_LIMIT``).  When the
gcd is longer, the grid is its largest divisor of at most 1023 ticks: every sample and wait is
still a whole number of segments (a sample spans several), so the program stays exact, with no
interpolation, on the coarsest grid the card can play.  A sequence is therefore at most 4096 x
1023 x 4 ns (~16.76 ms) long.

Rules:

* no interpolation: each sample is held for ``sample_ns / grid`` segments;
* a gate's segment amplitude is ``round(scale x sample)``; outside its gates every tone holds its
  idle amplitude: before the trigger (ssb_param_set's amplitude, the card's own behaviour),
  after a shorter shape until its period ends, through a wait, and after the last period; a tone
  no gate plays keeps its idle amplitude and gets no sequence (ra_en 0);
* the card plays a sequence once per start and then holds its last segment (vendor manual §1;
  measured: it has no looping), so every program with a sequence ends with one segment of every
  tone's idle amplitude, whatever its gates end on (it counts among the segments and against the
  4096): with idle 0, the default, an output goes dark after its gates; a tone given an idle is
  "always on" outside its gates, the vendor program's lasting output;
* one tone in two gates of one period is listed as an issue, never added;
* at most 4096 segments; at every segment (and before the trigger) the tones'
  amplitudes add up to at most 32767; every reason is listed, none is cut to fit;
* the phase a gate asks for becomes the card's per-segment value in one place,
  :func:`card_phase_changes` (and back, :func:`phases_from_card`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (AMPLITUDE_LIMIT, AWGS, INT32_MAX, INT32_MIN, LONGEST_SEQUENCE_NS, SEGMENT_LIMIT, SEGMENT_TICK_LIMIT,
                     TICK_NS, AwgConfig, CardConfig, Period, Repeat, Shape,
                     Tone, digest)


# --------------------------------------------------------------------- phase
def card_phase_changes(targets: Sequence[int]) -> tuple[int, ...]:
    """The card's per-segment phase values for the phases a tone should have at each segment.

    The vendor calls the value "the phase change" of a segment (DLL #13 ``delta_phase``,
    manual §3.3 "相位变化", unit 1/4096 of 90 degrees); taken literally, each segment's
    value is its change from the segment before, the first one's from the phase before
    the trigger (0 here).  Whether the card adds it up or takes it as the phase itself is
    unconfirmed (hardware_checks); this function and :func:`phases_from_card` are the only
    places that say how.
    """

    changes, before = [], 0
    for target in targets:
        changes.append(int(target) - before)
        before = int(target)
    return tuple(changes)


def phases_from_card(changes: Sequence[int]) -> tuple[int, ...]:
    """The inverse of :func:`card_phase_changes`: the phases a table of per-segment changes plays."""

    return tuple(int(value) for value in np.cumsum(np.asarray(changes, dtype=np.int64)))


def _rounded(value: float) -> int:
    return int(math.floor(value + 0.5))


# ------------------------------------------------------------------ results
@dataclass(frozen=True)
class Span:
    """Where one gate plays one tone."""

    tone: int
    start_ns: int
    end_ns: int
    shape: str
    scale: int
    phase: int
    #: The period: (row,) for a period of the program, (row, period) inside a repeat block.
    period_path: tuple[int, ...]
    #: The gate in its period (0-based).
    gate: int
    #: The repeat (0-based) inside a block; None outside one.
    iteration: int | None = None

    def json(self) -> dict[str, Any]:
        return {"start_ns": self.start_ns, "end_ns": self.end_ns, "shape": self.shape, "scale": self.scale,
                "phase": self.phase, "period_path": list(self.period_path), "gate": self.gate}


@dataclass(frozen=True)
class CompiledAwg:
    """One output as the card is told it: the tone table and, per gated tone, its segments."""

    awg: int
    tones: tuple[Tone, ...]
    #: The derived segment duration in ns (0: no gate plays, no sequence); ``awg_sequency_time_set`` gets grid_ns / 4.
    grid_ns: int
    #: What decided the grid, for the operator ("set by shape 'pi' (8 ns per point)"); "" without a grid.
    grid_set_by: str
    #: Segments played after the trigger (every gated tone's sequence is this long).
    segment_count: int
    #: tone -> (segment amplitudes, card phase values); only tones a gate plays.
    sequences: dict[int, tuple[tuple[int, ...], tuple[int, ...]]]
    spans: tuple[Span, ...]
    issues: tuple[str, ...]
    peak_sum: int
    #: The segment the peak sum is reached in (0-based); None: before the trigger.
    peak_segment: int | None
    #: What this output's program asks of the grid: (ns, what) for each played shape's spacing and each wait.
    grid_inputs: tuple[tuple[int, str], ...] = ()
    #: How long each program row lasts, parallel to the program (:func:`program_durations`): the window shows these.
    durations: tuple[dict[str, Any], ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def segment_ticks(self) -> int:
        """The grid in the card's 4 ns ticks (``awg_sequency_time_set``'s value, the card-wide segment length)."""

        return self.grid_ns // TICK_NS

    @property
    def duration_ns(self) -> int:
        return self.segment_count * self.grid_ns

    def card_digest(self) -> str:
        """What the card holds once this is written: two results with one digest program it alike."""

        return digest({"awg": self.awg, "grid_ns": self.grid_ns, "count": self.segment_count,
                       "tones": sorted([tone.index, tone.frequency_hz, tone.idle, tone.phase] for tone in self.tones),
                       "sequences": {str(index): [list(amps), list(phases)] for index, (amps, phases) in sorted(self.sequences.items())}})

    def summary(self) -> dict[str, Any]:
        return {"ok": self.ok, "issues": list(self.issues), "duration_ns": self.duration_ns, "segments_used": self.segment_count,
                "segments_limit": SEGMENT_LIMIT, "peak_sum": self.peak_sum, "peak_segment": self.peak_segment}

    def lanes(self) -> list[dict[str, Any]]:
        """Per tone of the table, where gates play it (the editor's swim lanes)."""

        return [{"tone": tone.index, "spans": [span.json() for span in self.spans if span.tone == tone.index]}
                for tone in self.tones]


def _row(path: tuple[int, ...], iteration: int | None) -> str:
    if len(path) == 1:
        return f"row {path[0] + 1}"
    return f"row {path[0] + 1}, period {path[1] + 1}" + ("" if iteration is None else f" (repeat {iteration + 1})")


def period_durations(period: Period, library: Mapping[str, Shape]) -> dict[str, Any]:
    """``{duration_ns, gates: [ns per gate]}``: each gate lasts its shape, the period its longest gate, a wait its own
    duration.  None where the length is not known: a gate whose shape is missing or unknown (and so its period), a wait
    that is not a positive multiple of the tick."""

    gates = [library[gate.shape].duration_ns if gate.shape in library else None for gate in period.gates]
    if not period.gates:
        length = period.duration_ns if period.duration_ns > 0 and not period.duration_ns % TICK_NS else None
    else:
        length = None if None in gates else max(gates)
    return {"duration_ns": length, "gates": gates}


def program_durations(program: Sequence[Period | Repeat], library: Mapping[str, Shape]) -> tuple[dict[str, Any], ...]:
    """How long each program row lasts, parallel to the program: a period ``{duration_ns, gates}``, a block
    ``{duration_ns, items: [period ...]}`` whose duration is its periods' sum times its repeats (None when one of them
    is unknown, or the block repeats less than once or holds no periods).  The compiler's one account of lengths."""

    rows: list[dict[str, Any]] = []
    for item in program:
        if isinstance(item, Repeat):
            items = [period_durations(period, library) for period in item.items]
            known = item.items and item.repeat >= 1 and all(entry["duration_ns"] is not None for entry in items)
            rows.append({"duration_ns": sum(entry["duration_ns"] for entry in items) * item.repeat if known else None,
                         "items": items})
        else:
            rows.append(period_durations(item, library))
    return tuple(rows)


def longest_segment_ticks(ticks: int) -> int:
    """The largest divisor of ``ticks`` the card can play as one segment (at most 1023 ticks)."""

    return next(d for d in range(min(ticks, SEGMENT_TICK_LIMIT), 0, -1) if ticks % d == 0)


def program_grid(inputs: list[tuple[int, str]]) -> tuple[int, str]:
    """The coarsest grid that holds every ``(ns, what)`` input exactly and the card can play, and what set it.

    The inputs' greatest common divisor; when it is longer than the card's longest segment (1023 ticks), its largest
    divisor that is not.  What set it: the inputs equal to the gcd, or, when none is, all of them (their common divisor),
    and the division when there was one.  (0, "") without inputs."""

    values = sorted({value for value, _what in inputs if value > 0})
    if not values:
        return 0, ""
    gcd = math.gcd(*values)
    named: list[str] = []
    for value, what in inputs:
        if (value == gcd or gcd not in values) and what not in named:
            named.append(what)
    words = ", ".join(named[:3]) + (f" and {len(named) - 3} more" if len(named) > 3 else "")
    said = f"set by {words}" if gcd in values else f"set by the common divisor of {words}"
    grid = longest_segment_ticks(gcd // TICK_NS) * TICK_NS
    if grid != gcd:
        said += (f": the gcd {gcd} ns divided down to {grid} ns, its largest divisor within the card's longest segment "
                 f"({SEGMENT_TICK_LIMIT * TICK_NS} ns)")
    return grid, said


# ------------------------------------------------------------------ compile
def compile_card(config: CardConfig, channels: int) -> tuple[CompiledAwg, CompiledAwg]:
    """Both outputs on the card's one grid.

    The segment length is one register for the whole card (``awg_sequency_time_set`` writes it, the DLL's machine code: 0x13A,
    bits 20..29), so both outputs play on one grid: the coarsest that holds every shape spacing and wait of both
    programs (:func:`program_grid` over both outputs' inputs)."""

    alone = [compile_awg(awg, config.shapes, channels) for awg in config.awgs]
    grid = program_grid([item for compiled in alone for item in compiled.grid_inputs])
    return tuple(compile_awg(awg, config.shapes, channels, grid=grid) for awg in config.awgs)  # type: ignore[return-value]


def compile_awg(config: AwgConfig, shapes: Mapping[str, Shape] | Sequence[Shape], channels: int,
                grid: tuple[int, str] | None = None) -> CompiledAwg:
    """``config``'s program on its grid (``grid``: the card's, from :func:`compile_card`; None: this program's own),
    with every reason it cannot be written."""

    library = shapes if isinstance(shapes, Mapping) else {shape.name: shape for shape in shapes}
    label = AWGS[config.awg]["label"]
    issues: list[str] = []
    table: dict[int, Tone] = {}
    for tone in config.tones:
        name = f"{label} tone {tone.index}"
        if tone.index in table:
            issues.append(f"{name} appears twice in the table")
        table[tone.index] = tone
        if not 0 <= tone.index < channels:
            issues.append(f"{name}: the tone number must be 0..{channels - 1}")
        if not 0 <= tone.frequency_hz <= INT32_MAX:
            issues.append(f"{name}: frequency must be 0..{INT32_MAX} Hz")
        if not 0 <= tone.idle <= AMPLITUDE_LIMIT:
            issues.append(f"{name}: idle must be 0..{AMPLITUDE_LIMIT}")
        if not INT32_MIN <= tone.phase <= INT32_MAX:
            issues.append(f"{name}: initial phase code is outside a 32-bit integer")
    aligned = True
    spans: list[Span] = []
    #: What the grid must hold: (ns, what) for each played shape's sample spacing and each wait.
    inputs: list[tuple[int, str]] = []
    cursor = 0

    def place(period: Period, path: tuple[int, ...], iteration: int | None) -> None:
        nonlocal aligned, cursor
        where = f"{label} {_row(path, iteration)}"
        length = 0
        if not period.gates:
            if period.duration_ns <= 0 or period.duration_ns % TICK_NS:
                aligned = False
                issues.append(f"{where}: a period with no gates waits its duration, which must be a positive multiple of "
                              f"{TICK_NS} ns (the card's tick), not {period.duration_ns} ns")
            else:
                length = period.duration_ns
                inputs.append((length, f"wait {length} ns in {label} {_row(path, None)}"))
        elif period.duration_ns:
            issues.append(f"{where}: a period with gates lasts as long as its longest shape; its duration of "
                          f"{period.duration_ns} ns is not used (clear it)")
        first_gate: dict[int, int] = {}
        for number, gate in enumerate(period.gates):
            at = f"{where}, gate {number + 1}"
            if not gate.tones:
                issues.append(f"{at} has no tones")
            shape = library.get(gate.shape)
            if not gate.shape:
                issues.append(f"{at} has no shape")
                duration = 0
            elif shape is None:
                issues.append(f"{at}: no shape named {gate.shape!r}")
                duration = 0
            else:
                duration = shape.duration_ns
                if shape.sample_ns <= 0 or shape.sample_ns % TICK_NS:
                    aligned = False
                    issues.append(f"{at}: shape {shape.name!r} has {shape.sample_ns} ns per point; the card's "
                                  f"segments are whole numbers of {TICK_NS} ns")
                else:
                    inputs.append((shape.sample_ns, f"{label}'s shape {shape.name!r} ({shape.sample_ns} ns per point)"))
            if not 0 <= gate.scale <= AMPLITUDE_LIMIT:
                issues.append(f"{at}: scale must be 0..{AMPLITUDE_LIMIT}")
            if not INT32_MIN <= gate.phase <= INT32_MAX:
                issues.append(f"{at}: phase is outside a 32-bit integer")
            missing = [tone for tone in gate.tones if tone not in table]
            if missing:
                issues.append(f"{at}: tone {', '.join(map(str, missing))} is not in the table")
            for tone in gate.tones:
                if tone in first_gate:
                    issues.append(f"{where}: tone {tone} is in gates {first_gate[tone] + 1} and {number + 1}; a tone plays "
                                  "one gate per period")
                else:
                    first_gate[tone] = number
            length = max(length, duration)
            spans.extend(Span(tone, cursor, cursor + duration, gate.shape, gate.scale, gate.phase, path, number, iteration)
                         for tone in gate.tones)
        cursor += length

    for row, item in enumerate(config.program):
        if isinstance(item, Repeat):
            if item.repeat < 1:
                issues.append(f"{label} row {row + 1}: a block repeats at least once")
            if not item.items:
                issues.append(f"{label} row {row + 1}: a block has no periods")
            for iteration in range(max(item.repeat, 0)):
                for number, period in enumerate(item.items):
                    place(period, (row, number), iteration)
        else:
            place(item, (row,), None)

    by_tone: dict[int, list[Span]] = {}
    for span in spans:
        by_tone.setdefault(span.tone, []).append(span)

    initial = sum(tone.idle for tone in config.tones)
    grid, set_by = (grid if grid is not None else program_grid(inputs)) if aligned else (0, "")
    end_ns = cursor
    # The periods' segments and the idle one that ends every sequence (the card holds its last segment).
    count = end_ns // grid + 1 if grid and end_ns else 0
    sequences: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    peak, peak_segment = initial, None
    if count > SEGMENT_LIMIT:
        issues.append(f"{label}: grid {grid} ns is {set_by}; {count} segments ({end_ns} ns and the idle one that ends "
                      f"the program) > {SEGMENT_LIMIT}; a sequence on this card is at most {SEGMENT_LIMIT} segments of at "
                      f"most {SEGMENT_TICK_LIMIT * TICK_NS} ns, {LONGEST_SEQUENCE_NS / 1e6:.2f} ms")
    elif aligned and count:
        steady = sum(tone.idle for tone in config.tones if tone.index not in by_tone)
        played: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for tone, items in sorted(by_tone.items()):
            if tone not in table:
                continue
            # Outside its gates (after a shorter shape, through waits, in the last segment) a tone holds its idle.
            amplitude = np.full(count, table[tone].idle, dtype=np.int64)
            phase = np.zeros(count, dtype=np.int64)
            for span in items:
                shape = library.get(span.shape)
                if shape is None:
                    continue
                first, last = span.start_ns // grid, span.end_ns // grid
                samples = (np.arange(last - first) * grid) // shape.sample_ns
                amplitude[first:last] = [_rounded(span.scale * shape.samples_amplitude[k]) for k in samples]
                phase[first:last] = span.phase + (np.asarray(shape.samples_phase, dtype=np.int64)[samples]
                                                  if shape.samples_phase is not None else 0)
            played[tone] = (amplitude, phase)
        total = np.full(count, steady, dtype=np.int64)
        for tone, (amplitude, phase) in played.items():
            changes = card_phase_changes(phase.tolist())
            if any(not INT32_MIN <= value <= INT32_MAX for value in changes):
                issues.append(f"{label} tone {tone}: a segment's phase change is outside a 32-bit integer")
            sequences[tone] = (tuple(int(value) for value in amplitude), changes)
            total += amplitude
        segment = int(np.argmax(total))
        if int(total[segment]) > peak:
            peak, peak_segment = int(total[segment]), segment
    if peak > AMPLITUDE_LIMIT:
        moment = "before the trigger (idle amplitudes)" if peak_segment is None else f"in segment {peak_segment}"
        issues.append(f"{label}: the tones' amplitudes add up to {peak} {moment}, more than {AMPLITUDE_LIMIT}")
    if issues:
        sequences = {}
    return CompiledAwg(config.awg, config.tones, grid, set_by, count, sequences, tuple(spans), tuple(issues), peak, peak_segment,
                       tuple(inputs), program_durations(config.program, library))


__all__ = ["CompiledAwg", "Span", "card_phase_changes", "compile_awg", "compile_card", "longest_segment_ticks", "period_durations", "phases_from_card", "program_durations", "program_grid"]
