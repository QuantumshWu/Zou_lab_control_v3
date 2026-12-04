"""The addressing card's editor window as the card's own commands.

One open card's draft -- per output its tone table and program of periods (the segment grid is derived from it),
and the card's shape library -- and every action of its window: the vendor CSV in and
out, shapes in, tone and program edits, Write to card, Trigger once, All off,
Revert and Refresh.  The window (``addressing-editor``) and an MCP client are two
clients of the same ``editor_*`` commands; neither holds a rule of the editor's.

Whenever the draft or the card changes the editor sends one ``device.notice`` named
``addressing_editor`` with the whole state and the catalog (every notice is complete).  The state
carries each output's compiled summary and where its gates land (``lanes``) and every
shape's samples; the per-segment arrays are never sent: the window draws gates from
lanes and shapes.  The contract is SPEC §4.2 of the addressing work
(docs/devices/BIAOZHANG_ADDRESSING.md).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable

from zlc_atom.authoring import AuthoringField
from zlc_plugin import Command, FileParam, notifier

from .compile import CompiledAwg
from .config import (AMPLITUDE_LIMIT, AWGS, INT32_MAX, INT32_MIN, SEGMENT_LIMIT, TICK_NS,
                     AwgConfig, CardConfig, Period, Repeat, Shape, Tone, amplitude_code, awg_index, integer, periods, program_from_json,
                     program_json, with_gates,
                     shape_from_samples, trigger_words)
from .store import ConfigStore
from .vendor_csv import IDLE_NOT_LOADED, export_table, import_table

if TYPE_CHECKING:
    from .card import AddressingCard

NOTICE = "addressing_editor"
#: The window an addressing card's Control opens.
CONTROL_WINDOW = "addressing-editor"
#: What a start does, in the status line's words (the card plays its sequence once; it has no looping).
PLAYS = "it plays its gates once per start; outside the gates each tone holds its idle level"
_FILES = {
    "import_csv": (False, "hardware_config.csv", "Vendor table (*.csv)", "Import vendor table"),
    "export_csv": (True, "hardware_config.csv", "Vendor table (*.csv)", "Export vendor table"),
    "import_shape": (False, "", "Shape points (*.csv *.txt)", "Import shape"),
    "save_config": (True, "addressing_configuration.json", "Addressing configuration (*.json)", "Save configuration"),
    "open_config": (False, "", "Addressing configuration (*.json)", "Open configuration"),
}
_TONE_NAMES = ("index", "frequency_hz", "idle", "idle_mode", "idle_custom", "phase", "label", "remove")
_NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?")


def parse_shape_text(data: bytes) -> tuple[tuple[float, ...], tuple[int, ...] | None, float]:
    """A shape file: one sample per line, its amplitude and optionally a phase code (comma, tab or space between).

    A first line that is not numbers is a header; ``#`` starts a comment.  Amplitudes are
    taken as 0..1; a file whose largest amplitude is above 1 is normalised to it (answered
    as the third value, 1.0 when not).  A negative amplitude is refused.
    """

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"the shape file is not UTF-8 text ({error})") from error
    amplitudes: list[float] = []
    phases: list[int] = []
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        cells = [cell for cell in re.split(r"[,\t ;]+", line) if cell]
        if not all(_NUMBER.fullmatch(cell) for cell in cells):
            if not amplitudes and number == 1:
                continue
            raise ValueError(f"line {number}: {line!r} is not an amplitude (and a phase code)")
        if len(cells) > 2:
            raise ValueError(f"line {number}: one amplitude and at most one phase code per line")
        value = float(cells[0])
        if value < 0:
            raise ValueError(f"line {number}: amplitude {cells[0]} is negative")
        if len(cells) == 2:
            if len(phases) != len(amplitudes):
                raise ValueError(f"line {number}: a phase code on some lines needs one on every line")
            phases.append(integer(float(cells[1]), f"line {number} phase code"))
        elif phases:
            raise ValueError(f"line {number}: a phase code on some lines needs one on every line")
        amplitudes.append(value)
    if not amplitudes:
        raise ValueError("the shape file holds no points")
    peak = max(amplitudes)
    scale = peak if peak > 1 else 1.0
    return tuple(value / scale for value in amplitudes), (tuple(phases) if phases else None), scale


def _uses(config: CardConfig, name: str) -> list[str]:
    """Where the programs play shape ``name`` (``AWG0 (DAC1) row 2``)."""

    where = []
    for awg in config.awgs:
        for row, item in enumerate(awg.program):
            if any(gate.shape == name for period in periods(item) for gate in period.gates):
                where.append(f"{AWGS[awg.awg]['label']} row {row + 1}")
    return where


def _renamed(item: Period | Repeat, old: str, new: str) -> Period | Repeat:
    return with_gates(item, lambda gate: replace(gate, shape=new) if gate.shape == old else gate)


class AddressingEditor:
    """One card's draft and the window's actions on it."""

    def __init__(self, card: "AddressingCard") -> None:
        self.card = card
        self._lock = card._lock
        self.is_open = False
        self.draft = CardConfig()
        self._notify: Callable[[str, Any], bool] | None = None
        self._status, self._error = ("", "idle"), None
        self._told_state: dict[str, Any] | None = None
        #: Per output: what an import did not take from a row as written (tone -> why), until the next import or Revert.
        self._notes: tuple[dict[int, str], dict[int, str]] = ({}, {})
        self._compiled: tuple[CardConfig, tuple[CompiledAwg, CompiledAwg]] | None = None
        card.listeners.append(self.tell)

    # ---------------------------------------------------------------- facts
    def compiled(self) -> tuple[CompiledAwg, CompiledAwg]:
        """The draft compiled (kept while the draft stays the same object)."""

        if self._compiled is None or self._compiled[0] is not self.draft:
            self._compiled = (self.draft, self.card.compile(self.draft))
        return self._compiled[1]

    def catalog(self) -> dict[str, Any]:
        """What the editor offers and how it is spelled, for the window and an AI."""

        return {"editor_kind": "addressing", "tick_ns": TICK_NS,
                "files": {action: {"save": save, "name": name, "filter": filter_, "title": title}
                          for action, (save, name, filter_, title) in _FILES.items()}}

    def _limits(self) -> dict[str, int]:
        return {"channels": self.card.channels, "segments": SEGMENT_LIMIT, "amplitude_limit": AMPLITUDE_LIMIT}

    def _awg_state(self, awg: AwgConfig, compiled: CompiledAwg) -> dict[str, Any]:
        meta = AWGS[awg.awg]
        notes = self._notes[awg.awg]
        return {
            "awg": awg.awg, "label": meta["label"], "trigger_input": trigger_words([awg.awg]),
            "idle_on": awg.idle_on,
            "tones": [{"index": tone.index, "frequency_hz": tone.frequency_hz, "idle": tone.idle,
                       "idle_mode": tone.idle_mode, "idle_custom": tone.idle_custom, "phase": tone.phase,
                       "label": tone.label, "note": notes.get(tone.index)} for tone in awg.tones],
            "program": program_json(awg.program),
            "durations": list(compiled.durations), "compiled": compiled.summary(), "lanes": compiled.lanes(),
            "amplitude_limit": AMPLITUDE_LIMIT, "armed": self.card.armed[awg.awg], "started": self.card.started[awg.awg], "safe": self.card.safe,
        }

    def _shape_state(self, shape: Shape) -> dict[str, Any]:
        return {"name": shape.name, "sample_ns": shape.sample_ns, "duration_ns": shape.duration_ns,
                "samples_amplitude": list(shape.samples_amplitude),
                "samples_phase": None if shape.samples_phase is None else list(shape.samples_phase),
                "source": shape.source, "used_by": _uses(self.draft, shape.name)}

    def state(self) -> dict[str, Any]:
        """The draft and card facts the window shows."""

        card, draft = self.card, self.draft
        compiled = self.compiled()
        saved = card.saved
        status, word = self._status
        return {
            "editor_kind": "addressing", "open": self.is_open, "device": card.identity, "status": status, "status_word": word,
            "error": self._error,
            "dirty": saved is None or draft.digest() != saved.digest() or not card.holds_saved(),
            "safe": card.safe, "scan_awg": card.scan_awg,
            "write_enabled": card.opened and card.scan_awg is None and all(awg.ok for awg in compiled),
            "saved_digest": None if saved is None else saved.digest(),
            # One segment length for the card, both outputs (the card has one register for it).
            "grid_ns": compiled[0].grid_ns or compiled[1].grid_ns,
            "grid_set_by": compiled[0].grid_set_by or compiled[1].grid_set_by,
            "board": card.board(), "awgs": [self._awg_state(awg, result) for awg, result in zip(draft.awgs, compiled)],
            "shapes": [self._shape_state(shape) for shape in draft.shapes],
            "limits": self._limits(), "hardware_checks": list(_hardware_checks()),
        }

    # --------------------------------------------------------------- telling
    def tell(self, *, everything: bool = False) -> None:
        """One notice with the state and the catalog, when the state changed (``everything``: even if not).

        Every notice carries the (small) catalog: the desktop keeps only a device's last notice, so a window
        must be able to start from any one of them, whatever came before (SPEC §4.2)."""

        with self._lock:
            if not self.is_open or self._notify is None:
                return
            state = self.state()
            if state == self._told_state and not everything:
                return
            if self._notify(NOTICE, {"state": state, "catalog": self.catalog()}):
                self._told_state = state
            elif not getattr(self._notify, "alive", True):
                self.close()

    def _say(self, text: str, word: str = "idle") -> None:
        self._status, self._error = (text, word), None

    def _fail(self, error: BaseException) -> None:
        self._error = str(error)
        self._status = (self._error, "error")

    # ----------------------------------------------------------------- open
    def _start_from_saved(self) -> None:
        self.draft = self.card.saved or CardConfig()
        for notes in self._notes:
            notes.clear()

    def open(self, notify: Callable[[str, Any], bool] | None) -> None:
        with self._lock:
            if notify is not None:
                self._notify = notify
            if not self.is_open:
                self.is_open = True
                self._start_from_saved()
                if self.card.restore_note:
                    self._say(f"The card is off: {self.card.restore_note}", "warning")
                else:
                    self._say("Draft is the saved configuration" if self.card.saved else "No saved configuration yet")
            self.tell(everything=True)

    def close(self) -> None:
        with self._lock:
            self.is_open, self._notify = False, None
            self._told_state = None

    # ---------------------------------------------------------------- edits
    def _set(self, config: AwgConfig) -> None:
        self.draft = self.draft.with_awg(config)

    def _check_index(self, index: int) -> int:
        if not 0 <= index < self.card.channels:
            raise ValueError(f"tone number must be 0..{self.card.channels - 1}, not {index}")
        return index

    def set_tones(self, awg: int, tones: list[dict[str, Any]] | None = None, idle_on: int | None = None) -> None:
        """Put these whole tone rows in the table (a row replaces the tone of its index, or adds it); ``remove``
        takes one out.  A row is whole: the core fills a text column left out with "", so a field left out cannot
        mean "unchanged" on this path (SPEC §7.1)."""

        config = self.draft.awg(awg)
        if idle_on is not None:
            config = replace(config, idle_on=amplitude_code(idle_on, "idle_on"))
        table = {tone.index: tone for tone in config.tones}
        for row in tones or ():
            unknown = set(row) - set(_TONE_NAMES)
            if unknown:
                raise ValueError(f"unknown tone fields {sorted(unknown)}")
            index = integer(row.get("index"), "index")
            if row.get("remove"):
                table.pop(index, None)
                continue
            self._check_index(index)
            mode = row.get("idle_mode") or ""
            custom = row.get("idle_custom")
            if custom is not None:
                custom = amplitude_code(custom, "idle_custom")
            idle = row.get("idle")
            if mode:
                if mode not in ("off", "on", "custom"):
                    raise ValueError(f"tone {index}: idle_mode must be off, on or custom")
                if custom is None:
                    old = table.get(index)
                    custom = old.idle_custom if old else 0
                    if mode == "custom" and idle is not None:
                        custom = amplitude_code(idle, "idle")
                idle = {"off": 0, "on": config.idle_on, "custom": custom}[mode]
            values = []
            for name, low, high in (("frequency_hz", 0, INT32_MAX), ("idle", 0, AMPLITUDE_LIMIT), ("phase", INT32_MIN, INT32_MAX)):
                raw = idle if name == "idle" else row.get(name)
                if raw is None:
                    raise ValueError(f"tone {index}: a tone row is whole (index, frequency_hz, idle, phase, label): "
                                     f"{name} is missing")
                value = integer(raw, name)
                if not low <= value <= high:
                    raise ValueError(f"tone {index}: {name} must be {low}..{high}, not {value}")
                values.append(value)
            label = row.get("label") or ""
            if not isinstance(label, str):
                raise ValueError(f"tone {index}: label must be text")
            table[index] = Tone(index, *values, label.strip(), mode, custom)
        self._set_table(config, table)
        self._say("Draft edited; card unchanged")

    def _set_table(self, config: AwgConfig, table: dict[int, Tone]) -> None:
        """The tone table: its existing tones in their order, new ones after them by number."""

        order = [tone.index for tone in config.tones if tone.index in table]
        order += sorted(index for index in table if index not in order)
        self._set(replace(config, tones=tuple(table[index] for index in order)))

    def fill_frequencies(self, awg: int, start_hz: int, spacing_hz: int, first: int, count: int) -> None:
        """Tones first..first+count-1 at start, start+spacing, ... (missing tones are added)."""

        start, spacing = integer(start_hz, "start_hz"), integer(spacing_hz, "spacing_hz")
        first, count = integer(first, "first"), integer(count, "count")
        if count < 1:
            raise ValueError("count must be at least 1")
        self._check_index(first)
        self._check_index(first + count - 1)
        values = [start + k * spacing for k in range(count)]
        if not all(0 <= value <= INT32_MAX for value in values):
            raise ValueError(f"the frequencies must stay within 0..{INT32_MAX} Hz")
        table = {tone.index: tone for tone in self.draft.awg(awg).tones}
        for k, value in enumerate(values):
            table[first + k] = replace(table.get(first + k) or Tone(first + k), frequency_hz=value)
        self._set_table(self.draft.awg(awg), table)
        self._say(f"{AWGS[awg]['label']}: tones {first}..{first + count - 1} at {start} Hz + k x {spacing} Hz; card unchanged")

    def set_program(self, awg: int, items: str) -> None:
        """The output's whole program, replaced (the window sends it whole on every edit, as JSON text).

        An incomplete gate (no tones yet, no shape yet), a period with no gates and no duration yet, or a block with no
        periods yet, is a draft: the compiler lists it and Write waits."""

        from zlc_durable import strict_json_loads

        if not isinstance(items, str):
            raise ValueError("items is the program as JSON text")
        self._set(replace(self.draft.awg(awg), program=program_from_json(strict_json_loads(items, "the program"))))
        compiled = self.compiled()[awg]
        label = AWGS[awg]["label"]
        if compiled.ok:
            self._say(f"{label}: program edited; card unchanged")
        else:
            self._say(f"{label}: program edited; it cannot be written as it stands ({len(compiled.issues)} issues)", "warning")

    # --------------------------------------------------------------- shapes
    def _adopt(self, shape: Shape) -> tuple[str, str]:
        """``shape`` into the library without touching a shape already there (SPEC §7.5).  A shape is the same by its
        content -- samples, phases and spacing -- whatever it is called: one already there is used as it is.  Only
        other content is added, under its own name, or the first free ``name (2)``, ``name (3)``, ... when that is
        taken.  Answers the name it goes by and what was done ("" if plain)."""

        content = (shape.samples_amplitude, shape.samples_phase, shape.sample_ns)
        same = next((held for held in self.draft.shapes
                     if (held.samples_amplitude, held.samples_phase, held.sample_ns) == content), None)
        if same is not None:
            return same.name, "reused"
        if self.draft.shape(shape.name) is None:
            self.draft = replace(self.draft, shapes=self.draft.shapes + (shape,))
            return shape.name, ""
        number = 2
        while self.draft.shape(f"{shape.name} ({number})") is not None:
            number += 1
        renamed = replace(shape, name=f"{shape.name} ({number})")
        self.draft = replace(self.draft, shapes=self.draft.shapes + (renamed,))
        return renamed.name, "renamed"

    def import_shape(self, path: str, sample_ns: int, name: str | None = None) -> None:
        source = Path(path)
        name = (name or source.stem).strip()
        amplitudes, phases, scale = parse_shape_text(source.read_bytes())
        shape = shape_from_samples(name, amplitudes, sample_ns, phases, source.name)
        named, done = self._adopt(shape)
        said = {"reused": f"the same as the shape {named!r} already here: that one is used",
                "renamed": f"a different shape named {name!r} is already here: this one is {named!r}"}.get(done, "")
        self._say(f"Shape {named!r}: {len(amplitudes)} points, {shape.duration_ns} ns"
                  + (f"; amplitudes normalised to their peak {scale:g}" if scale != 1.0 else "")
                  + (f"; {said}" if said else "") + "; card unchanged", "warning" if done == "renamed" else "idle")

    def set_shape(self, name: str, new_name: str | None = None, sample_ns: int | None = None) -> None:
        """A shape's name and its length per point (``sample_ns``) changed in the library and every gate that plays it.

        ``new_name`` "" or None and ``sample_ns`` None leave that one as it is.  The length per point is refused only
        off the card's tick (a positive multiple of 4 ns, the hardware); a name only when another shape has it (gates
        name their shape: two of one name could not be told apart).  A shape edited into another's content stays its
        own (the same content under two names is harmless; merging would rename the operator's rows behind them)."""

        shape = self.draft.shape(name)
        if shape is None:
            raise ValueError(f"no shape named {name!r}")
        target = (new_name or "").strip() or name
        if target != name and self.draft.shape(target) is not None:
            raise ValueError(f"a shape named {target!r} exists")
        spacing = shape.sample_ns if sample_ns is None else integer(sample_ns, "sample_ns")
        edited = shape_from_samples(target, shape.samples_amplitude, spacing, shape.samples_phase, shape.source)
        shapes = tuple(edited if held.name == name else held for held in self.draft.shapes)
        awgs = tuple(replace(awg, program=tuple(_renamed(item, name, target) for item in awg.program)) for awg in self.draft.awgs)
        self.draft = CardConfig((awgs[0], awgs[1]), shapes)
        said = [f"Shape {name!r}"]
        if target != name:
            said.append(f"renamed {target!r} (and in the programs)")
        if spacing != shape.sample_ns:
            said.append(f"{spacing} ns per point, {edited.duration_ns} ns long")
        twin = next((held.name for held in shapes if held.name != target and
                     (held.samples_amplitude, held.samples_phase, held.sample_ns) ==
                     (edited.samples_amplitude, edited.samples_phase, edited.sample_ns)), None)
        if twin is not None:
            said.append(f"now the same as {twin!r} (both kept)")
        self._say(": ".join([said[0], "; ".join(said[1:]) or "unchanged"]) + "; card unchanged")

    def remove_shape(self, name: str) -> None:
        """The shape taken out of the library.  A gate that played it stays in the draft, naming a shape that is not
        there: the compiler lists it and Write waits, as for a gate with no shape yet (SPEC §7.2)."""

        if self.draft.shape(name) is None:
            raise ValueError(f"no shape named {name!r}")
        uses = _uses(self.draft, name)
        self.draft = replace(self.draft, shapes=tuple(shape for shape in self.draft.shapes if shape.name != name))
        self._say(f"Shape {name!r} removed" + (f"; {', '.join(uses)} name no shape now: change them before Write"
                                               if uses else "") + "; card unchanged", "warning" if uses else "idle")

    # ---------------------------------------------------------------- files
    def import_csv(self, awg: int, path: str, segment_ns: int) -> None:
        source = Path(path)
        config, shapes, notes, idle_dropped = import_table(source.read_bytes(), awg, source.name, integer(segment_ns, "segment_ns"))
        named, reused, renamed = {}, 0, []
        for shape in shapes:
            named[shape.name], done = self._adopt(shape)
            reused += done == "reused"
            if done == "renamed":
                renamed.append(f"{shape.name} -> {named[shape.name]}")
        program = tuple(with_gates(item, lambda gate: replace(gate, shape=named.get(gate.shape, gate.shape)))
                        for item in config.program)
        self._set(replace(config, program=program, idle_on=self.draft.awg(awg).idle_on))
        self._notes[awg].clear()
        self._notes[awg].update(notes)
        compiled = self.compiled()[awg]
        said = [f"{AWGS[awg]['label']}: {len(config.tones)} tones and {len(shapes)} shapes read from {source.name}",
                f"{compiled.segment_count} segments of {compiled.grid_ns} ns" if compiled.grid_ns else "no sequence"]
        if reused:
            said.append(f"{reused} shapes were already here and are used as they are")
        if renamed:
            said.append(f"{len(renamed)} differ from shapes of the same names, which are kept: {', '.join(renamed)}")
        if notes:
            said.append(f"{len(notes)} rows not taken as written (see their notes)")
        if idle_dropped:
            said.append(IDLE_NOT_LOADED)
        self._say("; ".join(said) + "; card unchanged", "warning" if notes or renamed or idle_dropped else "idle")

    def export_csv(self, awg: int, path: str) -> None:
        config = self.draft.awg(awg)
        data = export_table(self.compiled()[awg], config.layout)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self._say(f"{AWGS[awg]['label']}: {len(config.tones)} tones written to {target.name}")

    def save_config(self, path: str) -> None:
        """The whole draft -- both outputs' tone tables and programs and the shape library -- as a configuration file,
        in the format a card keeps its saved configuration in (the same writer)."""

        target = ConfigStore(path)
        target.save(self.draft)
        self._say(f"Configuration saved to {target.path.name}: both outputs and {len(self.draft.shapes)} shapes; card unchanged")

    def open_config(self, path: str) -> None:
        """A configuration file as the draft, in place of the one being edited (the same reader as the card's restore).
        Nothing is written to the card: Write to card does that.  A file that cannot be read is refused, saying why,
        and the draft stays as it was."""

        source = ConfigStore(path)
        config = source.load()
        if config is None:
            raise ValueError(f"there is no configuration file at {source.path}")
        self.draft = config
        self._notes = ({}, {})
        issues = sum(len(compiled.issues) for compiled in self.compiled())
        self._say(f"Draft is the configuration in {source.path.name}; card unchanged: Write to card writes it"
                  + (f" ({issues} issues to settle first)" if issues else ""), "warning" if issues else "idle")

    # --------------------------------------------------------------- device
    def write(self) -> None:
        self.card.write(self.draft)
        armed = [awg for awg in (0, 1) if self.card.armed[awg]]
        self._say("Written to card" + (f"; waits for {trigger_words(armed)}: {PLAYS}" if armed else "; no sequence loaded"))

    def trigger_once(self, awg: int) -> None:
        self.card.trigger_once(awg)
        self._say(f"{AWGS[awg]['label']} started (plays once); outside the gates each tone holds its idle level")

    def trigger_both(self) -> None:
        self.card.trigger_both()
        self._say("Both outputs started (each plays once); outside the gates each tone holds its idle level")

    def safe(self) -> None:
        self.card.all_off()
        self._say("All off: both outputs silent; Write to card restores", "warning")

    def revert(self) -> None:
        self._start_from_saved()
        self._say("Draft is the saved configuration" if self.card.saved else "Draft emptied: nothing is saved yet")

    def refresh(self) -> None:
        temperature = self.card.read_temperature()
        self._say("Card read: " + ("no temperature reading" if temperature is None else f"{temperature:g} °C"))


def _hardware_checks() -> tuple[str, ...]:
    from .card import HARDWARE_CHECKS

    return HARDWARE_CHECKS


# ------------------------------------------------------------------ commands
def _editor(card: Any, *, opening: bool = False) -> AddressingEditor:
    editor: AddressingEditor = card.editor
    if not editor.is_open and not opening:
        raise RuntimeError("The addressing editor is not open; editor_open opens it")
    return editor


def _run(card: Any, action: Callable[[AddressingEditor], Any]) -> dict[str, Any]:
    """One command under the card's lock: the window and the core are told, the state answered."""

    editor = _editor(card)
    try:
        editor._notify = notifier()
    except RuntimeError:  # called outside a device command (a test, a script): keep the editor's own
        pass
    with editor._lock:
        try:
            action(editor)
        except Exception as error:
            editor._fail(error)
            editor.tell()
            raise
        editor.tell()
        return editor.state()


def _open(card: Any) -> dict[str, Any]:
    editor = _editor(card, opening=True)
    try:
        notify = notifier()
    except RuntimeError:
        notify = None
    editor.open(notify)
    with editor._lock:
        return {**editor.state(), "catalog": editor.catalog()}


def _state(card: Any) -> dict[str, Any]:
    editor: AddressingEditor = card.editor
    with editor._lock:
        if not editor.is_open:
            return {"editor_kind": "addressing", "open": False}
        return {**editor.state(), "catalog": editor.catalog()}


def _close(card: Any) -> dict[str, Any]:
    card.editor.close()
    return {"editor_kind": "addressing", "open": False}


def _awg_command(method: str) -> Callable[..., dict[str, Any]]:
    return lambda card, awg, **values: _run(card, lambda editor: getattr(editor, method)(awg_index(awg), **values))


def _card_command(method: str) -> Callable[..., dict[str, Any]]:
    return lambda card, **values: _run(card, lambda editor: getattr(editor, method)(**values))


def _int(name: str, label: str, *, required: bool = False, description: str = "") -> AuthoringField:
    return AuthoringField(name, "int", label, required=required, description=description)


_AWG = AuthoringField("awg", "int", "Output", required=True, minimum=0, maximum=1, description="0: AWG0 (DAC1), 1: AWG1 (DAC2)")
_PATH = AuthoringField("path", "str", "File", required=True, description="a workspace-relative or absolute path on the operator's computer")
_TONE = (_int("index", "Tone", required=True, description="the tone number (vendor 通道号)"),
         _int("frequency_hz", "Frequency (Hz)", description="required unless remove"),
         _int("idle", "Idle (outside gates)", description="the amplitude the tone holds outside its gates: before the "
              "trigger, between gates, after the last one (and all the time when no gate plays it); code, 1/32767 of 1 Vpp; "
              "legacy numeric code when idle_mode is omitted"),
         _int("phase", "Initial phase code", description="raw code; full scale not documented; required unless remove"),
         AuthoringField("idle_mode", "str", "Idle mode", description="off, on (the output's On level), or custom"),
         _int("idle_custom", "Custom idle amplitude"),
         AuthoringField("label", "str", "Label", description="what the operator calls this tone (an atom, a site)"),
         AuthoringField("remove", "bool", "Remove", description="take this tone out of the table"))
_PROGRAM = AuthoringField(
    "items", "str", "Program", required=True,
    description="JSON text of a list of periods {gates: [{tones: [int], shape, scale, phase?}], duration_ns?} (the gates "
                "of a period start together; a period lasts as long as its longest shape; one with no gates waits "
                "duration_ns) and repeat blocks {repeat: N, items: [period, ...]} (one level)")

#: The editor's commands, one per window action, each with its schema.
EDITOR_COMMANDS = (
    Command("editor_open", "Open this addressing card's editor: the draft starts as the saved configuration; an open one "
            "is answered as it stands. Returns its state and catalog.", _open),
    Command("editor_state", "The addressing editor's draft and card facts: board, both outputs' tone tables, programs, "
            "compiled summaries and gate lanes, the shapes, armed and safe.", _state, read_only=True),
    Command("editor_close", "Close the addressing editor: its draft is dropped (the card keeps what it plays).", _close),
    Command("editor_import_csv", "Read a vendor CSV table (重排使能,通道号,频率,幅度,初始相位,组数, then 序列号,幅度,相位 per "
            "segment) as one output's configuration: its tones, one shape per sequenced tone and one period with a gate each. "
            "segment_ns is the table's segment duration (a multiple of 4 ns).", _awg_command("import_csv"),
            (_AWG, _PATH, _int("segment_ns", "Segment duration (ns)", required=True)), file=FileParam("path", "read")),
    Command("editor_export_csv", "Write one output's compiled program as a vendor CSV table the vendor program reads (a table "
            "imported and not changed is written back byte for byte).", _awg_command("export_csv"), (_AWG, _PATH),
            file=FileParam("path", "write")),
    Command("editor_set_tones", "Set this output's idle_on amplitude and/or replace or add whole tone rows "
            "{index, frequency_hz, idle_mode, idle_custom, phase, label}. Legacy numeric idle is accepted; remove: true "
            "deletes the tone.", _awg_command("set_tones"),
            (_AWG, AuthoringField("tones", "rows", "Tones", columns=_TONE), _int("idle_on", "On amplitude for this output"))),
    Command("editor_fill_frequencies", "Set tones first..first+count-1 to start_hz + k x spacing_hz (missing tones are added).",
            _awg_command("fill_frequencies"), (_AWG, _int("start_hz", "Start (Hz)", required=True),
                                               _int("spacing_hz", "Spacing (Hz)", required=True),
                                               _int("first", "First tone", required=True), _int("count", "Count", required=True))),
    Command("editor_set_program", "Replace one output's whole program: periods end to end, {gates: [{tones, shape, scale, "
            "phase?}], duration_ns?}, and blocks {repeat, items: [period, ...]} (one level).", _awg_command("set_program"),
            (_AWG, _PROGRAM)),
    Command("editor_import_shape", "Read a shape file (one point per line: amplitude 0..1, optionally a phase code) into the "
            "card's shape library, sample_ns ns per point; name defaults to the file's name.", _card_command("import_shape"),
            (_PATH, _int("sample_ns", "Length per point (ns)", required=True), AuthoringField("name", "str", "Name")),
            file=FileParam("path", "read")),
    Command("editor_save_config", "Save the whole draft (both outputs' tone tables and programs, the shape library) as a "
            "configuration file (zlc.addressing.configuration, the format a card's saved configuration is kept in).",
            _card_command("save_config"), (_PATH,), file=FileParam("path", "write")),
    Command("editor_open_config", "Open a configuration file as the draft, replacing the one being edited; the card is not "
            "written (Write to card does). A file that cannot be read is refused and the draft stays.",
            _card_command("open_config"), (_PATH,), file=FileParam("path", "read")),
    Command("editor_set_shape", "Change a shape: its name (and every gate that plays it) and/or its length per point "
            "(sample_ns, a positive multiple of 4 ns); a value left out stays.", _card_command("set_shape"),
            (AuthoringField("name", "str", "Shape", required=True), AuthoringField("new_name", "str", "New name"),
             _int("sample_ns", "Length per point (ns)", description="a positive multiple of 4 ns"))),
    Command("editor_remove_shape", "Remove a shape; a gate that played it stays, listed by the compiler until changed.",
            _card_command("remove_shape"), (AuthoringField("name", "str", "Shape", required=True),)),
    Command("editor_write", "Compile the draft and write it to the card (both outputs), each then waiting for its trigger; "
            "on success it is the saved configuration. Refused with every reason when it does not compile.",
            _card_command("write"), drives=True),
    Command("editor_trigger_once", "Start one output's loaded sequence from software (ra_run), as its own trigger input "
            "would; it plays its gates once.", _awg_command("trigger_once"), (_AWG,), drives=True),
    Command("editor_trigger_both", "Start both outputs' loaded sequences at once from software (ra_runDouble), as the "
            "both-outputs trigger input (DIO6) would; each plays its gates once.", _card_command("trigger_both"),
            drives=True),
    Command("editor_safe", "All off: both outputs' sequences stopped and cleared and every amplitude 0; Write to card "
            "restores.", _card_command("safe"), drives=True),
    Command("editor_revert", "Return the draft to the saved configuration.", _card_command("revert")),
    Command("editor_refresh", "Read the card's temperature and state again.", _card_command("refresh")),
)

__all__ = ["CONTROL_WINDOW", "EDITOR_COMMANDS", "NOTICE", "AddressingEditor", "parse_shape_text"]
