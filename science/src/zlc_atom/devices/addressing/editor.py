"""The addressing card's editor window as the card's own commands.

One open card's draft -- both outputs' tone tables, their sequence timing and the
tone-to-site map -- and every action of its window: import and export of the
vendor's CSV, row edits, frequency fill, site map, Write to card, Trigger once,
Stop, All off, Revert and Refresh.  The window (``addressing-editor``) and an MCP
client are two clients of the same ``editor_*`` commands; neither holds a rule of
the editor's.  Whenever the draft or the card changes the editor sends one
``device.notice`` named ``addressing_editor`` with the whole state (the first one
with the catalog); a tone's sequence arrays are not in the state and come only
through ``editor_sequence``.  The commands and the state are the contract in
SPEC §4 of the addressing work (docs/devices/BIAOZHANG_ADDRESSING.md).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from zlc_atom.authoring import AuthoringChoice, AuthoringField
from zlc_plugin import Command, FileParam, notifier

from .config import (AMPLITUDE_LIMIT, AWGS, BOTH_TRIGGER_INPUT, INT32_MAX, SEGMENT_LIMIT, TICK_NS, TONE_MODES, AwgConfig,
                     CardConfig, Tone, awg_index, awg_issues, integer)
from .vendor_csv import format_csv, parse_csv

if TYPE_CHECKING:
    from .card import AddressingCard

NOTICE = "addressing_editor"
#: The window an addressing card's Control opens.
CONTROL_WINDOW = "addressing-editor"
MAP_ORDERS = (("row_major", "Row by row"), ("column_major", "Column by column"), ("serpentine", "Serpentine (rows, alternating)"))
_FILES = {
    "import_csv": (False, "hardware_config.csv", "Vendor table (*.csv)", "Import CSV"),
    "export_csv": (True, "hardware_config.csv", "Vendor table (*.csv)", "Export CSV"),
}
_ROW_NAMES = ("index", "frequency_hz", "amplitude", "phase", "site", "remove")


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
        self._catalog_told = False
        #: Per output: what an import did not take from a row as written (tone -> why), until the next import or Revert.
        self._notes: tuple[dict[int, str], dict[int, str]] = ({}, {})
        card.listeners.append(self.tell)

    # ---------------------------------------------------------------- facts
    def catalog(self) -> dict[str, Any]:
        """What the editor offers and how it is spelled, for the window and an AI."""

        return {
            "editor_kind": "addressing", "awgs": [dict(item) for item in AWGS], "both_trigger_input": BOTH_TRIGGER_INPUT,
            "tick_ns": TICK_NS, "tone_modes": [[value, label] for value, (_code, _count, label) in TONE_MODES.items()],
            "map_orders": [list(item) for item in MAP_ORDERS],
            "files": {action: {"save": save, "name": name, "filter": filter_, "title": title}
                      for action, (save, name, filter_, title) in _FILES.items()},
            "units": {"frequency_hz": "Hz",
                      "amplitude": "1/32767 of 1 Vpp (initial and segment target amplitudes)",
                      "phase": "initial phase: the card's raw code (its full scale is not documented)",
                      "sequence_phase": "phase change per segment: 1/4096 of 90 degrees",
                      "segment_ticks": f"{TICK_NS} ns per tick",
                      "active": "read only: the tone's initial amplitude or one of its segments' is not zero"},
        }

    def _limits(self) -> dict[str, int]:
        return {"channels": self.card.channels, "segments": SEGMENT_LIMIT, "amplitude_limit": AMPLITUDE_LIMIT}

    def _awg_state(self, awg: AwgConfig) -> dict[str, Any]:
        peak, when = awg.amplitude_peak()
        meta = AWGS[awg.awg]
        return {
            "awg": awg.awg, "label": meta["label"], "trigger_input": meta["trigger_input"], "start_output": meta["start_output"],
            "source": awg.source,
            "rows": [{"index": tone.index, "frequency_hz": tone.frequency_hz, "amplitude": tone.amplitude, "phase": tone.phase,
                      "segments": tone.segments, "active": tone.active, "site": None if tone.site is None else list(tone.site),
                      "note": self._notes[awg.awg].get(tone.index)}
                     for tone in awg.rows],
            "segment_ticks": awg.segment_ticks, "segment_ns": awg.segment_ticks * TICK_NS, "segment_count": awg.segment_count,
            "sequence_ns": awg.segment_ticks * TICK_NS * awg.segment_count,
            "amplitude_sum": awg.amplitude_sum, "amplitude_peak_sum": peak, "amplitude_peak_segment": when,
            "amplitude_limit": AMPLITUDE_LIMIT,
            "armed": self.card.armed[awg.awg], "safe": self.card.safe,
            "issues": awg_issues(awg, self.card.channels),
        }

    def state(self) -> dict[str, Any]:
        """The draft and card facts the window shows."""

        card, draft = self.card, self.draft
        saved = card.saved
        dirty = saved is None or draft.digest() != saved.digest() or not card.holds_saved()
        awgs = [self._awg_state(awg) for awg in draft.awgs]
        status, word = self._status
        return {
            "editor_kind": "addressing", "open": self.is_open, "device": card.identity, "status": status, "status_word": word,
            "error": self._error, "dirty": dirty, "safe": card.safe,
            "write_enabled": card.opened and not any(awg["issues"] for awg in awgs),
            "saved_digest": None if saved is None else saved.digest(), "draft_digest": draft.digest(),
            "board": card.board(), "awgs": awgs, "limits": self._limits(), "hardware_checks": list(_hardware_checks()),
        }

    # --------------------------------------------------------------- telling
    def tell(self, *, everything: bool = False) -> None:
        """One notice with the state (and the catalog the first time), when it changed."""

        with self._lock:
            if not self.is_open or self._notify is None:
                return
            if everything:
                self._catalog_told, self._told_state = False, None
            state = self.state()
            if state == self._told_state and self._catalog_told:
                return
            value: dict[str, Any] = {"state": state}
            if not self._catalog_told:
                value["catalog"] = self.catalog()
            if self._notify(NOTICE, value):
                self._told_state, self._catalog_told = state, True
            elif not getattr(self._notify, "alive", True):
                self.close()

    def _say(self, text: str, word: str = "idle") -> None:
        self._status, self._error = (text, word), None

    def _fail(self, error: BaseException) -> None:
        self._error = str(error)
        self._status = (self._error, "error")

    # ----------------------------------------------------------------- open
    def open(self, notify: Callable[[str, Any], bool] | None) -> None:
        with self._lock:
            if notify is not None:
                self._notify = notify
            if not self.is_open:
                self.is_open = True
                self.draft = self.card.saved or CardConfig()
                for notes in self._notes:
                    notes.clear()
                self._say("Draft is the saved configuration" if self.card.saved else "No saved configuration yet")
            self.tell(everything=True)

    def close(self) -> None:
        with self._lock:
            self.is_open, self._notify = False, None
            self._told_state, self._catalog_told = None, False

    # ---------------------------------------------------------------- edits
    def _set(self, config: AwgConfig) -> None:
        self.draft = self.draft.with_awg(config)

    def _check_index(self, index: int) -> int:
        if not 0 <= index < self.card.channels:
            raise ValueError(f"tone number must be 0..{self.card.channels - 1} in this tone mode, not {index}")
        return index

    def set_rows(self, awg: int, rows: list[dict[str, Any]]) -> None:
        """Change the named fields of these tones (a tone not in the table is added; ``remove`` takes it out)."""

        config = self.draft.awg(awg)
        tones = {tone.index: tone for tone in config.rows}
        order = [tone.index for tone in config.rows]
        for row in rows:
            unknown = set(row) - set(_ROW_NAMES)
            if unknown:
                raise ValueError(f"unknown row fields {sorted(unknown)}")
            index = integer(row.get("index"), "index")
            if row.get("remove"):
                tones.pop(index, None)
                order = [item for item in order if item != index]
                continue
            tone = tones.get(index) or Tone(self._check_index(index))
            changes: dict[str, Any] = {}
            for name, low, high in (("frequency_hz", 0, INT32_MAX), ("amplitude", 0, AMPLITUDE_LIMIT), ("phase", -INT32_MAX - 1, INT32_MAX)):
                if row.get(name) is not None:
                    value = integer(row[name], name)
                    if not low <= value <= high:
                        raise ValueError(f"tone {index}: {name} must be {low}..{high}, not {value}")
                    changes[name] = value
            if "site" in row:
                site = row["site"]
                if site is None:
                    changes["site"] = None
                else:
                    if not isinstance(site, (list, tuple)) or len(site) != 2:
                        raise ValueError("a site is [row, column] or null")
                    changes["site"] = (integer(site[0], "site row"), integer(site[1], "site column"))
            tones[index] = replace(tone, **changes)
            if index not in order:
                order.append(index)
                order.sort()
        self._set(replace(config, rows=tuple(tones[index] for index in order)))
        self._say("Draft edited; card unchanged")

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
        self.set_rows(awg, [{"index": first + k, "frequency_hz": value} for k, value in enumerate(values)])
        self._say(f"{AWGS[awg]['label']}: tones {first}..{first + count - 1} at {start} Hz + k x {spacing} Hz; card unchanged")

    def map_sites(self, awg: int, rows: int, cols: int, order: str) -> None:
        """The table's tones, by tone number, onto a rows x cols lattice (tones beyond it get no site)."""

        rows, cols = integer(rows, "rows"), integer(cols, "cols")
        if rows < 1 or cols < 1:
            raise ValueError("rows and cols must be at least 1")
        if order not in dict(MAP_ORDERS):
            raise ValueError(f"order must be one of {', '.join(dict(MAP_ORDERS))}")
        sites = []
        for k in range(rows * cols):
            if order == "column_major":
                sites.append((k % rows, k // rows))
            else:
                row, column = divmod(k, cols)
                sites.append((row, cols - 1 - column if order == "serpentine" and row % 2 else column))
        config = self.draft.awg(awg)
        numbered = sorted(config.rows, key=lambda tone: tone.index)
        placed = {tone.index: (sites[k] if k < len(sites) else None) for k, tone in enumerate(numbered)}
        self._set(replace(config, rows=tuple(replace(tone, site=placed[tone.index]) for tone in config.rows)))
        self._say(f"{AWGS[awg]['label']}: {min(len(numbered), len(sites))} tones mapped onto {rows} x {cols} sites; card unchanged")

    def set_timing(self, awg: int, segment_ticks: int | None = None, segment_count: int | None = None) -> None:
        config = self.draft.awg(awg)
        changes = {}
        if segment_ticks is not None:
            changes["segment_ticks"] = integer(segment_ticks, "segment_ticks")
            if changes["segment_ticks"] < 1:
                raise ValueError("segment_ticks must be at least 1")
        if segment_count is not None:
            changes["segment_count"] = integer(segment_count, "segment_count")
            if changes["segment_count"] < 0:
                raise ValueError("segment_count must not be negative")
        self._set(replace(config, **changes))
        self._say("Sequence timing edited; card unchanged")

    def sequence(self, awg: int, index: int) -> dict[str, Any]:
        """One tone's sequence arrays, for the preview."""

        config = self.draft.awg(awg)
        tone = config.row(integer(index, "index"))
        if tone is None:
            raise ValueError(f"{AWGS[awg]['label']} has no tone {index}")
        return {"awg": awg, "index": tone.index, "segment_ticks": config.segment_ticks, "segment_ns": config.segment_ticks * TICK_NS,
                "segment_count": config.segment_count, "initial_amplitude": tone.amplitude, "initial_phase": tone.phase,
                "ids": list(tone.sequence_ids), "amplitude": list(tone.sequence_amplitude), "phase": list(tone.sequence_phase)}

    # ---------------------------------------------------------------- files
    def import_csv(self, awg: int, path: str) -> None:
        rows, layout, notes = parse_csv(Path(path).read_bytes())
        current = self.draft.awg(awg)
        lengths = [tone.segments for tone in rows if tone.segments]
        count = current.segment_count
        if lengths and not 1 <= count <= min(lengths):
            # The file does not say how many segments play: all that every loaded sequence holds.
            count = min(lengths)
        if not lengths:
            count = 0
        self._set(AwgConfig(awg, rows, current.segment_ticks, count, Path(path).name, layout))
        self._notes[awg].clear()
        self._notes[awg].update(notes)
        self._say(f"{AWGS[awg]['label']}: {len(rows)} tones read from {Path(path).name}"
                  + (f"; {count} segments play" if count else "; no sequence") + "; card unchanged"
                  + (f"; {len(notes)} rows not taken as written (see their notes)" if notes else ""),
                  "warning" if notes else "idle")

    def export_csv(self, awg: int, path: str) -> None:
        config = self.draft.awg(awg)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(format_csv(config.rows, config.layout))
        self._say(f"{AWGS[awg]['label']}: {len(config.rows)} tones written to {target.name}")

    # --------------------------------------------------------------- device
    def write(self) -> None:
        self.card.write(self.draft)
        armed = [AWGS[awg.awg]["trigger_input"] for awg in self.draft.awgs if awg.segment_count]
        self._say("Written to card" + (f"; waiting for trigger on {', '.join(armed)}" if armed else "; no sequence loaded"))

    def trigger_once(self, awg: int) -> None:
        self.card.trigger_once(awg)
        self._say(f"{AWGS[awg]['label']} triggered once; Write to card arms it again", "warning")

    def stop(self, awg: int) -> None:
        self.card.stop(awg)
        self._say(f"{AWGS[awg]['label']} stopped; Write to card arms it again", "warning")

    def safe(self) -> None:
        self.card.all_off()
        self._say("All off: both outputs silent; Write to card restores", "warning")

    def revert(self) -> None:
        self.draft = self.card.saved or CardConfig()
        for notes in self._notes:
            notes.clear()
        self._say("Draft is the saved configuration" if self.card.saved else "Draft emptied: nothing is saved yet")

    def refresh(self) -> None:
        temperature = self.card.read_temperature()
        self._say(f"Card read: {temperature:g} °C")


def _hardware_checks() -> tuple[str, ...]:
    from .card import HARDWARE_CHECKS

    return HARDWARE_CHECKS


# ------------------------------------------------------------------ commands
def _editor(card: Any, *, opening: bool = False) -> AddressingEditor:
    editor: AddressingEditor = card.editor
    if not editor.is_open:
        if not opening:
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
            extra = action(editor)
        except Exception as error:
            editor._fail(error)
            editor.tell()
            raise
        editor.tell()
        state = editor.state()
        return state if extra is None else {**state, **extra}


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


def _sequence(card: Any, awg: int, index: int) -> dict[str, Any]:
    def push(editor: AddressingEditor) -> dict[str, Any]:
        sequence = editor.sequence(awg_index(awg), index)
        if editor._notify is not None:
            editor._notify(NOTICE, {"sequence": sequence})
        return {"sequence": sequence}
    return _run(card, push)


def _awg_command(method: str) -> Callable[..., dict[str, Any]]:
    return lambda card, awg, **values: _run(card, lambda editor: getattr(editor, method)(awg_index(awg), **values))


def _plain(method: str) -> Callable[..., dict[str, Any]]:
    return lambda card: _run(card, lambda editor: getattr(editor, method)())


def _int(name: str, label: str, *, required: bool = False, description: str = "") -> AuthoringField:
    return AuthoringField(name, "int", label, required=required, description=description)


_AWG = AuthoringField("awg", "int", "Output", required=True, minimum=0, maximum=1, description="0: AWG0 (DAC1), 1: AWG1 (DAC2)")
_PATH = AuthoringField("path", "str", "File", required=True, description="a workspace-relative or absolute path on the operator's computer")
_ROW = (_int("index", "Tone", required=True, description="the tone number (vendor 通道号)"),
        _int("frequency_hz", "Frequency (Hz)"), _int("amplitude", "Initial amplitude", description="1/32767 of 1 Vpp"),
        _int("phase", "Initial phase code", description="raw code; full scale not documented"),
        AuthoringField("site", "pair", "Site", description="[row, column] of the lattice, or null for none"),
        AuthoringField("remove", "bool", "Remove", description="take this tone out of the table"))

#: The editor's commands, one per window action, each with its schema.
EDITOR_COMMANDS = (
    Command("editor_open", "Open this addressing card's editor: the draft starts as the saved configuration; an open one "
            "is answered as it stands. Returns its state and catalog.", _open),
    Command("editor_state", "The addressing editor's draft and card facts: status, dirty, board, both outputs' tables, "
            "amplitude sums, armed and safe.", _state, read_only=True),
    Command("editor_close", "Close the addressing editor: its draft is dropped (the card keeps what it plays).", _close),
    Command("editor_import_csv", "Read a vendor CSV table (重排使能,通道号,频率,幅度,初始相位,组数, then 序列号,幅度,相位 per "
            "segment) into one output's draft.", _awg_command("import_csv"), (_AWG, _PATH), file=FileParam("path", "read")),
    Command("editor_export_csv", "Write one output's draft as a vendor CSV table the vendor program reads (a table read "
            "from a file is written back byte for byte).", _awg_command("export_csv"), (_AWG, _PATH), file=FileParam("path", "write")),
    Command("editor_set_rows", "Change the named fields of these tones of one output (fields left out keep their values; "
            "a tone not in the table is added; remove takes one out).", _awg_command("set_rows"),
            (_AWG, AuthoringField("rows", "rows", "Tones", columns=_ROW))),
    Command("editor_fill_frequencies", "Set tones first..first+count-1 to start_hz + k x spacing_hz (missing tones are added).",
            _awg_command("fill_frequencies"), (_AWG, _int("start_hz", "Start (Hz)", required=True),
                                               _int("spacing_hz", "Spacing (Hz)", required=True),
                                               _int("first", "First tone", required=True), _int("count", "Count", required=True))),
    Command("editor_map_sites", "Map one output's tones, by tone number, onto a rows x cols lattice in the given order.",
            _awg_command("map_sites"), (_AWG, _int("rows", "Rows", required=True), _int("cols", "Columns", required=True),
                                        AuthoringField("order", "choice", "Order", "row_major", required=True,
                                                       choices=tuple(AuthoringChoice(value, label) for value, label in MAP_ORDERS)))),
    Command("editor_set_timing", "Set one output's segment duration (ticks of 4 ns) and the number of segments played "
            "after a trigger (left out: unchanged).", _awg_command("set_timing"),
            (_AWG, _int("segment_ticks", "Segment duration (x 4 ns)"), _int("segment_count", "Segments played"))),
    Command("editor_sequence", "One tone's sequence arrays (segment numbers, target amplitudes, phase changes) for the "
            "preview; also told to the window.", _sequence, (_AWG, _int("index", "Tone", required=True)), read_only=True),
    Command("editor_write", "Write the draft to the card (both outputs) and leave each waiting for its trigger; on "
            "success it is the saved configuration. Refused with every reason when the draft cannot be written.",
            _plain("write"), drives=True),
    Command("editor_trigger_once", "Start one output's loaded sequence once from software (ra_run), for a test without "
            "the trigger line.", _awg_command("trigger_once"), (_AWG,), drives=True),
    Command("editor_stop", "Stop one output's sequence and reset its sequencer (ra_stop, awg_rst).", _awg_command("stop"),
            (_AWG,), drives=True),
    Command("editor_safe", "All off: both outputs' sequences stopped and cleared and every amplitude 0; Write to card "
            "restores.", _plain("safe"), drives=True),
    Command("editor_revert", "Return the draft to the saved configuration.", _plain("revert")),
    Command("editor_refresh", "Read the card's temperature and state again.", _plain("refresh")),
)

__all__ = ["CONTROL_WINDOW", "EDITOR_COMMANDS", "MAP_ORDERS", "NOTICE", "AddressingEditor"]
