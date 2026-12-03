"""One addressing card behind any backend: its open sequence, writing a configuration, its outputs.

The real card and the virtual one are this class over different backends
(:class:`~.backend.PxieBackend`); the editor's commands, the device's open and its
safe state are written once, here and in :mod:`.editor`.

What the card is told, and on what evidence: the vendor's own C# program for this firmware (its
2.1.5 IL, read by reflection only), call for call, since the card plays as it should after that
program's calls; the DLL description and manual where the program is silent
(docs/devices/BIAOZHANG_ADDRESSING.md lists each finding):

* open: ``Card_Find`` (the configured id must be among the cards found; no other is opened),
  ``Card_Close``, 100 ms, ``Card_Open`` (the vendor program's open), then the reference clock as
  its clock buttons set it: ``ClockCard_REFCLK_Freq``, 1 ms, ``ClockCard_REFCLK_Mode``, and
  ``Clock_Sync_End``.  No ``PC_Reset`` and no ``setParams``: the vendor program calls neither when
  it opens or programs a card in the PC;
* write, per output, in the vendor program's button order: ``ssb_param_set`` for every tone (#12;
  a tone the table does not hold: 0 Hz, idle 0), ``ssb_param_init`` and ``ssb_run`` (#14, #15,
  "子波运行"), ``ra_param_set`` for every tone (#13: ra_en is whether the tone has a sequence,
  group_count its segments), and, when a sequence is loaded, ``awg_sequency_num_set`` (#26: the
  segments minus one, per output in 0x12C's halves); an output whose ``repeat`` is ``once`` is first
  stopped and reset (``ONCE_STEPS``, until the playback probe shows which step it is).  Then the card's one segment length,
  ``awg_sequency_time_set`` once (#27: the DLL's machine code writes it to the card-wide 0x13A,
  whatever the output; at most 1023 ticks).  Nothing is stopped or reset first: the vendor program
  does not.  The output then waits for its trigger (AWG0 DIO7, AWG1 DIO8, both DIO6), or Trigger
  once (``ra_run``) / Trigger both (``ra_runDouble``); once started it repeats its sequence until
  All off (measured with the vendor program).  ``ra_param_init`` (#16) is never called, as by the
  vendor program;
* all off: per output ``ra_stop``, ``awg_rst``, every tone's sequence cleared and its
  amplitude 0, ``ssb_param_init`` and ``ssb_run``.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Any, Callable

from .backend import AddressingCardError, PxieBackend, card_bus, card_id_text, checked
from .compile import CompiledAwg, compile_card
from .config import AWGS, CHANNELS, CardConfig
from .store import ConfigStore

_LOG = logging.getLogger("zlc_atom.devices.addressing")

#: Absolute zero in °C as the DLL states it: ``Card_ReadTemp`` answers a 32-bit float, in which
#: -273.15 is -273.1499938..., above the double -273.15 -- so the bound is taken in that float.
#: A temperature at or below it is no reading.
ABSOLUTE_ZERO_C = ctypes.c_float(-273.15).value

#: The physical output Stop all makes safe: both outputs all off (restored only by Write to card).
ADDRESSING_OUTPUT = "addressing"

#: ``ClockCard_REFCLK_Mode``'s codes (vendor DLL description #9).
CLOCK_MODES = {"internal": 0, "external": 1}
#: ``ClockCard_REFCLK_Freq``'s values in MHz (#10): internal is 125 MHz only.
CLOCK_MHZ = (125, 10)

#: What only the hardware can say: shown in the editor and the device's documentation until confirmed.
#: What a write adds, per output, before programming one whose ``repeat`` is ``once``.  The vendor program's flow
#: (``forever``) repeats a started sequence until All off; v3's earlier flow, which also reset the card at every open
#: (PC_Reset), set setParams and stopped and reset each output before writing, played it once.  Which of those steps
#: makes it play once is for tools/addressing_playback_probe.py to show on the card; until then ``once`` is the
#: write's stop and reset (the manual calls them leaving the sequence and resetting its run), the likeliest.
ONCE_STEPS = ("ra_stop", "awg_rst")

HARDWARE_CHECKS = (
    "That a tone whose idle (ssb_param_set amp) is 0 plays its sequence at each segment's amplitude after the trigger "
    "(the card's gain/switch mode is left as it is: neither v3 nor the vendor program sets it).",
    "How the card takes a segment's phase value: v3 sends each segment's change from the segment before "
    "(the vendor's words 'phase change', taken literally; compile.card_phase_changes), not the phase itself.",
    "That awg_sequency_num_set(N - 1) plays N segments: the DLL description calls its value the number of "
    "segments to play, but the vendor program passes its segment count minus one; v3 passes N - 1.",
    "What a trigger does while the output is playing (it repeats its sequence once started): restart from the first "
    "segment, or nothing.",
    "The full scale of the initial phase code (the lab's tables reach 14912; shown as a raw code).",
    "That All off (sequences stopped and cleared, every amplitude 0) leaves both outputs silent.",
    "Which step makes an output play its sequence once (repeat: once): v3 stops and resets the output before writing "
    "it (ra_stop, awg_rst), to be confirmed by tools/addressing_playback_probe.py on the card.",
    "With repeat once: whether the next trigger plays the sequence again without a new Write.",
)


def _wait(seconds: float) -> None:
    time.sleep(seconds)


class AddressingCard:
    """One opened card: its facts, what it holds, and the actions on it."""

    model = "Biaozhang PXIED01GXZ neutral-atom addressing card"

    def __init__(self, backend: PxieBackend, *, card_id: int, location: str = "", clock_mode: str = "internal",
                 clock_mhz: int = 125, identity: str = "", model: str = "",
                 store: "ConfigStore | None" = None, wait: Callable[[float], None] = _wait) -> None:
        if clock_mode not in CLOCK_MODES:
            raise ValueError(f"reference clock must be internal or external, not {clock_mode!r}")
        if clock_mhz not in CLOCK_MHZ or (clock_mode == "internal" and clock_mhz != 125):
            raise ValueError("the internal reference clock is 125 MHz; an external one is 10 or 125 MHz")
        #: Tones per output: 64 (2 x 64, the mode the vendor program's PC path always uses: it never calls setParams).
        self.channels = CHANNELS
        self.backend, self.card_id = backend, int(card_id)
        self.clock_mode, self.clock_mhz = clock_mode, int(clock_mhz)
        #: The card's PCI location path: which card this is.  ``card_id`` is only this open's fact (its bus now).
        self.location = location
        self.identity = identity or f"addressing:{location or card_id_text(card_id)}"
        if model:
            self.model = model
        self._wait = wait
        #: Where a written configuration is kept for the next open (None: kept in memory only).
        self.store = store
        #: Why the saved configuration was not written back at open (empty: it was, or there was none).
        self.restore_note = ""
        self._lock = threading.RLock()
        self.opened = False
        #: Each output's compiled digest as last written in full (None: none, or All off since).
        self.on_card: tuple[str, str] | None = None
        self._saved_card: tuple[str, str] | None = None
        #: The configuration a successful Write made the device's own.
        self.saved: CardConfig | None = None
        #: Per output: its sequence is loaded and waits for a trigger.
        self.armed = [False, False]
        #: Per output: started (Trigger once or Trigger both here; a hardware trigger the software cannot see) -- with
        #: repeat forever repeating its sequence until All off (seen on the lab's card after the vendor program's one
        #: ra_run), with repeat once playing it once.
        self.playing = [False, False]
        #: Both outputs were switched off (All off, Stop all) and nothing was written since.
        self.safe = False
        self.temperature_c: float | None = None
        #: Who is told when the card changes outside an editor command (the editor, once opened).
        #: Each output's repeat as last written (what a start does).
        self.written_repeat = ["forever", "forever"]
        self.listeners: list[Callable[[], None]] = []
        from .editor import AddressingEditor

        self.editor = AddressingEditor(self)

    # ---------------------------------------------------------------- calls
    def _call(self, function: str, *args: Any) -> Any:
        answer = getattr(self.backend, function)(self.card_id, *args)
        if function == "Card_ReadTemp":
            code, value = answer
            checked(function, code)
            return value
        checked(function, answer)
        return answer

    @property
    def card_text(self) -> str:
        return card_id_text(self.card_id)

    @property
    def bus(self) -> int:
        return card_bus(self.card_id)

    def _told(self) -> None:
        for listener in list(self.listeners):
            try:
                listener()
            except Exception:  # noqa: BLE001 -- a window that cannot be told never fails the card
                _LOG.exception("addressing editor notice failed")

    # ----------------------------------------------------------------- open
    def found_cards(self) -> tuple[int, ...]:
        """``Card_Find``: the card ids on this computer."""

        code, ids = self.backend.Card_Find()
        if code < 0:
            raise AddressingCardError("Card_Find", int(code))
        return tuple(int(card) for card in ids)

    def open(self) -> None:
        """Find, open and clock the card as the vendor program does, then write its saved configuration back (none: all off)."""

        with self._lock:
            found = self.found_cards()
            if self.card_id not in found:
                listed = ", ".join(f"{card_id_text(card)} (bus {card_bus(card)})" for card in found) or "none"
                raise AddressingCardError("Card_Find", -4, f"card {self.card_text} (bus {self.bus}"
                                          + (f", at {self.location}" if self.location else "")
                                          + f") is not among the cards Card_Find lists: {listed}; no other card is opened")
            # A handle an earlier open of this card left is released first (the DLL cannot be asked); the
            # vendor program's open does the same and waits 100 ms between.
            self.backend.Card_Close(self.card_id)
            self._wait(0.1)
            self._call("Card_Open")
            self.opened = True
            try:
                # The vendor program's clock buttons: frequency, 1 ms, mode; then "时钟同步完成".
                self._call("ClockCard_REFCLK_Freq", self.clock_mhz)
                self._wait(0.001)
                self._call("ClockCard_REFCLK_Mode", CLOCK_MODES[self.clock_mode])
                self._call("Clock_Sync_End")
                self.read_temperature()
                self._restore()
            except BaseException:
                self.close()
                raise
            _LOG.info("OPENED card=%s bus=%d clock=%s/%d MHz device=%s", self.card_text, self.bus,
                      self.clock_mode, self.clock_mhz, self.identity)

    def _restore(self) -> None:
        """The saved configuration written to the card again; when there is none, or it cannot be, all off."""

        try:
            saved = None if self.store is None else self.store.load()
        except ValueError as error:
            saved, self.restore_note = None, str(error)
        if saved is not None:
            try:
                self.write(saved, keep=False)
                _LOG.info("RESTORED card=%s digest=%s device=%s", self.card_text, saved.digest(), self.identity)
                return
            except ValueError as error:
                # Not this card's any more (another tone mode): it stays saved, the card stays off.
                self.saved, self.restore_note = saved, f"the saved configuration was not written back: {error}"
        if self.restore_note:
            _LOG.warning("NOT RESTORED card=%s: %s device=%s", self.card_text, self.restore_note, self.identity)
        self.all_off()

    def close(self) -> None:
        """Release the card; its outputs keep what they play (All off switches them off)."""

        with self._lock:
            self.editor.close()
            if self.opened:
                self.opened = False
                self.backend.Card_Close(self.card_id)
                _LOG.info("CLOSED card=%s device=%s", self.card_text, self.identity)

    def _require_open(self) -> None:
        if not self.opened:
            raise RuntimeError(f"addressing card {self.card_text} is not open")

    # ---------------------------------------------------------------- write
    def compile(self, config: CardConfig) -> tuple[CompiledAwg, CompiledAwg]:
        """Both outputs of ``config`` on the card's one grid, for this card's tone mode (the one compiler)."""

        return compile_card(config, self.channels)

    def write(self, config: CardConfig, *, keep: bool = True) -> None:
        """Program both outputs with ``config`` and leave each waiting for its trigger; it becomes the saved one
        (``keep``: written to the store for the next open).

        Refused, with every reason, when it does not compile.
        """

        compiled = self.compile(config)
        issues = [issue for awg in compiled for issue in awg.issues]
        if issues:
            raise ValueError("not written: " + "; ".join(issues))
        with self._lock:
            self._require_open()
            self.on_card, self.armed, self.playing = None, [False, False], [False, False]
            self.safe = False
            for awg in compiled:
                self._program(awg)
            ticks = max(awg.segment_ticks for awg in compiled)
            if ticks:
                # The card's one segment length (0x13A), both outputs': once, after the segment counts, as the vendor
                # program's 序列设置 does; its output argument is not read by the DLL.
                self._call("awg_sequency_time_set", 0, ticks)
            self.on_card = tuple(awg.card_digest() for awg in compiled)
            self.armed = [bool(awg.sequences) for awg in compiled]
            self.written_repeat = [awg.repeat for awg in compiled]
            # Saved first, marked saved after (SPEC §7.6): a configuration the next open would not find is not the
            # saved one, so the draft stays dirty and the status says the card holds what the file does not.
            if keep and self.store is not None:
                try:
                    self.store.save(config)
                except Exception as error:
                    raise RuntimeError(f"written to the card, but not saved ({self.store.path}: {error}); the next open "
                                       "writes back the configuration saved before") from error
            self.saved, self._saved_card = config, self.on_card
            self.restore_note = ""
            _LOG.info("WRITTEN card=%s digest=%s awg0=%d segments awg1=%d segments device=%s", self.card_text,
                      config.digest(), compiled[0].segment_count, compiled[1].segment_count, self.identity)

    def _program(self, awg: CompiledAwg) -> None:
        number = awg.awg
        if awg.repeat == "once":
            for step in ONCE_STEPS:
                self._call(step, number)
        tones = {tone.index: tone for tone in awg.tones}
        for channel in range(self.channels):
            tone = tones.get(channel)
            self._call("ssb_param_set", number, channel, *((tone.frequency_hz, tone.idle, tone.phase) if tone else (0, 0, 0)))
        self._call("ssb_param_init", number)
        self._call("ssb_run", number)
        for channel in range(self.channels):
            amplitudes, phases = awg.sequences.get(channel, ((), ()))
            count = len(amplitudes)
            # ra_en is whether the tone has a sequence; sequency_id numbers its segments 0..n-1.
            self._call("ra_param_set", number, channel, 1 if count else 0, count, tuple(range(count)), amplitudes, phases)
        if awg.sequences:
            # The segments played minus one: what the vendor program passes (its IL subtracts 1 from
            # Sequency_Num), where the DLL description says only "the number of segments to play".
            self._call("awg_sequency_num_set", number, awg.segment_count - 1)

    # -------------------------------------------------------------- actions
    def trigger_once(self, awg: int) -> None:
        """One software start of ``awg``'s loaded sequence (``ra_run``, a test without the trigger line).

        Once started the output repeats its sequence until All off (repeat forever; on the lab's card, after the vendor
        program's one ra_run; the all-zero segment that ends every sequence is the pause between two runs), or plays it
        once (repeat once)."""

        with self._lock:
            self._require_open()
            if not self.armed[awg]:
                raise RuntimeError(f"{AWGS[awg]['label']} has no sequence loaded: Write to card first")
            self._call("ra_run", awg)
            self.playing[awg] = True
            _LOG.info("STARTED awg=%d card=%s device=%s", awg, self.card_text, self.identity)

    def trigger_both(self) -> None:
        """Both outputs started at once (``ra_runDouble``, the vendor program's 两维同时重排 -- what the DIO6 input does),
        each repeating its sequence until All off."""

        with self._lock:
            self._require_open()
            if not any(self.armed):
                raise RuntimeError("no output has a sequence loaded: Write to card first")
            self._call("ra_runDouble")
            self.playing = [self.playing[number] or self.armed[number] for number in (0, 1)]
            _LOG.info("STARTED both card=%s device=%s", self.card_text, self.identity)

    def all_off(self) -> None:
        """Both outputs silent: sequences stopped and cleared, every tone's amplitude 0.

        Every step of both outputs is tried whatever another answered (SPEC §7.3): one failed call never
        leaves the other output playing.  Only when all succeed is the card safe; otherwise every failed
        step is named in one error.
        """

        with self._lock:
            self._require_open()
            self.on_card, self.armed, self.playing, self.safe = None, [False, False], [False, False], False
            failed: list[str] = []

            def attempt(function: str, *args: Any) -> None:
                try:
                    self._call(function, *args)
                except Exception as error:  # noqa: BLE001 -- collected: the remaining steps still run
                    failed.append(str(error) if isinstance(error, AddressingCardError) else f"{function}: {error}")

            for number in (0, 1):
                attempt("ra_stop", number)
                attempt("awg_rst", number)
                for channel in range(self.channels):
                    attempt("ra_param_set", number, channel, 0, 0, (), (), ())
                for channel in range(self.channels):
                    attempt("ssb_param_set", number, channel, 0, 0, 0)
                attempt("ssb_param_init", number)
                attempt("ssb_run", number)
            if failed:
                _LOG.warning("ALL OFF FAILED card=%s steps=%d device=%s", self.card_text, len(failed), self.identity)
                raise RuntimeError(f"All off did not complete on card {self.card_text}: {len(failed)} steps failed "
                                   f"(the others were done): " + "; ".join(failed))
            self.safe = True
            _LOG.info("ALL OFF card=%s device=%s", self.card_text, self.identity)

    def make_safe(self, output: str) -> None:
        """Stop all: both outputs all off; the window is told either way (it shows the card off until Write to card)."""

        del output
        try:
            self.all_off()
        finally:
            self._told()

    def snapshot(self) -> dict[str, object]:
        """The run record's account of this card, read once per run: the saved configuration's identifier and
        summary, and whether the card holds it armed (never the per-segment tables)."""

        with self._lock:
            record: dict[str, object] = {"card": self.card_text}
            if self.safe:
                record["state"] = "off"
            elif not self.holds_saved():
                record["state"] = "not the saved configuration"
            elif any(self.playing):
                record["state"] = self.playing_words()
            else:
                record["state"] = "armed"
            if self.saved is not None:
                outputs = []
                for awg, compiled in zip(self.saved.awgs, self.compile(self.saved)):
                    if not awg.tones and not awg.program:
                        continue
                    item: dict[str, object] = {"awg": awg.awg, "tones": len(awg.tones), "program_rows": len(awg.program),
                                               "segments": compiled.segment_count, "grid_ns": compiled.grid_ns,
                                               "peak_sum": compiled.peak_sum, "repeat": awg.repeat}
                    if awg.source:
                        item["source"] = awg.source
                    outputs.append(item)
                record["configuration"] = {"digest": self.saved.digest(), "outputs": outputs,
                                           "shapes": [shape.name for shape in self.saved.shapes]}
            return record

    def read_temperature(self) -> float | None:
        """``Card_ReadTemp`` in °C; None when its answer is not a reading: at or below absolute zero (the lab's
        two cards answer -273.15 °C, a sensor reading 0 K)."""

        with self._lock:
            self._require_open()
            value = float(self._call("Card_ReadTemp"))
            self.temperature_c = round(value, 2) if value > ABSOLUTE_ZERO_C else None
            return self.temperature_c

    # ----------------------------------------------------------------- facts
    def playing_words(self) -> str:
        """What the started outputs do, in the run record's and the window's words."""

        repeats = {self.written_repeat[number] for number in (0, 1) if self.playing[number]}
        if repeats == {"forever"}:
            return "playing (repeats until All off)"
        if repeats == {"once"}:
            return "started (plays its sequence once)"
        return "; ".join(f"{AWGS[number]['label']} " + ("repeats until All off" if self.written_repeat[number] == "forever"
                                                          else "plays once") for number in (0, 1) if self.playing[number])

    def holds_saved(self) -> bool:
        """The card holds the saved configuration as written (not switched off since)."""

        return self.saved is not None and self.on_card is not None and self.on_card == self._saved_card

    def board(self) -> dict[str, Any]:
        return {"location": self.location, "card_id": self.card_text, "bus": self.bus, "opened": self.opened,
                "clock_mode": self.clock_mode,
                "clock_mhz": self.clock_mhz, "temperature_c": self.temperature_c}

    def device_info(self) -> dict[str, str]:
        return {"model": self.model, "location": self.location, "card": f"{self.card_text} (bus {self.bus}, this open)",
                "driver": self.backend.description}


__all__ = ["ADDRESSING_OUTPUT", "AddressingCard", "CLOCK_MHZ", "CLOCK_MODES", "HARDWARE_CHECKS", "ONCE_STEPS"]
