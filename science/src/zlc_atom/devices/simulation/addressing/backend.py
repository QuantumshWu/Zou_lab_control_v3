"""An in-memory addressing card: the ``pxie.dll`` surface over a pretend card that keeps every call.

It answers as the DLL documents (0 on success, -4 for a card id it does not hold,
-1 for a card not opened) and holds what it was told, so a test can assert both
the calls in order (:attr:`InMemoryPxie.calls`) and what each output would play.
"""

from __future__ import annotations

import ctypes
from typing import Sequence

from zlc_atom.devices.addressing.config import CHANNELS
from zlc_atom.devices.addressing.location import PciCard

#: The virtual chassis: where its two cards sit, and the bus Windows would give each (as two Biaozhang cards).
VIRTUAL_PCI = (
    PciCard("PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)", 0x13, 0, 0, "OK"),
    PciCard("PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(1000)#PCI(0000)", 0x1A, 0, 0, "OK"),
)
VIRTUAL_CARDS = tuple(card.card_id for card in VIRTUAL_PCI)


class InMemoryPxie:
    """The addressing build's exports over pretend cards; ``fail`` makes one export answer a code."""

    description = "in-memory card (virtual)"

    def __init__(self, cards: Sequence[int] = VIRTUAL_CARDS, *, channels: int = CHANNELS) -> None:
        self.cards = tuple(int(card) for card in cards)
        self.calls: list[tuple[object, ...]] = []
        self.open: set[int] = set()
        #: export name -> the code it answers instead of 0 (a test's fault).
        self.fail: dict[str, int] = {}
        self.temperature_c = 41.5
        #: (card, awg, channel) -> (freq, amp, phase) and -> (ra_en, ids, amplitude, phase).
        self.ssb: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        self.sequences: dict[tuple[int, int, int], tuple[int, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
        self.timing: dict[tuple[int, int], dict[str, int]] = {}
        #: card -> its one segment length in ticks (awg_sequency_time_set; the card-wide 0x13A).
        self.segment_ticks: dict[int, int] = {}
        self.running: dict[tuple[int, int], str] = {}
        self._channels = channels

    def _answer(self, name: str, card: int, *args: object, needs_open: bool = True) -> int:
        self.calls.append((name, card, *args))
        if name in self.fail:
            return self.fail[name]
        if card not in self.cards:
            return -4
        if needs_open and card not in self.open:
            return -1
        return 0

    def Card_Find(self) -> tuple[int, tuple[int, ...]]:
        self.calls.append(("Card_Find",))
        if "Card_Find" in self.fail:
            return self.fail["Card_Find"], ()
        return len(self.cards), self.cards

    def Card_Open(self, card_id: int) -> int:
        code = self._answer("Card_Open", card_id, needs_open=False)
        if code == 0:
            self.open.add(card_id)
        return code

    def Card_Close(self, card_id: int) -> None:
        self.calls.append(("Card_Close", card_id))
        self.open.discard(card_id)

    def Card_ReadTemp(self, card_id: int) -> tuple[int, float]:
        # The DLL answers a 32-bit float; the virtual card answers the same float, not the double it was given.
        return self._answer("Card_ReadTemp", card_id), ctypes.c_float(self.temperature_c).value

    def ClockCard_REFCLK_Mode(self, card_id: int, mode: int) -> int:
        return self._answer("ClockCard_REFCLK_Mode", card_id, mode)

    def ClockCard_REFCLK_Freq(self, card_id: int, freq: int) -> int:
        return self._answer("ClockCard_REFCLK_Freq", card_id, freq)

    def Clock_Sync_End(self, card_id: int) -> int:
        return self._answer("Clock_Sync_End", card_id)

    def ssb_param_set(self, card_id: int, awg_id: int, ch_id: int, freq: int, amp: int, init_phase: int) -> int:
        code = self._answer("ssb_param_set", card_id, awg_id, ch_id, freq, amp, init_phase)
        if code == 0:
            if not 0 <= ch_id < self._channels:
                return -3
            self.ssb[(card_id, awg_id, ch_id)] = (freq, amp, init_phase)
        return code

    def ssb_param_init(self, card_id: int, awg_id: int) -> int:
        return self._answer("ssb_param_init", card_id, awg_id)

    def ssb_run(self, card_id: int, awg_id: int) -> int:
        code = self._answer("ssb_run", card_id, awg_id)
        if code == 0:
            self.running[(card_id, awg_id)] = "tones"
        return code

    def ra_param_set(self, card_id: int, awg_id: int, ch_id: int, ra_en: int, group_count: int,
                     sequency_id: Sequence[int], amplitude: Sequence[int], delta_phase: Sequence[int]) -> int:
        ids, amps, phases = tuple(sequency_id), tuple(amplitude), tuple(delta_phase)
        code = self._answer("ra_param_set", card_id, awg_id, ch_id, ra_en, group_count, ids, amps, phases)
        if code == 0:
            if not (len(ids) == len(amps) == len(phases) == group_count <= 4096):
                return -3
            self.sequences[(card_id, awg_id, ch_id)] = (ra_en, ids, amps, phases)
        return code

    def ra_run(self, card_id: int, awg_id: int) -> int:
        code = self._answer("ra_run", card_id, awg_id)
        if code == 0:
            self.running[(card_id, awg_id)] = "sequence"
        return code

    def ra_runDouble(self, card_id: int) -> int:
        code = self._answer("ra_runDouble", card_id)
        if code == 0:
            for awg_id in (0, 1):
                self.running[(card_id, awg_id)] = "sequence"
        return code

    def ra_stop(self, card_id: int, awg_id: int) -> int:
        code = self._answer("ra_stop", card_id, awg_id)
        if code == 0 and self.running.get((card_id, awg_id)) == "sequence":
            self.running[(card_id, awg_id)] = "tones"
        return code

    def awg_rst(self, card_id: int, awg_id: int) -> int:
        return self._answer("awg_rst", card_id, awg_id)

    # The two sequence settings answer the value they set, as the lab's card answered awg_sequency_num_set(500) with
    # 500 (backend.SETTING_ANSWERS); a failure is still a negative code.
    def awg_sequency_num_set(self, card_id: int, awg_id: int, sequency_num: int) -> int:
        code = self._answer("awg_sequency_num_set", card_id, awg_id, sequency_num)
        if code == 0:
            self.timing.setdefault((card_id, awg_id), {})["num"] = sequency_num
            return sequency_num
        return code

    def awg_sequency_time_set(self, card_id: int, awg_id: int, sequency_time: int) -> int:
        code = self._answer("awg_sequency_time_set", card_id, awg_id, sequency_time)
        if code == 0:
            # One register for the card (the DLL does not read awg_id): both outputs play this segment length.
            self.segment_ticks[card_id] = sequency_time
            return sequency_time
        return code

    # ---------------------------------------------------------------- reads
    def amplitudes(self, card_id: int, awg_id: int) -> dict[int, int]:
        """What each tone of one output was last told to play initially (channel -> amplitude)."""

        return {channel: values[1] for (card, awg, channel), values in self.ssb.items() if (card, awg) == (card_id, awg_id)}

    def names(self) -> list[str]:
        return [str(call[0]) for call in self.calls]


__all__ = ["InMemoryPxie", "VIRTUAL_CARDS", "VIRTUAL_PCI"]
