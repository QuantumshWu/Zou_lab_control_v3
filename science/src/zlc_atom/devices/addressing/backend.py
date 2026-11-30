"""The vendor library surface v3 drives, and what its return codes mean.

A backend is the card's DLL and nothing more: each method is one ``pxie.dll`` export
of the addressing build, named as the DLL names it, taking and answering plain
integers.  The real card's backend is ``biaozhang_pxied01.driver.PxieLibrary``
(ctypes); the virtual card's is ``simulation.addressing.InMemoryPxie``, which keeps
every call it is given.  Everything above a backend -- the open sequence, writing a
configuration, the editor -- is the same code for both.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

#: The DLL's documented return codes (vendor DLL description, 函数返回值说明), in v3's words
#: and the vendor's own (the vendor program's getErrorMsg says the same four).
RETURN_CODES: dict[int, tuple[str, str]] = {
    -1: ("the card could not be opened", "板卡打开失败"),
    -2: ("the card could not be initialised", "初始化板卡失败"),
    -3: ("the data could not be written to the card", "数据写入失败"),
    -4: ("no card has this card id", "card_id不存在"),
}


class AddressingCardError(RuntimeError):
    """A DLL call that did not answer 0."""

    def __init__(self, function: str, code: int, detail: str = "") -> None:
        meaning, vendor = RETURN_CODES.get(code, (f"an undocumented return code", ""))
        words = f"{function} returned {code}: {meaning}" + (f" ({vendor})" if vendor else "")
        super().__init__(words + (f" -- {detail}" if detail else ""))
        self.function, self.code = function, code


#: The exports whose answer is not a status: the vendor program discards both answers
#: (``FormAWG.awg0_sequency_set_Click`` and ``awg1_sequency_num_set_Click`` pop them,
#: where every other call's answer is stored and tested), and the lab's card answered
#: ``awg_sequency_num_set(N - 1 = 500)`` with 500.  Only a negative answer -- the
#: description's failure codes -- is a failure of these two.
SETTING_ANSWERS = frozenset({"awg_sequency_num_set", "awg_sequency_time_set"})


def checked(function: str, code: int) -> None:
    if code < 0 if function in SETTING_ANSWERS else code != 0:
        raise AddressingCardError(function, int(code))


@runtime_checkable
class PxieBackend(Protocol):
    """The ``pxie.dll`` (addressing build V2.1.x) exports v3 calls, as the DLL takes them."""

    #: What the backend is, for device_info (``"pxie.dll <path>"``, ``"in-memory card"``).
    description: str

    def Card_Find(self) -> tuple[int, tuple[int, ...]]:
        """``(return, ids)``: the return (<0 failure, else the number of cards) and the card ids found."""

    def Card_Open(self, card_id: int) -> int: ...

    def Card_Close(self, card_id: int) -> None: ...

    def Card_ReadTemp(self, card_id: int) -> tuple[int, float]: ...

    def PC_Reset(self, card_id: int) -> int: ...

    def ClockCard_REFCLK_Mode(self, card_id: int, mode: int) -> int: ...

    def ClockCard_REFCLK_Freq(self, card_id: int, freq: int) -> int: ...

    def Clock_Sync_End(self, card_id: int) -> int: ...

    def setParams(self, card_id: int, ssb_mode: int, amp_mode: int, a_shift: int) -> int: ...

    def ssb_param_set(self, card_id: int, awg_id: int, ch_id: int, freq: int, amp: int, init_phase: int) -> int: ...

    def ssb_param_init(self, card_id: int, awg_id: int) -> int: ...

    def ssb_run(self, card_id: int, awg_id: int) -> int: ...

    def ra_param_set(self, card_id: int, awg_id: int, ch_id: int, ra_en: int, group_count: int,
                     sequency_id: Sequence[int], amplitude: Sequence[int], delta_phase: Sequence[int]) -> int:
        """The arrays hold ``group_count`` entries; the backend gives the DLL its 4096-entry arrays."""

    def ra_run(self, card_id: int, awg_id: int) -> int: ...

    def ra_stop(self, card_id: int, awg_id: int) -> int: ...

    def awg_rst(self, card_id: int, awg_id: int) -> int: ...

    def awg_sequency_num_set(self, card_id: int, awg_id: int, sequency_num: int) -> int: ...

    def awg_sequency_time_set(self, card_id: int, awg_id: int, sequency_time: int) -> int: ...


def card_id_text(card_id: int) -> str:
    """A card id as the vendor program shows it: ``0x170000``."""

    return f"0x{int(card_id):06X}"


def card_bus(card_id: int) -> int:
    """The PCI bus of a card id (bus << 16 | device << 8 | function)."""

    return (int(card_id) >> 16) & 0xFF


def parse_card_id(text: object) -> int:
    """``0x170000`` or ``1507328`` as a card id."""

    value = str(text).strip()
    try:
        number = int(value, 16) if value.lower().startswith("0x") else int(value)
    except ValueError:
        raise ValueError(f"a card id is a number such as 0x170000 (bus 23), not {value!r}") from None
    if not 0 <= number <= 0xFFFFFF:
        raise ValueError(f"a card id is bus << 16 | device << 8 | function, at most 0xFFFFFF, not {value!r}")
    return number


__all__ = ["AddressingCardError", "PxieBackend", "RETURN_CODES", "SETTING_ANSWERS", "card_bus", "card_id_text", "checked", "parse_card_id"]
