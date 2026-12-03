"""The addressing build of Biaozhang's ``pxie.dll`` (V2.1.x), through ctypes.

Every signature is the vendor's DLL description (``Pxie.dll动态库函数说明``, items
1-27) as confirmed against the ``DllImport`` declarations of the vendor's own C#
program for this firmware (``mult_atom_ra_xz_v2_1_1_a\\auto_rearrange.exe``, read by
reflection only; docs/devices/BIAOZHANG_ADDRESSING.md):

* every export is ``CallingConvention.Cdecl`` and takes and answers 32-bit ints;
* ``ssb_param_set(card, awg, ch, freq, amp, init_phase)``: six arguments in the
  addressing build (the rearrangement build has seven);
* ``ra_param_set(card, awg, ch, ra_en, group_count, int[] sequency_id, int[] amplitude,
  int[] delta_phase)``: eight arguments; the vendor program passes 4096-entry arrays,
  and so does this driver (the first ``group_count`` entries are the sequence);
* ``Card_Find(int[] ids)``: the vendor program passes 32 entries and reads the answer
  as the number of cards (below 0: failure);
* ``Card_Close`` answers nothing; ``Card_ReadTemp(id, ref float)``.

The addressing build is told from the rearrangement build, which has the same file
name and the same other exports, by ``awg_sequency_num_set`` and
``awg_sequency_time_set`` (the DLL description's "新增函数"; both builds' export
tables were read).
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Sequence

from ..config import SEGMENT_LIMIT, SEGMENT_TICK_LIMIT

#: The ids ``Card_Find`` is given room for (the vendor program's 32).
FIND_SLOTS = 32
#: Exports only the addressing build has.
ADDRESSING_EXPORTS = ("awg_sequency_num_set", "awg_sequency_time_set")

_INT = ctypes.c_int
_ARRAY = _INT * SEGMENT_LIMIT
_SIGNATURES: dict[str, tuple[object, tuple[object, ...]]] = {
    "Card_Find": (_INT, (ctypes.POINTER(_INT),)),
    "Card_Open": (_INT, (_INT,)),
    "Card_Close": (None, (_INT,)),
    "Card_ReadTemp": (_INT, (_INT, ctypes.POINTER(ctypes.c_float))),
    "PC_Reset": (_INT, (_INT,)),
    "ClockCard_REFCLK_Mode": (_INT, (_INT, _INT)),
    "ClockCard_REFCLK_Freq": (_INT, (_INT, _INT)),
    "Clock_Sync_End": (_INT, (_INT,)),
    "setParams": (_INT, (_INT, _INT, _INT, _INT)),
    "ssb_param_set": (_INT, (_INT, _INT, _INT, _INT, _INT, _INT)),
    "ssb_param_init": (_INT, (_INT, _INT)),
    "ssb_run": (_INT, (_INT, _INT)),
    "ra_param_set": (_INT, (_INT, _INT, _INT, _INT, _INT, ctypes.POINTER(_INT), ctypes.POINTER(_INT), ctypes.POINTER(_INT))),
    "ra_run": (_INT, (_INT, _INT)),
    "ra_stop": (_INT, (_INT, _INT)),
    "awg_rst": (_INT, (_INT, _INT)),
    "awg_sequency_num_set": (_INT, (_INT, _INT, _INT)),
    "awg_sequency_time_set": (_INT, (_INT, _INT, _INT)),
}


class DriverMissing(OSError):
    """The DLL, or what it needs, cannot be loaded: the driver is not (fully) installed."""


def file_version(path: str | Path) -> str:
    """The file version a DLL's version resource states (``2.1.1.0``), or "" when it states none."""

    try:
        version = ctypes.WinDLL("version")
    except OSError:
        return ""
    name = str(path)
    size = version.GetFileVersionInfoSizeW(name, None)
    if not size:
        return ""
    buffer = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(name, 0, size, buffer):
        return ""
    pointer, length = ctypes.c_void_p(), ctypes.c_uint()
    if not version.VerQueryValueW(buffer, "\\", ctypes.byref(pointer), ctypes.byref(length)) or length.value < 52:
        return ""
    words = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_uint32 * 13)).contents
    high, low = words[2], words[3]
    return f"{high >> 16}.{high & 0xFFFF}.{low >> 16}.{low & 0xFFFF}"


#: One call into pxie.dll at a time in this process, whichever card it is for.  The DLL keeps
#: one WinDriver session for every card it serves, and is not safe to enter from two threads:
#: on 2026-11-30 the lab's two cards (bus 19 and 26) opened at once in one plugin process and
#: the second open's Card_Find answered -2 (library initialisation failed), where the same
#: two opened one after the other earlier that day.
DLL_LOCK = threading.RLock()


class OneAtATime:
    """A loaded DLL whose every call holds :data:`DLL_LOCK` for the call's duration."""

    def __init__(self, dll: object) -> None:
        self._dll = dll

    def __getattr__(self, name: str):
        function = getattr(self._dll, name)

        def call(*args):
            with DLL_LOCK:
                return function(*args)

        return call


class PxieLibrary:
    """The DLL's exports as :class:`~zlc_atom.devices.addressing.backend.PxieBackend` methods."""

    def __init__(self, path: str | Path) -> None:
        dll = Path(str(path)).expanduser()
        if not dll.is_absolute() or not dll.is_file():
            raise DriverMissing(f"pxie.dll is not at {str(path)!r}: give the absolute path of the addressing build's "
                                "pxie.dll (the vendor's mult_atom_ra_xz_v2_1_1_a folder) in Init")
        try:
            # An absolute path: Windows looks for its dependencies (WDAPI1020.dll) beside it, then in System32.
            self._dll = ctypes.CDLL(str(dll))
        except OSError as error:
            code = getattr(error, "winerror", None)
            if code == 193:
                raise DriverMissing(f"{dll} is not a 64-bit DLL: use the 64-bit pxie.dll of the addressing build") from error
            if code == 126:
                raise DriverMissing(f"{dll} could not load what it needs (WDAPI1020.dll, the Jungo WinDriver API the vendor's "
                                    "driver setup copies into System32): install the PCIe driver") from error
            raise DriverMissing(f"{dll} could not be loaded: {error}") from error
        missing = [name for name in ADDRESSING_EXPORTS if not hasattr(self._dll, name)]
        if missing:
            raise DriverMissing(f"{dll} is not the addressing build: it has no {', '.join(missing)} (the rearrangement "
                                "build's pxie.dll has the same name; use the one in mult_atom_ra_xz_v2_1_1_a)")
        for name, (result, arguments) in _SIGNATURES.items():
            function = getattr(self._dll, name)
            function.restype, function.argtypes = result, arguments
        self._dll = OneAtATime(self._dll)
        self.path = dll
        version = file_version(dll)
        self.description = f"pxie.dll (addressing build{', ' + version if version else ''}) at {dll}"

    def Card_Find(self) -> tuple[int, tuple[int, ...]]:
        ids = (_INT * FIND_SLOTS)()
        code = int(self._dll.Card_Find(ids))
        return code, tuple(int(ids[k]) for k in range(min(max(code, 0), FIND_SLOTS)))

    def Card_Open(self, card_id: int) -> int:
        return int(self._dll.Card_Open(card_id))

    def Card_Close(self, card_id: int) -> None:
        self._dll.Card_Close(card_id)

    def Card_ReadTemp(self, card_id: int) -> tuple[int, float]:
        value = ctypes.c_float()
        return int(self._dll.Card_ReadTemp(card_id, ctypes.byref(value))), float(value.value)

    def PC_Reset(self, card_id: int) -> int:
        return int(self._dll.PC_Reset(card_id))

    def ClockCard_REFCLK_Mode(self, card_id: int, mode: int) -> int:
        return int(self._dll.ClockCard_REFCLK_Mode(card_id, mode))

    def ClockCard_REFCLK_Freq(self, card_id: int, freq: int) -> int:
        return int(self._dll.ClockCard_REFCLK_Freq(card_id, freq))

    def Clock_Sync_End(self, card_id: int) -> int:
        return int(self._dll.Clock_Sync_End(card_id))

    def setParams(self, card_id: int, ssb_mode: int, amp_mode: int, a_shift: int) -> int:
        return int(self._dll.setParams(card_id, ssb_mode, amp_mode, a_shift))

    def ssb_param_set(self, card_id: int, awg_id: int, ch_id: int, freq: int, amp: int, init_phase: int) -> int:
        return int(self._dll.ssb_param_set(card_id, awg_id, ch_id, freq, amp, init_phase))

    def ssb_param_init(self, card_id: int, awg_id: int) -> int:
        return int(self._dll.ssb_param_init(card_id, awg_id))

    def ssb_run(self, card_id: int, awg_id: int) -> int:
        return int(self._dll.ssb_run(card_id, awg_id))

    def ra_param_set(self, card_id: int, awg_id: int, ch_id: int, ra_en: int, group_count: int,
                     sequency_id: Sequence[int], amplitude: Sequence[int], delta_phase: Sequence[int]) -> int:
        if not len(sequency_id) == len(amplitude) == len(delta_phase) == group_count <= SEGMENT_LIMIT:
            raise ValueError(f"ra_param_set needs {group_count} entries in each array, at most {SEGMENT_LIMIT}")
        arrays = [_ARRAY(*values) for values in (sequency_id, amplitude, delta_phase)]
        return int(self._dll.ra_param_set(card_id, awg_id, ch_id, ra_en, group_count, *arrays))

    def ra_run(self, card_id: int, awg_id: int) -> int:
        return int(self._dll.ra_run(card_id, awg_id))

    def ra_stop(self, card_id: int, awg_id: int) -> int:
        return int(self._dll.ra_stop(card_id, awg_id))

    def awg_rst(self, card_id: int, awg_id: int) -> int:
        return int(self._dll.awg_rst(card_id, awg_id))

    def awg_sequency_num_set(self, card_id: int, awg_id: int, sequency_num: int) -> int:
        # The firmware's field is 12 bits (segments played minus one): the compiler never asks more; a value past it is
        # refused here rather than cut by the hardware.
        if not 0 <= sequency_num < SEGMENT_LIMIT:
            raise ValueError(f"awg_sequency_num_set takes 0..{SEGMENT_LIMIT - 1} (segments played minus one), not {sequency_num}")
        return int(self._dll.awg_sequency_num_set(card_id, awg_id, sequency_num))

    def awg_sequency_time_set(self, card_id: int, awg_id: int, sequency_time: int) -> int:
        # The firmware's segment length is 10 bits: a larger value is cut and the sequence plays shorter than written.
        if not 1 <= sequency_time <= SEGMENT_TICK_LIMIT:
            raise ValueError(f"awg_sequency_time_set takes 1..{SEGMENT_TICK_LIMIT} ticks of 4 ns (the card's longest "
                             f"segment), not {sequency_time}")
        return int(self._dll.awg_sequency_time_set(card_id, awg_id, sequency_time))


__all__ = ["ADDRESSING_EXPORTS", "DriverMissing", "FIND_SLOTS", "PxieLibrary", "file_version"]
