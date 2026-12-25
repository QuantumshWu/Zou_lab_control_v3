"""Vaunix Lab Brick LMS synthesizer as an RF source, over the vendor DLL.

A Lab Brick is a USB HID device driven through Vaunix's ``vnx_fmsynth``
DLL, whose API speaks the instrument's own integer units: frequency in
10 Hz steps, power in quarter-dB steps.  The driver is written against a
small library Protocol so tests and the virtual bench stand in for the DLL
alone -- the unit conversions, the grid and the read-back discipline all
run as shipped.

A requested value is written as its nearest grid point, and ``tune``
reports the point the brick reads back -- the record's truth is the
readback, which the scan keeps beside its setpoint, never a refusal of a
coordinate's binary noise (contract.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from zlc_atom.devices import Turns
from zlc_atom.devices.rf.contract import FREQUENCY_FIELD, OUTPUT_FIELD, POWER_FIELD, RfSourceBase, grid_steps
from zlc_atom.devices.vendor import resolve_vendor_file

#: The instrument's own units, from the vendor API reference.
FREQUENCY_UNIT_HZ = 10.0
POWER_UNIT_DBM = 0.25


class LmsLibrary(Protocol):
    """The slice of the ``vnx_fmsynth`` API this driver consumes."""

    def device_serials(self) -> tuple[int, ...]: ...

    def open_device(self, serial: int) -> int: ...

    def close_device(self, handle: int) -> None: ...

    def is_open(self, handle: int) -> bool: ...

    def set_frequency(self, handle: int, frequency_units: int) -> None: ...

    def get_frequency(self, handle: int) -> int: ...

    def set_power(self, handle: int, power_units: int) -> None: ...

    def get_power(self, handle: int) -> int: ...

    def set_rf_on(self, handle: int, enabled: bool) -> None: ...

    def get_rf_on(self, handle: int) -> bool: ...

    def get_frequency_limits(self, handle: int) -> tuple[int, int]: ...

    def get_power_limits(self, handle: int) -> tuple[int, int]: ...

    def device_info(self, handle: int) -> dict[str, object]: ...


class CtypesLmsLibrary:
    """The real DLL behind the Protocol.  Windows only, by the vendor."""

    @staticmethod
    def _check_status(operation: str, handle: int, status: int) -> None:
        # Vendor API manual section 3.2 and LMSTest::CheckAPISet: only bit
        # 31 denotes a command error; a nonzero success is not a refusal.
        code = int(status) & 0xFFFFFFFF
        if code & 0x80000000:
            reason = {
                0x80000000: "INVALID_DEVID",
                0x80010000: "BAD_PARAMETER",
                0x80020000: "BAD_HID_IO",
                0x80030000: "DEVICE_NOT_READY",
            }.get(code, "SDK_ERROR")
            raise RuntimeError(
                f"{operation} refused for device {handle}: {reason} "
                f"(status {int(status)}, 0x{code:08X})"
            )

    @staticmethod
    def _reading(operation: str, handle: int, value: int) -> int:
        """A getter's answer.  Those it refuses with are the same codes; a power below 0 dBm sets bit
        31 too, and lies nowhere near them."""

        if 0x80000000 <= int(value) & 0xFFFFFFFF < 0x80100000:
            CtypesLmsLibrary._check_status(operation, handle, value)
        return int(value)

    def __init__(self, dll_path: str) -> None:
        import ctypes

        if not isinstance(dll_path, str) or not dll_path.strip():
            raise ValueError("the Vaunix DLL path is required")
        self._path = dll_path.strip()
        self._dll = ctypes.CDLL(self._path)
        # Real hardware, not the vendor's built-in simulator.
        self._dll.fnLMS_SetTestMode(ctypes.c_bool(False))

    def device_serials(self) -> tuple[int, ...]:
        import ctypes

        count = int(self._dll.fnLMS_GetNumDevices())
        if count <= 0:
            return ()
        identifiers = (ctypes.c_uint * count)()
        self._dll.fnLMS_GetDevInfo(identifiers)
        return tuple(
            int(self._dll.fnLMS_GetSerialNumber(identifier))
            for identifier in identifiers
        )

    def open_device(self, serial: int) -> int:
        import ctypes

        count = int(self._dll.fnLMS_GetNumDevices())
        identifiers = (ctypes.c_uint * max(count, 1))()
        self._dll.fnLMS_GetDevInfo(identifiers)
        for identifier in identifiers[:count]:
            if int(self._dll.fnLMS_GetSerialNumber(identifier)) == int(serial):
                self._check_status("fnLMS_InitDevice", int(identifier),
                                   self._dll.fnLMS_InitDevice(identifier))
                return int(identifier)
        raise LookupError(f"no Vaunix LMS with serial {serial} is attached")

    def close_device(self, handle: int) -> None:
        self._check_status("fnLMS_CloseDevice", handle, self._dll.fnLMS_CloseDevice(handle))

    def is_open(self, handle: int) -> bool:
        """Whether the brick is attached and ``handle`` still drives it: its status word, whose lowest
        two bits say connected and opened (vendor API manual, DevStatus)."""

        status = int(self._dll.fnLMS_GetDeviceStatus(handle)) & 0xFFFFFFFF
        return not status & 0x80000000 and status & 0b11 == 0b11

    def set_frequency(self, handle: int, frequency_units: int) -> None:
        self._check_status("fnLMS_SetFrequency", handle,
                           self._dll.fnLMS_SetFrequency(handle, int(frequency_units)))

    def get_frequency(self, handle: int) -> int:
        return self._reading("fnLMS_GetFrequency", handle, self._dll.fnLMS_GetFrequency(handle))

    def set_power(self, handle: int, power_units: int) -> None:
        self._check_status("fnLMS_SetPowerLevel", handle,
                           self._dll.fnLMS_SetPowerLevel(handle, int(power_units)))

    def get_power(self, handle: int) -> int:
        return self._reading("fnLMS_GetAbsPowerLevel", handle, self._dll.fnLMS_GetAbsPowerLevel(handle))

    def set_rf_on(self, handle: int, enabled: bool) -> None:
        self._check_status("fnLMS_SetRFOn", handle,
                           self._dll.fnLMS_SetRFOn(handle, bool(enabled)))

    def get_rf_on(self, handle: int) -> bool:
        return bool(self._reading("fnLMS_GetRF_On", handle, self._dll.fnLMS_GetRF_On(handle)))

    def get_frequency_limits(self, handle: int) -> tuple[int, int]:
        return (
            self._reading("fnLMS_GetMinFreq", handle, self._dll.fnLMS_GetMinFreq(handle)),
            self._reading("fnLMS_GetMaxFreq", handle, self._dll.fnLMS_GetMaxFreq(handle)),
        )

    def get_power_limits(self, handle: int) -> tuple[int, int]:
        return (
            self._reading("fnLMS_GetMinPwr", handle, self._dll.fnLMS_GetMinPwr(handle)),
            self._reading("fnLMS_GetMaxPwr", handle, self._dll.fnLMS_GetMaxPwr(handle)),
        )

    def device_info(self, handle: int) -> dict[str, object]:
        """What the loaded DLL says of itself and of the open brick: the DLL file, its API version,
        and the model name it enumerated -- a lookup in the DLL's own device table, no USB
        traffic.  Only what this DLL exports is asked; a getter it lacks is left out, one that
        refuses is named under ``unanswered``."""

        import ctypes

        facts: dict[str, object] = {"dll": self._path}
        version = getattr(self._dll, "fnLMS_GetDLLVersion", None)
        if version is not None:
            facts["sdk"] = f"vnx_fmsynth 0x{int(version()) & 0xFFFFFFFF:04X}"
        # The ANSI getter where the DLL has both; the older DLLs export only the plain name.
        model = getattr(self._dll, "fnLMS_GetModelNameA", None) or getattr(self._dll, "fnLMS_GetModelName", None)
        if model is not None:
            # MAX_MODELNAME is 32 characters with its terminator; the buffer leaves room.
            name = ctypes.create_string_buffer(64)
            status = int(model(handle, name)) & 0xFFFFFFFF
            if status & 0x80000000:
                facts["unanswered"] = f"model (status 0x{status:08X})"
            else:
                facts["model"] = name.value.decode("ascii", errors="replace")
        return facts


@dataclass(frozen=True)
class VaunixLmsConfig:
    """Which brick, plus any optional bench-policy window.

    WHERE the vendor DLL lives is a machine fact, not an apparatus fact:
    the driver looks in this family's ``vendor/`` folder (see the README
    there), so the configuration never carries a path nobody can check.
    """

    serial: int
    frequency_low_hz: float | None = None
    frequency_high_hz: float | None = None
    power_low_dbm: float | None = None
    power_high_dbm: float | None = None


class VaunixLmsRfSource(RfSourceBase):
    #: A synthesizer's level is read as a power.
    POWER_DISPLAY_UNIT = "dBm"

    def __init__(self, config: VaunixLmsConfig, *, library: LmsLibrary | None = None) -> None:
        self.config = config
        # The authored half first, with nothing open: a window that cannot
        # be honoured is refused before a USB handle exists to leak.
        super().__init__(
            frequency_low_hz=config.frequency_low_hz,
            frequency_high_hz=config.frequency_high_hz,
            power_low_dbm=config.power_low_dbm,
            power_high_dbm=config.power_high_dbm,
        )
        self._library = (
            library
            if library is not None
            else CtypesLmsLibrary(
                resolve_vendor_file(
                    __file__,
                    "vnx_fmsynth.dll",
                    what="the Vaunix LMS SDK (64-bit)",
                )
            )
        )
        #: One call of the vendor's library at a time: Stop all comes beside the call the device is in.
        self._turns = Turns()
        #: The brick's own ranges, in hertz and dBm: facts of its model, asked once.
        self._ranges: dict[str, tuple[float, float]] = {}
        self._handle = self._library.open_device(int(config.serial))
        # From here on the handle is this object's to close: a failure
        # before the constructor returns has no other owner to hand it to.
        try:
            self._attach(f"vaunix-lms:{int(config.serial)}")
        except BaseException as error:
            try:
                self._library.close_device(self._handle)
            except BaseException as close_error:
                error.add_note(
                    "closing the brick also reported: "
                    f"{type(close_error).__name__}: {close_error}"
                )
            raise

    # ------------------------------------------------------- transport verbs
    # A Lab Brick has one output, so the channel is always the bare "".
    def _ask(self, verb: str, *given: object) -> object:
        with self._turns:
            return getattr(self._library, verb)(self._handle, *given)

    def _reading(self, kind: str) -> float | bool:
        if kind == FREQUENCY_FIELD:
            return float(self._ask("get_frequency")) * FREQUENCY_UNIT_HZ
        if kind == POWER_FIELD:
            return float(self._ask("get_power")) * POWER_UNIT_DBM
        return bool(self._ask("get_rf_on"))

    def _read(self, knobs: Sequence[tuple[str, str]], *, limits: bool = False) -> None:
        del limits  # a model's own, the same for good
        for channel, kind in knobs:
            asked = self._made_safe
            self._keep(channel, kind, self._reading(kind), asked)

    def _write_frequency(self, channel: str, kind: str, value_hz: float, before: float | None) -> float:
        del channel, before
        self._ask("set_frequency", grid_steps(value_hz, FREQUENCY_UNIT_HZ, name=FREQUENCY_FIELD))
        return self._reading(kind)

    def _write_power(self, channel: str, value_dbm: float) -> float:
        del channel
        self._ask("set_power", grid_steps(value_dbm, POWER_UNIT_DBM, name=POWER_FIELD))
        return self._reading(POWER_FIELD)

    def _write_output(self, channel: str, enabled: bool) -> bool:
        del channel
        self._ask("set_rf_on", enabled)
        return self._reading(OUTPUT_FIELD)

    def _limits(self, channel: str, kind: str) -> tuple[float, float]:
        del channel
        if kind not in self._ranges:
            verb, unit = (("get_power_limits", POWER_UNIT_DBM) if kind == POWER_FIELD
                          else ("get_frequency_limits", FREQUENCY_UNIT_HZ))
            low, high = self._ask(verb)
            self._ranges[kind] = (float(low) * unit, float(high) * unit)
        return self._ranges[kind]

    def connected(self) -> bool:
        """Whether the brick is attached and this handle still drives it (``zlc_plugin.link``)."""

        return bool(self._ask("is_open"))

    def device_info(self) -> dict[str, object]:
        """The serial the brick was opened by (``open_device`` matched it exactly) and what the
        vendor library says of it (``LmsLibrary.device_info``)."""

        return {"serial": int(self.config.serial), **self._ask("device_info")}

    def close(self) -> None:
        self._ask("close_device")


__all__ = [
    "CtypesLmsLibrary",
    "FREQUENCY_UNIT_HZ",
    "LmsLibrary",
    "POWER_UNIT_DBM",
    "VaunixLmsConfig",
    "VaunixLmsRfSource",
]
