"""Tunable devices read and tuned in a unit the operator picked (PROTOCOL §8).

A device's tunable quartet (``tunable_fields``/``tune``/``tunable_values``/
``settings_provenance``) speaks each knob in its own unit.  Device Control may
show a knob in another spelling (MHz for a hertz field, mW for a dBm one): a
native adapter owns conversions that depend on its state (an RF amplitude
into the channel's load), every other one goes through the shared registry,
an exact decimal shift within a unit family.  The SDK's ``fields`` and
``tune`` ops serve these; the plugin package re-exports them for its own use.
The ``snapshot`` op (configured acquisition state) answers through the same rule: the
adapter's own answer when it has one, else its quartet's reads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from zlc_data.units import DEFAULT_UNITS, Scaled

from .capabilities import TUNABLE, takes


def is_tunable(device: object) -> bool:
    """Whether ``device`` speaks the whole tunable quartet.

    ``tunable_fields`` declares its knobs, ``tune`` moves one,
    ``tunable_values`` reads them all and ``settings_provenance`` names the
    session and epoch a reading belongs to.  A scan records the values, Device
    Control checks the provenance and the host serves all four, so a device
    with only part of the set has no knobs anywhere.
    """

    return all(callable(getattr(device, name, None)) for name in TUNABLE)


def _converted(values: Sequence[Any], source: str, target: str) -> list[float | None]:
    """A device's numbers between units, by the registry's own conversion, all in one question
    of the core; None where there is none.

    The same conversion the forms show a value through: exact decimal
    shifts within a unit family, and never a reading of typed text, where
    a bare prefix letter or a float32's short spelling would decide it.
    """

    converted = iter(DEFAULT_UNITS.convert_decimals([value for value in values if value is not None], source, target))
    return [None if value is None else float(next(converted)) for value in values]


def refresh_tunable_fields(device: Any, within: float | None = None) -> tuple[Any, ...]:
    """Read current device fields once through the adapter's refresh entry; one that takes ``within``,
    the seconds this may take, answers with what its instrument last said where reading takes longer."""
    refresh = getattr(device, "refresh_tunable_fields", None)
    if not callable(refresh):
        return tuple(device.tunable_fields())
    return tuple(refresh(within=within) if within is not None and takes(refresh, "within") else refresh())


def read_tunable_in_unit(device: Any, name: str, unit: str = "") -> Any:
    """Read a knob without changing it; blank requests its standing unit.

    Native adapters own load/waveform-dependent conversion. Ordinary adapters
    retain their declared unit and use the shared unit conversion at this edge.
    """
    native = getattr(device, "read_tunable_in_unit", None)
    if callable(native):
        return native(name, unit)
    field = next((item for item in device.tunable_fields() if item.metadata.name == name), None)
    if field is None:
        raise ValueError(f"device has no tunable field {name!r}")
    return convert_tunable_field(field, unit)


def convert_step(step: float, source: str, target: str) -> float | None:
    """A step -- a difference -- in another spelling, exactly: where the two differ
    by a factor (Hz and MHz); None where a level is a power (dBm and mW), which
    has no constant step.  The registry's conversion types decide (converting 0
    can itself fail for W -> dBm)."""
    source, target = source or "1", target or "1"
    if source == target:
        return step
    origin, destination = DEFAULT_UNITS.resolve(source), DEFAULT_UNITS.resolve(target)
    own_family, _ = DEFAULT_UNITS.family_and_prefix(origin)
    target_family, _ = DEFAULT_UNITS.family_and_prefix(destination)
    linear = own_family == target_family or (
        isinstance(origin.conversion, Scaled) and isinstance(destination.conversion, Scaled)
    )
    return _converted((step,), source, target)[0] if linear else None


def convert_tunable_field(field: Any, unit: str) -> Any:
    """Re-spell an ordinary field, including its step, through one scalar path.

    Native adapters can use this for knobs whose conversion does not depend
    on their hardware state, while still owning load-dependent amplitude.
    """
    source = field.metadata.unit or "1"
    target = unit or source
    if target == source:
        return field

    metadata = field.metadata
    step = None if metadata.step is None else convert_step(metadata.step, source, target)
    default, minimum, maximum, current, *limits = _converted(
        (metadata.default, metadata.minimum, metadata.maximum, field.current, *(field.device_limits or ())), source, target)
    return replace(
        field,
        metadata=replace(metadata, unit=target, value_type="float" if metadata.value_type == "int" else metadata.value_type,
                         default=default, minimum=minimum, maximum=maximum, step=step),
        current=current,
        device_limits=None if field.device_limits is None else tuple(limits),
    )


def tune_in_unit(device: Any, name: str, value: Any, unit: str) -> Any:
    """Apply an authored quantity and return readback in the requested unit."""
    if not unit or value is None:
        return device.tune(name, value)
    native = getattr(device, "tune_in_unit", None)
    if callable(native):
        return native(name, value, unit)
    field = read_tunable_in_unit(device, name)
    target = field.metadata.unit or "1"
    source = unit or target
    if source == target:
        return device.tune(name, value)
    (requested,) = _converted((value,), source, target)
    if field.metadata.value_type == "int" and requested.is_integer():
        requested = int(requested)
    actual = device.tune(name, requested)
    return _converted((actual,), target, source)[0]


def convert_tunable_value(device: Any, name: str, value: Any, source_unit: str, target_unit: str) -> Any:
    """Read-only conversion of a desired quantity, never a device command."""
    if value is None or source_unit == target_unit:
        return value
    native = getattr(device, "convert_tunable_value", None)
    if callable(native):
        return native(name, value, source_unit, target_unit)
    several = isinstance(value, (tuple, list))
    converted = _converted(value if several else (value,), source_unit or "1", target_unit or "1")
    return tuple(converted) if several else converted[0]


def reports_settings(device: Any) -> bool:
    """Whether ``snapshot`` can answer for ``device`` (its open answer says so)."""
    return callable(getattr(device, "snapshot", None)) or is_tunable(device)


def snapshot(device: Any, units: Mapping[str, str] | None = None, within: float | None = None) -> Any:
    """The device's settings at acquisition (PROTOCOL §5), never a device command.

    What a run records of a device is the device's to say (its own
    ``snapshot()``; one that takes ``within``, the seconds it may take, answers
    from what it last read where reading takes longer): what matters of the
    instrument, not every knob, least of all what this program holds beside it.
    A tunable one that says nothing answers what the ``values`` op does, all of its
    quartet's reads, and the unit each is in (a number is never recorded
    without what it counts); any other does not report its settings (None).
    ``units`` (field -> spelling) are the ones the operator keeps for some
    fields: each recorded value of those is converted into its unit, by the
    device's own conversion where it has one (an RF level into its load),
    and recorded in that unit only.
    """
    native = getattr(device, "snapshot", None)
    if callable(native):
        return in_units(device, native(within=within) if within is not None and takes(native, "within") else native(), units)
    if is_tunable(device):
        values = dict(device.tunable_values())
        own = {field.metadata.name: field.metadata.unit for field in device.tunable_fields()
               if field.metadata.name in values and field.metadata.unit not in (None, "", "1")}
        return in_units(device, {"values": values, "units": own, "provenance": dict(device.settings_provenance())}, units)
    return None


def in_units(device: Any, record: Any, units: Mapping[str, str] | None) -> Any:
    """A settings record (``{values, units}``) with each field ``units`` names in that unit.

    A field recorded without a unit is not a quantity and stays as it is; so
    does any record that is not of that shape (a board's program), and a
    reading the unit cannot say (0 Vpp in dBm), which keeps its own unit beside it.
    """
    if not units or not isinstance(record, Mapping) or not isinstance(record.get("values"), Mapping):
        return record
    values, recorded = dict(record["values"]), dict(record.get("units") or {})
    for name, unit in units.items():
        source = recorded.get(name)
        if not unit or not source or name not in values or source == unit or isinstance(values[name], bool):
            continue
        try:
            converted = convert_tunable_value(device, name, values[name], source, unit)
        except Exception:  # noqa: BLE001 -- the device's own conversion, of any type
            continue
        values[name], recorded[name] = converted, unit
    return {**record, "values": values, "units": recorded}


__all__ = ["convert_step", "convert_tunable_field", "convert_tunable_value", "in_units", "is_tunable", "read_tunable_in_unit", "refresh_tunable_fields", "reports_settings", "snapshot", "tune_in_unit"]
