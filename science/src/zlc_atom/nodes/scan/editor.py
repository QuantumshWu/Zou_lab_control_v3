"""What the scan plan editor shows, as data (the node's ``editor_facts``).

v2 drew the plan as a Qt table inside this package; v3's editor is the UI's
(apps/desktop/ui/src/views/node_editors/scan_plan.ts) and holds no scan rule:
which knobs there are and under what they hang, what the plan amounts to, and
what the pulse's API values say are all answered here, from the draft, by the
same functions the build binds with.  The editor writes back exactly two
fields, ``plan`` (its axes, as the JSON document) and ``api_values`` (one
``<field_id> = <number>`` a line, only what differs from the pulse).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace

from zlc_data.units import DEFAULT_UNITS, UnitError, format_quantity
from zlc_plugin.tunable import convert_tunable_value
from zlc_plugin.services import call as native

from .plan import (
    API_PARAM_FAMILY,
    DEVICE_PARAM_FAMILY,
    MANUAL_PARAM_FAMILY,
    PULSE_PARAM_FAMILY,
    ScanPort,
    ambiguous_api_value,
    api_overrides_from_authored,
    api_overrides_to_authored,
    api_scan_ports_for,
    device_port_parts,
    hardware_scan_ports_for,
    host_advanced_port,
    port_domains,
    port_group,
    not_whole_api_value,
    port_leaf,
    takes_whole_numbers,
    unscannable_api_ports,
)

#: The fields the editor writes; the Edit page's plain form leaves them out.
SCAN_EDITOR_FIELDS = ("plan", "api_values")
_FAMILIES = {"pulse": PULSE_PARAM_FAMILY, "api": API_PARAM_FAMILY, "device": DEVICE_PARAM_FAMILY,
             "manual": MANUAL_PARAM_FAMILY}


def _counted(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else many or one + 's'}"


def _spoken_list(words: Sequence[str]) -> str:
    """``words`` as a sentence lists them: "power", "power and angle"."""

    words = [str(word) for word in words]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _families(symbols) -> dict:
    """The family each spelling belongs to (v2 unit_choice_tree's trunks: W, dBm, Vpp)."""

    families = {}
    for symbol in symbols:
        try:
            families[symbol] = DEFAULT_UNITS.family_of(symbol).symbol
        except UnitError:
            families[symbol] = symbol
    return families


def _ladder(unit: str) -> list:
    """The spellings an axis on a port may be authored in that are exact
    decimal shifts of the port's unit (its prefix rungs: s, ms, µs, ns), each
    with its decade against that unit; empty when it has only its own.  A
    value converts as a shift of its decimal digits, never a binary round
    trip (UnitRegistry.convert_decimal)."""

    try:
        family, prefix = DEFAULT_UNITS.family_and_prefix(unit)
        rungs = [[symbol, rung.exponent - prefix.exponent] for symbol in DEFAULT_UNITS.display_choices(unit)
                 for rung_family, rung in (DEFAULT_UNITS.family_and_prefix(symbol),) if rung_family == family]
    except UnitError:
        return []
    return rungs if len(rungs) > 1 else []


def _rounded(value: float) -> float:
    """A converted number as a box can show it: twelve significant digits."""

    return float(f"{float(value):.12g}")


def _in_family(device: object, port: ScanPort, family: str) -> list[float]:
    """The port's limits, and its reading if it has one, in the unit ``family``, through the device's own law when
    it has one -- an RF amplitude into its channel's load -- else by the quantity's own.  A reading the device cannot
    say in it (0 Vpp in dBm) is left out; none where it cannot say the limits, or its policy refuses the unit."""

    limits = (port.lo, port.hi)
    for numbers in ((limits,) if port.current is None else ((*limits, port.current), limits)):
        try:
            converted = convert_tunable_value(device, device_port_parts(port.port)[1], numbers, port.unit, family)
        except Exception:  # noqa: BLE001 -- the device's refusal, of any type
            continue
        if all(map(math.isfinite, converted)):
            return list(converted)
    return []


def _spelled(ports: Sequence[ScanPort], tunables: Mapping[str, object] | None) -> dict[str, dict[str, list[float]]]:
    """Each device knob's limits and reading in its spellings past its unit's decimal shifts (dBm and mW, Vpp, Vrms):
    port -> spelling -> [low, high, reading], without the reading where there is none to say.

    A knob is converted once a unit family, and the family's rungs are shifted from it for all knobs together: the
    core is another process, and a hundred numbers cost the asking of one.  An axis's values are never converted: a
    unit picked keeps the digits the operator wrote, read in it.  A slot or an API parameter has none."""

    rungs: dict[str, list[tuple[str, str]]] = {}  # port -> its spellings, each with its family's own unit
    own: dict[str, dict[str, list[float]]] = {}  # that unit -> port -> its numbers in it
    for port in ports:
        if not port.port.startswith(DEVICE_PARAM_FAMILY):
            continue
        try:
            choices = DEFAULT_UNITS.display_choices(port.unit)
        except UnitError:
            continue
        shifts = {symbol for symbol, _decade in _ladder(port.unit)} | {port.unit}
        rungs[port.port] = [(symbol, DEFAULT_UNITS.family_of(symbol).symbol) for symbol in choices if symbol not in shifts]
        device = (tunables or {}).get(device_port_parts(port.port)[0])
        for family in dict.fromkeys(family for _symbol, family in rungs[port.port]):
            if numbers := _in_family(device, port, family):
                own.setdefault(family, {})[port.port] = numbers
    shifted: dict[str, dict[str, list[float]]] = {}  # spelling -> port -> its numbers in it
    for symbol, family in dict.fromkeys(rung for offered in rungs.values() for rung in offered if rung[1] in own):
        numbers = iter(DEFAULT_UNITS.convert([number for row in own[family].values() for number in row], family, symbol).tolist())
        shifted[symbol] = {port: [_rounded(next(numbers)) for _number in row] for port, row in own[family].items()}
    return {port: {symbol: shifted[symbol][port] for symbol, _family in offered if port in shifted.get(symbol, ())}
            for port, offered in rungs.items()}


def _port(port: ScanPort, spelled: Mapping[str, list[float]]) -> dict:
    """One knob with the branch it hangs under (a device's under the device),
    its name within it and the spellings its axis may be authored in: each
    with its decade against the port's unit, or None and the port's limits
    and reading in it (``spelled``) where no decimal shift reaches it."""

    ladder = _ladder(port.unit) or ([[port.unit, 0]] if spelled else [])
    units = [*ladder, *([symbol, None] for symbol in spelled)]
    return {**asdict(port), "group": port.group or port_group(port.port), "leaf": port_leaf(port.port),
            "units": units, "families": _families(symbol for symbol, _decade in units),
            "limits": {symbol: sorted(numbers[:2]) for symbol, numbers in spelled.items()},
            "currents": {symbol: numbers[2] for symbol, numbers in spelled.items() if len(numbers) > 2}}


def _summary(plan: object, preview: Mapping | None = None) -> tuple[str, str]:
    """What the plan is, or why it cannot be read (v2 ``_refresh_summary``)."""

    try:
        preview = preview if preview is not None else native("scan.compile", document=plan, mode="preview")
        rows = preview["rows"]
        if rows and preview.get("problem"):
            return "", str(preview["problem"])
        parsed = preview.get("axes") if rows else None
    except (TypeError, ValueError) as error:
        return "", str(error)
    if parsed is None:
        return ("No axes yet. Each row is one axis, outermost first; every point plays the pulse and "
                "captures one measurement."), ""
    manual = [axis for axis in parsed if axis["port"].startswith(MANUAL_PARAM_FAMILY)]
    device = [axis for axis in parsed if axis["port"].startswith(DEVICE_PARAM_FAMILY)]
    # The run stops once per setting of the hand's axes, not once per point.
    stops = 1
    for axis in manual:
        stops *= len(axis["values"])
    by_hand = "" if not manual else (
        f" The run stops {'once' if stops == 1 else _counted(stops, 'time')} for you to set "
        f"{_spoken_list([axis['port'][len(MANUAL_PARAM_FAMILY):] for axis in manual])} by hand.")
    calls = 1
    for axis in device:
        calls *= len(axis["values"])
    by_device = "" if not device else (
        f" {_counted(calls, 'device setting')} {'is' if calls == 1 else 'are'} applied and read back between fires.")
    shape = " × ".join(str(count) for count in preview["shape"])
    return (f"{_counted(len(preview['shape']), 'axis', 'axes')}, {shape} = {_counted(preview['point_count'], 'point')}, "
            "outermost first; each point resolves the template, plays it, and captures one measurement."
            f"{by_hand}{by_device}"), ""


def _api_values(fields: Sequence[Mapping], text: object) -> tuple[dict[str, float], dict[str, float], bool]:
    """The ``api_values`` text as written, the same with each label one of the
    pulse's fields answers to written as that field's id, and whether it reads."""

    authored = {str(field["field_id"]) for field in fields}
    named: dict[str, list[str]] = {}
    for field in fields:
        named.setdefault(str(field["label"]), []).append(str(field["field_id"]))
    try:
        written = api_overrides_from_authored(text)
    except ValueError:
        return {}, {}, False  # the draft's issue says why; nothing to show yet
    # A label one field answers to is that field.
    return written, {named[name][0] if name not in authored and len(named.get(name, ())) == 1 else name: value
                     for name, value in written.items()}, True


def _api(pulse: Mapping[str, object], rows: Sequence[Mapping], text: object) -> dict:
    """The pulse's API values this run sets (v2 ``_reconcile_values``): one
    row per field the board does not sweep -- locked, with the reason, while
    an ``api:`` axis walks it -- each with the spellings its unit can be
    read in, and every value the draft keeps that no row shows, as a line of
    its own (a name this pulse does not declare, one a board axis sweeps, or
    a label two of its fields answer to).

    ``tidy`` is the text re-read against THIS pulse (v2 ``_rescope_values``)
    when that changes it, else None: a value equal to the pulse's own is no
    override and is dropped, a label is written as the field id it names, and
    everything else is kept.  Text that does not read decides nothing."""

    rows = tuple(item for row in rows for item in (row, *(row.get("links", ()) if row.get("link_enabled") else ())))
    fields = list(pulse.get("api_fields") or ())
    scanned = {row["port"][len(PULSE_PARAM_FAMILY):] for row in rows if row["port"].startswith(PULSE_PARAM_FAMILY)}
    walked = {row["port"][len(API_PARAM_FAMILY):] for row in rows if row["port"].startswith(API_PARAM_FAMILY)}
    authored = {str(field["field_id"]): (float(field["value"]), str(field["unit"])) for field in fields}
    labels = {str(field["field_id"]): str(field["label"]) for field in fields}
    named: dict[str, list[str]] = {}
    for field_id, label in labels.items():
        named.setdefault(label, []).append(field_id)
    written, overrides, readable = _api_values(fields, text)
    shown = []
    for field in fields:
        name = str(field["field_id"])
        if name in scanned:
            continue
        code = bool(field.get("is_dac"))
        # A field that takes whole numbers by kind (a count, a DAC code) is a whole-number box.
        whole = takes_whole_numbers(field)
        number_of = int if whole else float
        low, high = field["limit_lo"], field["limit_hi"]
        number = overrides.get(name, authored[name][0])
        # A value the draft holds that its field cannot take is shown as it is, with why:
        # never as a whole number it is not, which an edit of another box would write back.
        # While the plan sweeps the field the value is kept and plays nowhere: nothing is wrong.
        refused = whole and name not in walked and not float(number).is_integer()
        shown.append({
            "name": name, "label": labels[name], "kind": "integer" if whole else "number",
            "unit": "" if code else authored[name][1], "units": [] if code else _ladder(authored[name][1]),
            "families": {} if code else _families(symbol for symbol, _decade in _ladder(authored[name][1])),
            "description": labels[name],
            "minimum": number_of(low),
            "maximum": number_of(high),
            "authored": number_of(authored[name][0]),
            "value": number_of(number) if float(number).is_integer() else float(number),
            "problem": not_whole_api_value(name, number, name) if refused else "",
            "unavailable_reason": (
                "swept by the scan plan; the value shown is kept for when its axis is taken out of the plan"
                if name in walked and name in overrides
                else "swept by the scan plan; take its axis out of the plan to set a value for the run"
                if name in walked else ""),
        })
    keys = {row["name"] for row in shown}
    parked = []
    for name, value in overrides.items():
        if name in keys:
            continue
        if name not in authored and len(named.get(name, ())) > 1:
            parked.append({"name": name, "text": ambiguous_api_value(name, named[name]), "problem": True})
            continue
        number = format_quantity(value, "1")
        if name not in authored:
            text_line = f"not in this pulse: {name} = {number} (kept, not applied)"
        else:
            unit = authored[name][1]
            quantity = number if unit in ("value", "count") else f"{number} {unit}"
            text_line = (f"swept by the scan plan: {labels.get(name, name)} = {quantity} "
                         "(kept for when its axis is taken out of the plan)")
        parked.append({"name": name, "text": text_line, "problem": False})
    parts = []
    free = [row["name"] for row in shown if row["name"] not in walked]
    if free:
        set_here = sum(1 for name in free if name in overrides and overrides[name] != authored[name][0])
        parts.append(f"{set_here} of {len(free)} set for this run"
                     + ("; the rest run what the pulse carries." if set_here < len(free) else "."))
    swept = (scanned | walked) & set(authored)
    if swept:
        parts.append(f"Swept by the plan: {', '.join(sorted(labels.get(name, name) for name in swept))}.")
    kept = {name: value for name, value in overrides.items() if name not in authored or value != authored[name][0]}
    return {"fields": shown, "overrides": [[name, value] for name, value in overrides.items()],
            "parked": parked, "note": " ".join(parts),
            "tidy": api_overrides_to_authored(kept) if readable and kept != written else None}


def scan_editor_facts(values: Mapping[str, object], pulse: Mapping[str, object] | None,
                      device_ports: Sequence[ScanPort], tunables: Mapping[str, object] | None = None,
                      unread: Mapping[str, str] | None = None) -> dict:
    """The scan plan editor's model for one draft: the knobs (the pulse's
    slots and API parameters, then the devices' scannable fields), the API
    parameters the pulse withholds and why, what the plan amounts to, and the
    API values section (None until a pulse is chosen).  ``tunables`` are the lent
    devices: a knob's limits in its other spellings are converted through them.
    ``unread``: why a lent device offered nothing, by device key."""

    ports = [*hardware_scan_ports_for(pulse), *api_scan_ports_for(pulse)] if pulse is not None else []
    if pulse is not None:
        # An API parameter stands at the value this run gives it: its own, else the pulse's.
        _written, overrides, _readable = _api_values(pulse.get("api_fields") or (), values.get("api_values"))
        ports = [replace(port, current=float(overrides[port.port[len(API_PARAM_FAMILY):]]))
                 if port.port.startswith(API_PARAM_FAMILY) and port.port[len(API_PARAM_FAMILY):] in overrides else port
                 for port in ports]
    ports.extend(device_ports)
    document = values.get("plan")
    try:
        # What plays: every axis on its knob's domain, as a Start would play it.
        preview = native("scan.compile", document=document if str(document or "").strip() else {"axes": []}, mode="preview",
                         ports=port_domains(ports))
        summary, problem = _summary(document, preview)
    except (TypeError, ValueError) as error:
        preview = {"rows": [], "axis_facts": []}
        summary, problem = "", str(error)
    # An axis on a knob nobody offers now (a slot renamed, a binding taken off,
    # a device closed) keeps saying what was authored, under its owner.
    offered = {port.port for port in ports}
    spelled = _spelled(ports, tunables)
    unoffered = {}
    for row in (item for axis in preview["rows"] for item in (axis, *axis.get("links", ()))):
        name = row["port"]
        if name in offered or name.startswith(MANUAL_PARAM_FAMILY):
            continue
        try:
            unoffered[name] = {"group": port_group(name), "leaf": port_leaf(name)}
        except ValueError:
            unoffered[name] = {"group": "unavailable", "leaf": name}
    return {
        "editor": "scan_plan",
        "manages": list(SCAN_EDITOR_FIELDS),
        "families": dict(_FAMILIES),
        # The families the HOST walks between fires: their rows stand outside the board's.
        "host_advanced": [prefix for prefix in _FAMILIES.values() if host_advanced_port(prefix + "x")],
        "ports": [_port(port, spelled.get(port.port, {})) for port in ports],
        "withheld": {} if pulse is None else unscannable_api_ports(pulse),
        "unoffered": unoffered,
        "unread": "; ".join(f"{getattr((tunables or {}).get(key), 'role', '') or key} could not be read: {reason}"
                            for key, reason in sorted((unread or {}).items())),
        "summary": summary,
        "problem": problem,
        "rows": preview["rows"],
        "axis_facts": preview.get("axis_facts", []),
        "plan_source": str(document or ""),
        "api": None if pulse is None else _api(pulse, preview["rows"], values.get("api_values")),
    }


__all__ = ["SCAN_EDITOR_FIELDS", "scan_editor_facts"]
