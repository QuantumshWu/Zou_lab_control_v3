"""What the host asks a device about its link to the instrument (PLUGIN_PROTOCOL §7).

An instrument's session can end under an open device: a cable is out for a second, a USB hub resets,
the instrument is switched off and on.  The adapter then holds a handle nothing answers on, and only
a new opening helps.  Noticing that, telling the core, and opening again when the operator asks for it
(Reconnect) is the host's work, once for every device type (``host.Instance``).  An adapter says only
what nobody else can, each of these optional:

``connected() -> bool``
    Whether the instrument answers on this session, by the simplest question it has.  Asked only
    after a call failed, never of a device at rest; an error is a no, and it changes nothing on the
    instrument.  An adapter without it is never disconnected, its failed calls stand for themselves: a
    virtual device, one whose own client mends its link, a card in the computer.

``known_settings() -> Mapping[str, Any]``
    What the device is set to as it last said or was told, by tunable field name where it has one:
    from memory, nothing is asked.  It is compared across a reconnect -- an instrument that lost its
    power comes back with other settings, one whose cable was out does not.

``session_settings``
    The names of those a new session starts as the row says, whatever the instrument was set to: the
    ones this program holds and the instrument does not (a bench's safety window, a poll rate), and
    the ones opening writes (a camera's exposure).  The host puts them back as they stood, with
    ``restore(name, value)`` where the adapter has it and with ``tune`` where they are knobs.

A Stop reaches a device beside the call it is in, and is the last word: ``not_after_stop`` is how a call
that switches something on, or sets it moving, knows that one came.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from .wire import PluginError, Refused

#: What tells one instrument from another of its kind (``device_info``), where both state it: a motion
#: controller has the stage it drives.
_IDENTIFYING = ("vendor", "model", "serial", "stage")
#: ``answering``'s, of each thread.
_ANSWERED = threading.local()


@contextmanager
def answering(call: str, overtaken: Callable[[], bool]) -> Iterator[None]:
    """This thread answers ``call`` of a device (the host's); ``overtaken`` says whether a Stop was
    asked of the device after it."""

    _ANSWERED.call = (call, overtaken)
    try:
        yield
    finally:
        _ANSWERED.call = None


def not_after_stop() -> None:
    """Refuse to go on with the call this thread answers once a Stop was asked of its device after it.

    The host asks this as a call that sets something begins.  A driver asks it again where the call
    comes to switch an output on or to start a motion, holding what its Stop holds to end them
    (a lock): of the two, whichever comes second finds the other done.
    """

    call, overtaken = getattr(_ANSWERED, "call", None) or ("", None)
    if overtaken is not None and overtaken():
        raise PluginError("cancelled", f"{call} still waited when Stop was asked, and was not done")


def answers(adapter: object) -> bool | None:
    """Whether ``adapter``'s instrument still answers; None when the adapter cannot say."""

    ask = getattr(adapter, "connected", None)
    if not callable(ask):
        return None
    try:
        return bool(ask())
    except Exception:  # noqa: BLE001 -- a question that fails is an instrument that does not answer
        return False


def refusal(error: BaseException) -> bool:
    """Whether ``error`` is a word of this program (a value refused, a call a contract does not have)
    rather than something the instrument or its link did: the link is not asked about then."""

    return isinstance(error, (PluginError, Refused)) or type(error).__name__ == "TuneRefused"


def settings(adapter: object) -> dict[str, Any]:
    """What ``adapter`` knows its device to be set to ({} when it does not say)."""

    known = getattr(adapter, "known_settings", None)
    if not callable(known):
        return {}
    try:
        return dict(known())
    except Exception:  # noqa: BLE001 -- nothing known is said as nothing known
        return {}


def _same(before: Any, after: Any) -> bool:
    numbers = [value for value in (before, after) if isinstance(value, (int, float)) and not isinstance(value, bool)]
    if len(numbers) == 2:
        return math.isclose(*numbers, rel_tol=1e-9, abs_tol=0.0)
    if isinstance(before, (tuple, list)) and isinstance(after, (tuple, list)):
        return len(before) == len(after) and all(map(_same, before, after))
    return bool(before == after)


def _of_the_session(adapter: Any) -> tuple[str, ...]:
    return tuple(map(str, getattr(adapter, "session_settings", ())))


def put_back(adapter: Any, before: Mapping[str, Any]) -> None:
    """The settings a new session starts as the row says (``session_settings``), as they stood: None is
    one of them too, a window left open.  One the device will not take now (a window its present output
    lies outside of) is one of its differences."""

    names = [name for name in _of_the_session(adapter) if name in before]
    restore = getattr(adapter, "restore", None) or getattr(adapter, "tune", None)
    # Twice: a window's edges can only move one at a time, and either may have to move first.
    for _ in range(2):
        for name in names:
            if not _same(before[name], settings(adapter).get(name)):
                try:
                    restore(name, before[name])
                except Exception:  # noqa: BLE001 -- said with the other differences
                    pass


def differences(adapter: Any, before: Mapping[str, Any]) -> list[str]:
    """How the device's settings now differ from ``before``, each as ``CH1 · Frequency 80000000 Hz ->
    1000 Hz``.  A setting the new session has not read yet is read."""

    known = {name: value for name, value in before.items() if value is not None or name in _of_the_session(adapter)}
    after = settings(adapter)
    fields = ()
    if any(not _same(value, after.get(name)) for name, value in known.items()) and callable(getattr(adapter, "tunable_fields", None)):
        fields = adapter.tunable_fields()
        after = settings(adapter)
    shown = {field.metadata.name: field.metadata for field in fields}
    return [_difference(name, shown.get(name), value, after.get(name))
            for name, value in known.items() if not _same(value, after.get(name))]


def _difference(name: str, field: Any, before: Any, after: Any) -> str:
    def said(value: Any) -> str:
        if isinstance(value, bool):
            return "on" if value else "off"
        if value is None:
            return "unread"
        number = f"{value:.10g}" if isinstance(value, float) else str(value)
        unit = getattr(field, "unit", None)
        return number if unit in (None, "", "1") else f"{number} {unit}"

    return f"{getattr(field, 'label', None) or name} {said(before)} -> {said(after)}"


def another(before: Mapping[str, str] | None, after: Mapping[str, str] | None) -> str:
    """How ``after`` (a device's ``device_info``) names another instrument than ``before``, or ""."""

    before, after = before or {}, after or {}
    return ", ".join(f"{fact} {after[fact]}, not {before[fact]}" for fact in _IDENTIFYING
                     if before.get(fact) and after.get(fact) and before[fact] != after[fact])


__all__ = ["another", "answering", "answers", "differences", "not_after_stop", "put_back", "refusal", "settings"]
