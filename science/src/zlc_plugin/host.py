"""The plugin host process: ``python -m zlc_plugin host``, every device and node
instance in one process (PLUGIN_PROTOCOL.md §1, §3-§5).

The main thread reads frames. ``ping``, ``cancel``, ``release``, ``abandon`` and
``run.stop`` are answered there; every other request for an instance runs on
that instance's lane thread, in arrival order. A node run executes on its own
thread so its lane stays free for queries and its device calls' replies. The
catalogue (``describe``), hardware scans (``discover``) and a row's ``resolve``
run on threads of their own.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import ctypes
from dataclasses import dataclass
import itertools
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from . import capabilities, link, tunable
from .blocks import Arena, Attachments
from .declare import ADMIT, NODE_INSTANCE, QUERY_OPTIONAL, QUERY_PARAMETERS, DeviceType, NodeKind, NodeType, Opened, field_json
from .describe import describe, find
from .faults import watching_serial_faults
from .wire import (PROTOCOL, Channel, Decoder, Encoder, PluginError, error_payload, plain, raise_remote, words)


#: Where the bench's device code narrates (v2 _ServerLogBuffer.SOURCES).
_LOG_SOURCES = ("zlc_pulse.remote", "zlc_atom.devices")
_LANE_REQUESTS = 64
#: The kinds a query's reply carries only of this host's own: it was not answered (refused at a full
#: lane or while its instance releases, expired, its channel lost or closing), and the core asks it
#: again. A query handler's own error of one of them is its answer: it goes out as ``failed``
#: (PLUGIN_PROTOCOL §7).
_UNANSWERED = frozenset({"refused", "timeout", "lost", "cancelled"})
_CONCURRENT_CALLS = 8
#: What is only shown of a node: neither its draft's check nor its Start waits for it.
_SHOWN = frozenset(("editor_facts", "estimate_run"))
_EMERGENCY_CALLS = 2


def _discard_frame(process, message):
    """Release only frame lends that no decoded array has taken ownership of."""
    for name in message.pop("blocks", ()):
        process._releases.put(("blocks", str(name)))


def _decode_frame(process, message, key="p"):
    if not hasattr(process, "attachments"):
        try:
            return process.decode(message.get(key) or {})
        finally:
            _discard_frame(process, message)
    unread = Counter(str(name) for name in message.get("blocks", ()))
    def acquired(name):
        # Attachments installed the ndarray finalizer before this callback.
        if unread[name]:
            unread[name] -= 1
    try:
        return Decoder(lambda reference: process.attachments.attach(reference, acquired=acquired))(
            (message.get(key) or {}) if key == "p" else message.get(key))
    finally:
        message["blocks"] = list(unread.elements())
        _discard_frame(process, message)


class _DeviceLog(logging.Handler):
    """v2's device log: every INFO line of device code, as ``[HH:MM:SS] message``, sent
    to the core for each open device it is about: of a logger under the device type's
    ``log_channels``, or of that ``device``, the identity its record carries, which the line
    then ends in.  One that is being opened has not said yet what that is: a line of a
    device, from the thread that opens it, is about it."""

    def __init__(self, process: "Process") -> None:
        super().__init__(level=logging.INFO)
        self.process = process
        self.loggers: set[str] = set()

    def listen(self, names: tuple[str, ...]) -> None:
        for name in names:
            # A logger under one already heard reaches it by propagation.
            if any(name == heard or name.startswith(heard + ".") for heard in self.loggers):
                continue
            self.loggers.add(name)
            logger = logging.getLogger(name)
            logger.addHandler(self)
            if logger.getEffectiveLevel() > logging.INFO:
                logger.setLevel(logging.INFO)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            device = getattr(record, "device", None)
            line = f"[{time.strftime('%H:%M:%S', time.localtime(record.created))}] {record.getMessage()}"
            if device:
                line += f" device={device}"
            for name, instance in list(self.process.instances.items()):
                declared = instance.declared
                if not isinstance(declared, DeviceType):
                    continue
                named = device and (device == instance.identity or getattr(_OPENING, "instance", None) is instance)
                if named or record.name.startswith(declared.log_channels):
                    self.process.event("device.log", {"instance": name, "line": line})
        except Exception:  # noqa: BLE001 -- a log line never breaks the code that wrote it
            self.handleError(record)


class _Pending:
    __slots__ = ("event", "message")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.message: dict[str, Any] | None = None


class Process:
    """The channel, the block arena and every instance this process hosts."""

    def __init__(self, channel: Channel) -> None:
        self.channel = channel
        self.session = "unset"
        self.arena: Arena | None = None
        self._releases: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self.attachments = Attachments(lambda name: self._releases.put(("blocks", name)))
        self.instances: dict[str, Instance] = {}
        self.shared: dict[str, Any] = {}
        self._pending: dict[int, _Pending] = {}
        self._pending_lock = threading.Lock()
        self._closed = False
        self._ids = itertools.count(1)
        self.device_log = _DeviceLog(self)
        threading.Thread(target=self._send_releases, name="zlc-plugin-release", daemon=True).start()

    # ---------------------------------------------------------------- values

    def encode(self, value: Any, *, plain: bool = False) -> tuple[Any, list[str]]:
        if self.arena is None:
            encoder = Encoder(None, plain=plain)
        else:
            arena, holder = self.arena, self.attachments
            encoder = Encoder(lambda array: arena.lend(array, holder), plain=plain)
        return encoder(value), encoder.blocks

    def decode(self, value: Any) -> Any:
        return Decoder(self.attachments.attach)(value)

    # --------------------------------------------------------------- sending

    def send(self, message: dict[str, Any]) -> None:
        # A frame half written would end the channel: a stopped run is never interrupted inside one.
        with _guarded():
            self.channel.send(message)

    def reply(self, identity: int, result: Any = None, *, error: BaseException | None = None,
              kind: str | None = None, plain: bool = False) -> None:
        with _guarded():
            if error is not None:
                self.send({"t": "res", "id": identity, "error": error_payload(error, kind=kind)})
                return
            value, blocks = self.encode(result, plain=plain)
            self.send({"t": "res", "id": identity, "ok": value, "blocks": blocks})

    def event(self, op: str, params: dict[str, Any], *, plain: bool = False) -> None:
        with _guarded():
            value, blocks = self.encode(params, plain=plain)
            self.send({"t": "evt", "op": op, "p": value, "blocks": blocks})

    def request(self, op: str, params: dict[str, Any], *, deadline_ms: int | None = None) -> Any:
        """Ask the core and wait for its answer; remote errors are raised here.

        On a run thread the whole round trip is one guarded call (``_Stopper``): a stopped
        run is interrupted before it asks or after its answer, never while a device or the
        core acts on its request -- that call ends by its own deadline or the core's Stop."""

        with _guarded():
            identity = next(self._ids)
            pending = _Pending()
            with self._pending_lock:
                if self._closed:
                    raise PluginError("cancelled", "the plugin channel is closing")
                self._pending[identity] = pending
            value, blocks = self.encode(params)
            message: dict[str, Any] = {"t": "req", "id": identity, "op": op, "p": value, "blocks": blocks}
            if deadline_ms is not None:
                message["deadline_ms"] = int(deadline_ms)
            self.send(message)
            pending.event.wait()
            answer = pending.message
            assert answer is not None
            if "error" in answer:
                _discard_frame(self, answer)
                raise_remote(answer["error"])
            return _decode_frame(self, answer, "ok")

    def release_lease(self, lease: int) -> None:
        """Called by a read's finalizer: only enqueues."""

        self._releases.put(("leases", lease))

    def _send_releases(self) -> None:
        while True:
            items = [self._releases.get()]
            time.sleep(0.002)  # let one GC pass's releases share a frame
            while True:
                try:
                    items.append(self._releases.get_nowait())
                except queue.Empty:
                    break
            released: dict[str, list[Any]] = {"blocks": [], "leases": [], "retired": []}
            for kind, value in items:
                released[kind].append(value)
            try:
                self.send({"t": "evt", "op": "release", "p": released})
            except (OSError, ValueError):
                return

    # --------------------------------------------------------------- serving

    def serve(self) -> int:
        try:
            return self._serve()
        finally:
            # Runs may be waiting for a core reply that can no longer arrive.
            # Wake them before joining lanes, so their finally blocks can run.
            with self._pending_lock:
                self._closed = True
                pending, self._pending = self._pending, {}
            for waiter in pending.values():
                waiter.message = {"error": error_payload(PluginError("cancelled", "the plugin channel closed"))}
                waiter.event.set()
            instances = list(self.instances.values())
            for instance in instances:
                instance.shutdown(wait=False)
            for instance in instances:
                instance.shutdown()

    def _serve(self) -> int:
        while True:
            try:
                message = self.channel.receive()
            except EOFError:
                message = None
            if message is None:
                break
            kind = message.get("t")
            if kind == "res":
                with self._pending_lock:
                    pending = self._pending.pop(int(message["id"]), None)
                if pending is not None:
                    pending.message = message
                    pending.event.set()
                else:
                    _discard_frame(self, message)
            elif kind == "evt":
                self._event(message)
            elif kind == "req":
                if self._request(message) == "exit":
                    break
        return 0

    def _event(self, message: dict[str, Any]) -> None:
        op = message.get("op")
        params = message.get("p") or {}
        if op == "release" and self.arena is not None:
            for name in params.get("blocks", ()):
                self.arena.released(str(name))
        elif op == "run.stop":
            instance = self.instances.get(str(params.get("instance")))
            if instance is not None:
                instance.stop_run(str(params.get("run")))
        elif op == "run.watched":
            # A change of a read a run watches (ctx.watch), told by the core as it happens.
            instance = self.instances.get(str(params.get("instance")))
            run = None if instance is None else instance.runs.get(str(params.get("run")))
            watched = None if run is None else run.watches.get(str(params.get("watch")))
            if watched is not None:
                watched.tell(params.get("told") or {})
        elif op == "abandon":
            # The core gave up on an instance whose call overran its deadline (§7): its
            # lane closes its device once that call returns and tells the core ``released``;
            # the core ends the process if that does not come in time.
            instance = self.instances.get(str(params.get("instance")))
            if instance is not None:
                instance.abandon()

    def _discover(self, identity: int, params: dict[str, Any]) -> None:
        try:
            declared = find(str(params["type_id"]), str(params["module"]))
            if not isinstance(declared, DeviceType) or declared.discover is None:
                raise PluginError("unknown_op", f"{params['type_id']} has no hardware scan")
            # The bound resources, to a scan that takes them (one written before they existed scans as it did).
            excluded = frozenset(str(item) for item in params.get("excluded") or ())
            found, notes = declared.discover(excluded=excluded) if capabilities.takes(declared.discover, "excluded") else declared.discover()
            self.reply(identity, {"found": [dict(entry) for entry in found], "notes": [str(note) for note in notes]}, plain=True)
        except BaseException as error:  # noqa: BLE001 -- the scan's own refusal, reported per family
            self.reply(identity, error=error)

    def _resolve(self, identity: int, params: dict[str, Any]) -> None:
        try:
            declared = find(str(params["type_id"]), str(params["module"]))
            if not isinstance(declared, DeviceType) or declared.resolve is None:
                raise PluginError("unknown_op", f"{params['type_id']} finds nothing before it opens")
            # The ports its search could not open ride on its answer or its error (`serial_faults`).
            with watching_serial_faults() as met:
                try:
                    answer = declared.resolve(declared.project(params.get("parameters")), frozenset(str(item) for item in params.get("excluded") or ()))
                except BaseException as error:
                    _carry_serial_faults(error, met)
                    raise
            found: dict[str, Any] = {"found": {str(name): value for name, value in dict(answer.get("found") or {}).items()}, "note": str(answer.get("note") or "")}
            if met:
                found["serial_faults"] = met
            self.reply(identity, found, plain=True)
        except BaseException as error:  # noqa: BLE001 -- the row's own failure, said where it is
            self.reply(identity, error=error)

    def _describe(self, identity: int, params: dict[str, Any]) -> None:
        try:
            self.reply(identity, describe([str(package) for package in params.get("packages") or ()]), plain=True)
        except BaseException as error:  # noqa: BLE001 -- the catalogue's own failure, said to the core
            self.reply(identity, error=error)

    def _request(self, message: dict[str, Any]) -> str | None:
        identity = int(message["id"])
        op = str(message.get("op"))
        if "deadline_ms" in message:
            budget = message["deadline_ms"]
            if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0 <= budget < float("inf"):
                _discard_frame(self, message)
                self.reply(identity, error=PluginError("invalid", "deadline_ms must be finite and nonnegative"))
                return None
            received = time.monotonic()
            remaining = budget / 1000.0
            absolute = message.get("deadline_monotonic_ns")
            if absolute is not None and os.name == "nt" and "QueryPerformanceCounter" in time.get_clock_info("monotonic").implementation:
                if isinstance(absolute, bool) or not isinstance(absolute, int) or absolute < 0:
                    _discard_frame(self, message)
                    self.reply(identity, error=PluginError("invalid", "deadline_monotonic_ns must be nonnegative integer nanoseconds"))
                    return None
                remaining = min(remaining, (absolute - time.monotonic_ns()) / 1_000_000_000)
            elif "deadline_unix_ns" in message:
                absolute = message["deadline_unix_ns"]
                if isinstance(absolute, bool) or not isinstance(absolute, int) or absolute < 0:
                    _discard_frame(self, message)
                    self.reply(identity, error=PluginError("invalid", "deadline_unix_ns must be nonnegative integer nanoseconds"))
                    return None
                remaining = min(remaining, (absolute - time.time_ns()) / 1_000_000_000)
            message["_expires_at"] = received + remaining
        params = message.get("p") or {}
        if op == "hello":
            _discard_frame(self, message)
            major = int(params["protocol"][0])
            if major != PROTOCOL[0]:
                self.reply(identity, error=PluginError("invalid", f"protocol {major} is not {PROTOCOL[0]}"))
                return "exit"
            self.session = str(params["session"])
            self.arena = Arena(self.session, retired=lambda names: [self._releases.put(("retired", name)) for name in names])
            self.reply(identity, {"protocol": list(PROTOCOL), "pid": os.getpid(),
                                  "python": sys.version.split()[0], "sdk": "zlc_plugin 1"})
            return None
        if op == "ping":
            _discard_frame(self, message)
            self.reply(identity, {})
            return None
        if op == "exit":
            _discard_frame(self, message)
            self.reply(identity, {})
            return "exit"
        if op in ("discover", "resolve", "describe"):
            # A hardware scan of one type or a row's resolve, no instance opened (v2 Scan
            # hardware), or the catalogue: on a thread of its own, so a vendor call that hangs
            # or a slow import holds up neither this process's instances nor its channel; the
            # core stops waiting at its deadline and a late answer is dropped.  Every call gets its thread:
            # the core already asks types that share a resource kind one after another and a type only
            # once at a time, so these calls are at most one per type, and a cap here only refused types
            # a scan had asked (four of them at once, the rest unscanned -- 2026-12-08).
            target = {"discover": self._discover, "resolve": self._resolve, "describe": self._describe}[op]
            def auxiliary():
                try:
                    if time.monotonic() >= message.get("_expires_at", float("inf")):
                        self.reply(identity, error=PluginError("timeout", f"{op} expired before execution"))
                    else:
                        target(identity, _decode_frame(self, message))
                except BaseException as error:
                    self.reply(identity, error=error)
                finally:
                    _discard_frame(self, message)
            try:
                threading.Thread(target=auxiliary, name=f"zlc-{op}", daemon=True).start()
            except BaseException:
                _discard_frame(self, message)
                raise
            return None
        name = str(params.get("instance", ""))
        instance = self.instances.get(name)
        if instance is None:
            if op == "close":
                _discard_frame(self, message)
                self.reply(identity, {"state": "closed"})
                return None
            if op != "open":
                _discard_frame(self, message)
                self.reply(identity, error=PluginError("invalid", f"no open instance {name!r}"))
                return None
            instance = Instance(self, name)
            self.instances[name] = instance
        if instance.abandoned:
            _discard_frame(self, message)
            self.reply(identity, error=PluginError("refused", f"{name} is still releasing its previous operation; retry after cleanup completes"))
            return None
        if _emergency(op, params):
            instance.stopped = max(instance.stopped, identity)
        # A call the device answers beside its lane (a cancel while a playback
        # holds the lane, a stage's Stop while a move does, any device's safe
        # action): on a thread of its own.
        if instance.concurrent(op, params) and instance.dispatch_concurrent(message):
            return None
        if instance.lane.qsize() >= _LANE_REQUESTS:
            _discard_frame(self, message)
            self.reply(identity, error=PluginError("refused", f"{name} already has {_LANE_REQUESTS} queued calls"))
            return None
        if op == "snapshot":
            instance.answer_in_time(message)
        instance.lane.put_nowait(message)
        return None


# One process; plugin code reaches it through these module functions.
_PROCESS: Process | None = None


def process() -> Process:
    if _PROCESS is None:
        raise RuntimeError("zlc_plugin is not running inside a plugin host process")
    return _PROCESS


class _Description:
    """What one open device says of its knobs -- its tunable fields with their
    limits and units, a knob read in a unit, a quantity converted by its own
    law -- known once per change of the device and answered from then on.

    Only its own requests change a device (open, configure, a tune, a command,
    make_safe, any SPI call that is not a read): each begins and ends a new
    epoch, and what was known before is forgotten.  Within an epoch the
    instrument is read once, when the fields are first asked
    (``refresh_tunable_fields``); every later ask -- a scan editor's, a scan
    plan's, a run's -- is answered from that reading, so no consumer keeps a
    memo of its own.  An epoch that began with a tune, of a device that had been
    read, reads no more than the tune may have moved: the adapter keeps the rest
    (``tunable_fields``).  Device Control's open and Refresh (the ``fields`` op) each
    begin an epoch of its own.  Refresh is the operator asking the instrument again,
    however long it takes; for anyone else a slow instrument is not read again
    (``_UNASKED_SECONDS``): what it said before stands.
    An answer computed across a change is not kept.
    """

    def __init__(self) -> None:
        self._state = threading.Lock()
        #: One reader at a time: a second asker waits for the first's reading.
        self._reading = threading.RLock()
        self._epoch = 0
        self._known: dict[Any, Any] = {}
        #: The instrument was read, and nothing but tunes came after.
        self._read = False

    def changed(self, *, tuned: bool = False) -> None:
        with self._state:
            self._epoch += 1
            self._known.clear()
            self._read = self._read and tuned

    def changing(self, *, tuned: bool) -> "_Changing":
        return _Changing(self, tuned)

    def fields(self, adapter: Any, within: float | None) -> tuple[Any, ...]:
        """Every tunable field of ``adapter`` (one that has none answers none), each in its own unit, its instrument
        read again where that takes less than ``within`` seconds (None: however long it takes)."""

        def read() -> tuple[Any, ...]:
            if not tunable.is_tunable(adapter):
                return ()
            return tuple(adapter.tunable_fields()) if self._read else tunable.refresh_tunable_fields(adapter, within)
        return self.answer(_FIELDS, read)

    def answer(self, key: Any, read: Callable[[], Any]) -> Any:
        with self._reading:
            with self._state:
                if key in self._known:
                    return self._known[key]
                epoch = self._epoch
            value = read()
            with self._state:
                if epoch == self._epoch:
                    self._known[key] = value
                    self._read = self._read or key == _FIELDS
            return value


#: What ``_Description.fields`` is kept under.
_FIELDS = ("fields",)
#: How long reading a device's instrument again may take where the operator did not ask for it.
_UNASKED_SECONDS = 1.0


class _Changing:
    """A request that may change its device: what was known is forgotten when it
    begins (a concurrent read does not keep the state it saw) and when it ends.
    A tune the instrument failed leaves the adapter's memory of it in doubt."""

    def __init__(self, description: _Description, tuned: bool) -> None:
        self._description, self._tuned = description, tuned

    def __enter__(self) -> None:
        self._description.changed(tuned=self._tuned)

    def __exit__(self, _kind: object, error: BaseException | None, _trace: object) -> None:
        self._description.changed(tuned=self._tuned and (error is None or link.refusal(error)))


#: The ops that only read their device: they leave what it is known to say standing
#: (``fields``, the operator's Refresh, begins its own epoch).
_READING_OPS = frozenset(("values", "snapshot", "query", "fields"))


def _changes(op: str, params: dict[str, Any]) -> bool:
    """Whether a request may change its device's description: anything but a read."""

    if op == "spi":
        method = str(params.get("method"))
        return not (method.startswith("get:") or method in capabilities.READS)
    return op not in _READING_OPS


#: The ops that reach a device's instrument: one that fails may have found it gone (``Instance._answer``).
_INSTRUMENT_OPS = frozenset(("fields", "values", "snapshot", "tune", "spi", "command", "make_safe"))


def _emergency(op: str, params: dict[str, Any]) -> bool:
    """A Stop: Stop all's safe action or the device's own.  It is wanted however late it comes."""

    return op == "make_safe" or (op == "command" and params.get("name") == "stop") \
        or (op == "spi" and params.get("method") in ("stop", "make_safe"))


@dataclass(frozen=True)
class _Call:
    """What a request asks of its device's instrument."""

    name: str
    #: It sets one knob, and reads back what that moved.
    tunes: bool = False
    #: It sets something, a knob or what an operator's command does: a Stop asked after it cancels it
    #: where it still waits.
    sets: bool = False
    #: It is a Stop (``_emergency``).
    stop: bool = False


@dataclass(frozen=True)
class _Lost:
    """A device whose instrument stopped answering, until it is reconnected or closed."""

    #: What the call that found it failed with, or the last try to reconnect it.
    error: str
    #: What the device was set to as it last said (``link.settings``).
    before: dict[str, Any]


class _ForTheLane(Exception):
    """A Stop met a dead link beside the lane: the lane, which can open the device again, does it, and
    asks nothing more of the session it was found dead on."""

    def __init__(self, adapter: object, error: Exception, before: dict[str, Any]) -> None:
        super().__init__(str(error))
        self.adapter, self.error = adapter, error
        #: What the device was set to as the Stop came (``link.settings``).
        self.before = before


class Instance:
    """One device or node instance and its lane."""

    def __init__(self, owner: Process, name: str) -> None:
        self.process = owner
        self.name = name
        self.abandoned = False
        self.declared: DeviceType | NodeType | None = None
        self.adapter: object | None = None
        self.closer: Callable[[], None] | None = None
        self.admit_peers: Callable[[bool], None] | None = None
        self.values: dict[str, Any] = {}
        #: The simulation parameters it was opened with (``simulation_parameters``).
        self.simulation: dict[str, Any] = {}
        #: What the open device stated of itself (``device_info``): which instrument this is.
        self.facts: dict[str, str] | None = None
        #: Its instrument stopped answering, and it is not reconnected yet; the lane's alone to change.
        self.lost: _Lost | None = None
        #: The last Stop asked of it (``_emergency``), by its request's number.
        self.stopped = 0
        #: What the open device says of its knobs, known once per change (``_Description``).
        self.description = _Description()
        #: What the open device says it is: whose log lines are its own.
        self.identity: str | None = None
        #: The module its type was declared in (``open``'s ``module``): a stopped run names where in its own code it was.
        self.module = ""
        self.runs: dict[str, Run] = {}
        self.prepared: dict[str, tuple[object, dict[str, Any]]] = {}
        self.lane: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=_LANE_REQUESTS + 1)
        self._shutdown_requested = threading.Event()
        self._calls = threading.Condition()
        self._active_calls = 0
        self._active_control_calls = 0
        self._closing_device = False
        self._thread = threading.Thread(target=self._serve, name=f"zlc-lane-{name}", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            self._serve_lane()
        finally:
            # Frames left behind a Close/Shutdown were never decoded. Their
            # borrowed blocks still need explicit release, once per lend.
            while True:
                try:
                    pending = self.lane.get_nowait()
                except queue.Empty:
                    break
                if pending is not None:
                    _discard_frame(self.process, pending)
                    if not getattr(self.process, "_closed", False):
                        try:
                            self.process.reply(int(pending["id"]), error=PluginError("cancelled", "the device lane closed before execution"))
                        except (OSError, RuntimeError):
                            pass
            # A lane owns its device from construction through destruction.
            # Channel shutdown must not close concurrently with an unfinished
            # Open/SDK call, nor miss a handle that Open has not returned yet.
            runs = list(self.runs.values())
            for run in runs:
                run.stop(force=True)
            for run in runs:
                run.thread.join()
            try:
                self.close_device()
            except BaseException as error:
                print(f"{self.name}: close at lane exit failed: {error}", file=sys.stderr)
            else:
                self._detach()

    def _serve_lane(self) -> None:
        while True:
            message = self.lane.get()
            if self._shutdown_requested.is_set():
                if message is not None:
                    _discard_frame(self.process, message)
                return
            if message is not None:
                if self.abandoned:
                    _discard_frame(self.process, message)
                    self.process.reply(int(message["id"]), error=PluginError("cancelled", "the instance is releasing an overdue operation"))
                    continue
                if self._handle(message):
                    continue
            if self.abandoned:
                # An overrun owns its handle until it actually returns. If
                # cleanup fails, keep this lane available for a cleanup retry;
                # the core ends the process if it is not let go in time.
                try:
                    self.close_device()
                except BaseException as error:
                    print(f"{self.name}: cleanup after timeout failed: {error}", file=sys.stderr)
                    self.abandoned = False
                    continue
                self._detach()
                # The core waits for this (or ends the process): its name can be opened again.
                try:
                    self.process.event("released", {"instance": self.name}, plain=True)
                except (OSError, RuntimeError, ValueError):
                    pass
            return

    def abandon(self) -> None:
        self.abandoned = True
        for run in list(self.runs.values()):
            run.stop(force=True)
        try:
            self.lane.put_nowait(None)  # one reserved control slot; never block the reader
        except queue.Full:
            pass  # a previous control wake already fills the reserved slot

    def _handle(self, message: dict[str, Any]) -> bool:
        """Answer one request; False when the instance is gone.

        Its own frame owns the arguments and the result, so a lent array is
        released as soon as the answer is sent, not at the next request.
        """

        identity = int(message["id"])
        op = str(message.get("op"))
        if not self._mine(message):
            _discard_frame(self.process, message)
            return True
        answering = False
        try:
            params = _decode_frame(self.process, message)
            if time.monotonic() >= message.get("_expires_at", float("inf")) and not _emergency(op, params):
                if op == "run.deliver":
                    for read in (params.get("inputs") or {}).values():
                        self.process.release_lease(int(read["lease"]))
                self.process.reply(identity, error=PluginError("timeout", f"{op} expired in the device queue before execution"))
                return True
            if op == "run.deliver":
                # Answered by the run thread once taken, or refused once the run has ended.
                run = self.runs.get(str(params.get("run")))
                if run is None:
                    _refuse_delivery(self.process, identity, params)
                else:
                    run.deliver(identity, params)
                return True
            handler = _HANDLERS.get(op)
            if handler is None:
                self.process.reply(identity, error=PluginError("unknown_op", f"unknown operation {op!r}"))
                return True
            answering = True
            call = self._call(op, params)
            if _changes(op, params):
                with self.description.changing(tuned=call is not None and call.tunes):
                    result = self._answer(handler, params, call, message)
            else:
                result = self._answer(handler, params, call, message)
        except BaseException as error:  # noqa: BLE001 -- report the failure and keep cleanup ownership
            if isinstance(error, _ForTheLane):
                try:
                    self.lane.put_nowait({**message, "_dead": error})
                    return True
                except queue.Full:
                    error = error.error
            cause = error.cause if isinstance(error, _Invalid) else error
            keep = True
            if op == "open":
                try:
                    self.close_device()
                except BaseException as cleanup:
                    cause.add_note(f"cleanup after failed Init also failed: {cleanup}")
                else:
                    self._detach()
                    keep = False
            # A failed Close keeps its adapter, closer and lane. A subsequent
            # Close or Init can finish cleanup instead of opening it twice.
            kind = "invalid" if isinstance(error, _Invalid) else None
            if answering and op == "query" and kind is None and error_payload(cause)["kind"] in _UNANSWERED:
                kind = "failed"
            self.process.reply(identity, error=cause, kind=kind)
            return keep
        if op == "close":
            # An acknowledgement is a lifecycle barrier: its recipient may
            # immediately Open this name on the channel's other thread.
            self._detach()
        self.process.reply(identity, result, plain=bool((message.get("p") or {}).get("plain")))
        return op != "close"

    def answer_in_time(self, message: dict[str, Any]) -> None:
        """The settings a measurement begins with are wanted within ``within_ms``, and the lane may be in
        a call until long after: a device whose own ``snapshot`` takes ``within`` keeps what it last
        said, and answers from that at the last moment when the lane has not come to it."""

        params = message.get("p") or {}
        within = params.get("within_ms")
        if within is None or not capabilities.takes(getattr(self.adapter, "snapshot", None), "within"):
            return
        params["until"] = time.monotonic() + float(within) / 1e3

        def late() -> None:
            if not self._mine(message):
                return
            try:
                # In the device's own units: its conversions may wait for the call it is in.
                result = _snapshot(self, {"until": 0.0})
            except BaseException as error:  # noqa: BLE001 -- the request's answer
                self.process.reply(int(message["id"]), error=error)
            else:
                self.process.reply(int(message["id"]), result, plain=bool(params.get("plain")))
        message["_claim"] = threading.Lock()
        message["_timer"] = timer = threading.Timer(float(within) / 1e3, late)
        timer.daemon = True
        timer.start()

    @staticmethod
    def _mine(message: dict[str, Any]) -> bool:
        """Whether this caller is the one that answers ``message`` (``answer_in_time``)."""

        claim = message.get("_claim")
        if claim is None:
            return True
        message["_timer"].cancel()
        return claim.acquire(blocking=False)

    def _answer(self, handler: Callable[["Instance", dict[str, Any]], Any], params: dict[str, Any],
                call: _Call | None, message: dict[str, Any]) -> Any:
        """``handler``'s answer.  A failed call may have found the device's instrument gone
        (``zlc_plugin.link``), here for every device type alike: it fails saying so, and nothing more is
        asked of the device until the operator's Reconnect.  Only a Stop opens it again unasked, once:
        the output it is to switch off may still be on.
        """

        if call is None:
            return handler(self, params)
        with link.answering(call.name, lambda: int(message["id"]) < self.stopped):
            if call.sets:
                link.not_after_stop()
            adapter, before = self.adapter, link.settings(self.adapter)
            if threading.current_thread() is not self._thread:
                # Beside the lane, which owns the adapter's life.
                try:
                    return handler(self, params)
                except Exception as error:
                    if call.stop and not link.refusal(error) and link.answers(adapter) is False:
                        raise _ForTheLane(adapter, error, before) from error
                    raise
            dead = message.get("_dead")
            if self.lost is None:
                if dead is None or dead.adapter is not adapter:
                    try:
                        return handler(self, params)
                    except _Invalid:
                        raise
                    except Exception as error:
                        if link.refusal(error) or link.answers(adapter) is not False:
                            raise
                        dead = _ForTheLane(adapter, error, before)
                self._lose(call.name, dead.error, dead.before)
                if not call.stop:
                    raise PluginError("failed", self._away()) from dead.error
            elif not call.stop:
                raise PluginError("failed", self._away())
            try:
                self.reconnect()
            except Exception as error:
                raise PluginError("failed", self._away()) from error
            return handler(self, params)

    def _call(self, op: str, params: dict[str, Any]) -> _Call | None:
        """What a request asks of this device's instrument; None when it asks it nothing."""

        if op not in _INSTRUMENT_OPS or not isinstance(self.declared, DeviceType):
            return None
        stop = _emergency(op, params)
        if op == "tune":
            return _Call(f"tune {params.get('field')}", tunes=True, sets=True)
        if op == "spi":
            method = str(params.get("method"))
            if method in ("tune", "tune_in_unit"):
                given = tuple(params.get("args") or ()) or (dict(params.get("kwargs") or {}).get("name"),)
                return _Call(f"tune {given[0]}", tunes=True, sets=True)
            return _Call(method.removeprefix("get:"), stop=stop)
        if op == "command":
            name = str(params.get("name"))
            command = next((item for item in self.declared.commands if item.name == name), None)
            return _Call(name, sets=not stop and not (command is not None and command.read_only), stop=stop)
        return _Call(op, stop=stop)

    def build(self) -> list[dict[str, Any]]:
        """Construct the device from its row's values; the serial ports that would not open on the way."""

        declared = self.device_type()
        # This open's simulation parameters (``simulation_parameters``), whatever else
        # the process opens beside it.
        _OPENING.simulation, _OPENING.instance = self.simulation, self
        # The ports its open could not open ride on its answer or its error (`serial_faults`).
        with watching_serial_faults() as met:
            try:
                opened = declared.factory(self.name, self.values)
            except BaseException as error:
                _carry_serial_faults(error, met)
                raise
            finally:
                _OPENING.simulation = _OPENING.instance = None
        if isinstance(opened, Opened):
            self.adapter, self.closer, self.admit_peers = opened.adapter, opened.close, opened.admit_peers
        else:
            self.adapter, self.closer = opened, getattr(opened, "close", None)
        self.identity = getattr(self.adapter, "identity", None)
        return met

    def reconnect(self) -> None:
        """Open the disconnected device again in its own place, as its row opened it: what the operator's
        Reconnect does.  Nothing is set on the instrument beyond what opening it always sets, put back as
        it stood; which of its settings are not what they were is said, not mended.  One that does not
        open, or is another instrument than it was, raises and stays disconnected."""

        assert self.lost is not None
        before = self.lost.before
        try:
            self.build()
            facts = device_info(self.adapter)
            other = link.another(self.facts, facts)
            if other:
                raise RuntimeError(f"another instrument is there now ({other}); Close this one to use it")
            link.put_back(self.adapter, before)
            changed = link.differences(self.adapter, before)
        except Exception as error:
            self._lose("reconnect", error, before)
            raise
        self.lost, self.facts = None, facts
        self._tell_link("back", **({"changed": changed} if changed else {}))

    def _lose(self, call: str, error: Exception, before: dict[str, Any]) -> None:
        """The instrument does not answer (``call`` found it): its dead session is closed now, so that
        nothing holds the instrument's port when it is plugged in again, and the core is told."""

        self._let_go()
        self.lost = _Lost(words(error, named=True), before)
        self._tell_link("lost", call=call, error=self.lost.error)

    def _let_go(self) -> None:
        """Close the dead session.  An adapter keeps what it could not release for another try, and gets
        that at once; what then still does not close is given up, and said in the log: nothing answers on
        it, and opening again is what frees the instrument or says who holds it."""

        for _ in range(2):
            try:
                self.close_device()
                return
            except Exception as error:  # noqa: BLE001 -- the link is dead, and so may its close be
                refused = error
        print(f"{self.name}: its dead session did not close: {type(refused).__name__}: {refused}", file=sys.stderr)
        self.adapter, self.closer, self.admit_peers, self.identity = None, None, None, None

    def _away(self) -> str:
        assert self.lost is not None
        return f"{self.name} is disconnected ({self.lost.error}); Reconnect it in the Device Manager"

    def _tell_link(self, state: str, **facts: Any) -> None:
        """Tell the core that the device's instrument is gone (``lost``) or connected again (``back``)."""

        try:
            self.process.event("device.link", {"instance": self.name, "state": state, **facts}, plain=True)
        except (OSError, RuntimeError, ValueError):
            pass  # the channel is closing: nobody is left to be told

    def _detach(self) -> None:
        # A late abandoned lane must never remove a replacement with this name.
        if self.process.instances.get(self.name) is self:
            self.process.instances.pop(self.name)

    def concurrent(self, op: str, params: dict[str, Any]) -> bool:
        """Whether this request is answered beside the lane.  Of a node, what is only shown of it
        (``_SHOWN``): it reads the devices, as slow as they are, and what a check or a Start asks waits
        for none of that.  Of a device, the adapter calls it answers so: ``make_safe`` always -- Stop all
        never waits for the call the lane is in -- and the SPI methods and commands (by name) its type
        declared ``concurrent``.  A disconnected device has only its lane, where a Stop opens it again."""
        declared = self.declared
        if isinstance(declared, NodeType):
            return op == "query" and str(params.get("name")) in _SHOWN
        if not isinstance(declared, DeviceType) or self.adapter is None or self.lost is not None:
            return False
        if op == "make_safe":
            return True
        call = {"spi": params.get("method"), "command": params.get("name")}.get(op)
        return call is not None and str(call) in declared.concurrent

    def dispatch_concurrent(self, message: dict[str, Any]) -> bool:
        """Run the request on a thread of its own; False when it is the lane's after all: a Stop that
        comes while the lane has the device's session closed, to open it again."""

        emergency = _emergency(str(message.get("op")), message.get("p") or {})
        with self._calls:
            # Stop can interrupt admitted work during shutdown, but never races
            # the final SDK close after the last active call has relinquished it.
            closing = self._closing_device and (not emergency or self._active_calls == 0)
            if emergency and (closing or self.adapter is None) and not self._shutdown_requested.is_set():
                return False
            if closing or (self._shutdown_requested.is_set() and not emergency):
                _discard_frame(self.process, message)
                self.process.reply(int(message["id"]), error=PluginError("cancelled", "the device is closing"))
                return True
            count = self._active_control_calls if emergency else self._active_calls - self._active_control_calls
            limit = _EMERGENCY_CALLS if emergency else _CONCURRENT_CALLS
            if count >= limit:
                _discard_frame(self.process, message)
                self.process.reply(int(message["id"]), error=PluginError("refused", f"{self.name} already has {limit} concurrent {'control ' if emergency else ''}calls"))
                return True
            self._active_calls += 1
            if emergency:
                self._active_control_calls += 1
        def release():
            with self._calls:
                self._active_calls -= 1
                if emergency:
                    self._active_control_calls -= 1
                self._calls.notify_all()
        def call():
            try:
                self._handle(message)
            finally:
                release()
        try:
            threading.Thread(target=call, name=f"zlc-call-{self.name}", daemon=True).start()
        except BaseException:
            _discard_frame(self.process, message)
            release()
            raise
        return True

    def close_device(self) -> None:
        with self._calls:
            self._closing_device = True
            while self._active_calls:
                self._calls.wait()
        try:
            if callable(self.closer):
                self.closer()
            self.closer, self.adapter = None, None
            self.admit_peers, self.identity = None, None
        finally:
            with self._calls:
                self._closing_device = False

    def shutdown(self, *, wait: bool = True) -> None:
        self._shutdown_requested.set()
        for run in list(self.runs.values()):
            run.stop(force=True)
        try:
            self.lane.put_nowait(None)  # one reserved control slot; never block the reader
        except queue.Full:
            pass  # a previous control wake already fills the reserved slot
        if wait:
            self._thread.join()

    def stop_run(self, run: str) -> None:
        current = self.runs.get(run)
        if current is not None:
            current.stop()

    def device(self) -> DeviceType:
        if self.lost is not None and self.adapter is None:
            raise PluginError("failed", self._away())
        if self.adapter is None:
            raise PluginError("invalid", f"{self.name} is not an open device")
        return self.device_type()

    def device_type(self) -> DeviceType:
        if not isinstance(self.declared, DeviceType):
            raise PluginError("invalid", f"{self.name} is not a device")
        return self.declared

    def node(self) -> NodeType:
        if not isinstance(self.declared, NodeType):
            raise PluginError("invalid", f"{self.name} is not a node")
        return self.declared


class _Invalid(Exception):
    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _projected(project: Callable[[Any], dict[str, Any]], values: Any) -> dict[str, Any]:
    try:
        return project(values)
    except (TypeError, ValueError) as error:
        raise _Invalid(error) from error


def _open(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    # A prior Close/Init may have failed with its handle still owned here.
    # Release that exact handle before constructing another device.
    instance.close_device()
    declared = find(str(params["type_id"]), str(params["module"]))
    instance.declared = declared
    instance.module = str(params["module"])
    if isinstance(declared, DeviceType):
        instance.values = _projected(declared.project, params.get("parameters"))
        instance.simulation = dict(params.get("simulation") or {})
        instance.lost = None
        instance.process.device_log.listen(_LOG_SOURCES + declared.log_channels)
        met = instance.build()
        # What a draft query may call on it: the core refuses every other method then.
        # `narrates`: whether anything is its device log (v2 says so when not).
        # `snapshot`: whether it reports its configured state for an acquisition.
        opened = {"state": "open", "tunable": tunable.is_tunable(instance.adapter), "reads": list(capabilities.reads(instance.adapter)),
                  "narrates": bool(declared.log_channels or instance.identity), "snapshot": tunable.reports_settings(instance.adapter)}
        instance.facts = device_info(instance.adapter)
        if instance.facts is not None:
            opened["device_info"] = instance.facts
        if met:
            opened["serial_faults"] = met
        return opened
    instance.values = dict(params.get("parameters") or {})
    return {"state": "open"}


def _carry_serial_faults(error: BaseException, met: list[dict[str, Any]]) -> None:
    """``error`` carries the serial ports that would not open on the way to it (its payload's ``serial_faults``)."""

    if met:
        error.serial_faults = list(met)


def device_info(adapter: object) -> dict[str, str] | None:
    """What an open device states of itself (model, serial, firmware, driver or SDK version), when its
    adapter says it (``device_info()``): text facts it already read while opening, read again without
    side effects. None when the adapter has no such method; a failure to say is said as ``{error}``,
    never the open's failure. Facts with no value are left out."""

    read = getattr(adapter, "device_info", None)
    if not callable(read):
        return None
    try:
        facts = dict(read() or {})
    except Exception as error:  # noqa: BLE001 - what it says of itself never fails its open
        return {"error": words(error, named=True)}
    return {str(name): str(value).strip() for name, value in facts.items() if value is not None and str(value).strip()}


def _configure(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    declared = instance.device()
    values = _projected(declared.project, params.get("parameters"))
    reconfigure = getattr(instance.adapter, "reconfigure", None)
    if not callable(reconfigure):
        raise PluginError("refused", f"{declared.type_id} cannot change its parameters while open; close and reopen it")
    reconfigure(values)
    instance.values = values
    return {"state": "open"}


def _close(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    runs = list(instance.runs.values())
    for run in runs:
        run.stop(force=True)
    for run in runs:
        run.thread.join(timeout=10.0)
        if run.thread.is_alive():
            raise PluginError("timeout", "the node run has not stopped; its instance is retained")
    instance.lost = None
    instance.close_device()
    return {"state": "closed"}


def _reconnect(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    if instance.lost is not None:
        instance.reconnect()
    else:
        # Connected already (a Stop opened it again meanwhile): said to who asks, whose row says otherwise.
        instance.device()
        instance._tell_link("back")
    return {}


def _spi(instance: Instance, params: dict[str, Any]) -> Any:
    instance.device()
    method = str(params["method"])
    if method.startswith("get:"):
        return getattr(instance.adapter, method[4:])
    if method.startswith("_"):
        raise PluginError("invalid", f"{method} is not part of a device contract")
    args, kwargs = tuple(params.get("args", ())), dict(params.get("kwargs", {}))
    if method == "tunable_fields":
        # As data -- the rows Device Control shows -- so a run's proxy can read the knobs it moves;
        # what the device is known to say, read from the instrument once per change.
        return _described_fields(instance, {})
    if method == "read_tunable_in_unit":
        # One knob read in a unit, by the device's own conversion: a row as well,
        # from the same reading the fields are answered from.
        def read() -> Any:
            _described_fields(instance, {})
            return _row(instance.adapter.read_tunable_in_unit(*args, **kwargs))
        return instance.description.answer(_asked(method, args, kwargs), read)
    if method == "convert_tunable_value":
        # A quantity by the device's own law (an RF level into its load): it holds until the device changes.
        return instance.description.answer(_asked(method, args, kwargs),
                                           lambda: instance.adapter.convert_tunable_value(*args, **kwargs))
    if method == "snapshot":
        return tunable.snapshot(instance.adapter, None, *args, **kwargs)
    if method == "tune_in_unit":
        return tunable.tune_in_unit(instance.adapter, *params.get("args", ()), **params.get("kwargs", {}))
    target = getattr(instance.adapter, method)
    return target(*params.get("args", ()), **params.get("kwargs", {}))


def _command(instance: Instance, params: dict[str, Any]) -> Any:
    declared = instance.device()
    name = str(params["name"])
    command = next((item for item in declared.commands if item.name == name), None)
    if command is None:
        raise PluginError("unknown_op", f"{declared.type_id} has no command {name!r}")
    given = dict(params.get("params") or {})
    if command.file is None:
        return _handled(instance, command, given)
    # The operator's file, read or written by the core (FileParam): the handler
    # works on a private copy with its name, and a write's bytes go back.
    file = given.get(command.file.param)
    if not isinstance(file, dict) or not str(file.get("name") or "").strip():
        raise PluginError("invalid", f"{name}'s file comes from the core (its {command.file.param} names it)")
    with tempfile.TemporaryDirectory(prefix="zlc-file-") as folder:
        copy = Path(folder) / Path(str(file["name"])).name
        if command.file.direction == "read":
            copy.write_bytes(np.asarray(file.get("bytes"), dtype=np.uint8).tobytes())
        given[command.file.param] = str(copy)
        value = _handled(instance, command, given)
        if command.file.direction == "read":
            return value
        if not copy.is_file():
            raise PluginError("failed", f"{name} wrote no file")
        return {"file": np.frombuffer(copy.read_bytes(), dtype=np.uint8), "value": value}


def _handled(instance: Instance, command: Any, given: dict[str, Any]) -> Any:
    project = getattr(command.params, "project_values", None)
    values = _projected(project, given) if project else given
    handler = command.handler
    _COMMANDING.instance = instance
    try:
        if callable(handler):
            return handler(instance.adapter, **values)
        return getattr(instance.adapter, handler)(**values)
    finally:
        _COMMANDING.instance = None


#: The device instance whose command runs on this thread (its lane).
_COMMANDING = threading.local()


class Notifier:
    """Tells the core a fact of one open device outside any request: event
    ``device.notice {instance, name, value}``, its arrays lent (PLUGIN_PROTOCOL
    section 5). Callable from any thread; ``alive`` while the device it was
    made for is still the instance's open device."""

    def __init__(self, instance: Instance) -> None:
        self.instance = instance.name
        self._owner = instance
        self._adapter = instance.adapter

    @property
    def alive(self) -> bool:
        current = self._owner.process.instances.get(self.instance)
        return current is self._owner and self._owner.adapter is self._adapter and self._adapter is not None

    def __call__(self, name: str, value: Any) -> bool:
        if not self.alive:
            return False
        # As plain JSON, as the core reads every answer (arrays stay references).
        self._owner.process.event("device.notice", {"instance": self.instance, "name": str(name), "value": value}, plain=True)
        return True


def notifier() -> Notifier:
    """Inside a device command: the device's Notifier (an SLM Editor tells the
    core its solved draft when the solve ends, long after the command)."""

    instance = getattr(_COMMANDING, "instance", None)
    if instance is None:
        raise RuntimeError("zlc_plugin.notifier is for device commands")
    return Notifier(instance)


def _fields(instance: Instance, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Device Control's Refresh: every tunable field read from the instrument
    again; `units` names the spelling a field is shown in.  What it read is what the
    device is known to say until it changes (``_Description``).  `unasked`: the same
    where that is quick, for its window opened or come back to.  With `reread` false
    the fields as they are known: what it shows after its own tune."""
    instance.device()
    reread = params.get("reread", True)
    if reread:
        instance.description.changed()
    asked = reread and not params.get("unasked")
    return _described_fields(instance, dict(params.get("units") or {}), None if asked else _UNASKED_SECONDS)


def _described_fields(instance: Instance, units: dict[str, Any],
                      within: float | None = _UNASKED_SECONDS) -> list[dict[str, Any]]:
    """Every tunable field as the device is known to say it: the instrument is read
    once per change of the device (each field in its own unit) where that takes less than
    ``within`` seconds, every other spelling from that reading by the device's own conversion."""
    instance.device()
    adapter: Any = instance.adapter
    own = instance.description.fields(adapter, within)
    spelled = tuple(sorted((str(name), str(unit)) for name, unit in units.items() if unit))

    def rows() -> list[dict[str, Any]]:
        answer = []
        for item in own:
            unit = dict(spelled).get(item.metadata.name, "")
            if unit and unit != (item.metadata.unit or ""):
                item = tunable.read_tunable_in_unit(adapter, item.metadata.name, unit)
            answer.append(_row(item))
        return answer
    return instance.description.answer(("rows", spelled), rows)


def _asked(method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """One read's question as a key (its arguments are plain JSON from the core)."""
    return json.dumps([method, args, kwargs], sort_keys=True, default=repr)


def _row(item: Any) -> dict[str, Any]:
    """A TunableField as data (Device Control's row; a proxy reads it back)."""
    return {"field": field_json(item.metadata), "current": plain(item.current), "live_write": item.live_write,
            "dependency_group": list(item.dependency_group),
            "device_limits": None if item.device_limits is None else list(item.device_limits)}


def _tune(instance: Instance, params: dict[str, Any]) -> Any:
    instance.device()
    adapter: Any = instance.adapter
    # The value is in `unit` (the spelling the field is shown in), and so is the readback.
    return plain(tunable.tune_in_unit(adapter, str(params["field"]), params["value"], str(params.get("unit") or "")))


def _values(instance: Instance, params: dict[str, Any]) -> Any:
    instance.device()
    adapter: Any = instance.adapter
    return {"values": plain(dict(adapter.tunable_values())), "provenance": plain(dict(adapter.settings_provenance()))}


def _snapshot(instance: Instance, params: dict[str, Any]) -> Any:
    """The device's configured state as plain JSON, or None when it does not report it;
    a field `units` names is recorded in that unit (the operator's, kept by the apparatus).
    `until`: when it is wanted (``Instance.answer_in_time``)."""
    instance.device()
    until = params.get("until")
    return plain(tunable.snapshot(instance.adapter, dict(params.get("units") or {}),
                                  None if until is None else max(0.0, until - time.monotonic())))


def _publish(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    """Remote on or off for a device with a server of its own (DeviceType.announce):
    its server admits other machines or drops them; the answer is what a peer opens."""

    declared = instance.device()
    if declared.announce is None or instance.admit_peers is None:
        raise PluginError("invalid", f"{instance.name} has no server of its own to announce")
    instance.admit_peers(bool(params.get("published")))
    type_id, endpoint = declared.announce
    return {"type_id": str(type_id), "parameters": dict(endpoint(dict(instance.values)))}


def _make_safe(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    instance.device()
    make_safe = getattr(instance.adapter, "make_safe", None)
    if not callable(make_safe):
        raise PluginError("failed", f"{instance.name} declares physical outputs but has no make_safe")
    make_safe(str(params["output"]))
    return {}


def _query(instance: Instance, params: dict[str, Any]) -> Any:
    name = str(params["name"])
    if name == "prepare_run":
        return _prepare_run(instance, params)
    declared = instance.declared
    if isinstance(declared, NodeType):
        function = getattr(declared, name, None) if name in QUERY_PARAMETERS else None
        with _asking(instance):
            if name == "selection_patch":
                return declared_selection_patch(declared, params)
            if name == ADMIT:
                return _admit(declared, params)
            if function is not None:
                # The core names the facts; the v2 callable takes them positionally.
                facts = dict(params)
                facts["devices"] = Run.proxies(instance, dict(params.get("devices") or {}), run=None)
                facts["node"] = instance.name.removeprefix(NODE_INSTANCE)
                named = {parameter: facts.get(parameter) for parameter in QUERY_OPTIONAL.get(name, ())
                         if capabilities.takes(function, parameter)}
                return function(*(facts.get(parameter) for parameter in QUERY_PARAMETERS[name]), **named)
    raise PluginError("unknown_op", f"{instance.name} answers no query {name!r}")


#: The node instance whose own code runs on this thread before its run does (:func:`_asking`).
_QUERYING = threading.local()


@contextlib.contextmanager
def _asking(instance: Instance) -> Iterator[None]:
    """While a node's draft is asked about, projected or built, its code may read the core (:func:`core`)."""

    _QUERYING.instance = instance
    try:
        yield
    finally:
        _QUERYING.instance = None


def _admit(declared: NodeType, params: dict[str, Any]) -> list[str]:
    """The draft's admission only its own code can answer (v2 finalize_logic_draft): its
    values projected as its schema projects them, the cross-field validator included;
    what its type says of the resources it was given (``admit_resources``); and each
    artifact file it names, decoded. The issues, in that order; none is a draft Start
    may take."""

    values = dict(params.get("values") or {})
    issues: list[str] = []
    try:
        projected = declared.project(values)
    except (TypeError, ValueError) as error:
        projected = None
        # Only incomplete (the core says which field): a draft the schema refuses otherwise is an issue.
        draft = getattr(declared.authoring_schema, "draft_values", None)
        try:
            if callable(draft):
                draft(values)
        except (TypeError, ValueError) as refused:
            issues.append(str(refused))
        else:
            if not callable(draft):
                issues.append(str(error))
    if projected is not None and declared.admit_resources is not None:
        issues.extend(str(issue) for issue in declared.admit_resources(projected, dict(params.get("resources") or {}), None))
    issues.extend(_artifact_issues(declared, dict(params.get("artifacts") or {})))
    return list(dict.fromkeys(issue for issue in issues if issue))


#: Artifact files already decoded: (contract, path, size, modified) -> why it cannot be used ("" when it can).
_DECODED: dict[tuple[str, str, int, int], str] = {}


def _artifact_issues(declared: NodeType, artifacts: dict[str, Any]) -> list[str]:
    """Why a file the draft names for an artifact input cannot be used (v2 ``_invalid_artifact``).
    A file is decoded once while it stays the same; one that does not exist is the core's to say."""

    inputs, resolved = dict(artifacts.get("inputs") or {}), dict(artifacts.get("resolved") or {})
    issues = []
    for spec in declared.input_specs:
        codec = getattr(spec, "codec", None)
        if codec is None or spec.name not in inputs:
            continue
        value = inputs[spec.name]
        texts = [value] if isinstance(value, str) else [str(claim.get("path") or "") for claim in value if isinstance(claim, dict)] \
            if isinstance(value, list) else []
        for text in (text.strip() for text in texts):
            path = Path(str(resolved.get(text) or text))
            if not text or not path.is_file():
                continue
            stat = path.stat()
            key = (codec.contract_id, str(path), stat.st_size, stat.st_mtime_ns)
            if key not in _DECODED:
                try:
                    codec.resolve(path)
                    _DECODED[key] = ""
                except Exception as error:  # noqa: BLE001 -- the file's refusal is the draft's issue
                    _DECODED[key] = f"{codec.contract_id} artifact “{text}” is invalid: {error}"
            if _DECODED[key]:
                issues.append(_DECODED[key])
    return issues


def core(command: str, **params: Any) -> Any:
    """One read-only catalogue command asked for a node's draft or build (an estimate's
    ``pulse_estimate``); the core refuses anything that is not a read. A run
    asks through ``ctx.core``, under its own origin."""

    instance = getattr(_QUERYING, "instance", None)
    if instance is None:
        raise RuntimeError("zlc_plugin.core is for a node's draft and build; a run calls ctx.core")
    return instance.process.request("core", {"instance": instance.name, "run": None, "command": command, "params": params})


def declared_selection_patch(declared: NodeType, params: dict[str, Any]) -> Any:
    # The core sends v2's panel_selection_document; a mapping reads it as v2's
    # SelectionState (attributes, ranges and facets as tuples of records).
    from types import SimpleNamespace

    document = params["selection"]
    selection = SimpleNamespace(
        **{key: value for key, value in document.items() if key not in ("ranges", "facets", "drawn")},
        ranges=tuple(SimpleNamespace(**item) for item in document.get("ranges", ())),
        facets=tuple(SimpleNamespace(**item) for item in document.get("facets", ())),
        drawn=None if document.get("drawn") is None else SimpleNamespace(**document["drawn"]),
    )
    for mapping in declared.selection_mappings:
        if (selection.plot_kind, selection.selector_kind) == (mapping.plot_kind, mapping.selector_kind):
            mapped = mapping.map_patch(selection, params.get("draft", {}), params.get("context", {}))
            return None if mapped is None else dict(mapped)
    return None


def _prepare_run(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    import uuid
    declared = instance.node()
    devices = Run.proxies(instance, dict(params.get("devices") or {}), run=None)
    node = _built(instance, declared, params, devices)
    token = uuid.uuid4().hex
    instance.prepared[token] = (node, devices)
    return {"prepared": token}


def _built(instance: Instance, declared: NodeType, params: dict[str, Any], devices: dict[str, Any]) -> Any:
    """The node of a run: its declared build given the draft's values, its devices (and their keys) and resources."""

    with _asking(instance):
        arguments: dict[str, Any] = dict(_projected(declared.project, params.get("values")))
        arguments.update(devices)
        arguments.update({f"{argument}_key": info.get("instance") for argument, info in (params.get("devices") or {}).items()})
        arguments.update(params.get("resources") or {})
        if params.get("source_signal") is not None:
            arguments["source_signal"] = params["source_signal"]
        return declared if declared.build is None else declared.build(**arguments)


def _discard_run(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    instance.prepared.pop(str(params["prepared"]), None)
    return {}


def _run_start(instance: Instance, params: dict[str, Any]) -> dict[str, Any]:
    declared = instance.node()
    run_id = str(params["run"])
    if any(run.thread.is_alive() for run in instance.runs.values()):
        raise PluginError("refused", f"{instance.name} is already running")
    prepared = None
    if params.get("prepared"):
        prepared = instance.prepared.pop(str(params["prepared"]), None)
        if prepared is None:
            raise PluginError("invalid", "the prepared run was discarded or already started")
        for device in prepared[1].values():
            device._run = run_id
    run = Run(instance, declared, run_id, params)
    run.prepared_node = None if prepared is None else prepared[0]
    instance.runs[run_id] = run
    run.thread.start()
    return {"run": run_id}


_HANDLERS: dict[str, Callable[[Instance, dict[str, Any]], Any]] = {
    "open": _open, "configure": _configure, "close": _close, "reconnect": _reconnect, "spi": _spi, "command": _command,
    "fields": _fields, "tune": _tune, "values": _values, "snapshot": _snapshot, "make_safe": _make_safe, "query": _query, "publish": _publish,
    "run.start": _run_start, "run.discard": _discard_run,
}


class DeviceFacts:
    """A device a node may know but not call: its Device Manager name and what it states of itself."""

    def __init__(self, info: dict[str, Any]) -> None:
        self.instance = str(info.get("instance") or "")
        self.role = str(info.get("role") or self.instance)
        #: What the device states of itself, as plain JSON (a sequencer: its ``trigger_lanes``).
        self.facts = dict(info.get("facts") or {})

    def __repr__(self) -> str:
        return f"<device {self.instance} (its facts only)>"


class _DeviceProxy:
    """A claimed device of a run, reached through the core."""

    def __init__(self, instance: Instance, run: str | None, argument: str, info: dict[str, Any]) -> None:
        self._instance = instance
        self._run = run
        self._argument = argument
        self._info = info
        self.role = str(info.get("role") or info.get("instance") or "")
        #: The unit the operator keeps for a field (field -> spelling): its scan port's and its record's.
        self.units = {str(field): str(unit) for field, unit in dict(info.get("units") or {}).items()}
        #: What the device states of itself, as plain JSON; read without a call.
        self.facts = dict(info.get("facts") or {})

    def _call(self, method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        timeout = kwargs.get("timeout")
        deadline = None if not isinstance(timeout, (int, float)) else int((float(timeout) + 60.0) * 1000)
        # Outside a run (a draft query) the core routes by the device it names; reads only.
        return self._instance.process.request("device", {
            "instance": self._instance.name, "run": self._run, "argument": self._argument,
            "device": self._info.get("instance"), "method": method, "args": list(args), "kwargs": kwargs}, deadline_ms=deadline)

    def __repr__(self) -> str:
        return f"<device {self._info.get('instance')} ({self._info.get('type_id')}) as {self._argument}>"


_PROXY_CLASSES: dict[tuple[tuple[str, ...], bool], type] = {}


def _proxy_class(tokens: tuple[str, ...], tunable: bool, reads: tuple[str, ...] = ()) -> type:
    key = (tokens, tunable, reads)
    if key not in _PROXY_CLASSES:
        namespace: dict[str, Any] = {}
        for token in tokens:
            properties, methods = capabilities.members(token)
            for name in properties:
                namespace[name] = property(lambda self, name=name: self._call(f"get:{name}", (), {}))
            for name in methods:
                namespace[name] = lambda self, *args, name=name, **kwargs: self._call(name, args, kwargs)
        # The quartet when the device is tunable, and every read it implements.
        for name in (*(capabilities.TUNABLE if tunable else ()), *reads):
            namespace.setdefault(name, lambda self, *args, name=name, **kwargs: self._call(name, args, kwargs))
        if tunable:
            namespace["tune_in_unit"] = lambda self, *args, **kwargs: self._call("tune_in_unit", args, kwargs)
        _PROXY_CLASSES[key] = type("DeviceProxy", (_DeviceProxy,), namespace)
    return _PROXY_CLASSES[key]


#: How long a stopped run has to leave by itself before the host stops it (seconds; ``_Stopper``).
#:
#: A run that honours Stop sees it within its slowest poll: a camera read slice (50 ms,
#: ``zlc_atom.nodes.camera.measurement``), a settle loop's 50 ms, a processor's wait for its next
#: delivery (0.2 s, ``Run._process``).  The rest of a device or core call that was under way when
#: Stop came is not counted: such a call ends by its own deadline or by the core's Stop, and the
#: run then still sees Stop and leaves as it means to (its stopped prefix sealed, its device left
#: as it should be).  Two seconds is ten times the slowest of those polls, so the interpreter lock
#: held by the other instances of this process cannot cut a cooperative stop short; and it is
#: about as long as an operator waits after Stop before pressing it again.
STOP_GRACE_SECONDS = 2.0
#: How often the host looks whether a stopped run has left.
_STOP_TICK_SECONDS = 0.05

_SET_ASYNC_EXC = ctypes.pythonapi.PyThreadState_SetAsyncExc
_SET_ASYNC_EXC.argtypes = (ctypes.c_ulong, ctypes.py_object)
_SET_ASYNC_EXC.restype = ctypes.c_int
#: The same call with a null exception: clears one raised but not yet delivered.
_CLEAR_ASYNC_EXC = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_ulong, ctypes.c_void_p)(("PyThreadState_SetAsyncExc", ctypes.pythonapi))

#: The run thread's own stopper (``_guarded``).
_RUN_THREAD = threading.local()
#: Run threads whose node code runs, by thread id: who an interrupt landed in.
_STOPPERS: dict[int, "_Stopper"] = {}


class RunStopped(BaseException):
    """A run's Stop, raised by the host in a run whose code did not leave by itself within
    :data:`STOP_GRACE_SECONDS` of its own time (``_Stopper``).

    A ``BaseException``, as ``KeyboardInterrupt`` is: a node's ``except Exception`` around a fit
    must not take it for that fit's failure and go on to the next one.  ``finally`` blocks run
    as for any exception, so a device is left as its run's cleanup leaves it.
    """

    kind = "cancelled"

    def __init__(self, *args: object) -> None:
        super().__init__(*(args or (f"the run did not leave within {STOP_GRACE_SECONDS:g} s of its Stop; the host stopped it",)))
        # Raised by the interpreter where the run's code was: it is the frame below this one.
        stopper = _STOPPERS.get(threading.get_ident())
        if stopper is not None:
            stopper.delivered(sys._getframe(1))


class _Unguarded:
    """The guard of a thread that is no run's: nothing to hold off."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> bool:
        return False


_UNGUARDED = _Unguarded()


def _guarded() -> "_Stopper | _Unguarded":
    """What holds off a Stop's interrupt on this thread while it is in a call to the core or a send."""

    return getattr(_RUN_THREAD, "stopper", None) or _UNGUARDED


def _where(frame: Any) -> str:
    """``module:line (function)`` of one frame."""

    return f"{frame.f_globals.get('__name__', '?')}:{frame.f_lineno} ({frame.f_code.co_name})"


#: How much longer a run may stay inside an ``except`` or ``finally`` block once it is due to be
#: stopped (``_Stopper``): a handler that long is not its cleanup.
_HANDLER_GRACE_FACTOR = 3


class _Stopper:
    """Makes a run's Stop end the run whatever its code does (PLUGIN_PROTOCOL §7).

    Stop sets the run's cancel flag, and a run that honours it leaves.  One that does not --
    a loop of fits that never looks at the flag -- is stopped by the host: once
    :data:`STOP_GRACE_SECONDS` have passed since the Stop, :class:`RunStopped` is raised in its
    thread at its next bytecode, and again whenever that long has passed since the last one
    landed (an ``except BaseException`` or a finalizer swallowed it).  A C call runs to its end
    first (one SVD), and the exception lands when it returns.

    Never interrupted:

    - a call to the core or a send (``Process.request``, ``Process.send``: a device call, a fit,
      a read): *guarded*.  An interrupt raised just before one is withdrawn and raised again
      after it.  The rest of a call under way at the Stop is not counted in the grace; calls the
      run makes after the Stop are (a loop of device calls that never looks at Stop is stopped);
    - an ``except`` or ``finally`` block, for :data:`_HANDLER_GRACE_FACTOR` grace periods more:
      a run leaving by an exception -- the host's or its own -- runs its cleanup whole (a tone
      scan ended, a camera disarmed);
    - before the node's code begins and after it has returned (the terminal handshake, the exit
      writer), and once the run is sealed (``seal_terminal``: its terminal commit is not
      cancellable).

    The run then ends as any stopped run: ``finally`` blocks run, the core decides ``stopped``.
    It says once that the host stopped it: its ``stopped`` outcome carries the error
    :meth:`ending` -- where the run's own code was when the first interrupt landed -- which the
    operator reads as the run's end line and the journal keeps with the run's end.
    """

    def __init__(self, run: "Run") -> None:
        self._run = run
        self._lock = threading.RLock()
        self._thread_id: int | None = None
        self._open = False
        self._closed = False
        self._guards = 0
        self._armed = False
        #: When the grace began: the Stop, the end of the call under way at the Stop, or the last landing (None: not yet).
        self._since: float | None = None
        #: Raised and not yet landed.
        self._pending = False
        self.interrupts = 0
        #: Where the run's code was when the first interrupt landed: (its node's own frame, the innermost one).
        self.landed: tuple[str, str] | None = None

    # ------------------------------------------------------------- the run thread

    def open(self) -> None:
        """The node's own code begins on this thread."""

        with self._lock:
            self._thread_id = threading.get_ident()
            _STOPPERS[self._thread_id] = self
            self._open = True

    def close(self) -> None:
        """The node's own code has returned: nothing is raised in this thread from now on."""

        with self._lock:
            self._open, self._closed = False, True
            if self._thread_id is not None:
                _STOPPERS.pop(self._thread_id, None)
                if self._pending:
                    _CLEAR_ASYNC_EXC(self._thread_id, None)
                    self._pending = False

    def __enter__(self) -> "_Stopper":
        with self._lock:
            if self._guards == 0 and self._overdue(sys.exc_info()[1] is not None):
                # A run overdue that goes to make another call is stopped here, before it asks:
                # a loop of calls is never between two of them when the watcher looks.
                self._pending = True
                self.interrupts += 1
                raise RunStopped()
            self._guards += 1
            try:
                if self._pending:
                    # Raised but not landed: withdrawn, and raised again once the call is over.
                    _CLEAR_ASYNC_EXC(self._thread_id, None)
                    self._pending = False
            except BaseException:
                self._guards -= 1
                raise
        return self

    def _overdue(self, handling: bool) -> bool:
        """Whether the run is due to be stopped now (lock held): see the class docstring."""

        if not self._armed or not self._open or self._closed or self._pending or self._since is None:
            return False
        with self._run.lock:
            if self._run.sealed:
                return False
        waited = time.monotonic() - self._since
        return waited >= STOP_GRACE_SECONDS and (not handling or waited >= (1 + _HANDLER_GRACE_FACTOR) * STOP_GRACE_SECONDS)

    def __exit__(self, *_exc: object) -> bool:
        with self._lock:
            self._guards -= 1
            if self._guards == 0 and self._armed and self._since is None:
                self._since = time.monotonic()  # the call under way at the Stop is over
        return False

    def delivered(self, frame: Any) -> None:
        """An interrupt landed in ``frame`` (called from :class:`RunStopped` on the run thread)."""

        with self._lock:
            if not self._pending:
                return
            self._pending = False
            self._since = time.monotonic()
            if self.landed is None:
                # The SDK's own frames (a call stopped before it asked) say nothing of the run.
                while frame.f_back is not None and str(frame.f_globals.get("__name__", "")).startswith("zlc_plugin."):
                    frame = frame.f_back
                own = innermost = _where(frame)
                package = self._run.instance.module.rpartition(".")[0]
                walk = frame
                while package and walk is not None:
                    name = str(walk.f_globals.get("__name__", ""))
                    if name == package or name.startswith(package + "."):
                        own = _where(walk)
                        break
                    walk = walk.f_back
                self.landed = (own, innermost)

    # ------------------------------------------------------------- Stop

    def arm(self) -> None:
        """The run was asked to stop: watch that it leaves (idempotent)."""

        with self._lock:
            if self._armed:
                return
            self._armed = True
            self._since = None if self._guards else time.monotonic()
        threading.Thread(target=self._enforce, name=f"zlc-stop-{self._run.instance.name}", daemon=True).start()

    def _enforce(self) -> None:
        run = self._run
        while True:
            if run.thread.ident is None:  # armed between the run's registration and its start
                time.sleep(_STOP_TICK_SECONDS)
                continue
            run.thread.join(_STOP_TICK_SECONDS)
            if not run.thread.is_alive():
                return
            with self._lock:
                with run.lock:
                    sealed = run.sealed
                if sealed or self._closed:
                    return  # a terminal commit is never interrupted; a returned run needs none
                if self._guards or not self._overdue(sys._current_exceptions().get(self._thread_id) is not None):
                    continue
                if _SET_ASYNC_EXC(self._thread_id, RunStopped) == 1:
                    self._pending = True
                    self.interrupts += 1

    def ending(self, error: dict[str, Any] | None) -> dict[str, Any] | None:
        """What a stopped run's end says besides that it was stopped (``run.finish``'s error of a
        ``stopped`` run): where its own code was when the host had to stop it, and what went wrong as
        it left -- which ``error``, how it left, is unless it is its Stop itself.  None when neither."""

        wrong = error if error is not None and error["kind"] != "cancelled" else None
        if self.landed is None:
            return wrong
        own, innermost = self.landed
        inside = "" if innermost == own else f", inside {innermost}"
        enforced = f"Stop was not answered within {STOP_GRACE_SECONDS:g} s; the host stopped the run at {own}{inside}"
        return {**(error or error_payload(RunStopped())), "message": enforced if wrong is None else f"{enforced}\n{wrong['message']}"}


class Run:
    """One Start..terminal of a node instance, on its own thread."""

    def __init__(self, instance: Instance, declared: NodeType, run_id: str, params: dict[str, Any]) -> None:
        from .context import RunContext, RunRefs

        self.instance = instance
        self.declared = declared
        self.run_id = run_id
        self.prepared_node = None
        self.params = params
        self.cancel = threading.Event()
        #: Cached core terminal acknowledgement; the core owns the Stop race.
        self.lock = threading.Lock()
        self.sealed = self.stop_accepted = self.partial = False
        self.terminal_token: str | None = None
        #: Set when the run has ended: a delivery is then refused, not queued.
        self.ended = False
        self.partial_exit_writer: Callable[[str, BaseException], None] | None = None
        self.context = RunContext(self)
        #: A processor's deliveries (request id, params), answered once committed.
        self.deliveries: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue()
        #: What this run's deliveries name by number: schemas, source run records.
        self.refs = RunRefs()
        #: The reads it watches (ctx.watch), by name: what the core last told of each.
        self.watches: dict[str, Any] = {}
        self.thread = threading.Thread(target=self._main, name=f"zlc-run-{instance.name}", daemon=True)
        #: What ends this run when its Stop is not answered (``_Stopper``).
        self.stopper = _Stopper(self)

    def stop(self, *, force: bool = False) -> None:
        """Stop this run: its cancel flag, and the host's interrupt should its code not
        leave by itself (``_Stopper``). A sealed run's terminal commit is never
        interrupted; only ``force`` (its instance closing or its channel gone) still
        sets the flag of a sealed run, as it always did."""

        with self.lock:
            if self.sealed and not force:
                return
            self.cancel.set()
        self.stopper.arm()

    def deliver(self, identity: int, params: dict[str, Any]) -> None:
        """Queue one delivery for the run thread, which answers it; refuse one that comes after the end."""

        with self.lock:
            if not self.ended:
                self.deliveries.put((identity, params))
                return
        _refuse_delivery(self.instance.process, identity, params)

    def _end_deliveries(self) -> None:
        """The run has ended: each delivery it did not take is refused, so the core's wait on it ends."""

        with self.lock:
            self.ended = True
        while not self.deliveries.empty():
            _refuse_delivery(self.instance.process, *self.deliveries.get_nowait())

    def _process(self, node: Any) -> dict[str, Any]:
        """v2's follow processor: evaluate each delivery in order and commit it
        with the delivery as parent; the source's seal completes the run."""

        from .context import DeliveredInputs

        process = self.instance.process
        bundle = any(getattr(item, "select_bundle", False) for item in self.declared.input_specs)
        evaluated = 0
        # A node that keeps state across deliveries: told its run, asked for what
        # is left at the source's seal (never at a Stop), committed with the last
        # delivery as parent.
        if callable(getattr(node, "bind_run", None)):
            node.bind_run(self.context)
        finish = getattr(node, "finish_inputs", None)
        last = None
        while not self.cancel.is_set():
            try:
                identity, params = self.deliveries.get(timeout=0.2)
            except queue.Empty:
                continue
            kind = params.get("kind")
            if kind != "data":
                process.reply(identity, {})
                if kind == "sealed":
                    if evaluated == 0:
                        raise PluginError("failed", "the source ended before it published")
                    if callable(finish):
                        for outputs in finish():
                            self.context.commit_live(outputs, source_publication=last)
                    return {"evaluated": evaluated}
                if kind == "retired":
                    # A source that moved on is the source's lifecycle, not a fault (v2: cancelled).
                    self.cancel.set()
                    raise PluginError("cancelled", "the source run was replaced")
                raise PluginError("failed", str(params.get("error") or "the processor input failed"))
            # A bundle member is decoded when the node reads it; the rest are let go after the commit.
            inputs = DeliveredInputs(params["inputs"], self.refs, process.release_lease)
            try:
                self.refs.adopt(params)
                outputs = node.evaluate_inputs(inputs) if bundle else node.evaluate(inputs[params["anchor"]])
                # A mapping is this delivery's one commit; a tuple of them its several, or none.
                if not isinstance(outputs, tuple) and (not isinstance(outputs, Mapping) or not outputs):
                    raise TypeError("processor evaluate() must return a non-empty mapping or a tuple of commits")
                if evaluated == 0:
                    if callable(getattr(node, "describe_run", None)):
                        self.context.set_run_record(node.describe_run(inputs))
                    # An output a first commit may leave out is declared before it.
                    if callable(getattr(node, "run_outputs", None)):
                        for name, (schema, storage, index) in node.run_outputs().items():
                            self.context.declare_output(name, schema, storage=storage, index_by_source=index)
                    if not outputs:
                        self.context.declare_now()
                if callable(finish):
                    last = inputs[params["anchor"]]
                for commit in (outputs,) if isinstance(outputs, Mapping) else outputs:
                    self.context.commit_live(commit, source_publication=inputs.publication(params["anchor"]))
            except BaseException as error:
                process.reply(identity, error=error)
                raise
            finally:
                inputs.release_unread()
            evaluated += 1
            del inputs, outputs
            process.reply(identity, {})
        raise PluginError("cancelled", "the run was stopped")

    exit_failure: BaseException | None = None

    def _exit_writer(self, status: str, error: BaseException) -> None:
        """Call the Task's partial exit writer once; what it could not save is part of how the run ends."""

        writer, self.partial_exit_writer = self.partial_exit_writer, None
        if writer is None:
            return
        try:
            from . import services as native
            with native.scope(self.context):
                writer(status, error)
        except BaseException as failure:  # noqa: BLE001 -- reported with the run's end
            self.exit_failure = failure

    @staticmethod
    def proxies(instance: Instance, devices: dict[str, Any], *, run: str | None) -> dict[str, Any]:
        built = {}
        for argument, info in devices.items():
            if info.get("native"):
                # A device the core implements itself is no plugin's to call: what it states of itself.
                built[argument] = DeviceFacts(info)
                continue
            kind = _proxy_class(tuple(info.get("capabilities", ())), bool(info.get("tunable")), tuple(info.get("reads") or ()))
            built[argument] = kind(instance, run, argument, info)
        return built

    def _main(self) -> None:
        process = self.instance.process
        intent, result, failure = "success", None, None
        _RUN_THREAD.stopper = self.stopper
        try:
            # From here until the node's own code has returned, a Stop it does not answer is
            # enforced (``_Stopper``).
            self.stopper.open()
            node = self.prepared_node
            if node is None:
                devices = self.proxies(self.instance, self.params.get("devices", {}), run=self.run_id)
                node = _built(self.instance, self.declared, self.params, devices)
            from . import services as native
            with native.scope(self.context):
                result = self._process(node) if self.declared.kind is NodeKind.PROCESSOR else node.execute(self.context)
        except _Invalid as invalid:
            intent, failure = "invalid", invalid.cause
        except BaseException as error:  # noqa: BLE001 -- cleanup runs before the terminal
            intent, failure = "error", error
        # The node's code is over: nothing interrupts the terminal handshake, the exit writer
        # or the finish. An interrupt raised as it returned is moot (its Stop is the core's to
        # record), and the one place it can land is this call.
        for _attempt in range(3):
            try:
                self.stopper.close()
                break
            except RunStopped:
                continue
        try:
            decision = self.context._request("run.begin_terminal", {
                "accept_stop": True, "partial": self.partial, "finalizing": True, "intent": intent,
            })
            outcome = str(decision["outcome"])
            if decision["run_exit_writer"]:
                self._exit_writer(outcome, failure or PluginError("cancelled", "the run was stopped"))
            error = None if failure is None else error_payload(failure, kind="invalid" if intent == "invalid" else None)
            if outcome == "stopped":
                error = self.stopper.ending(error)
            if self.exit_failure is not None:
                unsaved = error_payload(self.exit_failure)
                if error is None:
                    error = unsaved
                else:
                    error["message"] += f"\nWhat the run had measured could not be saved: {unsaved['message']}"
                    error["traceback"] += unsaved["traceback"]
            # Finish is the core's restart barrier. Retire the local runner and
            # settle unread deliveries before the core can announce completion.
            self.instance.runs.pop(self.run_id, None)
            self._end_deliveries()
            self.context._request("run.finish", {"token": decision["token"], "result": plain_result(result), "error": error})
        except BaseException as ending_error:
            # Losing the core cannot strand plugin-owned cleanup. There is no
            # local outcome fallback: the disconnected host owns run retirement.
            if intent != "invalid":
                self._exit_writer("failed", failure or ending_error)
            unsaid = "" if failure is None else f"; the run had ended with: {words(failure, named=True)}"
            print(f"{self.instance.name}: terminal handshake failed: {words(ending_error, named=True)}{unsaid}", file=sys.stderr)
        finally:
            self.instance.runs.pop(self.run_id, None)
            self._end_deliveries()


def _refuse_delivery(process: Any, identity: int, params: dict[str, Any]) -> None:
    """Answer a delivery its run will not take (`stale_run`), letting go of its reads."""

    for read in (params.get("inputs") or {}).values():
        process.release_lease(int(read["lease"]))
    process.reply(identity, error=PluginError("stale_run", f"{params.get('run')} is not running here"))


def plain_result(value: Any) -> Any:
    try:
        return plain(value)
    except (TypeError, ValueError):
        return repr(value)


_SHARED_LOCK = threading.RLock()


def share(name: str, build: Callable[[], Any]) -> tuple[Any, Callable[[], None]]:
    """The one object of this name in this process, and a release for this user.

    State its instances share (the simulation world every virtual device stands
    in) is built by its first user and dropped when the last one releases it, so
    reopening them all starts from a fresh object.
    """

    owner = process()
    # Instances open on their own lanes at the same time (Init opens them in parallel):
    # finding or building the object is one step, or each builds its own world.
    with _SHARED_LOCK:
        entry = owner.shared.get(name)
        if entry is None:
            entry = owner.shared[name] = [build(), 0]
        entry[1] += 1
    released = threading.Event()

    def release() -> None:
        with _SHARED_LOCK:
            if released.is_set():
                return
            released.set()
            entry[1] -= 1
            if entry[1] == 0 and owner.shared.get(name) is entry:
                del owner.shared[name]

    return entry[0], release


#: The device being opened on this thread: its instance and its simulation parameters.
_OPENING = threading.local()


def simulation_parameters() -> dict[str, Any]:
    """The installation's simulation parameters, as given to the device being opened
    (its type declares ``simulation=True``); {} for any other."""

    return dict(getattr(_OPENING, "simulation", None) or {})


def allocate(shape: tuple[int, ...] | int, dtype: Any) -> Any:
    """A writable array in a shared block: sent by reference, never copied."""

    arena = process().arena
    if arena is None:
        raise RuntimeError("the plugin host has not completed its handshake")
    # The arena's books change under one lock: a stopped run is not interrupted halfway through them.
    with _guarded():
        return arena.allocate(shape, dtype)


def main() -> int:
    global _PROCESS
    source = os.fdopen(os.dup(0), "rb")
    sink = os.fdopen(os.dup(1), "wb")
    # Plugin output must not reach the channel: fd 1 and sys.stdout become the log.
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    _PROCESS = Process(Channel(source, sink))
    from .services import install_host_transport
    install_host_transport(_PROCESS)
    return _PROCESS.serve()
