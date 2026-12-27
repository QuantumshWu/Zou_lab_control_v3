"""Headless hardware and virtual-device contracts."""

from collections import deque
from typing import Callable
import re
import threading
import time

from zlc_plugin import PluginError
from zlc_plugin.faults import serial_fault


class Turns:
    """One caller at a time, in the order they came (``with turns:``); its holder may take it again.

    For a link one thread keeps busy message after message: a plain lock would go back to that
    thread each time, and a Stop beside it would wait for its last message.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._taken = 0
        self._served = 0
        self._holder: int | None = None
        self._depth = 0

    def __enter__(self) -> None:
        caller = threading.get_ident()
        with self._changed:
            if self._holder != caller:
                mine, self._taken = self._taken, self._taken + 1
                self._changed.wait_for(lambda: self._served == mine)
                self._holder = caller
            self._depth += 1

    def __exit__(self, *_error: object) -> None:
        with self._changed:
            self._depth -= 1
            if not self._depth:
                self._holder = None
                self._served += 1
                self._changed.notify_all()


class RecordQueue:
    """Bounded FIFO of already-owned records, shared by device adapters.

    Adapters construct their records and own SDK start/read/stop. This queue
    checks capture ordinals, preserves every accepted record, and reports
    overflow/failure before handing out data. An optional producer worker is
    stopped and joined here; a device-owned SDK lane is never replaced.
    """

    def __init__(self, what: str, *, join_timeout_seconds: float) -> None:
        self._what = str(what)
        self._join_timeout = float(join_timeout_seconds)
        self._condition = threading.Condition()
        self._queue: deque[object] = deque()
        self._armed = False
        self._accepting = False
        self._expected: int | None = None
        self._buffer_record_count = 1
        self._produced_count = 0
        self._failure: BaseException | None = None
        self._worker: threading.Thread | None = None
        self._stop: threading.Event | None = None
        self._ready = threading.Event()

    @property
    def armed(self) -> bool:
        with self._condition:
            return self._armed

    @property
    def accepting(self) -> bool:
        with self._condition:
            return self._accepting

    @property
    def produced_count(self) -> int:
        with self._condition:
            return self._produced_count

    @property
    def pending_count(self) -> int:
        with self._condition:
            return len(self._queue)

    @property
    def capacity(self) -> int:
        with self._condition:
            return self._buffer_record_count

    @property
    def failure(self) -> BaseException | None:
        with self._condition:
            return self._failure

    def arm(
        self,
        records: int | None,
        *,
        buffer_record_count: int,
        worker: Callable[[threading.Event], threading.Thread] | None = None,
    ) -> None:
        """Start a capture; ``worker`` builds the producer thread from its stop event."""

        buffer_count = int(buffer_record_count)
        if buffer_count <= 0:
            raise ValueError("buffer_record_count must be positive")
        expected = None if records is None else int(records)
        if expected is not None and expected <= 0:
            raise ValueError("finite records must be positive")
        with self._condition:
            if self._armed:
                raise RuntimeError(f"{self._what} is already armed")
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError(f"{self._what} is still finishing its previous capture")
            self._queue.clear()
            self._failure = None
            self._armed = True
            self._accepting = True
            self._expected = expected
            self._buffer_record_count = buffer_count
            self._produced_count = 0
            self._ready.clear()
            if worker is None:
                return
            stop = threading.Event()
            try:
                thread = worker(stop)
                self._worker = thread
                self._stop = stop
                thread.start()
            except BaseException:
                self._worker = None
                self._stop = None
                self._armed = False
                self._accepting = False
                raise

    def mark_ready(self) -> None:
        """The producer has started the hardware needed for this capture."""

        self._ready.set()

    def wait_ready(self, timeout: float) -> None:
        if not self._ready.wait(timeout):
            raise TimeoutError(f"{self._what} did not become ready")
        with self._condition:
            if self._failure is not None:
                raise RuntimeError(f"{self._what} failed while arming: {self._failure}") from self._failure
            if not self._armed:
                raise PluginError("cancelled", f"{self._what} stopped before becoming ready")

    def push(self, record: object) -> bool:
        """Keep one complete record; failures stop acceptance without dropping."""

        with self._condition:
            if not self._accepting:
                return False
            ordinal = getattr(record, "source_ordinal", None)
            if type(ordinal) is not int or ordinal != self._produced_count:
                self.fail(RuntimeError(
                    f"{self._what} record ordinal {ordinal!r} is not "
                    f"the expected {self._produced_count} "
                    f"(observed_at_ns={time.time_ns()})"
                ))
                return False
            if len(self._queue) >= self._buffer_record_count:
                self.fail(RuntimeError(
                    f"{self._what} capture buffer overflow at record {self._produced_count} "
                    f"(capacity {self._buffer_record_count}, observed_at_ns={time.time_ns()}); "
                    "no queued record was discarded"
                ))
                return False
            self._produced_count += 1
            self._queue.append(record)
            if self._expected is not None and self._produced_count >= self._expected:
                self._accepting = False
            self._condition.notify_all()
            return True

    def fail(self, error: BaseException) -> None:
        """Fail this capture and notify readers; device lifetime is independent."""

        with self._condition:
            if self._failure is None:
                self._failure = error
            self._accepting = False
            self._ready.set()
            self._condition.notify_all()

    def read(self, n: int, *, timeout: float, exact: bool) -> list[object]:
        """``exact``: wait up to ``timeout`` for all ``n`` records, else raise.

        Not exact: up to ``n`` records, as soon as there is one -- what a
        reader that drains the queue in batches needs, so a backlog is taken
        in one call instead of one call per record.
        """

        requested = int(n)
        if requested <= 0:
            raise ValueError("n must be positive")
        wanted = requested if exact else 1
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while True:
                if self._failure is not None:
                    raise RuntimeError(
                        f"{self._what} failed while producing records: {self._failure}"
                    ) from self._failure
                if len(self._queue) >= wanted:
                    break
                if not self._armed or not self._accepting:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            if exact and len(self._queue) < requested:
                raise TimeoutError(f"{self._what} did not deliver the requested exact records")
            count = requested if exact else min(requested, len(self._queue))
            return [self._queue.popleft() for _ in range(count)]

    def finish(self) -> int:
        """End queue acceptance and join its worker, retaining queued records."""

        with self._condition:
            if not self._armed:
                if self._failure is not None:
                    raise RuntimeError(
                        f"{self._what} failed while producing records: {self._failure}"
                    ) from self._failure
                return self._produced_count
            self._accepting = False
            self._ready.set()
            worker = self._worker
            stop = self._stop
            if stop is not None:
                stop.set()
            self._condition.notify_all()
        if worker is not None:
            worker.join(timeout=self._join_timeout)
        with self._condition:
            if worker is not None and worker.is_alive():
                raise RuntimeError(
                    f"{self._what} did not stop producing within {self._join_timeout:g} s"
                )
            self._worker = None
            self._stop = None
            self._armed = False
            self._condition.notify_all()
            if self._failure is not None:
                raise RuntimeError(
                    f"{self._what} failed while producing records: {self._failure}"
                ) from self._failure
            return self._produced_count

    def close(self) -> None:
        """Release a stopped device's tail and failure, unlike capture Stop."""
        with self._condition:
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError(f"{self._what} is still producing records")
            self._accepting = False
            self._armed = False
            self._queue.clear()
            self._failure = None
            self._worker = None
            self._stop = None
            self._ready.set()
            self._condition.notify_all()


def discovered(instance: str, parameters: dict, note: str = "") -> dict:
    """One hardware-scan find: the id (and name) it suggests, as v2's scan named it, and its parameters; ``note``, one
    line for the operator on what hardware this is (an addressing card's bus and location), shown with the find in the
    Device Manager and never part of the row it adds."""

    found = {"instance_id": instance, "role": instance, "parameters": dict(parameters)}
    if note:
        found["note"] = str(note)
    return found


def underscored(text: object) -> str:
    """``text`` with every character that is not a letter or digit as ``_`` (v2's scan names: ``COM3``, ``ASRL3::INSTR``)."""

    return "".join(c if c.isalnum() else "_" for c in str(text))


def serial_name(port: object) -> str:
    """A COM port as the core names one in ``serial:COM3``: upper-case, without ``\\\\.\\``."""

    text = str(port).strip()
    return (text[4:] if text.startswith("\\\\.\\") else text).upper()


def free_serial_ports(excluded: frozenset[str] = frozenset()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """This machine's serial ports in order: (those free to open, those bound and passed over).

    ``excluded`` is the core's bound resources (``serial:COM3``); a port an
    open device or another row of the apparatus binds is never opened -- the
    pulse board's UART while its server starts, an IMU that is opening.
    """

    from serial.tools import list_ports

    bound = {serial_name(item.split(":", 1)[1]) for item in excluded if item.lower().startswith("serial:")}
    ports = [info.device for info in sorted(list_ports.comports(), key=lambda item: item.device)]
    return tuple(port for port in ports if serial_name(port) not in bound), tuple(port for port in ports if serial_name(port) in bound)


class SerialPortError(OSError):
    """A serial port that could not be opened, as every serial open says it (:func:`open_serial_port`):
    the port, the words it failed with, and the serial ports this PC does have. The words are for
    whoever opened it; no code reads them. Rust's twin: ``zlc_pulse::serial::OpenFailure``."""

    def __init__(self, message: str, *, error: str = "") -> None:
        super().__init__(message)
        #: The words it failed with alone, as a search lists them beside the other ports it tried.
        self.error = error


def serial_ports_here() -> str:
    """The serial ports this PC has, with their friendly names: ``serial ports on this PC: COM3
    (USB-SERIAL CH340), COM4``, or that it has none."""

    try:
        from serial.tools import list_ports

        listed = sorted(list_ports.comports(), key=lambda item: item.device)
    except Exception as error:  # noqa: BLE001 -- this is already part of an error message
        return f"the serial ports on this PC could not be listed ({error})"
    if not listed:
        return "this PC has no serial port"

    def named(item) -> str:
        friendly = re.sub(r"\s*\(COM\d+\)\s*$", "", str(item.description or "")).strip()
        return f"{item.device} ({friendly})" if friendly and friendly.lower() != "n/a" and friendly != item.device else str(item.device)

    return "serial ports on this PC: " + ", ".join(named(item) for item in listed)


def open_serial_port(port: str, baud: int, **settings):
    """``serial.Serial(port, baud, **settings)``: every serial open of the devices goes through here,
    so a port that cannot be opened is said one way (:class:`SerialPortError`), and told to the open
    or search under way, which carries it to the core (``zlc_plugin.faults.serial_fault``)."""

    import serial

    try:
        return serial.Serial(port, baud, **settings)
    except OSError as error:  # serial.SerialException is one
        serial_fault(serial_name(port), str(error))
        raise SerialPortError(f"{port} could not be opened: {error} -- {serial_ports_here()}", error=str(error)) from error


def search_serial_ports(ports, probe: Callable[[str], object], *, first: bool = False,
                        failures: list[str] | None = None) -> tuple[tuple[str, object], ...]:
    """One search over ``ports``: ``probe(port)`` on every one at once, each on a thread of its own,
    so the search takes about one port's probe however many there are (Rust's twin:
    ``zlc_pulse::serial::search_ports``).

    ``probe`` opens its port, asks or listens, releases the port, and answers what it found there
    (falsy: nothing). Each port is probed once, and the search returns only once every probe has
    returned, so no port is still held. A port that would not open, or whose probe failed on it, has
    nothing found on it: ``failures`` is told its words (``COM4: could not open port 'COM4': ...``).
    Answers ``(port, found)`` in ``ports``' order, whichever answered sooner; ``first``: only the
    first of them.
    """

    ports = tuple(ports)
    outcomes: list[object] = [None] * len(ports)
    said: list[str] = [""] * len(ports)

    def probed(index: int, port: str) -> None:
        try:
            outcomes[index] = probe(port)
        except SerialPortError as error:
            said[index] = error.error
        except Exception as error:  # noqa: BLE001 -- whatever it was, it is this port's to say
            said[index] = f"{type(error).__name__}: {error}"

    threads = [threading.Thread(target=probed, args=(index, port), name=f"zlc-serial-search-{port}", daemon=True)
               for index, port in enumerate(ports)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures is not None:
        failures.extend(f"{port}: {words}" for port, words in zip(ports, said) if words)
    found = tuple((port, hit) for port, hit in zip(ports, outcomes) if hit)
    return found[:1] if first else found


__all__ = ["RecordQueue", "SerialPortError", "Turns", "discovered", "free_serial_ports", "open_serial_port", "search_serial_ports",
           "serial_name", "serial_ports_here", "underscored"]
