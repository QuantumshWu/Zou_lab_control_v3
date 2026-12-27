"""A Stop the run's own code never looks at still ends the run, stopped (zlc_plugin.host._Stopper).

The real plugin host -- its reader loop, its lanes, its run thread -- over an in-memory channel,
with a core that answers as crates/zlc-plugin-host's does (run.begin_terminal's outcome as
lifecycle.rs decides it). The node is the test plugin ``unheeding``.
"""
import pathlib
import queue
import sys
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "science" / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "plugins"))
from zlc_plugin import host, services  # noqa: E402
from zlc_test_plugins.nodes.unheeding.logic_node import SIZE  # noqa: E402

GRACE = host.STOP_GRACE_SECONDS
MODULE = "zlc_test_plugins.nodes.unheeding.logic_node"
#: How long the core takes to answer the ``calling`` node's ``slow``.
SLOW_SECONDS = 1.0


class Wire:
    """The channel: what the plugin sends goes to the core; what the core sends, to the plugin."""

    def __init__(self, core):
        self.inbox = queue.Queue()
        self.core = core

    def send(self, message):
        self.core.heard(message)

    def receive(self):
        return self.inbox.get()


class Core:
    """The core's side of one run: its lifecycle, its answers, the times it saw things."""

    def __init__(self):
        self.wire = Wire(self)
        self.stopped = False
        self.terminal = None
        self.finished = threading.Event()
        self.finish = None
        self.log = []  # (time, what)
        self.lock = threading.Lock()

    def note(self, what):
        with self.lock:
            self.log.append((time.monotonic(), what))

    def answer(self, identity, value):
        self.wire.inbox.put({"t": "res", "id": identity, "ok": value, "blocks": []})

    def heard(self, message):
        if message.get("t") != "req":
            return
        identity, op, params = message["id"], message["op"], message.get("p") or {}
        if op == "core":
            command = params["command"]
            self.note(f"asked {command}")
            if command == "slow":
                def later():
                    time.sleep(SLOW_SECONDS)
                    self.note("answered slow")
                    self.answer(identity, {})
                threading.Thread(target=later, daemon=True).start()
            else:
                self.answer(identity, {})
        elif op == "service" and params["operation"] == "fields.project":
            # The native projection, for this node's one text field.
            values = dict(params["params"]["values"])
            self.answer(identity, {"values": values, "enabled": {name: True for name in values}, "complete": True})
        elif op == "run.begin_terminal":
            # crates/zlc-plugin-host/src/lifecycle.rs
            if self.terminal is None:
                if self.stopped and not params.get("accept_stop"):
                    self.wire.inbox.put({"t": "res", "id": identity, "error": {"kind": "cancelled", "message": "stopped", "type": "", "traceback": ""}})
                    return
                self.terminal = {"explicit": not params.get("finalizing"), "stop_accepted": self.stopped and bool(params.get("accept_stop")), "outcome": None}
            terminal = self.terminal
            if params.get("finalizing") and terminal["outcome"] is None:
                stopped = terminal["stop_accepted"] and not terminal["explicit"]
                intent = params.get("intent")
                terminal["outcome"] = ("failed" if intent == "invalid" or (intent == "error" and not stopped)
                                       else "stopped" if terminal["stop_accepted"] else "completed")
            self.note("terminal")
            self.answer(identity, {"token": "t", "stop_accepted": terminal["stop_accepted"], "partial": False,
                                   "outcome": terminal["outcome"], "run_exit_writer": False})
        elif op == "run.finish":
            self.finish = (time.monotonic(), self.terminal["outcome"], params.get("error"), params.get("result"))
            self.answer(identity, {})
            self.finished.set()
        else:
            self.answer(identity, {})

    def stop(self, instance, run):
        """The operator's Stop: refused once the run has entered its terminal work (lifecycle.rs request_stop)."""
        if self.terminal is not None:
            return
        self.stopped = True
        self.note("stop")
        self.wire.inbox.put({"t": "evt", "op": "run.stop", "p": {"instance": instance, "run": run}})


class StopEnforcement(unittest.TestCase):
    def run_until_stopped(self, mode, *, stop_after=0.3, limit=30.0):
        """Start ``mode``, press Stop after ``stop_after`` s; (seconds from Stop to finish, outcome, error, core)."""

        core = Core()
        process = host.Process(core.wire)
        services.install_host_transport(process)
        serving = threading.Thread(target=process.serve, daemon=True)
        serving.start()
        instance = "node/unheeding"
        core.wire.inbox.put({"t": "req", "id": 1, "op": "open", "p": {"instance": instance, "type_id": "unheeding", "module": MODULE, "parameters": {}}})
        core.wire.inbox.put({"t": "req", "id": 2, "op": "run.start", "p": {"instance": instance, "run": "r1", "values": {"mode": mode}}})
        try:
            time.sleep(stop_after)
            core.stop(instance, "r1")
            stopped_at = time.monotonic()
            self.assertTrue(core.finished.wait(limit), f"{mode}: the run did not end within {limit} s of its Stop")
            ended, outcome, error, _ = core.finish
            return ended - stopped_at, outcome, error, core
        finally:
            core.wire.inbox.put(None)
            serving.join(10)

    def assert_cleaned_up_after(self, core, *, last):
        """The run's finally asked its cleanup call, after the last call it had under way was answered."""
        said = [what for _, what in core.log]
        self.assertIn("asked cleanup", said)
        if last in said:
            self.assertLess(max(index for index, what in enumerate(said) if what == last), said.index("asked cleanup"))

    def test_a_pure_python_loop_is_stopped_within_the_grace(self):
        took, outcome, error, core = self.run_until_stopped("python")
        self.assertEqual(outcome, "stopped")
        self.assertLess(took, GRACE + 1.0)
        self.assertGreaterEqual(took, GRACE - 0.1, "a run is given its grace before it is interrupted")
        self.assertEqual(error["kind"], "cancelled")
        self.assertIn(f"{MODULE}:", error["message"], "the operator is told where in the node's own code it was")
        self.assertIn("RunStopped", error["traceback"])
        self.assert_cleaned_up_after(core, last="stop")

    def test_a_loop_of_long_c_calls_is_stopped_once_the_call_in_flight_returns(self):
        import numpy as np
        matrix = np.random.default_rng(0).standard_normal((SIZE, SIZE))
        began = time.monotonic()
        np.linalg.svd(matrix)
        one = time.monotonic() - began
        took, outcome, error, core = self.run_until_stopped("numpy", stop_after=1.0)
        self.assertEqual(outcome, "stopped")
        self.assertLess(took, GRACE + one + 1.0, f"one SVD takes {one:.2f} s")
        self.assertIn(f"{MODULE}:", error["message"])
        self.assert_cleaned_up_after(core, last="stop")

    def test_an_interrupt_the_node_swallows_is_raised_again(self):
        took, outcome, error, core = self.run_until_stopped("swallowing")
        self.assertEqual(outcome, "stopped")
        self.assertLess(took, 2 * GRACE + 1.0)
        self.assertGreaterEqual(took, 2 * GRACE - 0.1, "the second interrupt comes a grace after the first landed")
        self.assert_cleaned_up_after(core, last="stop")

    def test_a_call_to_the_core_is_never_interrupted_and_a_loop_of_them_is_stopped(self):
        took, outcome, error, core = self.run_until_stopped("calling", stop_after=SLOW_SECONDS / 2)
        self.assertEqual(outcome, "stopped")
        # The rest of the call under way at the Stop, the grace, the call under way then.
        self.assertLess(took, SLOW_SECONDS / 2 + GRACE + SLOW_SECONDS + 1.0)
        said = [what for _, what in core.log]
        self.assertEqual(said.count("asked slow"), said.count("answered slow"), "every call it made was answered before it left")
        self.assert_cleaned_up_after(core, last="answered slow")

    def test_a_sealed_run_is_never_interrupted(self):
        took, outcome, error, core = self.run_until_stopped("sealing", stop_after=0.2)
        self.assertEqual(outcome, "stopped", "the Stop that came before the seal is accepted")
        self.assertIsNone(error, "it left by itself: nothing to say")
        self.assertGreater(took, 3.0, "its three sealed seconds ran whole")
        self.assertEqual(core.finish[3], {"counted": True})

    def test_what_goes_wrong_as_a_stopped_run_leaves_is_said(self):
        took, outcome, error, core = self.run_until_stopped("failing")
        self.assertEqual(outcome, "stopped")
        self.assertLess(took, GRACE, "it left by itself")
        self.assertEqual((error["kind"], error["message"]), ("failed", "the shutter did not close"))


if __name__ == "__main__":
    unittest.main()
