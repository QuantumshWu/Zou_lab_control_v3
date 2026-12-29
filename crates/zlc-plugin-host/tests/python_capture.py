"""Local driver queues and coarse native capture evidence; no capture DLL."""
import pathlib
import sys
import types
import unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.devices import RecordQueue
from zlc_plugin.capture import terminal_evidence, validate_batch, validate_group
from unittest import mock

class Capture(unittest.TestCase):
    def test_driver_queue_needs_neither_native_process_nor_dll(self):
        with mock.patch.dict("os.environ", {"ZLC_CAPTURE_LIBRARY": "missing.dll", "ZLC_NATIVE_EXECUTABLE": "missing.exe"}), \
             mock.patch("zlc_plugin.services.call", side_effect=AssertionError("queue must not call native services")):
            queue = RecordQueue("local", join_timeout_seconds=.1)
            queue.arm(2, buffer_record_count=2)
            records = [types.SimpleNamespace(source_ordinal=index) for index in range(2)]
            for record in records: self.assertTrue(queue.push(record))
            self.assertEqual((queue.produced_count, queue.pending_count), (2, 2))
            self.assertEqual(queue.read(2, timeout=0, exact=True), records)
            self.assertEqual(queue.finish(), 2)
            queue.close()

    def test_failed_worker_construction_rolls_back_the_owned_queue(self):
        queue = RecordQueue("local", join_timeout_seconds=.1)
        def failed(_stop): raise RuntimeError("worker construction failed")
        with self.assertRaisesRegex(RuntimeError, "worker construction"):
            queue.arm(None, buffer_record_count=2, worker=failed)
        self.assertFalse(queue.armed)
        queue.arm(1, buffer_record_count=1)
        self.assertTrue(queue.push(types.SimpleNamespace(source_ordinal=0)))
        self.assertEqual(queue.finish(), 1)

    def test_overflow_preserves_owned_records_and_reports_first_failure(self):
        queue = RecordQueue("test", join_timeout_seconds=.1)
        queue.arm(None, buffer_record_count=1)
        record = types.SimpleNamespace(source_ordinal=0)
        self.assertTrue(queue.push(record))
        self.assertFalse(queue.push(types.SimpleNamespace(source_ordinal=1)))
        queue.fail(RuntimeError("later"))
        self.assertIn("overflow", str(queue.failure))
        self.assertEqual((queue.pending_count, queue.produced_count), (1, 1))
        self.assertIs(queue._queue[0], record)
        with self.assertRaisesRegex(RuntimeError, "overflow"): queue.read(1, timeout=0, exact=True)
        with self.assertRaisesRegex(RuntimeError, "overflow"): queue.finish()
        queue.close()
        queue.arm(1, buffer_record_count=1)
        self.assertTrue(queue.push(types.SimpleNamespace(source_ordinal=0)))
        self.assertFalse(queue.accepting)
        self.assertEqual(queue.finish(), 1)
        self.assertEqual(len(queue.read(1, timeout=0, exact=True)), 1)

    def test_failed_join_does_not_invent_a_terminal_or_release_its_worker(self):
        queue = RecordQueue("test", join_timeout_seconds=.01)
        queue.arm(None, buffer_record_count=1)
        worker = types.SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
        queue._worker = worker
        with self.assertRaisesRegex(RuntimeError, "did not stop producing"): queue.finish()
        self.assertTrue(queue.armed)
        self.assertIs(queue._worker, worker)
        with self.assertRaises(RuntimeError): queue.close()
        worker.is_alive = lambda: False
        self.assertEqual(queue.finish(), 0)
        queue.close()

    def test_a_board_that_failed_ends_the_read_and_one_that_cannot_be_read_only_explains_missing_frames(self):
        from zlc_atom.nodes._framework.pulse import PulseBoard
        from zlc_atom.nodes.camera import measurement
        from zlc_plugin.context import Watched

        def reading(told, frames=()):
            """A capture of one 1-frame cycle whose board told ``told`` once it had fired."""
            watch, arriving = Watched(), list(frames)
            node = types.SimpleNamespace(camera=None, actual_working_point=None, _capture_group_ends=None,
                                         read_records=lambda count, **_: [arriving.pop()] if arriving else [])
            capture = measurement.FiniteCapture(node, repeat=1, frames_per_cycle=1, timeout=.05, should_stop=lambda: False)
            board = PulseBoard(types.SimpleNamespace(core=lambda *_, **__: None, watch=lambda command, **asked: watch))
            self.assertIs(board.triggers(capture, 7), watch)
            watch.answered({"done": False})
            watch.tell(told)
            with mock.patch.object(measurement, "_validated_cycle", lambda records, **_: tuple(records)):
                return capture.next_cycle()
        failed = {"value": {"done": True, "status": "underflow", "fault": "the scan bank underran"}}
        with self.assertRaisesRegex(RuntimeError, "^the pulse failed: the scan bank underran$"):
            reading(failed, ["a frame that came before it"])
        with self.assertRaisesRegex(RuntimeError, "^FIRE 7 can no longer report: the board was made safe"):
            reading({"error": {"kind": "refused", "message": "FIRE 7 can no longer report: the board was made safe before it finished"}})
        unread = {"value": {"done": True, "status": "unread", "fault": "pulse observer failed: TimeoutError: no answer"}}
        self.assertEqual(reading(unread, ["frame"]), ("frame",), "it may still play")
        with self.assertRaisesRegex(RuntimeError, "returned 0 frame.*; the board that triggers it could not be read: pulse observer failed"):
            reading(unread)
        with self.assertRaisesRegex(RuntimeError, "^the board could not be read to the pulse's end: pulse observer failed"):
            PulseBoard.reported(types.SimpleNamespace(latest=unread["value"]))
        with self.assertRaisesRegex(RuntimeError, "source state$"):
            reading({"value": {"done": False}})

    def test_camera_monitor_validates_one_batch_and_uses_returned_group_boundaries(self):
        from zlc_atom.nodes.camera import measurement
        # A frame as the journal names it: its ordinal and the stamps a camera may or may not give.
        records = [types.SimpleNamespace(source_ordinal=i, frame_stamp=None, camera_stamp=None, timestamp_seconds=None,
                                         timestamp_microseconds=None, host_received_at_ns=0) for i in range(5)]
        node = object.__new__(measurement.CameraMeasurementNode)
        node._request = types.SimpleNamespace(frames_per_cycle=2, photoelectrons=False, camera_key="camera")
        node._actual_working_point = types.SimpleNamespace(electrons_per_count=None)
        node._record_received = None
        node._next_record_ordinal = 0
        node._capture_group_ends = frozenset()
        node.frame_tally = measurement.FrameTally()
        reads = []
        batches = iter([records, ()])
        def read(count, **options): reads.append(count); return next(batches)
        node.camera = types.SimpleNamespace(read_frame_records=read)
        output = []
        capture = measurement.MonitorCapture(node.camera, node=node, commit_live=lambda data: output.append(data))
        with mock.patch.object(measurement, "validate_batch", return_value={"next": 5, "group_ends": [1, 3]}) as validate, \
             mock.patch.object(measurement, "_monitor_cycle_output", side_effect=lambda node, cycle, revision: tuple(r.source_ordinal for r in cycle)):
            self.assertIs(capture.poll(), records[-1])
            self.assertIsNone(capture.poll())
        self.assertEqual(reads, [16, 16])
        self.assertEqual(validate.call_count, 1, "neither per-record grouping nor empty polls issue a service call")
        self.assertEqual([data["frames"] for data in output], [(0, 1), (2, 3)])
        self.assertEqual([r.source_ordinal for r in capture._pending_records], [4])

    def test_the_receive_buffer_is_the_memory_budget_or_the_frame_cap_whichever_is_fewer(self):
        import numpy as np
        from zlc_atom.devices.camera.contract import CameraWorkingPoint
        from zlc_atom.nodes.camera import measurement

        def count(shape, dtype, *, repeat=0, frames_per_cycle=1):
            node = object.__new__(measurement.CameraMeasurementNode)
            node._request = types.SimpleNamespace(repeat=repeat, frames_per_cycle=frames_per_cycle)
            point = CameraWorkingPoint(
                acquisition_mode="FREE_RUNNING", frame_shape_yx=shape, sensor_shape_yx=(4096, 4096),
                roi_origin_yx=(0, 0), roi_shape_yx=shape, binning_yx=(1, 1), dtype=np.dtype(dtype),
                count_unit="count", exposure_seconds=1e-3, required_external_trigger_interval_seconds=None,
                external_trigger_integration_start_offset_seconds=None, gain=1.0, readout_mode="test")
            return node._buffer_frame_count(point)

        # The lab's 2x1 ROI: the frame cap, not 128 MiB of 2-byte frames (millions of buffers, a 76 s arm).
        self.assertEqual(count((1, 2), "uint8"), 2000)
        # A large frame meets the memory budget first: two 32 MiB frames per 128 MiB (ring and FIFO each).
        self.assertEqual(count((4096, 4096), "uint16"), 2)
        # At least one whole cycle, and no more than a finite run takes.
        self.assertEqual(count((1, 2), "uint8", frames_per_cycle=2500), 2500)
        self.assertEqual(count((1, 2), "uint8", repeat=3, frames_per_cycle=2), 6)
        with self.assertRaisesRegex(ValueError, "cannot hold one 3-frame cycle"):
            count((4096, 4096), "uint16", frames_per_cycle=3)

    def test_a_newest_only_monitor_publishes_the_last_complete_cycle_of_each_read(self):
        from zlc_atom.nodes.camera import measurement
        records = [types.SimpleNamespace(source_ordinal=i, frame_stamp=None, camera_stamp=None, timestamp_seconds=None,
                                         timestamp_microseconds=None, host_received_at_ns=0) for i in range(5)]
        node = object.__new__(measurement.CameraMeasurementNode)
        node._request = types.SimpleNamespace(frames_per_cycle=1, photoelectrons=False, camera_key="camera")
        node._actual_working_point = types.SimpleNamespace(electrons_per_count=None)
        node._record_received = None
        node._next_record_ordinal = 0
        node._capture_group_ends = frozenset()
        node.frame_tally = measurement.FrameTally()
        batches = iter([records[:4], records[4:]])
        node.camera = types.SimpleNamespace(read_frame_records=lambda count, **options: next(batches))
        output = []
        capture = measurement.MonitorCapture(node.camera, node=node, commit_live=output.append, newest_only=True)
        with mock.patch.object(measurement, "validate_batch",
                               side_effect=[{"next": 4, "group_ends": [0, 1, 2, 3]}, {"next": 5, "group_ends": [4]}]),              mock.patch.object(measurement, "_monitor_cycle_output", side_effect=lambda node, cycle, revision: tuple(r.source_ordinal for r in cycle)):
            self.assertIs(capture.poll(), records[3])
            self.assertTrue(capture.emptied, "four frames where sixteen could be read: the host's queue was emptied")
            self.assertIs(capture.poll(), records[4])
        self.assertEqual([data["frames"] for data in output], [(3,), (4,)])

    def test_the_frames_a_measurement_reads_are_said_as_one_line_not_one_each(self):
        from zlc_atom.nodes.camera import measurement
        records = [types.SimpleNamespace(source_ordinal=i, timestamp_seconds=10 + i // 1000, timestamp_microseconds=i % 1000 * 1000,
                                         host_received_at_ns=i * 1_000_000 + (5_000_000 if i >= 500 else 0)) for i in range(1000)]
        tally = measurement.FrameTally()
        with mock.patch.object(measurement.journal, "note") as note:
            for start in range(0, 1000, 100):
                tally.take(records[start:start + 100], full=start < 300, cycle_ends=frozenset(range(1, 1000, 2)))
                tally.say("camera")
            self.assertEqual(note.call_count, 0, "within its period nothing is said")
            tally.say("camera", now=True)
            tally.say("camera", now=True)
        self.assertEqual(note.call_count, 1, "a thousand frames are one line, and said once")
        args, facts = note.call_args
        self.assertEqual(args, ("camera", "frames"))
        self.assertEqual((facts["frames"], facts["ordinals"], facts["cycle_ends"], facts["reads"], facts["full_reads"]), (1000, [0, 999], 500, 10, 3))
        self.assertAlmostEqual(facts["camera_seconds"], .999)
        self.assertAlmostEqual(facts["longest_gap_ms"], 6.0)
        # A camera that does not stamp its frames has no time of its own to say.
        with mock.patch.object(measurement.journal, "note") as note:
            tally.take([types.SimpleNamespace(source_ordinal=0, timestamp_seconds=None, host_received_at_ns=1)], full=False, cycle_ends=frozenset())
            tally.say("camera", now=True)
        self.assertNotIn("camera_seconds", note.call_args[1])

    def test_native_groups_and_terminal_evidence_distinguish_complete_and_partial_cycles(self):
        validate_group([4, 5], start=4, size=2)
        with self.assertRaises(RuntimeError): validate_group([4, 6], start=4, size=2)
        terminal = types.SimpleNamespace(produced_count=5, source_stopped=True, joined=True)
        with self.assertRaises(RuntimeError): terminal_evidence(terminal, expected=4)
        proof = terminal_evidence(terminal, expected=4, stopped=True, group_size=2)
        self.assertEqual((proof["complete_groups"], proof["partial_records"]), (2, 1))
        first = validate_batch([0], expected_start=0, group_size=2)
        self.assertEqual(first, {"next": 1, "group_ends": []})
        second = validate_batch([1, 2, 3], expected_start=first["next"], group_size=2)
        self.assertEqual(second, {"next": 4, "group_ends": [1, 3]})

if __name__ == "__main__": unittest.main()
