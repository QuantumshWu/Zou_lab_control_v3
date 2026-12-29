"""A camera measurement that names its trigger lane follows what the board plays: nothing is
published until a pulse plays; each FIRE is a play of its own; a frame at no trigger's time is
dropped; a trigger with no frame leaves its shot published invalid; a pulse with another cycle
size is refused rather than published under the old one. What the board plays reaches the run
as the board tells it (ctx.watch), never asked for again."""
import pathlib
import sys
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.nodes.camera import measurement
from zlc_atom.nodes.camera.alignment import AlignmentError
from zlc_plugin import host
from zlc_plugin.context import RunContext

RISING = (0.82, 1.091, 1.134)
SHOT = 1.154
#: When the camera was armed, on this computer's clock (us).
ARMED = 1_000_000_000


def frame(ordinal, camera_seconds, host_us=None):
    """A frame the camera stamped at ``camera_seconds`` and this computer received then (or at ``host_us``)."""
    micro = round(camera_seconds * 1e6)
    received = ARMED + 2_000_000 + micro if host_us is None else host_us
    return types.SimpleNamespace(source_ordinal=ordinal, frame_stamp=ordinal, camera_stamp=0, timestamp_seconds=micro // 1_000_000,
                                 timestamp_microseconds=micro % 1_000_000, host_received_at_ns=received * 1000)


def answer(revision, state, command_id=None, sent_us=0, points=((RISING, SHOT),), run_repeats=0):
    return {"revision": revision, "state": state, "lane": "ch11", "command_id": command_id, "run_repeats": run_repeats, "scan_repeats": 1,
            "sent_us": sent_us, "points": [{"rising": list(rising), "duration": duration} for rising, duration in points]}


class Bench:
    """A measurement with its camera and board stood in for: frames are handed in batches, the board answers from a script."""

    def __init__(self, repeat=0):
        self.node = node = object.__new__(measurement.CameraMeasurementNode)
        node._request = types.SimpleNamespace(frames_per_cycle=1, photoelectrons=False, camera_key="qcmos", trigger_channel="ch11", repeat=repeat)
        node._actual_working_point = types.SimpleNamespace(electrons_per_count=None, exposure_seconds=0.005)
        node._record_received = None
        node._next_record_ordinal = 0
        node._capture_group_ends = frozenset()
        node.frame_tally = measurement.FrameTally()
        node._aligned_frames = None
        self.batches, self.board, self.published, self.said = [], answer(0, "none"), [], []
        node.camera = types.SimpleNamespace(read_frame_records=lambda count, **options: self.batches.pop(0) if self.batches else ())
        self.capture = measurement.AlignedCapture(node, commit_live=lambda outputs: self.published.append(outputs["frames"]),
                                                  schedule=self.schedule, armed_us=ARMED, say=lambda text: self.said.append(text))

    def schedule(self):
        """The newest answer the board told (the same object until it tells another)."""
        return self.board

    def poll(self, *frames, now_us=0):
        """Read these frames; ``now_us`` is this computer's clock at the read (0: no time has passed)."""
        self.batches.append(tuple(frames))
        with mock.patch.object(measurement, "time_ns", return_value=now_us * 1000),              mock.patch.object(measurement, "validate_batch", side_effect=lambda ordinals, **options: {"next": 0, "group_ends": []}), \
             mock.patch.object(measurement, "_monitor_cycle_output",
                               side_effect=lambda node, cycle, revision, present, record: (tuple(r.source_ordinal for r in cycle), present, record)), \
             mock.patch.object(measurement, "_finite_cycle_output",
                               side_effect=lambda node, cycle, index, present, record: (index, tuple(r.source_ordinal for r in cycle), present)):
            self.capture.poll()


class AlignedCapture(unittest.TestCase):
    def test_nothing_is_published_until_a_pulse_plays_and_each_fire_is_its_own_play(self):
        bench = Bench()
        bench.poll(frame(0, 0.5))
        self.assertEqual((bench.published, bench.capture.dropped), ([], 1), "a frame before any pulse belongs to no shot")
        self.assertIn("no pulse was playing", bench.said[-1])
        # LOAD, then FIRE: the first frame after it is the first trigger; a stray between two triggers is dropped.
        bench.board = answer(1, "loaded")
        bench.poll()
        bench.board = answer(2, "playing", command_id=7, sent_us=ARMED + 1_000_000)
        bench.poll(frame(1, 10 + RISING[0]), frame(2, 10 + RISING[1]), frame(3, 10 + 1.11), frame(4, 10 + RISING[2]))
        self.assertEqual(bench.published, [((1, 2, 4), (True, True, True), None)])
        self.assertEqual((bench.capture.dropped, bench.node._aligned_frames), (2, 3))
        # Nothing told since: the same answer sorts the next frames as before.
        aligned = bench.capture._alignment
        bench.poll()
        self.assertIs(bench.capture._alignment, aligned)
        # The second shot lacks its middle frame: published, with that frame marked invalid.
        bench.poll(frame(5, 10 + SHOT + RISING[0]), frame(6, 10 + SHOT + RISING[2]), frame(7, 10 + 2 * SHOT + RISING[0]))
        self.assertEqual(bench.published[1], ((5, 5, 6), (True, False, True), {"frames_missing": [1]}))
        self.assertEqual(bench.capture.incomplete, 1)
        # Stop and FIRE again: the shot the old play stopped in is no shot; the new play starts at its own first trigger.
        bench.board = answer(4, "playing", command_id=8, sent_us=ARMED + 60_000_000)
        late = ARMED + 61_000_000
        bench.poll(frame(8, 10 + 2 * SHOT + RISING[1], host_us=ARMED + 59_000_000),
                   frame(9, 90 + RISING[0], host_us=late), frame(10, 90 + RISING[1], host_us=late), frame(11, 90 + RISING[2], host_us=late))
        self.assertEqual(len(bench.published), 3)
        self.assertEqual(bench.published[2], ((9, 10, 11), (True, True, True), None))

    def test_the_frames_of_the_shot_a_camera_started_inside_are_journaled_as_dropped(self):
        bench = Bench()
        # The play began before the camera was armed: the alignment finds its place from the frames' spacing.
        bench.board = answer(1, "playing", command_id=1, sent_us=ARMED - 1)
        with mock.patch.object(measurement.journal, "note") as note:
            bench.poll(frame(0, RISING[1]), frame(1, RISING[2]),
                       *(frame(2 + 3 * shot + at, (shot + 1) * SHOT + edge) for shot in range(2) for at, edge in enumerate(RISING)))
        dropped = [call.kwargs for call in note.call_args_list if call.args == ("camera", "frame_dropped")]
        self.assertEqual(dropped, [{"key": "qcmos", "ordinal": ordinal, "reason": "the camera started in the middle of its shot"}
                                   for ordinal in (0, 1)])
        self.assertEqual(bench.capture.dropped, 2)
        self.assertEqual([item[0] for item in bench.published], [(2, 3, 4), (5, 6, 7)])

    def test_a_late_computer_takes_no_frame_for_missing_while_the_board_plays(self):
        bench = Bench()
        bench.board = answer(1, "playing", command_id=1, sent_us=ARMED + 1)
        late = ARMED + round(20 * SHOT * 1e6)
        bench.poll(frame(0, RISING[0]), now_us=ARMED + 2_000_000)
        bench.poll(now_us=late)
        bench.poll(frame(1, RISING[1], host_us=late), frame(2, RISING[2], host_us=late), now_us=late)
        self.assertEqual(bench.published, [((0, 1, 2), (True, True, True), None)])
        self.assertEqual((bench.capture.dropped, bench.capture.incomplete), (0, 0))

    def test_a_plays_last_shot_is_published_without_the_frames_that_never_come(self):
        shot, began = round(SHOT * 1e6), ARMED + 2_000_000
        playing, done = (answer(revision, state, command_id=1, sent_us=ARMED + 1, run_repeats=1) for revision, state in ((1, "playing"), (2, "done")))
        # What the board has told when the shot's first frame is read, and when it is read: the board may be done
        # after the frame, before it, or before this capture heard of the play at all.
        for told, read, over in (([playing], began, began + 3 * shot), ([playing, done], began + 3 * shot, began), ([done], began, began)):
            bench = Bench()
            for bench.board in told:
                bench.poll(now_us=began)
            bench.poll(frame(0, RISING[0], host_us=read), now_us=read)
            bench.board = done
            bench.poll(now_us=over)
            last = max(read, over)
            bench.poll(now_us=last + round(0.9 * shot))
            self.assertEqual(bench.published, [], "its last frames may still be on their way")
            bench.poll(now_us=last + round(1.1 * shot))
            self.assertEqual(bench.published, [((0, 0, 0), (True, False, False), {"frames_missing": [1, 2]})])

    def test_a_pulse_with_another_cycle_size_is_refused(self):
        bench = Bench()
        bench.board = answer(1, "playing", command_id=1, sent_us=ARMED + 1)
        bench.poll(frame(0, RISING[0]), frame(1, RISING[1]), frame(2, RISING[2]))
        bench.board = answer(2, "playing", command_id=2, sent_us=ARMED + 9_000_000, points=(((0.1, 0.2), 1.0),))
        with self.assertRaises(AlignmentError) as refusal:
            bench.poll()
        self.assertIn("restart the measurement", str(refusal.exception))

    def test_a_finite_measurement_ends_with_the_shots_it_asked_for(self):
        bench = Bench(repeat=2)
        bench.board = answer(1, "playing", command_id=1, sent_us=ARMED + 1)
        times = [shot * SHOT + edge for shot in range(3) for edge in RISING]
        bench.poll(*(frame(ordinal, time) for ordinal, time in enumerate(times)))
        self.assertEqual(bench.published, [(0, (0, 1, 2), (True, True, True)), (1, (3, 4, 5), (True, True, True))])
        self.assertTrue(bench.capture.finished)

    def test_a_scan_that_changes_a_shots_length_is_followed_point_by_point(self):
        bench = Bench()
        points = (((0.10, 0.15), 1.0), ((0.10, 0.35), 1.2))
        bench.board = answer(1, "playing", command_id=1, sent_us=ARMED + 1, points=points, run_repeats=1)
        starts = [0.0, 1.0]
        times = [start + edge for start, point in zip(starts, points) for edge in point[0]]
        bench.poll(*(frame(ordinal, time) for ordinal, time in enumerate(times)))
        self.assertEqual([published[0] for published in bench.published], [(0, 1), (2, 3)])


class WatchedSchedule(unittest.TestCase):
    """ctx.watch: answered once, then told each change by the core; the run reads the newest."""

    def setUp(self):
        self.asked = []
        def request(op, params):
            self.asked.append((op, params))
            return self.first
        process = types.SimpleNamespace(request=request)
        self.instance = types.SimpleNamespace(name="camera", process=process, runs={})
        self.run = types.SimpleNamespace(instance=self.instance, run_id="run-1", lock=threading.Lock(), watches={})
        self.instance.runs["run-1"] = self.run
        self.process = types.SimpleNamespace(instances={"camera": self.instance}, arena=None)

    def told(self, value=None, error=None, run="run-1", watch="0"):
        told = {"value": value} if error is None else {"error": error}
        host.Process._event(self.process, {"op": "run.watched", "p": {"instance": "camera", "run": run, "watch": watch, "told": told}})

    def test_the_watch_is_answered_once_then_told_each_change(self):
        self.first = answer(1, "loaded")
        board = RunContext(self.run).watch("pulse_schedule", lane="ch11")
        self.assertEqual(self.asked, [("core", {"instance": "camera", "run": "run-1", "command": "pulse_schedule",
                                                 "params": {"_watch": "0", "lane": "ch11"}})])
        self.assertIs(board.latest, self.first)
        playing = answer(2, "playing", command_id=7, sent_us=ARMED)
        self.told(playing)
        self.told(answer(9, "playing"), run="ended-run")
        self.assertIs(board.latest, playing, "another run's telling is not this watch's")
        self.assertIs(board.latest, playing, "the same answer until something new is told")
        self.told(error={"kind": "refused", "message": "lane ch99 is not a digital lane of this board"})
        with self.assertRaises(RuntimeError) as refusal:
            board.latest
        self.assertIn("ch99", str(refusal.exception))
        self.assertEqual(len(self.asked), 1, "nothing asks the core again")

    def test_a_change_told_before_the_first_answer_arrives_is_the_newer(self):
        playing = answer(2, "playing", command_id=7, sent_us=ARMED)
        def request(op, params):
            self.told(playing)   # the board changed while the answer was on its way
            return answer(1, "loaded")
        self.instance.process.request = request
        board = RunContext(self.run).watch("pulse_schedule", lane="ch11")
        self.assertIs(board.latest, playing)


if __name__ == "__main__": unittest.main()
