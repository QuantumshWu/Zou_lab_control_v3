"""The simulated site camera takes the board's trigger edges as a sensor does: an edge starts one
exposure, and one that comes before it is over makes no frame."""
import pathlib
import sys
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "science" / "src"))
import zlc_plugin.journal  # noqa: F401 -- as in a plugin process, where the SDK is loaded before any device
from zlc_atom.devices.simulation.camera.adapter import VirtualCamera, VirtualCameraConfig
from zlc_atom.devices.simulation.world import SimulationWorld, SimulationWorldConfig

CLOCK_HZ = 1e6
EXPOSURE_SECONDS = 0.02


def run(*edges, seconds):
    """One played run of the board: a camera trigger at each of these seconds."""

    ticks = [round(edge * CLOCK_HZ) for edge in edges]
    return {"clock_hz": CLOCK_HZ, "duration_ticks": round(seconds * CLOCK_HZ), "buses": [],
            "windows": {"emCCD": [[tick, tick + 1] for tick in ticks]}}


class TriggerEdges(unittest.TestCase):
    #: How much later than the board this computer comes to play each run after the first.
    late = 0.0

    def setUp(self):
        self.world = SimulationWorld(SimulationWorldConfig(seed=0))
        self.camera = VirtualCamera(
            VirtualCameraConfig(frame_shape_yx=self.world.geometry.image_shape_yx, exposure_seconds=EXPOSURE_SECONDS),
            frame_source=lambda exposure, roi: self.world.render_frame(exposure_seconds=exposure, roi_xywh=roi))
        self.world.register_camera(self.camera)

    def frames(self, *runs, wanted=None, waited=EXPOSURE_SECONDS + 0.03):
        """How many frames these runs, played back to back, gave; the capture ends ``waited`` after the last."""

        self.camera.arm(wanted, source_group_sizes=None if wanted is None else (1,) * wanted,
                        buffer_frame_count=16, timeout=1.0)
        begins = 0
        for played in runs:
            self.world.fire(played, begins=begins, started_at=time.monotonic())
            begins += played["duration_ticks"]
            time.sleep(self.late)
        time.sleep(waited)
        return self.camera.finish_record_capture().produced_count

    def test_an_edge_before_the_exposure_is_over_makes_no_frame(self):
        self.assertEqual(self.frames(run(0.001, 0.016, seconds=0.03)), 1)
        self.assertEqual(self.frames(run(0.001, 0.021, seconds=0.03)), 2, "at its very end it is over")

    def test_an_exposure_outlasts_the_run_that_started_it(self):
        # Edges at 1, 15, 29, 43, 57 and 71 ms: every second one comes while the camera exposes.
        self.assertEqual(self.frames(*[run(0.001, seconds=0.014)] * 6), 3)

    def test_a_late_computer_changes_neither_the_frames_nor_their_times(self):
        for late in (0.0, 0.03):
            self.late = late
            # Edges at 1, 25, 41, 65, 81 and 105 ms by the board: each second one 16 ms after the last.
            self.assertEqual(self.frames(*[run(0.001, 0.025, seconds=0.04)] * 3), 4, late)
            records = self.camera.read_frame_records(4, timeout=0.0, exact=True)
            self.assertEqual([(record.timestamp_seconds, record.timestamp_microseconds) for record in records],
                             [(0, 1_000), (0, 25_000), (0, 65_000), (0, 105_000)], late)

    def test_a_full_capture_takes_no_more_edges(self):
        self.assertEqual(self.frames(run(0.001, 0.031, 0.061, seconds=0.07), wanted=2), 2)

    def test_a_capture_that_ends_while_it_exposes_has_no_such_frame(self):
        self.assertEqual(self.frames(run(0.001, seconds=0.002), waited=0.0), 0)


if __name__ == "__main__": unittest.main()
