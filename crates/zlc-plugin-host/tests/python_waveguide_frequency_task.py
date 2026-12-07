"""Exercise the waveguide task with a free-running virtual camera whose fixed spots respond to the current RF tone.

The camera is acquired as every camera task acquires it (``CameraMeasurementNode``): its ordinal checks and
terminal evidence are the native capture rules, so the plugin services executable must be reachable
(``ZLC_NATIVE_EXECUTABLE`` or a built ``zlc-desktop.exe``).
"""
import json
from pathlib import Path
from dataclasses import replace
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.devices.camera import contract
from zlc_atom.devices.simulation.camera.adapter import VirtualCamera, VirtualCameraConfig
from zlc_atom.nodes.waveguide_frequency_calibration.logic_node import LOGIC_NODE, SCHEMA
from zlc_atom.nodes.waveguide_frequency_calibration.task import ScanSettings, WaveguideFrequencyCalibration
from zlc_plugin.context import RunStatement
from zlc_plugin.figures import figure_request

SENSOR = (160, 160)


class Card:
    def __init__(self):
        self.frequency = 99
        self.scan = None
        self.frequencies = []
        #: (monotonic time just after the change, frequency) of every change, the first being the idle one.
        self.history = [(float("-inf"), self.frequency)]

    def begin_tone_scan(self, awg, tone, amplitude):
        assert (awg, tone, amplitude) == (1, 3, 240) and self.scan is None
        self.scan = "session"
        return self.scan

    def set_scan_frequency(self, session, frequency):
        assert session == self.scan
        self.frequency = frequency
        self.history.append((time.monotonic(), frequency))
        self.frequencies.append(frequency)

    def at(self, moment):
        """The frequency the card played at this moment."""
        return [frequency for changed, frequency in self.history if changed <= moment][-1]

    def end_tone_scan(self, session):
        assert self.scan == session
        self.scan = None
        self.frequency = 99


class Facet:
    """The waveguide output facet in sensor pixels: fixed spots, each bright near its own resonance."""

    def __init__(self, card):
        self.card = card
        self.fail_at = None
        self.flat = False
        self.background = 200.
        self.read_noise = 0.
        self.peaks = (400., 400.)
        self.resonances = (133, 177)
        self.width_hz = 8.
        self.centres = [(34, 26), (86, 56)]
        self.static = (100, 62)  # a brighter static pixel has no frequency contrast
        self.rng = np.random.default_rng(7)
        #: When each frame (by ordinal) was rendered: its exposure had ended, and the camera starts the
        #: next one's only after this render returns and the frame is queued.
        self.ended = []

    def __call__(self, exposure, roi):
        x, y, width, height = roi
        frequency = self.card.frequency
        if frequency == self.fail_at:
            raise TimeoutError("Camera read timed out")
        yy, xx = np.mgrid[y:y + height, x:x + width]
        image = np.full((height, width), self.background)
        image[(yy == self.static[1]) & (xx == self.static[0])] += 1800.
        if not self.flat:
            for (cx, cy), centre, peak in zip(self.centres, self.resonances, self.peaks, strict=True):
                image += peak * np.exp(-((frequency - centre) / self.width_hz)**2) * np.exp(-((yy - cy)**2 + (xx - cx)**2) / 4)
        if self.read_noise:
            image += self.rng.normal(0., self.read_noise, image.shape)
        image = np.rint(image).astype(np.int64)
        self.ended.append(time.monotonic())
        return image


def camera(card, *, free_running=True, dtype="<u2"):
    facet = Facet(card)
    device = VirtualCamera(VirtualCameraConfig(frame_shape_yx=SENSOR, exposure_seconds=1e-3, frame_dtype=dtype),
                           frame_source=facet, free_running=free_running)
    device.facet = facet
    return device


class Context:
    generation = "test-waveguides"
    instance_id = "waveguide_test"

    def __init__(self, directory, card):
        self.run_directory = directory
        self.card = card
        self.stop = False
        self.plots = {}
        self.artifacts = self
        self.commits = []
        # What run.begin states, by the host's own rule.
        self.statement = RunStatement()

    @property
    def record(self):
        return self.statement.record

    @property
    def declared(self):
        return self.statement.outputs

    def report_progress(self, message, **position):
        pass

    def record_devices(self, *, wait):
        assert self.card.scan is None

    def set_run_record(self, facts):
        return self.statement.set_record(facts)

    def declare_output(self, name, schema, *, storage="latest"):
        self.statement.declare(name, (schema, storage))

    def cancel_requested(self):
        return self.stop

    def seal_terminal(self):
        assert self.card.scan is None

    def commit_live(self, outputs):
        for name, output in outputs.items():
            self.statement.committing(name, (output.snapshot.block.schema, "latest"))
        self.statement.begun = True
        self.commits.append(outputs)

    def committed(self, name):
        return [outputs[name] for outputs in self.commits if name in outputs]

    def register_artifact(self, *args, **kwargs):
        pass

    def write_json(self, path, document, **options):
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def save_figure(self, path, *, plot_input, spec, source):
        self.plots[path.stem] = figure_request(path, plot_input=plot_input, spec=spec, source=source,
                                              parameters={}, size="4x4", lineage=None, image=False, configuration={})
        return None, path.with_suffix(".npz")


def values(output):
    return np.asarray(output.snapshot.block.as_segment()[0])


class Rested(unittest.TestCase):
    def setUp(self):
        # Each exposure arms the camera again; the rest between captures is the camera's, not this test's.
        patch = mock.patch.object(contract, "CAPTURE_REST_SECONDS", 0.0)
        patch.start()
        self.addCleanup(patch.stop)


class CalibrationTaskTest(Rested):
    def setUp(self):
        super().setUp()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.card = Card()
        self.camera = camera(self.card)
        self.addCleanup(self.camera.close)
        self.context = Context(Path(directory.name), self.card)
        self.settings = ScanSettings(100, 190, 40, 1, 3, 240, 0., 6, 5., 2, stop_mode="frequency", frequency_tolerance_hz=1)
        self.task = WaveguideFrequencyCalibration(self.card, "card1", self.camera, "cam1", self.settings)

    def test_measure_unknown_spots_and_review(self):
        self.assertEqual(LOGIC_NODE.api_name, "waveguide_frequency_calibration")
        result = self.task.execute(self.context)
        self.assertEqual(result["sites_detected"], 2)
        document = json.loads(Path(result["artifact_path"]).read_text())
        self.assertEqual([s["measured_peak_hz"] for s in document["sites"]], [133, 177])
        np.testing.assert_allclose([(s["sensor_x_px"], s["sensor_y_px"]) for s in document["sites"]], [(34, 26), (86, 56)], atol=0.1)
        self.assertFalse(any(s["review"] for s in document["sites"]))
        self.assertEqual(set(self.context.plots), {"discovery", "coarse", "site_1_fine", "site_2_fine"})
        self.assertEqual(self.context.plots["discovery"]["overlay"]["labels"], ["1", "2"])
        self.assertGreater(self.context.plots["site_1_fine"]["data"]["data"]["values"].shape[1], 2)
        self.assertGreater(self.context.plots["site_1_fine"]["data"]["data"]["values"].shape[0], 1)
        self.assertEqual(self.card.frequency, 99)
        self.assertFalse(self.camera.capture_state())

    def test_every_exposure_is_live_and_the_response_image_grows_during_the_sweep(self):
        self.task.execute(self.context)
        frames = self.context.committed("frames")
        # The camera's monitor, armed again after each commanded frequency, publishes every frame it takes:
        # one stream, its revisions running on across the arms.
        self.assertGreaterEqual(len(frames), len(self.card.frequencies))
        self.assertEqual([frame.snapshot.ref.revision.value for frame in frames], list(range(1, len(frames) + 1)))
        self.assertEqual(values(frames[0]).shape, (1, 1, *SENSOR))
        responses = self.context.committed("response_image")
        self.assertGreater(len(responses), 2)
        # The image published at the end of the sweep is the last one published during it.
        self.assertTrue(np.array_equal(values(responses[-1]), self.context.plots["discovery"]["data"]["data"]["values"]))
        self.assertLess(np.ptp(values(responses[0])), np.ptp(values(responses[-1])))
        self.assertIn("coarse_curves", self.context.declared)
        self.assertEqual(len(self.context.committed("coarse_curves")), 1)
        # The camera's own run record, with the scan's settings beside its parameters.
        record = self.context.record
        self.assertEqual(record["named_devices"], {"camera": "cam1", "addressing": "card1"})
        self.assertEqual(record["device_snapshots"]["camera"]["acquisition_mode"], "FREE_RUNNING")
        self.assertEqual((record["parameters"]["start_hz"], record["parameters"]["awg"]), (100, 1))
        self.assertFalse(record["parameters"]["photoelectrons"])

    def test_frames_delivered_before_or_during_a_change_are_never_used(self):
        # The camera runs free through the sweep; each frame is rendered with the frequency the card plays
        # when its exposure ends, and the one before it ended when this one's exposure began.
        taken = []
        choose = WaveguideFrequencyCalibration._frame_after_change
        def recorded(context, capture, settle_seconds, timeout):
            record = choose(context, capture, settle_seconds, timeout)
            taken.append((record.source_ordinal, self.card.frequency, self.card.history[-1][0]))
            return record
        with mock.patch.object(WaveguideFrequencyCalibration, "_frame_after_change", staticmethod(recorded)):
            self.task.execute(self.context)
        ended = self.camera.facet.ended
        self.assertEqual(len(taken), len(self.card.frequencies))
        for ordinal, frequency, changed in taken:
            began = ended[ordinal - 1]
            self.assertGreaterEqual(began, changed, f"frame {ordinal} began exposing before the change")
            self.assertEqual(self.card.at(began), frequency)
        # Frames from before a change were taken by the camera and published live -- just never used.
        published = {frame.snapshot.ref.revision.value for frame in self.context.committed("frames")}
        stale = [ordinal for ordinal in range(1, len(ended)) if ordinal + 1 in published
                 and any(changed > ended[ordinal - 1] and changed <= ended[ordinal] for changed, _ in self.card.history[1:])]
        self.assertTrue(stale, "the sweep must have seen frames exposed across a change")

    def test_output_defaults_to_awg1(self):
        self.assertEqual(next(field for field in SCHEMA.fields if field.name == "awg").default, 1)

    def test_flat_field_has_no_sites(self):
        self.camera.facet.flat = True
        result = self.task.execute(self.context)
        self.assertEqual(result["sites_detected"], 0)
        self.assertEqual(set(self.context.plots), {"discovery"})
        commanded = sorted(self.card.frequencies)
        self.assertEqual((commanded[0], commanded[-1]), (100, 190))
        self.assertLessEqual(max(np.diff(commanded)), 3)
        self.assertEqual(self.card.frequency, 99)

    def test_unilluminated_initial_grid_interleaves_to_discover_narrow_resonances(self):
        self.camera.facet.width_hz = .4
        self.camera.facet.resonances = (132, 177)  # both dark at every multiple of five
        result = self.task.execute(self.context)
        found = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertEqual([row["measured_peak_hz"] for row in found], [132, 177])

    def test_area_drawn_on_the_frames_sets_the_camera_roi_and_keeps_sensor_coordinates(self):
        from zlc_plugin.host import declared_selection_patch
        selection = {"plot_kind": "image", "selector_kind": "area", "ranges": [
            {"axis": "waveguide_test.frames.cell.1.spatial-x", "lower": 21., "upper": 52.},
            {"axis": "waveguide_test.frames.cell.0.spatial-y", "lower": 13., "upper": 48.}]}
        # The selection context the core gives: the run's one camera snapshot spread at the top.
        patch = declared_selection_patch(LOGIC_NODE, {"selection": selection, "draft": {}, "context": {
            "sensor_shape_yx": list(SENSOR), "binning_yx": [1, 1]}})
        self.assertEqual(patch, {"roi_x": 21, "roi_y": 13, "roi_width": 32, "roi_height": 36})
        self.task.settings = replace(self.settings, **patch, stop_mode="intensity", intensity_tolerance_percent=2.)
        result = self.task.execute(self.context)
        row, = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertTrue(row["converged"])
        self.assertLessEqual(row["loss_bound_percent"], 2.)
        self.assertAlmostEqual(row["sensor_x_px"], 34, delta=.1)
        self.assertAlmostEqual(row["sensor_y_px"], 26, delta=.1)
        point = self.camera.working_point()
        self.assertEqual(self.context.record["device_snapshots"]["camera"]["roi_origin_yx"], list(point.roi_origin_yx))
        self.assertEqual(values(self.context.committed("frames")[0]).shape, (1, 1, *point.frame_shape_yx))
        self.assertEqual(self.context.plots["discovery"]["data"]["data"]["values"].shape, (1, 1, *point.frame_shape_yx))
        self.assertEqual(self.card.frequency, 99)

    def test_roi_too_small_for_a_spot_is_refused_before_any_frame(self):
        self.task.settings = replace(self.settings, roi_x=40, roi_y=40, roi_width=4, roi_height=4)
        with self.assertRaisesRegex(ValueError, "camera ROI"):
            self.task.execute(self.context)
        # Known once the camera is armed, before the card is started.
        self.assertEqual(self.card.frequencies, [])
        self.assertEqual(self.context.commits, [])
        self.assertFalse(self.camera.capture_state())
        self.assertEqual(self.card.frequency, 99)

    def test_overlapping_windows_share_exposures_and_flag_close_peaks(self):
        self.camera.facet.resonances = (131, 138)
        result = self.task.execute(self.context)
        rows = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertEqual([row["measured_peak_hz"] for row in rows], list(self.camera.facet.resonances))
        for row in rows:
            self.assertIn("minimum spacing", " ".join(row["review"]))
        self.assertFalse(any(row["converged"] for row in rows))

    def test_camera_failure_restores_both_devices(self):
        self.camera.facet.fail_at = 130
        # The camera says it failed, and what failed.
        with self.assertRaisesRegex(RuntimeError, "virtual camera failed.*Camera read timed out"):
            self.task.execute(self.context)
        self.assertFalse(self.camera.capture_state())
        self.assertEqual(self.card.frequency, 99)
        self.assertEqual(self.context.plots, {})

    def test_measured_map_survives_a_figure_failure(self):
        def fail_render(*args, **kwargs):
            raise RuntimeError("Figure renderer unavailable")
        self.context.save_figure = fail_render
        with self.assertRaisesRegex(RuntimeError, "renderer unavailable"):
            self.task.execute(self.context)
        document = json.loads((self.context.run_directory / "waveguide_map.json").read_text())
        self.assertEqual([row["measured_peak_hz"] for row in document["sites"]], [133, 177])
        self.assertEqual(self.card.frequency, 99)

    def test_stop_during_fine_scan_restores_both_devices(self):
        stopped_at = []
        def stop_after_first_fine(message, **position):
            if message.startswith("Refining spot"):
                stopped_at.append(len(self.card.frequencies))
                self.context.stop = True
        self.context.report_progress = stop_after_first_fine
        with self.assertRaises(RuntimeError):
            self.task.execute(self.context)
        self.assertEqual(stopped_at, [len(self.card.frequencies)])
        self.assertFalse(self.camera.capture_state())
        self.assertEqual(self.card.frequency, 99)
        self.assertEqual(self.context.plots, {})

    def test_stop_during_spot_location_ends_the_run_at_once(self):
        stopped = []
        def stop_while_locating(message, **position):
            if message.startswith("Locating spots") and not stopped:
                stopped.append(time.monotonic())
                self.context.stop = True
        self.context.report_progress = stop_while_locating
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.task.execute(self.context)
        self.assertLess(time.monotonic() - stopped[0], 1.)
        self.assertEqual(self.card.frequency, 99)
        self.assertEqual(self.context.plots, {})


class ExternalOnlyCamera(Rested):
    def test_external_only_camera_refused_and_restored(self):
        card = Card()
        device = camera(card, free_running=False)
        self.addCleanup(device.close)
        settings = ScanSettings(100, 190, 40, 1, 3, 240, 0., 6, 5., 2, stop_mode="frequency", frequency_tolerance_hz=1)
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "free-running"):
                WaveguideFrequencyCalibration(card, "card1", device, "cam1", settings).execute(Context(Path(tmp), card))
        self.assertEqual(card.frequencies, [])
        self.assertFalse(device.capture_state())
        self.assertEqual(card.frequency, 99)


class CameraQualityRows(Rested):
    def run_task(self, device, card, settings):
        with TemporaryDirectory() as tmp:
            context = Context(Path(tmp), card)
            task = WaveguideFrequencyCalibration(card, "card1", device, "cam1", settings)
            result = task.execute(context)
            return json.loads(Path(result["artifact_path"]).read_text())

    def test_two_spectral_peaks_at_one_optical_centre_do_not_get_two_site_assignments(self):
        card = Card()
        device = camera(card)
        self.addCleanup(device.close)
        device.facet.centres[1] = device.facet.centres[0]
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=32, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        feature, = self.run_task(device, card, settings)["sites"]
        self.assertFalse(feature["converged"])
        self.assertIsNone(feature["measured_peak_hz"])
        self.assertIn("Unresolved spatial centre", " ".join(feature["review"]))
        self.assertNotIn("loss_bound_percent", feature)

    def test_clipped_and_unclipped_neighbour_receive_independent_tolerance_results(self):
        card = Card()
        device = camera(card, dtype="|u1")
        self.addCleanup(device.close)
        facet = device.facet
        facet.background, facet.peaks = 20., (350., 120.)
        facet.static = (4, 4)  # static full-scale reflection outside either core
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=32, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        clipped, healthy = self.run_task(device, card, settings)["sites"]
        self.assertFalse(clipped["converged"])
        self.assertIn("saturation", " ".join(clipped["review"]).lower())
        self.assertTrue(healthy["converged"], healthy["review"])
        self.assertNotIn("saturation", " ".join(healthy["review"]).lower())

    def test_black_level_at_zero_finds_the_real_spots_quickly_and_says_the_background_is_clipped(self):
        # A Mono8 camera whose black level sits at 0: more than half the field reads 0, the read noise is
        # under one count, and three waveguides brighten at their own frequencies.
        card = Card()
        device = camera(card, dtype="|u1")
        self.addCleanup(device.close)
        facet = device.facet
        facet.background, facet.read_noise, facet.static = 0., .6, (4, 4)
        facet.centres = [(34, 26), (86, 56), (120, 110)]
        facet.resonances, facet.peaks = (120, 150, 180), (60., 60., 60.)
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=20, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        started = time.monotonic()
        document = self.run_task(device, card, settings)
        self.assertLess(time.monotonic() - started, 20.)
        np.testing.assert_allclose([(s["sensor_x_px"], s["sensor_y_px"]) for s in document["sites"]],
                                   facet.centres, atol=.3)
        self.assertEqual([s["measured_peak_hz"] for s in document["sites"]], [120, 150, 180])
        self.assertIn("Black level clips the background", " ".join(document["review"]))


if __name__ == "__main__":
    unittest.main()
