"""Exercise the waveguide task with a camera whose fixed spots respond to the current RF tone."""
import json
from pathlib import Path
from dataclasses import replace
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.nodes.waveguide_frequency_calibration.logic_node import LOGIC_NODE
from zlc_atom.nodes.waveguide_frequency_calibration.task import ScanSettings, WaveguideFrequencyCalibration
from zlc_plugin.figures import figure_request


class Card:
    def __init__(self):
        self.frequency = 99
        self.scan = None
        self.frequencies = []

    def begin_tone_scan(self, awg, tone, amplitude):
        assert (awg, tone, amplitude) == (1, 3, 240) and self.scan is None
        self.scan = "session"
        return self.scan

    def set_scan_frequency(self, session, frequency):
        assert session == self.scan
        self.frequency = frequency
        self.frequencies.append(frequency)

    def end_tone_scan(self, session):
        assert self.scan == session
        self.scan = None
        self.frequency = 99


class Camera:
    timeout = 1

    def __init__(self, card):
        self.card = card
        self.active = False
        self.fail_at = None
        self.flat = False
        self.resonances = (133, 177)
        self.width_hz = 8.
        self.point = SimpleNamespace(frame_shape_yx=(42, 58), sensor_shape_yx=(160, 160), roi_origin_yx=(6, 10), binning_yx=(2, 2),
                                     exposure_seconds=0.010, count_unit="count", acquisition_mode="FREE_RUNNING")
        yy, xx = np.indices(self.point.frame_shape_yx)
        self.spots = [np.exp(-((yy - y)**2 + (xx - x)**2) / 4) for x, y in ((12, 10), (38, 25))]

    def working_point(self):
        return self.point

    def arm(self, frames, *, source_group_sizes, buffer_frame_count, timeout):
        assert not self.active and frames is None and source_group_sizes is None
        self.active = True
        self.armed_at = self.card.frequency

    def read_frame_records(self, count, *, timeout, exact):
        assert self.active and self.armed_at == self.card.frequency and count == 1 and exact
        if self.card.frequency == self.fail_at:
            raise TimeoutError("Camera read timed out")
        image = np.full(self.point.frame_shape_yx, 200.)
        image[28, 45] = 2000.  # A brighter static pixel has no frequency contrast.
        if not self.flat:
            for center, shape in zip(self.resonances, self.spots, strict=True):
                image += 400 * np.exp(-((self.armed_at - center) / self.width_hz)**2) * shape
        return [SimpleNamespace(image=image.astype(np.uint16))]

    def finish_record_capture(self):
        assert self.active
        self.active = False
        return SimpleNamespace(joined=True, source_stopped=True)


class Context:
    generation = "test-waveguides"
    instance_id = "waveguide_test"

    def __init__(self, directory, card):
        self.run_directory = directory
        self.card = card
        self.stop = False
        self.plots = {}
        self.artifacts = self

    def report_progress(self, message, **position):
        pass

    def record_devices(self, *, wait):
        assert self.card.scan is None

    def set_run_record(self, facts):
        self.record = facts

    def cancel_requested(self):
        return self.stop

    def seal_terminal(self):
        assert self.card.scan is None

    def commit_live(self, outputs):
        self.outputs = outputs

    def register_artifact(self, *args, **kwargs):
        pass

    def write_json(self, path, document, **options):
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def save_figure(self, path, *, plot_input, spec, source):
        self.plots[path.stem] = figure_request(path, plot_input=plot_input, spec=spec, source=source,
                                              parameters={}, size="4x4", lineage=None, image=False, configuration={})
        return None, path.with_suffix(".npz")


class CalibrationTaskTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.card = Card()
        self.camera = Camera(self.card)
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
        self.assertFalse(self.camera.active)

    def test_flat_field_has_no_sites(self):
        self.camera.flat = True
        result = self.task.execute(self.context)
        self.assertEqual(result["sites_detected"], 0)
        self.assertEqual(set(self.context.plots), {"discovery"})
        commanded = sorted(self.card.frequencies)
        self.assertEqual((commanded[0], commanded[-1]), (100, 190))
        self.assertLessEqual(max(np.diff(commanded)), 3)
        self.assertEqual(self.card.frequency, 99)

    def test_unilluminated_initial_grid_interleaves_to_discover_narrow_resonances(self):
        self.camera.width_hz = .4
        self.camera.resonances = (132, 177)  # both dark at every multiple of five
        result = self.task.execute(self.context)
        found = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertEqual([row["measured_peak_hz"] for row in found], [132, 177])

    def test_mapped_sensor_area_crops_fresh_images_and_keeps_sensor_coordinates(self):
        from zlc_plugin.host import declared_selection_patch
        selection = {"plot_kind": "image", "selector_kind": "area", "ranges": [
            {"axis": "camera.frames.cell.1.spatial-x", "lower": 21., "upper": 52.},
            {"axis": "camera.frames.cell.0.spatial-y", "lower": 13., "upper": 48.}]}
        patch = declared_selection_patch(LOGIC_NODE, {"selection": selection, "draft": {}, "context": {
            "run_record": {"sensor_shape_yx": (160, 160), "binning_yx": (2, 2)}}})
        self.assertEqual(patch, {"roi_x": 21, "roi_y": 13, "roi_width": 33, "roi_height": 37})
        self.task.settings = replace(self.settings, **patch, stop_mode="intensity", intensity_tolerance_percent=2.)
        result = self.task.execute(self.context)
        row, = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertTrue(row["converged"])
        self.assertLessEqual(row["loss_bound_percent"], 2.)
        self.assertAlmostEqual(row["sensor_x_px"], 34, delta=.1)
        self.assertAlmostEqual(row["sensor_y_px"], 26, delta=.1)
        self.assertEqual(self.context.record["roi_origin_yx"], [14, 22])
        image = self.context.plots["discovery"]
        self.assertEqual(image["data"]["data"]["values"].shape, (1, 1, 18, 16))
        self.assertEqual(self.card.frequency, 99)

    def test_roi_outside_current_camera_frame_does_not_start_the_card(self):
        self.task.settings = replace(self.settings, roi_x=149, roi_y=145, roi_width=10, roi_height=10)
        with self.assertRaisesRegex(ValueError, "analysis ROI"):
            self.task.execute(self.context)
        self.assertEqual(self.card.frequencies, [])

    def test_overlapping_windows_share_exposures_and_flag_close_peaks(self):
        self.camera.resonances = (131, 138)
        result = self.task.execute(self.context)
        rows = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertEqual([row["measured_peak_hz"] for row in rows], list(self.camera.resonances))
        for row in rows:
            self.assertIn("minimum spacing", " ".join(row["review"]))
        self.assertFalse(any(row["converged"] for row in rows))

    def test_camera_timeout_restores_both_devices(self):
        self.camera.fail_at = 130
        with self.assertRaisesRegex(TimeoutError, "Camera read"):
            self.task.execute(self.context)
        self.assertFalse(self.camera.active)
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

    def test_external_only_camera_refused_and_restored(self):
        self.camera.point.acquisition_mode = "EXTERNAL_TRIGGERED"
        with self.assertRaisesRegex(ValueError, "free-running"):
            self.task.execute(self.context)
        self.assertEqual(self.card.frequencies, [100])
        self.assertFalse(self.camera.active)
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
        self.assertFalse(self.camera.active)
        self.assertEqual(self.card.frequency, 99)
        self.assertEqual(self.context.plots, {})


class CameraQualityRows(unittest.TestCase):
    def test_two_spectral_peaks_at_one_optical_centre_do_not_get_two_site_assignments(self):
        card = Card()
        camera = Camera(card)
        camera.point.sensor_shape_yx = (200, 200)
        camera.spots[1] = camera.spots[0]
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=32, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        with TemporaryDirectory() as tmp:
            task = WaveguideFrequencyCalibration(card, "card1", camera, "cam1", settings)
            result = task.execute(Context(Path(tmp), card))
            feature, = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertFalse(feature["converged"])
        self.assertIsNone(feature["measured_peak_hz"])
        self.assertIn("Unresolved spatial centre", " ".join(feature["review"]))
        self.assertNotIn("loss_bound_percent", feature)

    def test_clipped_and_unclipped_neighbour_receive_independent_tolerance_results(self):
        class Mono8(Camera):
            def read_frame_records(self, count, *, timeout, exact):
                assert self.active and self.armed_at == self.card.frequency and count == 1 and exact
                image = np.full(self.point.frame_shape_yx, 20.)
                for center, peak, shape in zip(self.resonances, (350., 120.), self.spots, strict=True):
                    image += peak * np.exp(-((self.armed_at - center) / 8)**2) * shape
                image[2, 2] = 255  # static full-scale reflection outside either core
                return [SimpleNamespace(image=np.clip(image, 0, 255).astype(np.uint8))]

        card = Card()
        camera = Mono8(card)
        camera.point.sensor_shape_yx = (200, 200)
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=32, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        with TemporaryDirectory() as tmp:
            task = WaveguideFrequencyCalibration(card, "card1", camera, "cam1", settings)
            result = task.execute(Context(Path(tmp), card))
            clipped, healthy = json.loads(Path(result["artifact_path"]).read_text())["sites"]
        self.assertFalse(clipped["converged"])
        self.assertIn("saturation", " ".join(clipped["review"]).lower())
        self.assertTrue(healthy["converged"], healthy["review"])
        self.assertNotIn("saturation", " ".join(healthy["review"]).lower())


if __name__ == "__main__":
    unittest.main()
