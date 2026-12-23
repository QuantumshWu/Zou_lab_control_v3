"""Exercise the waveguide task with a free-running virtual camera whose fixed spots respond to the current RF tone.

The camera is acquired as every camera task acquires it (``CameraMeasurementNode``): its ordinal checks and
terminal evidence are the native capture rules, so the plugin services executable must be reachable
(``ZLC_NATIVE_EXECUTABLE`` or a built ``zlc-desktop.exe``).
"""
import gc
import json
from pathlib import Path
from dataclasses import replace
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_atom.devices.camera import contract
from zlc_atom.devices.simulation.camera.adapter import VirtualCamera, VirtualCameraConfig
from zlc_atom.nodes.camera.measurement import pixel_axes
from zlc_atom.nodes.calibration.task import CalibrationTask
from zlc_data import CoordinateFrameId
from zlc_atom.nodes.waveguide_frequency_calibration.logic_node import LOGIC_NODE, ROI_FROM_DATASET, SCHEMA
from zlc_atom.nodes.waveguide_frequency_calibration.task import ScanSettings, WaveguideFrequencyCalibration
from zlc_plugin.context import RunStatement
from zlc_plugin.figures import figure_request

SENSOR = (160, 160)


class Card:
    def __init__(self):
        self.frequency = 99
        self.amplitude = 240
        self.scan = None
        self.frequencies = []
        #: (monotonic time just after the change, frequency) of every change, the first being the idle one.
        self.history = [(float("-inf"), self.frequency)]

    def begin_tone_scan(self, awg, tone, amplitude):
        assert (awg, tone, amplitude) == (1, 3, 240) and self.scan is None
        self.scan = "session"
        self.amplitude = amplitude
        return self.scan

    def set_scan_frequency(self, session, frequency, amplitude=None):
        assert session == self.scan
        self.frequency = frequency
        if amplitude is not None:
            self.amplitude = amplitude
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
        self.ripples = {}  # spot: a fixed ripple on its line, which no repeat averages away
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
            for spot, ((cx, cy), centre, peak) in enumerate(zip(self.centres, self.resonances, self.peaks, strict=True)):
                line = np.exp(-((frequency - centre) / self.width_hz)**2) + self.ripples.get(spot, 0.) * np.sin(1.7 * frequency)
                # The deflector's diffracted light grows as the square of the tone's amplitude, then saturates.
                drive = np.sin(np.pi / 2 * min(1., self.card.amplitude / 960)) ** 2 / np.sin(np.pi / 8) ** 2
                image += peak * drive * line * np.exp(-((yy - cy)**2 + (xx - cx)**2) / 4)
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
        #: What a stopped or failed run leaves (``RunContext.register_partial_exit_writer``), and the artifacts registered.
        self.exit_writer = None
        self.registered = []
        #: Region datasets by signal (each a function making its read), and every read asked.
        self.datasets = {}
        self.reads = []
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

    def read(self, signal, *, mode="event", width=None):
        self.reads.append((signal, mode))
        return self.datasets[signal]()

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

    def register_artifact(self, name, *args, **kwargs):
        self.registered.append(name)

    def register_partial_exit_writer(self, writer):
        assert self.exit_writer is None
        self.exit_writer = writer

    def ends(self, status, error):
        """The run is over: the host has its task save what it had (``host.Run._exit_writer``)."""
        self.exit_writer(status, error)
        path = self.run_directory / "waveguide_map.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write_json(self, path, document, **options):
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def save_figure(self, path, *, plot_input, spec, source, **configuration):
        self.plots[path.stem] = figure_request(path, plot_input=plot_input, spec=spec, source=source,
                                              parameters={}, size="4x4", lineage=None, image=False,
                                              configuration=configuration)
        return None, path.with_suffix(".npz")


def values(output):
    return np.asarray(output.snapshot.block.as_segment()[0])


class Untouchable:
    """Anything but the named attributes is the dataset's data, which the task must never read."""

    def __init__(self, **allowed):
        self.__dict__.update(allowed)

    def __getattr__(self, name):
        raise AssertionError(f"the region dataset's {name} was read")


def region(origin_yx, shape_yx, *, camera="cam1", binning_yx=(1, 1), frame="sensor_pixel_xy", record=None):
    """A read of a region dataset cut from a camera's frames: its cell axes are the frames' sensor pixels it kept,
    its parent the frames' publication with their run record (``RunContext.read``'s lineage)."""
    point = SimpleNamespace(roi_origin_yx=origin_yx, binning_yx=binning_yx)
    axes = tuple(replace(axis, coordinate_frame=CoordinateFrameId(frame)) if frame != "sensor_pixel_xy" else axis
                 for axis in pixel_axes(point, shape_yx, producer="camera_panel"))
    schema = SimpleNamespace(cell_domain=SimpleNamespace(axes=axes))
    if record is None:
        record = {"named_devices": {"camera": camera}, "device_snapshots": {"camera": {"binning_yx": list(binning_yx)}}}
    return lambda: Untouchable(key={"signal": "@logic/frames_panel/roi_frame"}, metadata={},
                               lineage=({"key": {"signal": "camera_measurement/camera.frames"}, "run_record": record,
                                         "event_record": None},),
                               snapshot=Untouchable(block=Untouchable(schema=schema)))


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
        document = json.loads((self.context.run_directory / "waveguide_map.json").read_text())
        self.assertEqual([s["measured_peak_hz"] for s in document["sites"]], [133, 177])
        np.testing.assert_allclose([(s["sensor_x_px"], s["sensor_y_px"]) for s in document["sites"]], [(34, 26), (86, 56)], atol=0.1)
        self.assertFalse(any(s["review"] for s in document["sites"]))
        self.assertEqual(set(self.context.plots), {"discovery", "coarse", "crosstalk", "site_1_fine", "site_2_fine"})
        # Two lines 44 Hz apart light each other's waveguide by nothing measurable; the diagonal is empty.
        crosstalk = self.context.plots["crosstalk"]["data"]["data"]["values"][0, 0]
        np.testing.assert_allclose(crosstalk, 0., atol=1e-3)
        self.assertEqual(self.context.plots["discovery"]["overlay"]["labels"], ["1", "2"])
        self.assertGreater(self.context.plots["site_1_fine"]["data"]["data"]["values"].shape[1], 2)
        self.assertGreater(self.context.plots["site_1_fine"]["data"]["data"]["values"].shape[0], 1)
        self.assertEqual(self.card.frequency, 99)
        self.assertFalse(self.camera.capture_state())
        # The live preview showed each site's readings and, once fitted, its line, at every fit.
        previews = [values(output) for output in self.context.committed("fine_preview")]
        self.assertGreaterEqual(len(previews), 2, "one at least per site")
        self.assertTrue(np.isfinite(previews[-1]).all())
        self.assertGreater(np.count_nonzero(previews[-1][..., 1]), 10, "the fitted line")
        self.assertGreater(np.count_nonzero(previews[-1][..., 0]), 4, "the readings")

    def test_minimal_crosstalk_sets_a_waveguide_between_two_others_where_their_light_is_least_for_its_own(self):
        facet = self.camera.facet
        facet.centres, facet.peaks, facet.resonances, facet.width_hz = [(34, 26), (86, 56), (40, 110)], (400.,) * 3, (120, 140, 170), 12.
        self.task.settings = replace(self.task.settings, minimum_gap_hz=15, stop_mode="crosstalk", crosstalk_tolerance_percent=10.)
        self.task.execute(self.context)
        rows = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        middle = rows[1]
        self.assertTrue(middle["converged"], middle)
        line = lambda f, centre: np.exp(-((f - centre) / facet.width_hz) ** 2)
        crosstalk = lambda f: max(line(f, 120), line(f, 170)) / line(f, 140)
        # Equal lines: the least is where the two others light equally, 145 Hz, off its own centre.
        self.assertAlmostEqual(middle["measured_peak_hz"], 145, delta=1)
        least = min(crosstalk(f) for f in range(130, 160))
        self.assertLessEqual(100 * (crosstalk(middle["measured_peak_hz"]) / least - 1), middle["crosstalk_excess_bound_percent"])
        self.assertLessEqual(middle["crosstalk_excess_bound_percent"], 10.)

    def test_equalization_raises_the_dimmer_waveguide_to_the_brighter_within_the_spread_and_the_file_holds_it(self):
        from zlc_atom.devices.addressing.store import ConfigStore
        facet = self.camera.facet
        facet.peaks = (400., 100.)  # the second waveguide couples a quarter of the light
        self.task.settings = replace(self.task.settings, equalize=True, equalize_tolerance_percent=5.)
        result = self.task.execute(self.context)
        rows = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        self.assertEqual(rows[0]["amplitude"], 240, "the brightest keeps the test amplitude")
        self.assertGreater(rows[1]["amplitude"], 480, "on the deflector's saturating response, more than twice")

        def light(row, peak, centre):
            drive = np.sin(np.pi / 2 * min(1., row["amplitude"] / 960)) ** 2 / np.sin(np.pi / 8) ** 2
            return peak * drive * np.exp(-((row["measured_peak_hz"] - centre) / facet.width_hz) ** 2)
        first, second = (light(row, peak, centre) for row, peak, centre in zip(rows, facet.peaks, facet.resonances))
        self.assertLessEqual(abs(second / first - 1), .05)
        self.assertFalse(any(row["review"] for row in rows), rows)
        tones = ConfigStore(result["artifact_path"]).load().awgs[1].tones
        self.assertEqual([(tone.idle_mode, tone.idle_custom) for tone in tones],
                         [("custom", row["amplitude"]) for row in rows])
        # Every stage after the coarse sweep plays the dimmer waveguide at about the brighter one's light, and the
        # coarse Figure shows it so too.
        fine = self.context.plots["site_2_fine"]["data"]["data"]["values"]
        self.assertGreater(fine.max(), 2 * facet.peaks[1])
        coarse = self.context.plots["coarse"]["data"]["data"]["values"]
        tops = coarse.reshape(-1, 2).max(axis=0)
        self.assertLessEqual(abs(tops[1] / tops[0] - 1), .1, tops)

    def test_sites_are_numbered_by_frequency(self):
        self.camera.facet.resonances = (177, 133)  # the upper-left waveguide has the higher frequency
        self.task.execute(self.context)
        rows = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        self.assertEqual([(row["site"], row["measured_peak_hz"]) for row in rows], [(1, 133), (2, 177)])
        np.testing.assert_allclose([(row["sensor_x_px"], row["sensor_y_px"]) for row in rows], [(86, 56), (34, 26)], atol=.1)
        self.assertEqual(self.context.plots["discovery"]["overlay"]["labels"], ["1", "2"])

    def test_the_final_file_is_an_addressing_configuration_of_the_confirmed_waveguides(self):
        from zlc_atom.devices.addressing.store import ConfigStore
        result = self.task.execute(self.context)
        path = Path(result["artifact_path"])
        self.assertEqual(path, self.context.run_directory / "final" / "addressing_configuration.json")
        # Read as the addressing Device Control's Open config reads it.
        opened = ConfigStore(path).load()
        self.assertEqual([(tone.index, tone.frequency_hz, tone.label) for tone in opened.awgs[1].tones],
                         [(0, 133, "waveguide 1"), (1, 177, "waveguide 2")])
        # Without equalization every tone is on at the test amplitude.
        self.assertEqual({(tone.idle_mode, tone.idle_custom) for tone in opened.awgs[1].tones},
                         {("custom", self.task.settings.amplitude)})
        self.assertEqual((opened.awgs[0].tones, opened.awgs[1].program, opened.shapes), ((), (), ()))

    def test_a_waveguide_whose_peak_is_unconfirmed_is_a_tone_and_the_map_says_why(self):
        from zlc_atom.devices.addressing.store import ConfigStore
        # The second waveguide's response ripples about its line: no 1 Hz confirmation within the exposure limit.
        self.camera.facet.ripples = {1: .3}
        result = self.task.execute(self.context)
        tones = ConfigStore(result["artifact_path"]).load().awgs[1].tones
        rows = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        self.assertEqual([row["converged"] for row in rows], [True, False])
        self.assertEqual([(tone.index, tone.frequency_hz, tone.label) for tone in tones],
                         [(0, 133, "waveguide 1"), (1, rows[1]["measured_peak_hz"], "waveguide 2")])
        self.assertTrue(rows[1]["review"])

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
        # The coarse curves' size is the sweep's: they are the coarse Figure, never an output of the run.
        self.assertNotIn("coarse_curves", self.context.declared)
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

    def test_the_camera_is_read_while_the_run_is_busy_longer_than_its_buffer_lasts(self):
        # A receive buffer of a few frames lasts a few hundredths of a second at this camera's rate; locating
        # the spots, and every frequency change, take longer than that, and the camera runs free throughout.
        from zlc_atom.nodes.camera.measurement import CameraMeasurementNode
        from zlc_atom.nodes.waveguide_frequency_calibration import task as module
        locate = module.fit_scan_sites
        def slow_locate(*args, **kwargs):
            time.sleep(0.5)
            return locate(*args, **kwargs)
        change = self.card.set_scan_frequency
        def slow_change(*args):
            time.sleep(0.03)
            return change(*args)
        self.card.set_scan_frequency = slow_change
        with mock.patch.object(CameraMeasurementNode, "_buffer_frame_count", lambda node, point: 16), \
                mock.patch.object(module, "fit_scan_sites", slow_locate):
            result = self.task.execute(self.context)
        self.assertEqual(result["sites_detected"], 2)
        self.assertFalse(self.camera.capture_state())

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
        found = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        self.assertEqual([row["measured_peak_hz"] for row in found], [132, 177])

    def test_the_rectangle_of_a_chosen_region_dataset_is_the_camera_roi_and_its_data_is_never_read(self):
        signal = "@logic/frames_panel/roi_frame"
        self.context.datasets[signal] = region((13, 21), (36, 32))
        made = []
        def read(signal, **options):
            made.append(Context.read(self.context, signal, **options))
            return made[-1]
        self.context.read = read
        # Built as a Start builds it: the switch on, the dataset chosen as its input.
        draft = {"amplitude": 240, "start_hz": 100, "stop_hz": 190, "minimum_gap_hz": 40, "tone_index": 3,
                  "settle_seconds": 0., "min_distance_px": 6, "radius_px": 2, ROI_FROM_DATASET: True}
        task = LOGIC_NODE.build(addressing=self.card, addressing_key="card1", camera=self.camera, camera_key="cam1",
                                source_signal=signal, **draft)
        result = task.execute(self.context)
        row, = json.loads((self.context.run_directory / "waveguide_map.json").read_text())["sites"]
        self.assertTrue(row["converged"])
        self.assertAlmostEqual(row["sensor_x_px"], 34, delta=.1)
        self.assertAlmostEqual(row["sensor_y_px"], 26, delta=.1)
        # The camera was asked for the dataset's rectangle, from its first sensor pixel to one past its last
        # (x, y, width, height); it read it on its own ROI grid, which covers it.
        self.assertEqual(self.context.record["parameters"]["roi_xywh"], [21, 13, 32, 36])
        camera = self.context.record["device_snapshots"]["camera"]
        (top, left), (height, width) = camera["roi_origin_yx"], camera["roi_shape_yx"]
        self.assertTrue(top <= 13 and left <= 21 and top + height >= 49 and left + width >= 53, camera)
        self.assertEqual(values(self.context.committed("frames")[0]).shape, (1, 1, height, width))
        # Named once in the run record, where it came from; read once, at the start, and let go.
        self.assertEqual(self.context.record["parameters"]["roi_dataset"], signal)
        self.assertEqual(self.context.reads, [(signal, "event")])
        held = [weakref.ref(read) for read in made]
        made.clear()
        gc.collect()
        self.assertTrue(all(reference() is None for reference in held), "the task keeps the dataset's read")
        # Off, the same choice names nothing: the full sensor, no read, no record of it.
        self.context = Context(self.context.run_directory, self.card)
        self.context.datasets[signal] = region((13, 21), (36, 32))
        task = LOGIC_NODE.build(addressing=self.card, addressing_key="card1", camera=self.camera, camera_key="cam1",
                                source_signal=signal, **{**draft, ROI_FROM_DATASET: False})
        task.execute(self.context)
        self.assertEqual(self.context.reads, [])
        self.assertEqual(self.context.record["device_snapshots"]["camera"]["roi_shape_yx"], list(SENSOR))
        self.assertNotIn("roi_dataset", self.context.record["parameters"])

    def test_a_region_drawn_on_a_calibrations_frames_is_a_camera_roi_as_any_other(self):
        # The Calibration task's own record: its camera stated by its key.
        request = SimpleNamespace(camera_key="cam1", sequencer_key="board", to_dict=lambda: {"camera_key": "cam1"})
        point = self.camera.working_point()
        record = CalibrationTask._run_record(SimpleNamespace(request=request, camera=self.camera), point, {}, {},
                                             photoelectrons=False)
        self.task.roi_source = signal = "@logic/calibration_panel/roi_frame"
        for shape, binning in (((36, 32), (2, 2)), ((1, 1), (1, 1))):
            self.context.datasets[signal] = region((13, 21), shape, binning_yx=binning, record=record)
            self.assertEqual(self.task._roi(self.context), (21, 13, shape[1] * binning[1], shape[0] * binning[0]))

    def test_a_region_dataset_of_another_camera_or_off_the_sensor_is_refused_before_any_frame(self):
        signal = "@logic/frames_panel/roi_frame"
        cases = {"cut from the frames of cam2, not of cam1": region((13, 21), (36, 32), camera="cam2"),
                 "no x and y axes in sensor pixels": region((13, 21), (36, 32), frame="image_pixel_xy")}
        self.task.roi_source = signal
        for reason, dataset in cases.items():
            with self.subTest(reason):
                self.context.datasets[signal] = dataset
                with self.assertRaisesRegex(ValueError, reason):
                    self.task.execute(self.context)
                self.assertEqual(self.card.frequencies, [])
                self.assertEqual(self.context.commits, [])
                self.assertFalse(self.camera.capture_state())

    def test_the_dataset_input_is_asked_for_only_while_the_switch_is_on(self):
        # The core refuses a Start whose enabled dataset input names nothing ("ROI must be selected": the
        # workbench test an_input_a_switch_enables_must_be_chosen_while_it_is_on); this is the input it reads.
        node = LOGIC_NODE.descriptor("zlc_atom")["node"]
        self.assertEqual([{key: item[key] for key in ("name", "delivery", "consumer", "enabled_when")} for item in node["inputs"]],
                         [{"name": "roi", "delivery": "latest", "consumer": "plugin", "enabled_when": [ROI_FROM_DATASET, [True]]}])
        field = next(field for field in SCHEMA.fields if field.name == ROI_FROM_DATASET)
        self.assertIs(field.default, False)
        self.assertFalse({"roi_x", "roi_y", "roi_width", "roi_height"} & {field.name for field in SCHEMA.fields})
        self.assertEqual(LOGIC_NODE.selection_mappings, ())

    def test_roi_too_small_for_a_spot_is_refused_before_any_frame(self):
        signal = "@logic/frames_panel/roi_frame"
        self.context.datasets[signal] = region((40, 40), (4, 4))
        self.task.roi_source = signal
        with self.assertRaisesRegex(ValueError, "camera ROI"):
            self.task.execute(self.context)
        # Known once the camera is armed, before the card is started.
        self.assertEqual(self.card.frequencies, [])
        self.assertEqual(self.context.commits, [])
        self.assertFalse(self.camera.capture_state())
        self.assertEqual(self.card.frequency, 99)

    def test_a_resonance_closer_than_the_minimum_spacing_to_a_stronger_one_is_stray_light(self):
        # One setting couples into one waveguide: two resonances 7 Hz apart, with 20 Hz the least spacing
        # between waveguides', cannot both be waveguides. The weaker is stray light, named, with no tone.
        self.camera.facet.resonances, self.camera.facet.peaks = (131, 138), (60., 30.)
        self.task.execute(self.context)
        document = json.loads((self.context.run_directory / "waveguide_map.json").read_text())
        self.assertEqual([row["measured_peak_hz"] for row in document["sites"]], [131])
        self.assertIn("Stray light", " ".join(document["review"]))

    def test_camera_failure_restores_both_devices_and_keeps_the_response_measured_until_then(self):
        self.camera.facet.fail_at = 130
        # The camera says it failed, and what failed.
        with self.assertRaisesRegex(RuntimeError, "virtual camera failed.*Camera read timed out") as failed:
            self.task.execute(self.context)
        self.assertFalse(self.camera.capture_state())
        self.assertEqual(self.card.frequency, 99)
        self.assertEqual(self.context.plots, {})
        swept = values(self.context.committed("response_image")[-1])
        document = self.context.ends("failed", failed.exception)
        self.assertEqual(document["sites"], [])
        (review,) = document["review"]
        self.assertRegex(review, "ended by a failure .*Camera read timed out.* during the coarse sweep")
        self.assertEqual(set(self.context.plots), {"discovery"})
        np.testing.assert_array_equal(self.context.plots["discovery"]["data"]["data"]["values"], swept)

    def test_measured_map_survives_a_figure_failure(self):
        def fail_render(*args, **kwargs):
            raise RuntimeError("Figure renderer unavailable")
        self.context.save_figure = fail_render
        with self.assertRaisesRegex(RuntimeError, "renderer unavailable"):
            self.task.execute(self.context)
        document = json.loads((self.context.run_directory / "waveguide_map.json").read_text())
        self.assertEqual([row["measured_peak_hz"] for row in document["sites"]], [133, 177])
        self.assertEqual(self.card.frequency, 99)
        # The whole run's map stands: how the run ended writes nothing over it.
        self.assertEqual(self.context.ends("failed", RuntimeError("renderer unavailable")), document)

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

    def test_a_run_stopped_while_it_refines_keeps_the_sites_the_coarse_sweep_and_what_it_refined(self):
        def stop_in_the_second_site(message, **position):
            # After its first exposures there: they are measured, and kept.
            if message.startswith("Refining spot 2/2"):
                self.context.stop = len(refining) == 3
                refining.append(message)
        refining = []
        self.context.report_progress = stop_in_the_second_site
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.task.execute(self.context)
        document = self.context.ends("stopped", RuntimeError("the run was stopped"))
        first, second = document["sites"]
        self.assertEqual((first["measured_peak_hz"], first["converged"]), (133, True))
        self.assertEqual((second["measured_peak_hz"], second["converged"], second["exposures"]), (None, False, 3))
        self.assertLess(abs(second["coarse_peak_hz"] - 177), 15)
        self.assertIn("Not refined: the run ended during its refinement", second["review"])
        self.assertIn("The run was stopped before it finished: 1 of 2 sites refined", document["review"])
        # Every curve measured has its Figure, and no configuration was made of half a run.
        self.assertEqual(set(self.context.plots), {"discovery", "coarse", "site_1_fine", "site_2_fine"})
        self.assertIn("refinement not finished", self.context.plots["site_2_fine"]["recipe"]["spec"]["labels"]["title"])
        self.assertNotIn("artifact_path", self.context.registered)
        self.assertFalse((self.context.run_directory / "final").exists())

    def test_a_camera_that_fails_as_a_site_begins_keeps_the_sites_and_the_coarse_sweep(self):
        def fail_from_here(message, **position):
            if message.startswith("Refining spot 1/2"):  # "… · 133 Hz": the exposure about to be taken
                self.camera.facet.fail_at = int(message.split(" · ")[1].split(" ")[0])
        self.context.report_progress = fail_from_here
        with self.assertRaisesRegex(RuntimeError, "Camera read timed out") as failed:
            self.task.execute(self.context)
        document = self.context.ends("failed", failed.exception)
        self.assertEqual([(row["measured_peak_hz"], row["exposures"]) for row in document["sites"]], [(None, 0), (None, 0)])
        self.assertIn("Not refined: the run ended before its refinement", document["sites"][0]["review"])
        self.assertIn("coarse", self.context.plots)

    def test_a_run_that_measured_nothing_leaves_nothing(self):
        self.camera.facet.fail_at = 99  # what the card plays before the sweep
        with self.assertRaises(RuntimeError) as failed:
            self.task.execute(self.context)
        self.assertEqual(self.context.committed("response_image"), [])
        self.assertIsNone(self.context.ends("failed", failed.exception))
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
            task.execute(context)
            return json.loads((context.run_directory / "waveguide_map.json").read_text())

    def test_two_spectral_peaks_at_one_optical_centre_are_one_site(self):
        card = Card()
        device = camera(card)
        self.addCleanup(device.close)
        device.facet.centres[1] = device.facet.centres[0]
        settings = ScanSettings(start_hz=100, stop_hz=200, minimum_gap_hz=32, awg=1, tone_index=3,
                                amplitude=240, settle_seconds=0., min_distance_px=5, threshold_sigma=5.,
                                radius_px=2, intensity_tolerance_percent=8.)
        feature, = self.run_task(device, card, settings)["sites"]
        # The first of the two equal lines is measured; the second is named for review.
        self.assertTrue(feature["converged"], feature["review"])
        self.assertEqual(feature["measured_peak_hz"], 133)
        self.assertIn("Multiple comparable peaks", " ".join(feature["review"]))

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
        # The clipped core's height is read from its unclipped pixels, so its line is measured too.
        self.assertTrue(clipped["converged"], clipped["review"])
        self.assertEqual(clipped["measured_peak_hz"], 133)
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
