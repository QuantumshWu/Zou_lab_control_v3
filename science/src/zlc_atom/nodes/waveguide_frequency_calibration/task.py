"""Frequency-tagged free-running exposures of the waveguide output facet."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import chain
from tempfile import TemporaryFile
import time

import numpy as np
from zlc_data import SPATIAL_X, SPATIAL_Y

from zlc_atom.devices.camera import CameraAcquisitionMode
from zlc_atom.nodes._framework.pulse import check_cancelled
from zlc_atom.nodes.camera.measurement import CameraMeasurementNode, CameraMeasurementRequest
from .adaptive import refine_peak
from .analysis import fit_scan_sites, measured_peak
from .outputs import DISCOVERY_MAP, coarse_outputs, declare_outputs, modulation_response, response_output, save_results


def _undersampled(curve):
    """Whether fewer than three consecutive discovery frames cover the peak at half height."""
    peak = int(np.argmax(curve))
    baseline = np.median(curve)
    half = (float(curve[peak]) + baseline) / 2
    starts = range(max(0, peak-2), min(peak+1, len(curve)-2))
    return not any(np.all(curve[start:start+3] > half) for start in starts)


@dataclass(frozen=True)
class ScanSettings:
    start_hz: int
    stop_hz: int
    minimum_gap_hz: int
    awg: int
    tone_index: int
    amplitude: int
    settle_seconds: float
    min_distance_px: int
    threshold_sigma: float
    radius_px: int
    stop_mode: str = "intensity"
    intensity_tolerance_percent: float | None = 2.
    frequency_tolerance_hz: int | None = None
    #: The camera's exposure, as a camera measurement points it: a blank keeps the camera's own.
    exposure_seconds: float | None = None

    def __post_init__(self):
        if self.stop_hz <= self.start_hz:
            raise ValueError("Stop frequency must exceed start frequency")
        if self.stop_mode == "intensity" and not (self.tolerance is not None and 0 < self.tolerance < 100):
            raise ValueError("Allowed peak intensity loss must be greater than 0% and less than 100%")
        if self.stop_mode == "frequency" and not (self.tolerance is not None and self.tolerance >= 1):
            raise ValueError("Peak frequency error radius must be at least 1 Hz")

    @property
    def max_resonances(self):
        """How many resonances the band holds at the minimum spacing between them."""
        return (self.stop_hz - self.start_hz) // self.minimum_gap_hz + 1

    @property
    def tolerance(self):
        return self.intensity_tolerance_percent if self.stop_mode == "intensity" else self.frequency_tolerance_hz

    def discovery_passes(self):
        """Cover the full interval first, then probe halfway between samples for narrower lines."""
        step = max(1, min(self.minimum_gap_hz // 4, (self.stop_hz - self.start_hz) // 4))
        initial = range(self.start_hz, self.stop_hz, step)
        yield "Coarse sweep", chain(initial, (self.stop_hz,)), len(initial) + 1
        if step > 1:
            middle = range(self.start_hz + step // 2, self.stop_hz, step)
            yield "Coarse sweep (interleaved)", middle, len(middle)


class WaveguideFrequencyCalibration:
    def __init__(self, addressing, addressing_key, camera, camera_key, settings, roi_source=""):
        self.addressing = addressing
        self.addressing_key = addressing_key
        self.camera = camera
        self.camera_key = camera_key
        self.settings = settings
        #: The region dataset whose rectangle is the camera's ROI; empty: the full sensor.
        self.roi_source = roi_source

    def _roi(self, context):
        """The camera's ROI (x, y, width, height): the sensor rectangle the chosen region dataset covers, else
        the full sensor.

        Read once, by name, before the camera is armed: only the geometry of its event -- the sensor
        pixels its two spatial axes carry, as a camera's frames carry them -- never its values.  The step
        past the last pixel is the binning of the frames it was cut from.
        """
        if not self.roi_source:
            height, width = self.camera.working_point().sensor_shape_yx
            return 0, 0, int(width), int(height)
        read = context.read(self.roi_source, mode="event")
        camera = next((entry["run_record"] for entry in read.lineage
                       if "camera" in ((entry.get("run_record") or {}).get("named_devices") or {})), None)
        if camera is None:
            raise ValueError(f"{self.roi_source} is not cut from camera frames, so it names no camera ROI")
        if camera["named_devices"]["camera"] != self.camera_key:
            raise ValueError(f"{self.roi_source} is cut from the frames of {camera['named_devices']['camera']}, "
                             f"not of {self.camera_key}")
        axes = {axis.role: axis for axis in read.snapshot.block.schema.cell_domain.axes}
        spatial = (axes.get(SPATIAL_X), axes.get(SPATIAL_Y))
        if any(axis is None or axis.coordinates is None
               or getattr(axis.coordinate_frame, "value", axis.coordinate_frame) != "sensor_pixel_xy" for axis in spatial):
            raise ValueError(f"{self.roi_source} has no x and y axes in sensor pixels, so it names no camera ROI")
        step_y, step_x = camera["device_snapshots"]["camera"]["binning_yx"]
        x, y = (axis.coordinates for axis in spatial)
        return int(x[0]), int(y[0]), int(x[-1]) - int(x[0]) + int(step_x), int(y[-1]) - int(y[0]) + int(step_y)

    def _camera(self, context, roi):
        """The camera node every camera task acquires through, pointed at this scan's exposure and ROI."""
        # Counts, not photoelectrons: the saturation check reads the sensor's own digital ceiling.
        request = CameraMeasurementRequest(self.camera_key, self.settings.exposure_seconds, roi,
                                           repeat=0, frames_per_cycle=1, photoelectrons=False)
        return CameraMeasurementNode(camera=self.camera, request=request, producer=context.instance_id,
                                     generation=context.generation)

    def _require_usable(self, point):
        """What the scan asks of the camera as armed, before any frame is waited for."""
        # The scan fires no trigger: only a camera that exposes on its own can see each frequency.
        if point.acquisition_mode != CameraAcquisitionMode.FREE_RUNNING.value:
            raise ValueError("Select a camera with a free-running monitor mode for the waveguide scan")
        if min(point.frame_shape_yx) < 2 * self.settings.radius_px + 3:
            raise ValueError("The camera ROI must include a spot and its background")

    def _run_record(self, camera):
        """The camera's own run record, with this scan's settings beside its parameters."""
        settings = {key: value for key, value in asdict(self.settings).items()
                    if value is not None and key != "exposure_seconds"}
        inactive = "frequency_tolerance_hz" if self.settings.stop_mode == "intensity" else "intensity_tolerance_percent"
        settings.pop(inactive, None)
        if self.roi_source:
            # Where the ROI came from; the rectangle itself is the camera's working point above.
            settings["roi_dataset"] = self.roi_source
        record = camera.run_record
        return {**record, "parameters": {**record["parameters"], **settings},
                "named_devices": {**record["named_devices"], "addressing": self.addressing_key}}

    @staticmethod
    def _frame_after_change(context, capture, settle_seconds, timeout):
        """The first frame the camera can only have exposed after the change and the settle that followed it.

        The camera runs free and its monitor publishes every frame; a frame delivered before the settle
        ended, and the one in flight when it ended, are not used.  Counted by the capture's ordinals,
        which the monitor has already checked are contiguous:

        - after the settle, poll until one poll takes a single new frame: the host's queue was then
          empty, every frame up to it (ordinal b) was delivered by then;
        - frame b+1 may have been exposing during the change: dropped;
        - frame b+2 (or any later one) is taken.

        This rests on one condition: at most one frame is in flight (exposing or in transfer, not yet
        delivered) at any moment -- the camera's transfer keeps up and it queues no frames of its own.
        The host side is checked here (the single-frame poll); the camera side cannot be: no frame
        record says how many frames the camera holds (``produced_count`` is the frame's own ordinal + 1
        on every adapter), and arrival gaps are blurred by the transfer at short exposures.
        """
        def stamp(record):
            return None if record.timestamp_seconds is None else (record.timestamp_seconds, record.timestamp_microseconds)

        settled = time.monotonic() + settle_seconds
        while time.monotonic() < settled:
            check_cancelled(context)
            capture.poll()  # the settle is live: every frame the camera takes meanwhile is published
        latest = capture.latest_record
        last = -1 if latest is None else latest.source_ordinal
        drained = None
        deadline = time.monotonic() + timeout
        while True:
            check_cancelled(context)
            record = capture.poll()
            if record is None:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"No camera frame within the camera's {timeout:g} s timeout")
                continue
            # A frame arrived: the timeout is how long a FRAME may take.
            deadline = time.monotonic() + timeout
            arrived, last = record.source_ordinal - last, record.source_ordinal
            if drained is None:
                if arrived == 1:
                    drained = record
                continue
            if record.source_ordinal >= drained.source_ordinal + 2:
                before, after = stamp(drained), stamp(record)
                if before is not None and after is not None and after <= before:
                    raise RuntimeError("the camera stamped a later frame's exposure no later than an earlier one's")
                return record

    def execute(self, context):
        settings = self.settings
        check_cancelled(context)
        camera = self._camera(context, self._roi(context))
        timeout = float(self.camera.timeout)
        context.record_devices(wait=True)
        # One live acquisition for the whole sweep, exactly as Camera Measurement's live view runs.
        capture = camera.monitor(commit_live=context.commit_live,
                                 after_arm=lambda: self._require_usable(camera.actual_working_point))
        polled = time.monotonic()

        def keep_up():
            """Between steps, take what the camera delivered (and publish it) so its queue never fills."""
            nonlocal polled
            if time.monotonic() - polled > 0.05:
                capture.poll()
                polled = time.monotonic()

        def expose(frequency, *, response=None):
            """A frame exposed at this frequency, after its settle."""
            nonlocal polled
            check_cancelled(context)
            self.addressing.set_scan_frequency(session, int(frequency))
            record = self._frame_after_change(context, capture, settings.settle_seconds, timeout)
            polled = time.monotonic()
            frame = np.asarray(record.image)
            if response is not None:
                context.commit_live({DISCOVERY_MAP.name: response(frame)})
            return frame

        try:
            # A run states its record and its outputs before its first commit.
            context.set_run_record(self._run_record(camera))
            declare_outputs(context, camera.actual_working_point)
            session = self.addressing.begin_tone_scan(settings.awg, settings.tone_index, settings.amplitude)
            try:
                response, fit, coarse_hz, coarse = self._coarse(context, camera, expose, keep_up)
                previews = coarse_outputs(context, camera.actual_working_point, response, coarse_hz, coarse)
                results = self._fine(context, expose, fit, coarse_hz, coarse)
            finally:
                self.addressing.end_tone_scan(session)
        except BaseException as error:
            try:
                capture.close(drain=False)
            except BaseException as cleanup:
                error.add_note(f"camera cleanup also failed: {cleanup}")
            raise
        capture.close(drain=False)

        check_cancelled(context)
        point = camera.actual_working_point
        rows = self._map_rows(fit, point, coarse_hz, coarse, results)
        context.seal_terminal()
        context.report_progress("Saving the waveguide map and measured frequency responses")
        return save_results(context, point, previews, results, rows, fit.review)

    def _coarse(self, context, camera, expose, keep_up):
        settings = self.settings
        offsets = {}
        minimum = maximum = None
        published = None
        revision = 0

        def checkpoint(message, current, total):
            # The analysis between two exposures is a stage of the run like any other: it says where
            # it is, and a Stop ends it there.
            check_cancelled(context)
            context.report_progress(message, current=current, total=total)
            keep_up()

        def response(frame):
            """The frame folded into the running extremes, and the response image they make so far."""
            nonlocal minimum, maximum, published, revision
            if minimum is None:
                minimum, maximum = frame.copy(), frame.copy()
            else:
                np.minimum(minimum, frame, out=minimum)
                np.maximum(maximum, frame, out=maximum)
            revision += 1
            published = response_output(context, camera.actual_working_point, modulation_response(minimum, maximum),
                                        revision)
            return published
        # Keep the frequency stack on disk. Replay frames in frequency order for the joint
        # spatial fit and for measuring the coarse response of each fitted spot.
        with TemporaryFile() as frames:
            def acquire(title, grid, count):
                frames.seek(0, 2)  # a preceding replay sought in frequency order
                for i, frequency in enumerate(grid, 1):
                    context.report_progress(f"{title} · {frequency} Hz", current=i, total=count)
                    frame = expose(frequency, response=response)
                    offsets[frequency] = frames.tell()
                    np.save(frames, frame, allow_pickle=False)
            def replay(frequencies):
                for frequency in frequencies:
                    check_cancelled(context)
                    frames.seek(offsets[frequency])
                    yield np.load(frames, allow_pickle=False)

            for grid_spec in settings.discovery_passes():
                acquire(*grid_spec)
            for extra_pass in range(3):
                check_cancelled(context)
                frequencies = sorted(offsets)
                image = modulation_response(minimum, maximum)
                fit = fit_scan_sites(image, minimum, frequencies, replay(frequencies),
                                     min_distance_px=settings.min_distance_px,
                                     threshold_sigma=settings.threshold_sigma, radius_px=settings.radius_px,
                                     max_resonances=settings.max_resonances, checkpoint=checkpoint)
                curves = np.empty((len(frequencies), len(fit.sites)))
                for index, frame in enumerate(replay(frequencies) if fit.sites else ()):
                    checkpoint("Measuring the coarse curves", index + 1, len(frequencies))
                    curves[index] = fit.signals(frame)
                # A peak that fits inside one or two samples warns that other sites
                # might have fallen BETWEEN samples. Interleave the entire band, not
                # only the known sites' neighbourhoods. An empty first pass also gets
                # a second chance; a dark field alone cannot establish a minimum linewidth.
                if fit.sites and not any(_undersampled(curve) for curve in curves.T):
                    break
                midpoints = [(a+b)//2 for a, b in zip(frequencies, frequencies[1:]) if b-a > 1]
                if extra_pass == 2 or not midpoints or (not fit.sites and extra_pass):
                    gap = max(np.diff(frequencies))
                    fit.review.append(f"Discovery coverage: largest interval between tested frequencies was {gap} Hz; "
                                      "narrow resonances between samples may remain undetected")
                    break
                acquire("Coarse sweep (checking narrower resonances)", midpoints, len(midpoints))
        return published, fit, frequencies, curves

    def _fine(self, context, expose, fit, frequencies, coarse):
        # An exposure measures all spots together. For each site's request for a repeat
        # at a frequency, consume the next independent exposure at that frequency.
        measured = defaultdict(list)
        results = []
        for site, trace in enumerate(coarse.T):
            used = defaultdict(int)
            def sample(hz):
                check_cancelled(context)
                repetition = used[hz]
                used[hz] += 1
                if repetition == len(measured[hz]):
                    context.report_progress(f"Refining spot {site + 1}/{len(fit.sites)} · {hz} Hz")
                    measured[hz].append(fit.signals(expose(hz)))
                return float(measured[hz][repetition][site])

            results.append(refine_peak(frequencies, trace, sample, mode=self.settings.stop_mode,
                                       tolerance=self.settings.tolerance))
        return results

    def _map_rows(self, fit, point, frequencies, coarse, results):
        rows = []
        oy, ox = point.roi_origin_yx
        by, bx = point.binning_yx
        for i, ((x, y), result) in enumerate(zip(fit.sites, results, strict=True)):
            seed, coarse_note = measured_peak(frequencies, coarse[:, i])
            row = {k: v for k, v in result.items() if k not in ("frequencies_hz", "samples")}
            row["review"] = ([f"Coarse sweep: {coarse_note}"] if coarse_note else []) + list(result["review"])
            if fit.site_review[i]:
                row["review"].extend(fit.site_review[i])
                row["converged"] = False
                row.pop("frequency_error_bound_hz", None)
                row.pop("loss_bound_percent", None)
            if i in fit.unassignable:
                row["measured_peak_hz"] = None
                row["converged"] = False
            row.update(site=i + 1, sensor_x_px=float(ox + bx * x), sensor_y_px=float(oy + by * y),
                       coarse_peak_hz=frequencies[seed])
            rows.append(row)
        ordered = sorted((row for row in rows if row["measured_peak_hz"] is not None),
                         key=lambda row: row["measured_peak_hz"])
        for first, second in zip(ordered, ordered[1:]):
            if second["measured_peak_hz"] - first["measured_peak_hz"] < self.settings.minimum_gap_hz:
                for row, neighbour in ((first, second), (second, first)):
                    row["review"].append(f"Measured peak closer than minimum spacing to site {neighbour['site']}")
                    row["converged"] = False
        return rows
