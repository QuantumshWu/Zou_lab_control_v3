"""Frequency-tagged free-running exposures of the waveguide output facet."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from itertools import chain
from tempfile import TemporaryFile
import threading
import time

import numpy as np
from zlc_data import SPATIAL_X, SPATIAL_Y

from zlc_atom.devices.addressing.config import AMPLITUDE_LIMIT
from zlc_atom.devices.camera import CameraAcquisitionMode
from zlc_atom.nodes._framework.pulse import check_cancelled
from zlc_atom.nodes._framework.records import recorded_camera
from zlc_atom.nodes.camera.measurement import CameraMeasurementNode, CameraMeasurementRequest
from .adaptive import Neighbours, coarse_line, refine_peak
from .analysis import fit_scan_sites, measured_peak
from .outputs import (DISCOVERY_MAP, FINE_PREVIEW, addressing_configuration, coarse_outputs, declare_outputs, fine_preview,
                      modulation_response, response_output, save_results)


#: How long the run waits at a time for its reader, between looks at Stop and at the reader's failure.
_WAIT_SECONDS = 0.05


class _FrameReader:
    """Takes every frame of the live capture on a thread of its own, and shows the newest of each read.

    The camera runs free for the whole scan and its receive buffer holds a fixed number of bytes:
    at a small ROI and a short exposure a few hundred frames, about a second; at the full sensor a few
    tens, a fifth of one.  The run's own thread sets frequencies and locates spots, and a frequency
    change or one array operation over the whole sweep takes longer than that.  So the run never reads
    the camera itself: this thread reads it as fast as frames come, whatever the run is doing, and the
    run asks it for the frame it needs.  It publishes only the newest frame of each read: publishing
    one costs about a millisecond, so a reader that published every frame fell ever further behind a
    camera at a thousand frames a second (half a second behind after 14 s, 2026-12-08), never emptied
    the host's queue, and each setting waited seconds for its frame.
    """

    def __init__(self, capture):
        self._capture = capture
        self._changed = threading.Condition()
        self._latest = None
        #: The newest poll that took every frame the host held: (when it began, its newest frame).
        self._emptied = None
        self._arrived = time.monotonic()
        self._failure = None
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._read, name="zlc-waveguide-frames", daemon=True)
        self._thread.start()

    def _read(self):
        try:
            while not self._stopping.is_set():
                began = time.monotonic()
                record = self._capture.poll()
                if record is None:
                    continue
                with self._changed:
                    if self._capture.emptied:
                        self._emptied = (began, record)
                    self._latest = record
                    self._arrived = time.monotonic()
                    self._changed.notify_all()
        except BaseException as error:
            with self._changed:
                self._failure = error
                self._changed.notify_all()

    def raise_failure(self):
        """Raise what ended the reader -- the camera's failure, or a refused publication."""
        if self._failure is not None:
            raise self._failure

    def wait(self, seconds):
        """Sleep until a frame arrives or ``seconds`` pass."""
        with self._changed:
            self._changed.wait(seconds)

    def emptied_after(self, moment):
        """The newest frame of a poll that began at or after ``moment`` and took every frame the host held,
        or None."""
        if self._emptied is not None and self._emptied[0] >= moment:
            return self._emptied[1]
        return None

    def at_least(self, ordinal):
        """The newest frame if its ordinal is at least ``ordinal``, or None."""
        if self._latest is not None and self._latest.source_ordinal >= ordinal:
            return self._latest
        return None

    def wait_for(self, context, timeout, found):
        """What ``found()`` returns once it is not None; Stop, the reader's failure, or ``timeout`` seconds
        without a frame end the wait."""
        while True:
            check_cancelled(context)
            with self._changed:
                self.raise_failure()
                record = found()
                if record is not None:
                    return record
                if time.monotonic() - self._arrived > timeout:
                    raise RuntimeError(f"No camera frame within the camera's {timeout:g} s timeout")
                self._changed.wait(_WAIT_SECONDS)

    def stop(self, *, raising=True):
        """End the reader before the capture closes; raise what ended it first, if anything did."""
        self._stopping.set()
        self._thread.join(timeout=10.)
        if self._thread.is_alive():
            raise RuntimeError("the camera frame reader did not stop")
        if raising:
            self.raise_failure()


def _undersampled(curve):
    """Whether fewer than three consecutive discovery frames cover the peak at half height."""
    peak = int(np.argmax(curve))
    baseline = np.median(curve)
    half = (float(curve[peak]) + baseline) / 2
    starts = range(max(0, peak-2), min(peak+1, len(curve)-2))
    return not any(np.all(curve[start:start+3] > half) for start in starts)


#: Exposures at each chosen setting for the cross-talk matrix and each equalization round (the stages before
#: count toward them).
CROSSTALK_REPEATS = 4
#: Equalization rounds at most: each moves every amplitude by the light it measured, on the response the
#: site's last two amplitudes show.
EQUALIZE_ROUNDS = 6
#: How light grows with the tone's amplitude before two amplitudes of a site measure it: as its square, an
#: acousto-optic deflector's diffracted power in its linear range.
POWER_LAW = 2.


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
    #: Minimal cross-talk: how far (percent) the chosen setting's cross-talk may stand above the least.
    crosstalk_tolerance_percent: float | None = None
    #: The camera's exposure, as a camera measurement points it: a blank keeps the camera's own.
    exposure_seconds: float | None = None
    #: On: each waveguide's amplitude is raised from ``amplitude`` (the brightest's) until its light at its
    #: setting is within ``equalize_tolerance_percent`` of the brightest's, at most the card's limit.
    equalize: bool = False
    equalize_tolerance_percent: float | None = None

    def __post_init__(self):
        if self.stop_hz <= self.start_hz:
            raise ValueError("Stop frequency must exceed start frequency")
        if self.stop_mode not in ("intensity", "frequency", "crosstalk"):
            raise ValueError(f"Unknown refinement mode {self.stop_mode!r}")
        if self.stop_mode == "intensity" and not (self.tolerance is not None and 0 < self.tolerance < 100):
            raise ValueError("Allowed peak intensity loss must be greater than 0% and less than 100%")
        if self.stop_mode == "crosstalk" and not (self.tolerance is not None and self.tolerance > 0):
            raise ValueError("Allowed cross-talk above its least must be greater than 0%")
        if self.stop_mode == "frequency" and not (self.tolerance is not None and self.tolerance >= 1):
            raise ValueError("Peak frequency error radius must be at least 1 Hz")
        if self.equalize and not (self.equalize_tolerance_percent is not None and 0 < self.equalize_tolerance_percent < 100):
            raise ValueError("Allowed intensity spread must be greater than 0% and less than 100%")

    @property
    def max_resonances(self):
        """How many resonances the band holds at the minimum spacing between them."""
        return (self.stop_hz - self.start_hz) // self.minimum_gap_hz + 1

    @property
    def tolerance(self):
        return {"frequency": self.frequency_tolerance_hz, "intensity": self.intensity_tolerance_percent,
                "crosstalk": self.crosstalk_tolerance_percent}[self.stop_mode]

    def discovery_passes(self):
        """Cover the full interval first, then probe halfway between samples for narrower lines."""
        step = max(1, min(self.minimum_gap_hz // 4, (self.stop_hz - self.start_hz) // 4))
        initial = range(self.start_hz, self.stop_hz, step)
        yield "Coarse sweep", chain(initial, (self.stop_hz,)), len(initial) + 1
        if step > 1:
            middle = range(self.start_hz + step // 2, self.stop_hz, step)
            yield "Coarse sweep (interleaved)", middle, len(middle)


@dataclass
class _Measured:
    """What the run has measured so far: what it saves at its end, and what one that was stopped or
    failed leaves."""

    #: The response image, from the first exposure on; the coarse curves too once the sites are located.
    previews: dict = field(default_factory=dict)
    #: The sites, known last of what the coarse sweep gives: with them there is a map to save.
    fit: object = None
    coarse_hz: list = field(default_factory=list)
    coarse: object = None
    #: The coarse curves are shown at the sites' equalized amplitudes.
    equalized: bool = False
    amplitudes: list = field(default_factory=list)
    #: Every exposure after the coarse sweep: (frequency, amplitude): each site's light in each of them.
    exposures: dict = field(default_factory=lambda: defaultdict(list))
    #: Each refined site's result, in site order, and how many of the exposures at each setting the
    #: site being refined has used.
    results: list = field(default_factory=list)
    used: dict = field(default_factory=dict)
    spread: list = field(default_factory=list)
    crosstalk: object = None

    def result(self, site):
        """``site``'s result; what there is of one the run ended before, or during."""

        if site < len(self.results):
            return self.results[site]
        used = self.used if site == len(self.results) else {}
        settings = sorted(used)
        return {"frequencies_hz": [hz for hz, _amplitude in settings],
                "samples": [[float(light[site]) for light in self.exposures[key][:used[key]]] for key in settings],
                "measured_peak_hz": None, "converged": False, "marked_counts": None, "exposures": sum(used.values()),
                "review": [f"Not refined: the run ended {'during' if settings else 'before'} its refinement"]}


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
        past the last pixel is the binning of the frames it was cut from, which is the axes' own step.
        """
        if not self.roi_source:
            height, width = self.camera.working_point().sensor_shape_yx
            return 0, 0, int(width), int(height)
        read = context.read(self.roi_source, mode="event")
        if read is None:
            raise ValueError(f"{self.roi_source} has published nothing yet, so it names no camera ROI")
        camera, point = recorded_camera(read.lineage)
        if not camera:
            raise ValueError(f"{self.roi_source} is not cut from camera frames, so it names no camera ROI")
        if camera != self.camera_key:
            raise ValueError(f"{self.roi_source} is cut from the frames of {camera}, not of {self.camera_key}")
        axes = {axis.role: axis for axis in read.snapshot.block.schema.cell_domain.axes}
        spatial = (axes.get(SPATIAL_X), axes.get(SPATIAL_Y))
        if any(axis is None or axis.coordinates is None
               or getattr(axis.coordinate_frame, "value", axis.coordinate_frame) != "sensor_pixel_xy" for axis in spatial):
            raise ValueError(f"{self.roi_source} has no x and y axes in sensor pixels, so it names no camera ROI")
        x, y = (axis.coordinates for axis in spatial)
        # A single pixel has no step: the camera's record says how large it is.
        step_x, step_y = (int(pixels[1]) - int(pixels[0]) if len(pixels) > 1 else int(binning)
                          for pixels, binning in zip((x, y), reversed(point.get("binning_yx") or (1, 1))))
        return int(x[0]), int(y[0]), int(x[-1]) - int(x[0]) + step_x, int(y[-1]) - int(y[0]) + step_y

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
        # Only the refinement mode's own tolerance.
        for mode, name in (("intensity", "intensity_tolerance_percent"), ("frequency", "frequency_tolerance_hz"),
                           ("crosstalk", "crosstalk_tolerance_percent")):
            if mode != self.settings.stop_mode:
                settings.pop(name, None)
        if not self.settings.equalize:
            settings.pop("equalize_tolerance_percent", None)
        if self.roi_source:
            # Where the ROI came from; the rectangle itself is the camera's working point above.
            settings["roi_dataset"] = self.roi_source
        record = camera.run_record
        return {**record, "parameters": {**record["parameters"], **settings},
                "named_devices": {**record["named_devices"], "addressing": self.addressing_key}}

    @staticmethod
    def _frame_after_change(context, reader, settle_seconds, timeout):
        """The first frame the camera can only have exposed after the change and the settle that followed it.

        The camera runs free and its reader publishes every frame; a frame delivered before the settle
        ended, and the one in flight when it ended, are not used.  Counted by the capture's ordinals,
        which the monitor has already checked are contiguous:

        - after the settle, wait for a poll that began after it and took every frame the host held (fewer
          than it may take at once): every frame delivered before the settle is at most its newest, b.
          Not a poll that took a single frame: at a thousand frames a second each poll takes a few, and
          one that takes exactly one comes seconds apart -- each setting waited that long (2026-12-08);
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
            reader.wait(min(_WAIT_SECONDS, max(0., settled - time.monotonic())))
        drained = reader.wait_for(context, timeout, lambda: reader.emptied_after(settled))
        record = reader.wait_for(context, timeout, lambda: reader.at_least(drained.source_ordinal + 2))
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
        # One live acquisition for the whole sweep, exactly as Camera Measurement's live view runs.  The
        # run's own commits and the reader's are one sequence: a commit is never sent while another is.
        committing = threading.Lock()

        def commit(outputs):
            with committing:
                return context.commit_live(outputs)

        capture = camera.monitor(commit_live=commit, newest_only=True,
                                 after_arm=lambda: self._require_usable(camera.actual_working_point))
        reader = None
        playing = settings.amplitude
        kept = _Measured()
        saving = False
        # A run saves once: at its end, or what it had when it was stopped or failed before that.
        context.register_partial_exit_writer(
            lambda status, error: None if saving else self._save_unfinished(context, camera, kept, status, error))

        def expose(frequency, *, amplitude=None, response=None):
            """A frame exposed at this frequency (and amplitude, if one is given), after its settle."""
            nonlocal playing
            check_cancelled(context)
            if amplitude is None or amplitude == playing:
                self.addressing.set_scan_frequency(session, int(frequency))
            else:
                self.addressing.set_scan_frequency(session, int(frequency), amplitude=int(amplitude))
                playing = int(amplitude)
            record = self._frame_after_change(context, reader, settings.settle_seconds, timeout)
            frame = np.asarray(record.image)
            if response is not None:
                commit({DISCOVERY_MAP.name: response(frame)})
            return frame

        try:
            # A run states its record and its outputs before its first commit -- the reader's first.
            context.set_run_record(self._run_record(camera))
            declare_outputs(context, camera.actual_working_point)
            reader = _FrameReader(capture)
            session = self.addressing.begin_tone_scan(settings.awg, settings.tone_index, settings.amplitude)
            try:
                self._coarse(context, camera, expose, reader, kept)
                fit, coarse_hz, coarse = kept.fit, kept.coarse_hz, kept.coarse
                # Every stage after the coarse sweep plays each site at its equalized amplitude, when equalization
                # is on: equalized first at the coarse peaks, then checked (and moved if need be) at the refined ones.
                coarse_peaks = [int(coarse_hz[measured_peak(coarse_hz, trace)[0]]) for trace in coarse.T]
                self._equalize(context, expose, fit, coarse_peaks, kept.exposures, kept.amplitudes)
                if settings.equalize:
                    kept.previews = coarse_outputs(context, camera.actual_working_point, kept.previews[DISCOVERY_MAP.name], coarse_hz,
                                                   self._equalized_coarse(coarse, coarse_peaks, kept.exposures, kept.amplitudes))
                    kept.equalized = True
                self._fine(context, expose, kept, commit, camera.actual_working_point.count_unit)
                kept.spread = self._equalize(context, expose, fit, [result["measured_peak_hz"] for result in kept.results],
                                             kept.exposures, kept.amplitudes)
                kept.crosstalk = self._crosstalk(context, expose, fit, kept.results, kept.exposures, kept.amplitudes)
            finally:
                self.addressing.end_tone_scan(session)
            reader.stop()
        except BaseException as error:
            try:
                if reader is not None:
                    reader.stop(raising=False)
                capture.close(drain=False)
            except BaseException as cleanup:
                error.add_note(f"camera cleanup also failed: {cleanup}")
            raise
        capture.close(drain=False)

        check_cancelled(context)
        rows = self._map_rows(camera.actual_working_point, kept)
        context.seal_terminal()
        saving = True
        context.report_progress("Saving the waveguide map and measured frequency responses")
        return save_results(context, camera.actual_working_point, kept, rows, fit.review + kept.spread,
                            addressing_configuration(settings.awg, rows, settings.amplitude))

    def _save_unfinished(self, context, camera, kept, status, error):
        """The map and Figures of what a run measured before it was stopped or failed: every site the coarse
        sweep found, its setting where it was refined; no addressing configuration, which is a whole run's."""
        if not kept.previews:
            return
        ended = "stopped" if status == "stopped" else f"ended by a failure ({type(error).__name__}: {error})"
        if kept.fit is None:
            review = [f"The run was {ended} during the coarse sweep: its spots are located only after it"]
            rows = []
        else:
            rows = self._map_rows(camera.actual_working_point, kept)
            review = [f"The run was {ended} before it finished: {len(kept.results)} of {len(rows)} sites refined",
                      *kept.fit.review, *kept.spread]
        save_results(context, camera.actual_working_point, kept, rows, review)

    def _coarse(self, context, camera, expose, reader, kept):
        """The coarse sweep: ``kept``'s sites, their coarse curves and the response image."""
        settings = self.settings
        offsets = {}
        minimum = maximum = None
        revision = 0

        def checkpoint(message, current, total):
            # The analysis between two exposures is a stage of the run like any other: it says where
            # it is, and a Stop -- or the camera's failure, which its reader met meanwhile -- ends it there.
            check_cancelled(context)
            reader.raise_failure()
            context.report_progress(message, current=current, total=total)

        def response(frame):
            """The frame folded into the running extremes, and the response image they make so far."""
            nonlocal minimum, maximum, revision
            if minimum is None:
                minimum, maximum = frame.copy(), frame.copy()
            else:
                np.minimum(minimum, frame, out=minimum)
                np.maximum(maximum, frame, out=maximum)
            revision += 1
            image = response_output(context, camera.actual_working_point, modulation_response(minimum, maximum), revision)
            kept.previews = {DISCOVERY_MAP.name: image}
            return image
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
        peaks = [frequencies[measured_peak(frequencies, curve)[0]] for curve in curves.T]
        waveguides = self._waveguides(fit, frequencies, curves, peaks, camera.actual_working_point)
        # Sites are numbered by their coarse peak frequency, so the map, the Figures and the final tones
        # read in the card's frequency order; sites peaking at one setting keep their sensor order.
        order = sorted(waveguides, key=lambda i: peaks[i])
        fit.reorder(order)
        kept.coarse_hz, kept.coarse = frequencies, curves[:, order]
        kept.amplitudes = self._first_amplitudes(kept.coarse)
        kept.previews = coarse_outputs(context, camera.actual_working_point, kept.previews[DISCOVERY_MAP.name],
                                       frequencies, kept.coarse)
        kept.fit = fit

    def _waveguides(self, fit, frequencies, curves, peaks, point):
        """The sites that are waveguides. At one setting the tone couples into one waveguide, so two waveguides'
        resonances lie at least the minimum spacing apart. A site whose coarse peak is certainly closer than that
        to a stronger site's (closer by more than the coarse grid's spacing at the two peaks, the uncertainty of
        their difference) is stray light: it stays in the joint fit, so its light is told apart, but it is no
        waveguide and gets no tone."""
        heights = curves.max(axis=0) - np.median(curves, axis=0) if curves.size else np.zeros(0)
        grid = np.asarray(frequencies)

        def spacing(hz):
            at = int(np.searchsorted(grid, hz))
            return max(np.diff(grid[max(0, at - 1):at + 2]), default=0)

        kept = []
        oy, ox = point.roi_origin_yx
        by, bx = point.binning_yx
        for i in sorted(range(len(peaks)), key=lambda i: -heights[i]):
            stronger = next((k for k in kept if abs(peaks[i] - peaks[k]) + max(spacing(peaks[i]), spacing(peaks[k]))
                             < self.settings.minimum_gap_hz), None)
            if stronger is None:
                kept.append(i)
                continue
            x, y = fit.sites[i]
            sx, sy = fit.sites[stronger]
            fit.review.append(
                f"Stray light at ({ox + bx * x:.1f}, {oy + by * y:.1f}) px, peaking at {peaks[i]} Hz: closer than the "
                f"minimum spacing to the stronger resonance at {peaks[stronger]} Hz (at ({ox + bx * sx:.1f}, "
                f"{oy + by * sy:.1f}) px), so not a waveguide")
        return kept

    def _first_amplitudes(self, coarse):
        """Each site's amplitude for the fine stage: the test amplitude, or with equalization on, what raises its
        coarse peak to the brightest's on the square law, within the card's limit."""
        test = self.settings.amplitude
        if not self.settings.equalize or not coarse.size:
            return [test] * coarse.shape[1]
        heights = coarse.max(axis=0) - np.median(coarse, axis=0)
        top = heights.max()
        # A site the coarse sweep saw no light in keeps the test amplitude: nothing says how far to raise it.
        return [test if not height > 0 else int(min(AMPLITUDE_LIMIT, round(test * (top / height) ** (1 / POWER_LAW))))
                for height in heights]

    @staticmethod
    def _equalized_coarse(coarse, peaks, measured, amplitudes):
        """The coarse curves as each site's equalized amplitude makes them: each site's light above its floor
        scaled by what the amplitude measured at its coarse peak over what the coarse sweep measured there."""
        scaled = np.array(coarse, dtype=float)
        for site, (trace, hz) in enumerate(zip(coarse.T, peaks, strict=True)):
            floor = float(np.median(trace))
            readings = measured.get((hz, amplitudes[site]))
            height = float(trace.max()) - floor
            if readings and height > 0:
                gain = (float(np.mean(readings, axis=0)[site]) - floor) / height
                if gain > 0:
                    scaled[:, site] = floor + gain * (trace - floor)
        return scaled

    def _fine(self, context, expose, kept, commit, unit):
        """Refine each site about its coarse peak: ``kept``'s results, one after another."""
        # An exposure measures all spots together. For each site's request for a repeat
        # at a frequency and amplitude, consume the next independent exposure there.
        fit, frequencies, coarse = kept.fit, kept.coarse_hz, kept.coarse
        amplitudes, measured = kept.amplitudes, kept.exposures
        # Each site's line as the coarse sweep gives it, and its coarse height above its floor.
        lines = [coarse_line(frequencies, trace) for trace in coarse.T]
        heights = coarse.max(axis=0) - np.median(coarse, axis=0) if coarse.size else np.zeros(0)

        def neighbours(site):
            if self.settings.stop_mode != "crosstalk":
                return None
            others = [other for other in range(len(lines)) if other != site]
            # Light in another waveguide counts against this one's in the proportion of their own peaks: equalized,
            # every waveguide's own light is the same; else each plays at the test amplitude, as the coarse sweep did.
            # The coarse sweep played every site at the test amplitude: its light is weighed by the peaks either way.
            peaks = [float(heights[site] / heights[other]) if heights[other] > 0 else 0. for other in others]
            weights = tuple(1. if self.settings.equalize else weight for weight in peaks)
            key = lambda hz: (hz, amplitudes[site])
            return Neighbours(coarse[:, others] * np.asarray(peaks), weights,
                              lambda hz, count: np.asarray(measured[key(hz)][:count])[:, others])

        revision = 1  # the declaration's
        for site, trace in enumerate(coarse.T):
            used = kept.used = defaultdict(int)
            centre, width = lines[site]

            def watch(readings, line):
                # The live preview: this site's readings and its fitted line, after every fit.
                nonlocal revision
                revision += 1
                commit({FINE_PREVIEW.name: fine_preview(context, unit, readings, line, centre, width, revision)})
            def sample(hz):
                check_cancelled(context)
                key = (hz, amplitudes[site])
                repetition = used.get(key, 0)  # a setting is one it used once it has light there
                if repetition == len(measured[key]):
                    context.report_progress(f"Refining spot {site + 1}/{len(fit.sites)} · {hz} Hz")
                    measured[key].append(fit.signals(expose(hz, amplitude=amplitudes[site])))
                used[key] += 1
                return float(measured[key][repetition][site])

            kept.results.append(refine_peak(frequencies, trace, sample, mode=self.settings.stop_mode,
                                            tolerance=self.settings.tolerance, crosstalk=neighbours(site), watch=watch))

    def _light(self, context, expose, fit, measured, played, title):
        """Every site's mean light at each (frequency, amplitude) played, taking exposures up to the count."""
        for index, key in enumerate(played, 1):
            while len(measured[key]) < CROSSTALK_REPEATS:
                check_cancelled(context)
                context.report_progress(f"{title} at {key[0]} Hz", current=index, total=len(played))
                measured[key].append(fit.signals(expose(key[0], amplitude=key[1])))
        return {key: np.mean(measured[key], axis=0) for key in played}

    def _equalize(self, context, expose, fit, settings_hz, measured, amplitudes):
        """Raise each site's amplitude until its light at its setting (``settings_hz``, None: the site has
        none) is within the allowed spread of the brightest's at the test amplitude; at most the card's limit.
        ``amplitudes`` is changed in place; returns the review's note when the spread could not be closed.

        A round measures every site at its setting and amplitude, then moves each amplitude by the light it
        lacks, on the response its last two amplitudes measured (the square law before they have)."""
        settings = self.settings
        if not settings.equalize:
            return []
        test, tolerance = settings.amplitude, settings.equalize_tolerance_percent / 100
        sites = [site for site, hz in enumerate(settings_hz) if hz is not None]
        history = {site: [] for site in sites}  # (amplitude, light) at the site's setting

        def at_test(site):
            # The site's light at the test amplitude, on its measured response.
            amplitude, light = history[site][-1]
            return light * (test / amplitude) ** exponent(site)

        def exponent(site):
            pairs = [(a, b) for a, b in history[site] if b > 0]
            if len(pairs) >= 2 and pairs[-1][0] != pairs[-2][0]:
                (a1, b1), (a2, b2) = pairs[-2], pairs[-1]
                return float(np.clip(np.log(b2 / b1) / np.log(a2 / a1), .5, 4.))
            return POWER_LAW

        for round_ in range(1, EQUALIZE_ROUNDS + 1):
            played = sorted({(settings_hz[site], amplitudes[site]) for site in sites})
            light = self._light(context, expose, fit, measured, played, f"Equalizing (round {round_})")
            for site in sites:
                history[site].append((amplitudes[site], float(light[(settings_hz[site], amplitudes[site])][site])))
            lit = [site for site in sites if history[site][-1][1] > 0]
            if not lit:
                return ["Equalization: no site has measurable light at its setting"]
            # The brightest at the test amplitude sets the level; it is measured once it plays at that amplitude.
            brightest = max(lit, key=at_test)
            target = at_test(brightest)
            # A site still short at the card's limit is as even as it can be: it does not count.
            gaps = [history[site][-1][1] / target - 1 for site in lit]
            spread = max((abs(gap) for site, gap in zip(lit, gaps) if not (amplitudes[site] == AMPLITUDE_LIMIT and gap < 0)),
                         default=0.)
            if amplitudes[brightest] == test and spread <= tolerance:
                return []
            if round_ == EQUALIZE_ROUNDS:
                break
            moved = False
            for site in lit:
                amplitude, value = history[site][-1]
                wanted = amplitude * (target / value) ** (1 / exponent(site))
                new = int(min(AMPLITUDE_LIMIT, max(test, round(wanted))))
                moved |= new != amplitude
                amplitudes[site] = new
            if not moved:
                break
        return [f"Equalization: the light at the sites' settings still differs by up to {100 * spread:.1f}% "
                f"of the brightest's after {round_} rounds (allowed {settings.equalize_tolerance_percent:g}%)"]

    def _crosstalk(self, context, expose, fit, results, measured, amplitudes):
        """``matrix[i, j]``: waveguide j's light at site i's setting and amplitude over its light at its own.

        Measured at the settings the run chose, every waveguide in each exposure, with the earlier stages'
        exposures there reused; a site with no setting has an empty row and column."""
        chosen = [None if result["measured_peak_hz"] is None else (result["measured_peak_hz"], amplitude)
                  for result, amplitude in zip(results, amplitudes, strict=True)]
        light = self._light(context, expose, fit, measured, sorted({key for key in chosen if key is not None}), "Cross-talk")
        matrix = np.full((len(chosen), len(chosen)), np.nan)
        for i, played in enumerate(chosen):
            for j, own in enumerate(chosen):
                # The diagonal is one by definition; left empty, the colour scale spans the cross-talk.
                if i != j and played is not None and own is not None and light[own][j] > 0:
                    matrix[i, j] = light[played][j] / light[own][j]
        return matrix

    def _map_rows(self, point, kept):
        """One row a site the coarse sweep found, refined or not."""
        fit, frequencies, coarse, amplitudes = kept.fit, kept.coarse_hz, kept.coarse, kept.amplitudes
        rows = []
        oy, ox = point.roi_origin_yx
        by, bx = point.binning_yx
        for i, (x, y) in enumerate(fit.sites):
            result = kept.result(i)
            seed, coarse_note = measured_peak(frequencies, coarse[:, i])
            row = {k: v for k, v in result.items() if k not in ("frequencies_hz", "samples", "marked_counts")}
            row["review"] = ([f"Coarse sweep: {coarse_note}"] if coarse_note else []) + list(result["review"])
            # What the spatial fit noticed is for the operator; the line fit alone decides the frequency.
            row["review"].extend(fit.site_review[i])
            row.update(site=i + 1, sensor_x_px=float(ox + bx * x), sensor_y_px=float(oy + by * y),
                       coarse_peak_hz=frequencies[seed])
            if self.settings.equalize and result["measured_peak_hz"] is not None:
                # The site's equalized amplitude, which the final configuration gives its tone.
                row["amplitude"] = amplitudes[i]
                if amplitudes[i] == AMPLITUDE_LIMIT:
                    row["review"].append("Equalization: amplitude at the card's limit")
            rows.append(row)
        ordered = sorted((row for row in rows if row["measured_peak_hz"] is not None),
                         key=lambda row: row["measured_peak_hz"])
        for first, second in zip(ordered, ordered[1:]):
            if second["measured_peak_hz"] - first["measured_peak_hz"] < self.settings.minimum_gap_hz:
                for row, neighbour in ((first, second), (second, first)):
                    row["review"].append(f"Measured peak closer than minimum spacing to site {neighbour['site']}")
        return rows
