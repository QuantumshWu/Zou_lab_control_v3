"""Locate fixed waveguide outputs and measure their frequency responses in camera counts."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.stats import median_abs_deviation

from zlc_atom.nodes.calibration import extract_psf_signals
from zlc_atom.nodes.calibration.calibration import _fit_gaussian_spot_2d


@dataclass(frozen=True)
class _Spot:
    x: float
    y: float
    sx: float
    sy: float
    frequency_index: int
    height: float


@dataclass
class _Region:
    window: tuple[slice, slice]
    output_indices: list[int]
    reducer: np.ndarray
    background: np.ndarray
    core_pixels: list[np.ndarray]


@dataclass
class SpatialFit:
    """Fixed centres in frame (x,y) pixels and joint, background-subtracted flux extraction windows."""

    sites: list[tuple[float, float]] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    site_review: list[list[str]] = field(default_factory=list)
    unassignable: set[int] = field(default_factory=set)
    _regions: list[_Region] = field(default_factory=list)

    def signals(self, frame) -> np.ndarray:
        """Solve all overlapping spots together, including when the scan is targeting only one."""
        values = np.empty(len(self.sites), dtype=float)
        for region in self._regions:
            raw = np.asarray(frame[region.window])
            self._check_saturation(region, raw)
            residual = raw.astype(float) - region.background
            values[region.output_indices] = region.reducer @ residual.ravel()
        return values

    def _check_saturation(self, region, pixels):
        """Track the digital ceiling only in a spot's modulating core, on coarse and fine acquisitions."""
        if region.background.dtype.kind != "u":
            return
        ceiling = np.iinfo(region.background.dtype).max
        # A permanently stuck/full pixel is already at the ceiling in the minimum image.
        clipped = ((pixels >= ceiling) & (region.background < ceiling)).ravel()
        if not clipped.any():
            return
        note = f"Camera saturation in the spot core (digital ceiling {ceiling} counts); peak height is clipped"
        for i, core in zip(region.output_indices, region.core_pixels):
            if clipped[core].any() and note not in self.site_review[i]:
                self.site_review[i].append(note)


def _detail(image, radius):
    smooth = ndimage.gaussian_filter(image, 0.8)
    return smooth - ndimage.gaussian_filter(smooth, max(2., 2. * radius))


def _response_windows(response, radius, sigma, neighbourhood):
    detail = _detail(response, radius)
    median = np.median(detail)
    noise = median_abs_deviation(detail, axis=None, scale="normal")
    floor = max(np.finfo(np.float32).eps * float(np.max(response)), 0.0)
    threshold = max(median + sigma * noise, floor)
    active = detail > threshold
    if not active.any():
        return [], threshold
    # Each component bounds a local group PLUS the surrounding PSF tails and background.
    # Dilation merges neighbouring patches before any sampling-frequency stack is held in RAM.
    pad = max(radius + 3, (neighbourhood + 1) // 2)
    supported = ndimage.maximum_filter(active, size=2 * pad + 1)
    structure = np.ones((3, 3), bool)
    # Turn components into disjoint rectangles. A diagonal line of spots can enclose another
    # component's bounding box; sampling both rectangles separately would count the same light twice.
    while True:
        labels, count = ndimage.label(supported, structure=structure)
        windows = ndimage.find_objects(labels)
        for window in windows:
            supported[window] = True
        if ndimage.label(supported, structure=structure)[1] == count:
            return windows, threshold


def _spot_candidates(cube, radius, threshold, sigma):
    """A spot can be visible at a single frequency even when its neighbour wins in the projection."""
    contrast = np.stack([_detail(frame, radius) for frame in cube])
    noise = median_abs_deviation(contrast, axis=(1, 2), scale="normal")
    levels = np.maximum(threshold, np.median(contrast, axis=(1, 2)) + sigma * noise)
    maxima = ((contrast > levels[:, None, None]) &
              (contrast == ndimage.maximum_filter(contrast, size=(3, 3, 3))))
    labels, count = ndimage.label(maxima, structure=np.ones((3, 3, 3), bool))
    candidates = []
    for t, y, x in ndimage.maximum_position(contrast, labels, np.arange(1, count + 1)):
        # A profile that merely rises and falls with read noise on the flank of a strong peak
        # is not independent evidence. Require prominence above the measured discovery floor.
        trace = contrast[:, y, x]
        peaks, _ = find_peaks(np.r_[-np.inf, trace, -np.inf], prominence=max(threshold, levels[t]) * .65)
        if not np.any(np.abs(peaks - 1 - t) <= 1):
            continue
        reach = max(3, radius + 1)
        height, width = cube.shape[1:]
        y0, y1 = max(0, y-reach), min(height, y+reach+1)
        x0, x1 = max(0, x-reach), min(width, x+reach+1)
        patch = cube[t, y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        offset = float(np.percentile(patch, 15))
        cx, cy, sx, sy, fitted = _fit_gaussian_spot_2d(
            patch, yy, xx, x0=x, y0=y, offset0=offset, amplitude=float(patch.max()-offset))
        if fitted and abs(cx-x) <= 1.5 and abs(cy-y) <= 1.5:
            candidates.append(_Spot(cx, cy, sx, sy, t, float(contrast[t, y, x])))
    return sorted(candidates, key=lambda spot: -spot.height)


def _spatial_model(spots, shape):
    yy, xx = np.indices(shape)
    psfs = []
    for spot in spots:
        psf = np.exp(-.5 * (((xx-spot.x)/spot.sx)**2 + ((yy-spot.y)/spot.sy)**2))
        psfs.append((psf / psf.sum()).ravel())
    # A shared planar background absorbs slowly varying illumination and a uniform offset per frame.
    columns = [*psfs, np.ones(xx.size)]
    if shape[1] > 1:
        columns.append((xx.ravel() - xx.mean()) / shape[1])
    if shape[0] > 1:
        columns.append((yy.ravel() - yy.mean()) / shape[0])
    return np.column_stack(columns)


def _core_pixels(spots, shape):
    """Half-maximum PSF cores; overlapping pixels belong to their nearest fitted centre in PSF widths."""
    y, x = np.indices(shape)
    radii = np.stack([((x-s.x)/s.sx)**2 + ((y-s.y)/s.sy)**2 for s in spots])
    closest = np.argmin(radii, axis=0)
    cores = []
    for i, radius in enumerate(radii):
        own = closest == i
        core = np.flatnonzero(own & (radius <= 2*np.log(2)))
        if not core.size and own.any():
            # For an undersampled spot the whole optical core may lie between pixel centres.
            core = np.array([np.argmin(np.where(own, radius, np.inf))])
        cores.append(core)
    return cores


def _refine_group(spots, cube, radius):
    """Alternate a joint linear flux fit with local centre fits on neighbour-subtracted peak frames."""
    if len(spots) < 2:
        return spots
    height, width = cube.shape[1:]
    peak_images = cube[[spot.frequency_index for spot in spots]].reshape(len(spots), -1).T
    reach = max(3, radius + 1)
    for _ in range(3):
        design = _spatial_model(spots, (height, width))
        flux, *_ = np.linalg.lstsq(design, peak_images, rcond=None)
        residual = peak_images - design @ flux
        updated = []
        for i, spot in enumerate(spots):
            if flux[i, i] <= 0:
                updated.append(spot)
                continue
            x, y = round(spot.x), round(spot.y)
            y0, y1 = max(0, y-reach), min(height, y+reach+1)
            x0, x1 = max(0, x-reach), min(width, x+reach+1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            own = (residual[:, i] + design[:, i] * flux[i, i]).reshape(height, width)[y0:y1, x0:x1]
            cx, cy, sx, sy, ok = _fit_gaussian_spot_2d(
                own, yy, xx, x0=spot.x, y0=spot.y, offset0=0., amplitude=own.max(),
                sigma0=.5*(spot.sx+spot.sy))
            if ok and np.hypot(cx-spot.x, cy-spot.y) < 1:
                updated.append(_Spot(cx, cy, sx, sy, spot.frequency_index, spot.height))
            else:
                updated.append(spot)
        displacement = max(np.hypot(a.x-b.x, a.y-b.y) for a, b in zip(spots, updated))
        spots = updated
        if displacement < .01:
            break
    return spots


def fit_scan_sites(response_image, minimum_image, frequencies_hz, frames, *,
                   min_distance_px: int, threshold_sigma: float, radius_px: int) -> SpatialFit:
    """Fit frequency-localized optical centres in the active parts of a coarse sweep.

    The image pair is the pixelwise max-minus-min and minimum of these same frames. Only
    the candidate regions are retained across the sweep. Centres are fitted in the exposure
    where each candidate peaks. The fitted spatial profiles then separate flux on later frames.
    """
    response = np.asarray(response_image, dtype=np.float32)
    baseline = np.asarray(minimum_image)
    frequencies = np.asarray(frequencies_hz)
    if (response.ndim != 2 or not response.size or response.shape != baseline.shape
            or not np.isfinite(response).all() or not np.isfinite(baseline).all()):
        raise ValueError("coarse response and minimum must be finite images of the same shape")
    if (frequencies.ndim != 1 or not len(frequencies) or not np.isfinite(frequencies).all()
            or np.any(np.diff(frequencies) <= 0)):
        raise ValueError("coarse frequencies must be finite, distinct and increasing")
    if min_distance_px < 1 or radius_px < 1 or not np.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("invalid discovery threshold, radius or spot separation")
    windows, cut = _response_windows(response, radius_px, threshold_sigma, min_distance_px)
    fit = SpatialFit()
    if not windows:
        return fit
    cubes = [np.empty((len(frequencies), *response[w].shape), dtype=np.float32) for w in windows]
    for t, frame in zip(range(len(frequencies)), frames, strict=True):
        if np.shape(frame) != response.shape:
            raise ValueError("a coarse frame changed shape")
        for w, cube in zip(windows, cubes):
            np.subtract(frame[w], baseline[w], dtype=np.float32, out=cube[t])

    for w, cube in zip(windows, cubes):
        candidates = _spot_candidates(cube, radius_px, cut, threshold_sigma)
        spots = []
        unresolved = set()
        for candidate in candidates:
            # A single spatial PSF commonly seeds neighbouring sampled frequencies. Merge only
            # within subpixel localisation tolerance; min_distance_px is not a spatial veto across frequencies.
            match = next((i for i, spot in enumerate(spots)
                          if np.hypot(candidate.x-spot.x, candidate.y-spot.y) <
                          min(.8, max(.4, .35 * min(spot.sx, spot.sy)))), None)
            if match is None:
                spots.append(candidate)
                continue
            spot = spots[match]
            first, last = sorted((spot.frequency_index, candidate.frequency_index))
            y, x = round(spot.y), round(spot.x)
            if last > first+1:
                trace = cube[first:last+1, y, x]
                if trace.min() < .6 * min(trace[0], trace[-1]):
                    unresolved.add(match)
        y0, x0 = w[0].start, w[1].start
        if not spots:
            continue
        spots = _refine_group(spots, cube, radius_px)
        notes = [["Unresolved spatial centre: separate frequency peaks share the same optical profile"]
                 if i in unresolved else [] for i in range(len(spots))]
        # When two fitted profiles cannot be separated, retain their stronger observed centre as
        # one ambiguous feature. Other independently measurable centres in this rectangle still get a row.
        while spots:
            design = _spatial_model(spots, cube.shape[1:])
            normalized = design / np.linalg.norm(design, axis=0)
            if design.shape[0] >= design.shape[1] and np.linalg.cond(normalized) <= 100:
                break
            if len(spots) == 1:
                fit.review.append(f"Unresolved optical profile at frame pixel ({spots[0].x+x0:.1f}, {spots[0].y+y0:.1f})")
                spots.clear()
                break
            profiles = normalized[:, :len(spots)]
            # Spots are ordered by seeding contrast, so the first in the pair is the stronger.
            i, j = np.unravel_index(np.argmax(np.triu(profiles.T @ profiles, 1)), (len(spots), len(spots)))
            notes[i] = ["Unresolved overlapping optical profiles: a unique site frequency cannot be assigned"]
            del spots[j], notes[j]
        if not spots:
            continue
        indices = list(range(len(fit.sites), len(fit.sites)+len(spots)))
        region = _Region(w, indices, np.linalg.pinv(design)[:len(spots)], baseline[w].copy(),
                         _core_pixels(spots, cube.shape[1:]))
        fit._regions.append(region)
        fit.sites.extend((spot.x+x0, spot.y+y0) for spot in spots)
        fit.site_review.extend(notes)
        fit.unassignable.update(i for i, problems in zip(indices, notes) if problems)
        # response is max-minus-min of the same raw exposures. This records a clipped coarse
        # peak even when no fine frequency revisits it or the caller does not replay every frame.
        fit._check_saturation(region, region.background.astype(float) + response[w])
    order = sorted(range(len(fit.sites)), key=lambda i: (fit.sites[i][1], fit.sites[i][0]))
    inverse = np.argsort(order)
    for region in fit._regions:
        region.output_indices = [int(inverse[i]) for i in region.output_indices]
    fit.sites = [fit.sites[i] for i in order]
    fit.site_review = [fit.site_review[i] for i in order]
    fit.unassignable = {int(inverse[i]) for i in fit.unassignable}
    return fit


def discover_sites(response_image, *, min_distance_px: int, threshold_sigma: float,
                   radius_px: int = 0) -> list[tuple[int, int]]:
    """Find spots in the per-pixel modulation across the scan, in frame (x, y) pixels."""
    response = np.asarray(response_image, dtype=np.float32)
    if response.ndim != 2 or not response.size or not np.isfinite(response).all():
        raise ValueError("the waveguide response must be a finite 2-D image")
    if min_distance_px < 1 or radius_px < 0 or not np.isfinite(threshold_sigma) or threshold_sigma <= 0:
        raise ValueError("invalid spot separation, measurement radius or discovery threshold")

    # Remove broad spatial changes in the illumination. Use a measured noise floor so a dim
    # waveguide can be found beside a much brighter one. A flat image has no positive maxima.
    smooth = ndimage.gaussian_filter(response, sigma=1.0)
    detail = smooth - ndimage.gaussian_filter(smooth, sigma=max(2.0, 2 * radius_px))
    middle = np.median(detail)
    scatter = median_abs_deviation(detail, axis=None, scale="normal")
    cut = max(0.0, middle + threshold_sigma * scatter)
    maxima = (detail > cut) & (detail == ndimage.maximum_filter(detail, size=3))
    # A detected centre must have room for its whole integration box and local background.
    margin = radius_px + 1
    maxima[:margin] = maxima[-margin:] = False
    maxima[:, :margin] = maxima[:, -margin:] = False
    labels, count = ndimage.label(maxima, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return []
    # One centre even on the flat top of a saturated spot.
    centers = ndimage.center_of_mass(maxima, labels, np.arange(1, count + 1))
    ranked = sorted(((round(y), round(x)) for y, x in centers),
                    key=lambda yx: -detail[yx])
    blocked = np.zeros(response.shape, dtype=bool)
    sites = []
    for y, x in ranked:
        if blocked[y, x]:
            continue
        sites.append((x, y))
        y0, y1 = max(0, y - min_distance_px), min(blocked.shape[0], y + min_distance_px + 1)
        x0, x1 = max(0, x - min_distance_px), min(blocked.shape[1], x + min_distance_px + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        blocked[y0:y1, x0:x1] |= (yy - y)**2 + (xx - x)**2 < min_distance_px**2
    return sorted(sites, key=lambda xy: (xy[1], xy[0]))


def site_signals(frame, sites, *, radius_px: int) -> np.ndarray:
    """Sum each aperture after subtracting its local ring median, using the camera readout reducer."""
    if not len(sites):
        return np.empty(0, dtype=float)
    width = 2 * radius_px + 1
    weights = np.broadcast_to(1.0, (len(sites), width, width))
    return extract_psf_signals(frame, sites, kernels=weights, radius=radius_px,
                               padding=max(1, radius_px), background="annulus")


def measured_peak(frequencies_hz, signals) -> tuple[int, str]:
    """Index of an actually sampled maximum and any ambiguity to show during review."""
    frequencies = np.asarray(frequencies_hz)
    trace = np.asarray(signals, dtype=float)
    if (trace.ndim != 1 or not trace.size or frequencies.shape != trace.shape
            or not np.isfinite(trace).all() or not np.isfinite(frequencies).all()
            or np.any(frequencies[1:] <= frequencies[:-1])):
        raise ValueError("a peak needs finite counts at ordered, distinct frequencies")
    span = np.ptp(trace)
    highest = np.flatnonzero(trace == trace.max())
    # For equal, separated peaks choose a sampled frequency in the first peak. An average
    # of their frequencies can be a deep minimum where the waveguide is dark.
    breaks = np.flatnonzero(np.diff(highest) > 1)
    top = highest[:breaks[0] + 1] if breaks.size else highest
    index = int(top[(len(top) - 1) // 2])
    if span == 0:
        return index, "No measurable frequency contrast"
    issues = []
    if highest[0] == 0 or highest[-1] == len(trace) - 1:
        issues.append("Maximum at scan boundary")
    if len(top) > 1:
        issues.append("Flat maximum")
    # On a reasonably sampled curve the second differences remove a local slope.
    # Independent read noise of standard deviation s gives a scatter of sqrt(6)*s
    # in these differences. Flag a weak excursion for inspection; keep every measurement.
    if len(trace) >= 9:
        noise = median_abs_deviation(np.diff(trace, n=2), scale="normal") / np.sqrt(6.0)
        if span < 4 * noise:
            issues.append("Low contrast relative to point-to-point noise")
    # Flag a second peak reaching 80% of the excursion and separated by a dip
    # of at least 20%. Include endpoints, which scipy excludes as local maxima.
    peaks, _ = find_peaks(np.r_[-np.inf, trace, -np.inf], height=trace.max() - 0.2 * span,
                          prominence=0.2 * span)
    if len(peaks) > 1 or breaks.size:
        issues.append("Multiple comparable peaks")
    return index, "; ".join(issues)
