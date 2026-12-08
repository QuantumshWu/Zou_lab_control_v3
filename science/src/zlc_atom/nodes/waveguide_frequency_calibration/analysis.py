"""Locate fixed waveguide outputs and measure their frequency responses in camera counts."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.stats import median_abs_deviation

from zlc_plugin.fit import fit_gaussian_spots, pixel_gaussian

from zlc_atom.nodes.calibration import extract_psf_signals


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
    #: Each spot's unit-flux profile and the shared planar background, one column each, over the window's pixels.
    design: np.ndarray
    reducer: np.ndarray
    background: np.ndarray
    core_pixels: list[np.ndarray]
    #: ``design.T @ design``: a frame with clipped pixels solves the profiles' normal equations less those
    #: pixels' rows -- a few rows' products, not a least-squares solve over the whole window.
    gram: np.ndarray = None

    def __post_init__(self):
        if self.gram is None:
            self.gram = self.design.T @ self.design


@dataclass
class SpatialFit:
    """Fixed centres in frame (x,y) pixels and joint, background-subtracted flux extraction windows."""

    sites: list[tuple[float, float]] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    site_review: list[list[str]] = field(default_factory=list)
    _regions: list[_Region] = field(default_factory=list)

    def reorder(self, order) -> None:
        """Renumber the sites: site k becomes the one that was site ``order[k]``. A site ``order`` leaves out is
        no longer listed, but its profile stays in its region's joint fit: its light is still told apart from
        its neighbours'."""
        new = {old: k for k, old in enumerate(order)}
        for region in self._regions:
            region.output_indices = [new.get(i) for i in region.output_indices]
        self.sites = [self.sites[i] for i in order]
        self.site_review = [self.site_review[i] for i in order]

    def signals(self, frame) -> np.ndarray:
        """Solve all overlapping spots together, including when the scan is targeting only one."""
        values = np.empty(len(self.sites), dtype=float)
        for region in self._regions:
            listed = [(column, k) for column, k in enumerate(region.output_indices) if k is not None]
            if not listed:
                continue
            columns, indices = (list(part) for part in zip(*listed))
            raw = np.asarray(frame[region.window])
            residual = (raw.astype(float) - region.background).ravel()
            clipped = self._check_saturation(region, raw)
            if clipped is None:
                values[indices] = region.reducer[columns] @ residual
            else:
                # The camera's ceiling hides a core's height; the pixels it did not clip, read through each
                # spot's fitted profile, still fix it.
                # The same least squares as over the unclipped rows alone, by its normal equations: the whole
                # window's less the clipped rows'.  (Solving over every unclipped row took ~20 ms a frame;
                # an equalized scan's bright settings clip in most frames, 2026-12-08.)
                rows = region.design[clipped]
                gram = region.gram - rows.T @ rows
                projected = region.design.T @ residual - rows.T @ residual[clipped]
                solution, *_ = np.linalg.lstsq(gram, projected, rcond=None)
                values[indices] = solution[columns]
        return values

    def _check_saturation(self, region, pixels):
        """The pixels at the camera's digital ceiling (None if none), noting each spot whose core one is in."""
        if region.background.dtype.kind != "u":
            return None
        ceiling = np.iinfo(region.background.dtype).max
        clipped = (pixels >= ceiling).ravel()
        if not clipped.any():
            return None
        # A permanently stuck/full pixel is already at the ceiling in the minimum image: no spot's light.
        lit = clipped & (region.background < ceiling).ravel()
        note = (f"Camera saturation in the spot core (digital ceiling {ceiling} counts): its height is read from the "
                "unclipped pixels through its fitted profile")
        for i, core in zip(region.output_indices, region.core_pixels):
            if i is not None and lit[core].any() and note not in self.site_review[i]:
                self.site_review[i].append(note)
        return clipped


#: The standard deviation of a reading rounded to whole counts: no camera reads finer than its own step.
_QUANTIZATION = 1 / np.sqrt(12)
#: How many candidate fits or frames pass between two progress reports (Stop is asked at every one).
_REPORT_EVERY = 16


def _no_checkpoint(message, current, total):
    return None


def _patches(images, centres, reach):
    """The ``(2 reach + 1)``-square patch of ``images[k]`` round integer pixel ``centres[k]`` ``(x, y)``,
    NaN where it leaves the image, and each patch's origin: what :func:`fit_gaussian_spots` takes."""
    size = 2 * reach + 1
    height, width = images[0].shape if len(images) else (0, 0)
    patches = np.full((len(centres), size, size), np.nan)
    origin = np.empty((len(centres), 2))
    for k, ((x, y), image) in enumerate(zip(centres, images)):
        x0, y0 = x - reach, y - reach
        ya, yb, xa, xb = max(0, y0), min(height, y0 + size), max(0, x0), min(width, x0 + size)
        patches[k, ya - y0:yb - y0, xa - x0:xb - x0] = image[ya:yb, xa:xb]
        origin[k] = x0, y0
    return patches, origin


def _detail(image, radius):
    smooth = ndimage.gaussian_filter(image, 0.8)
    return smooth - ndimage.gaussian_filter(smooth, max(2., 2. * radius))


@lru_cache(maxsize=8)
def _detail_gain(radius):
    """How much of an independent per-pixel scatter survives :func:`_detail` (its kernel's root sum of squares)."""
    half = int(np.ceil(4 * max(2., 2. * radius))) + 4
    delta = np.zeros((2 * half + 1, 2 * half + 1))
    delta[half, half] = 1.
    return float(np.sqrt(np.sum(_detail(delta, radius) ** 2)))


def _detection_level(detail, valid, sigma, step, radius):
    """``sigma`` noise widths above the typical detail, measured where the camera really measured.

    A pixel the camera clipped (at its black level or its ceiling) in any coarse frame reads the same
    number whatever the light did, so it says nothing about the noise: counted, the half of a Mono8
    field sitting at 0 made the scatter a twentieth of a count.  The scatter is bounded below by the
    rounding to whole counts, and the level by one count, which is the smallest change a camera reads.
    """
    values = detail[valid] if valid is not None and valid.any() else detail.ravel()
    noise = max(float(median_abs_deviation(values, axis=None, scale="normal")), step * _QUANTIZATION * _detail_gain(radius))
    return max(float(np.median(values)) + sigma * noise, step)


def _response_windows(response, radius, sigma, neighbourhood, valid, step):
    detail = _detail(response, radius)
    floor = max(np.finfo(np.float32).eps * float(np.max(response)), 0.0)
    threshold = max(_detection_level(detail, valid, sigma, step, radius), floor)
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


def _places(seeds, shape):
    """How many separate places the seeds stand at: a seed one pixel from another is the same place."""
    mask = np.zeros(shape, dtype=bool)
    for _t, y, x in seeds:
        mask[y, x] = True
    return ndimage.label(mask, structure=np.ones((3, 3), bool))[1]


def _spot_candidates(cube, radius, threshold, sigma, *, valid=None, step=0., max_resonances=None,
                     checkpoint=_no_checkpoint):
    """A spot can be visible at a single frequency even when its neighbour wins in the projection.

    The cheap tests come first -- a level above the measured noise, a 3-D local maximum, a prominence
    in its own frequency trace, and light in its integration aperture above that aperture's measured
    noise -- and only the seeds that pass them are fitted.  Seeds at more separate
    places than the band and the minimum spacing can hold resonances are not light but noise: the run
    stops there and says so, instead of fitting each.
    """
    count_frames = len(cube)
    contrast = np.empty(cube.shape, dtype=np.float32)
    levels = np.empty(count_frames)
    for t, frame in enumerate(cube):
        if t % _REPORT_EVERY == 0:
            checkpoint("Locating spots · frames", t, count_frames)
        contrast[t] = _detail(frame, radius)
        levels[t] = max(threshold, _detection_level(contrast[t], valid, sigma, step, radius))
    maxima = ((contrast > levels[:, None, None]) &
              (contrast == ndimage.maximum_filter(contrast, size=(3, 3, 3))))
    labels, count = ndimage.label(maxima, structure=np.ones((3, 3, 3), bool))
    # The noise a pixel really shows across the sweep (most pixels see no spot at most frequencies),
    # never less than the rounding to whole counts.  A camera clipped at its black level shows less
    # than its read noise here, and a lone count or two of it is no spot: the aperture test reads the
    # light a spot of this radius would put in it.
    pixel_noise = max(float(np.median(cube.std(axis=0))), step * _QUANTIZATION)
    background = np.median(cube, axis=(1, 2))
    seeds = []
    for k, (t, y, x) in enumerate(ndimage.maximum_position(contrast, labels, np.arange(1, count + 1))):
        if k % (16 * _REPORT_EVERY) == 0:
            checkpoint("Locating spots · checking seeds", k, count)
        # A profile that merely rises and falls with read noise on the flank of a strong peak
        # is not independent evidence. Require prominence above the measured discovery floor.
        trace = contrast[:, y, x]
        peaks, _ = find_peaks(np.r_[-np.inf, trace, -np.inf], prominence=max(threshold, levels[t]) * .65)
        if not np.any(np.abs(peaks - 1 - t) <= 1):
            continue
        box = cube[t, max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        if box.sum() - box.size * background[t] > sigma * pixel_noise * np.sqrt(box.size):
            seeds.append((t, y, x))
    if max_resonances is not None and seeds:
        places = _places(seeds, cube.shape[1:])
        if places > max_resonances:
            raise ValueError(
                f"{places} separate places brighten somewhere in the sweep, but the band and the minimum spacing "
                f"between resonances hold at most {max_resonances}: they are noise, not waveguides. Check the "
                "camera's black level and exposure, or the minimum spacing")
    candidates = []
    reach = max(3, radius + 1)
    checkpoint(f"Locating spots · {len(seeds)} candidates", 0, len(seeds))
    patches, origin = _patches([cube[t] for t, _, _ in seeds], [(x, y) for _, y, x in seeds], reach)
    spots = fit_gaussian_spots(patches, origin)
    for (t, y, x), fitted, (cx, cy), (sx, sy) in zip(seeds, spots.fitted, spots.centers_xy, spots.sigmas_xy):
        if fitted and abs(cx-x) <= 1.5 and abs(cy-y) <= 1.5:
            candidates.append(_Spot(float(cx), float(cy), float(sx), float(sy), t, float(contrast[t, y, x])))
    return sorted(candidates, key=lambda spot: -spot.height)


def _spatial_model(spots, shape):
    """Each spot's profile as its fit drew it (averaged over each pixel), normalised to unit flux,
    and a shared planar background."""
    yy, xx = np.indices(shape)
    psfs = []
    for spot in spots:
        psf = pixel_gaussian(shape, (spot.x, spot.y), (spot.sx, spot.sy))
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


def _refine_group(spots, cube, radius, checkpoint=_no_checkpoint):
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
        checkpoint(f"Separating neighbouring spots · {len(spots)} spots", 0, len(spots))
        # Each spot with light of its own, refitted on its peak frame with its neighbours taken off.
        own = [i for i in range(len(spots)) if flux[i, i] > 0]
        patches, origin = _patches(
            [(residual[:, i] + design[:, i] * flux[i, i]).reshape(height, width) for i in own],
            [(round(spots[i].x), round(spots[i].y)) for i in own], reach)
        fits = fit_gaussian_spots(patches, origin)
        updated = list(spots)
        for i, ok, (cx, cy), (sx, sy) in zip(own, fits.fitted, fits.centers_xy, fits.sigmas_xy):
            spot = spots[i]
            if ok and np.hypot(cx-spot.x, cy-spot.y) < 1:
                updated[i] = _Spot(float(cx), float(cy), float(sx), float(sy), spot.frequency_index, spot.height)
        displacement = max(np.hypot(a.x-b.x, a.y-b.y) for a, b in zip(spots, updated))
        spots = updated
        if displacement < .01:
            break
    return spots


def _resolvable(spots, shape, notes, fit, origin):
    """The spots whose profiles a joint fit can tell apart; the stronger of each unresolvable pair stays.

    The normalised profiles' Gram matrix is formed once; each removal reads its sub-matrix, so the
    test costs one product over the pixels, not one decomposition over them per removed spot.
    """
    design = _spatial_model(spots, shape)
    normalized = design / np.linalg.norm(design, axis=0)
    gram = normalized.T @ normalized
    background = list(range(len(spots), design.shape[1]))
    keep = list(range(len(spots)))
    while keep:
        columns = keep + background
        eigenvalues = np.linalg.eigvalsh(gram[np.ix_(columns, columns)])
        # The condition number of the profiles is the root of their Gram matrix's.
        if (design.shape[0] >= len(columns) and eigenvalues[0] > 0
                and eigenvalues[-1] <= 100 ** 2 * eigenvalues[0]):
            break
        if len(keep) == 1:
            spot = spots[keep[0]]
            fit.review.append(f"Unresolved optical profile at frame pixel ({spot.x+origin[1]:.1f}, {spot.y+origin[0]:.1f})")
            keep.clear()
            break
        # Spots are ordered by seeding contrast, so the first in the pair is the stronger.
        i, j = np.unravel_index(np.argmax(np.triu(gram[np.ix_(keep, keep)], 1)), (len(keep), len(keep)))
        notes[keep[i]] = ["Overlapping optical profiles: this site's curve also holds its unresolved neighbour's light"]
        del keep[j]
    return [spots[k] for k in keep], [notes[k] for k in keep]


def fit_scan_sites(response_image, minimum_image, frequencies_hz, frames, *,
                   min_distance_px: int, threshold_sigma: float, radius_px: int,
                   max_resonances: int | None = None, checkpoint=_no_checkpoint) -> SpatialFit:
    """Fit frequency-localized optical centres in the active parts of a coarse sweep.

    The image pair is the pixelwise max-minus-min and minimum of these same frames. Only
    the candidate regions are retained across the sweep. Centres are fitted in the exposure
    where each candidate peaks. The fitted spatial profiles then separate flux on later frames.

    ``max_resonances`` is how many resonances the band can hold at the operator's minimum
    spacing; ``checkpoint(message, current, total)`` is called inside every long loop, to
    report progress and to raise when the run is stopped.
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
    fit = SpatialFit()
    valid, step = None, 0.
    if baseline.dtype.kind in "iu":
        # A camera counts in whole steps between its black level and its ceiling.
        digital = np.iinfo(baseline.dtype)
        step = 1.
        valid = (baseline > digital.min) & (baseline.astype(np.float32) + response < digital.max)
        if np.median(baseline) <= digital.min:
            fit.review.append(
                f"Black level clips the background: {np.mean(baseline <= digital.min):.0%} of the pixels read "
                f"{digital.min} counts in some coarse frame, so the noise there and spots dimmer than the black "
                "level are not measurable. Raise the camera's black level (offset)")
    windows, cut = _response_windows(response, radius_px, threshold_sigma, min_distance_px, valid, step)
    if not windows:
        return fit
    cubes = [np.empty((len(frequencies), *response[w].shape), dtype=np.float32) for w in windows]
    for t, frame in zip(range(len(frequencies)), frames, strict=True):
        if t % _REPORT_EVERY == 0:
            checkpoint("Locating spots · reading the sweep", t, len(frequencies))
        if np.shape(frame) != response.shape:
            raise ValueError("a coarse frame changed shape")
        for w, cube in zip(windows, cubes):
            np.subtract(frame[w], baseline[w], dtype=np.float32, out=cube[t])

    for w, cube in zip(windows, cubes):
        candidates = _spot_candidates(cube, radius_px, cut, threshold_sigma, valid=None if valid is None else valid[w],
                                      step=step, max_resonances=max_resonances, checkpoint=checkpoint)
        spots = []
        for candidate in candidates:
            # Two waveguides' outputs are never closer than the minimum spot separation: a candidate that
            # close to a stronger one is that waveguide, seen at another frequency (its fitted centre moves
            # a little as the tone sweeps or as the core saturates).
            if not any(np.hypot(candidate.x-spot.x, candidate.y-spot.y) < min_distance_px for spot in spots):
                spots.append(candidate)
        y0, x0 = w[0].start, w[1].start
        if not spots:
            continue
        spots = _refine_group(spots, cube, radius_px, checkpoint)
        notes = [[] for _ in spots]
        # When two fitted profiles cannot be separated, retain their stronger observed centre as
        # one ambiguous feature. Other independently measurable centres in this rectangle still get a row.
        spots, notes = _resolvable(spots, cube.shape[1:], notes, fit, (y0, x0))
        if not spots:
            continue
        design = _spatial_model(spots, cube.shape[1:])
        indices = list(range(len(fit.sites), len(fit.sites)+len(spots)))
        region = _Region(w, indices, design, np.linalg.pinv(design)[:len(spots)], baseline[w].copy(),
                         _core_pixels(spots, cube.shape[1:]))
        fit._regions.append(region)
        fit.sites.extend((spot.x+x0, spot.y+y0) for spot in spots)
        fit.site_review.extend(notes)
        # response is max-minus-min of the same raw exposures. This records a clipped coarse
        # peak even when no fine frequency revisits it or the caller does not replay every frame.
        fit._check_saturation(region, region.background.astype(float) + response[w])
    fit.reorder(sorted(range(len(fit.sites)), key=lambda i: (fit.sites[i][1], fit.sites[i][0])))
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
