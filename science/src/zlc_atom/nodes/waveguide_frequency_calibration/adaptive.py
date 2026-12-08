"""Find a waveguide's resonance by fitting its line shape to repeated optical measurements."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import median_abs_deviation, norm, t

from zlc_plugin.fit import fit_series

from .analysis import measured_peak


#: An acquisition limit per site, not evidence of convergence.
MAX_EXPOSURES = 240
#: Repeats per setting on the first look. A later look takes as many as the last one's interval says the
#: tolerance needs (at least twice as many), within the exposure limit.
FIRST_REPEATS = 4
#: Looks at most; the confirmation's 5 % error allowance is split over them.
LOOKS = 4
#: The fine settings, in widths (standard deviations) of the line about its centre: the flanks carry
#: the centre, the top the height, and the outer points the offset.
DESIGN = (-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.)
#: A setting whose mean stands this many times the other settings' typical miss off their line is not
#: the line: the card played another tone, or the camera another frame (a real run had one ~100 off).
#: On clean lines with drift the worst of nine settings reaches 7 at the 99th percentile and 10 at
#: most (300 simulated lines), so 10 never takes a real setting for a wrong one.
OUTLIER_ERRORS = 10.
#: How many times the design may move to a centre or width the fine data found elsewhere.
RECENTRES = 3
MODEL = "gaussian_offset"
LIMIT = "Exposure limit reached before the requested precision was established"


def _fit(x, y, warm):
    """The line through these readings: ``(values, errors, message)`` by parameter name, or ``(None, None, why)``."""
    answer = fit_series(MODEL, np.asarray(x, dtype=float), np.asarray(y, dtype=float)[None], warm=[warm])
    values = dict(zip(answer.parameters, answer.values[0]))
    errors = dict(zip(answer.parameters, answer.errors[0]))
    if not answer.success[0] or not all(np.isfinite(list(values.values()))):
        return None, None, answer.messages[0] or "the fit did not converge"
    if not all(np.isfinite(list(errors.values()))):
        return None, None, "these readings do not determine the line's parameters"
    return values, errors, ""


def _line(x, values):
    return values["amplitude"] * np.exp(-.5 * ((x - values["center"]) / values["sigma"]) ** 2) + values["offset"]


def _points(readings, settings):
    """The settings and the mean of each one's readings, as the fit takes them: ``(x, y)``.

    One point per setting, not per reading: the readings of one setting share whatever the light did
    while they were taken (a real run's settings scatter about the line two to four times more than
    their repeats say), so the line's errors are read from how the settings scatter.
    """
    settings = sorted(settings)
    return np.asarray(settings, dtype=float), np.array([np.mean(readings[hz]) for hz in settings])


def _warm(center, sigma, amplitude, offset):
    # The engine's parameter order for gaussian_offset: amplitude, offset, sigma, center.
    return [float(amplitude), float(offset), float(sigma), float(center)]


def _coarse_line(coarse_hz, coarse_curve, peak):
    """A first centre and width from the coarse sweep: the curve about its sampled maximum, fitted once,
    then again without the readings that stand far off the line (a frame of another tone)."""
    levels = np.asarray(coarse_hz, dtype=float)
    curve = np.asarray(coarse_curve, dtype=float)
    floor = float(np.median(curve))
    half = (curve[peak] + floor) / 2
    left = peak
    while left > 0 and curve[left - 1] > half:
        left -= 1
    right = peak
    while right < len(curve) - 1 and curve[right + 1] > half:
        right += 1
    step = float(np.median(np.diff(levels))) if len(levels) > 1 else 1.
    width = max(float(levels[right] - levels[left]), step)
    sigma = width / 2.355
    keep = np.flatnonzero(np.abs(levels - levels[peak]) <= 3 * width)
    warm = _warm(levels[peak], sigma, curve[peak] - floor, floor)
    for _ in range(2):
        if len(keep) < 5:
            break
        values, _errors, _why = _fit(levels[keep], curve[keep], warm)
        if values is None or values["amplitude"] <= 0 or not levels[keep[0]] <= values["center"] <= levels[keep[-1]]:
            break
        residual = curve[keep] - _line(levels[keep], values)
        scatter = median_abs_deviation(residual, scale="normal")
        # A width under one coarse step is a single sample's spike, which the coarse grid cannot tell from
        # a line: the design then spans the half-maximum estimate's narrowest, one step.
        warm = _warm(values["center"], max(abs(values["sigma"]), step / 2.355), values["amplitude"], values["offset"])
        if not scatter > 0:
            break
        kept = keep[np.abs(residual) <= OUTLIER_ERRORS * scatter]
        if len(kept) == len(keep):
            break
        keep = kept
    return warm


def _design(center, sigma, quantum):
    # A width of at least one increment keeps five distinct settings, one more than the line's parameters.
    sigma = max(sigma, quantum)
    settings = np.rint((center + np.asarray(DESIGN) * sigma) / quantum).astype(np.int64) * quantum
    return sorted(set(int(hz) for hz in settings if hz >= 0))


def coarse_line(coarse_hz, coarse_curve):
    """The line the coarse sweep alone gives a site: ``(centre, width)`` in Hz, its Gaussian's."""
    peak, _note = measured_peak(coarse_hz, coarse_curve)
    warm = _coarse_line(coarse_hz, coarse_curve, peak)
    return warm[3], warm[2]


def _loss(distance, narrowest):
    """Percent of a line's height lost at this distance from its centre, at its narrowest width."""
    return 100. if narrowest <= 0 else float(100 * (1 - np.exp(-.5 * (distance / narrowest) ** 2)))


@dataclass(frozen=True)
class Neighbours:
    """The other waveguides as minimal cross-talk weighs them.

    ``lines``: each one's line (centre, width) from the coarse sweep; ``weights``: what its light counts for
    against this site's; ``light(hz, count)``: their light in this site's first ``count`` exposures at ``hz``,
    an array (count, len(lines)) -- every exposure measures every site."""
    lines: tuple[tuple[float, float], ...]
    weights: tuple[float, ...]
    light: Callable[[int, int], np.ndarray]


#: Parameter draws that carry the fits' uncertainty into the cross-talk at each setting.
DRAWS = 400


def _gauss(x, centre, width):
    return np.exp(-.5 * ((np.asarray(x, dtype=float) - centre) / width) ** 2)


def _drawn_line(x, y, repeats, shape_x, shape_grid, rng):
    """``y`` as ``a * shape + b`` (least squares, each setting weighted by its repeats): the line on the grid,
    DRAWS lines drawn from the fit's uncertainty (Student t over the settings' scatter), and the line's
    uncertainty at each grid point (one standard error, by the same t)."""
    design = np.column_stack([shape_x, np.ones_like(shape_x)])
    weights = np.asarray(repeats, dtype=float)
    normal = design.T @ (design * weights[:, None])
    coefficients = np.linalg.pinv(normal) @ (design.T @ (weights * y))
    residual = y - design @ coefficients
    freedom = max(len(y) - 2, 1)
    covariance = float(weights @ residual ** 2) / freedom * np.linalg.pinv(normal)
    widen = t.isf(.05 / LOOKS, freedom) / norm.isf(.05 / LOOKS)
    drawn = rng.multivariate_normal(coefficients, covariance * widen ** 2, size=DRAWS, check_valid="ignore", method="eigh")
    at = np.column_stack([shape_grid, np.ones_like(shape_grid)])
    error = widen * np.sqrt(np.maximum(np.einsum("gi,ij,gj->g", at, covariance, at), 0.))
    return coefficients[0] * shape_grid + coefficients[1], drawn[:, :1] * shape_grid + drawn[:, 1:], error


def _least_crosstalk(readings, dropped, values, neighbours, quantum):
    """The setting of least cross-talk among the measured ones' span, a bound (percent) on how far its
    cross-talk stands above the least, and the setting to measure toward when the least lies at the span's edge.

    Cross-talk at a setting is the largest other waveguide's light there, by its weight, over this site's:
    what a setting costs the others for each unit of this site's light, whatever amplitude plays it.  This
    site's light is its fitted line (centre and width held); each other's is its coarse line's shape plus a
    constant, fitted to its light in this site's exposures, and counted as at least that fit's error there:
    light the exposures cannot tell from none is not traded for this site's own.  The bound is the upper 5 % (split over the looks)
    of the excess in lines drawn from those fits' uncertainty."""
    used = sorted(hz for hz in readings if hz not in dropped)
    x = np.asarray(used, dtype=float)
    repeats = [len(readings[hz]) for hz in used]
    own = np.array([np.mean(readings[hz]) for hz in used])
    others = np.array([np.mean(neighbours.light(hz, len(readings[hz])), axis=0) for hz in used]).reshape(len(used), -1)
    low, high = int(np.ceil(x[0] / quantum)), int(np.floor(x[-1] / quantum))
    grid = np.unique(np.linspace(low, high, min(high - low + 1, 201)).round().astype(np.int64)) * quantum
    rng = np.random.default_rng(0)
    centre, width = float(values["center"]), abs(float(values["sigma"]))
    own_line, own_drawn, _error = _drawn_line(x, own, repeats, _gauss(x, centre, width), _gauss(grid, centre, width), rng)
    leak, leak_drawn = np.zeros(len(grid)), np.zeros((DRAWS, len(grid)))
    for index, ((other, spread), weight) in enumerate(zip(neighbours.lines, neighbours.weights, strict=True)):
        line, drawn, error = _drawn_line(x, others[:, index], repeats, _gauss(x, other, spread), _gauss(grid, other, spread), rng)
        leak = np.maximum(leak, weight * np.maximum(line, error))
        leak_drawn = np.maximum(leak_drawn, weight * np.maximum(drawn, error))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(own_line > 0, leak / own_line, np.inf)
        ratio_drawn = np.where(own_drawn > 0, leak_drawn / own_drawn, np.inf)
        # Where no other waveguide's light is measurable the brighter setting is the better.
        best = min(range(len(grid)), key=lambda k: (ratio[k], -own_line[k]))
        least = ratio_drawn.min(axis=1)
        excess = np.where(ratio_drawn[:, best] == least, 1., ratio_drawn[:, best] / least)
    # None: the least is not told from none at all, so no excess over it is bounded.
    bound = float(100 * (np.quantile(excess, 1 - .05 / LOOKS, method="higher") - 1))
    bound = bound if np.isfinite(bound) else None
    edge = best in (0, len(grid) - 1) and len(grid) > 1 and ratio[best] > 0 \
        and ratio[best] < ratio[1 if best == 0 else len(grid) - 2]
    return int(grid[best]), bound, int(grid[best]) if edge else None


def refine_peak(coarse_hz, coarse_curve, sample, *, mode, tolerance, quantum_hz=1, crosstalk=None, watch=None):
    """The resonance's centre by a Gaussian line fitted to repeated readings on a design about it, and a
    bound on what setting the card to that centre costs: in Hz (``frequency``) or in peak intensity
    (``intensity``, percent of the line's height above its offset).

    ``crosstalk`` (``Neighbours``) chooses instead the setting of least cross-talk (``_least_crosstalk``),
    ``tolerance`` then bounding in percent how far its cross-talk may stand above the least.  When the least
    lies at the edge of the measured settings, settings about it are measured too.

    ``watch``, if given, is told after every fit: the readings so far (setting: its readings) and the fitted
    line as a function of frequency (None when the fit failed).

    The coarse sweep places the design; the fine readings alone decide the result. A setting that
    stands off the line by many of its own errors is left out and named in the review. The bound is
    the fit's confidence interval (Student t, the 5 % allowance split over the looks); more repeats are
    taken until it meets the tolerance or the exposure limit is reached.
    """
    if mode not in ("intensity", "frequency", "crosstalk") or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Select a positive frequency tolerance or relative intensity loss")
    if mode == "crosstalk" and crosstalk is None:
        raise ValueError("Minimal cross-talk needs the other waveguides' lines")
    if mode == "intensity" and tolerance >= 100:
        raise ValueError("Relative intensity loss must be below 100%")
    if quantum_hz < 1 or int(quantum_hz) != quantum_hz:
        raise ValueError("Frequency command increment must be a positive integer in Hz")
    quantum = int(quantum_hz)
    peak, _note = measured_peak(coarse_hz, coarse_curve)  # the map row states the coarse sweep's note
    warm = _coarse_line(coarse_hz, coarse_curve, peak)
    bound_key = {"frequency": "frequency_error_bound_hz", "intensity": "loss_bound_percent",
                 "crosstalk": "crosstalk_excess_bound_percent"}[mode]
    readings, dropped = {}, []
    window = _design(warm[3], warm[2], quantum)
    chosen = bound = values = None
    reason = LIMIT
    design_sigma = warm[2]
    looks = recentred = shifted = 0
    #: Settings measured besides the design, toward the least cross-talk.
    extra = set()
    repeats = FIRST_REPEATS
    while looks < LOOKS:
        window = [hz for hz in window if hz not in dropped]
        targets = sorted((set(window) | extra) - set(dropped))
        spent = sum(map(len, readings.values()))
        needed = lambda count: sum(max(0, count - len(readings.get(hz, ()))) for hz in targets)
        if spent + needed(repeats) > MAX_EXPOSURES:
            # The last look takes what the limit leaves, if that is more than the settings already hold.
            repeats = max((len(readings.get(hz, ())) for hz in targets), default=0)
            while spent + needed(repeats + 1) <= MAX_EXPOSURES:
                repeats += 1
            if not needed(repeats):
                break
        # Interleave settings so repeats do not all sample the same instant of a drift.
        for n in range(repeats):
            for hz in (targets if n % 2 == 0 else reversed(targets)):
                samples = readings.setdefault(hz, [])
                if len(samples) == n:
                    value = float(sample(hz))
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite waveguide signal at {hz} Hz")
                    samples.append(value)
        while True:
            used = sorted(hz for hz in readings if hz not in dropped)
            values, errors, why = _fit(*_points(readings, used), warm)
            if values is None or len(used) <= 6:
                break
            # Each setting is judged against the line the others make (its deleted residual): with it in,
            # one wrong reading drags the whole line toward itself and hides among the rest. The yardstick
            # is how far the others' means sit off their line -- noise and any misfit of the line's shape
            # alike, so a real wing the Gaussian does not follow exactly is never taken for a wrong reading.
            off, suspect = 0., None
            for hz in used:
                rest = [other for other in used if other != hz]
                others, _errors, _why = _fit(*_points(readings, rest), warm)
                if others is None:
                    continue
                misses = np.array([np.mean(readings[other]) for other in rest]) - _line(np.asarray(rest, dtype=float), others)
                noise = np.std(readings[hz], ddof=1) / np.sqrt(len(readings[hz])) if len(readings[hz]) > 1 else 0.
                # The others' misses come from a line fitted to them (4 parameters), so they understate
                # the scatter by sqrt((n - 4) / n).
                spread = median_abs_deviation(misses, scale="normal") * np.sqrt(len(rest) / (len(rest) - 4))
                scale = max(spread, noise)
                distance = abs(np.mean(readings[hz]) - _line(float(hz), others)) / scale if scale > 0 else np.inf
                if distance > off:
                    off, suspect = distance, hz
            if not off > OUTLIER_ERRORS:
                break
            dropped.append(suspect)
        if watch is not None:
            fitted = values
            watch(readings, None if fitted is None else lambda hz: _line(hz, fitted))
        x, y = _points(readings, [hz for hz in readings if hz not in dropped])
        if values is None:
            reason = f"The line shape could not be fitted: {why}"
            chosen = int(max((hz for hz in readings if hz not in dropped), key=lambda hz: np.mean(readings[hz])))
            break
        center, sigma = float(values["center"]), abs(float(values["sigma"]))
        warm = _warm(center, sigma, values["amplitude"], values["offset"])
        critical = t.isf(.025 / LOOKS, max(len(x) - 4, 1))
        chosen = int(round(center / quantum)) * quantum
        if values["amplitude"] - critical * errors["amplitude"] <= 0:
            # The coarse sweep saw a line the fine readings do not yet hold above their noise. Settings that
            # read flat may sit on the top of a line broader than the coarse sweep made it (one noisy
            # coarse sample narrows its half maximum): the design widens first, then takes more repeats;
            # if the exposure limit comes first, no frequency is claimed.
            reason = "No positive frequency-dependent signal could be confirmed above background and noise"
            chosen = bound = None
            if recentred < RECENTRES:
                recentred += 1
                design_sigma *= 2
                window = _design(float(np.mean(window)), design_sigma, quantum)
                continue
            looks += 1
            repeats = 2 * max(len(readings[hz]) for hz in window)
            continue
        reason = LIMIT
        placed = window[0] <= center <= window[-1] and abs(center - np.mean(window)) <= .5 * sigma
        if not placed or not .5 <= sigma / design_sigma <= 2:
            if recentred == RECENTRES:
                reason = "The fitted line keeps moving off the measured settings; inspect the curve"
                break
            # The design follows the line the fine readings found; the earlier readings stay in the fit.
            recentred += 1
            design_sigma = sigma
            window = _design(center, sigma, quantum)
            continue
        looks += 1
        if mode == "crosstalk":
            chosen, bound, toward = _least_crosstalk(readings, dropped, values, crosstalk, quantum)
            if toward is not None and shifted < RECENTRES:
                # The least cross-talk lies past the measured settings: measure about it too.
                shifted += 1
                looks -= 1
                extra |= set(_design(toward, design_sigma, quantum))
                continue
            if bound is not None and bound <= tolerance:
                reason = ""
                break
            repeats = 2 * max(len(readings[hz]) for hz in targets)
            continue
        distance = critical * errors["center"] + abs(chosen - center)
        narrowest = sigma - critical * errors["sigma"]
        if mode == "frequency":
            bound = int(np.ceil(distance))
            allowed = tolerance
        else:
            bound = _loss(distance, narrowest)
            allowed = max(narrowest, sigma / 2) * np.sqrt(-2 * np.log(1 - tolerance / 100))
        if bound <= tolerance:
            reason = ""
            break
        # The interval narrows as one over the root of the repeats: take what it says the tolerance needs.
        shrink = critical * errors["center"] / max(allowed - abs(chosen - center), 1e-9 * allowed)
        repeats = int(np.ceil(max(2., 1.2 * shrink ** 2) * max(len(readings[hz]) for hz in window)))
    review = [reason] if reason else []
    if dropped:
        review.append("Left out settings that stand off the line shape by more than "
                      f"{OUTLIER_ERRORS:g} times the others' typical miss: " + ", ".join(f"{hz} Hz" for hz in sorted(dropped)))
    settings = sorted(readings)
    # The fitted line's height at the chosen setting: where the site's Figure marks its choice.
    marked = None if chosen is None or values is None else float(_line(float(chosen), values))
    return {"frequencies_hz": settings, "samples": [readings[hz] for hz in settings],
            "measured_peak_hz": chosen, "converged": not reason, "review": review,
            bound_key: bound, "exposures": sum(map(len, readings.values())), "marked_counts": marked}
