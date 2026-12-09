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
#: How many times more the settings' means may scatter than their repeats say and still shrink with more
#: repeats: drift between settings, which interleaved repeats average down (a real run's settings scatter
#: two to four times more than their repeats say, ``_points``).  Scatter beyond it is the line's shape --
#: a response the Gaussian does not follow -- which no number of repeats takes away.
REDUCIBLE_SCATTER = 4.
#: How many times the design may halve about the line's top when the Gaussian does not follow the line across
#: it: near its top any smooth peak is a Gaussian, so the fit on the settings about the top alone places the
#: peak and its curvature.
NARROWINGS = 3
SHAPE = ("The line's shape, not noise, limits the precision even on the settings about its top: its readings "
         "stand off the fitted line by far more than their repeats scatter, so more exposures cannot meet the "
         "tolerance")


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


def _top_width(readings, kept, warm, values, floor, critical):
    """The top's width at the narrowest its readings allow, ``(width, narrowest)`` in Hz: the width of the
    Gaussian of the line's height above ``floor`` that curves as the fit through the top's settings does.

    About its top alone a line's height, offset and width trade off and each is loose, but the curvature
    ``amplitude / sigma**2`` they make is not: its error is read by leaving out each setting in turn
    (jackknife), so it needs no shape beyond a smooth top."""
    def curvature(v):
        return v["amplitude"] / v["sigma"] ** 2
    height = values["amplitude"] + values["offset"] - floor
    bent = curvature(values)
    if not height > 0 or not bent > 0:
        return 0., 0.
    others = []
    for hz in kept:
        rest, _errors, _why = _fit(*_points(readings, [other for other in kept if other != hz]), warm)
        if rest is not None:
            others.append(curvature(rest))
    if len(others) < len(kept) - 1:
        return float(np.sqrt(height / bent)), 0.
    others = np.asarray(others)
    error = np.sqrt((len(others) - 1) / len(others) * np.sum((others - others.mean()) ** 2))
    return float(np.sqrt(height / bent)), float(np.sqrt(height / (bent + critical * error)))


def _loss(distance, narrowest):
    """Percent of a line's height lost at this distance from its centre, at its narrowest width."""
    return 100. if narrowest <= 0 else float(100 * (1 - np.exp(-.5 * (distance / narrowest) ** 2)))


@dataclass(frozen=True)
class Neighbours:
    """The other waveguides as minimal cross-talk weighs them.

    ``coarse``: their light in the coarse sweep, one column each in its order and each already weighted against
    this site's as the coarse sweep played them all at one amplitude; ``weights``: what each one's light in this
    site's exposures counts for against this site's; ``light(hz, count)``: their light in this site's first
    ``count`` exposures at ``hz``, an array (count, len(weights)) -- every exposure measures every site."""
    coarse: np.ndarray
    weights: tuple[float, ...]
    light: Callable[[int, int], np.ndarray]


#: Draws that carry the readings' noise into the cross-talk at each setting.
DRAWS = 400
#: The fine settings about the least cross-talk, in the design's spacing: four either side.
SPAN = tuple(range(-4, 5))
#: How far below its top (its height above its floor) the coarse sweep's least cross-talk may lie on a site's
#: line: the span of the line's own design, two widths either side of its centre.
LEAST_OWN = float(np.exp(-2.))
SHAPE_CROSSTALK = ("The other waveguides' light over this one's is not a smooth curve even on the settings closest about "
                   "the least cross-talk: more exposures cannot meet the tolerance")


def _running_mean(columns):
    """Each column's mean over three neighbouring settings (the ends over two): one coarse reading's noise
    thirded, the line, which spans many settings, unchanged."""
    columns = np.asarray(columns, dtype=float)
    if len(columns) < 3:
        return columns
    padded = np.concatenate([columns[:1], columns, columns[-1:]])
    return (padded[:-2] + padded[1:-1] + padded[2:]) / 3


def _coarse_least(coarse_hz, coarse_curve, others):
    """Where the coarse sweep's readings put the least cross-talk -- the largest other light over this site's,
    on the settings where this site has at least ``LEAST_OWN`` of its height -- and the coarse step (Hz).

    Read off the readings themselves: every coarse exposure measured every site, and no line shape is assumed
    for any (a waveguide's line has a long tail on one side the Gaussian does not have, 2026-12-09). Light the
    sweep cannot tell from none counts as one reading's noise, so a site no other one lights is set where it is
    brightest."""
    order = np.argsort(np.asarray(coarse_hz, dtype=float))
    hz = np.asarray(coarse_hz, dtype=float)[order]
    own = _running_mean(np.asarray(coarse_curve, dtype=float)[order])
    step = float(np.median(np.diff(hz))) if len(hz) > 1 else 1.
    peak = int(np.argmax(own))
    if not len(others) or not np.asarray(others).size:
        return int(hz[peak]), step
    others = np.asarray(others, dtype=float).reshape(len(order), -1)[order]
    noise = np.array([median_abs_deviation(np.diff(column), scale="normal") / np.sqrt(2) if len(column) > 2 else 0.
                      for column in others.T])
    leak = np.max(np.maximum(_running_mean(others), noise / np.sqrt(3)), axis=1)
    floor = float(np.median(own))
    level = floor + LEAST_OWN * (own[peak] - floor)
    left = peak
    while left > 0 and own[left - 1] >= level:
        left -= 1
    right = peak
    while right < len(own) - 1 and own[right + 1] >= level:
        right += 1
    span = np.arange(left, right + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(own[span] > 0, leak[span] / own[span], np.inf)
    return int(hz[span[int(np.argmin(ratio))]]), step


#: Points across the settings at which the least is sought.
GRID = 1001


def _parabola(x, y, error, at, rng, repeats):
    """``y`` (each with its ``error``, read off ``repeats`` degrees of freedom) as a parabola in ``x``, weighted
    least squares: its values at ``at``, DRAWS drawn from its uncertainty (Student t, the 5 % split over the
    looks), and the misfit -- how many times their errors the values stand off it, squared, per degree of
    freedom. A misfit beyond the errors widens the uncertainty, its Student t then on the fit's freedom."""
    centre, scale = float(np.mean(x)), float(max(np.ptp(x), 1.)) / 2
    design = np.vander((np.asarray(x, dtype=float) - centre) / scale, 3, increasing=True)
    grid = np.vander((np.asarray(at, dtype=float) - centre) / scale, 3, increasing=True)
    w = 1 / np.maximum(np.asarray(error, dtype=float), 1e-12) ** 2
    inverse = np.linalg.pinv(design.T @ (design * w[:, None]))
    coefficients = inverse @ (design.T @ (w * y))
    freedom = max(len(x) - 3, 1)
    misfit = float(w @ (y - design @ coefficients) ** 2) / freedom
    widen = t.isf(.05 / LOOKS, freedom if misfit > 1 else max(repeats, 1)) / norm.isf(.05 / LOOKS)
    draws = rng.multivariate_normal(coefficients, inverse * max(misfit, 1.) * widen ** 2, size=DRAWS,
                                    check_valid="ignore", method="eigh")
    return grid @ coefficients, draws @ grid.T, misfit


def _fitted_least(readings, window, neighbours, rng, quantum):
    """The setting of least cross-talk about ``window``, a bound (percent) on how far its cross-talk stands above
    the least, whether the curves' shapes rather than noise keep that bound up, whether the least lies at an end
    of the settings, and -- when the other waveguides' light there is below what the readings measure -- the
    most it may be there over this site's (else None).

    At a setting the cross-talk is the largest other light, by its weight, over this site's. Each other
    waveguide's light over this one's is a smooth curve whose logarithm is, near enough, a parabola -- exactly
    one for Gaussian lines -- so each is fitted as one to its readings' means on the window's settings where its
    light is measured (weighted by their errors), and this site's own light likewise: no line shape is assumed,
    and the settings' noise is averaged. Only the largest of the curves has kinks -- where two other waveguides
    light alike, which is where the least most often lies -- and it is taken after the fits, never smoothed
    over. A fit that misses its means by more than ``REDUCIBLE_SCATTER`` times their errors is not the curve:
    its shape, which repeats do not take away.

    Light the readings cannot tell from none counts as the most it may be: its upper bound (Student t, the 5 %
    split over the looks) on one reading's noise pooled over the settings -- the camera's, the same at every
    setting -- so a site no other one lights is set where it is brightest. The bound is the upper 5 % (split
    over the looks) of the excess in curves drawn from the fits' uncertainty."""
    # A setting read once has no error of its own: the fits take the settings read at least twice.
    settings = [hz for hz in sorted(readings) if window[0] <= hz <= window[-1] and len(readings[hz]) > 1]
    if len(settings) < 3:
        best = max(settings or readings, key=lambda hz: np.mean(readings[hz]))
        return int(best), None, False, False, None
    x = np.asarray(settings, dtype=float)
    weights = np.asarray(neighbours.weights, dtype=float)
    own, own_spread, leak, leak_error, ratio, ratio_spread, variance = [], [], [], [], [], [], []
    for hz in settings:
        mine = np.asarray(readings[hz], dtype=float)
        count = len(mine)
        light = np.asarray(neighbours.light(hz, count), dtype=float).reshape(count, -1) * weights
        own.append(mine.mean())
        own_spread.append(mine.std(ddof=1) / abs(mine.mean()) if mine.mean() else np.inf)
        leak.append(light.mean(axis=0))
        leak_error.append(light.std(axis=0, ddof=1) / np.sqrt(count))
        variance.append(light.var(axis=0, ddof=1) * (count - 1))
        # Each exposure's other light over its own: what reaches all of them at once (the light's power) cancels.
        with np.errstate(divide="ignore", invalid="ignore"):
            each = light / mine[:, None]
            ratio.append(each.mean(axis=0))
            ratio_spread.append(np.abs(each.std(axis=0, ddof=1) / each.mean(axis=0)))
    own, own_spread = np.asarray(own), np.asarray(own_spread)
    leak = np.asarray(leak).reshape(len(x), -1)
    leak_error = np.asarray(leak_error).reshape(len(x), -1)
    ratio = np.asarray(ratio).reshape(len(x), -1)
    ratio_spread = np.asarray(ratio_spread).reshape(len(x), -1)
    counts = np.array([len(readings[hz]) for hz in settings], dtype=float)
    freedom = int(np.sum(counts - 1))
    if not (own > 0).all():
        best = int(np.argmax(own))
        return int(x[best]), None, False, False, None
    # One reading's noise in each other waveguide, and the most its light may be when it is not measured, as
    # the settings' repeats read it (the fewest's, for the grid between them).
    noise = np.sqrt(np.sum(variance, axis=0) / freedom) if leak.size else np.zeros(0)
    critical = t.isf(.05 / LOOKS, freedom)
    floor = critical * noise[None, :] / np.sqrt(counts)[:, None]
    measured = leak > floor
    light = np.maximum(leak, floor)
    grid = np.unique(np.rint(np.linspace(x[0], x[-1], GRID) / quantum).astype(np.int64) * quantum).astype(float)
    # A setting's spread is read off a few repeats: none is taken as less than the settings' typical one.
    error = lambda spread, m: np.maximum(spread[m], np.median(spread[m])) / np.sqrt(counts[m])
    everywhere = np.ones(len(x), dtype=bool)
    own_curve, own_drawn, own_misfit = _parabola(x, np.log(own), error(own_spread, everywhere), grid, rng, freedom)
    shaped = own_misfit > REDUCIBLE_SCATTER ** 2
    least_floor = critical * noise / np.sqrt(counts.min())
    # The other waveguides that are the largest at a setting, or may be: the rest never set the cross-talk.
    largest = light.max(axis=1, keepdims=True) if light.size else np.zeros((len(x), 1))
    keep = np.any(light + 3 * leak_error >= largest, axis=0) if light.size else np.zeros(0, dtype=bool)
    curves, drawn, floors = [], [], []
    for j in range(leak.shape[1]):
        # The most this waveguide's unmeasured light may be, over this site's: the floor every curve stands on.
        floors.append((np.log(least_floor[j]) if least_floor[j] > 0 else -np.inf) - own_curve)
        m = measured[:, j]
        if not keep[j] or np.count_nonzero(m) < 3:
            continue
        curve, draws, misfit = _parabola(x[m], np.log(ratio[m, j]), error(ratio_spread[:, j], m), grid, rng,
                                         int(np.sum(counts[m] - 1)))
        shaped |= misfit > REDUCIBLE_SCATTER ** 2
        # Past its measured settings this waveguide's light is below what the readings measure: the floor's.
        outside = (grid < x[m][0]) | (grid > x[m][-1])
        curve[outside] = -np.inf
        draws[:, outside] = -np.inf
        curves.append(curve)
        drawn.append(draws)
    floor_curve = np.max(floors, axis=0) if floors else np.full(len(grid), -np.inf)
    floor_drawn = (np.max([np.log(f) for f in least_floor if f > 0], initial=-np.inf) - own_drawn)
    light_curve = np.max(curves, axis=0) if curves else np.full(len(grid), -np.inf)
    light_drawn = np.max(drawn, axis=0) if drawn else np.full((DRAWS, len(grid)), -np.inf)
    curve = np.exp(np.maximum(light_curve, floor_curve))
    drawn = np.exp(np.maximum(light_drawn, floor_drawn))
    # Of equal cross-talk the setting nearest this site's brightest measured one.
    brightest = x[int(np.argmax(own))]
    best = min(range(len(grid)), key=lambda k: (curve[k], abs(grid[k] - brightest)))
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = drawn[:, best] / drawn.min(axis=1)
    bound = float(100 * (np.quantile(excess, 1 - .05 / LOOKS, method="higher") - 1))
    edge = best in (0, len(grid) - 1) and len(grid) > 1
    below = float(curve[best]) if floor_curve[best] >= light_curve[best] else None
    return int(grid[best]), bound if np.isfinite(bound) else None, shaped, edge, below


def _take(readings, targets, repeats, sample):
    """``repeats`` readings at each target, interleaved so they do not all sample one instant of a drift, within
    the exposure limit: the last look takes what the limit leaves. False when nothing more can be taken."""
    spent = sum(map(len, readings.values()))
    needed = lambda count: sum(max(0, count - len(readings.get(hz, ()))) for hz in targets)
    if spent + needed(repeats) > MAX_EXPOSURES:
        repeats = 0
        while repeats < MAX_EXPOSURES and spent + needed(repeats + 1) <= MAX_EXPOSURES:
            repeats += 1
        if not needed(repeats):
            return False
    for n in range(repeats):
        for hz in (targets if n % 2 == 0 else reversed(targets)):
            samples = readings.setdefault(hz, [])
            if len(samples) == n:
                value = float(sample(hz))
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite waveguide signal at {hz} Hz")
                samples.append(value)
    return True


def _refine_crosstalk(coarse_hz, coarse_curve, sample, tolerance, quantum, neighbours, watch):
    """``refine_peak`` for minimal cross-talk: the setting where the other waveguides' light is least for this
    one's, by the readings alone.

    The coarse sweep places nine settings about its least; repeats are taken until the bound (``_fitted_least``)
    meets the tolerance. When the least lies at an edge of the settings, settings about it are measured; when the
    curves' shapes, not noise, keep the bound up, the settings halve their span about the least (``NARROWINGS``
    times at most) -- close enough about it, any smooth curve is a parabola."""
    least, step = _coarse_least(coarse_hz, coarse_curve, neighbours.coarse)
    peak, _note = measured_peak(coarse_hz, coarse_curve)
    warm = _coarse_line(coarse_hz, coarse_curve, peak)
    spacing = max(step / 2, quantum)
    rng = np.random.default_rng(0)
    readings = {}
    centre, repeats = least, FIRST_REPEATS
    looks = shifted = narrowed = 0
    chosen = bound = below = None
    reason, review = LIMIT, []
    while looks < LOOKS:
        window = sorted(hz for hz in {int(round((centre + k * spacing) / quantum)) * quantum for k in SPAN} if hz >= 0)
        if not _take(readings, window, repeats, sample):
            break
        chosen, bound, shaped, edge, below = _fitted_least(readings, window, neighbours, rng, quantum)
        if watch is not None:
            fitted, _errors, _why = _fit(*_points(readings, sorted(readings)), warm) if len(readings) > 4 else (None, None, "")
            watch(readings, None if fitted is None else lambda hz, v=fitted: _line(hz, v))
        if edge and shifted < RECENTRES:
            # The least lies at the measured settings' edge: measure about it.
            shifted += 1
            centre = chosen
            continue
        looks += 1
        if bound is not None and bound <= tolerance:
            reason = ""
            break
        if shaped:
            if narrowed < NARROWINGS and spacing / 2 >= quantum:
                # The curves' shapes, not noise: close about the least they are parabolas.
                narrowed += 1
                looks -= 1
                spacing /= 2
                centre, repeats = chosen, FIRST_REPEATS
                continue
            reason = SHAPE_CROSSTALK
            break
        repeats = 2 * max(len(readings[hz]) for hz in window)
    if reason:
        review.append(reason)
    if below is not None:
        review.append(f"The other waveguides' light at this setting is below what its readings measure: at most {100 * below:.2g}% "
                      "of this site's; the bound counts it as that much")
    settings = sorted(readings)
    return {"frequencies_hz": settings, "samples": [readings[hz] for hz in settings],
            "measured_peak_hz": chosen, "converged": not reason, "review": review,
            "crosstalk_excess_bound_percent": bound, "exposures": sum(map(len, readings.values())),
            # This site's light at the chosen setting, as its nearest measured setting read it.
            "marked_counts": None if chosen is None else float(np.mean(readings[min(readings, key=lambda hz: abs(hz - chosen))]))}


def refine_peak(coarse_hz, coarse_curve, sample, *, mode, tolerance, quantum_hz=1, crosstalk=None, watch=None):
    """The resonance's centre by a Gaussian line fitted to repeated readings on a design about it, and a
    bound on what setting the card to that centre costs: in Hz (``frequency``) or in peak intensity
    (``intensity``, percent of the line's height above its offset).

    ``crosstalk`` (``Neighbours``) chooses instead the setting of least cross-talk by the readings alone
    (``_refine_crosstalk``), ``tolerance`` then bounding in percent how far its cross-talk may stand above the least.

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
    if mode == "crosstalk":
        return _refine_crosstalk(coarse_hz, coarse_curve, sample, tolerance, quantum, crosstalk, watch)
    peak, _note = measured_peak(coarse_hz, coarse_curve)  # the map row states the coarse sweep's note
    warm = _coarse_line(coarse_hz, coarse_curve, peak)
    bound_key = {"frequency": "frequency_error_bound_hz", "intensity": "loss_bound_percent"}[mode]
    readings, dropped = {}, []
    window = _design(warm[3], warm[2], quantum)
    chosen = bound = values = None
    reason = LIMIT
    design_sigma = warm[2]
    looks = recentred = 0
    #: The design's width over the line's: below one once the fit keeps to the settings about the top.
    narrow = 1.
    repeats = FIRST_REPEATS
    while looks < LOOKS:
        window = [hz for hz in window if hz not in dropped]
        if not _take(readings, window, repeats, sample):
            break
        # Once narrowed, the fit takes the settings about the top alone.
        inside = lambda hz: hz not in dropped and (narrow == 1 or window[0] <= hz <= window[-1])
        while True:
            used = sorted(hz for hz in readings if inside(hz))
            values, errors, why = _fit(*_points(readings, used), warm)
            # About the top alone the settings are judged by the whole design's fit, which they passed.
            if values is None or len(used) <= 6 or narrow < 1:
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
        kept = sorted(hz for hz in readings if inside(hz))
        x, y = _points(readings, kept)
        if values is None:
            reason = f"The line shape could not be fitted: {why}"
            chosen = int(max(kept, key=lambda hz: np.mean(readings[hz])))
            break
        center, sigma = float(values["center"]), abs(float(values["sigma"]))
        warm = _warm(center, sigma, values["amplitude"], values["offset"])
        critical = t.isf(.025 / LOOKS, max(len(x) - 4, 1))
        chosen = int(round(center / quantum)) * quantum
        # About the top alone the height and the offset trade off: there the line need only open downward.
        if (values["amplitude"] <= 0 if narrow < 1 else values["amplitude"] - critical * errors["amplitude"] <= 0):
            # The coarse sweep saw a line the fine readings do not yet hold above their noise. Settings that
            # read flat may sit on the top of a line broader than the coarse sweep made it (one noisy
            # coarse sample narrows its half maximum): the design widens first, then takes more repeats;
            # if the exposure limit comes first, no frequency is claimed.
            reason = "No positive frequency-dependent signal could be confirmed above background and noise"
            chosen = bound = None
            if recentred < RECENTRES:
                recentred += 1
                design_sigma *= 2
                window = _design(float(np.mean(window)), design_sigma * narrow, quantum)
                continue
            looks += 1
            repeats = 2 * max(len(readings[hz]) for hz in window)
            continue
        reason = LIMIT
        placed = window[0] <= center <= window[-1] and abs(center - np.mean(window)) <= .5 * sigma * narrow
        # About the top alone the fit's width is loose, and the design's is set by the narrowing.
        if not placed or narrow == 1 and not .5 <= sigma / design_sigma <= 2:
            if recentred == RECENTRES:
                reason = "The fitted line keeps moving off the measured settings; inspect the curve"
                break
            # The design follows the line the fine readings found; the earlier readings stay in the fit.
            recentred += 1
            design_sigma = sigma if narrow == 1 else design_sigma
            window = _design(center, design_sigma * narrow, quantum)
            continue
        looks += 1
        distance = critical * errors["center"] + abs(chosen - center)
        narrowest = sigma - critical * errors["sigma"]
        if narrow < 1:
            sigma, narrowest = _top_width(readings, kept, warm, values, floor, critical)
        if mode == "frequency":
            bound = int(np.ceil(distance))
            allowed = tolerance
        else:
            bound = _loss(distance, narrowest)
            allowed = max(narrowest, sigma / 2) * np.sqrt(-2 * np.log(1 - tolerance / 100))
        if bound <= tolerance:
            reason = ""
            break
        # The centre's error is read from how the settings' means scatter about the line; repeats shrink only
        # the part noise and drift make of it (``REDUCIBLE_SCATTER``).  What stays is the line's shape: when it
        # alone keeps the bound past the tolerance, more repeats only spend exposures (a run of bright,
        # asymmetric lines took the limit, 240, on each of 14 sites, 2026-12-08).  Near its top the line is a
        # Gaussian whatever its wings do: the design halves about the top and the fit keeps to it.
        scatter = float(np.sum((y - _line(x, values)) ** 2) / max(len(x) - 4, 1))
        repeated = [np.var(readings[hz], ddof=1) / len(readings[hz]) for hz in kept if len(readings[hz]) > 1]
        noise = REDUCIBLE_SCATTER ** 2 * float(np.mean(repeated)) if repeated else scatter
        fixed = np.sqrt(max(scatter - noise, 0.) / scatter) if scatter > 0 else 0.
        # (The setting's rounding to the command quantum alone may already exceed the tolerance: that is no
        # shape's doing, and is left to the exposure limit as before.)
        off = abs(chosen - center)
        if fixed > .5 and narrow > .5 ** NARROWINGS:
            # The shape makes most of the scatter: the fit is not the line here.
            # The top is where the readings are brightest, not the centre of a line that misses them.
            floor = float(values["offset"]) if narrow == 1 else floor
            narrow /= 2
            recentred = 0
            looks -= 1
            window = _design(float(max(kept, key=lambda hz: np.mean(readings[hz]))), design_sigma * narrow, quantum)
            repeats = FIRST_REPEATS
            continue
        if off < allowed <= critical * errors["center"] * fixed + off:
            reason = SHAPE
            break
        # The rest narrows as one over the root of the repeats: take what the tolerance needs of it.
        reach = (allowed - off) / (critical * errors["center"])
        factor = (1 - fixed ** 2) / max(reach ** 2 - fixed ** 2, 1e-12)
        repeats = int(np.ceil(max(2., 1.2 * factor) * max(len(readings[hz]) for hz in window)))
    review = [reason] if reason else []
    if narrow < 1 and values is not None:
        review.append("The line is not Gaussian across the design: its peak is fitted on the settings within "
                      f"{window[0]}-{window[-1]} Hz alone")
    if dropped:
        review.append("Left out settings that stand off the line shape by more than "
                      f"{OUTLIER_ERRORS:g} times the others' typical miss: " + ", ".join(f"{hz} Hz" for hz in sorted(dropped)))
    settings = sorted(readings)
    # The fitted line's height at the chosen setting: where the site's Figure marks its choice.
    marked = None if chosen is None or values is None else float(_line(float(chosen), values))
    return {"frequencies_hz": settings, "samples": [readings[hz] for hz in settings],
            "measured_peak_hz": chosen, "converged": not reason, "review": review,
            bound_key: bound, "exposures": sum(map(len, readings.values())), "marked_counts": marked}
