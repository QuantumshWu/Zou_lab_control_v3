"""Refine a detected local resonance using repeated optical measurements at addressable frequencies."""
from __future__ import annotations

import numpy as np
from scipy.stats import t

from .analysis import measured_peak


# Acquisition limits, not evidence of convergence. Adaptive comparisons spend the
# 5% error allowance across new points and repeated looks at each sample mean.
MAX_EXPOSURES = 240
REPEATS = (4, 8, 16)


def _grid(left, right, quantum):
    first, last = -(-int(left) // quantum), int(right) // quantum
    if first > last:
        return []
    return [int(k) * quantum for k in np.unique(np.rint(np.linspace(first, last, min(7, last-first+1))))]


def _peak_ceiling(x, low, high, left, right):
    """Upper envelope between commands, conditional on local concavity around the top.

    A secant to the left of a concave lobe extrapolates above it to the right.
    The next secant on the right supplies the other side of the envelope. Their
    intersection bounds a peak that could lie *between* two attainable settings.
    """
    # If the intervals rule out concavity on the supporting points, refine locally
    # or leave the intensity target unverified. Do not fit through that discrepancy.
    for i in range(max(1, left), min(len(x)-1, right+1)):
        chord = np.interp(x[i], [x[i-1], x[i+1]], [low[i-1], low[i+1]])
        if high[i] < chord:
            return None
    ceiling = max(high[left:right+1])
    for i in range(left, right):
        width = x[i+1] - x[i]
        slopes, intercepts = [], []
        if i > 0:
            slopes.append((high[i] - low[i-1]) / (x[i] - x[i-1]))
            intercepts.append(high[i])
        if i+2 < len(x):
            slope = (low[i+2] - high[i+1]) / (x[i+2] - x[i+1])
            slopes.append(slope)
            intercepts.append(high[i+1] - slope*width)
        if not slopes:
            return None
        offsets = [0., float(width)]
        if len(slopes) == 2 and slopes[0] != slopes[1]:
            cross = (intercepts[1] - intercepts[0]) / (slopes[0] - slopes[1])
            if 0 < cross < width:
                offsets.append(cross)
        for offset in offsets:
            ceiling = max(ceiling, min(b + m*offset for b, m in zip(intercepts, slopes)))
    return float(ceiling)


def refine_peak(coarse_hz, coarse_curve, sample, *, mode, tolerance, quantum_hz=1):
    """Return an actually tested setpoint, its measured curve and a target-specific bound.

    Frequency precision is in *commanded* Hz. It uses an enclosing bracket, under
    the assumption of a single local peak. Relative loss uses independent repeats
    and a locally concave peak top. Neither procedure assumes a Gaussian spectrum.
    """
    if mode not in ("intensity", "frequency") or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Select a positive frequency tolerance or relative intensity loss")
    if mode == "intensity" and tolerance >= 100:
        raise ValueError("Relative intensity loss must be below 100%")
    if quantum_hz < 1 or int(quantum_hz) != quantum_hz:
        raise ValueError("Frequency command increment must be a positive integer in Hz")
    quantum = int(quantum_hz)
    peak, coarse_note = measured_peak(coarse_hz, coarse_curve)
    levels = np.asarray(coarse_hz)
    left, right = levels[max(0, peak-2)], levels[min(len(levels)-1, peak+2)]
    window = _grid(left, right, quantum)
    seed = round(int(levels[peak]) / quantum) * quantum
    if left <= seed <= right:
        window = sorted(set(window) | {seed})
    readings = {}
    critical = {n: t.isf(.05 / (2*MAX_EXPOSURES), n-1) for n in REPEATS}
    bound_key = "frequency_error_bound_hz" if mode == "frequency" else "loss_bound_percent"
    reason = "Exposure limit reached before the requested precision was established"
    chosen = bound = None
    attempt = REPEATS[0]
    while window:
        needed = sum(max(0, attempt - len(readings.get(hz, ()))) for hz in window)
        if sum(map(len, readings.values())) + needed > MAX_EXPOSURES:
            break
        # Interleave settings so repeats do not all sample the same instant of a scan.
        for n in range(attempt):
            for hz in (window if n % 2 == 0 else reversed(window)):
                samples = readings.setdefault(hz, [])
                if len(samples) == n:
                    value = float(sample(hz))
                    if not np.isfinite(value):
                        raise ValueError(f"Non-finite waveguide signal at {hz} Hz")
                    samples.append(value)
        x = np.array(sorted(readings), dtype=np.int64)
        groups = [readings[k] for k in x]
        means = np.array([np.mean(g) for g in groups])
        half = np.array([critical[len(g)] * np.std(g, ddof=1) / np.sqrt(len(g)) for g in groups])
        low, high = means-half, means+half
        i, _ = measured_peak(x, low)  # choose a measured interior setting on a tied plateau
        chosen = int(x[i])
        below = np.flatnonzero(high < low[i])
        before, after = below[below < i], below[below > i]
        bound = None
        next_window = window
        if before.size and after.size and low[i] > 0:
            a, b = int(before[-1]), int(after[0])
            if mode == "frequency":
                bound = int(max(x[i] - x[a], x[b] - x[i]))
            else:
                ceiling = _peak_ceiling(x, low, high, a, b)
                # A static reflection inside the aperture adds to every frequency.
                # For a nonnegative optical response, even the dimmest sampled
                # setting upper-bounds the background. Using its upper confidence
                # endpoint is conservative if this scan never went completely dark.
                background = float(min(high))
                if ceiling is not None and ceiling > background and low[i] > background:
                    bound = float(100 * max(0., 1. - (low[i]-background)/(ceiling-background)))
            if bound is not None and bound <= tolerance:
                reason = ""
                break
            next_window = _grid(x[a], x[b], quantum)
            # A narrow peak can be asymmetric. Always keep its incumbent when
            # allocating confirmation frames on the new grid.
            next_window = sorted(set(next_window) | {chosen})
            if len(next_window) < 4 and all(half[j] == 0 for j in range(a,b+1)):
                reason = "Frequency command grid cannot resolve the requested target"
                break
        else:
            # A noisy coarse maximum can seed the wrong part of a broad lobe.
            # Extend an unbracketed side before spending more exposures there.
            lo = int(x[0]) if before.size else max(int(levels[0]), int(x[0] - (x[-1]-x[0])))
            hi = int(x[-1]) if after.size else min(int(levels[-1]), int(x[-1] + (x[-1]-x[0])))
            if lo < x[0] or hi > x[-1]:
                next_window = sorted(set(_grid(lo, hi, quantum)) | {chosen})
        if any(hz not in readings for hz in next_window):
            window, attempt = next_window, REPEATS[0]
        else:
            window = next_window
            more = [n for n in REPEATS if any(len(readings[hz]) < n for hz in window)]
            if not more:
                reason = ("No supported interior peak; inspect signal, noise and scan boundaries"
                          if not (before.size and after.size) else
                          "Noise, local peak shape or the command grid prevents confirmation")
                break
            attempt = more[0]
    if "Multiple comparable peaks" in coarse_note:
        reason = "Coarse scan contains multiple comparable resonances at this position"
    if not readings:
        reason = "No frequency command is available in the local scan window"
    elif max(low) <= 0 or max(low) <= min(high):
        chosen = bound = None
        reason = "No positive frequency-dependent signal could be confirmed above background and noise"
    x = sorted(readings)
    return {"frequencies_hz": x, "samples": [readings[hz] for hz in x],
            "measured_peak_hz": chosen, "converged": not reason, "review": [reason] if reason else [],
            bound_key: bound, "exposures": sum(map(len, readings.values()))}
