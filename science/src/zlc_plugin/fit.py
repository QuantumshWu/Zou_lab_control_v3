"""A run's fits, by the core's fit engine (PLUGIN_PROTOCOL.md section 5, ``run.fit``).

Python holds no model table: ``fit_models`` reads the core's catalogue once per process.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

_MODELS: dict[str, Mapping[str, Any]] | None = None


def fit_models(ask: Callable[..., Any] | None = None) -> Mapping[str, Mapping[str, Any]]:
    """The series fit models by id: ``{id, label, parameters: [{name, unit_relation}]}``.

    ``ask`` is how to reach the core: ``RunContext.core`` in a run, omitted in a draft query.
    """

    global _MODELS
    if _MODELS is None:
        if ask is None:
            from .host import core as ask
        _MODELS = {row["id"]: row for row in ask("fit_models")["models"]}
    return _MODELS


@dataclass(frozen=True)
class FitAnswer:
    """One row per cell. A failed cell has NaN ``values`` and ``errors``, ``success``
    False and its reason in ``messages``; a parameter the data do not determine has
    a NaN error in a successful cell."""

    parameters: tuple[str, ...]
    values: np.ndarray
    errors: np.ndarray
    success: np.ndarray
    reduced_chi_square: np.ndarray
    messages: tuple[str, ...]


def fit_request(model_id: str, x: Any, y: Any, sigma: Any = None, warm: Any = None, sigma_dof: Any = None,
                trials: Any = None) -> dict[str, Any]:
    """The ``run.fit`` request: ``y`` ``(cells, n)`` over ``x`` ``(n)``, ``sigma`` as ``y``,
    ``warm`` ``(cells, parameters)``, ``sigma_dof`` each sigma's degrees of freedom, as ``y``;
    ``trials`` as ``y``: each ``y`` is the proportion ``k / n`` of ``n`` Bernoulli trials (the
    mean of booleans), fitted by the binomial likelihood -- no sigma beside it."""

    x, y = np.asarray(x, dtype="<f8"), np.asarray(y, dtype="<f8")
    if x.ndim != 1 or y.ndim != 2 or y.shape[1] != x.size:
        raise ValueError(f"a fit takes y (cells, n) over x (n), not {y.shape} over {x.shape}")
    if sigma is not None:
        sigma = np.asarray(sigma, dtype="<f8")
        if sigma.shape != y.shape:
            raise ValueError(f"sigma has shape {sigma.shape}, not y's {y.shape}")
    if sigma_dof is not None:
        sigma_dof = np.asarray(sigma_dof, dtype="<f8")
        if sigma is None or sigma_dof.shape != y.shape:
            raise ValueError(f"sigma_dof has shape {sigma_dof.shape}; it stands beside a sigma, as y's {y.shape}")
    if trials is not None:
        trials = np.asarray(trials, dtype="<f8")
        if trials.shape != y.shape:
            raise ValueError(f"trials has shape {trials.shape}, not y's {y.shape}")
        if sigma is not None:
            raise ValueError("trials fix the noise of their proportions; a sigma beside them has no meaning")
    if warm is not None:
        warm = np.asarray(warm, dtype="<f8")
        if warm.ndim != 2 or warm.shape[0] != y.shape[0]:
            raise ValueError(f"warm has shape {warm.shape}, not (cells, parameters) for {y.shape[0]} cells")
    return {"model": str(model_id), "x": x, "y": y, "sigma": sigma, "warm": warm, "sigma_dof": sigma_dof, "trials": trials}


def image_fit_request(model_id: str, images: Any, origin: Any = None, warm: Any = None) -> dict[str, Any]:
    """The ``run.fit`` request of image patches: ``images`` ``(cells, height, width)``, pixel
    ``(row, column)`` of a patch at ``origin[cell] + (column, row)`` (``origin`` ``(cells, 2)``,
    x then y), NaN where a patch has no pixel; ``warm`` ``(cells, parameters)`` in the same
    coordinates as the answer, a row with a NaN being none."""

    images = np.asarray(images, dtype="<f8")
    if images.ndim != 3 or not images.shape[1] or not images.shape[2]:
        raise ValueError(f"an image fit takes patches (cells, height, width), not {images.shape}")
    if origin is not None:
        origin = np.asarray(origin, dtype="<f8")
        if origin.shape != (images.shape[0], 2):
            raise ValueError(f"origin has shape {origin.shape}, not ({images.shape[0]}, 2)")
    if warm is not None:
        warm = np.asarray(warm, dtype="<f8")
        if warm.ndim != 2 or warm.shape[0] != images.shape[0]:
            raise ValueError(f"warm has shape {warm.shape}, not (cells, parameters) for {images.shape[0]} cells")
    return {"model": str(model_id), "images": images, "origin": origin, "warm": warm}


def fit_images(model_id: str, images: Any, *, origin: Any = None, warm: Any = None) -> FitAnswer:
    """One independent fit per patch of ``images`` by the core's fit engine and an image model
    (``anisotropic_gaussian_center``, ``radial_gaussian_center``); see :func:`image_fit_request`.

    Inside a run it is that run's ``run.fit`` (``RunContext.fit_images``): the run's Stop ends
    the batch and raises here. Outside one (a test, an offline analysis) the local native
    helper solves it with the same engine."""

    from .services import _offline, current_context

    context = current_context()
    if context is not None:
        return context.fit_images(model_id, images, origin=origin, warm=warm)
    return fit_answer(_offline("run.fit", image_fit_request(model_id, images, origin, warm)))


def fit_series(model_id: str, x: Any, y: Any, *, sigma: Any = None, warm: Any = None, sigma_dof: Any = None,
               trials: Any = None) -> FitAnswer:
    """One independent fit per row of ``y`` ``(cells, n)`` over ``x`` ``(n)`` by the core's fit engine and
    a series model (``fit_models``: ``gaussian_offset``, ``lorentzian``, ...); see :func:`fit_request`.

    Inside a run it is that run's ``run.fit`` (``RunContext.fit``): the run's Stop ends the batch and
    raises here. Outside one (a test, an offline analysis) the local native helper solves it with the
    same engine."""

    from .services import _offline, current_context

    context = current_context()
    if context is not None:
        return context.fit(model_id, x, y, sigma, warm, sigma_dof, trials)
    return fit_answer(_offline("run.fit", fit_request(model_id, x, y, sigma, warm, sigma_dof, trials)))


#: The engine's Gaussian image models write ``exp(-(x - x0)^2 / R^2)``: a 1/e radius
#: ``R = sqrt(2) sigma`` of the standard deviation ``sigma`` a spot is stated in.
RADIUS_PER_SIGMA = float(np.sqrt(2.0))


def pixel_gaussian(shape: tuple[int, int], center_xy: Any, sigma_xy: Any) -> np.ndarray:
    """A spot of unit height as the engine's image models draw it on a ``shape`` frame: each pixel
    ``(row, column)``, centred on ``(column, row)`` and one wide, reads the Gaussian of standard
    deviations ``sigma_xy`` at ``center_xy`` averaged over its own area (what a camera pixel collects)."""

    def axis(count: int, centre: float, sigma: float) -> np.ndarray:
        radius = RADIUS_PER_SIGMA * float(sigma)
        edges = [(index - 0.5 - centre) / radius for index in range(count + 1)]
        # A pixel in one tail reads the difference of two small complements, as the engine does.
        tails = [math.erfc(a) - math.erfc(b) if a >= 0 and b >= 0 else math.erfc(-b) - math.erfc(-a) if a <= 0 and b <= 0
                 else math.erf(b) - math.erf(a) for a, b in zip(edges, edges[1:])]
        return radius * math.sqrt(math.pi) / 2.0 * np.asarray(tails)

    (x, y), (sx, sy) = center_xy, sigma_xy
    return np.outer(axis(shape[0], float(y), sy), axis(shape[1], float(x), sx))


@dataclass(frozen=True)
class GaussianSpots:
    """One row per patch: the spot's centre ``(x, y)`` and standard deviations
    ``(sigma_x, sigma_y)`` in the frame's pixels; NaN where ``fitted`` is False."""

    centers_xy: np.ndarray
    sigmas_xy: np.ndarray
    fitted: np.ndarray
    messages: tuple[str, ...]


def fit_gaussian_spots(patches: Any, origin: Any) -> GaussianSpots:
    """Each patch's one spot by the engine's ``anisotropic_gaussian_center`` (:func:`fit_images`),
    one batch for all of them.

    ``patches`` ``(cells, height, width)``, NaN where a patch has no pixel (cut at a frame's
    edge); ``origin`` ``(cells, 2)``, the frame position ``(x, y)`` of each patch's first
    pixel. The engine seeds each fit itself, bounds the centre to the patch's pixel centres
    and the width ``R`` to at least half a pixel; a patch it cannot fit is ``fitted`` False."""

    patches = np.asarray(patches, dtype="<f8")
    if patches.ndim == 3 and not patches.shape[0]:
        return GaussianSpots(np.empty((0, 2)), np.empty((0, 2)), np.zeros(0, dtype=bool), ())
    answer = fit_images("anisotropic_gaussian_center", patches, origin=origin)
    column = {name: index for index, name in enumerate(answer.parameters)}
    pick = lambda *names: answer.values[:, [column[name] for name in names]]  # noqa: E731
    fitted = answer.success & np.all(np.isfinite(answer.values), axis=1)
    centers = np.where(fitted[:, None], pick("center_x", "center_y"), np.nan)
    sigmas = np.where(fitted[:, None], pick("radius_x", "radius_y") / RADIUS_PER_SIGMA, np.nan)
    return GaussianSpots(centers, sigmas, fitted, answer.messages)


def spot_fit_request(images: Any, centers: Any, origin: Any = None, *, amplitudes: Any = None, radius: Any = None,
                     center_lower: Any = None, center_upper: Any = None, radius_bounds: Any = None,
                     amplitude_bounds: Any = None) -> dict[str, Any]:
    """The ``run.fit`` request of spot groups: ``images`` ``(cells, height, width)`` at ``origin`` as in
    :func:`image_fit_request`; ``centers`` ``(cells, spots, 2)``, each spot's start ``(x, y)`` in the
    frame's coordinates (a row of NaN pads a cell with fewer spots); ``amplitudes`` ``(cells, spots)``
    starting heights; ``radius`` ``(2)`` the starting 1/e radii; ``center_lower``/``center_upper``
    ``(cells, spots, 2)``; ``radius_bounds`` ``(2, 2)``; ``amplitude_bounds`` ``(2)`` (NaN: none)."""

    images = np.asarray(images, dtype="<f8")
    if images.ndim != 3 or not images.shape[1] or not images.shape[2]:
        raise ValueError(f"a spot fit takes patches (cells, height, width), not {images.shape}")
    cells = images.shape[0]
    centers = np.asarray(centers, dtype="<f8")
    if centers.ndim != 3 or centers.shape[0] != cells or centers.shape[2] != 2 or not centers.shape[1]:
        raise ValueError(f"centers has shape {centers.shape}, not ({cells}, spots, 2)")
    shapes = {"origin": (cells, 2), "amplitudes": centers.shape[:2], "radius": (2,), "center_lower": centers.shape,
              "center_upper": centers.shape, "radius_bounds": (2, 2), "amplitude_bounds": (2,)}
    given = {"origin": origin, "amplitudes": amplitudes, "radius": radius, "center_lower": center_lower, "center_upper": center_upper,
             "radius_bounds": radius_bounds, "amplitude_bounds": amplitude_bounds}
    request: dict[str, Any] = {"images": images, "centers": centers}
    for name, value in given.items():
        if value is not None:
            value = np.asarray(value, dtype="<f8")
            if value.shape != shapes[name]:
                raise ValueError(f"{name} has shape {value.shape}, not {shapes[name]}")
        request[name] = value
    return request


@dataclass(frozen=True)
class SpotsAnswer:
    """One row per cell. ``values``, ``errors`` and ``at_bound`` (whether the solve left a parameter
    on one of its bounds) by name: ``offset``, ``radius_x``, ``radius_y`` ``(cells,)``; ``amplitude``,
    ``center_x``, ``center_y`` ``(cells, spots)``, centres in the frame's coordinates. A failed cell
    and a padding spot are NaN; a failed cell has ``success`` False and its reason in ``messages``."""

    values: Mapping[str, np.ndarray]
    errors: Mapping[str, np.ndarray]
    at_bound: Mapping[str, np.ndarray]
    success: np.ndarray
    reduced_chi_square: np.ndarray
    messages: tuple[str, ...]


def spots_answer(reply: Mapping[str, Any]) -> SpotsAnswer:
    """The core's reply to a spot fit as arrays (null is NaN there)."""

    cells = len(reply["success"])
    def table(rows, dtype):
        return {name: np.asarray(value, dtype=dtype).reshape((cells,) if name in ("offset", "radius_x", "radius_y") else (cells, -1))
                for name, value in rows.items()}
    return SpotsAnswer(table(reply["values"], np.float64), table(reply["errors"], np.float64), table(reply["at_bound"], bool),
                       np.asarray(reply["success"], dtype=bool).reshape(cells),
                       np.asarray(reply["reduced_chi_square"], dtype=np.float64).reshape(cells), tuple(reply["messages"]))


def fit_spots(images: Any, centers: Any, *, origin: Any = None, **spots: Any) -> SpotsAnswer:
    """Each patch of ``images`` a group of Gaussian spots with a shared offset and shared widths,
    fitted together by the core's fit engine -- the image models' kernel with as many spots as
    the cell has; see :func:`spot_fit_request`. Inside a run it is that run's ``run.fit``
    (``RunContext.fit_spots``); outside one the local native helper solves it."""

    from .services import _offline, current_context

    context = current_context()
    if context is not None:
        return context.fit_spots(images, centers, origin=origin, **spots)
    return spots_answer(_offline("run.fit", spot_fit_request(images, centers, origin, **spots)))


@dataclass(frozen=True)
class SpotGroups:
    """One row per patch: each spot's centre ``(x, y)`` in the frame's pixels and height, the
    patch's shared standard deviations ``(sigma_x, sigma_y)`` and offset, NaN where ``fitted`` is
    False; and which of them the fit left on a bound (a centre if either coordinate is, the
    widths if either is)."""

    centers_xy: np.ndarray
    amplitudes: np.ndarray
    sigmas_xy: np.ndarray
    offsets: np.ndarray
    fitted: np.ndarray
    centers_at_bound: np.ndarray
    amplitudes_at_bound: np.ndarray
    sigmas_at_bound: np.ndarray
    messages: tuple[str, ...]


def fit_spot_groups(patches: Any, origin: Any, centers: Any, *, sigma: Any = None, sigma_bounds: Any = None,
                    center_reach: float | None = None, nonnegative: bool = False) -> SpotGroups:
    """Each patch's group of spots by :func:`fit_spots`, one batch for all of them, in standard
    deviations: ``centers`` ``(cells, spots, 2)`` start each spot (NaN rows pad a smaller group),
    ``sigma`` ``(sigma_x, sigma_y)`` starts the widths, ``sigma_bounds`` ``(low, high)`` bounds
    them, ``center_reach`` keeps each centre within that many pixels of its start, and
    ``nonnegative`` keeps every height at or above zero."""

    patches = np.asarray(patches, dtype="<f8")
    centers = np.asarray(centers, dtype="<f8")
    if patches.ndim == 3 and not patches.shape[0]:
        spots = centers.shape[1] if centers.ndim == 3 else 0
        return SpotGroups(np.empty((0, spots, 2)), np.empty((0, spots)), np.empty((0, 2)), np.empty(0), np.zeros(0, dtype=bool),
                          np.zeros((0, spots), dtype=bool), np.zeros((0, spots), dtype=bool), np.zeros(0, dtype=bool), ())
    options: dict[str, Any] = {}
    if sigma is not None:
        options["radius"] = RADIUS_PER_SIGMA * np.broadcast_to(np.asarray(sigma, dtype=float), (2,))
    if sigma_bounds is not None:
        options["radius_bounds"] = RADIUS_PER_SIGMA * np.tile(np.asarray(sigma_bounds, dtype=float), (2, 1))
    if center_reach is not None:
        options["center_lower"], options["center_upper"] = centers - center_reach, centers + center_reach
    if nonnegative:
        options["amplitude_bounds"] = np.array([0.0, np.inf])
    answer = fit_spots(patches, centers, origin=origin, **options)
    values, at_bound = answer.values, answer.at_bound
    fitted = answer.success & np.isfinite(values["offset"])
    keep = lambda array: np.where(fitted.reshape((-1,) + (1,) * (array.ndim - 1)), array, np.nan)  # noqa: E731
    return SpotGroups(keep(np.stack((values["center_x"], values["center_y"]), axis=-1)), keep(values["amplitude"]),
                      keep(np.column_stack((values["radius_x"], values["radius_y"])) / RADIUS_PER_SIGMA), keep(values["offset"]), fitted,
                      at_bound["center_x"] | at_bound["center_y"], at_bound["amplitude"].copy(),
                      at_bound["radius_x"] | at_bound["radius_y"], answer.messages)


def fit_answer(reply: Mapping[str, Any]) -> FitAnswer:
    """The core's reply as arrays (null is NaN there)."""

    parameters = tuple(reply["parameters"])
    cells = len(reply["success"])
    shape = (cells, len(parameters))
    return FitAnswer(parameters, np.asarray(reply["values"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["errors"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["success"], dtype=bool).reshape(cells),
                     np.asarray(reply["reduced_chi_square"], dtype=np.float64).reshape(cells), tuple(reply["messages"]))


__all__ = ["FitAnswer", "GaussianSpots", "RADIUS_PER_SIGMA", "SpotGroups", "SpotsAnswer", "fit_answer", "fit_gaussian_spots",
           "fit_images", "fit_models", "fit_request", "fit_series", "fit_spot_groups", "fit_spots", "image_fit_request", "pixel_gaussian",
           "spot_fit_request", "spots_answer"]
