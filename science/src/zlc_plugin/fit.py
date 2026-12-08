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


@dataclass(frozen=True)
class FoundSpots:
    """The sites :func:`find_spots` found, strongest evidence first: each one's centre ``(x, y)``
    in the frames' pixels, its spot's standard deviations ``(sigma_x, sigma_y)`` (NaN where its
    fit did not measure them), how far its strongest evidence stands out of the noise in that
    evidence's sigmas, and the frame where its band-passed light is largest."""

    centers_xy: np.ndarray
    sigmas_xy: np.ndarray
    quality: np.ndarray
    brightest_frame: np.ndarray


def find_spots_request(frames: Any, *, count_step: float | None, spot_sigma: float, detection_sigma: float,
                       measurement_radius: int = 0, electrons_per_count: float | None = None) -> dict[str, Any]:
    """The ``run.fit`` request of a spot search (see :func:`find_spots`); ``frames`` travel in their
    own storage, a ``(height, width)`` image as one frame."""

    frames = np.asarray(frames)
    if frames.ndim == 2:
        frames = frames[np.newaxis]
    if frames.ndim != 3 or 0 in frames.shape:
        raise ValueError(f"a spot search takes frames (frames, height, width), not {frames.shape}")
    if frames.dtype.kind not in "biuf":
        raise ValueError(f"a spot search takes real numbers, not {frames.dtype}")
    if count_step is not None and not (math.isfinite(float(count_step)) and float(count_step) >= 0.0):
        raise ValueError("count_step is the input's step: 1 for raw integer counts, 0 or None for continuous data")
    return {"frames": frames, "spot_sigma": float(spot_sigma), "detection_sigma": float(detection_sigma),
            "count_step": 0.0 if count_step is None else float(count_step), "measurement_radius": int(measurement_radius),
            "electrons_per_count": None if electrons_per_count is None else float(electrons_per_count)}


def found_spots(reply: Mapping[str, Any]) -> FoundSpots:
    """The core's reply to a spot search as arrays (null is NaN there)."""

    return FoundSpots(np.asarray(reply["centers_xy"], dtype=np.float64).reshape(-1, 2),
                      np.asarray(reply["sigmas_xy"], dtype=np.float64).reshape(-1, 2),
                      np.asarray(reply["quality"], dtype=np.float64).reshape(-1),
                      np.asarray(reply["brightest_frame"], dtype=np.int64).reshape(-1))


def find_spots(frames: Any, *, count_step: float | None, spot_sigma: float = 1.0, detection_sigma: float = 6.0,
               measurement_radius: int = 0, electrons_per_count: float | None = None) -> FoundSpots:
    """Where the spots of a stack of camera ``frames`` ``(frames, height, width)`` are, by the core's
    spot finder -- the one every task uses. The frames may be a time series (atoms loading and
    leaving) or a sweep (each spot lit in a few frames of many); integer or float, sent in their
    own storage.

    A place is a site by any of three evidences, each against a bar measured on the run's own
    background and set so that a run of pure background yields half a false site: the run's
    average, a change between neighbouring frames, or one frame's brightness. Every candidate is
    refined to a subpixel centre by the engine's spot groups (:func:`fit_spot_groups`'s kernel),
    and a candidate whose centre lies inside a stronger site's one-sigma core is that site.

    ``count_step`` is the input numbers' step and must be stated: 1 for raw integer counts, 0 or
    None for continuous data. Integer counts cannot measure a scatter below their rounding (a
    camera clipped at its black level reads most of the background as exactly 0), so every
    scatter is bounded below by ``count_step / sqrt(12)`` a pixel through its filter.
    ``spot_sigma`` is one spot's standard deviation in pixels; ``detection_sigma`` the least
    significance any evidence must reach; ``measurement_radius`` the box the caller will read
    round each site (no place nearer the border is a candidate); ``electrons_per_count``, when
    known, adds a source's photon noise to its frame changes. Site order is the caller's.

    Inside a run it is that run's ``run.fit`` (``RunContext.find_spots``; the frames go by shared
    block, and the run's Stop ends the search and raises here). Outside one the local native
    helper searches with the same engine, the frames inline in one request of at most 256 MB."""

    from .services import _offline, current_context

    request = find_spots_request(frames, count_step=count_step, spot_sigma=spot_sigma, detection_sigma=detection_sigma,
                                 measurement_radius=measurement_radius, electrons_per_count=electrons_per_count)
    context = current_context()
    if context is not None:
        return context.find_spots(request["frames"], **{key: value for key, value in request.items() if key != "frames"})
    return found_spots(_offline("run.fit", request))


def fit_answer(reply: Mapping[str, Any]) -> FitAnswer:
    """The core's reply as arrays (null is NaN there)."""

    parameters = tuple(reply["parameters"])
    cells = len(reply["success"])
    shape = (cells, len(parameters))
    return FitAnswer(parameters, np.asarray(reply["values"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["errors"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["success"], dtype=bool).reshape(cells),
                     np.asarray(reply["reduced_chi_square"], dtype=np.float64).reshape(cells), tuple(reply["messages"]))


__all__ = ["FitAnswer", "FoundSpots", "GaussianSpots", "RADIUS_PER_SIGMA", "SpotGroups", "SpotsAnswer", "find_spots",
           "find_spots_request", "fit_answer", "fit_gaussian_spots", "fit_images", "fit_models", "fit_request", "fit_series",
           "fit_spot_groups", "fit_spots", "found_spots", "image_fit_request", "pixel_gaussian", "spot_fit_request", "spots_answer"]
