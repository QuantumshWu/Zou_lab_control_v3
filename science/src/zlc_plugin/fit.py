"""A run's fits, by the core's fit engine (PLUGIN_PROTOCOL.md section 5, ``run.fit``).

Python holds no model table: ``fit_models`` reads the core's catalogue once per process.
"""

from __future__ import annotations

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


#: The engine's Gaussian image models write ``exp(-(x - x0)^2 / R^2)``: a 1/e radius
#: ``R = sqrt(2) sigma`` of the standard deviation ``sigma`` a spot is stated in.
RADIUS_PER_SIGMA = float(np.sqrt(2.0))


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


def fit_answer(reply: Mapping[str, Any]) -> FitAnswer:
    """The core's reply as arrays (null is NaN there)."""

    parameters = tuple(reply["parameters"])
    cells = len(reply["success"])
    shape = (cells, len(parameters))
    return FitAnswer(parameters, np.asarray(reply["values"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["errors"], dtype=np.float64).reshape(shape),
                     np.asarray(reply["success"], dtype=bool).reshape(cells),
                     np.asarray(reply["reduced_chi_square"], dtype=np.float64).reshape(cells), tuple(reply["messages"]))


__all__ = ["FitAnswer", "GaussianSpots", "RADIUS_PER_SIGMA", "fit_answer", "fit_gaussian_spots", "fit_images",
           "fit_models", "fit_request", "image_fit_request"]
