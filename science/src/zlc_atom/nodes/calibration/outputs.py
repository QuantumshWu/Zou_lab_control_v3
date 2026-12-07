"""Calibration image presentation: the site review image and its overlay.

Its frames are the camera framework's (``camera.frames``, ``frames_snapshot``), live and on disk."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from zlc_data import (
    AxisId,
    AxisSpec,
    CoordinateFrameId,
    SPATIAL_X,
    SPATIAL_Y,
    DatasetComponentValidity,
    DatasetSchema,
    OwnedSnapshot,
    ValidityContract,
    ValueSchema,
)
from zlc_plugin import DatasetOutputDeclaration, LiveDatasetOutput

from zlc_atom.data import snapshot_from_array

if TYPE_CHECKING:
    from zlc_data.point_overlay import PointStatus
    from zlc_plugin.figures import ImagePointOverlay

    from .calibration import SiteMap

SITE_REVIEW_DECLARATION = DatasetOutputDeclaration(
    "site_review", "calibration.site-review"
)

def _image_axes(
    frame_shape: tuple[int, int],
    coordinate_frame: str | CoordinateFrameId,
    *,
    origin_yx: tuple[int, int] = (0, 0),
    binning_yx: tuple[int, int] = (1, 1),
) -> tuple[AxisSpec, AxisSpec]:
    """One image schema for Calibration live and FINAL publications.

    The pictures a calibration shows are crops of the same sensor the camera
    panel shows, so they are labelled the same way: in the sensor's own
    pixels.  Indexed from zero instead, the same trap read as two different
    places depending on which ROI the run happened to use, and two pictures of
    one lattice side by side disagreed about where it was.
    """

    height, width = (int(value) for value in frame_shape)
    origin_y, origin_x = (int(value) for value in origin_yx)
    step_y, step_x = (max(1, int(value)) for value in binning_yx)
    frame = (
        coordinate_frame
        if isinstance(coordinate_frame, CoordinateFrameId)
        else CoordinateFrameId(str(coordinate_frame))
    )
    return (
        AxisSpec(
            AxisId("calibration.image.y"),
            "y",
            SPATIAL_Y,
            height,
            coordinates=tuple(origin_y + step_y * index for index in range(height)),
            unit="pixel",
            coordinate_frame=frame,
        ),
        AxisSpec(
            AxisId("calibration.image.x"),
            "x",
            SPATIAL_X,
            width,
            coordinates=tuple(origin_x + step_x * index for index in range(width)),
            unit="pixel",
            coordinate_frame=frame,
        ),
    )


def site_map_image_overlay(
    image: OwnedSnapshot,
    site_map: SiteMap,
    *,
    revision: int,
    static_statuses: Sequence[PointStatus] | None = None,
) -> ImagePointOverlay:
    """Place one SiteMap's stable identities on an image's canonical axes.

    SiteMap centers are positions in the image array's own pixel indices.  The
    image Dataset owns where those indices lie on the sensor, including ROI
    origin and binning, so the neutral Plot geometry helper performs that one
    coordinate transform.  Calibration reports and Feedback figures can then
    share the same IDs, 1-based labels and ImagePointOverlay representation.
    """

    from zlc_data.point_overlay import image_point_overlay_geometry
    from zlc_plugin.figures import ImagePointOverlay

    from .calibration import SiteMap

    if not isinstance(site_map, SiteMap):
        raise TypeError("site_map must be SiteMap")
    site_axis = site_map.site_axis
    labels = tuple(
        str(site_axis.coordinate_at(index)) for index in range(site_map.n_sites)
    )
    geometry = image_point_overlay_geometry(
        image,
        site_map.centers_xy,
        site_map.site_ids,
        status_axis=site_axis,
        labels=labels,
        coordinates_are_indices=True,
    )
    return ImagePointOverlay(
        revision=revision,
        coordinates=geometry["coordinates_xy"],
        point_ids=tuple(geometry["point_ids"]),
        labels=tuple(geometry["labels"]),
        static_statuses=(
            None if static_statuses is None else tuple(static_statuses)
        ),
    )


def _generation_text(value: object) -> str:
    text = str(getattr(value, "value", value)).strip()
    if not text or text == "None":
        raise ValueError("calibration Dataset generation must be available")
    return text


def _with_component_validity(
    snapshot: OwnedSnapshot,
    axis_ids: tuple[AxisId, ...],
    mask: object,
) -> OwnedSnapshot:
    """Restate one snapshot's validity over named CELL axes.

    Whether a site is usable is a per-site fact.  Once SITE is a cell data
    axis, ``CellValidity`` cannot carry it: that mask is one flag per
    ``(repeat, point)`` cell, i.e. one flag covering every site at once.  The
    dataset already has the contract for this; it only has to be declared.
    """

    source = snapshot.block
    value_schema = source.schema.value_schema
    schema = DatasetSchema(
        source.schema.repeat_domain,
        source.schema.point_domain,
        source.schema.cell_domain,
        ValueSchema(
            ValidityContract.components(*axis_ids),
            value_schema.dtype,
            value_schema.value_unit,
            name=value_schema.name,
        ),
    )
    block = source.replacing(
        validity=DatasetComponentValidity(axis_ids, np.asarray(mask, dtype=bool)),
        schema=schema,
    )
    return OwnedSnapshot(block.ref(snapshot.ref.stream_generation), block)


def _snapshot(
    values: object,
    *,
    signal: str,
    generation: object,
    revision: int,
    validity_axis_ids: tuple[AxisId, ...] | None = None,
    validity_mask: object | None = None,
    point_axes: Sequence[AxisSpec] = (),
    cell_axes: Sequence[AxisSpec] = (),
    value_unit: str | None = None,
) -> OwnedSnapshot:
    snapshot = snapshot_from_array(
        values,
        producer="calibration",
        signal=signal,
        point_axes=point_axes,
        cell_axes=cell_axes,
        value_unit=value_unit,
        generation=_generation_text(generation),
        revision=revision,
    )
    if (validity_axis_ids is None) != (validity_mask is None):
        raise ValueError("component validity needs both its axes and its mask")
    if validity_axis_ids is not None:
        snapshot = _with_component_validity(
            snapshot, validity_axis_ids, validity_mask
        )
    return snapshot


def site_review_output(
    image: object,
    site_map: "SiteMap",
    *,
    origin_yx: tuple[int, int],
    binning_yx: tuple[int, int],
    generation: object,
    revision: int,
    value_unit: str | None,
) -> tuple[Mapping[str, object], LiveDatasetOutput]:
    """Publish one detected candidate SiteMap over its reference average."""

    values = np.asarray(image)
    if values.ndim != 2:
        raise ValueError("site review image must be two-dimensional")
    snapshot = _snapshot(
        values[np.newaxis, ...],
        signal=SITE_REVIEW_DECLARATION.name,
        cell_axes=_image_axes(
            tuple(values.shape),
            "sensor_pixel_xy",
            origin_yx=origin_yx,
            binning_yx=binning_yx,
        ),
        value_unit=value_unit,
        generation=generation,
        revision=revision,
    )
    from zlc_data.point_overlay import IMAGE_POINT_OVERLAY_GEOMETRY_RECORD, image_point_overlay_geometry

    site_axis = site_map.site_axis
    labels = tuple(
        str(site_axis.coordinate_at(index)) for index in range(site_map.n_sites)
    )
    geometry = image_point_overlay_geometry(
        snapshot,
        site_map.centers_xy,
        site_map.site_ids,
        status_axis=site_axis,
        labels=labels,
        coordinates_are_indices=True,
    )
    # The candidate's sites, drawn over its image; the run's facts are its run record's.
    return (
        {IMAGE_POINT_OVERLAY_GEOMETRY_RECORD: geometry},
        LiveDatasetOutput(SITE_REVIEW_DECLARATION, snapshot),
    )


def site_review_schema(
    frame_shape: tuple[int, int],
    *,
    origin_yx: tuple[int, int],
    binning_yx: tuple[int, int],
    value_unit: str | None,
) -> DatasetSchema:
    """The schema :func:`site_review_output` publishes for this crop, known before the image is."""

    return _snapshot(
        np.zeros((1, *frame_shape), dtype=np.float64),
        signal=SITE_REVIEW_DECLARATION.name,
        cell_axes=_image_axes(tuple(frame_shape), "sensor_pixel_xy", origin_yx=origin_yx, binning_yx=binning_yx),
        value_unit=value_unit,
        generation="schema",
        revision=0,
    ).block.schema


__all__ = [
    "SITE_REVIEW_DECLARATION",
    "site_review_output",
    "site_review_schema",
    "site_map_image_overlay",
]
