"""The discovery image, frequency-response Figures, and their measured site map."""
import numpy as np

from zlc_atom.data import snapshot_from_array
from zlc_atom.devices.addressing.config import FORMAT as ADDRESSING_CONFIGURATION, AwgConfig, CardConfig, Tone, awg_index
from zlc_atom.devices.addressing.store import ConfigStore
from zlc_atom.nodes._framework.frames import RUN_FINAL_FOLDER
from zlc_atom.nodes.camera.measurement import pixel_axes
from zlc_data import COMPONENT, AxisId, AxisSpec, SCAN_POINT, SITE
from zlc_plugin import DatasetOutputDeclaration, LiveDatasetOutput
from zlc_plugin.figures import AxisRef, CurvePlot, ImageFrame, ImagePlot, ImagePointOverlay, PlotLabels


NODE_NAME = "waveguide_frequency_calibration"
MAP_CONTRACT = "zlc.waveguide-frequency-map"
DISCOVERY_MAP = DatasetOutputDeclaration("response_image", "waveguide.modulation-image")
COARSE_CURVES = DatasetOutputDeclaration("coarse_curves", "waveguide.frequency-response")
FREQUENCY_AXIS = "waveguide.frequency"
SITE_AXIS = "waveguide.site"
#: The site being refined, live: its readings at each setting and the line fitted to them so far.
FINE_PREVIEW = DatasetOutputDeclaration("fine_preview", "waveguide.frequency-response")
SERIES_AXIS = "waveguide.series"
DETUNING_AXIS = "waveguide.detuning"
#: The fine preview's detuning axis, in the coarse line's widths (standard deviations) about its centre: the
#: same for every site, as a live output's coordinates are fixed at Start.  The design spans two widths, a
#: twice-widened one eight.
PREVIEW_WIDTHS = 12.
PREVIEW_STEP = .05
PREVIEW_SLOTS = int(round(2 * PREVIEW_WIDTHS / PREVIEW_STEP)) + 1


def _curve(context, frequencies, values, unit, signal, cell_axes=(), validity=None):
    axis = AxisSpec(AxisId(FREQUENCY_AXIS), "Frequency", SCAN_POINT, len(frequencies), tuple(frequencies), unit="Hz")
    return snapshot_from_array(values, producer=NODE_NAME, signal=signal, validity=validity,
                               point_axes=(axis,), cell_axes=cell_axes, value_unit=unit,
                               generation=context.generation, revision=1)


def modulation_response(minimum, maximum):
    """What the tone moved at each pixel: the brightest minus the darkest frame seen so far."""
    return maximum.astype(float) - minimum


def response_output(context, point, response, revision):
    """The response image as published: during the sweep, one revision per exposure, and at its end."""
    axes = pixel_axes(point, response.shape, producer=NODE_NAME)
    image = snapshot_from_array(response[None], producer=NODE_NAME, signal=DISCOVERY_MAP.name, cell_axes=axes,
                                generation=context.generation, revision=revision, value_unit=point.count_unit)
    return LiveDatasetOutput(DISCOVERY_MAP, image)


def _sites_axis(count):
    return AxisSpec(AxisId(SITE_AXIS), "Site", SITE, count, tuple(range(1, count + 1)))


def fine_preview(context, unit, readings, line, centre, width, revision):
    """One site's fine stage so far, for the live preview: series "readings" holds every reading at its
    setting (the preview shows their mean and its error), "fitted line" the line ``line`` (a function of
    frequency, or None before a fit) between the outer settings; along the detuning from the coarse line's
    ``centre`` in its ``width``s, each setting at the nearest step (a setting past the axis is not shown)."""
    from .adaptive import MAX_EXPOSURES  # the refinement's code, imported when it runs, never at plugin discovery
    detuning = np.linspace(-PREVIEW_WIDTHS, PREVIEW_WIDTHS, PREVIEW_SLOTS)
    values = np.zeros((MAX_EXPOSURES, PREVIEW_SLOTS, 2), dtype=np.float32)
    valid = np.zeros(values.shape, dtype=bool)
    slots = {hz: int(round((hz - centre) / width / PREVIEW_STEP + (PREVIEW_SLOTS - 1) / 2)) for hz in readings}
    filled = np.zeros(PREVIEW_SLOTS, dtype=int)
    for hz, slot in sorted(slots.items()):
        if 0 <= slot < PREVIEW_SLOTS:
            group = readings[hz][:MAX_EXPOSURES - filled[slot]]
            values[filled[slot]:filled[slot] + len(group), slot, 0] = group
            valid[filled[slot]:filled[slot] + len(group), slot, 0] = True
            filled[slot] += len(group)
    if line is not None and len(slots) > 1:
        span = (min(slots.values()) <= np.arange(PREVIEW_SLOTS)) & (np.arange(PREVIEW_SLOTS) <= max(slots.values()))
        values[0, span, 1] = line(centre + width * detuning[span])
        valid[0, span, 1] = np.isfinite(values[0, span, 1])
    axis = AxisSpec(AxisId(DETUNING_AXIS), "Detuning from the coarse line (its widths)", SCAN_POINT, PREVIEW_SLOTS,
                    tuple(detuning.tolist()))
    series = AxisSpec(AxisId(SERIES_AXIS), "series", COMPONENT, 2, (0, 1), coordinate_labels=("readings", "fitted line"))
    data = snapshot_from_array(values, producer=NODE_NAME, signal=FINE_PREVIEW.name, point_axes=(axis,),
                               cell_axes=(series,), value_unit=unit, validity=valid,
                               generation=context.generation, revision=revision)
    return LiveDatasetOutput(FINE_PREVIEW, data)


def declare_outputs(context, point):
    """The response image and the fine preview, stated before the camera's first frame begins the run.

    The monitor's first frame is the run's first commit, and the core takes no output it was not
    told of then, nor an event of another shape than it was told.  The image is the armed camera's
    frame shape.  The coarse curves are not an output: how many frequencies and sites they hold is
    known only after the sweep, so they are kept in the run's coarse Figure.  The fine preview is along the
    detuning in each site's own line widths for the same reason.
    """
    image = response_output(context, point, np.zeros(tuple(point.frame_shape_yx)), 1)
    context.declare_output(DISCOVERY_MAP.name, image.snapshot.block.schema, storage="latest")
    preview = fine_preview(context, point.count_unit, {}, None, 0., 1., 1)
    context.declare_output(FINE_PREVIEW.name, preview.snapshot.block.schema, storage="latest")


def coarse_outputs(context, point, response, frequencies, signals):
    """The sweep's last response image (already published) and its coarse curves, for the Figures."""
    outputs = {DISCOVERY_MAP.name: response}
    count = signals.shape[1]
    if count:
        curves = _curve(context, frequencies, signals[None], point.count_unit, COARSE_CURVES.name, (_sites_axis(count),))
        outputs[COARSE_CURVES.name] = LiveDatasetOutput(COARSE_CURVES, curves)
    return outputs


def addressing_configuration(awg, rows, amplitude):
    """The run's result as the addressing card's own configuration, nothing else in it: the scanned output's
    tones are the waveguides whose peak frequency the run measured, tone k the k-th in site order (by coarse peak
    frequency), labelled by its site.  Each tone is on at a custom amplitude: the site's equalized one, or without
    equalization the run's test amplitude.
    A measured peak whose tolerance the run could not confirm is still the best setting measured: it is a tone
    too, and the waveguide map says how far it is confirmed and why (only a site with no peak has no tone)."""
    confirmed = [row for row in sorted(rows, key=lambda row: row["site"]) if row["measured_peak_hz"] is not None]
    number = awg_index(awg)
    tones = tuple(Tone(index, int(row["measured_peak_hz"]), label=f"waveguide {row['site']}",
                       idle_mode="custom", idle_custom=int(row.get("amplitude", amplitude)))
                  for index, row in enumerate(confirmed))
    return CardConfig().with_awg(AwgConfig(number, tones))


def _crosstalk_image(context, matrix):
    """The cross-talk matrix as an image: rows the site whose setting played, columns the site lit."""
    count = len(matrix)
    played = AxisSpec(AxisId("waveguide.played_site"), "Setting of site", SITE, count, tuple(range(1, count + 1)))
    lit = AxisSpec(AxisId("waveguide.lit_site"), "Light in site", SITE, count, tuple(range(1, count + 1)))
    valid = np.isfinite(matrix)
    return snapshot_from_array(np.where(valid, matrix, 0.)[None], producer=NODE_NAME, signal="crosstalk",
                               cell_axes=(played, lit), validity=valid[None], value_unit="1",
                               generation=context.generation, revision=1), played, lit


def save_results(context, point, kept, rows, review, configuration=None):
    """Save ``kept`` (task.py's ``_Measured``): the waveguide map, the addressing card's ``configuration`` -- a run
    that did not finish has none -- and a Figure of each thing measured."""
    # Keep the measured frequencies even if a later Figure cannot be rendered.
    document = {"format": MAP_CONTRACT, "version": 1, "sites": rows}
    notes = list(review)
    if not rows and kept.fit is not None:
        notes.append("No resolved waveguide positions in the coarse sweep. Inspect the discovery Figure.")
    if notes:
        document["review"] = notes
    context.artifacts.write_json(context.run_directory / "waveguide_map.json", document,
                                 name="waveguide_map", role="summary", contract_id=MAP_CONTRACT)
    path = None
    if configuration is not None:
        final = context.run_directory / RUN_FINAL_FOLDER
        final.mkdir(parents=True, exist_ok=True)
        # Written by the addressing card's own store: the file its Device Control opens (Open config).
        store = ConfigStore(final / "addressing_configuration.json")
        store.save(configuration)
        path = store.path
        context.register_artifact("artifact_path", path, role="final", contract_id=ADDRESSING_CONFIGURATION)
    directory = context.run_directory / "figures"
    directory.mkdir(parents=True, exist_ok=True)

    def figure(name, data, spec, **recipe):
        png, archive = context.save_figure(directory / f"{name}.png", plot_input=data, spec=spec,
                                           source={"task": context.instance_id, "report": name}, **recipe)
        context.register_artifact(name + "_figure", archive, role="figure", contract_id="zlc.figure")
        if png is not None:
            context.register_artifact(name + "_preview", png, role="preview")

    image = kept.previews[DISCOVERY_MAP.name].snapshot
    y, x = image.block.schema.cell_domain.axes
    image_plot = ImagePlot(x=AxisRef.cell_data(str(x.axis_id)), y=AxisRef.cell_data(str(y.axis_id)),
                           labels=PlotLabels(title="Waveguide response across the coarse sweep (max − min)"))
    if rows:
        labels = tuple(str(row["site"]) for row in rows)
        overlay = ImagePointOverlay(1, [(row["sensor_x_px"], row["sensor_y_px"]) for row in rows],
                                    point_ids=labels, labels=labels)
        image = ImageFrame(image, overlay)
    figure("discovery", image, image_plot)
    if kept.crosstalk is not None and np.isfinite(kept.crosstalk).any():
        matrix, played, lit = _crosstalk_image(context, kept.crosstalk)
        figure("crosstalk", matrix, ImagePlot(
            x=AxisRef.cell_data(str(lit.axis_id)), y=AxisRef.cell_data(str(played.axis_id)),
            labels=PlotLabels(title="Cross-talk: light in each site at another site's setting, over its own")))
    frequency = AxisRef.point(FREQUENCY_AXIS)
    if rows:
        figure("coarse", kept.previews[COARSE_CURVES.name].snapshot,
               CurvePlot(x=frequency, group=AxisRef.cell_data(SITE_AXIS), labels=PlotLabels(
                   title="Coarse frequency sweep" + (" at each site's equalized amplitude (scaled by the light measured "
                                                     "at its peak)" if kept.equalized else ""))))
    for row in rows:
        site = row["site"]
        result = kept.result(site - 1)
        grid, samples = result["frequencies_hz"], result["samples"]
        if not grid:
            continue
        peak = row["measured_peak_hz"]
        refined = site <= len(kept.results)
        title = f"Site {site} · " + ("refinement not finished" if not refined else
                                     "no resolved response" if peak is None else f"selected setting {peak} Hz")
        if refined and not row["converged"]:
            title += " · tolerance unconfirmed"
        # Each repeat is an observed signal in the Figure. Ragged repeat counts
        # come from the adaptive acquisition; unused cells must not average in as zeros.
        values = np.zeros((max(map(len, samples)), len(grid)), dtype=float)
        valid = np.zeros_like(values, dtype=bool)
        for column, group in enumerate(samples):
            values[:len(group), column] = group
            valid[:len(group), column] = True
        curve = _curve(context, grid, values, point.count_unit, "fine_response", validity=valid)
        # The chosen setting is the plot's crosshair, on the fitted line's height there.
        marks = ([] if peak is None or result["marked_counts"] is None else
                 [{"kind": "crosshair", "value": [peak, result["marked_counts"]], "revision": 1, "facet_index": None}])
        figure(f"site_{site}_fine", curve,
               CurvePlot(x=frequency, labels=PlotLabels(title=title)), selectors=marks)

    return {"artifact_path": None if path is None else str(path), "sites_detected": len(rows)}
