"""A camera and addressing card can measure a waveguide map on their own."""
from dataclasses import replace
from functools import lru_cache

from zlc_plugin import DeviceRequirement, NodeKind, NodeType
from zlc_plugin.figures import AxisRef

from zlc_atom.authoring import AuthoringChoice, AuthoringField, AuthoringSchema
from zlc_atom.devices.addressing.config import AMPLITUDE_LIMIT, AWGS, CHANNELS, INT32_MAX
from zlc_atom.devices.camera import CAMERA_PROTECTED_FIELDS
from zlc_atom.nodes._framework.descriptor import ArtifactOutputSpec, NodePreviewSpec
from zlc_atom.nodes.camera.authoring import IMAGE_AREA_TO_ROI
from zlc_data.units import DEFAULT_UNITS

from .outputs import COARSE_CURVES, DISCOVERY_MAP, FREQUENCY_AXIS, MAP_CONTRACT, NODE_NAME, SITE_AXIS
from .task import ScanSettings, WaveguideFrequencyCalibration


def _frequency_field(name, label, default=None, *, display="MHz", **options):
    return AuthoringField(name, "int", label, default, required=True, minimum=0 if name == "start_hz" else 1,
                          maximum=INT32_MAX, unit="Hz", display_unit=display, group="Frequency scan", **options)


def _response_area(selection, draft, context):
    # Our image's axes are the sensor's own pixels even after a software crop. The
    # camera geometry is in this run's own record, beside its addressing settings.
    geometry = {**context, **context.get("run_record", {})}
    if not geometry.get("sensor_shape_yx") or not geometry.get("binning_yx"):
        return None
    return IMAGE_AREA_TO_ROI.map_patch(selection, draft, geometry)


@lru_cache(maxsize=1)
def _frequency_units():
    family, base = DEFAULT_UNITS.family_and_prefix("Hz")
    return [{"value": symbol, "label": symbol, "group": family.symbol, "decade": prefix.exponent - base.exponent}
            for symbol in DEFAULT_UNITS.display_choices("Hz")
            for group, prefix in (DEFAULT_UNITS.family_and_prefix(symbol),)
            if group == family and 0 <= prefix.exponent <= 9]


def _editor_facts(values, resources, devices, source, bundle, artifacts):
    facts = {"editor": "stack", "editors": [], "unit_choices": {"Hz": _frequency_units()}}
    camera = (devices or {}).get("camera")
    if camera is not None:
        point = camera.working_point()
        facts["analysis_roi"] = {"sensor_shape_yx": list(point.sensor_shape_yx), "binning_yx": list(point.binning_yx)}
    return facts


SCHEMA = AuthoringSchema((
    AuthoringField("awg", "choice", "Output", 0, group="Single test tone", segmented=True,
                   choices=tuple(AuthoringChoice(output["awg"], output["label"]) for output in AWGS)),
    AuthoringField("tone_index", "int", "Tone index", 0, minimum=0, maximum=CHANNELS - 1, group="Single test tone"),
    AuthoringField("amplitude", "int", "Test amplitude (card code)", None, required=True,
                   minimum=1, maximum=AMPLITUDE_LIMIT, group="Single test tone"),
    _frequency_field("start_hz", "Start frequency"),
    _frequency_field("stop_hz", "Stop frequency"),
    _frequency_field("minimum_gap_hz", "Minimum spacing between resonances",
                     description="Sets the spacing of the initial sweep. Very narrow resonances can fall between measurements."),
    AuthoringField("stop_mode", "choice", "Refine until", "intensity", group="Frequency scan", segmented=True,
                   choices=(AuthoringChoice("intensity", "Intensity tolerance"), AuthoringChoice("frequency", "Frequency tolerance"))),
    AuthoringField("intensity_tolerance_percent", "float", "Allowed net peak intensity loss (%)", 2., minimum=0.,
                   maximum=100., enabled_when=("stop_mode", ("intensity",)), group="Frequency scan",
                   description="Stop when the remaining loss is within this percentage of the site's peak brightness above background."),
    _frequency_field("frequency_tolerance_hz", "Peak frequency error radius", 1000, display="kHz",
                     enabled_when=("stop_mode", ("frequency",))),
    AuthoringField("settle_seconds", "float", "Settle after changing frequency", 0.02, minimum=0,
                   unit="s", group="Acquisition", description="Each exposure starts after this delay. "
                   "The camera keeps its current ROI and exposure."),
    AuthoringField("roi_x", "int", "Left (sensor pixels)", None, minimum=0, group="Analysis ROI", blank_label="camera frame"),
    AuthoringField("roi_y", "int", "Top (sensor pixels)", None, minimum=0, group="Analysis ROI", blank_label="camera frame"),
    AuthoringField("roi_width", "int", "Width (sensor pixels)", None, minimum=1, group="Analysis ROI", blank_label="camera frame"),
    AuthoringField("roi_height", "int", "Height (sensor pixels)", None, minimum=1, group="Analysis ROI", blank_label="camera frame"),
    AuthoringField("min_distance_px", "int", "Joint fit neighbourhood", 5, unit="pixel", minimum=1, group="Spot detection"),
    AuthoringField("threshold_sigma", "float", "Discovery threshold (noise σ)", 5., minimum=0.01, group="Spot detection"),
    AuthoringField("radius_px", "int", "Integration radius", 2, unit="pixel", minimum=1, group="Spot detection"),
), validator=lambda values: ScanSettings(**values))


def _build(*, addressing, addressing_key, camera, camera_key, **values):
    settings = ScanSettings(**SCHEMA.project_values(values))
    return WaveguideFrequencyCalibration(addressing, addressing_key, camera, camera_key, settings)


LOGIC_NODE = NodeType(
    NODE_NAME, NodeKind.TASK, SCHEMA,
    description="Sweep a single addressing tone, discover fixed bright spots on the waveguide output facet, "
                "then resolve each spot's frequency response. Saves the measured map and curves for Figure review.",
    device_requirements=(
        DeviceRequirement("addressing.tone", "addressing", ("configuration",)),
        DeviceRequirement("camera.adapter", "camera", CAMERA_PROTECTED_FIELDS),
    ),
    outputs=(DISCOVERY_MAP, COARSE_CURVES),
    selection_mappings=(replace(IMAGE_AREA_TO_ROI, map_patch=_response_area),),
    editor_facts=_editor_facts,
    node_previews=(NodePreviewSpec(DISCOVERY_MAP, "image"),
                   NodePreviewSpec(COARSE_CURVES, "curve", semantic={
                       AxisRef.point(FREQUENCY_AXIS).fate_field: "x",
                       AxisRef.cell_data(SITE_AXIS).fate_field: "group",
                   })),
    artifact_outputs=(ArtifactOutputSpec("artifact_path", MAP_CONTRACT),),
    build=_build,
)
