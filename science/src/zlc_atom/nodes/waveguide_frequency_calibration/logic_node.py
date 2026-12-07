"""A camera and addressing card can measure a waveguide map on their own."""
from dataclasses import replace
from functools import lru_cache

from zlc_plugin import DeviceRequirement, NodeKind, NodeType
from zlc_plugin.figures import AxisRef

from zlc_atom.authoring import AuthoringChoice, AuthoringField, AuthoringSchema
from zlc_atom.devices.addressing.config import AMPLITUDE_LIMIT, AWGS, CHANNELS, INT32_MAX
from zlc_atom.devices.camera import CAMERA_PROTECTED_FIELDS
from zlc_atom.nodes._framework.descriptor import ArtifactOutputSpec, NodePreviewSpec
from zlc_atom.nodes.camera.authoring import CAMERA_MEASUREMENT_SCHEMA, IMAGE_AREA_TO_ROI, ROI_FIELD_NAMES
from zlc_atom.nodes.camera.measurement import CAMERA_FRAMES_OUTPUT
from zlc_data.units import DEFAULT_UNITS

from .outputs import COARSE_CURVES, DISCOVERY_MAP, FREQUENCY_AXIS, MAP_CONTRACT, NODE_NAME, SITE_AXIS
from .task import ScanSettings, WaveguideFrequencyCalibration


def _frequency_field(name, label, default=None, *, display="MHz", **options):
    return AuthoringField(name, "int", label, default, required=True, minimum=0 if name == "start_hz" else 1,
                          maximum=INT32_MAX, unit="Hz", display_unit=display, group="Frequency scan", **options)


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


#: The camera is pointed as a camera measurement points it: the same exposure and ROI fields, a blank keeping
#: the camera's own value.
_CAMERA_FIELDS = tuple(replace(field, group="Camera") for field in CAMERA_MEASUREMENT_SCHEMA.fields
                       if field.name in ("exposure_seconds", *ROI_FIELD_NAMES))

SCHEMA = AuthoringSchema((
    # The waveguide is driven from the card's second output (AWG1) on the bench; no device fact says which.
    AuthoringField("awg", "choice", "Output", 1, group="Single test tone", segmented=True,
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
                   unit="s", group="Camera", description="Each exposure starts after this delay."),
    *_CAMERA_FIELDS,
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
    outputs=(CAMERA_FRAMES_OUTPUT, DISCOVERY_MAP, COARSE_CURVES),
    selection_mappings=(IMAGE_AREA_TO_ROI,),
    editor_facts=_editor_facts,
    node_previews=(NodePreviewSpec(CAMERA_FRAMES_OUTPUT, "facet_grid"),
                   NodePreviewSpec(DISCOVERY_MAP, "image"),
                   NodePreviewSpec(COARSE_CURVES, "curve", semantic={
                       AxisRef.point(FREQUENCY_AXIS).fate_field: "x",
                       AxisRef.cell_data(SITE_AXIS).fate_field: "group",
                   })),
    artifact_outputs=(ArtifactOutputSpec("artifact_path", MAP_CONTRACT),),
    build=_build,
)
