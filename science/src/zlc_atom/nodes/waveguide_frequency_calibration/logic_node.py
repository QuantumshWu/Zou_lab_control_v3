"""A camera and addressing card can measure a waveguide map on their own."""
from dataclasses import replace
from functools import lru_cache

from zlc_plugin import DatasetInput, DeviceRequirement, NodeKind, NodeType

from zlc_atom.authoring import AuthoringChoice, AuthoringField, AuthoringSchema
from zlc_atom.devices.addressing.config import AMPLITUDE_LIMIT, AWGS, CHANNELS, INT32_MAX
from zlc_atom.devices.camera import CAMERA_PROTECTED_FIELDS
from zlc_atom.nodes._framework.descriptor import ArtifactOutputSpec, NodePreviewSpec
from zlc_atom.nodes.camera.authoring import CAMERA_MEASUREMENT_SCHEMA
from zlc_atom.nodes.camera.measurement import CAMERA_FRAMES_OUTPUT
from zlc_data.units import DEFAULT_UNITS

from zlc_plugin.figures import AxisRef

from .outputs import ADDRESSING_CONFIGURATION, DETUNING_AXIS, DISCOVERY_MAP, FINE_PREVIEW, NODE_NAME, SERIES_AXIS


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
    return {"editor": "stack", "editors": [], "unit_choices": {"Hz": _frequency_units()}}


#: The camera's exposure is pointed as a camera measurement points it, a blank keeping the camera's own.
_EXPOSURE = replace(next(field for field in CAMERA_MEASUREMENT_SCHEMA.fields if field.name == "exposure_seconds"),
                    group="Camera")
#: On, the camera's ROI is the rectangle of the region dataset chosen as this node's input; off, the full sensor.
ROI_FROM_DATASET = "roi_from_dataset"

SCHEMA = AuthoringSchema((
    # The waveguide is driven from the card's second output (AWG1) on the bench; no device fact says which.
    AuthoringField("awg", "choice", "Output", 1, group="Single test tone", segmented=True,
                   choices=tuple(AuthoringChoice(output["awg"], output["label"]) for output in AWGS)),
    AuthoringField("tone_index", "int", "Tone index", 0, minimum=0, maximum=CHANNELS - 1, group="Single test tone"),
    AuthoringField("amplitude", "int", "Test amplitude (card code)", None, required=True,
                   minimum=1, maximum=AMPLITUDE_LIMIT, group="Single test tone",
                   description="Every tone's amplitude in the final configuration; with equalization on, the brightest "
                               "waveguide's amplitude and every other's least."),
    AuthoringField("equalize", "bool", "Equalize waveguide intensities", False, group="Single test tone",
                   description="On: each waveguide's amplitude is raised from the test amplitude until its light at its "
                               "setting matches the brightest's (the deflection angle's and the coupling's unevenness), at "
                               "most the card's limit. Refinement, cross-talk and the final configuration use these amplitudes."),
    AuthoringField("equalize_tolerance_percent", "float", "Allowed intensity spread (%)", 5., minimum=0., maximum=100.,
                   enabled_when=("equalize", (True,)), group="Single test tone",
                   description="Equalization stops when every waveguide's light is within this percentage of the "
                               "brightest's, or at the card's limit."),
    _frequency_field("start_hz", "Start frequency"),
    _frequency_field("stop_hz", "Stop frequency"),
    _frequency_field("minimum_gap_hz", "Minimum spacing between resonances",
                     description="Sets the spacing of the initial sweep. Very narrow resonances can fall between measurements."),
    AuthoringField("stop_mode", "choice", "Refine until", "intensity", group="Frequency scan", segmented=True,
                   choices=(AuthoringChoice("intensity", "Intensity tolerance"), AuthoringChoice("frequency", "Frequency tolerance"),
                            AuthoringChoice("crosstalk", "Minimal cross-talk"))),
    AuthoringField("intensity_tolerance_percent", "float", "Allowed net peak intensity loss (%)", 2., minimum=0.,
                   maximum=100., enabled_when=("stop_mode", ("intensity",)), group="Frequency scan",
                   description="Stop when the remaining loss is within this percentage of the site's peak brightness above background."),
    AuthoringField("crosstalk_tolerance_percent", "float", "Allowed cross-talk above its least (%)", 10., minimum=0.,
                   enabled_when=("stop_mode", ("crosstalk",)), group="Frequency scan",
                   description="Each site's setting is where the other waveguides' light, for each unit of its own, is least "
                               "(measured: every exposure sees every waveguide). Stop when the chosen setting's cross-talk "
                               "is within this percentage above that least."),
    _frequency_field("frequency_tolerance_hz", "Peak frequency error radius", 1000, display="kHz",
                     enabled_when=("stop_mode", ("frequency",))),
    AuthoringField("settle_seconds", "float", "Settle after changing frequency", 0.02, minimum=0,
                   unit="s", group="Camera", description="Each exposure starts after this delay."),
    _EXPOSURE,
    AuthoringField(ROI_FROM_DATASET, "bool", "ROI from an ROI dataset", False, group="Camera",
                   description="On: the camera reads only the rectangle of the chosen region dataset (an area drawn "
                               "on a panel of this camera's frames publishes one), read once at Start. Off: the full sensor."),
    AuthoringField("min_distance_px", "int", "Minimum spot separation", 5, unit="pixel", minimum=1, group="Spot detection",
                   description="Two waveguides' outputs are at least this far apart on the camera: spots closer than this "
                               "are one waveguide."),
    AuthoringField("threshold_sigma", "float", "Discovery threshold (noise σ)", 5., minimum=0.01, group="Spot detection"),
    AuthoringField("radius_px", "int", "Integration radius", 2, unit="pixel", minimum=1, group="Spot detection"),
), validator=lambda values: _settings(values))


def _settings(values):
    # The task's code (and its analysis') is imported when a node is made, never at plugin discovery.
    from .task import ScanSettings
    return ScanSettings(**{name: value for name, value in values.items() if name != ROI_FROM_DATASET})


def _build(*, addressing, addressing_key, camera, camera_key, source_signal="", **values):
    authored = SCHEMA.project_values(values)
    # The input is enabled, so chosen, only while the switch is on (the core refuses a Start without it).
    roi_source = str(source_signal or "").strip() if authored[ROI_FROM_DATASET] else ""
    from .task import WaveguideFrequencyCalibration
    return WaveguideFrequencyCalibration(addressing, addressing_key, camera, camera_key, _settings(authored), roi_source)


LOGIC_NODE = NodeType(
    NODE_NAME, NodeKind.TASK, SCHEMA,
    description="Sweep a single addressing tone, discover fixed bright spots on the waveguide output facet, "
                "then resolve each spot's frequency response. Saves the measured map and curves for Figure review, and "
                "final/addressing_configuration.json: the confirmed waveguides as the scanned output's tones, in the "
                "addressing configuration format its Device Control opens.",
    device_requirements=(
        DeviceRequirement("addressing.tone", "addressing", ("configuration",)),
        DeviceRequirement("camera.adapter", "camera", CAMERA_PROTECTED_FIELDS),
    ),
    # Read once at Start for its rectangle, by name: a 'latest' input keeps no subscription.
    input_specs=(DatasetInput("roi", None, "latest", enabled_when=(ROI_FROM_DATASET, (True,))),),
    outputs=(CAMERA_FRAMES_OUTPUT, DISCOVERY_MAP, FINE_PREVIEW),
    editor_facts=_editor_facts,
    node_previews=(NodePreviewSpec(CAMERA_FRAMES_OUTPUT, "facet_grid"),
                   NodePreviewSpec(DISCOVERY_MAP, "image"),
                   # The site being refined: its readings' means with their errors, and the line fitted so far.
                   NodePreviewSpec(FINE_PREVIEW, "curve", semantic={AxisRef.point(DETUNING_AXIS).fate_field: "x",
                                                                    AxisRef.cell_data(SERIES_AXIS).fate_field: "group"})),
    artifact_outputs=(ArtifactOutputSpec("artifact_path", ADDRESSING_CONFIGURATION),),
    build=_build,
)
