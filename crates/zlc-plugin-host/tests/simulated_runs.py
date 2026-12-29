"""A task node's run over the simulated bench: one world, its board, its site camera and its SLM.

The devices are the installable simulated ones (``zlc_atom.devices.simulation``), opened by their own
factories over one ``SimulationWorld``. The core's side -- its pulse board catalogue commands and the
run context -- is played here: a pulse is described by the frames it triggers per run, and a FIRE
plays that run's timeline into the world through ``SimulationBoard`` on its own thread, as the core's
virtual sequencer does. The camera is acquired as every camera task acquires it, so the native
helper must be reachable (``ZLC_NATIVE_EXECUTABLE`` or a built ``zlc-desktop.exe``).

Every output a run commits under the camera framework's contract ``camera.frames`` is checked to be
the framework's frames dataset (rule (b) of python_conformance.py).
"""
from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
from dataclasses import dataclass
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "science" / "src"))
from zlc_plugin import PluginError  # noqa: E402
from zlc_plugin.context import RunStatement, Watched  # noqa: E402
from zlc_plugin.figures import figure_request  # noqa: E402

from zlc_atom.devices.simulation.board.device_types import SimulationBoard  # noqa: E402
from zlc_atom.devices.simulation.world import SimulationWorld, SimulationWorldConfig  # noqa: E402
from zlc_atom.nodes.camera.measurement import CAMERA_FRAMES_OUTPUT  # noqa: E402

CLOCK_HZ = 1e6
#: Board seconds between one camera window's end and the next window: the camera's readout.
READOUT_GAP_SECONDS = 0.004
#: The cooling and loading window that opens each run.
LOADING_SECONDS = 0.005
#: What the board's report says of a FIRE it failed (``Core.fails_after``).
FAULT = "the scan bank underran"


@dataclass(frozen=True)
class Pulse:
    """A pulse as the core would describe it, and what one run of it triggers.

    ``frames`` is one entry per camera window a run plays: an API field id (the probe lasts that
    field's value) or a number of seconds. A run opens with ``lead_seconds`` of cooling and loading;
    each window is followed by its entry of ``gaps`` (the camera's readout by default): the next one must
    come after the camera's exposure, or it makes no frame. ``periods`` name the windows, in order, for
    ``timing``."""

    path: str
    frames: tuple[object, ...]
    api_fields: tuple[dict, ...] = ()
    periods: tuple[dict, ...] = ()
    lead_seconds: float = LOADING_SECONDS
    gaps: tuple[float, ...] = ()

    def description(self):
        return {"path": self.path, "name": pathlib.Path(self.path).stem,
                "api_fields": [dict(field) for field in self.api_fields],
                "periods": [dict(period) for period in self.periods]}

    def values(self, api_values):
        defaults = {field["field_id"]: float(field["value"]) for field in self.api_fields}
        defaults.update({key: float(value) for key, (value, _unit) in api_values.items()})
        return defaults

    def _windows(self, values):
        """One run's camera windows as (start, length) ticks, and the run's length."""

        tick = lambda seconds: int(round(float(seconds) * CLOCK_HZ))  # noqa: E731
        windows, cursor = [], tick(self.lead_seconds)
        for index, frame in enumerate(self.frames):
            length = tick(values[frame] if isinstance(frame, str) else frame)
            windows.append((cursor, length))
            cursor += length + tick(self.gaps[index] if index < len(self.gaps) else READOUT_GAP_SECONDS)
        return windows, cursor

    def timeline(self, values, run_repeats):
        """``run_repeats`` runs back to back: cooling and loading, then each frame's probe window."""

        windows, length = self._windows(values)
        lead = int(round(self.lead_seconds * CLOCK_HZ))
        lanes = {"cooling": [], "probe": [], "trap": [], "emCCD": []}
        for run in range(int(run_repeats)):
            offset = run * length
            lanes["cooling"].append([offset, offset + lead])
            lanes["trap"].append([offset, offset + length])
            for start, duration in windows:
                lanes["probe"].append([offset + start, offset + start + duration])
                lanes["emCCD"].append([offset + start, offset + start + duration])
        return {"clock_hz": CLOCK_HZ, "duration_ticks": int(run_repeats) * length, "windows": lanes, "buses": []}

    def timing(self, values):
        """``pulse_run``'s ``timing`` for one run (pulse.py), each named period at its window."""

        windows, length = self._windows(values)
        periods = [{**period, "starts": [windows[index][0]], "duration_ticks": windows[index][1]}
                   for index, period in enumerate(self.periods)]
        return {"clock_hz": CLOCK_HZ, "digest": f"simulated:{self.path}", "duration_ticks": length,
                "earliest_lane_delay_ticks": 0, "periods": periods,
                "rising_edges": {"emCCD": [start for start, _ in windows]}}


class Core:
    """The core's pulse catalogue commands over the simulated board."""

    def __init__(self, board):
        self.board = board
        #: The board fails once it has played this many camera windows of a FIRE, and when it reported so.
        self.fails_after = None
        self.failed_at = None
        self.pulses = {}
        self.loaded = None
        self.playing = None
        self.command_id = 0
        self.reports = {}
        self.watches = []

    def __call__(self, command, **params):
        if command == "pulse_stop":
            self._safe()
            return {"safe": True}
        if command == "pulse_wait_done":
            return self.reports.get(int(params["command_id"]), {"done": False})
        if command != "pulse_run":
            raise AssertionError(f"the simulated core has no command {command!r}")
        pulse = self.pulses[str(pathlib.Path(params["document"]))]
        stage = params.get("stage")
        if stage in (None, "load"):
            self.loaded = (pulse, pulse.values(params.get("api_values", {})))
        _, values = self.loaded
        receipt = {"api_values": dict(values), "timing": pulse.timing(values),
                   "applied": {"program": {"digest": f"simulated:{pulse.path}"}, "pulse": pulse.path}}
        if stage == "load":
            return receipt
        self._safe()
        self.command_id += 1
        identity = self.command_id
        timeline = pulse.timeline(values, params.get("run_repeats", 1))
        fails = self.fails_after is not None
        if fails:
            timeline = self._cut(timeline, self.fails_after)

        def play():
            began = time.monotonic()
            played = self.board.play_run(timeline, round(began * CLOCK_HZ))
            status = "stopped" if played["stopped"] else "underflow" if fails else "done"
            self.reports[identity] = {"done": True, "status": status, "elapsed_seconds": time.monotonic() - began,
                                      "fault": FAULT if status == "underflow" else ""}
            if status == "underflow":
                self.failed_at = time.monotonic()
            for watched, command_id in list(self.watches):
                if command_id == identity:
                    watched.tell({"value": self.reports[identity]})

        self.playing = threading.Thread(target=play, name="simulated-fire", daemon=True)
        self.playing.start()
        return {**receipt, "command_id": identity}

    @staticmethod
    def _cut(timeline, frames):
        """The timeline as far as the end of its first ``frames`` camera windows."""

        end = timeline["windows"]["emCCD"][frames - 1][1] if frames else 0
        return {**timeline, "duration_ticks": end, "windows": {
            lane: [[start, min(stop, end)] for start, stop in windows if start < end]
            for lane, windows in timeline["windows"].items()}}

    def _safe(self):
        self.board.safe()
        playing, self.playing = self.playing, None
        if playing is not None:
            playing.join(5)


def _is_frames_dataset(output):
    """Why ``output`` (of contract camera.frames) is not the framework's frames dataset, or None."""

    schema = output.snapshot.block.schema
    points = [str(getattr(axis.axis_id, "value", axis.axis_id)) for axis in schema.point_domain.axes]
    if schema.value_schema.name != CAMERA_FRAMES_OUTPUT.name:
        return f"its signal is {schema.value_schema.name!r}, not {CAMERA_FRAMES_OUTPUT.name!r}"
    if len(points) != 1 or not points[0].endswith(".frames.frame"):
        return f"its point axes are {points}, not the frame axis"
    if len(schema.cell_domain.shape) != 2:
        return f"its cells are {schema.cell_domain.shape}, not one frame's pixels"
    return None


class Context:
    """A run context over the simulated core: what a task node's run asks of the plugin host."""

    generation = "simulated-run"

    def __init__(self, directory, core, *, instance_id):
        self.run_directory = pathlib.Path(directory)
        self.instance_id = instance_id
        self.core = core
        self.artifacts = self
        self.stop = False
        self.sealed = False
        self.stop_accepted = False
        self.commits = []
        self.statement = RunStatement()
        self.not_frames = []
        self.partial_exit_writer = None
        #: Called with each progress message: where a scenario presses Stop.
        self.on_progress = lambda message: None
        #: Called with each committed output mapping.
        self.on_commit = lambda outputs: None

    # -- Stop and the terminal seal
    def cancel_requested(self):
        return self.stop and not self.sealed

    def seal_terminal(self, *, accept_stop=False, partial=False):
        if self.stop and not accept_stop:
            raise PluginError("cancelled", "the run was stopped before its terminal commit")
        # A seal that accepts a Stop keeps the work and ends the run stopped (the core's outcome).
        self.stop_accepted = self.stop and accept_stop
        self.sealed = True

    # -- the core
    def watch(self, command, **params):
        watched = Watched()
        if command == "pulse_wait_done":
            self.core.watches.append((watched, int(params["command_id"])))
        watched.answered(self.core(command, **params))
        return watched

    def record_devices(self, *, wait=False):
        return None

    def report_progress(self, message, **position):
        self.on_progress(str(message))

    # -- outputs: stated at run.begin by the host's own rule
    @property
    def record(self):
        return self.statement.record

    @property
    def declared(self):
        return self.statement.outputs

    def set_run_record(self, facts):
        return self.statement.set_record(facts)

    def declare_output(self, name, schema, *, storage="latest"):
        self.statement.declare(name, (schema, storage))

    def commit_live(self, outputs):
        for name, output in outputs.items():
            self.statement.committing(name, (output.snapshot.block.schema, "latest"))
        self.statement.begun = True
        for name, output in outputs.items():
            if getattr(output.declaration, "contract_id", None) == CAMERA_FRAMES_OUTPUT.contract_id:
                why = _is_frames_dataset(output)
                if why:
                    self.not_frames.append(f"{name}: {why}")
        self.commits.append(outputs)
        self.on_commit(outputs)

    def current_dataset(self, name, publication=None):
        if publication is not None:
            return publication.snapshot
        for outputs in reversed(self.commits):
            if name in outputs:
                return outputs[name].snapshot
        raise KeyError(name)

    def register_partial_exit_writer(self, writer):
        self.partial_exit_writer = writer

    # -- artifacts and figures
    def register_artifact(self, *args, **kwargs):
        pass

    def register(self, *args, **kwargs):
        pass

    def write_bytes(self, path, value, **options):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(value))
        return path

    def write_text(self, path, text, **options):
        return self.write_bytes(path, str(text).encode("utf-8"))

    def write_json(self, path, document, *, indent=2, **options):
        return self.write_text(path, json.dumps(document, default=str, indent=indent))

    def write_file(self, path, writer, **options):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            writer(stream)
        return path

    def save_figure(self, path, *, plot_input, spec, source=None, parameters=None, size="4x4", **_):
        figure_request(path, plot_input=plot_input, spec=spec, source=source, parameters=parameters or {},
                       size=size, lineage=None, image=False, configuration={})
        return None, pathlib.Path(path).with_suffix(".npz")


class Bench:
    """The simulated bench one run uses: world, board, site camera, SLM, and the core over them."""

    def __init__(self, *, seed=0, **world):
        """``world`` overrides the world's physics (``SimulationWorldConfig``), as a world profile does."""

        self.world = SimulationWorld(SimulationWorldConfig(seed=seed, **world))
        owned = (lambda: (self.world, lambda: None))
        from zlc_atom.devices.simulation.camera import device_types as camera_types
        from zlc_atom.devices.simulation.slm import device_types as slm_types
        self._closes = []
        with mock.patch.object(camera_types, "acquire_world", owned), mock.patch.object(slm_types, "acquire_world", owned):
            camera_type = next(kind for kind in camera_types.DEVICE_TYPES if kind.type_id == "camera.virtual")
            opened = camera_type.factory("camera", {field.name: field.default for field in camera_type.parameters.fields})
            self.camera = opened.adapter
            self._closes.append(opened.close)
            slm_type = next(kind for kind in slm_types.DEVICE_TYPES if kind.type_id == "slm.virtual")
            opened = slm_type.factory("slm", {})
            self.slm = opened.adapter
            self._closes.append(opened.close)
        self.board = SimulationBoard(self.world, "emCCD")
        self.core = Core(self.board)

    def pulse(self, pulse):
        self.core.pulses[str(pathlib.Path(pulse.path))] = pulse
        return pulse.description()

    def context(self, directory, *, instance_id):
        return Context(directory, self.core, instance_id=instance_id)

    def science_context(self, path):
        """The SLM's startup grid saved as a Science Context, as the SLM editor saves one.

        The world's SLM starts on the solved phase of its own grid (``world.commanded_phase``);
        the context is that pattern, that grid as its Target, the editor's default pupil and no
        operator wavefront, with the receipt of commanding it again."""

        from zlc_atom.devices.slm import editor, solver

        shape, grid = tuple(self.slm.shape_yx), tuple(self.world.geometry.grid_shape_yx)
        target = solver.preset_grid(shape, grid, spacing_yx=solver.default_grid_spacing(shape, grid))
        phase = self.slm.apply_phase(self.world.commanded_phase)
        height, width = shape
        return solver.save_science_context(
            path, phase, target_intensity=target, objective_kind="spots",
            pupil={"enabled": True, "center_xy": [0.5 * (width - 1), 0.5 * (height - 1)],
                   "diameter_xy": [0.70 * height, 0.70 * height]},
            system_correction=None, command_receipt=dict(self.slm.last_command_receipt),
            pattern_metadata={},
            operator_metadata={"enabled": False, "carrier_waves_xy": [0.0, 0.0],
                               "zernike_noll_waves_rms": {key: 0.0 for key, *_ in editor._ZERNIKE}})

    def calibration(self, *, repeats):
        """The calibration task over this bench, built as its Logic row builds it: three windows a
        run (reference 20 ms, readout 5 ms, reference 20 ms), ``repeats`` runs. The camera exposes the
        longest of them for each, so the readout's window leaves it that time before the next."""

        from zlc_atom.nodes.calibration.logic_node import CALIBRATION_SCHEMA, LOGIC_NODE

        fields = ("duration:reference_before", "duration:readout", "duration:reference_after")
        pulse = self.pulse(Pulse("C:/pulses/calibration.json", fields, api_fields=tuple(
            {"field_id": field, "label": field.partition(":")[2], "kind": "duration", "unit": "s", "value": value}
            for field, value in zip(fields, (0.02, 0.005, 0.02))), gaps=(0.004, 0.019, 0.004)))
        values = {field.name: field.default for field in CALIBRATION_SCHEMA.fields}
        values.update(pulse_template="calibration.json", repeats=int(repeats), reference_before_field=fields[0],
                      readout_field=fields[1], reference_after_field=fields[2])
        return LOGIC_NODE.build(camera=self.camera, camera_key="camera", sequencer_key="sequencer",
                                pulse_resource=pulse, **values)

    def close(self):
        self.core._safe()
        for close in reversed(self._closes):
            close()


__all__ = ["FAULT", "Bench", "Context", "Core", "Pulse"]
