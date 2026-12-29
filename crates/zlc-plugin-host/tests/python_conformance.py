"""Every registered node and device type against the framework's rules (docs/PLUGIN_PROTOCOL.md §4.1).

One test per rule, each over every registered type, and no type is exempt: a type that breaks a
rule fails it. The leaf modules import the native helper, so ``ZLC_NATIVE_EXECUTABLE`` (or a built
``zlc-desktop.exe``) must be reachable. The task runs of rule (c) are in simulated_runs.py.

    (a) acquisition  -- a camera's or a waveform source's capture primitives are called only by the
                        framework that owns that acquisition (``ACQUISITION``).
    (a2) public names -- a module uses any other package, those frameworks included, through its
                        public names only.
    (b) live preview -- a node that reads camera frames over a run previews them live on an output of
                        the camera framework's contract ``camera.frames``: its frames dataset.
    (c) stop         -- every task node, run against simulated devices, answers a Stop during its
                        acquisition and during its analysis within the host's grace, so the host
                        never has to stop it, and leaves by nothing that reads as a failure.
    (c2) board fault -- every task node that plays pulses and waits for their frames says the board's
                        own fault when the board fails, at once: not, a timeout later, the camera's.
    (d) devices      -- every device type names known capabilities, offers each contract's methods,
                        keeps each contract call's ``timeout`` and gives each numeric knob a unit.
"""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import pathlib
import pkgutil
import subprocess
import sys
import threading
import time
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

TESTS = pathlib.Path(__file__).resolve().parent
ROOT = TESTS.parents[2]
sys.path.insert(0, str(ROOT / "science" / "src"))
sys.path.insert(0, str(TESTS))
from zlc_plugin import capabilities, host, is_stop  # noqa: E402
from zlc_plugin.declare import DeviceType, NodeKind, NodeType  # noqa: E402
from zlc_plugin.describe import leaf_modules, types_of  # noqa: E402

import zlc_atom  # noqa: E402

PACKAGE = "zlc_atom"
SOURCE = pathlib.Path(zlc_atom.__file__).resolve().parent

#: The shared acquisitions: capability token -> (the packages that own its capture, the contract's
#: capture primitives, the contract of the live output a node reading it previews, or None).
ACQUISITION = {
    "camera.adapter": (("zlc_atom.nodes.camera", "zlc_atom.nodes._framework"),
                       ("arm", "read_frame_records", "finish_record_capture", "capture_state"), "camera.frames"),
    "waveform.source": (("zlc_atom.nodes.waveform_measurement",),
                        ("arm", "read_records", "finish_record_capture", "capture_state"), None),
}



def registered():
    """Every registered type, with the leaf module that declares it."""

    found = []
    for module in leaf_modules(PACKAGE):
        found.extend((item, module) for item in types_of(module))
    return found


TYPES = registered()
NODES = [(item, module) for item, module in TYPES if isinstance(item, NodeType)]
DEVICES = [(item, module) for item, module in TYPES if isinstance(item, DeviceType)]


class Conformance(unittest.TestCase):
    def assert_rule(self, rule, failures):
        """``failures`` ({subject: why}) is empty: a rule holds for every type, none is waived."""

        self.assertFalse(failures, f"rule ({rule}) fails for: "
                         + "; ".join(f"{subject}: {why}" for subject, why in sorted(failures.items())))


def _module_name(path):
    relative = path.relative_to(SOURCE.parent).with_suffix("")
    parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
    return ".".join(parts)


def _within(module, packages):
    return any(module == package or module.startswith(package + ".") for package in packages)


def _arm_parameters(token):
    """The keyword names a capture ``arm`` of this contract takes."""

    return set(inspect.signature(capabilities.contract(token).arm).parameters) - {"self"}


class Acquisition(Conformance):
    """(a) A capture primitive is called by the framework that owns the acquisition, never by a node.

    A call ``x.<primitive>(...)`` outside the owners is a breach; ``super().<name>`` is a framework
    subclass calling its base, and an ``arm`` with a keyword no acquisition ``arm`` takes is another
    object's (a native scan's). Device packages implement the primitives and are not callers."""

    def test_capture_primitives_are_called_only_by_their_framework(self):
        failures = {}
        for path in sorted(SOURCE.rglob("*.py")):
            module = _module_name(path)
            if _within(module, (f"{PACKAGE}.devices",)):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                    continue
                receiver, name = node.func.value, node.func.attr
                if isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name) and receiver.func.id == "super":
                    continue
                keywords = {keyword.arg for keyword in node.keywords if keyword.arg}
                # Which device the receiver is cannot be told from the source (the camera framework's
                # own read_records shares the waveform primitive's name): a primitive's call is the
                # business of the acquisition frameworks, and of no node.
                tokens = [token for token, (_, primitives, _) in ACQUISITION.items() if name in primitives
                          and (name != "arm" or keywords <= _arm_parameters(token))]
                owners = tuple(owner for owned, _, _ in ACQUISITION.values() for owner in owned)
                if tokens and not _within(module, owners):
                    failures[f"{module}:{node.lineno}"] = (f"calls {ast.unparse(node.func)}(), a capture primitive of "
                                                           f"{' / '.join(tokens)}; only {', '.join(owners)} may")
        self.assert_rule("a", failures)

    def test_packages_use_only_each_others_public_names(self):
        """(a2) A module reaches another package through its public names only.

        Over every science package (``zlc_atom``, ``zlc_data``, ``zlc_plugin``, ...), a module imports
        no underscore name from another package, and reaches no underscore attribute that only other
        packages define (``self._x``, ``cls._x`` and ``super()._x`` are a subclass's own; a node
        subclassing a framework class may extend it). A package is a module's folder; a subpackage is
        another package. Modules of one package share their underscore names freely."""

        # The repository's modules: a checkout may also hold ignored leftovers that no build ships.
        tracked = subprocess.run(["git", "ls-files", "-z", "--", "*.py"], cwd=SOURCE.parent, check=True,
                                 capture_output=True).stdout.decode("utf-8").split("\0")
        modules = {}
        for path in sorted(SOURCE.parent / name for name in tracked if name):
            modules[_module_name(path)] = (path.name == "__init__.py",
                                           ast.parse(path.read_text(encoding="utf-8"), str(path)))

        def package(module):
            return module if modules.get(module, (False,))[0] else module.rpartition(".")[0]

        def private(name):
            return name.startswith("_") and not name.startswith("__")

        def own_receiver(value):
            return ((isinstance(value, ast.Name) and value.id in ("self", "cls"))
                    or (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "super"))

        defined = {}  # underscore name -> the packages that define it
        for module, (_, tree) in modules.items():
            names = [node.name for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            names += [node.attr for node in ast.walk(tree)
                      if isinstance(node, ast.Attribute) and (own_receiver(node.value) or isinstance(node.ctx, ast.Store))]
            names += [target.id for statement in tree.body if isinstance(statement, (ast.Assign, ast.AnnAssign))
                      for target in getattr(statement, "targets", [getattr(statement, "target", None)])
                      if isinstance(target, ast.Name)]
            for name in filter(private, names):
                defined.setdefault(name, set()).add(package(module))
        failures = {}
        for module, (_, tree) in modules.items():
            mine = package(module)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    source = node.module
                    if node.level:
                        base = mine.split(".")[:len(mine.split(".")) - node.level + 1]
                        source = ".".join(base + ([node.module] if node.module else []))
                    for alias in filter(lambda alias: private(alias.name), node.names):
                        # ``from p import _m`` of a submodule ``_m`` takes it from the package ``p``.
                        theirs = source if f"{source}.{alias.name}" in modules else package(source)
                        if theirs != mine:
                            failures[f"{module}:{node.lineno}"] = f"imports {alias.name} from {source}"
                elif (isinstance(node, ast.Attribute) and private(node.attr) and not own_receiver(node.value)
                      and node.attr in defined and mine not in defined[node.attr]):
                    failures[f"{module}:{node.lineno}"] = (f"reaches {ast.unparse(node)}, a private of "
                                                           f"{', '.join(sorted(defined[node.attr]))}")
        self.assert_rule("a2", failures)


def _defaults(schema):
    return {field.name: field.default for field in getattr(schema, "fields", ())}


def _enabling(node, requirement):
    """The node's default values, with the requirement's ``enabled_when`` switched on."""

    values = _defaults(node.authoring_schema)
    if requirement.enabled_when is not None:
        name, allowed = requirement.enabled_when
        values[name] = allowed[0]
    return values


class LivePreview(Conformance):
    """(b) A node that claims a camera for its run previews its frames live as the camera framework's.

    The preview is a ``NodePreviewSpec`` (static, or from ``declare_previews`` in a configuration that
    claims the camera) on a declared output whose contract is the framework's ``camera.frames``. Such
    an output IS the framework's frames dataset (``frames_snapshot``; the simulated runs of rule (c)
    check each one published); a node may declare several, each named for the place its frames take
    in its protocol (a photograph before a move and one after it, each with its own overlay)."""

    def test_camera_reading_nodes_preview_the_frames_live(self):
        token = "camera.adapter"
        contract = ACQUISITION[token][2]
        failures = {}
        for node, _ in NODES:
            for requirement in node.device_requirements:
                if requirement.capability_token != token or requirement.reads_only:
                    continue
                values = _enabling(node, requirement)
                previews = node.node_previews or ()
                if node.declare_previews is not None:
                    previews = tuple(previews) + tuple(node.declare_previews(values, {}, node.api_name))
                outputs = (node.outputs if node.declare_outputs is None
                           else tuple(node.declare_outputs(values, {})))
                declared = {output.name: output for output in outputs}
                live = [spec for spec in previews
                        if spec.output.contract_id == contract and spec.output.name in declared]
                if not live:
                    shown = ", ".join(f"{spec.output.name} ({spec.output.contract_id})" for spec in previews) or "none"
                    failures[node.api_name] = f"claims a camera but previews no {contract} output (previews: {shown})"
        self.assert_rule("b", failures)


def _waveguide(stage):
    """The waveguide task over its simulated card and free-running camera; Stop pressed in ``stage``.

    Returns (seconds from Stop until execute left, how it left: ``Left``)."""

    import python_waveguide_frequency_task as scene
    from zlc_atom.devices.camera import contract

    directory = TemporaryDirectory()
    card = scene.Card()
    camera = scene.camera(card)
    context = scene.Context(pathlib.Path(directory.name), card)
    pressed = []

    def press():
        if not pressed:
            pressed.append(time.monotonic())
            context.stop = True

    if stage == "acquisition":
        changed = card.set_scan_frequency

        def set_scan_frequency(session, frequency):
            changed(session, frequency)
            if len(card.frequencies) == 5:
                press()
        card.set_scan_frequency = set_scan_frequency
    else:
        def report_progress(message, **position):
            if message.startswith("Locating spots"):
                press()
        context.report_progress = report_progress
    settings = scene.ScanSettings(100, 190, 40, 1, 3, 240, 0., 6, 5., 2, stop_mode="frequency",
                                  frequency_tolerance_hz=1)
    task = scene.WaveguideFrequencyCalibration(card, "card1", camera, "cam1", settings)
    raised = None
    try:
        with mock.patch.object(contract, "CAPTURE_REST_SECONDS", 0.0):
            task.execute(context)
    except Exception as error:
        raised = error
    finally:
        left = time.monotonic()
        camera.close()
        directory.cleanup()
    if not pressed:
        raise AssertionError(f"the waveguide run never reached its {stage}") from raised
    return left - pressed[0], (Left.RETURNED if raised is None else raised), ()


class Left:
    """How a run left after its Stop when not by an error: by returning from a seal that accepted the
    Stop (the core records both as stopped), or by returning as if nothing happened."""

    ACCEPTED, RETURNED = "returning from a seal that accepted the Stop", "returning"


#: The world a simulated rearrangement needs: every trap of the startup grid loads (the default
#: world leaves two too shallow to load, which is what SLM feedback is for), so a calibration of it
#: reads every site the rearrangement moves.
_COLD_WORLD = (("atom_temperature_k", 1e-5),)  # half the default 20 µK


class _Calibrated:
    """One simulated calibration per world, shared by the runs that start from one."""

    def __init__(self):
        self.directory = TemporaryDirectory()
        self.runs = {}

    def __call__(self, world):
        if world not in self.runs:
            import simulated_runs
            bench = simulated_runs.Bench(**dict(world))
            try:
                folder = pathlib.Path(self.directory.name) / f"calibration{len(self.runs)}"
                self.runs[world] = bench.calibration(repeats=40).execute(
                    bench.context(folder, instance_id="calibration"))
            finally:
                bench.close()
        return self.runs[world]

    def close(self):
        self.directory.cleanup()


@contextlib.contextmanager
def _over_bench(build, world, stand_ins):
    """A simulated bench, and ``build(bench, folder)``'s task and context over it."""

    import simulated_runs

    directory = TemporaryDirectory()
    bench = simulated_runs.Bench(**dict(world))
    try:
        task, context = build(bench, pathlib.Path(directory.name))
        with contextlib.ExitStack() as patches:
            for target, name, value in stand_ins:
                patches.enter_context(mock.patch.object(target, name, value))
            yield bench, task, context
    finally:
        bench.close()
        directory.cleanup()


def _ended(task, context):
    """When the task's run left, and the error it left by (None: it returned)."""

    raised = None
    try:
        task.execute(context)
    except Exception as error:
        raised = error
    return time.monotonic(), raised


def _board_fails(build, *, after, world=(), stand_ins=()):
    """The same task, its board failing once it has played ``after`` camera windows.

    Returns (seconds from the board's report until execute left, the error it left by)."""

    with _over_bench(build, world, stand_ins) as (bench, task, context):
        bench.core.fails_after = after
        left, raised = _ended(task, context)
        return left - bench.core.failed_at, raised


def _simulated(build, *, trigger, delay, world=(), stand_ins=()):
    """``build(bench, folder)``'s task run over the simulated bench, Stop pressed ``delay`` seconds after
    it reports a progress message starting with ``trigger``.

    Returns (seconds from Stop until execute left, how it left, the camera.frames outputs it committed
    that were not the frames dataset)."""

    pressed, timers = [], []
    with _over_bench(build, world, stand_ins) as (_bench, task, context):
        def press():
            if not pressed:
                pressed.append(time.monotonic())
                context.stop = True

        def progress(message):
            if message.startswith(trigger) and not timers:
                timers.append(threading.Timer(delay, press))
                timers[0].start()
        context.on_progress = progress
        left, raised = _ended(task, context)
        for timer in timers:
            timer.cancel()
    if not pressed:
        raise AssertionError(f"the run never reached {trigger!r}") from raised
    how = raised if raised is not None else Left.ACCEPTED if context.stop_accepted else Left.RETURNED
    return left - pressed[0], how, tuple(context.not_frames)


def _calibration(stage, calibrated):
    def build(bench, folder):
        return bench.calibration(repeats=40), bench.context(folder, instance_id="calibration")
    if stage == "board":
        return _board_fails(build, after=5)  # inside its second cycle of three
    if stage == "acquisition":
        return _simulated(build, trigger="Capturing calibration", delay=0.1)
    # Inside the analysis: the site search, past its first block.
    return _simulated(build, trigger="Analysing calibration", delay=0.5)


def _feedback(stage, calibrated):
    import simulated_runs
    from zlc_atom.devices.slm.solver import load_science_context
    from zlc_atom.nodes.slm_feedback.task import SlmFeedbackTask

    calibration = calibrated(())

    def build(bench, folder):
        science = bench.science_context(folder / "context.npz")
        pulse = bench.pulse(simulated_runs.Pulse("C:/pulses/feedback.json", (0.005,), gaps=(0.019,)))
        task = SlmFeedbackTask(
            camera=bench.camera, camera_key="camera", slm=bench.slm, slm_key="slm", sequencer_key="sequencer",
            calibration=calibration.calibration, calibration_path=calibration.artifact_path,
            science_context=load_science_context(science), science_context_path=science, pulse=pulse,
            feedback_mode="qcmos_bright_dark", exposure_seconds=None, shots_per_candidate=10,
            probe_factors=(0.5, 2.0), feedback_gain=0.3, maximum_weight_change=0.5, max_updates=1)
        return task, bench.context(folder / "run", instance_id="slm_feedback")
    if stage == "board":
        return _board_fails(build, after=4)
    if stage == "acquisition":
        return _simulated(build, trigger="Reading mean qCMOS brightness for candidate 1", delay=0.15)
    # Inside the analysis: the solve of the first probe's phase.
    return _simulated(build, trigger="Solving", delay=0.5)


def _cupy():
    import importlib.util
    return importlib.util.find_spec("cupy") is not None


def _rearrangement(stage, calibrated):
    import simulated_runs
    from zlc_atom.devices.slm.solver import load_science_context
    from zlc_atom.nodes.slm_rearrangement import task as module

    if stage == "analysis" and not _cupy():
        raise Unrunnable("its analysis (matching, maps and playback) runs on the GPU through CuPy, "
                         "which this Python environment lacks")
    calibration = calibrated(_COLD_WORLD)
    built = {}

    def build(bench, folder):
        science = bench.science_context(folder / "context.npz")
        built["science"] = load_science_context(science)
        # Before and after photographs 0.6 s apart: room for the 16-frame movie at 60 Hz.
        pulse = bench.pulse(simulated_runs.Pulse(
            "C:/pulses/rearrangement.json", (0.005, 0.005), lead_seconds=0.5, gaps=(0.6, 0.004),
            periods=({"period_id": "before", "name": "before", "label": "before"},
                     {"period_id": "after", "name": "after", "label": "after"})))
        task = module.SlmRearrangementTask(
            camera=bench.camera, camera_key="camera", slm=bench.slm, slm_key="slm", sequencer_key="sequencer",
            calibration=calibration.calibration, calibration_path=calibration.artifact_path,
            science_context=built["science"], science_context_path=science, pulse=pulse,
            before_period="before", after_period="after")
        built["slm"] = bench.slm
        return task, bench.context(folder / "run", instance_id="slm_rearrangement")

    stand_ins = ()
    if not _cupy():
        # Without CuPy the GPU working point is stood in by the source phase it would prepare: the
        # acquisition up to the before photograph needs nothing else of it.
        @contextlib.contextmanager
        def working_point(**_):
            yield {"initial_phase": built["slm"].apply_phase(built["science"]["phase"]),
                   "gpu_info": {"device_name": "stand-in (no CuPy)"}}, False
        stand_ins = ((module, "acquire_rearrangement", working_point),)
    if stage == "board":
        return _board_fails(build, after=0, world=_COLD_WORLD, stand_ins=stand_ins)
    if stage == "acquisition":
        return _simulated(build, trigger="Acquiring before photograph", delay=0.05,
                          world=_COLD_WORLD, stand_ins=stand_ins)
    # Inside the analysis: the maps of the movie, computed after the before photograph.
    return _simulated(build, trigger="Computing", delay=0.05, world=_COLD_WORLD)


class Unrunnable(Exception):
    """A scenario this computer cannot run, and why."""


#: Task node -> stage -> its simulated run with Stop pressed in that stage (given the shared calibrations).
SCENARIOS = {
    "waveguide_frequency_calibration": {"acquisition": lambda calibrated: _waveguide("acquisition"),
                                        "analysis": lambda calibrated: _waveguide("analysis")},
    "calibration": {stage: (lambda calibrated, stage=stage: _calibration(stage, calibrated))
                    for stage in ("acquisition", "analysis")},
    "slm_feedback": {stage: (lambda calibrated, stage=stage: _feedback(stage, calibrated))
                     for stage in ("acquisition", "analysis")},
    "slm_rearrangement": {stage: (lambda calibrated, stage=stage: _rearrangement(stage, calibrated))
                          for stage in ("acquisition", "analysis")},
}
STAGES = ("acquisition", "analysis")
#: Task node that plays pulses -> its simulated run whose board fails while it waits for frames.
BOARD_FAILS = {"calibration": _calibration, "slm_feedback": _feedback, "slm_rearrangement": _rearrangement}


class Stop(Conformance):
    """(c) Every task node answers Stop by itself, within the host's grace, in each stage.

    The node's own cancel check must end it: the bound is ``host.STOP_GRACE_SECONDS``, after which
    the host would stop the run for it. Leaving by an error after the Stop, or returning from a
    terminal seal that accepted it, is a stopped run (the core's outcome); returning otherwise is a
    run that ignored it. That error is only its Stop (``is_stop``): the host says any other. Every ``camera.frames`` output the runs commit must be the frames dataset
    (rule (b)). A scenario this computer cannot run (``Unrunnable``) is named with its reason."""

    def test_every_task_node_stops_promptly_in_acquisition_and_analysis(self):
        bound = host.STOP_GRACE_SECONDS
        failures = {}
        calibrated = _Calibrated()
        try:
            for node, _ in NODES:
                if node.kind is not NodeKind.TASK:
                    continue
                scenarios = SCENARIOS.get(node.api_name)
                if scenarios is None:
                    failures[node.api_name] = "no simulated run"
                    continue
                missing = [stage for stage in STAGES if stage not in scenarios]
                if missing:
                    failures[node.api_name] = f"no simulated run of its {', '.join(missing)}"
                for stage, scenario in scenarios.items():
                    try:
                        seconds, how, not_frames = scenario(calibrated)
                    except Unrunnable as why:
                        print(f"  rule (c) {node.api_name}, Stop in its {stage}: not run here, {why}", file=sys.stderr)
                        continue
                    print(f"  rule (c) {node.api_name}, Stop in its {stage}: left {seconds:.2f} s later by {how!r}",
                          file=sys.stderr)
                    if not_frames:
                        failures[node.api_name] = f"published camera.frames that is not the frames dataset: {not_frames}"
                    elif how == Left.RETURNED:
                        failures[node.api_name] = f"finished normally after a Stop in its {stage}"
                    elif isinstance(how, BaseException) and not is_stop(how):
                        failures[node.api_name] = f"left a Stop in its {stage} as a failure: {how!r}"
                    elif seconds > bound:
                        failures[node.api_name] = f"took {seconds:.2f} s to answer a Stop in its {stage} (bound {bound:g} s)"
        finally:
            calibrated.close()
        self.assert_rule("c", failures)

    def test_every_task_node_that_plays_pulses_says_the_boards_own_fault_at_once(self):
        import simulated_runs

        failures = {}
        calibrated = _Calibrated()
        try:
            for node, _ in NODES:
                if node.kind is not NodeKind.TASK or not any(
                        requirement.capability_token == "sequencer.streamer" and not requirement.reads_only
                        for requirement in node.device_requirements):
                    continue
                scenario = BOARD_FAILS.get(node.api_name)
                if scenario is None:
                    failures[node.api_name] = "no simulated run whose board fails"
                    continue
                seconds, error = scenario("board", calibrated)
                print(f"  rule (c2) {node.api_name}: left {seconds:.2f} s after the board's report by {error!r}", file=sys.stderr)
                if error is None or simulated_runs.FAULT not in str(error):
                    failures[node.api_name] = f"said {error!r} when its board failed"
                elif seconds > 1.0:  # the simulated camera's own timeout is 2 s
                    failures[node.api_name] = f"said it {seconds:.2f} s after the board"
        finally:
            calibrated.close()
        self.assert_rule("c2", failures)


def _package_classes(packages):
    """The concrete classes defined in these packages, and the modules that would not import."""

    names = []
    for package in packages:
        root = importlib.import_module(package)
        names.append(package)
        if hasattr(root, "__path__"):
            names.extend(info.name for info in pkgutil.walk_packages(root.__path__, package + "."))
    classes, unread = {}, []
    for name in names:
        try:
            loaded = importlib.import_module(name)
        except Exception as error:  # a vendor runtime this computer lacks
            unread.append(f"{name} ({type(error).__name__})")
            continue
        for _, kind in inspect.getmembers(loaded, inspect.isclass):
            if _within(kind.__module__, packages) and not getattr(kind, "_is_protocol", False):
                classes[f"{kind.__module__}.{kind.__qualname__}"] = kind
    return classes, unread


def _adapters(device, token):
    """The classes that can stand for ``token``'s contract in this device type: the concrete classes of its
    factory's package and of the contract's family package offering at least half the contract's methods."""

    _, methods = capabilities.members(token)
    path = capabilities.CAPABILITIES[token].partition(":")[0]
    family = path if hasattr(importlib.import_module(path), "__path__") else path.rpartition(".")[0]
    classes, unread = _package_classes((device.factory.__module__.rpartition(".")[0], family))
    found = {name: kind for name, kind in classes.items()
             if sum(callable(getattr(kind, method, None)) for method in methods) * 2 >= len(methods)}
    return found, methods, unread


def _takes(function, name):
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return True
    return name in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())


class _Opening:
    """The real plugin host over an in-memory channel, opening device types as the core asks it to."""

    def __init__(self):
        from python_stop_enforcement import Core
        self.core = Core()
        self.replies = {}
        heard = self.core.heard

        def capture(message):
            if message.get("t") == "res":
                self.replies[message["id"]] = message
                return
            heard(message)
        self.core.heard = capture
        # Native services (projection, units) go to the native helper, as they do for the other tests here.
        self.process = host.Process(self.core.wire)
        # The process a device's open shares its world through (zlc_plugin.share).
        self.hosting = mock.patch.object(host, "_PROCESS", self.process)
        self.hosting.start()
        self.serving = threading.Thread(target=self.process.serve, daemon=True)
        self.serving.start()
        self.next = 100

    def open(self, device, module):
        """The opened adapter, or the error the open answered."""

        self.next += 1
        identity, instance = self.next, f"device/{device.type_id}"
        self.core.wire.inbox.put({"t": "req", "id": identity, "op": "open", "p": {
            "instance": instance, "type_id": device.type_id, "module": module,
            "parameters": _defaults(device.parameters), "simulation": {}}})
        deadline = time.monotonic() + 30
        while identity not in self.replies and time.monotonic() < deadline:
            time.sleep(0.02)
        reply = self.replies.get(identity)
        if reply is None or "error" in reply:
            return None, (reply or {}).get("error", {"message": "no answer within 30 s"})
        return self.process.instances[instance], None

    def close(self):
        for identity, instance in enumerate(list(self.process.instances), start=10_000):
            self.core.wire.inbox.put({"t": "req", "id": identity, "op": "close", "p": {"instance": instance}})
        self.core.wire.inbox.put(None)
        self.serving.join(15)
        self.hosting.stop()


class _Scpi:
    """A SCPI instrument answering from a table: a query's answer by its command's tail, first match."""

    def __init__(self, *answers):
        self.answers = answers

    def query(self, command, *, patience=None):
        for tail, answer in self.answers:
            if command.endswith(tail):
                return answer
        raise AssertionError(f"the fake instrument has no answer to {command!r}")

    def write(self, command):
        pass

    def close(self):
        pass


def _pylon(values):
    from python_pylon_lifecycle import Camera, Node
    from zlc_atom.devices.camera.pylon import PylonCameraAdapter, PylonCameraConfig

    camera = Camera()
    camera.Gain = Node()
    camera.Gain.value, camera.Gain.GetMin, camera.Gain.GetMax = 0.0, (lambda: 0.0), (lambda: 24.0)
    adapter = PylonCameraAdapter(PylonCameraConfig(str(values["serial"] or "123")), camera=camera)
    adapter._configured = True  # the fake camera stands configured, as after the factory's open
    return adapter, adapter.close


def _smc100(values):
    from zlc_atom.devices.motion.newport_smc100 import Smc100Axis, Smc100Config
    from zlc_atom.devices.simulation.motion.controller import SimulatedSerialPort, SimulatedSmc100

    address = int(values["address"])
    axis = Smc100Axis(Smc100Config(port="COM9", address=address, unit=str(values["unit"])),
                      serial_port=SimulatedSerialPort(SimulatedSmc100(address)))
    return axis, axis.close


def _rigol(values):
    from zlc_atom.devices.rf.rigol_dg4000.source import RigolDg4000Config, RigolDg4000RfSource

    link = _Scpi(("*IDN?", "Rigol Technologies,DG4162,DG4E000000000,00.01.12"),
                 (":FSKey:FREQuency? MINimum", "1e-6"), (":FSKey:FREQuency? MAXimum", "160e6"),
                 (":FSKey:FREQuency?", "2e6"),
                 ("FREQuency? MINimum", "1e-6"), ("FREQuency? MAXimum", "160e6"), ("FREQuency?", "1e6"),
                 ("VOLTage:UNIT?", "VPP"), ("IMPedance?", "50"), ("FUNCtion?", "SIN"),
                 ("VOLTage? MINimum", "0.001"), ("VOLTage? MAXimum", "10"), ("VOLTage?", "1"),
                 ("1?", "OFF"), ("2?", "OFF"))
    source = RigolDg4000RfSource(RigolDg4000Config("USB0::0x1AB1::0x0641::DG4E000000000::INSTR"), link=link)
    return source, source.close


def _suin(values):
    from python_suin_tfg2934a import opened

    source, _ = opened()
    return source, source.close


def _vaunix(values):
    from zlc_atom.devices.rf.vaunix_lms import VaunixLmsConfig, VaunixLmsRfSource
    from zlc_atom.devices.simulation.rf import InMemoryLmsLibrary

    source = VaunixLmsRfSource(VaunixLmsConfig(1001), library=InMemoryLmsLibrary((1001,)))
    return source, source.close


def _tek(values):
    from zlc_atom.devices.waveform.tek_scope.source import TekScopeConfig, TekScopeWaveformSource

    link = _Scpi(("*IDN?", "TEKTRONIX,MSO44,C012345,CF:91.1CT FV:1.44.3.433"),
                 (":HORizontal:RECOrdlength?", "10000"), ("SCAle?", "1"))
    scope = TekScopeWaveformSource(TekScopeConfig("USB0::0x0699::0x0527::C012345::INSTR"), link=link)
    return scope, scope.close


def _hwt3100(values):
    from python_hwt3100 import Sensor, source

    sensor = source(Sensor())
    return sensor, sensor.close


def _n100(values):
    from zlc_atom.devices.waveform.wheeltec_n100.console import IMU_PACKET_NAME
    from zlc_atom.devices.waveform.wheeltec_n100.source import WheeltecN100WaveformSource

    # Its knobs are its settings as the stream showed them; no fake stream exists, so the settings are set.
    source = object.__new__(WheeltecN100WaveformSource)
    source._settings_lock, source._settings = threading.RLock(), {IMU_PACKET_NAME: 100.0}
    return source, (lambda: None)


#: Hardware type -> its adapter over a fake handle (no instrument), and how to close it: the knobs of
#: the type's own class, read as an operator's Device Control reads them.
HANDLES = {
    "camera.pylon": _pylon,
    "motion.newport_smc100": _smc100,
    "rf.rigol_dg4000": _rigol,
    "rf.suin_tfg2934a": _suin,
    "rf.vaunix_lms": _vaunix,
    "waveform.tek_scope": _tek,
    "waveform.witmotion_hwt3100": _hwt3100,
    "waveform.wheeltec_n100": _n100,
}


def _bare_knobs(adapter):
    return [field.metadata.name for field in adapter.tunable_fields()
            if field.metadata.value_type in ("float", "int") and not field.metadata.unit]


class Devices(Conformance):
    """(d) The device-type contract, from zlc_plugin/capabilities.py and PLUGIN_PROTOCOL.md §4/§7."""

    def test_capabilities_are_known_and_adapters_offer_their_contract(self):
        failures = {}
        for device, _ in DEVICES:
            for token in device.capabilities:
                if token not in capabilities.CAPABILITIES:
                    failures[device.type_id] = f"names the unknown capability {token}"
                    continue
                adapters, methods, unread = _adapters(device, token)
                if not adapters:
                    failures[device.type_id] = (f"no class offers {token}'s methods"
                                                + (f" (not imported: {', '.join(unread)})" if unread else ""))
                    continue
                for name, kind in adapters.items():
                    missing = [method for method in methods if not callable(getattr(kind, method, None))]
                    if missing and not hasattr(kind, "__getattr__"):
                        failures[name] = f"lacks {token}'s {', '.join(missing)}"
        self.assert_rule("d1", failures)

    def test_contract_calls_that_take_a_timeout_keep_it(self):
        """A blocking contract call is bounded by its ``timeout`` (§4), which also widens the core's deadline (§7)."""

        failures = {}
        for device, _ in DEVICES:
            for token in device.capabilities:
                if token not in capabilities.CAPABILITIES:
                    continue
                contract = capabilities.contract(token)
                timed = [name for name in capabilities.members(token)[1]
                         if "timeout" in inspect.signature(getattr(contract, name)).parameters]
                adapters, _, _ = _adapters(device, token)
                for name, kind in adapters.items():
                    dropped = [method for method in timed
                               if callable(getattr(kind, method, None)) and not _takes(getattr(kind, method), "timeout")]
                    if dropped:
                        failures[name] = f"its {', '.join(dropped)} take no timeout ({token})"
        self.assert_rule("d2", failures)

    def test_every_numeric_knob_names_its_unit(self):
        """Every numeric tunable field states its unit (§2 field metadata; a count is ``count``).

        Knobs are the open device's. The simulated types (zlc_atom.devices.simulation) are opened here
        by the plugin host; a hardware type's own class is built over a fake handle (``HANDLES``); a
        hardware type none of whose classes declares ``tunable_fields`` has no knob to check. A
        hardware type whose classes declare knobs but that has no fake handle here fails."""

        failures, knobless = {}, []
        opening = _Opening()
        try:
            for device, module in DEVICES:
                try:
                    if device.simulation or _within(device.factory.__module__, (f"{PACKAGE}.devices.simulation",)):
                        instance, error = opening.open(device, module)
                        if instance is None:
                            failures[device.type_id] = f"would not open with its defaults: {error.get('message')}"
                            continue
                        adapter, close = instance.adapter, (lambda: None)  # the host closes it
                    elif device.type_id in HANDLES:
                        adapter, close = HANDLES[device.type_id](_defaults(device.parameters))
                    else:
                        classes, unread = _package_classes((device.factory.__module__.rpartition(".")[0],))
                        offering = sorted(name for name, kind in classes.items()
                                          if callable(getattr(kind, "tunable_fields", None)))
                        if offering or unread:
                            failures[device.type_id] = (
                                f"no fake handle here reads its knobs ({', '.join(offering + unread)})")
                        else:
                            knobless.append(device.type_id)
                        continue
                except Exception as error:
                    failures[device.type_id] = f"could not be built here: {type(error).__name__}: {error}"
                    continue
                try:
                    if callable(getattr(adapter, "tunable_fields", None)) and (bare := _bare_knobs(adapter)):
                        failures[device.type_id] = f"numeric knobs without a unit: {', '.join(bare)}"
                finally:
                    close()
        finally:
            opening.close()
        print(f"  rule (d3) hardware types that declare no knobs: {', '.join(knobless)}", file=sys.stderr)
        self.assert_rule("d3", failures)


if __name__ == "__main__":
    unittest.main()
