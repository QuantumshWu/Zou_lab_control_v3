# ZLC operator guide (the `guide` command; one `## topic` per section)

## overview

ZLC already holds the whole chain: devices → acquisition → processing nodes → plot/fit panels → saved
Figures. You drive it with the same commands the window sends: `guide {topic: "tools"}` names them all, and
`guide {topic: "<a tool's name>"}` says what one takes.

Read first, without devices: `list_plugins` (every device and node type and what it is for; `{type_id}` for
one's fields with choices and units, inputs, outputs and device needs), `plot_catalog` (plot kinds, axis roles,
reductions, fit models), `list_recipes`, and the workspace's `EXPERIMENT_CONTEXT.md` (`read_file`) when it
exists.

State. `get_state` is what the instrument is and does now, and the nearer you ask, the more it tells. With no
arguments: a line for each device, logic node and panel, what it is and how it stands (what is not said is none or
no). `{sections: ["devices"]}`: all their rows say, what each field reads, what each node or panel is set to.
`{node}`, `{device}` or `{panel}`: that row whole, with its `form`: every setting it takes, with its choices,
units, limits and problems. `list_signals` does the same for signals, and earlier runs are in `list_runs`.

Names. A device has an `instance_id` (its key everywhere) and a `role` (its label). A logic node has a
`node_id` that never changes and a `name` the operator may change at any time: address nodes by `node_id`;
when the operator names a node, find it in `get_state` `logic[].name`. Signals are
`@logic/<node_id>/<output>`; a panel's ROI and fit outputs are `@logic/<panel>/<output>`. Runs are
`<node_id>#<n>`.

Replies. A command's reply is how it came out: a Start's is the run that began, or why none did; an edit's, the
`issues` that keep the node from starting; an Apply's, each device's state. An error did not come about, and says why.
What takes longer than 30 s is answered then with `timed_out: true` and goes on: `get_state` tells the rest. A run
goes on after its Start: `wait {node, until}`. When a reply is lost, read the state before doing anything again;
never repeat a Start, Fire or Apply on a guess. `batch {calls: [{tool, arguments}]}` makes calls you have already
decided, in order, and stops at the first that did not come about.

What you read is of the run started last. Asked before that has published anything, a read is answered once it has.
When what it gives is or may be of a run before all the same, the reply's `note` says why: the last ended without any,
a processor at rest made it of an earlier run of its source, or there is nothing now to make it anew of.

Which experiment. `list_experiments` names the programs that run on this computer of the ZLC your zlc-mcp belongs to:
`experiment` (its number), `kind` (an experiment, or a Figure Viewer or Pulse Editor run by itself), `workspace`,
whether you may operate it or only look (`note` then says where its operator changes that). Every other call but
`guide` gives that number, `experiment`: the program it is for. No call starts a program.
A number that no longer runs is refused, naming what does: ZLC was closed or started anew, so read the state again.

Topics: setup, devices, acquisition, pulse, calibration, processing, scan, plot, fit, files, recipes,
lifetime, slm, errors, tools.

## setup

The workspace is one folder: `apparatus.json` (the device draft), `pulses/`, `layouts/` (Task Console
layouts), `data/<YYYY_MM_DD>/` (runs, saved figures, screenshots), `recipes/`. `get_state {sections:
["workspace"]}` names them.

1. Devices: `load_apparatus {path}` or `add_device`, then `apply_devices` (Init). See devices.
2. Nodes: `add_node {type_id, values, source_signal, device_keys, artifact_inputs}` adds a stopped draft and answers
   with its `issues`: what keeps it from starting. `get_state {node}` says what it is set to, and in its `form`
   what it can be: `controls` (each field with its choices, unit and problem), `source_choices`,
   `device_choices`. `edit_node` changes the draft; `start_node` starts it once `issues` is empty.
3. Panels: `add_panel {signal, kind}` and `configure`. See plot and fit.

`save_layout {path: "layouts/<name>.json"}` keeps the board (node drafts and panels); `load_layout {path}` brings it back
(`read_layout` shows what it would load). A row whose device or source no longer fits loads with a note and
an issue that says what to choose: `load_layout` answers with both.

`shut_down_devices` stops every run and closes every device. `close_experiment` closes the application;
it is refused while the Pulse Editor holds unsaved changes unless `discard_changes` (or `pulse_save` first).

## devices

`add_device {type_id, instance_id?, role?, parameters?}` adds a draft row (its Init settings in
`parameters`; `get_state {device}` lists them in `form.controls`). `apply_devices` opens what the draft adds or
changes and closes what it removes; `apparatus.action` says whether it would Init, Apply or Shut down. It answers
when they have, with each one's state. One that did not open makes it an error that names it and says why; the
others are open all the same, and the operator may keep rows that cannot open here on purpose.
`disconnected` is an open device whose instrument stopped answering (`error`): nothing starts on it, and nothing
opens it again by itself. `reconnect_device {device}` does, once the instrument is back: `apparatus.report` says
which settings it has not kept (its power was off); they are not set for you.
`use_template {template: "virtual"}` fills the draft with the simulated bench.

To change a setting, call `tune_device {device, field, value, unit?}` and nothing else: it is Device Control's
Apply. The instrument is set and read back within that one call, so the reply's `readback` is what it reads after
the change, not an earlier reading; nothing has to be read before it or again after it. The call lasts as long as the
instrument takes. What must not be changed is refused with the reason: a field a running node protects, a value the
device does not take. An unprotected live-safe field of a held device needs the operator's `accept_device_risk`.

`devices[i].fields` is what each field read last (null: nobody has read them yet), in its `unit`, and whether it can
be tuned now (`editable`, else the `reason`); its limits and other units are in `get_state {device}`
(`fields[].form`). `read_device {device}` reads them all from the instrument again, however slow it is (about ten
seconds for a SUIN TFG2934A): for a change made at its front panel, not for one of yours. With `reread: false` it
answers from the last reading, asking the instrument nothing; with `unasked: true` an instrument that takes over a
second answers as it was last read or set.
`units: {field: "MHz"}` reads a field in another unit; with `keep: true` the apparatus keeps it as the operator's.

No run is not no output. What is put out now: `get_state` `pulse` (`running`, the `held_point`, `claimed_by`) for the
pulse board, and each source's output field in `devices[i].fields`. `stop_all` drives every one safe.

What a device does beside its fields are its own commands: a stage's `home` and `stop`, an SLM's or an addressing
card's editor (`editor_open`, `editor_state`, `editor_send`, ...). `device_query {device}` lists them with what each does
and the arguments it takes. `device_query {device, command, arguments}` answers one that only reads (`wait_for` can watch
it: an SLM's `editor_state` until `solved`), and `device_command {device, command, arguments}` runs any of them; one that
drives the device is refused while a run holds it. `get_device_log {device}` is its plugin's log.

## acquisition

`camera_measurement` publishes `@logic/<node>/frames` (axes `repeat`, `frame`, `spatial-y`, `spatial-x`): whole
cycles of `frames_per_cycle` frames, `repeat` cycles (0 = until stopped). A blank exposure or ROI field keeps the
camera's current value for that field. It arms the camera and reports `ready`; the triggers come from the Pulse: a run
that goes on while its output has no `shape` gets none. For a finite manual capture, open the pulse in the Pulse Editor
first, then in one batch: `start_node {node}`, `wait {node, until: "ready"}`, `pulse_fire`. Then `wait {node}`, and
`pulse_stop` if the pulse repeats forever.

Calibration and Seamless Scan run their own acquisition and Pulse: start them once, not the camera by hand.
Processors (Occupancy, Frame Survival, Derive, ...) need one `start_node` each, before or after their source
publishes: until stopped they follow it (`phase: following`) and evaluate every acquisition from its first
shot, a new run each time. `waveform_measurement` is to waveform devices what `camera_measurement` is to
cameras; read the source's actual axes in `list_signals {signal}`. Its `trigger_slope` (`rising`/`falling`,
default `off`) with `trigger_channel`, `trigger_level` and `trigger_samples` locks a slow free-running source in
software: each crossing gives one record of that many samples with the crossing in its middle, on a record time
axis that is zero there. With `repeat` N it keeps the records of N crossings; with 0 each record is the latest.

## pulse

Two ways to play a pulse document (`zlc.pulse` JSON in `pulses/`):

- Directly on the board: `pulse_describe {document}` lists its API fields in play order (field_id, label,
  unit, value), scan fields and periods; `pulse_run {document, api_values: {field_id: [value, unit]},
  run_repeats}` compiles, loads and fires, answering `command_id`; `pulse_wait_done {command_id,
  timeout_seconds}` answers once it has played, or why it did not play to its end; `pulse_stop` makes the board
  safe, and no play asked for before it begins after it. While one plays, the next is refused. `pulse_estimate` times a scan plan. While a run holds the
  sequencer, only that run plays on it.
- The Pulse Editor (what the operator sees): `pulse_open {path}`, `pulse_state` (the open pulse as
  `authored`, scan table, Config, board), `pulse_edit`, `pulse_scan`, `pulse_config`, `pulse_subpulse`,
  `pulse_target`, `pulse_validate`, `pulse_save`. An edit answers what it changed of `pulse_state`: the rows
  that are new or other, `<list>_gone` with the ids of those removed, null when nothing changed; one that names
  what the pulse has not is refused. `get_panel_image {panel: "pulse-preview"}` is the open pulse as a timeline;
  `pulse_fire` plays what it shows with its authored repeats; `pulse_hold` /
  `pulse_step` hold one scan point. Each is answered by how it came out: a `pulse_fire` once the board plays, with
  its `command_id`, or why it does not; `last_warning` beside it is what the editor warned of in doing so (a board let
  go that may still play).

`run_repeats` 0 plays until `pulse_stop`. Validating or previewing loads nothing. While a run holds the board
`pulse_stop` is refused: `stop_node` that node. `stop_all` never is.

## calibration

`calibration` captures (or rereads) frames, finds the trap sites and writes a calibration file with its
report figures in the run directory (`logic[].run.directory`, `.artifacts`). Fill its camera, sequencer,
pulse and readout fields from its form, then start it once; it plays its own pulse. To calibrate again
from saved frames, set `frame_source` to `saved` and `saved_frames_path` to the `figures` folder of a run
that saved frames: it then uses no camera or sequencer.

During site review the run carries `request` (`kind: "point-selection"`, payload `points` as `[id, label,
x, y]`, `wait {node, until: "request"}` returns then). Look at the review picture, its points drawn
(`get_panel_image {panel: "review-<node>"}`), and answer `answer_request {node, request, response:
{excluded_point_ids: [...]}}` ([] keeps every site); `response: null` stops the run. A `manual-axis` request
asks the operator to move something by hand, and is answered by the operator at the window: a client can only
stop the run.

## processing

Occupancy (`occupancy`) reads camera frames with calibrations and publishes `counts`, `occupied` and
`frame_judged`. Its `calibrations` artifact input is a list of rows `{path, frames}`: `["rest"]` reads every
frame; frames taken at another exposure get their own row, e.g. `[{"path": LOAD, "frames": ["first"]},
{"path": READOUT, "frames": ["rest"]}]`. Frame words: numbers from 0, `first`, `last`, `rest`. A row with
`frames: []` is kept and not read. Its `form.editor_facts` say which frames each file reads. With
`post_selection: true` (off by default) counts and occupied are valid only where a condition on two frames
holds (`mode: relation` with `frame_a`, `frame_b`, `relation`; or `mode: values` with `value_a`/`value_b`
true, false or any); a cycle without those frames keeps nothing (published invalid, said once).

Frame Survival (`frame_survival`) reads `occupied` and publishes the later verdict where the earlier frame
was occupied and both were judged: its mean over trials is conditional survival, per site. `selection`:
`all`, `consecutive`, `from_first`, `to_last` (resolved against the frames the source carries), `none`, or
`custom` with `custom_pairs: [{start, end, selected}]`; ends are `0`/`first`, `last` or a middle number.
A cycle carrying none of the selected pairs (one frame per cycle, or every selected pair absent) is published
with one `no pair` entry and every value invalid, said once on the node; the run keeps going.

Derive (`derive`) is algebra on one producer's bundle. `values.variables` is a list of rows `{name, terms,
statistic?, over?, publish?}`; a term is `{of}` (a member or another variable), `{number}` or `{boolean}`,
optionally with a pick `at` (an axis or a domain) and `labels` (a list; `first`/`last` follow the axis);
every term after the first has `op` (`+ - * /`, comparisons, `and`, `or`, `and not`, `where`, `where not`).
Example: `{"name": "survived", "terms": [{"of": "occupied", "at": "frame", "labels": ["last"]},
{"op": "where", "of": "occupied", "at": "frame", "labels": ["0"]}], "statistic": "mean", "over": ["Site"]}`;
the mean brightness of each camera frame: `{"name": "brightness", "terms": [{"of": "frames"}], "statistic": "mean",
"over": ["spatial-y", "spatial-x"]}`. Its `form.editor_facts` list the members, axes and labels once the source has
published; issues read `<name> · term k: <reason>`.

## scan

Seamless Scan (`seamless_scan`) plays a pulse over a scan plan and publishes `@logic/<node>/scan` from its source
signal. `acquisition_logic` names the node that takes the shots, the camera's: the scan restarts it and waits until it
is ready; it is to go on until the scan has all its shots (a camera's `repeat: 0`). Left blank, that node must run
already; the processors between it and the scan are started once, by you. `plan` is JSON text `{"axes": [{"port": ...,
"range": {"start": 1, "stop": 10, "count": 200}, "unit": ...}]}`: `count` evenly spaced points, both ends included, or
`"values": [...]` for points of your own. The ports (`pulse:param:<field_id>`, `api:<field_id>`, device fields) are in
its `form.editor_facts`. Every listed axis is scanned. `repeats` are complete sweeps; `shots_per_point` repeat one point
before the next. `estimate_node {node}` gives the plan's Pulse time before Start. Configure the result panel and its
fit before Start: the first sweep already gives a curve.

## plot

`add_panel {signal, kind}` (`image`, `curve`, `histogram`, `rolling`, `facet_grid`, `point_map`; a blank panel without
`signal`, bound later with `configure {binding: {signal}}`). A panel command's reply is the panel's row, `panels[0]`:
a new one's `id` is there. `get_state {panel}` has its `form`: `size_choices` and the `controls` of section
`semantic` (`kind`, `cell_kind`, `reduction`, and one `fate:<domain>:<axis>` per data axis) and `display`
(colormap, limits, bins, uncertainty, ...). `configure {panel, semantic: {...}, parameters: {...}, size,
binding: {window}}` sets them with exactly the values the controls list. Without data yet they are kept for the first
that come: one those refuse is said in the panel's `error` ("Not applied when data arrived: ...") until it is changed again.

`point_map` colours sites by the selected signal's value in their recorded calibration geometry.
Use the panel's axis controls to select or reduce extra dimensions.

Axis roles: `x` for the scanned coordinate, `facet` for independent cells such as sites, `group` for
overlaid series, `reduce` (with `reduction: "mean"`) for repeated trials, a scope pin for one coordinate
such as a frame pair. Per-site scan curves: `facet_grid` with `cell_kind: "curve"`, the scan axis `x`, site
`facet`, repeat axes `reduce`, the pair scoped.

Selectors (ROI, range, threshold, crosshair): `configure {panel, selectors: [{kind: "area", value: {x: [x0,
x1], y: [y0, y1]}, facet_index: null}]}`; an image's area publishes `@logic/<panel>/roi_frame`.
`set_panel_overlay` draws Occupancy's site rings on an image. `rename_panel`, `set_panel_interval`,
`order_panels`, `close_panel`. `get_panel_image {panel}` is the picture; `get_window_image` the whole window as it is on
screen.

A panel is read (`get_panel_image`, `get_fit`, `save`) with all the data there is when you ask, and a command that
changes one is answered once its picture, its fit and what its area publishes are there. Between a Start, a run's end
or a `configure` and a read there is nothing to wait for. When the panel cannot show those data within 30 s the read
says why: a run just started has published nothing yet; a paused board draws nothing (`set_board {paused: false}`).

## fit

`configure {panel, fit: {model, fixed?, initial?, bounds?, fit_all_facets?}}` with the key of one of the
panel's `form.models` (`get_state {panel}`; `plot_catalog {details: true}` gives formulas and parameters). A fixed
value is not optimised. In a facet grid, `fit_all_facets: true` fits every cell. Live fits follow new data.

`get_fit {panel}`: `status` (`current` matches the display; `lagging` rows are earlier but usable; `pending`,
`not_enabled`), `parameter_names`/`parameter_units`, `fixed_parameters`, `sample_axes`, and a row per cell, a page at
a time (`offset`/`limit`, `next_offset`): `coordinates`, `values` and `standard_errors` in the parameters' order,
`reduced_chi_square`. A number there is a result; null is none (the fit failed, and `message` says why; the
parameter was fixed; no error could be had). The fit's parameters are published as signals, each with its uncertainty,
so another panel can plot e.g. `@logic/<panel>/decay_time` per site; `publish_panel_outputs` switches them
(`get_state {panel}`: `form.outputs`).

A cloud's size and place: draw an area around it on its image panel (see plot); `add_panel {signal:
"@logic/<panel>/roi_frame", kind: "curve"}` is the area's profile along x, averaged over its other axes; then
`configure` that panel's `fit: {model: "gaussian_offset"}` and `get_fit {panel}`.

The last shots side by side: `add_panel {signal, kind: "facet_grid"}` and `configure {panel, binding: {window: 6}}`
show each of the last 6 in a cell of its own; `configure {panel, semantic: {cell_kind: "curve"}}` makes the cells
profiles, and `fit: {model, fit_all_facets: true}` fits each. `focus {panel, index}` opens one cell.

## files

`list_files {directory}` and `read_file {path}` read the workspace (relative paths are from its root): text
a page of bytes at a time (`offset`, `next_offset`), PNG/JPEG as an image, a Figure archive (`.npz`) as its
datasets and sections (`dataset`, `plot` with the recipe and fit, `source`, `lineage`; `section` picks one).
Relative paths in other commands are from the workspace root too; a pulse or a layout named without a folder is the one
in `pulses/` or `layouts/`, which is how a node's pulse field names it.

`save {panel, path: "data/.../result.png"}` writes the panel's picture (a PNG, or a PDF/SVG by the suffix) and its
Figure archive (`.npz`); the reply's `saved` lists both. When either file is already there it writes nothing and is
refused, naming it; `overwrite: true` writes over them. `save` on `edit-<panel>` (`edit_panel`, `refresh_panel_edit`)
writes its held snapshot. `open {path}` shows an archive in a Figure Viewer (`get_state` `viewers`: its document,
panels and nodes; `list_signals`: its datasets, `@figure/...`; how the data was taken is in the file, `read_file`).
`add_panel` and `add_node` on one of those signals make a panel or a processor of that window.

`read_signal {signal}` reads a published signal's numbers as a table, a page at a time: each of `rows` has its
`coordinates` on the `row_axes`, and its `values` (and their `sigma`, where there is one) run along `columns`. A null is
no number to use: not taken yet, not valid or not finite. `dataset: true` reads a finite run's dataset so far; of a
node that runs until stopped, the last N shots, which a `rolling` panel of the signal keeps from when it is given its
window (`configure {panel, binding: {window: N}}`). To have every shot, give the acquisition a `repeat`.

That is for looking. For a program that computes, `read_signal {signal, dataset, path: "data/counts.npz"}` writes all
of it to a new file (any folder; never over a file that is there) and answers what it is, `saved` and `bytes`, without
the numbers. The file is a NumPy archive, as a saved Figure's `.npz` is: `file = numpy.load(path)`.

- `file["data"]`: the numbers, (repeat, point, then the value's own axes). `data.sigma`: their uncertainty, where there
  is one. `data.validity`: true where a number can be used; without it all can, unless `about["validity"]` says `invalid`.
- `about = json.loads(str(file["info"]))["sections"]["dataset"]["data"]`: what they are. `about["schema"]` has
  `repeat_domain`, `point_domain` and `cell_domain`, for the axes of `data` in this order, each with its `axes`: `name`,
  `unit` and `coordinates` (null: counted from `index_origin`). A scan's x values are
  `about["schema"]["point_domain"]["axes"][0]["coordinates"]`, in the order of the points.
  Where a domain has several axes (a scan of two things), the place of each point in the `coordinates` of `axes[k]` is
  `axis_codes[k]`, a list or `{"range": [start, stop, step]}`; where it has `axis_code_repeats`, it is
  `numpy.tile(numpy.repeat(those, each), all)` with `each, all = axis_code_repeats[k]`.
- `json.loads(file["lineage.json"])`: how it was taken (the pulse, each node's settings, the devices).

`zlc_data.figure_archive.read_archive` (the checkout's `science/src`) reads all of it.

## recipes

A recipe is an ordinary layout plus named parameters. `list_recipes` lists them (workspace `recipes/`
replaces a bundled one of the same name); `list_recipes {name}` gives its parameters, defaults,
requirements, completion and save notes. `run_recipe {name, parameters, start}` loads it (refused while
nodes run), starts its followers and then its entry node; `start: false` only prepares. The reply names the
result panels and the entry node's run, or says which node did not start and why. Nothing is initialized, sent or
calibrated for you.

## lifetime

Recipe `trap_lifetime`: Camera (two-frame cycles) → Occupancy → Frame Survival (0 → last) → Seamless Scan
→ a facet grid of per-site curves with an Exponential fit (`decay_time`). Its parameters: `camera`,
`sequencer`, `pulse_path`, `calibrations`, `scan_plan` (one hold-time axis), `panel_semantic` (copy
`defaults.panel_semantic` and add `"fate:point:scan.<FIELD_ID>": "x"` for the plan's API field
`<FIELD_ID>`), `repeats`, `shots_per_point`, `frames_per_cycle`, `start_frame`, `end_frame`, `fit_fixed`.
Read `pulse_describe` for the real field id. While it runs, `get_fit {panel}` already has partial rows;
`save` the panels and `save_layout` without stopping the scan.

## slm

SLM devices (`slm.virtual`, the Hamamatsu X15213) are driven by the SLM nodes: `slm_feedback` (camera
feedback onto a Science Context), `slm_rearrangement` (GPU solver, motion plan, movie playback, report),
`rearrangement_measurement`. Their calibration and Science Context are artifact inputs. The SLM nodes run
on the plugin interpreter given at launch; the GPU solver needs CuPy there. A virtual run's success is not
real atom survival.

## errors

A command that is refused changes nothing, and its error says why. One whose work fails on the way (a Start,
`apply_devices` with a device that does not open) answers an error too: `get_state` shows how the rest stands.
Unknown fields or values: read that row's form (`get_state {node}`, `{device}` or `{panel}`). Issues and run
errors name fields by their labels on screen.

A node's row: `phase` (idle, following, waiting, starting, running, stopping, removing), `state`/`status`
(the window's words), `issues` (what blocks Start), `run` (state, ready, progress, request, error,
directory, artifacts). `start_node` on a running node restarts it; `edit_node` while running edits only the
draft (`edited` is true), `revert_node` puts the running configuration back. `stop_node` and `stop_all` are
never refused.

A wait ends in one of three ways: `reached`; `reached: false` at once, when what it is for can come no more; or
`timed_out`, which ends the watching, never the run. `wait {run, until}` is for that run, and `wait {node, until}` for
the node's, to have completed (`until: "ready"`: to be ready; `"request"`: to ask the operator) and answers with the
run's row: one that failed, was stopped or asks something has not completed. Of a processor it is for the run made of
all its source has, or is to have, as that is asked: start the camera or the scan, then wait for the processor; at rest
its last run is that one. When none comes, `note` says why. `wait {signal}` is for data newer than the signal has when
it is asked, also of a run still to start, and of a scan's camera between two points; once what publishes it, and what
that is made of, is at rest, none comes by itself, and the answer has the run that ended without.
`batch` stops at an error, an unmet `expect`, or a wait that has not reached what it is for; what ran stays done.

`list_experiments` answers even while the instrument is busy, and says so: `calls_in_flight`, and
`seconds_since_answer` since it last answered one.
