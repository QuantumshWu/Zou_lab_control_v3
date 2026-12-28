# Workbench: domain model and commands (v3, line B)

The contract the UI (line C) builds its views on and the plugin host (line A,
`docs/PLUGIN_PROTOCOL.md`) serves. After announcement it changes only in commits
whose subject starts with `API:`. v2 reference: `zlc_workbench` (session,
device_manager, device_use, logic, console, console_layout, panel_state,
apps/task_console, apps/mcp), `zlc_runtime` (host, task_run), `zlc_atom/install`.

## 1. Ownership

| Owner | Holds | Never holds |
|---|---|---|
| `zlc-workbench` (Rust crate, no GUI, no Python) | workspace; apparatus draft and live device instances; claims; logic rows (drafts, running configurations, the order each processor follows its source by); runs (lifecycle, run directory, operator requests); board (panel order, titles, layout files); the signal-name grammar | scientific data, plot semantics, plugin science |
| `zlc-core` Runtime / SafeActions | publications, generations, history leases; Stop all's safe actions | names, drafts, panels |
| `zlc-plot` document (desktop science worker) | each panel's authored target, controls, fronts, fit | panel order, layout files |
| plugin host (line A) | plugin processes, their lanes, block leases, safe-action registration for physical outputs, the runs of a processor that follows its source | application state: it reports facts as events |
| TS UI (line C) | views and unsent edits | everything else: it renders `state` and sends commands |

One owner turn (the desktop event loop) applies every command and every plugin event.
A command is checked against its catalogue schema, applied, and answered with the
settled `state`. Nothing
blocks the turn: plugin work is a request whose completion is an event.

What a command sets going (a draft's check, a Start, devices opening) goes on after it. The window's is
answered at once, that it was taken, or why not: its state shows the rest. A client sees no more of it
than the reply, so a client's is answered by how it came out (`outcome.rs`):

| A client's command | Answered when | Its reply, or an error that says why it did not come about |
|---|---|---|
| `add_node`, `edit_node`, `revert_node`, `check_node` | the draft has been checked | the window's, and `issues`: what keeps it from starting |
| `start_node` | the run has begun | `{node, run}`; of a processor, `{node, phase: "following"}` |
| `stop_node` | the run has ended | `{node, run, state}` |
| `stop_all` | every run has ended and every output has reported safe | `{outputs: "safe", runs: {run: state}}`; an error at once when an output did not |
| `remove_node` | the node is gone | `{node, removed}` |
| `apply_devices`, `close_device`, `shut_down_devices` | none is opening or closing | `{report, devices: {instance_id: state}}`: the Device Manager's line, which is the error when one failed |
| `load_layout`, `clear_board` | the board is there and its drafts are checked | `{notes, issues: {node_id: [...]}}` |
| `run_recipe` | its entry node's run has begun (`start: false`: as `load_layout`) | `{recipe, nodes, notes, result_panels, node, run}` |

After 30 s, what still goes on is answered with the window's reply and `timed_out: true`. How the pulse
commands are answered: `docs/PULSE_V3.md`, the MCP tools.

## 2. Identities and names

- **Device instance** `instance_id`: stable identity and claim key, unique, v2's rule
  only: non-empty text with no surrounding space and no `/` (`n100_COM3`, as v2's scan
  names it).
  Minted from the family: `camera`, `camera2`, ... **Role**: display label, unique,
  editable (v2 `role`).
- **Logic node** `node_id`: minted once from the type, never changed: `occupancy`,
  `occupancy2`, ... (v2 `_free_logic_id`). **Name**: display name, defaults to the id,
  v2 `logic_name_problem` rules (one line, no `/`, not `panel-N`, unique by NFKC
  casefold, not another node's id).
- **Panel** `panel-<n>`, monotonic per session.
- **Signals**, one grammar (v2 `stable_signal_key`): `@logic/<producer>/<output>`;
  the producer is a node id or a panel id; it is split at the last `/`. A node's
  outputs are `@logic/<node_id>/<output>` (the RunSpec names them; PLUGIN_PROTOCOL's
  `<instance>/<output>` is this). Panel outputs: `@logic/<panel>/roi_frame` (area
  selector) and `@logic/<panel>/<fit parameter>` (published fit parameters). v3's
  `panel-1/roi/frame`, `panel-1/fit/<p>` and `camera/frames` are renamed accordingly.
- **Run** `run`: `<node_id>#<n>`, n counting that node's starts this session. A task's
  run directory is reported beside it.
- **Operator request** `request`: `<node_id>#<n>:<seq>`, from the run.
- **Draft revision** `draft_revision`: increments on every accepted draft change of a
  node; commands may carry `expected_draft_revision` (stale intent is refused).

## 3. State (what `get_state` and every window `state` message report)

One state, two kinds of reader: a page, which draws forms, and whoever wants to know how
things stand (an AI client, a script). Every row -- a device, each of its `fields`, a
logic node, a panel, a board entry -- says at its own level what its thing is and does,
and keeps what only its window needs to draw it under one key, `form`: controls with
their choices, units and limits, a picker's tree, an editor's model
(`zlc_core::rows::FORM`). Each fact stands in one of the two. Pages are sent both.

`get_state` tells the more, the nearer it is asked, so that no reply is longer than a client
shows its model:

- nothing named: every section, and in it a line for each device, logic node and panel, what
  it is and how it stands (`remote.rs` `Things::line`; a value that says nothing -- none, no,
  an empty list -- is left out);
- `sections` named: those, with all their rows say but their forms;
- a row named (`node`, `device`, `panel`): that row whole, alone or beside the sections.

To a client a panel is one row, what the board says of it and what its drawing says, in the
board's order, and `board` is what is not one panel's. Until it is first drawn (a layout, a
recipe or a run has just added it) the list has what the board says of it, and a call that names
it is answered once it has been drawn. The sections (`zlc_bus::catalog::StateSection`; another name is refused with their
list): `workspace`, `apparatus`, `devices`, `logic`, `board`, `panels`, `pulse` (the board and
what of it is the Pulse Editor's draft; the draft itself is `pulse_state`'s), `viewers` (`[{window,
document, panels, logic}]`), `windows`, `share`, `stop_all`, `diagnostics`. Signals are
`list_signals`', a line each or the one named whole. What could be added to the instrument
(`device_types`, `node_types` and `plot_kinds`, which the pages' choosers list) is no state of it:
`list_plugins` and `plot_catalog` tell it.

Runs are no section: a node's row has its latest, `list_runs` and `get_run` the rest (§3.6).

Documents, as v2 had windows: `document`/`panels`/`signals` are the live board's
(panel ids `panel-<n>`; signals of the apparatus only), and each opened Figure is a
document of its own in its own Figure Viewer window (v2 opened one per Figure):
`viewer: {document {path, title, record}, panels, board, signals, logic, data}`,
window `figure-viewer-<n>`, panel ids `figure-<n>-<k>`, and as `signals` the opened
archive's datasets (`@figure/<k>/<dataset name>`) and its panels' outputs (the record is the
page's: a client reads the file's with `read_file`, and `open_recorded_pulse` reads what it needs
itself, its `key` wanted only where the runs played several pulses). `open {path}`
opens the Figure in a new window; `open {path, window}` replaces that window's Figure
(as its File field does); the live board, its camera and its runs go on. What a command
names says whose it is: one naming a viewer's panel (`figure-<n>-<k>`) or node
(`figure-<n>-<type>`) is that viewer's, whichever command, and so is an `add_panel` or
`add_node` of its signal; a panel cannot be bound to another document's signal. A viewer's
nodes are processors on its data, in a workbench of its own, whose rows are its `logic` and
whose offered types are the processors whose declaration needs no device, file or workspace
resource (its window's Add list). Their outputs (`@logic/figure-<n>-<type>/<output>`) are that viewer's
`signals`; closing the window, or opening another Figure in it, removes the nodes and
their signals. A run there is of the data that stands: started while a processor its source
comes through is at work, it waits for that one, and then for what a panel makes of its
output (a region, a fit) to be made again. The host sends each
viewer to its window as a `state` message `{request, error, result, saved, viewer}`: a
save's answer is the message's own `saved`, as on the Task Console's state.

Windows, as v2 had them: Devices@Zou lab (`devices`), TaskConsole@Zou lab
(`task-console`), one FigureViewer@Zou lab per opened Figure (`figure-viewer-<n>`) and
PulseGUI@Zou lab (`pulse-editor`), and each open device's `<role> control` (`control:<device>`) and
`<role> log@Zou lab` (`log:<device>`), and a run's point review (`review:<node>`), one native window and page each; `get_state` lists
them as `windows: [{window, title, visible, size}]`. Devices opens first, and each
other window is made when it is first shown, as v2 made its windows. Every window is made hidden
and comes on screen once its page has drawn its first whole state (the page's `window_ready`), so
it never opens empty or half laid out; a page that fails first is shown as it stands, its error
said, and one whose script never started is shown when it has loaded. Init (the apparatus
initialized) shows TaskConsole in front, Shut down hides it and shows Devices; `open`
shows a FigureViewer with the Figure (closing it drops its Figure); a sequencer's Control shows PulseGUI
(closing hides it); another device's Control reads it and opens its control window
once its fields are in, each in the unit it shows it in (a refused reading opens it saying why),
at least half the standard width and as tall as its content
(v2's snug fit; closing hides it), Log opens its log window at 0.45 of the screen fit
(closing ends it), and a device that closes takes both; closing Devices or TaskConsole
closes the experiment. Each page is sent only the sections its view reads (TaskConsole:
the live board and the workbench; Devices: the workbench; a FigureViewer: its `viewer`;
PulseGUI: `pulse`; a device's windows: `devices`) and its own plot fronts; each numbers
its commands from its own base (`?base=`, a multiple of 1e12 per window made).
While a point review is open it alone takes input and stays in front (v2's application modal dialog); a window
takes none while its own file dialog is up.
`show_window {window}` brings one forward and answers once it is on screen (a window just made:
once its page has drawn its first whole state; an error if it closes or is hidden first); `close_window {window}` closes one as its ×
does (a Figure Viewer drops its Figure; a control or PulseGUI hides; a log ends; a device's editor ends with its draft;
a point review is rejected, which stops its run), Devices and TaskConsole excepted: they close with the program, which a client
asks by `close_experiment`; `save_image {path?, window?}` captures the
named window (the asking window, a remote client's default TaskConsole).

### 3.1 `workspace`
```json
{"root": "C:/lab/workspace", "data": "C:/lab/workspace/data", "today": "C:/lab/workspace/data/2026_10_20",
 "pulses": "C:/lab/workspace/pulses", "layouts": "C:/lab/workspace/layouts", "layout": {"path": "C:/lab/workspace/layouts/layout.json", "dirty": true},
 "notes": ["logic Occupancy names 'camera' as its camera, which does not provide camera.adapter; the row is kept and cannot start until another device is chosen"]}
```
The workspace is the v2 directory (`apparatus.json`, `pulses/`, `data/<YYYY_MM_DD>/`,
`config_values/`) and `layouts/`, chosen by `--workspace` or `ZLC_WORKSPACE`. Each kind of file
a window opens or saves starts at its open document, else in its own folder (`zlc_workbench::workspace`). `notes` are the last
load's warnings (v2 status strip), cleared by the next load/clear.

### 3.2 `apparatus` (Device Manager draft)
```json
{"path": "C:/lab/workspace/apparatus.json", "dirty": false,
 "simulation": {"image_shape_yx": [96, 128], "grid_shape_yx": [5, 7], "seed": 0, "world_profile": ""},
 "unavailable": [{"module": "zlc_atom.devices.camera.pylon.device_types", "reason": "No module named pypylon"}],
 "templates": ["virtual", "hardware"],
 "discovered": [{"instance_id": "dcam_0", "type_id": "camera.dcam", "role": "dcam_0", "parameters": {...}, "note"?: "PCI bus 19 (0x130000) · PCIROOT(0)#..."}],
 "action": "init" | "apply" | "shut_down" | null,   // what apply_devices would do now (the v2 lifecycle button)
 "busy": null | "Opening 3 devices"}
```
What could be added stands in sections of its own, for the choosers that offer it:

- `device_types` (the Device Manager's Add and each row's Type): `[{"type_id": "camera.virtual_mot",
  "family": "camera", "family_label" (in words, for card titles), "label": "Virtual MOT camera",
  "description", "capabilities": ["camera.adapter"], "physical_outputs": [], "addable": true}]`;
- `node_types` (Add node): `[{"type_id", "label", "node_kind",
  "publishes" (output names, "what its draft declares" or "nothing"), "description"}]`.

### 3.3 `devices` (one row per draft or live instance, in operator order)
```json
{"instance_id": "mot_camera", "role": "mot_camera", "type_id": "camera.virtual_mot", "family": "camera",
 "parameters": {...},                              // the draft's Init settings
 "state": "draft" | "opening" | "open" | "disconnected" | "closing" | "failed",  // live state of this instance; disconnected: open, its instrument not answering (`error`: why) until reconnect_device or close_device
 "resolving": false,                               // opening, what it leaves blank being found first (§4.2 apply_devices)
 "reconnecting": false,                            // disconnected, and reconnect_device under way
 "unopened_ports": [{"port": "COM10", "error": "Incorrect function. (os error 1)"}],  // serial ports its open or search could not open, with the system's words (§4.2 restart_serial_port)
 "pending": "add" | "change" | "remove" | null,     // what apply_devices would do to it
 "error": null | "text",
 "claimed_by": [{"node_id": "camera_measurement", "run": "camera_measurement#2", "protected_fields": ["exposure"]}],
 "physical_outputs": [{"name": "mot_coils", "class": "coil"}],
 "commands": ["editor_open", "editor_send"],       // its own, while it is open: device_command runs one, device_query says what each does and takes
 "device_info": {...} | null,                      // what the open device says of itself: maker, model, serial number, firmware
 "fields": [TunableField...] | null,               // live Device Control, once read (§3.7)
 "form": {"controls": [Control...],                // its settings page: `parameters` as fields
          "control_window": "",                    // the page of a device with an editor of its own
          "policy": {"owners": [...], "reason": "", "risk_enabled": false} | null}}   // Device Control's line, once read
```
`TunableField` = `{name, label, current (readback), unit, editable (bool), reason, form}`:
`reason` is why it cannot be tuned now (v2: "Protected by Camera
measurement", "Stop the active Logic; this field is not live-writable", "Accept risk
to edit this unclaimed live-safe field"). Its `form` is the rest of the `Control` with
`desired`, `live_write`, `device_limits`, `current_text`/`limits_text` (v2
format_quantity: the readable prefix of its unit, or exactly the spelling the operator
picked; an inexact conversion's number -- 40 mVpp read in dBm -- rounded after "≈ " by
the ≈ rule of `zlc_core::units::approximate`: "≈ -23.98 dBm") and
`current_exact`/`limits_exact` (the same with every digit), `units` (the spellings a
number may be read in, `[{value, label, group, decade}]` grouped by unit family, `decade`
each one's power of ten against the row's unit where a decimal shift reaches it, else
null; with the field's `display_unit` they are what Device Control chooses the unit a
row is read in by, once, at its window's first reading; `read_device
{units}` re-reads the row in one: the reading is converted, a Desired draft not yet
applied keeps its digits, read in the new unit, and is never tuned by the change) and
`status`/`severity` (v2's words at rest: Ready, Protected, Stands outside its bounds; Disconnected
on every row of a device whose instrument does not answer, which none of them can then tune).
A field the device declares `derived` (a stage's controller state) is a reading: its row
is never `editable` (reason "Read from the device", status "Read only") and `tune_device`
refuses it. Device Control shows the open device's `commands` as buttons (a stage's Home,
Stop, Enable, Disable, Reset, Status), each sending its catalogue entry; a button is never
held back by an Apply in flight, its answer is the page's note, and the rows are read again.

Bench fabric (PLUGIN_PROTOCOL §10): `published` (Remote on: handed to another
computer; Control, tunes, commands, close and rebuild of it are refused here, and a
node draft that uses it has the issue "… is published on the bench fabric"),
`publishable` (an open device of this computer), `remote` (`{host, port,
instance_id, publisher, role, type_id, label}` for a `remote.device` row: the
device another computer publishes; open, the row's `family`, `label`, outputs,
commands and capabilities are that type's).

### 3.4 `logic` (Task Console rows, board order)
```json
{"node_id": "occupancy", "name": "Occupancy", "type_id": "occupancy", "node_kind": "processor",
 "draft_revision": 12,
 "values": {...},                                     // authoring fields
 "source_signal": "@logic/camera_measurement/frames",
 "device_keys": {"camera": "mot_camera"},
 "artifact_inputs": {"calibrations": [{"path": "...", "frames": ["rest"]}]},
 "auto_preview": true,
 "outputs": [{"signal": "@logic/occupancy/occupied", "contract": "occupancy.occupied", "label": "Occupancy/occupied",
              "shape": "(1) × (2) × (35)" | null}],   // shape: axis sizes per domain once published
 "can_stop": true,                                    // something to stop: a run, a follow, a queued start
 "issues": ["Calibrations must be selected"],        // what keeps it from starting; Start is refused while any
 "can_start": false,                                  // no issues: a Start is taken, and waits for a draft still being checked or a device still opening
 "edited": false,                                     // draft differs from the running configuration
 "state": "idle" | "draft" | "running" | "warning" | "error",   // the v2 row state
 "status": "Draft: Calibrations must be selected",    // the v2 status text
 "phase": "idle" | "following" | "waiting" | "starting" | "running" | "stopping" | "removing",
 "run": RunRow | null,                                // current, else last run
 "form": {"description": "...",
          "controls": [Control...],                   // `values` as fields, problems inline (§3.7)
          "source_label": "Frames" | null,            // the source row's words; null: the draft reads none
          "source_choices": [["@logic/camera_measurement/frames", "Camera measurement / frames"]], "source_tree": [...],
          "source_gate": "..." | null, "device_gates": {...},   // the field that turns the source, or a device, on
          "selector_fields": [...],                   // the draft fields a selector on its output writes
          "device_choices": {"camera": [["mot_camera", "mot_camera"]]},   // value = instance_id, label = role
          "device_labels": {"camera": "Camera"},      // each device argument in words
          "artifact_specs": [{"name", "label", "file_filter", "required", "frame_claims"}],
          "editor_facts": {...} | null, "editor_facts_error": "..." | null, "editor_facts_pending": false,
                                                      // the node's editor_facts answer for this draft
                                                      // (the bench's tunable devices offered as tunable:<key>)
          "preview_offered": false}}                  // the type declares previews (auto_preview has an effect)
```
The acquisition field is a `choice` in `form.controls`: labels are node names, values
are node IDs, `None` is the empty string, and unavailable held references remain visible.
Candidates match the consumer's ready/terminal requirement.
Clearing a node's Name restores its ID. Names cannot take the `signals` heading
or an existing external signal producer's name. While a Task owns the console,
all logic draft controls (including that Task's) are locked; Name stays editable
and the owning Task keeps Stop. A refused Restart leaves the current run intact
and projects a warning with `Restart refused` until the draft changes, is reverted,
or a Restart is accepted.

Start freezes the accepted values, resources, outputs, previews and claims, then
builds a candidate before stopping the previous run. Its command reply can be
`{node, phase: "preparing"}`; construction errors appear as a refused Restart.
A measurement or task, once it may launch, records the bench it starts on
(PLUGIN_PROTOCOL §5): every open device that reports its settings is asked at
once and the run launches when each has answered (status `reading the bench's
settings`, at most 2 s); `RunSpec.apparatus` is its run record's `apparatus`.
A processor's Start is an order to the plugin host to follow its source until Stop
(PLUGIN_PROTOCOL §5): the host begins a run of it on every run of that source, from
its first event on, and each is given its number and row here as it is told
(`Event::Followed`); one that a replaced order had begun is no run of the board. A
Restart stops the old run at once, whether or not the new source has published. A
Task that has the board stops no processor from following.

Starts take effect in the order they were asked, however long each is checked and
built: a run waits for the processors being started that follow what it publishes
and, unless it is a processor itself, for those its own source comes through
(`waiting for Occupancy`; what a panel makes of a signal, a region or a fit, comes from
where that signal does); a processor's Start accepted before a Task's goes on. A
Start refused after such a wait says why on its row. Stop cancels checking,
construction, and queued starts. Acquisition ownership names a concrete child run; it cannot
stop a later replacement run. Run sequence numbers survive node removal and
board replacement, so late events cannot address a new run with an old ID. `ready` requires a ready event, whereas `terminal`
requires successful completion and a source derived from the selected child.

Plot Auto choices are stored as authored intent, separate from the roles resolved
for one schema. A new scan schema recomputes defaults; valid manual roles and
Scope coordinates survive, while a missing Scope coordinate returns to its new
default. Saved targets omit automatically resolved fates so reopening a layout
does not turn Auto into a fixed choice. Older explicit targets retain their
recorded roles.

An empty panel loaded from a layout already carries its saved size, available size
presets and logical display dimensions. These come from the same layout geometry
as rendered frames. Resizing and saving before Start preserve that authored size;
the first frame fills the reserved area without changing the card's dimensions.

The Plot header's Repeat counts come from the accepted immutable dataset prefix.
For each Repeat axis, the other Repeat axes and the last written Point coordinate
are held fixed. Counts measure acquired positions, even when the samples are
scientifically invalid. Point and Cell dimensions remain their declared sizes;
Scope, Facet and reductions do not change this summary. Stopped and Frozen
panels keep the counts of their own snapshots.

The parity regression coverage for these boundaries is kept with their owners:

| Boundary | Root correction | Regression coverage |
| --- | --- | --- |
| Restart and follow | Prepare before replacing; the plugin host runs a following processor, the workbench records the runs of the order that stands | Workbench candidate failure, order, lost follower and frozen output tests; plugin host `follow.rs`; real plugin construction failure |
| Acquisition | Own concrete run IDs; cancel every pending phase; validate declared ready/terminal and source lineage | Parent/child Stop, parent Restart, replacement child, premature completion and late Ready tests |
| Draft and device replies | Apply only current tickets, including remove/recreate and selection changes away and back | Refresh, selection, lifecycle replies, device read and role Apply tests |
| File controls | Reconcile each normal Field independently | Browser check keeps another dirty path and its focus |
| Names and previews | Unicode NFKC/casefold uniqueness; first preview may come from the latest completed run | Unicode names and short-run preview tests |
| Plot configuration | Carry authored intent; resolve automatic roles against the new schema; reject new invalid edits | `restart_configuration.rs` and the v2 configuration corpus |
| Repeat summary | Store acquired coordinate counts with immutable prefixes, independently of validity | Core mapped-coordinate coverage and Plot document header tests |
| Engine release | Recheck the Rust source fingerprint after build and before staging/recording | Release script source-stamp guard; Python/UI stay outside that fingerprint |


v2 status texts are kept: `not started`, `Draft: …`, `following X (waiting for the
signal)`, `following X (source stopped)`, `failed; restarts with the source's next
run: …`, `waiting for A, B`, `restart queued: …`, suffix ` · edited`.

`RunRow`:
```json
{"run": "occupancy#2", "node_id": "occupancy", "state": "starting" | "running" | "stopping" | "completed" | "stopped" | "failed",
 "ready": true, "started_at": "2026-10-20T13:02:11.512+02:00", "ended_at": null,
 "progress": {"message": "point", "current": 3, "total": 20} | null,
 "request": {"request": "occupancy#2:1", "kind": "point-selection", "title": "...", "message": "...", "payload": {...}} | null,
 "directory": "C:/lab/workspace/data/2026_10_20/calibration-2" | null,   // tasks only
 "artifacts": [{"name": "calibration", "path": "final/calibration.npz", "role": "final", "contract_id": "...", "size_bytes": 1234}],
 "generation": "uuid" | null, "stop_reason": null, "error": null | "why it failed"}
```
`error` is the one text of a failure: the console's line, the node's status and this row say it alike, to a
window and to an AI client. The code's own trace of it is in the run's record (`get_run`).

### 3.5 `board`
```json
{"panels": [{"panel": "panel-1", "title": null, "name": "Camera measurement/frames", "interval_ms": 100,
             "overlay_signal": "@logic/occupancy/occupied",
             "published_outputs": {"amplitude": true, "center": false},
             "form": {"signal_tree": [...], "overlay_tree": [...],   // Setting's Signal and Overlay pickers
                      "outputs": [{"name": "amplitude", "label": "A", "signal": "@logic/panel-1/amplitude", "shape": "(1) × (1) × (1)", "live": true, "published": true},
                                  {"name": "center", "label": "x0", "signal": "@logic/panel-1/center", "shape": null, "live": false, "published": false}]}}],
 "paused": false, "selectors": false,
 "active_task": "seamless_scan" | null,
 "frozen": {"panel-3": "Seamless scan is running: this panel's source and fates are fixed until it stops"}}
```
`board.panels` is the panel order (the order of `panels` follows it; it is the order
a layout and a saved figure use). `title` is the operator's panel name or `null` for
automatic; `name` is what the card shows (automatic = the signal spelled with node
names, v2 `<name>/<output>`). Card grid positions stay view state (v2 kept only order
and size; size is the panel target's `size`, presets `1x2 2x2 4x2 1x4 2x4 4x4 4x8 8x4
8x8`). `interval_ms` is one of 100/200/400/800. `published_outputs`: which ROI/fit
outputs the panel publishes as `@logic/<panel>/<output>` (absent = published).
`overlay_signal` (v2 Overlay, `""` = none): the judgement whose site rings the panel's
image is drawn with; its `form.overlay_tree` offers the outputs of the overlay contract
(`zlc_plot.image-point-overlay-status`) of nodes reading the same measurement as the
panel's signal (v2 `overlay_signal_groups`). The desktop reads the judgement in the same
coherent front as the image, as a member of the picture's same-shot group (PLUGIN_PROTOCOL
§5): the image shows the newest shot that has its judgement, and while the judgement of a
newer one is missing (its producer's run not begun, not published, still of the replaced
camera run) it keeps the shot it shows with its rings, then both flip together; a judgement
of another shot is not drawn. A producer that leaves (failed, its node removed) or no longer
follows its source (stopped), and an Overlay set to none, hold nothing. It builds the rings
from the judgement run's
`image_point_overlay_geometry` record and their colours from its data; without an
Overlay a geometry recorded with the image's own run draws passive rings. The row shows
for a panel whose surfaces are images (v2 paints_images): an Image, or a FacetGrid of
image cells, each cell with its own facet coordinate's judgements.
`frozen`: while a Task runs, panels showing its protected signals refuse
semantic/source/overlay edits; display parameters stay editable (v2 §4.5).

### 3.6 Runs
A node's row carries its current or last run (`RunRow`). `list_runs` answers this session's,
of the experiment's nodes and of every Figure Viewer's, newest first; a diagnostics archive's
`state.json` has the experiment's (`runs`).

### 3.7 Controls
Device parameters, node fields, simulation settings and request fields use the panel
`Control` shape (`apps/desktop/ui/src/protocol.ts`), produced from the descriptor's
`Field` (PLUGIN_PROTOCOL §2) and extended by: `"kind": "rows"` with `"columns":
[Control]` and `"value": [{column: value}]`; `"kind": "path"` (a resource's file, or with
`"mode": "dir"` a folder: any path, a relative one naming a path in `directory`; a
resource's offers `filter` and `refreshable`); `"kind": "pair"`; `"enabled": false` (its `enabled_when`
is off: kept, not validated); `"problem"` (this field's own admission note);
`"unit"`, `"description"`, `"required"`, `"blank_label"`.

## 4. Commands (catalogue additions)

Every command is a `zlc_bus::catalog` entry: same schema for the window and an AI client.
A client's that names a `panel`, a `node` or a `device` nobody has is refused before it is
queued, in one way whatever the command (`remote::named`).
`Access` is `read` (all that a client that may only look can call, §5) or `control`. The result is the settled state's
affected rows plus the named fields; `accepted` means the command was applied, a later
plugin event changes `state` again (use `wait`). A result is an object (a device command's:
PLUGIN_PROTOCOL §8).

### 4.1 Queries (`read`, answered without the work queue)
| Command | Parameters | Result |
|---|---|---|
| `get_state` | `node?`, `device?`, `panel?`, `sections?` | §3: the rows named, each whole with its `form` (a node's once its editor is made of its draft); the sections named; with neither, a line for each thing |
| `list_signals` | `signal?` | `{signals}`: each one's name, shape, unit, whether it has data and whether its run is over; the one named, whole (its axes, its newest publication, how many are kept) |
| `list_plugins` | `type_id?` | `{types, errors}`: every type and what it is for; the one named, whole (its settings, inputs, outputs, device needs, commands: PLUGIN_PROTOCOL §2) |
| `get_device_log` | `device`, `lines?` (≤2000) | the instance's stderr ring |
| `estimate_node` | `node` | the type's `estimate_run` answer, or `{status: "unknown", reason}` |
| `list_runs` | `node?`, `limit?` | `{runs}`, those going on and the last 50 that ended (of the experiment, and of each Figure Viewer): of each, `run`, `state`, when it started and ended, and its error's message |
| `get_run` | `run` | `RunRow` + `record`: the run.json in its folder, until it has ended its start.json |
| `read_layout` | `path` | what `load_layout` would produce (nodes, panels, notes), changing nothing |
| `list_recipes` | `name?` | `{recipes: [...]}`, each v2 `zlc.experiment-recipe`'s name, title, description and requirements, or the one named with its defaults: the workbench's bundled recipes (`crates/zlc-workbench/recipes`, v2's trap_lifetime), a workspace `recipes/` one of the same name replacing it |

### 4.2 Apparatus and devices (v2 Device Manager + Device Control)
| Command | Parameters | Access | v2 action → effect |
|---|---|---|---|
| `add_device` | `type_id`, `instance_id?`, `role?`, `parameters?` | control | Add: a draft row at the type's defaults. |
| `remove_device` | `device` | control | Remove: draft only; the live instance closes at `apply_devices`. |
| `edit_device` | `device`, `role?`, `type_id?`, `parameters?` (partial) | control | Rename role / change type (parameters reset to the new type's defaults) / edit settings: draft only. |
| `edit_simulation` | `values` (partial) | control | Simulation world settings of the draft. |
| `use_template` | `template` (`virtual`/`hardware`) | control | New from template: replaces the draft. |
| `discover_devices` | — | control | Scan hardware: every type with a scan (`device_types[].discoverable`) at once, in its plugin process (PLUGIN_PROTOCOL `discover`), but types whose declared resources share a kind (`serial` of `serial:{port}`, `visa`) one after another in catalogue order -- each probes every free resource of its kind at once, so two at a time would find each other's ports in use; types of other kinds and types that bind nothing scan beside them. Each type has one 20 s deadline from its ask (the scan's start, or the answer of the type of its kind before it); a type that misses it is reported and the next of its kind is asked; fills `apparatus.discovered` (with each find's `type_id`) and answers `{found, message, severity}` once every family answered or the deadline passed (`discovered N devices; <families>: <reason>`, `no answer within 20s`, v2's words); a family's answer after the deadline is dropped. Every scan is handed the resources the apparatus binds (PLUGIN_PROTOCOL §2 `resources`: every row's, every live device's) and opens none of them; the line names those of a kind a scanned type binds (`· passed over COM3 (n100)`). `apparatus.busy` says Scanning hardware; while the scan runs, or a family past the deadline still answers, `apply_devices` and another scan are refused (`hardware scan still running: <families>`). |
| `add_discovered` | `instance_id` | control | Copies a discovered entry into the draft: its row alone (a find's `note`, the scan's one line on the hardware it found, stays in `apparatus.discovered` and is in no apparatus file). |
| `load_apparatus` | `path?` | control | Replaces the draft from a `zlc.installation` file, entry by entry: an entry v2 would refuse is left out (`skipped`, with why) and the rest load; dropped settings are `notes`. The Devices@ line says both. |
| `save_apparatus` | `path?`, `replace_unread?` | control | Writes the draft (atomic, strict). A file the draft was not read from in full (it could not be read, or entries or settings were left out: `apparatus.unread` says why) is replaced only with `replace_unread` (the window's Save goes through Save as). |
| `apply_devices` | — | control | Init / Apply: opens what the draft adds or changes (in parallel, admitted in operator order), closes what it removes; runs that claim a closing device are stopped first. Partial failures stay per instance. One physical resource, one row: a row binding one an earlier row or another live device binds fails before it opens (`RuntimeError: serial:COM3 is already bound (to n100)`). A row of a resolvable type that leaves a resource blank (the board's UART, an IMU's port) is `opening` and `resolving`: it is resolved first (PLUGIN_PROTOCOL `resolve`), one row at a time in operator order and handed every bound resource but its own, while every other row opens at once (`busy`: `… · finding sequencer's UART port`). A resolve searches every free port at once (about one port's timeout, attempts said in the listing's order). What it finds is written into its draft row -- the apparatus reads unsaved; Save keeps it -- and the row opens with it under the same checks; the line says it (`sequencer: board UART found on COM5 (…), written into the apparatus -- Save to keep it`) and the device log as `found: …`. A search that finds nothing never writes the row: one that can open without it does (the board on Auto without a port, over JTAG; device log: `not found: no board UART on the free ports (…)`), any other fails with what it tried and passed over. A row whose named serial port would not open, whatever the reason, is resolved the same way, once, without that port (`n100: … COM3 could not be opened: The system cannot find the file specified. (os error 2) -- …; looked again: N100 streaming on COM5, written into the apparatus -- Save to keep it`); nothing found fails it with those words and what each other port said, the row keeping its port. An open may add a `note` to the line (`sequencer: opened over JTAG-to-AXI under Auto, not its UART`). Every open, resolve or close failure is also a line in that device's log. Shut down, Close or an Apply that takes the row out drop its resolve; a late answer opens and pins nothing, and the next row is asked once it is in. |
| `close_device` | `device` | control | Close one live instance (its claiming runs are stopped first); the draft keeps it, so `apply_devices` reopens it. |
| `reconnect_device` | `device` | control | The Device Manager's Reconnect: a `disconnected` device gets a new connection to its instrument (PLUGIN_PROTOCOL §7). Unlike `close_device` and `apply_devices` only this device is touched, its row's edits wait, Remote stays on, another instrument in its place is refused, what this program had set on it since its Init (a camera's exposure and region) is put back, and `apparatus.report` names each setting the instrument itself has not kept; none of those is set. Answered once it is over; one that does not connect stays `disconnected`, with the new `error`. Refused while a run still holds the device. On either computer for one published to another. |
| `shut_down_devices` | — | control | Shut down: stops every run, closes every instance. Never refused. |
| `restart_serial_port` | `device`, `port` | control | A USB-serial adapter can get stuck: its COM port is listed and Device Manager says it works, yet every open of it fails (`Incorrect function. (os error 1)`, `A device attached to the system is not functioning. (os error 31)`). Each open, Reconnect or resolve of a row on this computer carries the serial ports that would not open on its way, each with the system's own words (PLUGIN_PROTOCOL §7 `serial_faults`, from the one shared serial-open path, Rust and Python alike); a row that stands failed, disconnected, or open without a port it could not open (an Auto board that opened over JTAG) lists those it was looking on -- the ports its row names, or, for its search, the free ports it probed -- in `devices[].unopened_ports`, unless another row binds one (a fault an open meets on any other port, beside it in the same plugin process, is not the row's). The Devices window says each and offers *Restart USB device and retry* beside it. Whether a port is stuck, gone or open in another program is for whoever reads the words; the command takes any of them. It restarts the device node that owns the port (the Ports-class node whose PortName it is: a CH340/CP210x's USB device, an FTDI adapter's FTDIBUS node) with `pnputil /restart-device`, elevated, so Windows asks the operator once (`busy`: `restarting COM10's USB device`; Init/Apply and another restart are refused meanwhile), within 60 s, off the event loop; answered `{device, port, restart: {outcome, node?, words?}}` once done. `restarted`: the row opens again as Apply opens it (a failed one opened, an open one closed and opened, its runs stopped first), and the line says how once it settles (`COM10's USB device restarted · n100 opened again · 2 devices loaded`); `declined` (the Windows confirmation), `absent` (`COM10 is no longer on this PC: nothing was restarted`) and `failed` (pnputil's words) open nothing and are said on the line. Each is a `device_port_restart` journal line and a line in the device's log. Not offered for `remote.device` rows: that computer's own app offers it. |
| `read_device` | `device`, `units?`, `keep?`, `reread?`, `unasked?` | read | Device Control open/Refresh: reads `fields` (PLUGIN_PROTOCOL ops `fields`, `values`); `units` {field: spelling} reads those fields in that unit from now on (the device converts: an RF level depends on its load); `keep`: the operator picked them, and the apparatus entry keeps them (`units`, saved with it): the device opens in them, its recorded state is converted into them and a scan offers its axes in them. `reread: false`: from what the device last said, its instrument not asked again (another unit of a reading at hand). `unasked`: a reading the operator did not ask for -- Device Control opened or come back to, a run that let the device go, the core's own after Stop all: an instrument that takes longer than a second to read is not read again, its rows stand as they were last read or set, and only Refresh finds what was changed at its panel. |
| `tune_device` | `device`, `field`, `value`, `unit?` | control | Device Control Apply of one field (`value` in `unit`, else the field's own); the reply holds the readback in that unit, and the field's row, where it is read in that unit, shows it with the reply. What else the tune moved (a limit, a coupled field) follows once the device has said it. Refused when protected by a claim, or claimed and not `live_write`, or claimed without the operator's risk acceptance; a claimed device whose fields nobody has read is asked for them first, as only it says which are live-safe and coupled. So nothing has to be read before a tune, nor again after it. |
| `accept_device_risk` | `device`, `accepted` | control | Device Control's Accept risk: allow tuning unprotected live-safe fields of a device a run claims (bound to that claim). |
| `publish_device` | `device`, `published` | control | Remote on (v2's switch): hand an open device to the other bench computers, or take it back. Refused for a device a run holds and for a `remote.device` row (a relay loop). Shut down withdraws first. |
| `device_query` | `device`, `command?`, `arguments?` | read | Without `command`: the open device's own commands (PLUGIN_PROTOCOL §8), `{device, commands: [{command, summary, reads?, arguments?}]}`, answered at once. With one that is declared `read_only`: what the device answers. |
| `device_command` | `device`, `command`, `arguments?` | control | Run one of an open device's own commands (a stage's `home`, an SLM's `editor_send`): Device Control's buttons and the editors' windows send these too. A file it names is the workspace's when relative. Refused when the device has no such command (naming those it has), for an argument it does not take, for a published device, and while anyone uses the device when it is declared `drives`. |

### 4.3 Logic (v2 Task Console rows and editors)
| Command | Parameters | Access | v2 action → effect |
|---|---|---|---|
| `add_node` | `type_id`, `node_id?`, `name?`, `values?`, `source_signal?`, `device_keys?`, `artifact_inputs?` | control | Add logic: a stopped draft (devices default to the first compatible instance). Its plugin instance opens (PLUGIN_PROTOCOL §3) to answer draft queries. |
| `rename_node` | `node`, `name` | control | Rename. |
| `edit_node` | `node`, `values?` (partial), `source_signal?`, `device_keys?` (partial), `artifact_inputs?` (partial), `auto_preview?`, `expected_draft_revision?` | control | Edit fields / connect a source / pick devices / choose files / auto-preview. Each value is checked against its field first (unknown field or invalid value: refused); completeness and cross-field admission become `issues`. Allowed while running: the run keeps its configuration, the row shows `edited`. |
| `check_node` | `node` | control | Validate / Refresh files: re-reads the chosen files and re-runs admission. |
| `revert_node` | `node` | control | Revert: the draft becomes the running configuration again. |
| `start_node` | `node`, `expected_draft_revision?` | control | Start, or Restart when running: admission (`issues` empty, devices open and unclaimed by other kinds of lease, and, of a node that plays for its shots, everything its source comes through running or the acquisition it starts itself); claims, stopping the run that holds one of its devices; a Task gets its run directory and `start.json`; `run.start` to the instance, a measurement's or task's carrying the bench at Start (`apparatus`). A processor follows its source until Stop: it runs on every run of that source from its first event, the one that stands first, and the source need not have published yet. With `auto_preview`, declared previews get panels when their signals first publish. |
| `stop_node` | `node` | control | Stop: cancels a following processor, a waiting start and an operator request; the run drains, seals, writes `run.json`; claims release at terminal. Never refused. |
| `remove_node` | `node` | control | Remove: a running node is stopped and removed at its terminal (`phase: removing`). |
| `answer_request` | `node`, `request`, `response` (object, or null to cancel = Stop) | control | Operator input (`point-selection`, `manual-axis`, any kind a type declares): refused unless `request` is current; a `manual-axis` (a hand moves the knob) is answered only at the window, a client may only cancel it (v2). A request made after Stop is answered as the Stop and never shown. A `point-selection` payload names `output_name` (the image), `points` (`[id, label, x, y]`, x/y on the image's axes) and `confirm_label`; its answer is `{excluded_point_ids}`. The window reviews it in its own window (`review:<node>`, titled with the request, the other windows waiting) on `review-<node>`, an Image panel held on the image's read with the candidates drawn as the review marks them (window command `point_review_state {panel, excluded, selected}`; closing the window answers null). The host opens both with the request and closes them once it is answered or the run is over; without windows there is the panel alone. |

### 4.4 Board and layout (v2 Task Console board)
| Command | Parameters | Access | v2 action → effect |
|---|---|---|---|
| `order_panels` | `order` (panel ids) | control | Drag cards: missing ids keep their relative order after the given ones. |
| `rename_panel` | `panel`, `title` (null = automatic) | control | Panel name. |
| `set_panel_interval` | `panel`, `interval_ms` | control | Update interval (100/200/400/800). |
| `set_panel_overlay` | `panel`, `signal` (one of its entry's `form.overlay_tree`; null/"" = none) | control | v2 Overlay; refused for a Task-frozen panel. |
| `publish_panel_outputs` | `panel`, `outputs` ({name: bool}) | control | Panel publisher row: which ROI/fit outputs it publishes, of those it makes (its `form.outputs`); refused for a frozen panel, and for a Figure Viewer's, which publishes all it makes, to that window alone. |
| `set_board` | `paused?`, `selectors?` | control | Pause live display; selectors (plot gestures) on/off. |
| `save_layout` | `path?` | control | Save layout (`zlc.console-board`, §7.1). Only stopped drafts are written. |
| `load_layout` | `path?`, `stop_running?` | control | Load: whole-board replace; refused while anything runs unless `stop_running`, which stops it and replaces the board once it has stopped (the window is told `replaced: false`, `waiting_for`; v2 _replace_board). |
| `clear_board` | `stop_running?` | control | Clear: same rule, empty board. |
| `run_recipe` | `name`, `parameters?`, `start?` (default true) | control | v2 `lab_run_recipe`: loads the recipe's layout with its parameters (refused while anything runs), starts followers then the entry node, each once the one before it has started (one that does not start ends the recipe, with a note), their runs acting for the client that ran it. |

`path?` may be omitted only by the window (file dialog). Existing panel commands keep
their schema except that `add_panel`'s `signal` is optional (v2 adds a blank panel whose
signal is chosen in its Setting); `configure` is refused for the semantic part of a
`board.frozen` panel.

Panel Edit (v2 PanelEditorView: an exact revision held still to edit, fit and save):
`edit_panel {panel}` opens the board panel's Edit, `edit-<panel>`, a panel of the live
document on the read the panel had then (and its Overlay's judgement); a second
`edit_panel` only names it. `refresh_panel_edit {panel}` (Refresh snapshot) holds the
panel's newest read instead; `close_panel {panel: "edit-<panel>"}` closes it, and
closing the panel closes its Edit. The two share one configuration: what an operator
changes on either (semantic, parameters, fit, size, selectors, viewport, focus,
thresholds) is given to the other; the Edit's binding is fixed, the panel's Task
protection holds for it, and it publishes no ROI or fit outputs. The Edit's state row
carries `edit: {panel, at_ms, revision, advanced}` (`advanced`: the panel's signal has
newer data); it is not on `board.panels`. Its page's Save figure (v2's group) is
`save {panel: "edit-<panel>", path, overwrite?}`: the held picture and its archive, the
state's `saved` naming both. `save` writes over no file unasked: when the image or the
archive is already there as it writes, it writes nothing and `saved` is `{exists:
[those files]}`; the page lists them and asks Overwrite or Cancel, and Overwrite sends
the save again with `overwrite: true`. A remote client's `save` is refused naming the
files, and passes `overwrite: true` to write over them. The host may instead pass a list,
`overwrite: [files]`: only the files it names are written over, the others refused.

A Figure Viewer data editor's Save as… (`data_editor {editor, intent: {op: "save_as",
note, path?, overwrite?}}`) is that `save` of its preview panel: the archive and its
picture beside it (`.png`). Without `path` the host's Save dialog chooses the archive and
asks before replacing it, so the save passes `overwrite: [that archive]`; a picture already
there is refused alone, `saved` being `{exists, path}` (`path` the archive), and the page
asks as the Edit page does, Overwrite sending `save_as {path, overwrite: true}`. A `path`
without `overwrite: true` is refused naming every file there.

### 4.5 `wait` (extended)
`wait {node or run, until: "completed" | "ready" | "request", timeout_seconds}` answers when
that run, or that node's, reaches it (immediately if it already has) with its `RunRow`, and with
`reached` false once it has ended otherwise or asks the operator. Which run that is, numbers say (`Workbench::due`): the
one named; of a Start under way, the one it comes to; of a processor that follows its source, the first made of all there
was of that as it was asked, what was owed with it (`Runtime::moment`: a Start its source had been given counts), which
is known by the run of its source each of its runs goes through (`Event::Followed`, `of`); else the node's last. When
that comes to nothing `reached` is false and the reply's `note` says why, without a `run`.

`wait {signal}` answers when the signal has data newer than when it was asked, of a run still to start too; once none
comes by itself it answers with `reached` false and the run of the node that publishes it. That is the Runtime's to say
(`Runtime::standing_while`), told of what it does not know: the Starts accepted and the runs not over, a scan's camera
with them, which is begun again at each point (`Workbench::to_come`); what a panel has yet to make for the first time;
and what is made as a panel draws that draws nothing (a paused board), which the reply's `note` then says. A wait is on
the board that has the node it names, the live one or a Figure Viewer's, and is refused when none has it.

A read is not waited for: `read_signal`, and what a client reads of a panel (`get_panel_image`, `get_fit`, `save`), is
answered once it can be of all there was of its signal as it was asked (`Runtime::moment`, `Runtime::behind`): the panel
has drawn that. It is what stood of the signal then; or, where something was owed (`Runtime::standing`), that: the first
of a run that had been started, by its own Start or by that of what it is made of; and what a processor or a panel had
still to make of what there was, a fit's parameter or a region's output, to its end. What is started after a read was
asked holds it up no more, and what is of that is given as soon as there is any. After 30 s a read is told what is
missing and how what stands is read, and at once when a panel does not draw it (its error, a paused board). Where what
is given is not of the last run, or may not be, the reply's `note` says why (`Runtime::stale`): the last is over with nothing
of the signal published; or the signal, or one it is made of, is what a processor at rest made of a run of its source
before the last; or there is nothing now to make it anew of (an area cleared, an output renamed, a node removed, a
source given that has yet to publish). A client's panel command is answered once all it makes is there: the picture, the
fit, and the first answer of its region.

## 5. Who may change things (v2's model)

- The operator at the window: everything, with no arming step (Init/Apply, tune,
  On Pulse, pulse play work as in v2).
- AI clients of this Windows user on this computer (the program's door, `zlc_bus::door`):
  what the operator may do, or only the `read` commands, as the operator has it now (the Devices
  window's `let_clients_operate {operate}`, no client's command; `--mcp-read-only` starts it off).
- What protects a running experiment is the run's claims: owners and protected fields
  (`tune_device`, Device Control's Accept risk), and the claims check on a run's
  `pulse_*` commands.
- A plugin crash is that device's error state (v2): the runs that claim it stop with the
  error, and `apply_devices` reopens it.
- `stop_all` stops every run and drives every registered output safe: the pulse board's
  SAFE and each open device's `physical_outputs` (PLUGIN_PROTOCOL §7). Never refused to whoever may
  operate.
  Every output is asked at once, off the window's turn; the state's `stop_all.state` is
  `making_safe` until each has answered, then `safe` or `not_safe` (with `failures`),
  and the command is answered then (a client's: once the runs have ended too, §1).

## 6. Plugin host interface (B ↔ A)

The workbench consumes descriptors and never branches on a concrete type. It drives
the host through one Rust trait, `zlc_workbench::Plugins`, and is told by one enum,
`zlc_workbench::Event`; both are read, with what each call and event means, in
`crates/zlc-workbench/src/lib.rs`. The desktop implements the trait over line A's
`zlc-plugin-host` (`crates/zlc-desktop/src/workbench_host.rs`): a call that waits for a
plugin runs on a worker thread, and its answer and the host's own events come back as
workbench events on the window's turn. `follow` waits for no plugin and stands when it
returns: from then on the host itself begins the processor's run on every run of its
source, whatever the window is doing, and reports each as `Followed`.
The host's application requests map as: `run.operator_input` → `RunRequest`
(answered by `answer_request`), `run.artifact` → registered only when the file exists
inside the run directory, `run.acquire` → `RunAcquire`, `core {command, params}` → that
catalogue command, sent exactly as a remote client's call under the run's origin, its
result answering the run; the command arrives with
`_run` (the asking run id) beside its parameters. The pulse board's own commands are
answered before they reach the window (PULSE_V3 "Run claims"), held to
`Workbench::active_runs()` -- each active run by its node's plugin instance, with the
devices it holds -- as the window last stated them. Device instances open when the
apparatus is applied and stay open across runs; a run claims them by `RunSpec.devices`.
`RunSpec`: `run`, `node_id`, `type_id`, `values` (enabled fields), `source_signal`,
`devices` (argument → instance_id), `artifacts` (name → path or frame claims),
`resources`, `directory` (tasks), `outputs` (output name → signal name), `origin`,
`apparatus` (a measurement's or task's bench at Start; `snapshot` is answered within
`SNAPSHOT_WAIT`, a device busy past it as not answering).
The events `Failed` and `Displaced` say nothing of the run a lost instance was in: that one
ends by its own `RunFinished`, as every run does, which comes after.
`RunAcquire` is v2's `restart_logic` (Seamless/feedback starting their acquisition
node): the workbench restarts that node with its running configuration and answers
`ticket` at `ready` or `terminal`. Data never crosses this trait: plugins publish into
the Runtime through A's data plane under the signal names the RunSpec gives.

## 7. Persistence (v2 formats, read and written as v2)

### 7.1 Layout `zlc.console-board`
```json
{"format": "zlc.console-board",
 "panels": [{"panel_id": "panel-1", "signal": "@logic/camera_measurement/frames", "title": "...", "kind": "facet_grid",
             "cell_kind": "curve", "size": "2x2", "interval_ms": 100, "semantic": {...}, "display": {...},
             "interaction": {...}, "fit": {...}, "overlay_signal": "", "published_outputs": {...},
             "selector": {...}, "crosshair": {...}, "classifier_thresholds": [], "focused_cell": null}],
 "logic": [{"node_id": "camera_measurement", "name": "camera_measurement", "api_name": "camera_measurement",
            "values": {...}, "source_signal": "", "device_keys": {"camera": "mot_camera"},
            "artifact_inputs": {}, "auto_preview": true}]}
```
Load = v2 `resolve_layout`: wrong `format` or unknown `api_name` refuses the file;
values are intersected with today's fields (unknown ignored, missing at default, a
refused value reset with a note); a device that no longer provides the capability or a
source of another contract keeps the row with a note (Start refuses it); node ids are
kept; panel ids are minted fresh and every `@logic/<saved panel>/…` respelled; a
reference to a panel the file lacks is dropped with a note. Panel fields map to the v3
panel target: `semantic`→`semantic`, `display`→`parameters` (`window` → the binding
window), `fit`, `selector`+`crosshair`→`selectors`, `focused_cell`→`facet_focus`,
`classifier_thresholds`, `size`; `title`, `interval_ms`, `interaction`,
`overlay_signal` (respelled like `signal`), `published_outputs` are kept and written back.

### 7.2 Apparatus `zlc.installation` (`<workspace>/apparatus.json`)
`{"format": "zlc.installation", "simulation": {...}, "devices": [{"instance_id",
"role", "type_id", "parameters", "units"?}]}`, exactly these keys (`units`: field -> the unit the operator picked in Device Control, written only when it holds one); strict JSON; written only by
`save_apparatus`. An unknown `type_id` is kept and shown failed with the import
reason; an unknown parameter is ignored with a note (v2 refused the whole file). Such a
file is `unread`: the draft shows unsaved and Save does not write back fewer devices or
settings than it holds. A device type may declare `identity` (`visa:{resource}`): of
two rows naming one instrument the later is refused before it opens (v2's broker); and
`resources` (`serial:{port}`) likewise, a blank one found on Init and written back
into the draft (§4.2 `apply_devices`). A
device and a logic node may share an id: a node's plugin instance is `node/<id>`.

### 7.3 Task runs (`zlc.task-start` / `zlc.task-run`)
`<data>/<YYYY_MM_DD>/<api_name>[-n]/`, allocated only at a real Start. `start.json`
once, before any irreversible work: `{"schema": "zlc.task-start", "run_id", "task":
{"api_name", "instance_id"}, "input": {"authored", "source_signal", "devices": {arg:
{"instance_id", "capability"}}, "artifacts", "resources"}, "started_at"}`. `run.json`
once at terminal: `{"schema": "zlc.task-run", "run_id", "task", "input", "status":
{"state", "started_at", "ended_at", "progress", "stop_reason"}, "artifacts": [{"name",
"path", "role", "contract_id", "size_bytes"}], "error"}`. Nothing in between; a
crash leaves only `start.json`. Measurements and processors have no run directory.
The directory and `start.json` are made by the run's start, off the window's turn and
before the plugin hears of the run (`Event::RunDirectory` names it); `run.json` is
written off the turn too, and `get_run` answers the record it wrote.

## 8. v2 design mistakes fixed here

1. **Composition lived in Qt presenters** (`console.py` 10.5k lines, `DeviceManagerPresenter`,
   `ExperimentGuiFlow`): run orchestration (restart queueing, follow intent,
   acquisition parent/child, task takeover, device preemption), apparatus reconcile
   and Device Control state ran on the GUI thread, spread over three owners. Now one
   Rust model; views only render state.
2. **MCP was a second path** (`control_action`, `control_device`, string dispatch,
   developer reflection, 34 tools with gaps: no device add/remove, no
   `published_outputs`, no request answers). Now the window and MCP send the same
   schema'd commands; nothing is UI-only except file dialogs.
3. **One button inferred its command** (Init/Apply/Shut down/Refresh from derived
   state): explicit `apply_devices`/`shut_down_devices`, with `apparatus.action`
   telling the view what Apply would do.
4. **Hard-coded device keys** (`"sequencer"`, first `camera.adapter`): claims are by
   instance id through device fields only.
5. **Five overlapping lifecycles** (NodeHost phase, TaskRun state, plane generation,
   console row pseudo-states, following): one run state machine (`RunRow.state`) plus
   the row's `phase`; the row `state`/`status` are projections of them.
6. **Undeclared bench extras** (`restart_logic`, `tunable_devices`, ...) injected by
   parameter name: acquisition is a declared host event (`RunAcquire`); device access
   goes through claimed proxies.
7. **Request kinds hard-coded in the console**: any kind is shown from its declared
   payload; the response is the request's fields.
8. **Stale outputs after Stop** (`_logic_outputs` returned the last host's
   declarations): outputs always come from the current draft's `declare_outputs`.
9. **Inconsistent load tolerance** (unknown device type kept, unknown parameter refused
   the file): both are kept/ignored with a note.
10. **Two spellings for derived signals** in v3 (`panel-1/roi/frame`) against v2's
    `@logic/panel-1/roi_frame`: one grammar, owned here.

## 9. v2 action → command

| v2 (Qt signal / method / MCP) | v3 command |
|---|---|
| Device Manager add / remove / role / type / parameters / template / scan / add discovered | `add_device` / `remove_device` / `edit_device` / `use_template` / `discover_devices` / `add_discovered` |
| Device Manager load / save (`lab_devices`) | `load_apparatus` / `save_apparatus` |
| `toggle_lifecycle` Init / Apply (`lab_initialize`) / Shut down (`lab_close session`) | `apply_devices` / `shut_down_devices` |
| `close_device` | `close_device` (v3 also has `reconnect_device`) |
| Device Control open / refresh / apply / risk / unit (`lab_device_action`) | `read_device` / `tune_device` / `accept_device_risk` (unit: `read_device {units}`) |
| Device log | `get_device_log` |
| Remote publication toggle / the other machine's Scan hardware | `publish_device` / `discover_devices` (`remote.device` rows, crates/zlc-fabric) |
| `add_logic` / `rename_logic` / `update_logic_draft` (`logic.add/rename/update`) | `add_node` / `rename_node` / `edit_node` |
| `refresh_logic_files` (`logic.validate`) / `revert_logic_draft` (`logic.revert`) | `check_node` / `revert_node` |
| `start_logic` / `stop_logic` / `stop_active_task` / `remove_logic` | `start_node` / `stop_node` / `stop_node` / `remove_node` |
| `set_logic_auto_preview` | `edit_node {auto_preview}` |
| point review / manual axis (`lab_review_points`) | `answer_request` |
| `control_estimate` (`lab_estimate`) | `estimate_node` |
| `reorder_panels` / title edit / interval / `set_paused` / `set_deriving` | `order_panels` / `rename_panel` / `set_panel_interval` / `set_board` |
| Overlay (`overlay_signal` of the panel record) | `set_panel_overlay` |
| `update_panel_published_outputs` (panel publisher row) | `publish_panel_outputs` |
| `save_screenshot` (window image, `lab_screenshot`) | `save_image {path?, window?}` (that window's page as composed on screen; the window asks for the file, a remote client's goes to today's folder and its reply carries the PNG); `get_panel_image` for one panel |
| `save_layout` / `load_layout` / `clear_board` / `lab_run_recipe` / `lab_recipes` | same names / `run_recipe` / `list_recipes` |
| `lab_state` / `lab_catalog` / `lab_wait` | `get_state` / `list_plugins` / `wait {node, until}` |
| `lab_results` / `lab_screenshot` | `get_fit` / `get_panel_image` (existing) |
| `edit_panel` / `refresh_panel_snapshot` / `save_panel_figure` | later: `edit_panel` / `refresh_panel`; `save` (existing) |

## 10. Alignment with PLUGIN_PROTOCOL v1 (all settled in PLUGIN_PROTOCOL a21083b)

1. Output signal names come from `RunSpec.outputs` (`@logic/<node_id>/<output>`), so v2
   layouts and panel references load unchanged; `run.begin` uses those names.
2. Node ids are v2's `<api_name><n>` under v2's name rule; no other grammar applies
   to node or device ids. A layout node whose id a device also has gets a fresh id on
   load, with a note (devices and nodes share the plugin host's instance names).
3. Node descriptors also need v2's `artifact_inputs` (`name`, `label`, `contract_id`,
   `suffixes`, `required`, `frame_claims`), `previews` (or the `declare_previews`
   query), `acquisition_input` + `acquisition_completion`, `artifact_outputs`,
   `description`, and per-requirement `enabled_when`.
4. A run asks for its acquisition node with an event (`run.acquire {node,
   completion}` → workbench `RunAcquire`), replacing v2's injected `restart_logic`.
5. Claims are decided by the workbench (a requirement takes its device exclusively, a
   device the draft names is shared, v2's rule; Device Control tunes are refused on
   protected fields and the fields their dependency groups couple to); the host routes `device` calls to
   the instances `RunSpec.devices` names. Besides the requirements, a draft may name
   devices itself (`resolve_device_claims`: a scan's device axes): each is claimed with
   its named fields protected and passed as its own argument (`tunable:<key>`).

## 11. Where it lives

`crates/zlc-workbench`: the model, admission, layout/apparatus/run-directory codecs,
the `Plugins` trait; pure Rust, tested without a window. `crates/zlc-bus`: the
catalogue entries above, the program's door and `zlc-mcp`, which AI clients start.
`crates/zlc-desktop`: routes these commands to the workbench on its event loop
(`main.rs`), drives the plugin host and forwards its facts (`workbench_host.rs`),
and adds the state sections to every `state` message.

Browser sharing is the application's (apps/desktop/README.md).
