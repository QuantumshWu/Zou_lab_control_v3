# AI clients: v2 tools and their v3 equivalents

v2 reference: `packages/zlc_workbench/src/zlc_workbench/apps/mcp.py` (the endpoint and the stdio proxy) and
`guides/mcp.md` (the `lab_guide` topics). v3: every tool is a catalogue command (`crates/zlc-bus/src/catalog.rs`)
with a JSON Schema, a read/control class (a client that may only look has the read class) and a one-line purpose.
The windows and AI clients send the same commands; how a client's reach the program is in
[the desktop's README](../apps/desktop/README.md#ai-clients). `zlc-mcp` answers four of them itself: `guide` and
`list_experiments`, and `wait_for` and `batch` by calls of the program. `list_files`, `read_file` and `plot_catalog` are
answered off the window's turn; what `read_signal` reads is held on it, and told off it.

Status: **present** (v3 had it when the two were compared), **added** (for this), **different** (deliberately not as in
v2, with the reason).

## Tools

| v2 tool | What it let an AI do (result, limits) | v3 | Status |
|---|---|---|---|
| `lab_health` | Protocol health even when the GUI owner hangs: service running/closing, pid, workspace, seconds since the owner last answered, queued owner requests, control_enabled. | `list_experiments`: each program's door says it without the window's turn: number (pid), kind, workspace, what clients may do, calls in flight, seconds since it last answered one, `closing`. | added |
| `lab_state(after_sequence, node_id, panel_id, details)` | Compact overview: workspace, devices, session, logic rows (status, generation, ready, error, issues, request, artifacts, published signals), panels, signals, console reports since `after_sequence`. | `get_state {sections?, node?, device?, panel?}`: with nothing named a line for each device, node and panel; a section named, all its rows say; a row named, that row whole, with what each setting may be (its `form`). Signals: `list_signals {signal?}`, in the same way; runs: `list_runs`. | present (`node`, `device` added) |
| ↳ `reports` since `after_sequence` | Console messages (saved, refused, warnings) as a log. | Every command is answered with its own result or error; lasting facts stay on their rows (`logic[].run.error`, `devices[].error`, `panels[].error`, `workspace.notes`). | different: no second log beside the replies |
| `lab_catalog()` / `(api_name)` | Installed node types before Init (purpose, inputs, outputs, fields, form, artifact inputs, devices, resources); plot kinds, facet cell kinds, axis roles, reductions, fit models (formulas with `details`). | `list_plugins {type_id?}` (device and node types; the one named, whole); `plot_catalog {details?}` (plot kinds, cell kinds, roles, reductions, fit models with formulas and parameters). | present + `plot_catalog` added |
| `lab_catalog(node_id / panel_id)` | Bound choices, units, source options, editor parameters of one node or panel. | The `form` of `get_state {node}` (controls with choices and problems, `source_choices`, `device_choices`, `editor_facts`), `get_state {device}` and `get_state {panel}` (controls with choices, sizes, fit models). | present |
| `lab_guide(topic)` | Workflows by topic (overview, setup, acquisition, pulse, slm, calibration, processing, scan, plot, fit, files, recipes, lifetime, errors); `node:<api_name>`. | `guide {topic?}`: the same topics written for v3 (`crates/zlc-bus/src/guide.md`), and what a tool takes, by its name; a type's descriptor is `list_plugins {type_id}`. | added |
| server instructions | What ZLC is, where to start, acceptance ≠ completion, never replay an uncertain write, ids vs names, use native fits. | The protocol's `instructions`, rewritten for v3 (short; points at `guide`). Some clients pass them on to their model and some do not, so nothing is said there alone. | present, rewritten |
| `lab_screenshot(window, device_id)` | PNG of the Console/Devices/Device Control window with its open dialog; read class, no file. | `get_window_image {window?}` (read, no file); `save_image {window?, path?}` (control: also writes the PNG); `get_panel_image {panel}`. Dialogs are part of the page. | `get_window_image` added |
| `lab_wait(node_id, generation, until, timeout ≤1800 s)` | Observe one exact run until ready/terminal; returns early (`reached=false`) when the run asks the operator. | `wait {node, until, run?, timeout_seconds ≤1800}`: `until` is completed (default), ready or request; `run` names one run, whichever the node has had since; a run that ended otherwise, or asks something, returns early with `reached: false`. | present (`run`, early return, 1800 s added) |
| `lab_signal(signal, generation, offset, limit ≤4096, dataset)` | Paged numeric values + validity + sigma of a published signal, with every axis's sample codes, coordinates and labels per value; latest chunk or the finite dataset / retained window. | `read_signal {signal, generation?, offset?, limit? ≤2000, dataset?, path?}`: a page is a table, its rows along the innermost axis: each row's coordinates on the other axes once, the columns' once, values and sigma, null for a number that cannot be used (not taken yet, not valid, not finite). For a program, `path` writes all of it to a new file: a NumPy archive as a saved Figure's, validity and all. | different: v2 said every value's index, code, coordinate and label on every axis, 60 characters a number; the file is v3's own |
| `lab_results(panel_id, offset, limit)` | Native fit rows: coordinates, units, sigma, fixed/valid, status, source refs, published signal names. | `get_fit {panel, offset?, limit?}` answers the table (status, parameter names/units, fixed ones, sample axes, revisions, and per cell the numbers, null where there is none, and why a fit failed); a parameter's signal is `@logic/<panel>/<name>`, and its switch in the board row's `form.outputs` (`get_state {panel}`). | present |
| `lab_estimate(node_id)` | The node's run projection (Scan: sweeps, shots, Pulse time). | `estimate_node {node}`. | present |
| `lab_recipes(name)` | Recipes and one recipe's parameters/defaults. | `list_recipes {name?}`. | present |
| `lab_files(directory, offset, limit ≤200)` | Workspace listing, workspace-relative paths; never outside the workspace or its `.mcp`. | `list_files {directory?, offset?, limit?}`: same, confined to the workspace. | added |
| `lab_artifact(path, offset, limit ≤64000, section)` | Read a workspace file: text/json/md/log paged by bytes; PNG/JPEG as an image; a zlc.figure NPZ as a summary (datasets, sections, members), paged, one `section`. | `read_file {path, offset?, limit? ≤32000, section?}`: the same, through the native archive reader; other NPZ files list their members. | added |
| `lab_device_state(device_id)` | A Device Control's cached reading, permission, pending. | `get_state {sections: ["devices"]}`: `devices[].fields` (what each read last, whether it can be tuned, why not), `.state`, `.error`. | present |
| `lab_pulse_state(device_id)` | The Pulse Control's cached board state, pending, warning. | `pulse_state`. | present |
| `lab_editor_catalog(device_id)` (Pulse) | The Pulse editor's actions, ids, units, choices. | The `pulse_*` commands' schemas (`guide {topic: "pulse_edit"}`) + `pulse_state` (periods, ports, bindings, scan, Config, board). | present |
| `lab_editor_state(device_id, details)` (Pulse) | Draft, pending/error, accepted-device facts; document/Config with details. | `pulse_state`. | present |
| `lab_editor_action(device_id, action, arguments, expected_revision)` (Pulse) | Any Pulse editor action through its own worker. | `pulse_edit`, `pulse_scan`, `pulse_config`, `pulse_subpulse`, `pulse_target`, `pulse_preview`, `pulse_page`, `pulse_new`, `pulse_clear`, `pulse_open`, `pulse_save`, `pulse_connect`, `pulse_validate`, `pulse_fire`, `pulse_hold`, `pulse_step`, `pulse_sync`, `pulse_stop`. | present |
| `lab_editor_*` (SLM Control) | Target preset/spots, pupil, operator, solve, Send, adopt, Target/Science Context load/save. | The SLM's own commands (`editor_open`, `editor_state`, `editor_preset`, `editor_send`, ...): `device_query {device}` lists them with their arguments, `device_command` runs one. | added |
| `lab_wait_for(tool, arguments, path, equals, timeout ≤1800)` | Wait until a JSON field of a read tool's reply equals a value. | `wait_for {tool, arguments?, path, equals, timeout_seconds?}`: the same over any read command that answers at once (not one that waits itself, by the command table: `CommandSpec::waits`). | added |
| `lab_review_points(node_id, generation, request_id, excluded_ids)` | Read the site review's points and checks; confirm with the excluded ids. | The request in `logic[].run.request` (payload points `[id, label, x, y]`); `answer_request {node, request, response: {excluded_point_ids}}`. | present |
| `lab_save(panel_id, path, refresh, layout_path)` | Save a panel's Figure (image + NPZ), optionally freezing current data first and saving the Layout. | `save {panel, path, overwrite?}` writes the panel as shown (an `edit-<panel>` saves its held snapshot; `refresh_panel_edit` refreshes it); the reply lists the written files; a file already there is refused, named, unless `overwrite`; `save_layout {path}` for the Layout. | present (reply paths added) |
| `lab_devices(load / save, path)` | Load or save the apparatus draft. | `load_apparatus` / `save_apparatus`. | present |
| `lab_initialize()` | Init the authored apparatus. | `apply_devices`. | present |
| `lab_close(scope=session)` | Shut down devices. | `shut_down_devices`. | present |
| `lab_close(scope=experiment, decision)` | Close the application; unsaved drafts first answer `needs_confirmation` with discard/cancel. | `close_experiment {discard_changes?}`: refused while the Pulse Editor holds unsaved changes unless `discard_changes`. | added |
| `lab_close(scope=editor, device_id)` | Close one Control window. | — | different: `close_window {window}`, which closes any window as its × does. The Pulse Editor is a view of shared state and hides; an SLM's or addressing card's editor ends with its draft |
| `lab_run_recipe(name, parameters, start)` | Apply a recipe's layout, start its followers and entry node. | `run_recipe`. | present |
| `lab_action(logic.add / update / rename / validate / start / stop / revert / remove)` | Logic rows. | `add_node` / `edit_node` / `rename_node` / `check_node` / `start_node` / `stop_node` / `revert_node` / `remove_node`. | present |
| `lab_action(panel.add / update / remove / edit / refresh / save)` | Panels. | `add_panel` / `configure` (+ `rename_panel`, `set_panel_interval`, `set_panel_overlay`, `publish_panel_outputs`) / `close_panel` / `edit_panel` / `refresh_panel_edit` / `save`. | present |
| `lab_action(layout.save / load)` | Layouts. | `save_layout` / `load_layout` (+ `read_layout`, `clear_board`). | present |
| `lab_action(view.monitor / view.logic)` | Show the Console's Monitor or Logic page. | `show_window {window: "task-console", page: "monitor" \| "logic"}`. | added (`page`) |
| `lab_device_action(open / refresh / unit / apply)` | Device Control. | `read_device {device, units?}` / `tune_device` / `accept_device_risk`. | present |
| `lab_pulse(open / inspect / fire / stop, device_id, path)` | The bound Pulse Editor. | `pulse_open` / `pulse_state` / `pulse_fire` / `pulse_stop`. | present |
| `lab_batch(calls ≤16, 30 s)` | Already-decided calls in order with `expect`; `{"$result": [i, ...path]}` reads an earlier reply; stops at the first error/refusal/unmet wait; no rollback or replay. | `batch {calls}`: the same rules over the catalogue (control class). | added |
| `lab_handles`, `lab_api`, `lab_call`, `lab_intent` (developer profile) | Reflection over the live Python owners' public methods and Qt signals. | — | different: v3 has no second path (WORKBENCH_COMMANDS §8.2); every owner action is a schema'd command, device methods a plugin declares are run by `device_command` |
| proxy `lab_connections` | List this workspace's running experiments and which are live, without tokens. | `list_experiments`: every program of this ZLC running on this computer. | added |
| proxy `lab_connect(connection)` | Attach the AI connection to one running experiment; tool list changes. | — | different: nothing is attached to. Every call names the program it is for, `experiment`; the tools are the same whichever runs. |
| `--client-config codex/claude` | Print the client registration. | `zlc-mcp --client-config claude/codex`. | added |
| `--tools operator/developer` | Two tool profiles. | One profile. | different: no reflection tools to hide |

## Endpoint rules

| v2 | v3 | Status |
|---|---|---|
| Loopback only, bearer token, any `Origin` refused. | A named pipe for this Windows user on this computer: no port, no token, and no browser reaches it. | different |
| `allow_control` (default on): off offers only read tools. | The operator's switch at the running window (Devices, AI clients; `--mcp-read-only` starts it off): the tools that change something are listed and refused, saying why; `list_experiments` says what clients may do. | different: the list of tools is the same whichever program runs |
| Remote file access confined to the workspace, `.mcp` excluded. | `list_files`/`read_file` confined to the workspace; relative paths of every remote command resolve against the workspace root; absolute command paths are accepted as the window's file dialogs accept them. | different for command paths (typed readers only; nothing returns arbitrary file content) |
| GUI owner 5 s answer limit. | A call is answered by how it came out ([workbench commands](WORKBENCH_COMMANDS.md) §1); a Start, a board or devices still going on after 30 s are answered so, with `timed_out: true`. `list_experiments` answers meanwhile. | different: v3's turn does not block on device work |

Replies made usable on the way (found by the end-to-end check): `get_fit` answers with the fit table itself
(it was a panel summary with the table under `result`); panel commands answer with the row of the panel they
changed or made (v2 `panel.add` returned its id); `save` lists the files it wrote; a `wait` begun while the
node's next run has not started (draft check, queued restart, a following processor) does not answer with the
ended run the row still shows.
