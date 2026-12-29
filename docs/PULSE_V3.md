# Pulse in v3: placement, commands and SAFE

Line E of the v2 → v3 port (2026-10-20). v2 reference: `Zou_lab_control_v2`
master `33ce4ae0` (`packages/zlc_pulse`, `zlc_workbench/pulse_editor.py`,
`zlc_ui/pulse`). The RTL, the XDC, the board manifest and the deployed bitstream
are not touched: v3 drives the same frozen period-table board
(`LAYOUT_STRUCT_VERSION` 8, word-63 fingerprint).

## Decision: the pulse stack is native Rust, in the core process

| Layer (v2 module) | v3 owner | Why |
|---|---|---|
| model, loops, binding, scan, schedule (`model.py` … `schedule.py`) | `crates/zlc-pulse` | Every editor keystroke builds a candidate sequence and lets the model refuse it. In-process validation keeps that a function call, not an IPC round trip to a plugin. |
| compile, canonical digest, wire geometry/fingerprint/pack (`compile.py`, `canonical.py`, `wire.py`) | `crates/zlc-pulse` | They define what the FPGA plays. Small, deterministic, no vendor SDK; one implementation in the core instead of a Python one beside a Rust host. Verified bit-exact against v2 (below). |
| codec: `zlc.pulse`, `zlc.subpulse`, `zlc.pulse.config_values` (`codec.py`, `pulse_state.py`) | `crates/zlc-pulse` | Same grammar, same readable layout: a file saved by v3 reads in v2 and diffs cleanly. |
| board manifest → target, XDC/RTL cross-check (`manifest.py`) | `crates/zlc-pulse` | Reads the deployed board's `streamer_config.json`, `board.xdc` and RTL top, which ship in `crates/zlc-pulse/fpga` (copied from the v2 build tree that made the bitstream; `ZLC_PULSE_FPGA` points elsewhere). |
| transports: memory twin, UART CRC framing + COM link (`transport/memory.py`, `uart*.py`) | `crates/zlc-pulse` | UART is bytes and a CRC-16; the Windows COM port is opened with the same DTR/RTS-low rule through `windows-sys`. |
| device: open/load/fire/observer/bank refill/wait/SAFE (`device.py`) | `crates/zlc-pulse` | Safety-relevant: Stop and Stop all call `PulseStreamer::safe` directly, with no process hop before `CMD_SAFE`. |
| remote client and server (`remote.py`) | `crates/zlc-pulse` | Same length-prefixed JSON protocol and the same `__type__` trees, so a v3 client drives an existing v2 `pulse_server` (and a v2 client a v3 server) while the FPGA machine migrates. |
| JTAG-to-AXI transport (`transport/axi.py`) | `crates/zlc-pulse` (`axi.rs`) | One resident `vivado -mode tcl` per board, driven as v2 drives it: marker-wrapped Tcl blocks, INCR bursts (≤256 words, never across 4 KiB), the command acknowledgement polled inside its block, a Stop abandons a read without ending Vivado (the next block drains it). `zlc-pulse-server --backend jtag-axi` (and `auto` when no UART answers) serves it; the server tells clients each request's budget. Tested against `axi::FakeVivado` (a Tcl session in front of the memory twin), never against Vivado or a board. |
| Vivado build/capacity tooling (`fpga.py`) | stays in v2 | Build-time only. |
| editor presenter (`pulse_editor.py`, `pulse_state.py`) | `crates/zlc-pulse-editor` | Authoring state, edits and every projection (schedule, scan, config, subpulse, target pages; preview timeline) are pure functions of the state; the TS view only renders them. |
| editor view (`zlc_ui/pulse/*`) | `apps/desktop/ui/src/pulse/` (TS) | Draws the view model, sends intents. No pulse rules in TypeScript. |
| preview (`timeline_of` → `zlc_plot` pulse timeline) | `zlc-pulse-editor` → `zlc_plot::PlotSession::pulse_timeline` | The native PulseTimeline kind already reproduces v2's fronts; the editor only supplies `PulseTimelineData`. |

Python plugins (atom logic nodes, the simulation world) do not import a pulse
compiler to execute anything: they send a document plus API values / scan table
to the core through the bus commands below, and the core resolves, compiles,
loads and fires — one compiler on every execution path. The virtual sequencer is
the native memory twin plus a playback thread that publishes STATUS/CURSOR at the
real wall duration of each Pulse run and calls a world hook per run (the hook the
simulation plugin connects to through the plugin host).

Two v2 design points are changed on the way, each for a stated reason:

- `ConfigValueHolder` was a mixin shared by the device and the remote client, and
  its `_prepare_config_program` recompiled inside `fire` using `self.describe()`.
  In v3 Config resolution is one free function of (authored source, Config
  values, geometry, clock); both device kinds call it. No mixin state is copied.
- v2 Python `Fraction` arithmetic on `str(float)` is reproduced with exact
  decimal-rational arithmetic (`zlc_pulse::exact`): same decisions on the clock
  grid and the same correctly rounded floats. A value so large that its tick
  count does not fit 128 bits is refused when the period is built, where v2
  accepted it into the model and refused it at compile.

## Who owns the board

One board per application, held by the desktop's pulse host (`zlc_pulse::board::Board`:
the virtual board or a remote pulse server). It is attached one of two ways, as in v2:

- as an apparatus device: native device types `sequencer.virtual` (the memory twin,
  played into the simulated world) and `sequencer.hardware` (a pulse server at
  host:port), capability `sequencer.streamer`, physical output `sequence`.
  Apply opens them like any device; a node that declares
  `DeviceRequirement("sequencer.streamer", ...)` claims that instance for its run.
  The Pulse Editor then shows the connection locked (v2's embedded editor:
  "Experiment session").
- from the Pulse Editor's own connection control (Virtual (sim) / Remote server /
  Offline), when no sequencer device is open (v2's standalone PulseGUI).

The virtual board's world is line D's `simulation.board` device (simulation group):
every played run is handed to its `play_run(timeline, begins)` (`board::run_timeline`, the
grammar of D's `SimulationWorld.fire`; `begins`, when the board begins the run, in ticks of its
own clock), and a SAFE calls its `safe()`. Without one the virtual board still plays at wall time.
By the board's clock one run follows another without a gap, as on the FPGA; this computer may
come to play it later. The virtual site camera stamps its frames by the board's clock.

Run claims: a plugin run's board commands (`pulse_run`, `pulse_wait_done`,
`pulse_stop`, `pulse_estimate`, `pulse_describe`, `pulse_schedule`) are answered
where they arrive, by the pulse desk (`pulse_host::PulseDesk`), off the window's
turn: the plugin host's event reaches the desk before the window hears of it.
`pulse_run` and `pulse_stop` are refused unless the run claims
the open sequencer device instance, as the window last stated the workbench's runs
(`Workbench::active_runs`, by each node's plugin instance) -- exactly as a plugin
device call is refused for an unclaimed device; a run that asks before the window
has stated it (its start reply still on the way) is judged at the next statement.
A board attached only by the editor cannot be driven by a run. Each change of the
board, whoever makes it (a run, a client, the editor, a pulse by ending), reaches the
window as one coalesced notice; the window makes the Pulse
Editor's view only when something it shows changed, never for an answer. While a run claims the sequencer the editor's
On Pulse / Hold / Step / Stop and any other client's `pulse_run` /
`pulse_stop` are refused, "device is in use by <node>" (v2's device-use lease): the
operator stops the node, whose own Stop makes the board safe. A run's `pulse_stop`
answers with the SAFE's outcome, before the run goes on.

A run plays the pulse it began with: its first `pulse_run` of a document reads it,
Subpulse files resolved, and every later stage of the run (each segment a seamless
scan loads) plays that pulse and never reads the file again, so editing or saving the
file mid-run does not touch the run, and its record names the one pulse it played.
The change applies at the next Start; the sequencer's log says it once for the run:
"ZLC PULSE KEPT for <run>: <file> changed during this run; the run keeps playing the
pulse it began with, and the change applies at the next Start". A run that ends -- its
node returned, failed or was stopped, or its plugin process died -- with a FIRE of
its, answered or not, not known to be over has the board made SAFE (v2's per-node
`finally`).

The board plugged into this computer (`sequencer.local`) is served by a
`zlc-pulse-server` this application starts, and the board is that server's loopback
client. The server lets one client own the board at a time; a newcomer takes it over
once the old owner's outputs are SAFE (Remote on admits the bench's other computers).
The server says each change of owner on its stdout, beside its ready line:
`{"type":"pulse-owner","owner":"192.168.50.1:61656"}`, or `"owner":null` while nobody
owns it. The pulse host compares the owner with its own client's end of the command
lane (`Board::client_address`). While another client holds the board -- a bench peer,
or another program on this computer -- this application's client sends the server
nothing (a request would take the board over) and every board call, Stop and Stop
all's SAFE included, is refused with who holds it: "the pulse board is held by
192.168.50.1 (bench peer): its pulse server gave that client the board, so this
application sends it nothing -- withdraw Remote to take it back here"
(`Board::hold_elsewhere`). What this application played counts as stopped (the
takeover SAFEd it), a FIRE of its that had not ended will not report, and its schedule watchers are
told. The device log says `ZLC HELD BY 192.168.50.1 (bench peer): ...`, the Device
Manager's row and line say "held by 192.168.50.1 (bench peer)" (the device's
`held_by` fact), and a diagnostics archive carries `board-holder.txt` instead of
asking the board what it holds. When that client leaves, its server makes the board
SAFE and nobody holds it ("held by nobody"): this application does not take it back
unasked, since the operator's publication still stands. Remote off takes it back
(the client reconnects and claims the board; `ZLC HELD HERE`), as does opening the
device again. Any remote client whose connection ended says why on each later call
("remote PulseStreamer is not open: the connection to the pulse server ended; if
another editor has connected since, that one now holds the board").

## Commands (bus catalogue, `crates/zlc-bus`)

Editor commands edit the open document; device commands act on the board. UI and
MCP send the same names with the same schemas. `read` commands are offered to a
read-only MCP client too; every other one is `control`. What a command sets going
on a lane (a connection, a play, a Stop, a Sync, the scan program) the window
shows as it goes, its command answered at once; a client's is answered by how it
came out (`Editor::take_settled`): `pulse_fire` `{command_id, until_stop}`,
`pulse_hold` / `pulse_step` `{held_point, points}`, `pulse_stop` `{stopped}`,
`pulse_connect` / `pulse_sync` `{report}`, `pulse_scan` `run` `{points}`, or why not.
Every answer carries what the editor warned of in carrying its command out, and
nothing of another's (`last_warning`; in a refusal, before its reason): that the
board a `pulse_connect` let go may still play, that an edit unbound a field. The
window tells the operator in a dialog what came of the operator's own commands, and,
whoever asked, of the board itself: that a pulse failed, that a board let go may
still play, a play or a Stop that came to nothing while the board plays, or may; the
rest of a client's is in the summary line. What is said stands until the window's
page has it, and what is said meanwhile is said with it, each thing once.

| Command | Access | Meaning |
|---|---|---|
| `pulse_state` | read | What the board does, as `get_state`'s `pulse` says it (`running`, `synchronized`: it holds the draft as it stands, `held_point`, `claimed_by`, the board snapshot, the scan table's and Config's standing, `last_warning`: all that was warned of since the last command), and all that a client's commands write, in the words they take: `authored` (the open pulse: order, periods with their high outputs and DAC steps, brackets, delays, bindings, Subpulse blocks, visible ports; its outputs), `scan.source`, `config.rows`, `subpulse`. A look: it changes nothing, the last warning included. |
| `pulse_open`, `pulse_save`, `pulse_new`, `pulse_clear` | control | File and document lifecycle (explicit paths for remote clients). The file a command reads (open, a value file, a Subpulse file, a scan table or program) is read off the window's turn, and the command then carried out. The file it writes is written there too: nothing counts as saved before it is, the command answers then (`{path}`), one that cannot be written has changed nothing, and what is given meanwhile waits for it, in order (a Stop does not). A Subpulse source is read again only when its file changes (the status poll looks, off the window's turn). |
| `pulse_edit` | control | One edit: `period_name`, `duration`, `digital`, `analog`, `delay`, `binding`, `config_binding`, `bracket`, `bracket_add`, `bracket_name` (how its count reads, `name.repeats`; an edit that makes two fields read alike is refused), `bracket_remove`, `period_add`, `spacer_add`, `period_remove`, `remove_items`, `reorder`, `run_repeats`, `scan_repeats`, `visible_ports`, `fill_port`, `clear_port`, `document_name`, `port_label`. Same arguments as v2's `control_action`. One that names a period, bracket, block or output the pulse has not is refused. A client's edit, as every editor command without an answer of its own, answers what it changed of `pulse_state` (`project::news`: the fields that are other, the rows that are new or other, `<list>_gone` with the ids of those removed; null when nothing changed). |
| `pulse_scan` | control | Scan page, by `op`: `template`, `edit_source`, `load_program`, `run` (the Python program in a child process, 2 GB / 120 s cap, returning the table), `load_array` (.npy/.csv/.txt), `save_array`, `clear`, `repeats`. |
| `pulse_config` | control | Value Config page, by `op`: `edit`, `new`, `load`, `refresh`, `unload`, `save`, `mode`, `binding`. |
| `pulse_subpulse` | control | Subpulse page, by `op`: `select`, `source`, `open_source`, `new`, `open`, `save`, `save_as` (an independent file or a block of the Pulse, to its own file), `insert`, `insert_file`, `group`, `ungroup`, `remove`, `rename`, `edit` (a `pulse_edit` on the selected Subpulse). |
| `pulse_target` | control | Target page: apply port records. |
| `pulse_preview` | control | Preview page: `include_off`, `selectors`, `size`; `save` writes the drawn figure (PNG). The drawing is the native `pulse_timeline` panel `pulse-preview`, which a client is given by `get_panel_image`, drawn when it asks whichever page is shown. |
| `pulse_page` | control | The page shown (Edit, Preview, Scan, Value Config, Subpulse Config, Target); Preview redraws on show. |
| `pulse_sync` | control | Bring the board's pulse into the editor; a board playing this draft, or one row of its scan (Hold, Step), keeps the draft and its table; unsaved changes are replaced only with `discard_changes` (the window asks, v2 confirm_pulse_discard). |
| `pulse_validate` | read | Compile with the loaded Config, without touching the board. |
| `pulse_connect` | control | Attach the editor to `virtual`, `remote` (`endpoint` host:port) or `offline`. Refused while an apparatus sequencer device holds the board. Opening a board drives it SAFE first. |
| `pulse_fire` | control | On Pulse: load what the editor shows and fire it. Multi-point tables normalize infinite Run repeats to 1 (also when generated/loaded), reflected in the editable draft; infinite Scan repeats cycles the whole table. Finite Run repeats are retained. Without a multi-point table, infinite Run repeats retains ordinary continuous playback. |
| `pulse_hold`, `pulse_step` | control | Play one scan point as an ordinary pulse. |
| `pulse_describe` | read | `{document}` → `{path, name, api_fields, scan_fields, unscannable, periods}` (what a node's pulse resource resolves to). `api_fields` in played order: `{field_id, label, kind, unit, value}`; `scan_fields` the template's scan slots in slot order: `{field_id, label, kind, unit, value}` (a DAC's unit is the signed code; `value` what the slot holds in the pulse, where a plan's first sweep is centred); both with the column facts `is_dac, limit_lo, limit_hi` (v2 `api_parameter_columns_for` / `scan_columns_for`; v2's seeded `lo, hi` are not stated) and `grid` `{step, ties}`, in the column's unit: the values a scan plan's points are put on (`scan.compile` with the ports' domains, through the quantizer the binding layer aligns a duration, a delay or a DAC code with; a count it takes only whole) -- a duration's or a delay's clock tick, halfway away from zero; a DAC code's or a count's whole numbers, halfway to even -- which the board's wire conversion leaves as they are; `unscannable` maps an API count of an empty bracket to the sentence why; `periods` `{period_id, name, label}`. |
| `pulse_run` | control | `{document, api_values:{field_id:[number, unit]}, run_repeats, scan_repeats, scan?:{fields, rows}}`: a time converted exactly into its field's unit (any other field takes its own unit only); with `scan` exactly those fields are the board's scan slots (rows in the fields' units and order, quantized to what plays; two rows that play the same, a field the pulse lacks or more fields than the board's slots are refused), without it no slot streams; ABI check, compile, load, fire (a run's `stage: load` loads only and `stage: fire` fires what that load left on the board, v2's load-then-arm-then-fire) → `{command_id, api_values, timing, scan?:{fields, rows as played}}`, to a run also `applied` (v2 sequencer archive snapshot, for its record). `timing` is the program the FIRE plays (Config filled), one run of the table's first row, every loop body replayed at most twice: `{clock_hz, digest, duration_ticks, earliest_lane_delay_ticks, periods:[{period_id, name, label, starts, duration_ticks}], rising_edges:{lane: ticks}}` (non-clock lanes; v2 `frame_visits` / `trigger_edge_ticks`, `bracket_bodies=2`). |
| `pulse_wait_done` | read | `{command_id, timeout_seconds?}` → `{command_id, elapsed_seconds, cursor}` once that FIRE has played, `{timed_out: true}` while it plays, or an error with why it did not play to its end; waits off the command lane. A run watches it (`ctx.watch`, `PulseBoard.watch_done`): answered at once and told once, as `run.watched`, when it is over -- nothing polls -- with `{done, status: done\|error\|underflow\|unread, cursor, elapsed_seconds, command_id, fault}`, `{done: false}` while it plays. See "What became of a FIRE". |
| `pulse_schedule` | read | `{lane}` (a raw lane or its port key) → `{revision, state: none\|loaded\|playing\|stopped\|done, command_id, run_repeats, scan_repeats, sent_us, answered_us, lane, points: [{rising: [s], duration: s}]}`: when that lane rises in every shot the board holds or plays. A run watches it (`ctx.watch`): told each change as the board makes it, never asking again. |
| `pulse_estimate` | read | `{document, api_points?:[{field_id:[number, unit]}] (≤ 256), scan?:{fields, columns}}` → `{clock_hz, table_ticks, delay_ticks, points:[{api_values, board_rows, first_row_ticks, table_ticks, delay_ticks}]}`: v2 `estimate_scan_time`'s compile loop, on the attached board's geometry with the Config it holds; the node multiplies by its host points, shots per point and sweeps. |
| `pulse_stop` | control | SAFE now, never queued behind a pending LOAD/FIRE; what was asked for before it plays no more (see "SAFE"); refused while a run holds the board. |

## What became of a FIRE

One place looks at the board: the device (`PulseStreamer`), from when a FIRE is sent
until the board itself says that it plays no more. A line that fails ends no look, nor
does a SAFE that does not reach the board: that it cannot be read is told once, and it
is read again. How a FIRE ended is told only of one that was seen to play. Every other
layer passes on what the device says, and none takes what it could not learn for an end.

The board itself follows every FIRE it sends to its end, and keeps what became of
the last one (`Board::last_fire`: playing, its report, or made safe). A FIRE is one
from when it is sent: it has a number of its own then (`Fired::number`), and its
command id once the board has answered; one that could not be sent is none, and
leaves the last. The device gives a report once; `Board::follow`, on a thread that is
there before the FIRE is sent, is the only one that asks for it, and where a report is
lost on its way from a pulse server it is made from what the board says of the FIRE's
end. It asks until that end is known, each second again where nobody could be asked: a
Stop, a wait or a connection that failed says nothing of what the board does. A pulse
server of an earlier release will not say what became of a FIRE it has not answered, or
of one whose ownership has ended: it is asked no more then, nor is it believed that such
a FIRE does not play, and that stands until the board is made safe.

A FIRE plays from when it is sent until it is known to be over, and only the board
says that, everywhere the same (`Board::playing`): `get_state`'s `pulse.running`, the
schedule's `state`, the editor's lamp, the refusal of the next LOAD or FIRE with a
sentence naming it. So one that was not answered plays too, until the board has gone
safe; and one whose connection to its pulse server ends, or whose board another client
takes, was stopped once that server says that its SAFE has succeeded, not before. It
says so to whoever still waits with the ended ownership's token: `pending` until then,
or until the FIRE has ended by itself where that SAFE fails, then an
`InterruptedError`. (`wait_done` with a null `command_id` is for the FIRE sent last,
whose answer may never have come. A report that comes with `pending` says that the
board cannot be read now.)
A FIRE is over when it has ended, whether or not anybody asked. Each change is told
(`Board::on_change`), and whoever asks (`pulse_wait_done`, a run's watch of it) is
told the same, as often as it asks. The editor hears so how its own pulse ended, one
without end too, and says a failure.

What a pulse that failed puts out stands: an engine that underruns stalls at the row it
is at, its outputs held. So the board itself makes it safe, whoever fired it
(`Board::failed`), and the FIRE is over then, by its own report. Where the board does not
go safe it may still play, which is said with what failed, and it is tried again each
second until it does.

Refused, never waited on: a FIRE that was made safe (Stop, stop_all, a SAFE
elsewhere on a remote board), one that is not the board's last, one this board
never sent. A waiter blocked on a FIRE that Stop ends is answered at once. A FIRE
whose board could not be read to its end, or did not go safe when it was stopped, has
the report `status: unread`, with why in `fault`: nothing was said of a failure, and
it may still play. Nothing new is sent to that board until it is known to have ended,
made safe by a Stop, by its server or by connecting again; it no longer keeps the
editor's hold on the sequencer, so that it can be reconnected. A LOAD or a FIRE that fails leaves the board safe (`Board::cleared`),
and says so where it did not. So does a board that is let go (`Board::close`), also when its
connection had gone before and nobody could tell it to stop. The editor says it when it
connects elsewhere, and a device when it is closed: in its row, or in its log where the
connection had gone and nothing is held any more.

## SAFE

- The operator plays a pulse with no arming step, as in v2 (On Pulse, pulse play);
  an AI client does so too, unless AI clients may only read. A run's
  `pulse_run` and `pulse_stop` need the sequencer claimed by
  that run; the operator's need it free of other runs.
- On connect the host registers the board's SAFE as Stop all's safe action for
  output `pulse-streamer`; disconnect unregisters it. `pulse_stop` and `stop_all`
  run `PulseStreamer::safe` (stop observer, `CMD_SAFE`, verified readback; the board is
  looked at again where that fails) before the result is reported; no run in the way refuses `stop_all`, which stops the runs too.
- A Stop (`Board::stop`: the editor's, `pulse_stop`, `stop_all`) ends all that was asked
  for before it, whoever asked and however far it had come. A play takes the board's leave
  when it is asked for (`Board::leave`) and shows it at its LOAD and at its FIRE; a Stop takes
  back all that was given, from when it is pressed. So nothing waits for a play to have come
  through: what had not begun is refused ("a Stop came after this was asked for and ended
  it"), and what is asked for after the Stop begins once that has made the board safe. A SAFE
  that is no Stop (before a LOAD, after a failure, at a run's end) takes nobody's leave.
- A board that is let go (the device closed, the editor connected elsewhere, the program
  ended) gives no leave any more (`Board::let_go`): what still waited for it is refused, and
  closing the device sends its SAFE at once, whatever the board's lane is at.
- A run that was told to stop plays no more: its `pulse_run` is refused, and it ends as stopped.
- Editing, validating, saving and previewing are never blocked: they cannot move
  atoms. The board digest comparison ("is the board playing what I see?") is a
  read.

## Verification

- Golden (`research/pulse-golden/`): v2 run on its own example pulses and on the
  sim/diff variants (`fpga/pulse_streamer/sim/diff/make_diff_pulses.py`, packed by
  `pack_diff.py`'s rules), writing compiled programs, digests, packed images, scan
  wire rows, schedule windows, analog levels, timeline data and codec round trips.
  The Rust tests compare every field and word. xsim/Vivado are not run: the
  2026-09-23 differential simulation already proved those images play identically
  on the RTL, so an identical image is an identical pin trace.
- Device and transport against the memory twin (the same twin v2 tests with);
  remote client/server cross-checked against a v2 `pulse_server --backend memory`.
- Run surface (`research/pulse-golden/make_run_golden.py`): v2's functions on the
  same 595 pulses and line D's four documents — the description's scan facts, a
  FIRE's API values, scan table as played (also with its fields reversed) and
  receipt timing, and the estimate's ticks — compared by
  `zlc-pulse/tests/run_golden.rs`; equal to D's `out_pulse_timing.json`. The
  report semantics are `zlc-pulse/tests/board.rs`.
- Editor layer (`research/pulse-golden/make_editor_golden.py`): v2's presenter on the
  same 595 pulses — item order, schedule projections (plain, on a board, with Config,
  visible ports, scan points), target records, preview data and a seeded 14-step
  edit script — compared field by field by `zlc-pulse-editor/tests/golden.rs`.
- The window: an off-screen walk (open, every page, preview front, virtual connect,
  On Pulse, Stop, `pulse_describe`) with
  screenshots beside v2's.
- No real hardware is touched by any of this.


### Staged LOAD / FIRE receipts

The existing per-run board owner retains the accepted LOAD receipt, including named
quantized scan rows and API inputs. Before FIRE it checks both the program digest and
wire table against the board. The reply combines that LOAD's `scan` / `api_values`
with the current FIRE's command ID, applied snapshot and timing; it does not reread
or recompile the pulse file. A successful new LOAD replaces this record, and a combined
run supersedes it. Table columns retain their declared names and order.

Seamless Scan resolves returned columns by field identity and reports a descriptive
protocol error if its required table is absent or malformed, then follows normal Stop
cleanup. The regression uses real PulseHost/virtual-board LOAD and FIRE responses,
including reversed column order and quantization, as input to Python Scan execution.
