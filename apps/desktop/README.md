# Zou lab control v3 desktop

The experiment desktop: v2's windows (Devices@, TaskConsole@, FigureViewer@,
PulseGUI@Zou lab and the device, review and SLM Editor windows) on the native
Rust core. Devices and logic nodes run as Python plugin processes; plots are drawn
natively. There is no Qt.

## Start

Double-click `experiment.exe` at the checkout's root, as v2's experiment.bat:
Devices@Zou lab opens, and Init opens the Task Console; it runs the committed
release in `bin\engine`. On a development machine `tools\desktop.ps1 [-Open
figure.npz] [-Build]` (or `bin\scripts\experiment.bat`) does the same with a build
in `target\` current for the Rust sources. TypeScript compiles separately; UI-only
edits do not rebuild the engine. See [bin/README.md](../../bin/README.md).

It needs the checkout's science environment in `.tools` (`installation.exe`,
[science/README.md](../../science/README.md)); a development machine also keeps
its toolchain there (`installation.exe`'s Advanced card). No system PATH or
Python installation is modified. `installation.exe` is this executable's
installer mode (`zlc-desktop --installer`, src/installer.rs): its checks and
steps are the checkout's `tools\*.ps1`.

Without `-Open`, use the native Open dialog or Start camera. The camera defaults
to the real SimulationWorld MOT source: 1200×1920 uint8, 100 ms exposure. Start
camera is shorthand for the workbench (docs/WORKBENCH_COMMANDS.md): it puts
the `camera.virtual_mot` device `mot_camera` in the apparatus, applies it, and
starts a `camera_measurement` node, both plugins in their host processes; the
workspace (`--workspace` or `ZLC_WORKSPACE`, else the checkout's untracked
`workspace` folder, as v2) holds apparatus, layouts and runs. Stop
retains its last accepted data for ROI, fit and saving. Save selects a PNG image
filename; the same writer creates the paired Figure NPZ. PDF/SVG export is refused
until the native vector backends land.
Add panel selects a declared live signal and plot kind. Its Source/Window fields
belong to the native binding: Window=1 retains no past data, larger values acquire
the actual Runtime lease, and closing/rebinding releases it. The same Window
drives scientific vocabularies that consume a window; there is no second editable
display Window. Figure files retain their own ordinary scientific controls.
`-DebugPort 9234` explicitly enables
local CDP diagnostics for development; normal launch has no debugging port.
The executable reads its page, `science\src`, fonts (`crates/zlc-plot/fonts`,
licences in its NOTICE) and the FPGA tree from the checkout it sits in. Every
engine serves `apps/desktop/ui`, including its committed `dist` files, so UI
updates arrive with git and do not require a new exe.

## Ownership and execution

- Rust serializes bounded user commands and owns accepted panel/front identities.
  Only consecutive unsent pointer moves may coalesce; press/release, authoring,
  file operations and their errors keep their ordering.
- One scientific worker runs the native Figure document (`zlc-plot`):
  configuration, projection, fit, session, gestures and rendering. Its panels
  prepare and present concurrently on the process's one bounded worker pool,
  which projection, fit and raster bands share; a live fit is published to the
  Runtime before its follower panel starts. There is no interpreter on this path.
- The document reads Runtime blocks in place: a read is a view of the Runtime's
  immutable planes, nothing is converted or copied per shot.
- A native acquisition worker drains the camera's existing bounded FIFO into the
  single Runtime; the camera plugin lends each frame as a shared-memory block,
  which becomes the Runtime payload without a copy. A dirty bit coalesces only display notifications, never camera
  records. The existing scientific-command dispatcher accepts the newest owned
  publication when idle; user commands retain their order. Stop is an immediate
  native cancellation request, followed by producer join, accepted-tail drain,
  count verification, device close and Runtime seal. Restart has a fresh generation.
- A completed CPU front is one immutable buffer, shared by the accepted state
  and MCP, and copied once into a free persistent WebView shared slot. Three
  slots are reused, and resizing/document replacement waits for old mapping
  release before allocating the new set.
- Pixels and their control/axis descriptions are promoted together in the UI.
  Pointer messages carry the actual displayed immutable transform; scientific
  coordinate conversion remains in the existing Session gesture owner.
- The page only calls `putImageData` for finished pixels. It never recomputes data,
  SEM, fit, scales, selectors or a second chart.
- Native panel bindings replace the single fixed camera-panel path. Input reads
  are acquired together and shared by signal/window; one failed panel retains
  its last picture and controls without canceling successful siblings. The two
  title lines describe the accepted read's exact three-domain schema.

Errors preserve the previous accepted picture and editable controls. A transport
failure stops native writes rather than reusing a slot whose consumption is
uncertain. Closing is idempotent.


## AI clients

The windows and AI clients share one command catalogue (`crates/zlc-bus`): the
same names, the same checked parameters and the same queue. Whatever an AI does
appears in the windows as an ordinary state update; whatever the operator does
appears in the AI's `get_state`.

A client starts `bin\ai\zlc-mcp.exe` and speaks the Model Context Protocol with it on
its standard input and output; `zlc-mcp --client-config claude` (or `codex`) prints how it
is told to. That is done once: zlc-mcp needs no experiment running, offers the same tools
whichever runs, and keeps nothing from one call to the next.

LabTwin's robots have the MCP servers of a computer from a list of LabTwin's own,
`%LOCALAPPDATA%\LabTwin\mcp.json` (`mcpServers`, as other clients have them). Where there is a LabTwin, the
Device Manager's AI clients card says which ZLC is in it: **Register** puts this checkout's zlc-mcp there, in the
place of any other, and **Remove** takes it out. Nothing else in the list changes, and one that cannot be
understood is left as it is, the card saying why (`crates/zlc-desktop/src/labtwin.rs`).

A call reaches the program through its door (`crates/zlc-bus/src/door.rs`), the named pipe
`\\.\pipe\zou-lab-control.<folder>.<kind>.<process number>`. It is there while the program is, for this
Windows user on this computer alone; there is no port, no token and no file about what runs.
`<folder>` stands for the runtime folder, the checkout's `.local` or the one `ZLC_V3_LOCAL` names. A zlc-mcp comes to
the programs that have the same one: another checkout's, or an instrument that a test has started with a folder of its
own, is never taken for the one on the bench. So whoever starts an instrument with `ZLC_V3_LOCAL` starts the zlc-mcp of
its clients with the same (`--client-config` prints it along, asked with it). With none running, a client is told which
folder was looked for.
`list_experiments` names what runs: `experiment` (the number), `kind`, `workspace`, what
clients may do, and whether it answers its callers. Every other call but `guide` says which
program it is for, `experiment`; one that says none, or one no longer running, is refused with
what runs now. So a call never reaches a program its caller did not mean: another workspace's,
or one started since. A program that ends over a call is told to the client as that: what became
of the call is not known, and the state is to be read before it is made again.

A client keeps the zlc-mcp, and with it the tools and the guide, it began with. One that was open over an
update of ZLC is told so by the new program, in `list_experiments` and when it is refused a tool or an
argument the program does not know: it is to be restarted. The update itself does not wait for it.

Every catalogue command is a tool. What a client needs to know is said in the replies, as
text, a picture beside it (`get_panel_image`: exactly the shown pixels), for that is what every
client hands on to its model: `guide` for how things are done and what a tool takes,
`get_state` for what is, and what is refused says why. For a client's program, `read_signal {signal, path}` writes a signal's
data whole to a file, a NumPy archive like a saved Figure's; nothing of it goes into the
conversation.

An AI client may drive the instrument as the operator does, with no arming step. The operator can end
that at any time: with **May operate** off (the Device Manager's AI clients card) the program carries out
only the tools that read (`readOnlyHint`) and refuses the rest, saying so; what runs goes on. The card also
says which client last changed something, and what. The switch is on when the program starts, off with
`--mcp-read-only`. `stop_all` stops every run and drives every registered output (the pulse board, device
outputs) safe; a client that may operate is never refused it.

## Without windows

`bin\engine\zlc-desktop.exe --headless [--workspace <folder>]` runs the same instrument with nothing on the
screen, for AI clients and programs alone: a robot's bench, a test. Its commands, states and pictures are the ones
the windows have; no page is loaded, so pictures are drawn at a device ratio of 1, and `show_window`,
`get_window_image` and `save_image` say there is no window. `{"type":"started","pid":N}` on its standard output says
it is up.

It ends by `close_experiment`, or with the program that started it: a pipe given to it as standard input closes when
that program ends (or closes it), and the instrument then closes as by the window's ×. With no such pipe (a console,
`NUL`) it runs until `close_experiment`. Beside another instrument give it folders of its own: `--workspace`, and
`ZLC_V3_LOCAL` for its logs and local data, by which its clients also come to it.

## Other computers of the lab (v2's Remote and Browser sharing)

Both are off until they are turned on in the Device Manager (or by an MCP
client with control, as v2's `lab_api` could).

- **Remote** (a loaded device's switch, `publish_device`): the device is handed
  to the other bench computers through the bench fabric (`crates/zlc-fabric`,
  PLUGIN_PROTOCOL §10): TCP/UDP port 18859, listening only while something is
  published. The other computer's Scan hardware finds it; it opens as a
  `remote.device` row and works there as its own device, frames included.
  As v2's fabric there is no key: a computer is reachable only while one of
  its devices is published, on a trusted lab network. `ZLC_FABRIC_PEERS` names
  computers a broadcast cannot reach, `ZLC_FABRIC_PORT`/`ZLC_FABRIC_BIND` move
  the listener.
- **Browser sharing** (`share_start`, `share_decide`, `share_stop`): this
  window, read-only, at `http://<this computer>/zlc/` (port 80, else 18865;
  `ZLC_SHARE_PORT`, `ZLC_SHARE_BIND`). Every browser waits for Allow; it gets
  the same page, fed by an event stream of the state sections that changed and
  a PNG of each new plot picture; nothing it presses reaches the instrument.
  Only this computer's names are served (Host checked), nothing outside the
  UI, pictures only to an allowed browser.

## Verification boundary

`research/desktop-acceptance/cdp.mjs` inspects the real native window through its
explicit development port and exercises DOM/control/pointer events. It is not
imported by the application. Automated runs park the shown window off every
screen with `ZLC_V3_WINDOW_AT=x,y`. Acceptance images and logs are local artifacts,
not an additional production UI implementation. Physical screen scanout and
four-panel live acquisition are not established by this initial live slice.
The [Virtual MOT gate](../../research/VIRTUAL_MOT_GATE.md) records the actual
Start/ROI/fit/Stop/restart/save/reopen verification and its remaining limits.
