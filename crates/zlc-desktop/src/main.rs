//! Standalone Figure slice. Rust owns commands, accepted panel/front identity,
//! the scientific document and transport. Python runs only device plugins.
// A window program: Windows gives it no console (its output: diagnostics.rs).
#![windows_subsystem = "windows"]
mod diagnostics;
mod dialog;
mod figure_file;
mod recent_export;
mod resources;
mod state_journal;
mod reply;
mod windows;
mod science;
mod derivation;
mod archive;
mod manual;
mod remote;
mod record;
mod workbench_host;
mod animation;
mod pulse_host;
mod port_restart;
mod bench;
mod share;
mod labtwin;
mod slm_host;
mod readers;
mod plugin_services;
#[cfg(test)]
mod scan_service_tests;
#[cfg(test)]
mod point_map_tests;
mod run_artifacts;
mod run_fit;
mod viewer_logic;
mod cadence;
mod present;
mod pointer_queue;
mod installer;
use zlc_plot::host::{overlay, panels};
use zlc_shell::{chrome, delta, frame, pixels, trace};

use std::{collections::{BTreeMap,BTreeSet,VecDeque}, path::PathBuf, sync::{Arc,mpsc,atomic::Ordering}};
use serde_json::{Map, Value, json};
use tao::{event::{Event, WindowEvent}, event_loop::{ControlFlow, EventLoopBuilder}};
use wry::WebContext;
use zlc_bus::catalog::StateSection;
use zlc_core::rows::FORM;
use zlc_core::runtime::{Runtime, Seen};
use reply::Reply;

/// `window`: the page a command came from (None: a remote client or the host itself).
enum AppEvent { Command { window: Option<windows::Kind>, command: Value }, Completed(science::Completion), Plugin(zlc_plugin_host::HostEvent),
    Workbench(zlc_workbench::Event),
    /// A Figure Viewer's node's plugin call answered (viewer_logic.rs).
    ViewerWorkbench { viewer: u32, event: zlc_workbench::Event },
    CatalogReady, RuntimeChanged, RebaseNeeded, WorkerError(String), InvalidMessage(String), DerivationError(String),
    /// A client's call as it comes, and as it is taken up (`remote::Early`).
    Remote(remote::RemoteCall), Answer(remote::RemoteCall), Title { window: windows::Kind, title: String },
    /// A Figure's record has been read on its own thread: its tabs can be shown.
    RecordRead { document: u32, saved: Arc<archive::SavedRecord> },
    /// The page-drawn title bar's buttons: hover, press, maximized (frame.rs).
    Caption { window: windows::Kind, message: Value }, Pulse(pulse_host::PulseEvent), Native(workbench_host::NativeRequest), PulsePoll,
    /// A held panel's update interval has passed, or a presentation beat is due (cadence::Waker, present.rs).
    Beat,
    /// A job for this document is done, with all that its panels make of it (science::Making): the client's request it
    /// was, and why something is not made.
    Made { document: u32, request: Option<u64>, failed: Option<String> },
    /// A window's ×, or close_window {window}: what closing it means is its kind's (v2's rules).
    CloseWindow(windows::Kind),
    /// The experiment closes: who asked it (the journal's `app ended` says it).
    Close(String),
    /// Save image… finished: the window's request and where the picture went.
    ImageSaved { request: u64, result: Result<Value, String> },
    /// Stop all's outputs have each answered: the request, and those that did not report safe.
    MadeSafe { request: u64, failures: Vec<String> },
    /// A file dialog answered the command that asked it (dialog.rs).
    Answered { ask: dialog::Ask, answer: dialog::Answer },
    /// A browser asked to watch, or left (the Browser sharing card changes).
    ShareChanged,
    /// A window shown last turn becomes the active one (windows.rs `show`).
    Activate(windows::Kind),
    /// A window's page has loaded (windows.rs `loaded`).
    PageLoaded(windows::Kind),
    /// An SLM Editor's pictures drawn (slm_host's lane).
    Slm(slm_host::Drawn),
    /// A live panel's region changed: its producer is told (science.rs SelectionNote).
    Selection(science::SelectionNote),
    /// installation.exe's checks and steps (installer.rs).
    Installer(installer::Report),
    /// Closing: every plugin instance has closed and its process ended (`PluginHost::shutdown`, off the turn).
    PluginsClosed }

/// Write the window's picture to `path` (a .png); its path and size.
fn write_image(path: &std::path::Path, png: &[u8]) -> Result<Value, String> {
    if let Some(folder) = path.parent().filter(|folder| !folder.as_os_str().is_empty()) {
        std::fs::create_dir_all(folder).map_err(|error| format!("Cannot create {}: {error}", folder.display()))?;
    }
    std::fs::write(path, png).map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
    let (width, height) = pixels::png_size(png).unwrap_or_default();
    Ok(json!({"path": path, "width": width, "height": height}))
}

/// Where a remote client's Save image goes when it names no file: today's data folder, `screenshot.png` or the next free `screenshot-<n>.png`
/// (looked for on the image thread, pixels::off_thread).
fn fresh_image_path(today: &std::path::Path) -> PathBuf {
    (1..).map(|n: u32| today.join(if n == 1 { "screenshot.png".to_owned() } else { format!("screenshot-{n}.png") }))
        .find(|path| !path.exists()).expect("a free name")
}

/// What the scientific worker (science.rs, the Figure document) answers.
const SCIENCE_ACTIONS: &[&str] = &["ready", "sync_panels", "close", "describe", "get_fit", "close_panel", "save", "open", "drop_document",
    "present_archive", "pointer", "configure", "scope_step", "focus", "reset_view", "fit"];

/// A Figure as read, to be drawn once its viewer's page has given its device ratio: its panels take the place of those
/// shown when all of them are drawn. `request`: the `open` this answers.
struct Candidate { data: Arc<archive::MountedArchive>, bindings: panels::Panels, request: u64 }

/// What a panel's drawing has come to: its picture, the publication that is of, and the one it was last given to show,
/// which it may not have been able to.
#[derive(Default)]
struct Drawn { front: Option<science::Front>, shows: Option<Seen>, given: Option<Seen> }

/// One Figure Viewer's document (v2: one window per opened Figure), numbered
/// as its window is: its panels (`figure-<n>-<k>`), its accepted state and its archive.
struct Viewer {
    bindings: panels::Panels, state: Value, pending: bool,
    /// The client's `open` it was made for, no other Figure being opened in it since: when that fails it goes again (an
    /// operator's stays, and says why).
    made_for: Option<u64>,
    /// Its jobs that are not done yet, with all they make (science::Making).
    drawing: u32,
    archive: Option<Arc<archive::MountedArchive>>,
    /// Its window is gone; its panels close, then the document is dropped.
    closing: bool,
    /// Its data working copies (Edit data / New data) and their published Applies.
    drafts: manual::Drafts,
    candidate: Option<Candidate>,
    /// A preview panel's first target (the archive recipe it starts from), until its document holds it.
    targets: BTreeMap<String, Value>,
    /// The generation each applied copy's signal publishes in.
    generations: BTreeMap<String, zlc_core::runtime::Generation>,
    /// Its panels' own outputs (an ROI of an archived image) as last seen: a new one re-syncs the document.
    derived: Vec<String>,
    /// Its board (v2 FigureViewer's ConsoleBoardView, panel_only): the panels in the order shown, each one's
    /// name, update interval and Overlay -- what Setting's Panel rows edit and a carried title reorders.
    board: Vec<ViewerPanel>,
    /// Its processors on the opened data, once it has one (viewer_logic.rs).
    logic: Option<viewer_logic::Logic>,
}

/// One panel of a viewer's board: its title (v2 PanelState.title: a dataset's label, a blank panel's
/// kind, the operator's name), its update interval and its Overlay ("": off).
struct ViewerPanel { panel: String, title: Option<String>, interval_ms: u64, overlay: String }

/// What a Viewer's Data offers: its Figure's datasets, what its panels and nodes publish, and the working copies it applied.
fn viewer_offers(number: u32, archive: Option<&archive::MountedArchive>, manual: &[(String, String)], signal: &str) -> bool {
    signal.starts_with(&format!("@logic/{}-", panels::viewer_prefix(number))) || archive.is_some_and(|archive| archive.offers(signal, number))
        || manual.iter().any(|(applied, _)| applied == signal)
}

/// The open Viewer whose data `signal` is: a panel or a node of it is made there.
fn viewer_of_signal(viewers: &BTreeMap<u32, Viewer>, signal: &str) -> Option<u32> {
    viewers.iter().find(|(number, viewer)| !viewer.closing && viewer_offers(**number, viewer.archive.as_deref(), &viewer.drafts.offered(), signal)).map(|(number, _)| *number)
}

/// The open Figure Viewer a command is of: the one whose panel or node it names, whose window (`open`), or whose signal
/// a new panel or node is to read. One that names none of them is of the page it comes from.
fn viewer_for(viewers: &BTreeMap<u32, Viewer>, from: Option<&windows::Kind>, command: &Value) -> Result<Option<u32>, String> {
    let named = |field: &str| command[field].as_str().filter(|named| !named.is_empty());
    let page = match from { Some(windows::Kind::FigureViewer(number)) => Some(*number), _ => None };
    let of = if let Some(id) = named("panel").or_else(|| command["order"][0].as_str()).or_else(|| named("node")).or_else(|| named("node_id")) { panels::viewer_of(id) }
        else if let Some(window) = named("window") {
            let windows::Kind::FigureViewer(number) = windows::Kind::named(&json!(window))? else { return Err(format!("The window {window} shows no Figure")) };
            Some(number)
        }
        else { named("source_signal").or_else(|| named("signal")).and_then(|signal| viewer_of_signal(viewers, signal)).or(page) };
    match of {
        Some(number) if viewers.get(&number).is_none_or(|viewer| viewer.closing) => Err(format!("FigureViewer {number} is not open")),
        of => Ok(of),
    }
}

/// The experiment's workbench and each Figure Viewer's own: every logic node is of one of them.
fn workbenches<'a>(own: &'a zlc_workbench::Workbench, viewers: &'a BTreeMap<u32, Viewer>) -> impl Iterator<Item = &'a zlc_workbench::Workbench> {
    std::iter::once(own).chain(viewers.values().filter_map(|viewer| viewer.logic.as_ref()).map(viewer_logic::Logic::workbench))
}

/// Where a Figure Viewer's file dialogs start without a Figure: today's folder, made as v2's viewer makes it.
fn viewer_folder(workspace: &zlc_workbench::Workspace) -> PathBuf { workspace.day_folder().unwrap_or_else(|_| workspace.data()) }

/// A viewer's board follows its document's panels: a new one joins at the end (named as v2
/// names it), a closed one leaves; the panels are listed in the board's order.
fn settle_board(board: &mut Vec<ViewerPanel>, state: &mut Value) {
    let rows: Vec<Value> = state["panels"].as_array().cloned().unwrap_or_default();
    board.retain(|entry| rows.iter().any(|row| row["id"] == entry.panel.as_str()));
    for row in &rows {
        let Some(id) = row["id"].as_str().filter(|id| !id.starts_with(panels::EDIT_PREFIX)) else { continue };
        if board.iter().any(|entry| entry.panel == id) { continue; }
        let signal = row["binding"]["signal"].as_str().unwrap_or("");
        let title = if signal.is_empty() {
            // v2 add_blank_panel: the kind, then "kind 2", ... among the board's titles.
            let kind = row["kind"].as_str().unwrap_or("panel");
            let mut name = kind.to_owned();
            let mut suffix = 2;
            while board.iter().any(|entry| entry.title.as_deref() == Some(name.as_str())) { name = format!("{kind} {suffix}"); suffix += 1; }
            Some(name)
        } else if signal.starts_with("@figure/") {
            // A saved dataset's panel is titled with its label (v2 initial_recipe's title).
            state["signals"].as_array().into_iter().flatten().find(|item| item["id"] == signal).and_then(|item| item["label"].as_str()).map(str::to_owned)
        } else { None };
        board.push(ViewerPanel { panel: id.to_owned(), title, interval_ms: zlc_workbench::INTERVALS[0], overlay: String::new() });
    }
    // Setting's Signal picker: v2's tree of what the viewer holds (zlc_workbench::viewer_signal_tree).
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let signals: Vec<(String, String, String)> = state["signals"].as_array().into_iter().flatten()
        .map(|item| (text(&item["id"]), text(&item["owner"]), text(&item["shape"]))).collect();
    let shown: Vec<(String, String)> = rows.iter().map(|row| (text(&row["id"]), text(&row["binding"]["signal"]))).collect();
    let tree = |panel: &str| zlc_workbench::viewer_signal_tree(panel, shown.iter().find(|(id, _)| id == panel).map_or("", |(_, signal)| signal.as_str()), &signals, &shown);
    let outputs = |panel: &str| zlc_workbench::panel_outputs(panel, &rows.iter().find(|row| row["id"] == panel).map(workbench_host::outputs).unwrap_or_default(),
        &serde_json::Map::new(), |signal| signals.iter().find(|(id, ..)| id == signal).map(|(.., shape)| shape.clone()));
    let mut ordered = rows.clone();
    ordered.sort_by_key(|row| board.iter().position(|entry| row["id"] == entry.panel.as_str()).unwrap_or(usize::MAX));
    state["panels"] = Value::Array(ordered);
    state["board"] = json!({"panels": board.iter().map(|entry| json!({"panel": entry.panel, "title": entry.title,
            "name": entry.title.clone().or_else(|| panels::viewer_caption(&entry.panel)).unwrap_or_default(), "interval_ms": entry.interval_ms,
            "overlay_signal": entry.overlay, "published_outputs": {}, FORM: {"signal_tree": tree(&entry.panel), "outputs": outputs(&entry.panel)}})).collect::<Vec<_>>(),
        "paused": false, "selectors": true, "active_task": null, "frozen": {}});
}

impl Viewer {
    fn new(number: u32) -> Self {
        Self { bindings: panels::Panels::with_prefix(panels::viewer_prefix(number)), pending: false, made_for: None, drawing: 0, archive: None, closing: false,
            drafts: manual::Drafts::default(), candidate: None, targets: BTreeMap::new(), generations: BTreeMap::new(), derived: Vec::new(), board: Vec::new(), logic: None,
            state: json!({"type":"state", "document":{"path":"", "title":"Figure Viewer"}, "panels":[], "signals":[]}) }
    }

    fn settle_board(&mut self) { settle_board(&mut self.board, &mut self.state); }

    /// The Figure read for it, when that is what `command` draws.
    fn drawing_of(&self, command: &Value) -> Option<&Candidate> { self.candidate.as_ref().filter(|_| command["action"] == "present_archive") }

    /// It is drawn again when a signal of its own moved on: another run, its first publication, or its end, with the last
    /// of it to show.
    fn follow_derived(&mut self, number: u32, sources: &[zlc_core::runtime::SignalDescription]) {
        let prefix = format!("@logic/{}-", panels::viewer_prefix(number));
        let derived: Vec<String> = sources.iter().filter(|source| source.signal.starts_with(&prefix))
            .map(|source| format!("{}#{:?}#{}#{}", source.signal, source.generation.id(), source.published, source.sealed)).collect();
        if derived != self.derived { self.derived = derived; self.pending = true; }
    }

    /// Whether it is to be drawn again: what its panels read has moved on.
    fn due(&self) -> bool { self.pending && !self.closing && !self.bindings.is_empty() }

    /// Whether nothing of it is left to draw: no job of it is being done or waits, and it is drawn of all its signals have
    /// come to by now.
    fn drawn(&mut self, number: u32, runtime: &Runtime, queue: &VecDeque<Value>) -> bool {
        self.follow_derived(number, &runtime.signals());
        self.drawing == 0 && self.candidate.is_none() && !self.due() && !queue.iter().any(|command| command["_document"] == number && !hovering(command))
    }

    /// Its logic with the signals this Viewer offers in reach: `work`, then whatever it makes known goes to the page.
    fn logic_turn(&mut self, number: u32, runtime: &Runtime, queue: &VecDeque<Value>, windows: &mut windows::Windows, remote_pending: &mut remote::Asked,
                  work: impl FnOnce(&mut viewer_logic::Logic, &mut viewer_logic::Scope)) -> Result<(), String> {
        let Some(mut logic) = self.logic.take() else { return Ok(()) };
        let drawn = self.drawn(number, runtime, queue);
        let (archive, manual) = (self.archive.clone(), self.drafts.offered());
        let offers = move |signal: &str| viewer_offers(number, archive.as_deref(), &manual, signal);
        let panels = || workbench_host::panel_contents(&self.bindings, &self.state, &self.targets);
        let mut scope = viewer_logic::Scope { runtime, offers: &offers, panels: &panels, drawn };
        work(&mut logic, &mut scope);
        let (replies, rows) = (logic.take_replies(), logic.rows(&scope));
        self.logic = Some(logic);
        let changed = self.state["logic"] != rows;
        self.state["logic"] = rows;
        let window = windows::Kind::FigureViewer(number);
        if replies.is_empty() {
            if !changed { return Ok(()); }
            return viewer_message(&mut self.state, Reply::default(), |message| windows.send_to(&window, message));
        }
        for (request, result) in replies {
            viewer_message(&mut self.state, Reply::to(&json!(request), result), |message| { remote::settle(message, remote_pending); windows.send_to(&window, message) })?;
        }
        Ok(())
    }

    /// Its nodes go: with its window, or with the Figure they read.
    fn close_logic(&mut self, number: u32, runtime: &Runtime) {
        let Some(logic) = self.logic.take() else { return };
        let (archive, manual) = (self.archive.clone(), self.drafts.offered());
        let offers = move |signal: &str| viewer_offers(number, archive.as_deref(), &manual, signal);
        logic.close(&mut viewer_logic::Scope { runtime, offers: &offers, panels: &Vec::new, drawn: true });
        self.state["logic"] = json!([]);
    }

    /// Setting's Panel rows and a carried title, on this viewer's board (v2 panel_only ConsolePresenter): what the
    /// workbench does for the board's panels, kept with this document.
    fn board_command(&mut self, action: &str, command: &Value) -> Result<Value, String> {
        if action == "order_panels" {
            let wanted: Vec<String> = command["order"].as_array().ok_or("order is required")?.iter().filter_map(Value::as_str).map(str::to_owned).collect();
            let mut rest = std::mem::take(&mut self.board);
            let mut ordered = Vec::with_capacity(rest.len());
            for id in &wanted { if let Some(at) = rest.iter().position(|entry| &entry.panel == id) { ordered.push(rest.remove(at)); } }
            ordered.extend(rest);
            self.board = ordered;
            self.settle_board();
            return Ok(json!({"order": self.board.iter().map(|entry| &entry.panel).collect::<Vec<_>>()}));
        }
        let panel = command["panel"].as_str().ok_or("Name the panel")?;
        let entry = self.board.iter_mut().find(|entry| entry.panel == panel).ok_or_else(|| format!("No panel {panel:?} on the board"))?;
        let answer = match action {
            "rename_panel" => {
                let title = command["title"].as_str().map(|title| title.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|title| !title.is_empty());
                entry.title = title.clone();
                json!({"panel": panel, "title": title})
            }
            "set_panel_interval" => {
                let interval = command["interval_ms"].as_u64().ok_or("interval_ms is required")?;
                if !zlc_workbench::INTERVALS.contains(&interval) { return Err("The update interval is 100, 200, 400 or 800 ms".into()); }
                entry.interval_ms = interval;
                json!({"panel": panel, "interval_ms": interval})
            }
            "set_panel_overlay" => {
                // A saved Figure's image keeps the rings it was saved with; no judgement of it runs here.
                let signal = command["signal"].as_str().unwrap_or("");
                if !signal.is_empty() { return Err(format!("{signal} judges no sites of this panel's image")); }
                entry.overlay.clear();
                json!({"panel": panel, "overlay_signal": ""})
            }
            // Nobody else reads them: its board has no switches for them.
            "publish_panel_outputs" => return Err("A Figure Viewer's panel publishes all it makes, to that window alone".into()),
            _ => return Err(format!("{action} is not for a Figure Viewer's panel")),
        };
        self.settle_board();
        Ok(answer)
    }
}

/// Which entry this run is: experiment.exe (Devices@ first, v2's experiment.bat), figure_viewer.exe
/// (one FigureViewer@ alone, an archive to open) or pulse_editor.exe (PulseGUI@ alone, a pulse to open)
/// (installation.exe, --installer, is installer.rs's window alone.)
#[derive(Clone, PartialEq)]
enum Mode { Experiment, FigureViewer(Option<String>), PulseEditor(Option<String>) }

/// The Pulse Editor's drafts a close would throw away, in v2's order and words (PulseGUI's close guard).
fn pulse_unsaved(state: &Value) -> Vec<&'static str> {
    [("Pulse", &state["dirty"]), ("Config", &state["config"]["dirty"]), ("Subpulse", &state["subpulse"]["dirty"])]
        .into_iter().filter(|(_, dirty)| **dirty == true).map(|(what, _)| what).collect()
}

/// A run taking or leaving the session's sequencer is the Pulse Editor's news on this turn,
/// not at its next poll (its On Pulse is enabled the moment the board is free); the pulse desk
/// holds the runs' board commands to the claims stated here.
fn tell_editor_claims(pulse: &mut pulse_host::PulseHost, workbench: &zlc_workbench::Workbench) {
    pulse.claimed_by(pulse.apparatus_device().and_then(|device| workbench.device_claimant(&device)));
    pulse.desk.stated(pulse_host::Claims(workbench.active_runs().into_iter().map(|(instance, run, devices)| (instance, (run, devices))).collect()));
}

/// A pulse command's answer (none yet: `Later`) to the window or client that asked, at the end of this
/// turn; the pulse view goes with it when something it shows changed (`PulseHost::view`).
fn pulse_answer(presentation: &mut present::Presentation, request: u64, handled: pulse_host::Handled) {
    if let pulse_host::Handled::Now(result) = handled { presentation.reply(Reply::to(&json!(request), result)); }
    presentation.mark(present::Owner::Pulse);
}

/// Whether the board's due data goes before what waits: a pointer or a Viewer's drawing goes before the board's next
/// data, and the board's data before the pointer or drawing after that, so none holds another back. Any other command goes first.
fn board_turn(next: Option<&Value>, viewer_due: bool, board_last: bool) -> bool {
    next.map_or(!viewer_due || !board_last, |next| next["action"] == "pointer" && !board_last)
}

/// A pointer resting or leaving, no button held: it only says where the pointer is.
fn hovering(command: &Value) -> bool {
    command["action"] == "pointer" && (command["event"] == "leave" || (command["event"] == "move" && command["button"].is_null()
        && command["buttons"].as_array().is_none_or(|buttons| buttons.is_empty())))
}

/// The live document's views that may have changed made again (present.rs): the board's signal
/// list while it has no panel, and the workbench's sections.
fn build_live(due: &present::Due, state: &mut Value, workbench: &zlc_workbench::Workbench, runtime: &Runtime, bindings: &panels::Panels,
              targets: &BTreeMap<String, Value>) {
    if due.signals { bindings.decorate(state, runtime, |signal| !archive::viewer_owned(signal)); }
    if due.workbench { workbench_host::decorate(workbench, runtime, bindings, targets, state); }
}

/// What is due told (present.rs). The live document goes to every page with each reply in turn
/// (reply.rs): the first message carries what changed, the others only answer; with none it is told
/// as it is. A remote client's command is answered by the message that answers it. Its views that
/// may have changed are made again first (`build`); its board's new pictures follow the rows that
/// frame them, and the windows let go of the panels it no longer has (`kept`: every document's).
/// Then the pulse board's view.
fn present(mut due: present::Due, accepted: &mut Value, windows: &mut windows::Windows, remote_pending: &mut remote::Asked,
           pulse: &mut pulse_host::PulseHost, build: impl FnOnce(&present::Due, &mut Value), kept: impl FnOnce(&Value) -> Vec<String>) -> Result<(), String> {
    let _present = trace::span("ui.present", || json!({"workbench": due.workbench, "pulse": due.pulse, "replies": due.replies.len(), "fronts": due.fronts.len()}));
    if due.workbench || due.signals { build(&due, accepted); }
    let mut told = Ok(());
    if due.live {
        if due.replies.is_empty() { due.replies.push(Reply::default()); }
        // Every reply is settled, whatever a page made of another.
        for reply in std::mem::take(&mut due.replies) {
            let sent = reply.send(accepted, |message| { remote::settle(message, remote_pending); windows.send(message) });
            if told.is_ok() { told = sent; }
        }
        if due.board { windows.retain_panels(&kept(accepted))?; }
        for (panel, (sequence, front)) in std::mem::take(&mut due.fronts) {
            // A panel closed since its picture was drawn has no row to frame it.
            if accepted["panels"].as_array().is_some_and(|rows| rows.iter().any(|row| row["id"] == panel.as_str())) { windows.submit(panel, sequence, front)?; }
        }
    }
    // The pulse view only when something it shows changed since it was last made.
    if let Some(view) = due.pulse.then(|| pulse.view()).flatten() {
        let mut state = json!({"type": "state", "pulse": view});
        let sent = windows.send(&state);
        pulse.recycle(&mut state["pulse"], sent.is_ok() && windows.hears(&windows::Kind::PulseEditor));
        sent?;
    }
    told
}

/// The workbench's answers to the commands it took, each a reply of its own: whether there were any.
fn tell_replies(workbench: &mut zlc_workbench::Workbench, presentation: &mut present::Presentation) -> bool {
    let replies = workbench.take_replies();
    let any = !replies.is_empty();
    if any { presentation.mark(present::Owner::Workbench); }
    for (request, result) in replies { presentation.reply(Reply::to(&json!(request), result)); }
    any
}

/// The panels whose new pictures wait for the next turn (`cohorts`: which are of one shot): pictures of a shot are shown
/// together, so one superseded as it was drawn holds those back. One that cannot be drawn says why itself, and holds none.
fn held_back(cohorts: &[Vec<String>], superseded: impl Fn(&String) -> bool) -> BTreeSet<String> {
    cohorts.iter().filter(|cohort| cohort.iter().any(&superseded)).flatten().cloned().collect()
}

/// Whether a client's call is for the open pulse's picture, to look at or as a file, and that is still being drawn.
fn pulse_undrawn(call: &remote::RemoteCall, pulse: &mut pulse_host::PulseHost) -> bool {
    let wants = match call.name.as_str() {
        "get_panel_image" => call.params["panel"] == pulse_host::PREVIEW_PANEL,
        "pulse_preview" => call.params["save"] == true,
        _ => false,
    };
    wants && pulse.drawing()
}

/// The nodes whose runs ask for their points to be reviewed, and the request of each.
fn point_reviews(accepted: &Value) -> BTreeMap<String, String> {
    accepted["logic"].as_array().into_iter().flatten().filter(|row| row["run"]["request"]["kind"] == "point-selection")
        .filter_map(|row| Some((row["node_id"].as_str()?.to_owned(), row["run"]["request"]["request"].as_str()?.to_owned()))).collect()
}

fn shows_panel(accepted: &Value, viewers: &BTreeMap<u32, Viewer>, panel: &Value) -> bool {
    std::iter::once(accepted).chain(viewers.values().map(|viewer| &viewer.state))
        .any(|state| state["panels"].as_array().is_some_and(|rows| rows.iter().any(|row| row["id"] == *panel)))
}

/// The Figure Viewer's accepted document as the page and remote clients get it:
/// its own section, beside the live board's panels. The document goes into the
/// message and back, never copied: it carries the opened Figure's whole record.
/// A save's answer is the message's own `saved` section, as on the Task Console's
/// state, so a page (an Edit's Save figure, Save as…) reads it in one place.
/// The record stays in the host's document, whole for a page that is loaded again; the
/// page is sent it as a `record` section of its own, only when it changed since
/// the page was last sent it (`RECORD_UNSENT`). Delta.rs compares only the
/// sections a message has, so a gesture's message does not walk the record.
/// `reply` is this message's own (reply.rs): the document holds none.
fn viewer_message<T>(viewer: &mut Value, reply: Reply, deliver: impl FnOnce(&Value) -> T) -> T {
    let (saved, unsent) = viewer.as_object_mut().map_or((Value::Null, false), |document| (document.remove("saved").unwrap_or(Value::Null), document.remove(RECORD_UNSENT).is_some()));
    let mut message = json!({"type":"state", "saved": saved});
    let mut record = Map::new();
    if let Some(document) = viewer.get_mut("document").and_then(Value::as_object_mut) {
        // The last keys first: each leaves the others' order as it was, and goes back as it was.
        for part in ["flow", "info"] { if let Some(value) = document.remove(part) { record.insert(part.to_owned(), value); } }
    }
    message["viewer"] = std::mem::take(viewer);
    if unsent { message["record"] = Value::Object(std::mem::take(&mut record)); }
    let delivered = reply.send(&mut message, deliver);
    *viewer = message["viewer"].take();
    viewer["saved"] = message["saved"].take();
    if unsent { if let Value::Object(sent) = message["record"].take() { record = sent; } }
    if let Some(document) = viewer.get_mut("document").and_then(Value::as_object_mut) {
        for part in ["info", "flow"] { if let Some(value) = record.remove(part) { document.insert(part.to_owned(), value); } }
    }
    delivered
}

/// A viewer document's mark that its page does not hold its record as it is now: the next
/// message (viewer_message, which takes the mark off) sends it. A new page holds nothing.
const RECORD_UNSENT: &str = "record_unsent";

/// What a viewer's document shows of its Figure's record, as far as it is read.
fn show_record(viewer: &mut Value, archive: &archive::MountedArchive) {
    let (info, flow, record) = archive.record_view();
    viewer["document"]["record"] = json!(record);
    viewer["document"]["info"] = info;
    viewer["document"]["flow"] = flow;
    viewer[RECORD_UNSENT] = json!(true);
}

/// Whether `kind` is a window the operator has: a Figure Viewer until it closes.
fn listed(kind: &windows::Kind, viewers: &BTreeMap<u32, Viewer>) -> bool {
    match kind { windows::Kind::FigureViewer(number) => viewers.get(number).is_some_and(|viewer| !viewer.closing), _ => true }
}

/// The signal a panel goes on to show, on whichever board it is.
fn followed<'a>(bindings: &'a panels::Panels, viewers: &'a BTreeMap<u32, Viewer>, panel: &str) -> Option<&'a str> {
    std::iter::once(bindings).chain(viewers.values().map(|viewer| &viewer.bindings)).find_map(|set| set.follows(panel))
}

/// The state of each Figure Viewer the operator has, by its window.
fn viewer_states(viewers: &BTreeMap<u32, Viewer>) -> Vec<(String, &Value)> {
    viewers.iter().filter(|(_, viewer)| !viewer.closing).map(|(number, viewer)| (windows::Kind::FigureViewer(*number).key(), &viewer.state)).collect()
}

/// The live board and that of each Figure Viewer the operator has, with their nodes.
fn boards<'a>(accepted: &'a Value, own: &'a zlc_workbench::Workbench, viewers: &'a BTreeMap<u32, Viewer>) -> Vec<remote::Board<'a>> {
    std::iter::once(remote::Board { window: None, nodes: Some(own), state: accepted })
        .chain(viewers.iter().filter(|(_, viewer)| !viewer.closing).map(|(number, viewer)| remote::Board { window: Some(windows::Kind::FigureViewer(*number).key()),
            nodes: viewer.logic.as_ref().map(viewer_logic::Logic::workbench), state: &viewer.state })).collect()
}

/// get_state windows: the windows the operator has, in the order they were made.
fn listed_windows(windows: &windows::Windows, viewers: &BTreeMap<u32, Viewer>) -> Value {
    let mut rows = windows.describe();
    if let Some(rows) = rows.as_array_mut() { rows.retain(|row| row["window"].as_str().and_then(windows::Kind::parse).is_some_and(|kind| listed(&kind, viewers))); }
    rows
}

/// Whether `device` is open in the apparatus, its instrument there or not (its control and log windows live while it is).
fn live_device(state: &Value, device: &str) -> bool {
    state["devices"].as_array().is_some_and(|rows| rows.iter()
        .any(|row| row["instance_id"] == device && matches!(row["state"].as_str(), Some("open" | "disconnected"))))
}

/// A new Figure Viewer, which a Figure opens in (v2: one per Figure), and its window; or neither.
fn new_viewer(viewers: &mut BTreeMap<u32, Viewer>, next: &mut u32, windows: &mut windows::Windows, target: &tao::event_loop::EventLoopWindowTarget<AppEvent>) -> Result<u32, String> {
    let number = *next;
    *next += 1;
    windows.show(&windows::Kind::FigureViewer(number), target)?;
    viewers.insert(number, Viewer::new(number));
    Ok(number)
}

/// What clients asked that waits for the worker and will not reach it: the commands of the queue, the Figures read.
fn given_up(queue: &mut VecDeque<Value>, viewers: &mut BTreeMap<u32, Viewer>) -> Vec<u64> {
    queue.drain(..).map(|command| command["id"].clone()).chain(viewers.values_mut().filter_map(|viewer| viewer.candidate.take()).map(|candidate| json!(candidate.request)))
        .filter_map(|request| remote::of_client(&request)).collect()
}

const CLOSING: &str = "The instrument is closing";
/// What a command for the scientific worker is told once that is no more.
fn worker_stopped(why: &str) -> String { format!("The scientific worker has stopped ({why}): restart the instrument") }

/// v2 `_apply_data_draft`, the viewer's part: publish the copy under its own
/// producer (descending from the dataset or Apply it edits) and show it in its
/// preview panel -- the one it had while that kind can still show the shape,
/// else a new one started from the archive's recipe or the kind the data fits.
/// Returns the panel a replaced preview leaves, to be closed.
fn apply_data(runtime: &Runtime, viewer: &mut Viewer, apply: manual::Apply) -> Result<Option<String>, String> {
    use zlc_core::runtime::{Bundle, Declaration, Input, Storage};
    let schema = apply.snapshot.schema().clone();
    let plot = zlc_plot::configuration::PlotSchema::new(schema.clone());
    let fits = |kind: &str| zlc_plot::kinds::PlotKind::parse(kind)
        .is_some_and(|kind| zlc_plot::configuration::fitting_spec(Some(&plot), Some(kind), None).ok().flatten().is_some());
    let shown = viewer.state["panels"].as_array().and_then(|rows| apply.panel.as_ref().and_then(|panel| rows.iter().find(|row| row["id"] == panel.as_str())))
        .and_then(|row| row["kind"].as_str()).map(str::to_owned);
    let keep = apply.panel.clone().filter(|panel| viewer.bindings.has(panel) && shown.as_deref().is_none_or(fits));
    let kind = match (&keep, &apply.recipe) {
        (Some(_), _) => String::new(),
        (None, Some(recipe)) => recipe["semantic"]["kind"].as_str().unwrap_or("image").to_owned(),
        (None, None) => zlc_plot::configuration::fitting_spec(Some(&plot), None, None).map_err(|error| error.to_string())?
            .ok_or("no plot kind can show data of this shape")?.kind().value().to_owned(),
    };
    let parents: Vec<_> = apply.parent.as_ref().and_then(|signal| viewer.drafts.published.get(signal).cloned()
        .or_else(|| viewer.archive.as_ref().and_then(|archive| archive.items().iter().find(|item| *item.signal == **signal).and_then(|item| item.publication.clone()))))
        .into_iter().collect();
    let signal: Arc<str> = apply.signal.as_str().into();
    let generation = runtime.begin(apply.owner.clone(), vec![Declaration { signal: signal.clone(), schema, storage: Storage::Snapshot }], apply.metadata)
        .map_err(|error| error.to_string())?;
    // The edit is the run's record (`apply.metadata`); the event adds nothing to it.
    let published = runtime.commit(&generation, &Bundle { inputs: vec![Input::Dataset { signal: signal.clone(), ordinal: None, snapshot: apply.snapshot.clone() }],
        metadata: json!({}), parents }).map_err(|error| error.to_string())?;
    runtime.seal(&generation, json!({"reason": "manual data"})).map_err(|error| error.to_string())?;
    if let Some(publication) = published.publications.iter().find(|publication| publication.key().signal == signal) {
        viewer.drafts.published.insert(apply.signal.clone(), publication.clone());
    }
    viewer.generations.insert(apply.signal.clone(), generation);
    let (panel, replaced) = match keep {
        Some(panel) => { viewer.bindings.sync_generations(runtime); (panel, None) }
        None => {
            let panel = viewer.bindings.add(runtime, &apply.signal, &kind)?;
            if let Some(recipe) = &apply.recipe { viewer.targets.insert(panel.clone(), recipe.clone()); }
            let replaced = apply.panel.filter(|old| viewer.bindings.remove(old));
            (panel, replaced)
        }
    };
    viewer.bindings.set_layer(&panel, apply.overlay.clone());
    let epoch = viewer.bindings.epoch(&panel).unwrap_or(1);
    viewer.drafts.epochs.insert(apply.editor.clone(), epoch);
    if let Some(draft) = viewer.drafts.get_mut(&apply.editor) { draft.applied_as(apply.snapshot, panel); }
    viewer.pending = true;
    Ok(replaced)
}

/// v2 `_discard_applied_data`, the viewer's part: the preview goes and the copy's producer retires.
fn discard_data(runtime: &Runtime, viewer: &mut Viewer, panel: Option<String>, signal: &str) -> Option<String> {
    if let Some(generation) = viewer.generations.remove(signal) { let _ = runtime.retire(&generation); }
    viewer.drafts.published.remove(signal);
    viewer.pending = true;
    panel.filter(|panel| viewer.bindings.remove(panel))
}

fn panel_ids(state: &Value) -> Vec<String> {
    state["panels"].as_array().into_iter().flatten().filter_map(|row| row["id"].as_str().map(str::to_owned)).collect()
}

/// What every window of a run is made with: the WebView2 profile in the checkout's .local, the
/// page, the browser's arguments and, for automated runs, where the windows are parked.
fn window_setup(headless: bool) -> Result<(WebContext, windows::Setup), Box<dyn std::error::Error>> {
    let profile = zlc_core::checkout::local("webview2");
    std::fs::create_dir_all(&profile)?;
    let context = WebContext::new(Some(profile));
    // Automated runs park the shown windows off every screen (ZLC_V3_WINDOW_AT=x,y);
    // a hidden window would be throttled, so occlusion is not computed then.
    let parked = std::env::var("ZLC_V3_WINDOW_AT").ok().and_then(|text| {
        let (x, y) = text.split_once(',')?;
        Some(tao::dpi::PhysicalPosition::new(x.trim().parse::<i32>().ok()?, y.trim().parse::<i32>().ok()?))
    });
    // The compiled interface travels with the checkout, independently of the engine release.
    let ui_root = zlc_core::checkout::path("apps/desktop/ui").canonicalize()?;
    if !ui_root.join("dist/main.js").is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound,
            "The compiled UI is missing. Restore apps/desktop/ui/dist from git, or run bin/scripts/build_ui.bat.").into());
    }
    let debug_port = std::env::var("ZLC_V3_DEBUG_PORT").ok();
    // wry's own defaults, plus an sRGB output: the page's colours (the zlc_ui
    // tokens and every finished plot pixel) reach the screen as their values,
    // as Qt's do, instead of being converted to the monitor profile.
    // DeferRendererTasksAfterInput held the core's answer to a click until the
    // frame after the click was presented: every clicked command showed its
    // result a frame later than it had arrived (~25 ms instead of ~10).
    let mut browser_args = String::from("--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,DeferRendererTasksAfterInput");
    if parked.is_some() { browser_args.push_str(",CalculateNativeWinOcclusion"); }
    browser_args.push_str(" --force-color-profile=srgb");
    if let Some(port) = &debug_port {
        let port: u16 = port.parse()?;
        browser_args.push_str(&format!(" --remote-debugging-port={port} --remote-debugging-address=127.0.0.1"));
    }
    // An instrument window, not a browser: F5/Ctrl+R/Ctrl+F/Ctrl+P/F12 would
    // reload or decorate the page (editing and clipboard keys still work).
    Ok((context, windows::Setup { ui_root, browser_args, devtools: debug_port.is_some(), parked, headless }))
}

fn main() {
    if std::env::args().any(|arg| arg == "--plugin-services") {
        if let Err(error)=plugin_services::offline(){eprintln!("{error}");std::process::exit(1);}
        return;
    }
    trace::point("startup.main", || json!({"created_ns": trace::process_created_ns()}));
    let (installer, headless) = (std::env::args().any(|arg| arg == "--installer"), std::env::args().any(|arg| arg == "--headless"));
    let routed = diagnostics::route(if installer { "installation" } else { "zlc-desktop" });
    // The application keeps its flight journal from its first moment; the installer has nothing to keep.
    if !installer {
        match zlc_core::journal::open(&zlc_core::checkout::local("journal")) {
            Ok(()) => {
                // The session's first line: which program, which release, on which machine.
                zlc_core::journal::lifecycle("app", "started", json!({"pid": std::process::id(),
                    "release": std::fs::read_to_string(zlc_core::checkout::path("bin/release.json")).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok())
                        .map(|release| json!({"version": release["version"], "commit": release["commit"]})),
                    "machine": std::env::var("COMPUTERNAME").ok(), "args": std::env::args().skip(1).collect::<Vec<_>>()}));
                state_journal::open(); resources::start();
            }
            Err(error) => eprintln!("The flight journal is not kept: {error}"),
        }
    }
    // `run` returns only when the application cannot start; its event loop ends the process.
    let log = routed.log.as_ref().map(|path| path.display().to_string());
    let error = match std::panic::catch_unwind(move || run(log)) {
        Ok(Ok(())) => return,
        Ok(Err(error)) => error.to_string(),
        Err(panic) => panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string())).unwrap_or_default(),
    };
    journal_ended("failed", json!({"error": error}));
    routed.fatal(&error, headless);
    std::process::exit(1);
}

/// The journal's last line, `app ended`: how the process ended, and how long it had run since it was
/// created. Everything said before it is on disk when this returns (journal::close).
fn journal_ended(reason: &str, facts: Value) {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
    let uptime = match trace::process_created_ns() { 0 => None, created => u64::try_from(now.saturating_sub(created)).ok() };
    let mut line = json!({"reason": reason, "uptime_s": uptime.map(|ns| std::time::Duration::from_nanos(ns).as_secs_f64())});
    if let (Value::Object(line), Value::Object(facts)) = (&mut line, facts) { line.extend(facts); }
    zlc_core::journal::close("app", "ended", line);
}

fn run(log: Option<String>) -> Result<(), Box<dyn std::error::Error>> {
    // Latency-sensitive scientific work must not depend on window-focus power
    // heuristics. This changes neither priority, affinity nor system power policy.
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessInformation,
        ProcessPowerThrottling, PROCESS_POWER_THROTTLING_STATE,
        PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED};
    let power=PROCESS_POWER_THROTTLING_STATE {Version:PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask:PROCESS_POWER_THROTTLING_EXECUTION_SPEED,StateMask:0};
    if unsafe {SetProcessInformation(GetCurrentProcess(),ProcessPowerThrottling,
        (&power as *const PROCESS_POWER_THROTTLING_STATE).cast(),std::mem::size_of_val(&power) as u32)}==0 {
        eprintln!("Scientific HighQoS unavailable: {}",std::io::Error::last_os_error());
    }
    // One bounded pool for every panel, fit, projection and raster band:
    // panels run side by side and none waits on another's interpreter.
    rayon::ThreadPoolBuilder::new().thread_name(|index| format!("zlc-pool-{index}")).build_global()?;
    let usage = "Usage: zlc-desktop [--open Figure.npz | --figure-viewer [Figure.npz] | --pulse-editor [pulse.json] | --installer | --headless] [--workspace directory] [--mcp-read-only]";
    let (mut initial_path, mut workspace_root) = (None, std::env::var_os("ZLC_WORKSPACE").map(PathBuf::from));
    // Whether AI clients may drive the instrument as its operator does, or only look: the operator's switch
    // (the Devices window's AI clients), which --mcp-read-only starts off.
    let clients_operate = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let mut mode = Mode::Experiment;
    // Without windows: the experiment, driven by AI clients alone, which open what files they want themselves; nothing
    // of it comes on screen.
    let mut headless = false;
    let mut installing = false;
    let mut args = std::env::args().skip(1).peekable();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--open" => initial_path = Some(args.next().ok_or(usage)?),
            // v2's standalone apps: no apparatus, no Devices@; the file to open is optional.
            "--figure-viewer" => mode = Mode::FigureViewer(args.next_if(|arg| !arg.starts_with("--"))),
            "--pulse-editor" => mode = Mode::PulseEditor(args.next_if(|arg| !arg.starts_with("--"))),
            "--installer" => installing = true,
            "--headless" => headless = true,
            "--workspace" => workspace_root = Some(PathBuf::from(args.next().ok_or(usage)?)),
            "--mcp-read-only" => clients_operate.store(false, Ordering::Release),
            _ => return Err(usage.into()),
        }
    }
    if headless && (installing || initial_path.is_some() || mode != Mode::Experiment) { return Err(usage.into()); }
    let event_loop = EventLoopBuilder::<AppEvent>::with_user_event().build();
    // installation.exe: its window alone, no instrument behind it.
    if installing { let (context, setup) = window_setup(false)?; return installer::run(event_loop, context, setup, log); }
    // Without windows there is no × to close it by: close_experiment does, and the end of whoever started it with a pipe.
    if headless {
        let starter = event_loop.create_proxy();
        diagnostics::when_starter_ends(move || { let _ = starter.send_event(AppEvent::Close("the program that started it".into())); })?;
    }
    // The plugins' interpreter (installation.exe's resolver answers) is asked while the first window is made.
    std::thread::spawn(|| { let _ = zlc_plugin_host::plugin_python(); });
    let proxy = event_loop.create_proxy();
    let worker_proxy = proxy.clone();
    let runtime = Runtime::new();
    // The data of recent publications is kept for a diagnostics archive, within the budget this checkout was last given.
    runtime.keep_recent((recent_export::saved_budget_mib() as usize) << 20);
    let scientific_runtime = runtime.clone();
    let derivation_proxy = proxy.clone();
    let prepared_proxy=proxy.clone();
    let selection_proxy=proxy.clone();
    let (sender, receiver) = mpsc::sync_channel::<science::Job>(1);
    let worker = std::thread::Builder::new().name("zlc-science".into()).spawn(move || {
        let mut science = science::Science::new(scientific_runtime,Arc::new(move |error| {
            let _ = derivation_proxy.send_event(AppEvent::DerivationError(error));
        }),Arc::new(move || {let _=prepared_proxy.send_event(AppEvent::RebaseNeeded);}),
            Arc::new(move |note| {let _=selection_proxy.send_event(AppEvent::Selection(note));}));
        for job in receiver {
            let closing = job.command["action"] == "close";
            // A defect inside the document leaves its state unknown: report it and stop.
            let mut result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| science.execute(&job))) {
                Ok(result) => result,
                Err(panic) => {
                    let reason = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()));
                    let _ = worker_proxy.send_event(AppEvent::WorkerError(format!("Scientific worker failed: {}", reason.unwrap_or_default())));
                    break;
                }
            };
            // A presentation waits for what the window accepted of it (sent as soon as the window
            // has decided, before it shows anything); a job that presented nothing waits for nothing.
            let decision = science.awaits_decision().then(|| { let (feedback, decision) = mpsc::channel(); result.decision = Some(feedback); decision });
            let delivered=worker_proxy.send_event(AppEvent::Completed(result)).is_ok();
            if let Some(decision) = decision {
                science.finish_presentation(if delivered { decision.recv().unwrap_or_default() } else { science::PresentationDecision::default() });
            }
            if !delivered || closing {break;}
        }
    })?;
    let mut worker = Some(worker);
    let (context, setup) = window_setup(headless)?;
    // Browser sharing serves the same page, read-only, to the lab network (off until Start sharing).
    let share_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    let share = share::Share::new(setup.ui_root.clone(), move || { if let Ok(proxy) = share_proxy.lock() { let _ = proxy.send_event(AppEvent::ShareChanged); } });
    // v2's experiment entry opens Devices@Zou lab; the other windows follow it.
    let mut windows = windows::Windows::new(context, setup, proxy.clone());
    windows.set_share(share.clone());
    // A standalone app's file, or experiment.exe's --open Figure, is opened once the first window's page is up.
    let mut opened = false;
    let mut initialized = false;
    let watch = runtime.watch_changes()?;
    let pending = watch.pending.clone();
    let watch_proxy = event_loop.create_proxy();
    let mut watch_listener = Some(std::thread::Builder::new().name("zlc-runtime-watch".into()).spawn(move || {
        while watch.wait().is_ok() {
            if watch_proxy.send_event(AppEvent::RuntimeChanged).is_err() { break; }
        }
    })?);
    // The live document as every page is told it; a reply rides only on the message that answers (reply.rs).
    let mut accepted = json!({"type":"state", "document":{"path":"", "title":"Figure Viewer"}, "panels":[]});
    // The live document's panel rows as its last accepted job answered them, before they were decorated.
    let mut answered_rows = Value::Null;
    // The sections of the live board's last answer (present::replace_answer).
    let mut answered_sections: BTreeSet<String> = BTreeSet::new();
    // What the windows are yet to be told, and when (present.rs).
    let mut presentation = present::Presentation::default();
    let mut queue: VecDeque<Value> = VecDeque::new();
    // show_window requests answered once their windows are on screen (windows.rs `showing`).
    let mut shows: Vec<(windows::Kind, Value)> = Vec::new();
    // The request of the job the worker is at.
    let mut active: Option<Value> = None;
    let mut closing = false;
    // Closing, in order and each off the window's turn, which goes on answering meanwhile: the document's
    // close (the worker's last job) and the board's SAFE close (PulseHost::shutdown), then the plugins'.
    let (mut document_closed, mut plugins_closing) = (false, false);
    // Why the worker is no more.
    let mut worker_failed: Option<String> = None;
    // Who began the close (the journal's `app ended` says it): a window's ×, the operator's Close, a client's close_experiment.
    let mut closed_by: Option<String> = None;
    let mut sequence = 0u64;
    let mut ticket = 0u64;
    let mut bindings = panels::Panels::new();
    // The live board's display cadence: each panel's update interval.
    let mut cadence = cadence::Cadence::default();
    // Whether the worker's last job was the live board's data: a waiting pointer goes next.
    let mut board_last = false;
    let beat = { let proxy = event_loop.create_proxy(); cadence::Waker::new(move || { let _ = proxy.send_event(AppEvent::Beat); })? };
    // The Figure Viewer's own document (v2's FigureViewer window): an opened
    // archive's panels and their accepted state; the live board runs beside it.
    let mut viewers: BTreeMap<u32, Viewer> = BTreeMap::new();
    let mut next_viewer: u32 = 1;
    // The first window: Devices@ (the others follow it), or a standalone app's one window.
    let standalone = mode != Mode::Experiment;
    match &mode {
        Mode::Experiment => windows.make(&windows::Kind::Devices, &event_loop, true)?,
        Mode::FigureViewer(path) => {
            viewers.insert(next_viewer, Viewer::new(next_viewer));
            windows.make(&windows::Kind::FigureViewer(next_viewer), &event_loop, true)?;
            // Its file is read while the page loads; only the drawing waits for the page.
            if let Some(path) = path { queue.push_back(json!({"id":0,"action":"open","path":path,"_document":next_viewer})); }
            next_viewer += 1;
        }
        Mode::PulseEditor(_) => windows.make(&windows::Kind::PulseEditor, &event_loop, true)?,
    }
    // The operator agreed to discard the Pulse Editor's drafts: its close goes ahead.
    let mut discard_pulse = false;
    // What Stop all drives safe: the pulse board and every open device's outputs.
    let safe_actions = zlc_core::control::SafeActions::new();
    accepted["share"] = share.state();
    // What AI clients may do, what one last changed, and the ZLC that LabTwin's robots have: for the operator (Devices window).
    accepted["clients"] = json!({"operate": clients_operate.load(Ordering::Acquire), "last": null, "labtwin": labtwin::state()});
    // Device plugins run in their own processes; the core holds no interpreter.
    // Their Python is the checkout's science environment (ZLC_PLUGIN_PYTHON overrides),
    // its environment set by the host: started from Explorer, nothing else is needed.
    // Devices@ lists the plugin types: discovery runs beside its window (from the
    // catalogue kept for these sources and this environment, else Python). A Figure Viewer
    // offers the pure processors from it. Nothing else is started ahead: a plugin process
    // starts when its device or node opens.
    let science_src = zlc_core::checkout::path("science/src");
    // The pulse board's commands a run gives are answered where they arrive, before the window hears of them.
    let pulse_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    let pulse_post: pulse_host::Post = Arc::new(move |event| { if let Ok(proxy) = pulse_proxy.lock() { let _ = proxy.send_event(AppEvent::Pulse(event)); } });
    let pulse_desk = pulse_host::PulseDesk::new(pulse_post.clone());
    let heard = pulse_desk.clone();
    let plugin_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    let plugins = zlc_plugin_host::HostConfig::from_env(science_src).map(|mut config| {
        // Further plugin packages beside zlc_atom (a site's own): "package=source root;...".
        for entry in std::env::var("ZLC_PLUGIN_PACKAGES").unwrap_or_default().split(';').filter(|entry| !entry.is_empty()) {
            if let Some((package, root)) = entry.split_once('=') { config.packages.push(package.into()); config.python_path.push(root.into()); }
        }
        config
    }).and_then(|config| zlc_plugin_host::PluginHost::new(
        config, runtime.clone(), safe_actions.clone(), move |event| {
            let Some(event) = heard.hears(event) else { return };
            if let Ok(proxy) = plugin_proxy.lock() { let _ = proxy.send_event(AppEvent::Plugin(event)); }
        })).and_then(|host| { plugin_services::install(&host)?; Ok(host) });
    match &plugins {
        Ok(host) if !matches!(mode, Mode::PulseEditor(_)) => {
            let (warming, ready) = (host.clone(), std::sync::Mutex::new(event_loop.create_proxy()));
            std::thread::Builder::new().name("zlc-plugin-warm".into()).spawn(move || {
                let discovery = trace::span("startup.discovery", || json!({}));
                if let Err(error) = warming.catalog() { eprintln!("{}", json!({"type":"plugin-error","error":error})); }
                drop(discovery);
                if let Ok(proxy) = ready.lock() { let _ = proxy.send_event(AppEvent::CatalogReady); }
            })?;
        }
        Ok(_) => {}
        Err(error) => eprintln!("{}", json!({"type":"plugin-error","error":error})),
    }
    // The application composition (devices, logic, runs, board), driving the
    // plugin host through workbench_host::Builtin.
    let (reply_proxy, core_proxy) = (std::sync::Mutex::new(event_loop.create_proxy()), std::sync::Mutex::new(event_loop.create_proxy()));
    let core_calls: Arc<dyn Fn(remote::RemoteCall) -> Result<(), String> + Send + Sync> = Arc::new(move |call| core_proxy.lock().map_err(|_| "instrument closing".to_owned())?
        .send_event(AppEvent::Remote(call)).map_err(|_| "the instrument window has closed".to_owned()));
    let builtin = workbench_host::Builtin::new(plugins.as_ref().ok().cloned(), Arc::new(move |event| {
        if let Ok(proxy) = reply_proxy.lock() { let _ = proxy.send_event(AppEvent::Workbench(event)); }
    }), core_calls.clone());
    // No science environment: the Device Manager says so for every plugin family.
    if let Err(error) = &plugins { builtin.host_missing(error.clone()); }
    // Each open SLM Editor's pictures, drawn off the window's turn.
    let slm_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    let mut slm = slm_host::SlmHost::new(Arc::new(move |drawn| { if let Ok(proxy) = slm_proxy.lock() { let _ = proxy.send_event(AppEvent::Slm(drawn)); } }));
    // Every other device editor's window state: its device's last notice, given to its page when it is up.
    let mut editors: BTreeMap<windows::Kind, Value> = BTreeMap::new();
    let native_proxy = event_loop.create_proxy();
    builtin.set_native(pulse_host::device_descriptors(), std::rc::Rc::new(move |request| { let _ = native_proxy.send_event(AppEvent::Native(request)); }));
    // This computer on the bench fabric: what the fabric does with a device goes in its log.
    let bench_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    builtin.set_bench(bench::Bench::new(Arc::new(move |instance, line| if let Ok(proxy) = bench_proxy.lock() {
        let _ = proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Log { instance: instance.to_owned(), line: line.to_owned() }));
    })));
    let poll_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    std::thread::Builder::new().name("zlc-pulse-poll".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if poll_proxy.lock().map_err(|_| ()).and_then(|proxy| proxy.send_event(AppEvent::PulsePoll).map_err(|_| ())).is_err() { break; }
    })?;
    // v2 Workspace.default: --workspace or ZLC_WORKSPACE, else the checkout's own untracked
    // <checkout>/workspace (.gitignore), made on demand with each kind's folder.
    let mut workbench = zlc_workbench::Workbench::new(&workspace_root.unwrap_or_else(|| zlc_core::checkout::path("workspace")), Box::new(builtin.clone()))?;
    // The pulse board and the Pulse Editor; the sequencer device types are native.
    let mut pulse = pulse_host::PulseHost::new(pulse_desk, pulse_post, safe_actions.clone(), plugins.as_ref().ok().cloned(), &workbench.workspace().pulses());
    pulse.users = workbench.device_users();
    // A pulse document chosen as a node's workspace resource resolves to its
    // description (PULSE_V3 `pulse_describe`), read by the one pulse codec.
    workbench.add_resource_resolver(pulse_host::PULSE_CONTRACT, Arc::new(|path| zlc_pulse::run::describe_document(path).map_err(|error| error.to_string())
        .and_then(|description| serde_json::from_str(&description.compact_text()).map_err(|error| error.to_string()))));
    // A diagnostics archive carries the Subpulses a pulse names, and the pulses the board played and holds.
    workbench.add_resource_names(pulse_host::PULSE_CONTRACT, Arc::new(pulse_host::named_by_pulse));
    let desk = pulse.desk.clone();
    workbench.set_diagnostic_documents(Arc::new(move || desk.diagnostic_documents()));
    if let Some(missing) = zlc_workbench::COMMANDS.iter().find(|name| zlc_bus::catalog::find(name).is_none()) {
        return Err(format!("Workbench command {missing} is not in the catalogue").into());
    }
    let mut pending_targets: std::collections::BTreeMap<String, Value> = Default::default();
    // Whether it is closing: a client that asks only what runs here is told so.
    let ending: Arc<std::sync::atomic::AtomicBool> = Default::default();
    presentation.mark(present::Owner::Workbench);
    let remote_proxy = std::sync::Mutex::new(event_loop.create_proxy());
    let root = workbench.workspace().root.clone();
    let kind = match mode { Mode::Experiment => zlc_bus::door::Kind::Experiment, Mode::FigureViewer(_) => zlc_bus::door::Kind::FigureViewer, Mode::PulseEditor(_) => zlc_bus::door::Kind::PulseEditor };
    remote::open_door(kind, move |call| remote_proxy.lock().map_err(|_| "instrument closing".to_owned())?
        .send_event(AppEvent::Remote(call)).map_err(|_| "the instrument window has closed".to_owned()), clients_operate.clone(), ending.clone(), root.clone())?;
    let self_proxy = event_loop.create_proxy();
    let mut remote_pending = remote::Asked::default();
    // What clients have asked that is still to be taken up.
    let mut early: Vec<remote::Early> = Vec::new();
    // The plugin types are known, or never will be (no plugin host, a Pulse Editor alone).
    let mut types_known = plugins.is_err() || matches!(mode, Mode::PulseEditor(_));
    let mut waiters: Vec<remote::Waiter> = Vec::new();
    // The point reviews open, by node: the request each is of.
    let mut reviews: BTreeMap<String, String> = Default::default();
    let mut drawn: BTreeMap<String, Drawn> = Default::default();
    let mut next_remote = remote::FIRST_REMOTE_REQUEST;
    // Whoever started it and reads its output knows it is up.
    println!("{}", json!({"type": "started", "pid": std::process::id()}));
    event_loop.run(move |event, target, flow| {
        *flow = ControlFlow::Wait;
        // Whose command this turn is at: an error on the way is its answer. What else will not be done, and why.
        let mut asked = match &event {
            Event::UserEvent(AppEvent::Command { command, .. }) => command["id"].clone(),
            Event::UserEvent(AppEvent::Completed(completion)) => json!(completion.request),
            _ => Value::Null,
        };
        let mut undone: Vec<(u64, String)> = Vec::new();
        // What this turn of the loop handles: the journal's count of the loop's use names its longest turn
        // by it (resources.rs), and so does the opt-in timing (ZLC_V3_TRACE), one span per turn.
        let handles: std::borrow::Cow<'static, str> = match &event {
            Event::UserEvent(AppEvent::Command { command, .. }) => command["action"].as_str().unwrap_or("command").to_owned().into(),
            Event::UserEvent(AppEvent::Completed(_)) => "completed".into(),
            Event::UserEvent(AppEvent::Pulse(_)) => "pulse-event".into(),
            Event::UserEvent(AppEvent::Plugin(_) | AppEvent::Workbench(_)) => "workbench-event".into(),
            Event::UserEvent(AppEvent::RuntimeChanged) => "runtime".into(),
            Event::UserEvent(AppEvent::Answered { .. }) => "dialog".into(),
            Event::UserEvent(_) => "other".into(),
            Event::MainEventsCleared => "present".into(),
            _ => "window".into(),
        };
        // A presentation beat (present.rs): every event sent has been handled (the loop is about to wait), or the beat's wake.
        let beat_turn = matches!(&event, Event::MainEventsCleared | Event::UserEvent(AppEvent::Beat));
        let _turn = trace::span("ui.turn", || json!({"event": handles}));
        let _busy = resources::turn(handles);
        let result = (|| -> Result<(), String> {
            match event {
                Event::WindowEvent { window_id, event: WindowEvent::CloseRequested, .. } => {
                    if let Some(kind) = windows.kind_of(window_id) { let _ = self_proxy.send_event(AppEvent::CloseWindow(kind)); }
                }
                // LabTwin's list is written by others too: the operator who comes to the Devices window is shown it as it stands.
                Event::WindowEvent { window_id, event: WindowEvent::Focused(true), .. } if windows.kind_of(window_id) == Some(windows::Kind::Devices) => {
                    let listed = labtwin::state();
                    if accepted["clients"]["labtwin"] != listed { accepted["clients"]["labtwin"] = listed; presentation.mark(present::Owner::Live); }
                }
                Event::UserEvent(AppEvent::CloseWindow(kind)) => {
                    let window = kind.title();
                    match Some(kind) {
                        // A viewer's window takes its document with it (v2: one Figure, one window).
                        Some(kind @ windows::Kind::FigureViewer(_)) => {
                            windows.close(&kind);
                            let windows::Kind::FigureViewer(number) = kind else { unreachable!() };
                            if let Some(viewer) = viewers.get_mut(&number) {
                                viewer.closing = true;
                                viewer.close_logic(number, &runtime);
                                remote::viewer_gone(&mut remote_pending, number, false);
                                for panel in panel_ids(&viewer.state) { queue.push_back(json!({"id":0,"action":"close_panel","panel":panel,"_document":number})); }
                                queue.push_back(json!({"id":0,"action":"drop_document","_document":number}));
                            }
                            // A standalone viewer's application ends with its last window, as v2's QApplication did.
                            if !standalone || windows.any_visible() { return Ok(()); }
                        }
                        // The Pulse Editor is a device's control: closing hides it (v2 hide_on_close).
                        Some(windows::Kind::PulseEditor) if !standalone => { windows.hide(&windows::Kind::PulseEditor); return Ok(()); }
                        // Standalone (v2 apps/pulse_editor.py): its close asks about each unsaved draft first.
                        Some(windows::Kind::PulseEditor) => {
                            let unsaved = pulse_unsaved(&pulse.state());
                            if !unsaved.is_empty() && !discard_pulse {
                                return windows.send_to(&windows::Kind::PulseEditor, &json!({"type": "close_requested", "unsaved": unsaved}));
                            }
                            discard_pulse = false;
                            windows.hide(&windows::Kind::PulseEditor);
                            // The application ends with its last window, as v2's QApplication did.
                            if windows.any_visible() { return Ok(()); }
                        }
                        // A device's control hides (v2 hide_on_close); its log is over (v2 retires it).
                        Some(kind @ windows::Kind::Control(_)) => { windows.hide(&kind); return Ok(()); }
                        Some(kind @ windows::Kind::Log(_)) => { windows.close(&kind); return Ok(()); }
                        // Closing a device's editor ends it (v2's SLM Editor: its window closed for good, the draft with it).
                        Some(windows::Kind::Editor(editor, device)) => {
                            let kind = windows::Kind::Editor(editor, device.clone());
                            windows.close(&kind);
                            if editor == windows::Editor::Slm { slm.forget(&device); }
                            editors.remove(&kind);
                            if workbench.device_has(&device, "editor_close") {
                                let _ = self_proxy.send_event(AppEvent::Command { window: None, command: json!({"id": 0, "action": "device_command", "device": device, "command": "editor_close"}) });
                            }
                            return Ok(());
                        }
                        // Closing a review rejects it, as v2's dialog did: the run is told Stop, and its review goes with its request.
                        Some(windows::Kind::Review(node)) => {
                            if let Some(request) = reviews.get(&node) {
                                let _ = self_proxy.send_event(AppEvent::Command { window: None, command: json!({"id": 0, "action": "answer_request", "node": node, "request": request, "response": null}) });
                            }
                            return Ok(());
                        }
                        // Devices and TaskConsole close the experiment (v2 close guards).
                        _ => {}
                    }
                    let _ = self_proxy.send_event(AppEvent::Close(format!("{window} window closed")));
                }
                Event::UserEvent(AppEvent::Close(by)) => {
                    closed_by.get_or_insert(by);
                    if worker_failed.is_some() { *flow = ControlFlow::Exit; return Ok(()); }
                    if !closing {
                        closing = true;
                        ending.store(true, Ordering::Release);
                        builtin.stop_all();
                        undone.extend(given_up(&mut queue, &mut viewers).into_iter().chain(pulse.shutdown()).map(|request| (request, CLOSING.to_owned())));
                        queue.push_back(json!({"id":0,"action":"close"}));
                    }
                }
                Event::UserEvent(AppEvent::Command { window: from, mut command }) if !closing => {
                    let action = command["action"].as_str().ok_or("Command has no action")?.to_owned();
                    if action == "journal" {
                        // What a window says of itself (ui/src/journal.ts): the operator's clicks and keys, its popups, its errors.
                        for line in command["lines"].as_array().into_iter().flatten() {
                            if let (Some(us), Some(event)) = (line["us"].as_u64(), line["ev"].as_str()) {
                                let mut facts = line["facts"].clone();
                                if facts.is_object() { facts["window"] = json!(from.as_ref().map(|kind| format!("{kind:?}"))); }
                                zlc_core::journal::note_at(us, "ui", event, facts);
                            }
                        }
                        return Ok(());
                    }
                    // Every command a window or a client sends, but the ones sent at display cadence (a board's sync, a pointer's
                    // moves, a page's own mappings): those are read from what they led to.
                    let read = zlc_bus::catalog::find(&action).is_some_and(|spec| spec.read_only);
                    if !read && !matches!(action.as_str(), "sync_panels"|"pointer"|"map_ready"|"frame_consumed"|"mappings_released"|"describe"|"ready") {
                        zlc_core::journal::note_with("app", "action", || json!({"action": action, "window": from.as_ref().map(|kind| format!("{kind:?}")), "command": command}));
                        let of = ["node", "device", "panel", "document", "path"].iter().find_map(|key| command[*key].as_str());
                        remote::changes(&mut remote_pending, &command, json!({"client": command["_origin"], "command": action, "of": of}));
                    }
                    if matches!(action.as_str(), "map_ready"|"frame_consumed"|"mappings_released") {
                        // A page's own mappings: they are its window's.
                        return match &from { Some(kind) => windows.acknowledge(kind, &command), None => Ok(()) };
                    }
                    if action == "frontend_error" {
                        let error = format!("Frontend: {}", command["error"].as_str().unwrap_or("unknown presentation error"));
                        eprintln!("{}",json!({"type":"frontend-error","error":error}));
                        // Do not echo the state which failed to reconcile: that
                        // would turn one view error into an IPC feedback loop.
                        return match &from { Some(kind) => windows.send_to(kind, &json!({"type":"error","request":command["id"],"error":error})), None => Ok(()) };
                    }
                    if action == "pointer" && command["panel"] == pulse_host::PREVIEW_PANEL {
                        // The Pulse Editor's preview is the pulse host's plot, not a board panel.
                        pulse.pointer(command);
                        return Ok(());
                    }
                    if action == "pointer" && command["panel"].as_str().and_then(slm_host::device_of).is_some() {
                        // An SLM Editor's plots are its own document's.
                        slm.pointer(command);
                        return Ok(());
                    }
                    if action == "pointer" && !shows_panel(&accepted, &viewers, &command["panel"]) {
                        // The page can cancel a captured pointer while removing
                        // its retired panel. That cancellation has no new owner.
                        return Ok(());
                    }
                    // Every catalogue action is validated the same way whoever sent it
                    // (a read-only endpoint already refused a remote change).
                    let origin = remote::take_origin(&mut command);
                    if let Some(spec) = zlc_bus::catalog::find(&action) {
                        spec.validate(&remote::parameters(&command)).map_err(|error| format!("Invalid {action}: {error}"))?;
                    } else if !origin.is_operator() {
                        return Err(format!("{action} is not a command remote clients can send"));
                    }
                    // An SLM Editor's window speaks of its picture and its file dialogs;
                    // the device hears its own editor_* command, as from anyone (device_command).
                    let (action, mut command) = match action.as_str() {
                        "slm_paint" => { crate::trace::point("slm.paint", || json!({"id": command["id"]})); ("device_command".to_owned(), slm.paint(&command)?) }
                        "slm_file" => {
                            let device = command["device"].as_str().ok_or("Name the SLM")?.to_owned();
                            let file = command["file"].as_str().ok_or("Name the file action")?.to_owned();
                            let spec = slm.file(&device, &file).ok_or_else(|| format!("{device}'s SLM Editor has no file action {file}"))?;
                            let Some(path) = command["path"].as_str().map(str::to_owned) else {
                                // v2 SlmEditor._choose: its caption and filter, offered in the workspace's data.
                                let data = workbench.workspace().data();
                                let spec = dialog::Spec::file(spec["title"].as_str().unwrap_or(""), spec["filter"].as_str().unwrap_or(""),
                                                              spec["save"] == true, data.join(spec["name"].as_str().unwrap_or("")), data);
                                return windows.ask(spec, dialog::Ask::new(from, command), origin.is_operator());
                            };
                            ("device_command".to_owned(), json!({"id": command["id"], "action": "device_command", "device": device, "command": format!("editor_{file}"), "arguments": {"path": path}}))
                        }
                        _ => (action, command),
                    };
                    if action == "close_window" {
                        // One window, as its × closes it (MCP addresses it by name).
                        let kind = windows::Kind::named(&command["window"])?;
                        if windows.get(&kind).is_none() || !listed(&kind, &viewers) { return Err(format!("The window {} is not open", kind.key())); }
                        // One that is the program's own closes with it, by the command that asks about what is unsaved.
                        if matches!(kind, windows::Kind::Devices | windows::Kind::TaskConsole) || standalone && kind == windows::Kind::PulseEditor {
                            return Err(format!("The window {} closes with the program: close_experiment does", kind.key()));
                        }
                        self_proxy.send_event(AppEvent::CloseWindow(kind)).map_err(|_| "event loop closed".to_owned())?;
                        let state = json!({"type":"state", "request": command["id"], "error": null, "result": {"closed": command["window"]}});
                        remote::settle(&state, &mut remote_pending);
                        return windows.send(&state);
                    }
                    if action == "close_pulse_editor" && origin.is_operator() {
                        // The page asked about each unsaved draft and the operator chose Discard.
                        discard_pulse = true;
                        return self_proxy.send_event(AppEvent::CloseWindow(windows::Kind::PulseEditor)).map_err(|_| "event loop closed".to_owned());
                    }
                    if action == "stop_all" {
                        let mut host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted,
                            queue: &mut queue, targets: &mut pending_targets };
                        let request = command["id"].as_u64().unwrap_or(0);
                        workbench.stop_everything(&origin, request, &mut host);
                        workbench_host::deliver(&mut workbench, &builtin, &mut host);
                        // Every output is asked at once, off this turn; the command is answered when each has answered.
                        accepted["stop_all"] = json!({"state": "making_safe"});
                        presentation.mark(present::Owner::Workbench);
                        let proxy = self_proxy.clone();
                        safe_actions.make_safe_then(move |failures| { let _ = proxy.send_event(AppEvent::MadeSafe { request, failures }); });
                        return Ok(());
                    }
                    if action == "let_clients_operate" {
                        // The operator's alone: no client is offered it (the catalogue has none).
                        let operate = command["operate"] == true;
                        clients_operate.store(operate, Ordering::Release);
                        accepted["clients"]["operate"] = json!(operate);
                        presentation.reply(Reply::to(&command["id"], Ok(Value::Null)));
                        return Ok(());
                    }
                    if action == "register_with_labtwin" {
                        // The operator's alone, as the switch is.
                        let outcome = labtwin::register(command["registered"] == true);
                        accepted["clients"]["labtwin"] = labtwin::state();
                        presentation.reply(Reply::to(&command["id"], outcome.map(|()| Value::Null)));
                        return Ok(());
                    }
                    if matches!(action.as_str(), "share_start" | "share_stop" | "share_decide") {
                        // Browser sharing: the window's state and pictures to approved browsers.
                        let outcome = match action.as_str() {
                            "share_start" => {
                                let mut state = accepted.clone();
                                state["pulse"] = pulse.state();
                                let fronts = drawn.iter().filter_map(|(panel, drawn)| accepted["panels"].as_array()
                                    .and_then(|rows| rows.iter().find(|row| row["id"] == panel.as_str()))
                                    .and_then(|row| Some((panel.clone(), row["frame"]["sequence"].as_u64()?, drawn.front.clone()?)))).collect();
                                share.start(&state, fronts)
                            }
                            "share_stop" => { share.stop(); Ok(()) }
                            _ => share.decide(command["client"].as_str().unwrap_or(""), command["allow"].as_bool().unwrap_or(false)),
                        };
                        accepted["share"] = share.state();
                        presentation.reply(Reply::to(&command["id"], outcome.map(|_| Value::Null)));
                        return Ok(());
                    }
                    if action == "show_window" {
                        if windows.headless() { return Err(windows::NO_WINDOWS.into()); }
                        let kind = windows::Kind::named(&command["window"])?;
                        match &kind {
                            // A review window is its run's request's: it opens with it, never on its own.
                            windows::Kind::Review(node) if windows.get(&kind).is_none() => return Err(format!("{node} has no open point review")),
                            windows::Kind::Control(device) | windows::Kind::Log(device) | windows::Kind::Editor(_, device) if !live_device(&accepted, device) => {
                                return Err(format!("No open device {device:?}"));
                            }
                            windows::Kind::FigureViewer(_) if !listed(&kind, &viewers) => return Err(format!("No Figure Viewer {} (open a Figure to make one)", kind.key())),
                            // A window just made comes on screen once its page has drawn its first whole state
                            // (a control: its device's fields read, in the units it shows them in).
                            _ => windows.show(&kind, target)?,
                        }
                        // TaskConsole's Monitor or Logic page (v2 view.monitor / view.logic): the page switches its tab.
                        if let Some(page) = command["page"].as_str() {
                            if kind != windows::Kind::TaskConsole || !matches!(page, "monitor" | "logic") { return Err("page is monitor or logic, of task-console".into()); }
                            windows.send_to(&kind, &json!({"type": "page", "page": page}))?;
                        }
                        // A window just made is answered once it is on screen (its page has drawn its first whole state),
                        // or once it is gone or hidden again first: the answer never says a window is shown that is not.
                        if windows.showing(&kind) == windows::Showing::Drawing { shows.push((kind, command["id"].clone())); return Ok(()); }
                        let mut state = json!({"type":"state", "request": command["id"], "result": {"windows": listed_windows(&windows, &viewers)}});
                        state["error"] = Value::Null;
                        remote::settle(&state, &mut remote_pending);
                        return windows.send(&state);
                    }
                    if matches!(action.as_str(), "choose_file" | "choose_folder") {
                        // A path field's Browse… (v2 FluentPathEdit): this window's own dialog; MCP names paths itself.
                        // `folder` is the field's kind's folder (a resource's collection, the workspace for a folder
                        // field): a relative start names a path in it, the dialog opens there when the start is gone,
                        // and a path picked inside it comes back relative to it, so the draft moves with the workspace.
                        // Without one a relative start is from the workspace, and the dialog's own folder is data
                        // for a node's file (an artifact input, a calibration), today's for Panel Edit's folder.
                        let workspace = workbench.workspace();
                        let file = action == "choose_file";
                        let folder = command["folder"].as_str().filter(|folder| !folder.is_empty()).map(|folder| workspace.resolve(folder));
                        let home = folder.clone().unwrap_or_else(|| if file { workspace.data() } else { workspace.today() });
                        let start = command["start"].as_str().map(str::trim).filter(|path| !path.is_empty())
                            .map_or_else(PathBuf::new, |path| folder.as_ref().map_or_else(|| workspace.resolve(path), |folder| folder.join(path)));
                        let Some(path) = command["path"].as_str() else {
                            let title = command["title"].as_str().unwrap_or("").to_owned();
                            // `save`: a file to write (a device editor's Export…), the Save dialog asking before it overwrites one.
                            let filter = command["filter"].as_str().unwrap_or("").to_owned();
                            let choose = if !file { dialog::Choose::Folder } else if command["save"] == true { dialog::Choose::Save(filter) } else { dialog::Choose::Open(filter) };
                            return windows.ask(dialog::Spec { choose, title, start, home }, dialog::Ask::new(from, command), origin.is_operator());
                        };
                        let chosen = folder.as_ref().and_then(|folder| std::path::Path::new(path).strip_prefix(folder).ok())
                            .filter(|inside| !inside.as_os_str().is_empty()).map_or_else(|| path.to_owned(), |inside| inside.display().to_string());
                        // Only the asking window is told: the reply carries no section of anyone's.
                        let state = json!({"type": "state", "request": command["id"], "error": null, "result": {"path": chosen}});
                        return windows.send(&state);
                    }
                    if action == "save_image" {
                        // Save image… (v2 save_screenshot): the page as it is on screen, in the file the operator picks.
                        let request = command["id"].as_u64().unwrap_or(0);
                        let shown = command["window"].as_str().and_then(windows::Kind::parse).or(from.clone()).unwrap_or(windows::Kind::TaskConsole);
                        let path = match command["path"].as_str() {
                            // A name's own dots stay ("scan_1.5us"): a name not ending in .png gets it added.
                            Some(path) if path.to_ascii_lowercase().ends_with(".png") => PathBuf::from(path),
                            Some(path) => PathBuf::from(format!("{path}.png")),
                            None => {
                                let spec = dialog::Spec::file("Save screenshot", "PNG images (*.png)", true,
                                                              workbench.workspace().today().join("screenshot.png"), workbench.workspace().data());
                                return windows.ask(spec, dialog::Ask::new(from, command), origin.is_operator());
                            }
                        };
                        let saved = self_proxy.clone();
                        return windows.capture(&shown, move |png| {
                            let result = png.and_then(|png| write_image(&path, &png));
                            let _ = saved.send_event(AppEvent::ImageSaved { request, result });
                        });
                    }
                    if action == "read_record" {
                        // A record tab was looked at: its Figure goes on working while it is read.
                        let Some(&windows::Kind::FigureViewer(document)) = from.as_ref() else { return Err("A Figure's record is read in its Figure Viewer".into()) };
                        let viewer = viewers.get_mut(&document).ok_or_else(|| format!("FigureViewer {document} is not open"))?;
                        if let Some(archive) = viewer.archive.clone().filter(|archive| viewer.state["document"]["path"] == archive.path()) {
                            let read = self_proxy.clone();
                            archive.read_record(move |saved| { let _ = read.send_event(AppEvent::RecordRead { document, saved }); });
                            show_record(&mut viewer.state, &archive);
                        }
                        return viewer_message(&mut viewer.state, Reply::done(&command["id"]), |message| windows.send_to(&windows::Kind::FigureViewer(document), message));
                    }
                    if action == "open_recorded_pulse" {
                        // Of the Figure it is asked in, then of any other that is open.
                        let asking = match &from { Some(windows::Kind::FigureViewer(number)) => viewers.get(number), _ => None };
                        let figures: Vec<_> = asking.into_iter().chain(viewers.values()).filter_map(|viewer| Some(viewer.archive.as_ref()?.saved())).collect();
                        match archive::played(&figures, command["key"].as_str())? {
                            archive::Played::Pulse(played) => {
                                let request = command["id"].as_u64().unwrap_or(0);
                                let handled = pulse.open_recorded(played.tree.to_string(), command["discard_changes"] == true, origin.is_operator(), request);
                                pulse_answer(&mut presentation, request, handled);
                            }
                            // The record is read off this turn, and the command given again then.
                            archive::Played::Unread(record) => {
                                let (again, window, command) = (self_proxy.clone(), from.clone(), command.clone());
                                record.when_read(move || { let _ = again.send_event(AppEvent::Command { window, command }); });
                            }
                        }
                        return Ok(());
                    }
                    if action.starts_with("pulse_") {
                        // The Pulse Editor and the board: answered on this turn or by a lane later.
                        // The window asks where a file goes when its command does not say (v2: Save Pulse always asks).
                        if origin.is_operator() {
                            if let Some((title, filter, save, start, home)) = remote::parameters(&command).as_object().and_then(|args| pulse.editor.file_dialog(&action, args)) {
                                return windows.ask(dialog::Spec::file(title, filter, save, start, home), dialog::Ask::new(from, command), true);
                            }
                        }
                        let request = command["id"].as_u64().unwrap_or(0);
                        let claimant = pulse.apparatus_device().and_then(|device| workbench.device_claimant(&device));
                        let handled = pulse.command(&action, &command, origin.is_operator(), request, claimant);
                        pulse_answer(&mut presentation, request, handled);
                        return Ok(());
                    }
                    if let Some(why) = &worker_failed { return Err(worker_stopped(why)); }
                    // Who is named answers: a Figure Viewer's board and nodes are its own (v2 panel_only), kept with its document.
                    let of_viewer = viewer_for(&viewers, from.as_ref(), &command)?;
                    if let Some(number) = of_viewer.filter(|_| zlc_workbench::Workbench::handles(&action)) {
                        let viewer = viewers.get_mut(&number).expect("it is open");
                        if ["panel", "order"].iter().any(|named| !command[*named].is_null()) {
                            let result = viewer.board_command(&action, &command)?;
                            return viewer_message(&mut viewer.state, Reply::to(&command["id"], Ok(result)), |message| {
                                remote::settle(message, &mut remote_pending);
                                windows.send_to(&windows::Kind::FigureViewer(number), message)
                            });
                        }
                        if action == "add_node" || !command["node"].is_null() {
                            if viewer.logic.is_none() {
                                if zlc_workbench::Plugins::discovering(&builtin) { return Err("The plugin types are still being discovered".into()); }
                                let proxy = std::sync::Mutex::new(self_proxy.clone());
                                viewer.logic = Some(viewer_logic::Logic::new(plugins.as_ref().map_err(Clone::clone)?.clone(), &root, Arc::new(move |event| {
                                    if let Ok(proxy) = proxy.lock() { let _ = proxy.send_event(AppEvent::ViewerWorkbench { viewer: number, event }); }
                                }), core_calls.clone())?);
                            }
                            remote::in_viewer(&mut remote_pending, &command, number);
                            let (params, request) = (remote::parameters(&command), command["id"].as_u64().unwrap_or(0));
                            return viewer.logic_turn(number, &runtime, &queue, &mut windows, &mut remote_pending,
                                |logic, scope| logic.command(number, &action, &params, &origin, request, scope));
                        }
                    }
                    if zlc_workbench::Workbench::handles(&action) {
                        if let Some((title, filter, save, start, home)) = workbench.file_dialog(&action).filter(|_| command["path"].is_null()) {
                            let ask = dialog::Ask::new(from.clone(), command);
                            // The save dialog asked before replacing a file: it may replace one not read in full.
                            let ask = if action == "save_apparatus" { ask.marking("/replace_unread", json!(true)) } else { ask };
                            return windows.ask(dialog::Spec::file(title, filter, save, start, home), ask, origin.is_operator());
                        }
                        let request = command["id"].as_u64().unwrap_or(0);
                        let mut host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted,
                            queue: &mut queue, targets: &mut pending_targets };
                        workbench_host::run(&mut workbench, &builtin, &action, &remote::parameters(&command), &origin, request, &mut host);
                        if workbench.on_runtime(&mut host) { workbench_host::deliver(&mut workbench, &builtin, &mut host); }
                        tell_editor_claims(&mut pulse, &workbench);
                        presentation.mark(present::Owner::Pulse);
                        // What the sequencer states of itself (its trigger lanes, how often each rises in what it holds)
                        // reaches the workbench when it changes, as any device's facts do.
                        if let Some((instance, facts)) = pulse.device_facts() { let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Facts { instance, facts })); }
                        // A changed Overlay redraws the picture it is of, data or not.
                        if action == "set_panel_overlay" { pending.store(true, Ordering::Release); }
                        // What the panels publish, the worker is told with every job: with this one, whatever is drawn or not.
                        if action == "publish_panel_outputs" {
                            let told = json!({"id": remote::of_client(&command["id"]).unwrap_or(0), "action": "describe"});
                            remote::works(&mut remote_pending, &told);
                            queue.push_back(told);
                        }
                        // A device command handed to its device changes nothing here until the device
                        // answers (an SLM Editor's paint stroke is one): no state goes out for it now.
                        if !tell_replies(&mut workbench, &mut presentation) && action != "device_command" { presentation.mark(present::Owner::Workbench); }
                        return Ok(());
                    }
                    // The document a command of a Figure Viewer goes to. A Figure opened anywhere else opens in one of its own (v2).
                    let document = of_viewer.unwrap_or(0);
                    if action == "open" { if let Some(object) = command.as_object_mut() { object.remove("window"); } }
                    let in_viewer = of_viewer.is_some();
                    if in_viewer { command["_document"] = json!(document); }
                    if matches!(action.as_str(), "new_data" | "edit_data" | "data_editor" | "close_data_editor") {
                        // v2 FigureViewer's Edit data / New data: working copies of a Figure's
                        // datasets, edited in its own tabs, applied to preview panels, saved as Figures.
                        let viewer = viewers.get_mut(&document).filter(|_| in_viewer).ok_or("Data is edited in a Figure Viewer")?;
                        let mut effect = manual::Effect::None;
                        let mut focus = None;
                        match action.as_str() {
                            "new_data" => focus = Some(viewer.drafts.new_data()?.id.clone()),
                            "edit_data" => {
                                let signal = command["signal"].as_str().ok_or("Choose the data to edit")?.to_owned();
                                let archive = viewer.archive.clone();
                                let draft = viewer.drafts.edit(&signal, || {
                                    let archive = archive.as_ref().ok_or("This Figure Viewer has no Figure open")?;
                                    let item = archive.items().iter().find(|item| *item.signal == *signal).ok_or_else(|| format!("unknown editable Dataset {signal:?}"))?;
                                    Ok(manual::EditSource { snapshot: item.plane.clone(), name: archive.label(&signal).unwrap_or(&item.key).to_owned(),
                                        path: archive.path().to_owned(), dataset: item.key.clone(), recipe: Some(item.target.clone()), signal: signal.clone(),
                                        overlay: item.overlay.clone() })
                                })?;
                                draft.open = true;
                                focus = Some(draft.id.clone());
                            }
                            "data_editor" => {
                                let editor = command["editor"].as_str().ok_or("Name the data editor")?;
                                let draft = viewer.drafts.get_mut(editor).ok_or_else(|| format!("unknown data editor {editor:?}"))?;
                                effect = draft.intent(&command["intent"]);
                            }
                            _ => {
                                let editor = command["editor"].as_str().ok_or("Name the data editor")?.to_owned();
                                let discard = command["discard"].as_bool().unwrap_or(false);
                                let draft = viewer.drafts.get_mut(&editor).ok_or_else(|| format!("unknown data editor {editor:?}"))?;
                                // v2 close_data_editor: unsaved edits go only when the operator agreed.
                                if draft.dirty() && !discard { draft.warn("Save or discard this data working copy before closing"); }
                                else { effect = draft.close(); }
                            }
                        }
                        let mut close = Vec::new();
                        match effect {
                            manual::Effect::None => {}
                            manual::Effect::Apply(apply) => {
                                let editor = apply.editor.clone();
                                match apply_data(&runtime, viewer, *apply) {
                                    Ok(replaced) => close.extend(replaced),
                                    Err(error) => if let Some(draft) = viewer.drafts.get_mut(&editor) { draft.refused(error); },
                                }
                            }
                            manual::Effect::Discarded { panel, signal } => close.extend(discard_data(&runtime, viewer, panel, &signal)),
                            manual::Effect::Save { editor, panel, path, asked, overwrite, suggested } => {
                                // A named archive, or the one the Save dialog chose (asking, as it was chosen, before replacing it).
                                let Some(path) = path else {
                                    // Beside its source Figure, else in today's folder (as the viewer opens).
                                    let home = viewer_folder(workbench.workspace());
                                    let start = if std::path::Path::new(&suggested).parent().is_some_and(|folder| !folder.as_os_str().is_empty()) { PathBuf::from(&suggested) }
                                                else { home.join(&suggested) };
                                    // A cancelled Save as saved nothing, whatever an earlier save did.
                                    let ask = dialog::Ask::new(from.clone(), command).at("/intent/path").marking("/intent/asked", json!(true)).unanswered(json!({"saved": null}));
                                    return windows.ask(dialog::Spec::file("Save edited figure", "Saved figure archives (*.npz)", true, start, home), ask, origin.is_operator());
                                };
                                let applies = viewer.drafts.get_mut(&editor).map_or(0, |draft| draft.applies);
                                queue.push_back(manual::save_command(&command["id"], &panel, document, &path, asked, overwrite));
                                viewer.drafts.saving = Some((command["id"].as_u64().unwrap_or(0), editor, applies, path));
                                viewer.state["data"] = viewer.drafts.state();
                                return Ok(());
                            }
                        }
                        for panel in close { queue.push_back(json!({"id": 0, "action": "close_panel", "panel": panel, "_document": document})); }
                        viewer.drafts.list.retain(|draft| draft.open || draft.applied());
                        viewer.state["data"] = viewer.drafts.state();
                        viewer.state["data_focus"] = json!(focus);
                        // This answer saved nothing, whatever an earlier save did.
                        viewer.state["saved"] = Value::Null;
                        viewer_message(&mut viewer.state, Reply::done(&command["id"]), |message| windows.send_to(&windows::Kind::FigureViewer(document), message))?;
                        viewer.state["data_focus"] = Value::Null;
                        return Ok(());
                    }
                    if action == "add_panel" {
                        // v2 adds a blank panel; its signal is chosen in its Setting.
                        let signal = command["signal"].as_str().unwrap_or("");
                        let kind = command["kind"].as_str().ok_or("Choose a plot kind")?;
                        let panel = if in_viewer { viewers.get_mut(&document).expect("open").bindings.add(&runtime,signal,kind)? }
                            else {
                                let panel = bindings.add(&runtime,signal,kind)?;
                                workbench.panel_added(&panel);
                                if signal.is_empty() { workbench.console_note(format!("added {panel}; choose a signal in Setting")); }
                                // v2 update_panel_state: a panel given a signal says what it is doing.
                                else if runtime.signals().iter().any(|item| item.signal.as_ref() == signal && item.published) {
                                    workbench.console_panel_note(&panel, format!("{panel} is preparing {}", workbench.signal_label(signal)), "task");
                                } else { workbench.console_panel_note(&panel, format!("{} has not published yet; {panel} remains ready", workbench.signal_label(signal)), "warning"); }
                                panel
                            };
                        // A new grid starts with its cell the data's choice (v2 cell_kind "").
                        let start = workbench_host::automatic_cell(kind, Value::Null);
                        if start.is_object() {
                            match viewers.get_mut(&document).filter(|_| in_viewer) { Some(viewer) => { viewer.targets.insert(panel.clone(), start); } None => { pending_targets.insert(panel.clone(), start); } }
                        }
                        remote::makes(&mut remote_pending, &command, &panel);
                        command["panel"] = json!(panel);
                        command["action"] = json!("sync_panels");
                    }
                    if action == "configure" {
                        let panel = command["panel"].as_str().ok_or("Configuration has no panel")?.to_owned();
                        if !in_viewer && (command.get("binding").is_some() || command.get("semantic").is_some()) {
                            // An Edit's settings are its panel's: the panel's protection holds for both.
                            let subject = panel.strip_prefix(panels::EDIT_PREFIX).unwrap_or(&panel);
                            let signal = bindings.describe().into_iter().find(|(id, ..)| id == subject).map(|(_, signal, ..)| signal).unwrap_or_default();
                            if let Some(reason) = workbench.panel_frozen(&panel, &signal) { return Err(reason); }
                        }
                        // Its kind says what is read of the signal: one there is none of is refused with nothing changed.
                        if let Some(kind) = command["semantic"].get("kind").filter(|kind| !kind.as_str().and_then(workbench_host::plot_kind).is_some_and(|facts| facts.board)) {
                            return Err(format!("{kind} is no kind of panel (its form lists them)"));
                        }
                        let (set, shown) = match viewers.get_mut(&document) { Some(viewer) => (&mut viewer.bindings, &viewer.state), None => (&mut bindings, &accepted) };
                        if let Some(patch) = command.get("binding") {
                            // Each document shows its own data: an archive's, or the apparatus's.
                            if patch["signal"].as_str().is_some_and(|signal| !signal.is_empty() && archive::viewer_owned(signal) != in_viewer) {
                                return Err(if in_viewer { "A Figure Viewer panel shows the opened Figure's data" } else { "An opened Figure's data is shown in the Figure Viewer" }.into());
                            }
                            let before = set.describe().into_iter().find(|(id, ..)| *id == panel).map(|(_, signal, ..)| signal).unwrap_or_default();
                            set.configure(&runtime,&panel,patch)?;
                            // v2 update_panel_state: a panel given another signal says what it is doing.
                            if let Some(signal) = patch["signal"].as_str().filter(|signal| !in_viewer && !signal.is_empty() && *signal != before) {
                                let words = workbench.signal_label(signal);
                                if runtime.signals().iter().any(|item| item.signal.as_ref() == signal && item.published) { workbench.console_panel_note(&panel, format!("{panel} is preparing {words}"), "task"); }
                                else { workbench.console_panel_note(&panel, format!("{words} has not published yet; {panel} remains ready"), "warning"); }
                            }
                        }
                        if let Some(epoch) = set.epoch(&panel) {
                            if command["parameters"].get("window").is_some() { return Err("Use the panel input Window; it owns both retention and the scientific window".into()); }
                            let previous = shown["panels"].as_array().and_then(|panels|panels.iter().find(|item|item["id"]==panel.as_str()))
                                .and_then(|item|item["data_binding_epoch"].as_u64());
                            if command.get("binding").is_some() || previous != Some(epoch) || command["semantic"].get("kind").is_some() { command["action"] = json!("sync_panels"); }
                        }
                    }
                    if action == "close_panel" {
                        if let Some(panel) = command["panel"].as_str() {
                            if let Some(viewer) = viewers.get_mut(&document) {
                                viewer.bindings.remove(panel);
                                viewer.targets.remove(panel);
                                // A panel's Edit goes with it.
                                let edit = panels::edit_of(panel);
                                if viewer.bindings.remove(&edit) { queue.push_back(json!({"id": 0, "action": "close_panel", "panel": edit, "_document": document})); }
                            }
                            else {
                                bindings.remove(panel); workbench.panel_closed(panel); pending_targets.remove(panel);
                                // A panel's Edit goes with it.
                                let edit = panels::edit_of(panel);
                                if bindings.remove(&edit) { queue.push_back(json!({"id":0,"action":"close_panel","panel":edit})); }
                            }
                        }
                    }
                    if matches!(action.as_str(), "edit_panel" | "refresh_panel_edit") {
                        // v2 Panel Edit: the panel held still on one read; Refresh snapshot takes its newest.
                        let named = command["panel"].as_str().ok_or("Name the panel")?;
                        let panel = named.strip_prefix(panels::EDIT_PREFIX).unwrap_or(named).to_owned();
                        remote::makes(&mut remote_pending, &command, &panels::edit_of(&panel));
                        if in_viewer {
                            // v2 FigureViewer: a saved Figure's panel has the board's Edit page too (its own tab there).
                            let viewer = viewers.get_mut(&document).expect("open");
                            if !viewer.bindings.has(&panel) { return Err(format!("No panel {panel} on the board")); }
                            let edit = panels::edit_of(&panel);
                            let open = viewer.bindings.has(&edit);
                            if action == "refresh_panel_edit" && !open { return Err(format!("{panel} has no open Edit")); }
                            if !open || action == "refresh_panel_edit" {
                                viewer.bindings.freeze(&runtime, &panel, &viewer.state, &Default::default())?;
                                if let Some(target) = viewer.state["panels"].as_array().and_then(|rows| rows.iter().find(|row| row["id"] == panel.as_str())).map(|row| row["target"].clone()) {
                                    if !open { viewer.targets.insert(edit.clone(), target); }
                                }
                            }
                            command = json!({"id": command["id"], "action": "sync_panels", "_document": document});
                        }
                        else {
                            if !bindings.has(&panel) { return Err(format!("No panel {panel} on the board")); }
                            let edit = panels::edit_of(&panel);
                            let open = bindings.has(&edit);
                            if action == "refresh_panel_edit" && !open { return Err(format!("{panel} has no open Edit")); }
                            if !open || action == "refresh_panel_edit" {
                                bindings.freeze(&runtime, &panel, &accepted, &workbench.panel_overlays())?;
                                // It starts as its panel is set; from then on the two share every setting.
                                if let Some(target) = accepted["panels"].as_array().and_then(|rows| rows.iter().find(|row| row["id"] == panel.as_str())).map(|row| row["target"].clone()) {
                                    if !open { pending_targets.insert(edit.clone(), target); }
                                }
                            }
                            command = json!({"id": command["id"], "action": "sync_panels"});
                        }
                    }
                    if action == "open_point_review" {
                        // v2 PointReviewView's plot: the image a run's point-selection request
                        // names, held on its read, every candidate drawn (review-<node>, the window's).
                        let node = command["node"].as_str().ok_or("Name the node")?;
                        // Answered or over since it asked: there is nothing to open.
                        let Some(request) = accepted["logic"].as_array().and_then(|rows| rows.iter().find(|row| row["node_id"] == node))
                            .map(|row| row["run"]["request"].clone()).filter(|request| request["kind"] == "point-selection" && request["request"] == command["request"])
                            else { return Ok(()) };
                        // Its picture not drawn, it is reviewed by its list.
                        let (image, points) = (request["payload"]["output_name"].as_str().unwrap_or_default(), request["payload"]["points"].as_array());
                        let drawn = points.into_iter().flatten().map(|point| Some((point[0].as_str()?.to_owned(), point[1].as_str()?.to_owned(), point[2].as_f64()?, point[3].as_f64()?)))
                            .collect::<Option<Vec<_>>>().ok_or_else(|| "A review point is [id, label, x, y]".to_owned())
                            .and_then(|points| bindings.review(&runtime, node, &format!("@logic/{node}/{image}"), points)).map(|panel| {
                                // v2's review plot: an Image panel at the 4x4 preset.
                                pending_targets.insert(panel, json!({"semantic": {"kind": "image"}, "size": "4x4"}));
                            });
                        // v2's review window: a screen fit titled with the request's words.
                        let kind = windows::Kind::Review(node.to_owned());
                        windows.show(&kind, target)?;
                        windows.set_title(&kind, request["title"].as_str().filter(|title| !title.is_empty()).unwrap_or("Review"));
                        drawn?;
                        command = json!({"id": command["id"], "action": "sync_panels"});
                    }
                    if action == "close_point_review" {
                        // The review answered, or its request gone: its window and its panel go.
                        let node = command["node"].as_str().ok_or("Name the node")?.to_owned();
                        windows.close(&windows::Kind::Review(node.clone()));
                        let panel = panels::review_of(&node);
                        if !bindings.remove(&panel) { return Ok(()); }
                        pending_targets.remove(&panel);
                        command = json!({"id": command["id"], "action": "close_panel", "panel": panel});
                    }
                    if action == "point_review_state" {
                        // What the review marks -- excluded, selected -- drawn on its candidates.
                        let ids = |key: &str| command[key].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
                        let panel = command["panel"].as_str().ok_or("Name the review")?.to_owned();
                        bindings.mark_review(&panel, &ids("excluded"), &ids("selected"))?;
                        // Only the review's picture changes: its panel alone is drawn again.
                        command = json!({"id": command["id"], "action": "configure", "panel": panel});
                    }
                    if action == "open" && command.get("path").is_none() {
                        // v2 FigureViewer's path field: Browse… starts at the open Figure, else in today's folder.
                        let shown = match &from { Some(windows::Kind::FigureViewer(number)) => viewers.get(number).and_then(|viewer| viewer.state["document"]["path"].as_str()), _ => None };
                        let home = viewer_folder(workbench.workspace());
                        let start = shown.filter(|path| !path.is_empty()).map_or_else(|| home.clone(), PathBuf::from);
                        let spec = dialog::Spec { choose: dialog::Choose::Figure(crate::figure_file::FILTER.into()), title: "Open figure — choose data or its image preview".into(), start, home };
                        return windows.ask(spec, dialog::Ask::new(from, command), origin.is_operator());
                    }
                    // Coalesce only unsent pointer movement from the same panel.
                    // Press/release/configure/file operations keep exact order.
                    if action == "pointer" && command["event"] == "move" {
                        if let Some(last) = queue.back_mut().filter(|last| last["action"] == "pointer"
                            && last["event"] == "move" && last["panel"] == command["panel"]) {
                            *last = command;
                            return Ok(());
                        }
                    }
                    // A hover still waiting is stale once the pointer rests elsewhere: the newer takes its place.
                    if hovering(&command) {
                        if let Some(last) = queue.iter_mut().rev().find(|queued| queued["action"] == "pointer" && queued["panel"] == command["panel"])
                            .filter(|last| hovering(last)) {
                            *last = command;
                            return Ok(());
                        }
                    }
                    if action == "window_ready" {
                        // Its page has drawn its first whole state (or failed first): on screen if it was asked for.
                        if let Some(kind) = &from { windows.page_ready(kind); }
                        return Ok(());
                    }
                    if action == "fit_window" {
                        if let (Some(kind), Some(height)) = (&from, command["height"].as_f64().filter(|height| *height > 0.0)) { windows.fit(kind, command["width"].as_f64().unwrap_or(0.0), height); }
                        return Ok(());
                    }
                    if action == "ready" {
                        // A page is up: it is given everything it shows, its document draws at its device ratio.
                        let kind = from.clone().ok_or("ready comes from a window")?;
                        trace::point("window.ready", || json!({"window": kind.key()}));
                        let ratio = command["dpr"].as_f64().filter(|dpr| *dpr > 0.0);
                        match &kind {
                            windows::Kind::TaskConsole => { share.set_dpr(ratio.unwrap_or(1.0)); queue.push_back(json!({"id":0,"action":"ready","dpr":ratio})); }
                            windows::Kind::FigureViewer(number) => {
                                queue.push_back(json!({"id":0,"action":"ready","dpr":ratio,"_document":number}));
                            }
                            windows::Kind::PulseEditor => { pulse.dpr = ratio.unwrap_or(1.0); pulse.dispatch(); }
                            // A review draws the live document's panel at the Task Console's ratio.
                            windows::Kind::Devices | windows::Kind::Control(_) | windows::Kind::Log(_) | windows::Kind::Review(_) | windows::Kind::Installer => {}
                            // An SLM Editor draws its own document at its page's ratio; another editor draws nothing of the host's.
                            windows::Kind::Editor(windows::Editor::Slm, device) => slm.ready(device, ratio.unwrap_or(1.0)),
                            windows::Kind::Editor(..) => {}
                        }
                        windows.page_up(&kind)?;
                        // The live document at the end of this turn: the page holds nothing, and is told every section it reads.
                        presentation.now();
                        // Its title bar: the window's width and whether it is maximized.
                        if let Some(caption) = windows.caption(&kind) { windows.send_to(&kind, &caption)?; }
                        if let Some(message) = editors.get(&kind) { windows.send_to(&kind, message)?; }
                        if let windows::Kind::Editor(windows::Editor::Slm, device) = &kind {
                            windows.send_to(&kind, &slm.message(device))?;
                            for (panel, sequence, front) in slm.fronts(device) { windows.submit(panel, sequence, front)?; }
                        }
                        if let windows::Kind::FigureViewer(number) = &kind { if let Some(viewer) = viewers.get_mut(number) { viewer.state["processor_types"] = workbench.pure_processors(); viewer.state[RECORD_UNSENT] = json!(true); viewer_message(&mut viewer.state, Reply::default(), |message| windows.send_to(&kind, message))?; } }
                        if kind == windows::Kind::PulseEditor {
                            let mut state = json!({"type": "state"});
                            state["pulse"] = pulse.state();
                            windows.send_to(&kind, &state)?;
                            pulse.recycle(&mut state["pulse"], true);
                        }
                        // Its panels' last pictures, so a window shown again is whole at once: a Figure's after its
                        // document (sent above), the live board's after the live document (present.rs).
                        for (panel, front) in drawn.iter().filter_map(|(panel, drawn)| Some((panel, drawn.front.as_ref()?))) {
                            if windows::owner(panel) != kind { continue; }
                            let viewer = match &kind { windows::Kind::FigureViewer(number) => viewers.get(number), _ => None };
                            let shown = viewer.map_or(&accepted, |viewer| &viewer.state);
                            if let Some(sequence) = shown["panels"].as_array().and_then(|rows| rows.iter().find(|row| row["id"] == panel.as_str())).and_then(|row| row["frame"]["sequence"].as_u64()) {
                                if viewer.is_some() { windows.submit(panel.clone(), sequence, front.clone())?; }
                                else { presentation.front([(panel.clone(), (sequence, front.clone()))]); }
                            }
                        }
                        if standalone && !opened {
                            // A standalone app's file, once its one window is up.
                            opened = true;
                            match &mode {
                                Mode::PulseEditor(Some(path)) => { let _ = self_proxy.send_event(AppEvent::Command { window: Some(windows::Kind::PulseEditor), command: json!({"id": 0, "action": "pulse_open", "path": path}) }); }
                                _ => {}
                            }
                        }
                        // Every other window is made when it is first shown, as v2 made its windows.
                        if kind == windows::Kind::Devices && !opened {
                            opened = true;
                            if let Some(path) = initial_path.take() {
                                let number = new_viewer(&mut viewers, &mut next_viewer, &mut windows, target)?;
                                queue.push_back(json!({"id":0,"action":"open","path":path,"_document":number}));
                            }
                        }
                        return Ok(());
                    }
                    // The scientific worker answers its own actions only: any other is refused here, by name,
                    // instead of failing inside the worker (a missing panel read as a KeyError).
                    let queued = command["action"].as_str().unwrap_or("");
                    if !SCIENCE_ACTIONS.contains(&queued) { return Err(format!("Unknown command {queued:?}")); }
                    if queue.back_mut().is_some_and(|last| pointer_queue::merge_scroll(last, &command)) { return Ok(()); }
                    if queue.len() >= 64 { return Err("Scientific command queue is full; no command was silently dropped".into()); }
                    // An opened Figure is read in its own window: its viewer's, or a new one, whose page loads meanwhile.
                    if action == "open" {
                        let number = if in_viewer { windows.show(&windows::Kind::FigureViewer(document), target)?; document }
                            else { new_viewer(&mut viewers, &mut next_viewer, &mut windows, target)? };
                        if let Some(viewer) = viewers.get_mut(&number) { viewer.made_for = remote::of_client(&command["id"]).filter(|_| !in_viewer); }
                        command["_document"] = json!(number);
                    }
                    if let Some(number) = command["_document"].as_u64() { remote::in_viewer(&mut remote_pending, &command, number as u32); }
                    let request = command["id"].clone();
                    // An operator's edit of one panel goes before the hovers waiting for the worker.
                    let edit = matches!(command["action"].as_str(), Some("configure"|"scope_step"|"focus"|"reset_view"|"fit"));
                    let at = queue.len() - if edit { queue.iter().rev().take_while(|queued| hovering(queued)).count() } else { 0 };
                    remote::works(&mut remote_pending, &command);
                    queue.insert(at, command);
                    if action != "pointer" { windows.send(&json!({"type":"busy", "request":request}))?; }
                }
                // A client's, given as the closing began.
                Event::UserEvent(AppEvent::Command { command, .. }) if remote::of_client(&command["id"]).is_some() => return Err(CLOSING.into()),
                Event::UserEvent(AppEvent::Completed(mut completion)) => {
                    active = None;
                    let document = completion.document;
                    let in_viewer = document != 0;
                    if completion.action == "drop_document" {
                        // A closed Figure Viewer's last job: its document and its archive go.
                        if let Some(feedback)=completion.decision.take() {let _=feedback.send(science::PresentationDecision::default());}
                        viewers.remove(&document);
                    } else if let (Some(decoded), Some(viewer)) = (completion.imported.take(), viewers.get_mut(&document)) {
                        // Parsing has not touched the viewer's document. Only
                        // a fully rendered candidate can replace its panels.
                        if let Some(feedback)=completion.decision.take() {let _=feedback.send(science::PresentationDecision::default());}
                        let ids=viewer.bindings.reserve_ids(decoded.items.len())?;
                        let data=Arc::new(archive::MountedArchive::mount(runtime.clone(),decoded,ids)?);
                        let bindings=panels::Panels::from_inputs(&runtime,&data.inputs(),&panels::viewer_prefix(document))?;
                        let before=viewer.candidate.replace(Candidate{data,bindings,request:completion.request});
                        remote::works(&mut remote_pending,&json!({"id":completion.request}));
                        if let Some(request)=before.and_then(|before| remote::of_client(&json!(before.request))) { undone.push((request, remote::another_figure(document))); }
                    } else if in_viewer && !viewers.contains_key(&document) {
                        if let Some(feedback)=completion.decision.take() {let _=feedback.send(science::PresentationDecision::default());}
                    } else {
                    if completion.action=="present_archive" {
                        let candidate=viewers.get_mut(&document).and_then(|viewer| viewer.candidate.take()).ok_or("Figure candidate is no longer available")?;
                        let failure=match &completion.result {
                            Err(error)=>Some(error.clone()),
                            Ok((state,fronts))=>candidate.data.items().iter().find_map(|item|{
                                let row=state["panels"].as_array().and_then(|rows|rows.iter().find(|row|row["id"]==item.panel));
                                row.and_then(|row|row["error"].as_str()).map(str::to_owned)
                                    .or_else(||(!fronts.contains_key(&item.panel)).then(||format!("{} has no completed Figure front",item.key)))
                            }),
                        };
                        if let Some(error)=failure {completion.result=Err(error);}
                        else {
                            // The opened Figure replaces its viewer's panels only; the live board runs on.
                            if let Some(viewer) = viewers.get_mut(&document) {
                                // Its processors read the Figure it replaces, and go with it.
                                viewer.close_logic(document, &runtime);
                                remote::viewer_gone(&mut remote_pending, document, true);
                                let mut next=candidate.bindings;next.continue_ids_from(&viewer.bindings);
                                viewer.bindings=next;
                                drop(viewer.archive.replace(candidate.data));
                            }
                        }
                    }
                    // The other documents' panels keep their mappings and pictures.
                    let other: Vec<String> = std::iter::once((0, &accepted)).chain(viewers.iter().map(|(number, viewer)| (*number, &viewer.state)))
                        .filter(|(number, _)| *number != document).flat_map(|(_, state)| panel_ids(state)).collect();
                    let archive = viewers.get(&document).and_then(|viewer| viewer.archive.clone());
                    // The data working copies this viewer applied are its data too (v2 `_project_data_choices`).
                    let manual_data = viewers.get(&document).map(|viewer| viewer.drafts.offered()).unwrap_or_default();
                    let (bindings, accepted, viewer_pending, mut viewer_data) = match viewers.get_mut(&document) {
                        Some(viewer) => (&mut viewer.bindings, &mut viewer.state, Some(&mut viewer.pending), Some((&mut viewer.drafts, &mut viewer.targets, &mut viewer.board))),
                        None => (&mut bindings, &mut accepted, None, None),
                    };
                    // What this window accepted goes to the worker as soon as it is decided: the worker
                    // finishes its presentation while this turn presents (none decided: nothing accepted).
                    let mut feedback=completion.decision;
                    let mut decision=science::PresentationDecision::default();
                    bindings.sync_generations(&runtime);
                    let current_authorities = bindings.authorities();
                    let mut stale: BTreeSet<_> = completion.authorities.iter().filter_map(|(panel,authority)|
                        (!*authority.lock().unwrap_or_else(|poisoned|poisoned.into_inner())
                            && !completion.shown.iter().any(|(id,seen)|id==panel && bindings.accepts_source(panel,&seen.key)))
                            .then(||panel.clone())).collect();
                    let stale_targets:BTreeSet<_>=completion.intents.iter().filter_map(|(panel,authority)|
                        (!*authority.lock().unwrap_or_else(|poisoned|poisoned.into_inner())).then(||panel.clone())).collect();
                    let superseded = completion.target.as_ref().is_some_and(|panel|stale_targets.contains(panel));
                    if !stale.is_empty() {
                        // A source/lease transition can invalidate a downstream
                        // panel without invalidating the command which caused it.
                        match viewer_pending { Some(flag) => *flag = true, None => pending.store(true, Ordering::Release) }
                        trace::point("job.panels_superseded",||json!({"job":completion.ticket,"request":completion.request,
                            "panels":stale,"target":completion.target,"target_superseded":superseded}));
                    }
                    let superseded_error = "This panel's signal binding changed before the operation completed; the operation was superseded.";
                    match completion.result {
                        // A hover that drew nothing and changed no row only answers its request: every
                        // window already shows what it would be told (a pointer resting costs no decorating).
                        Ok((state, fronts)) if !in_viewer && completion.action == "pointer" && fronts.is_empty() && stale.is_empty()
                            && stale_targets.is_empty() && state["error"].is_null() && state["panels"] == answered_rows
                            && current_authorities.keys().eq(completion.authorities.keys()) => {
                            decision.targets.extend(panel_ids(&state));
                            if let Some(feedback) = feedback.take() { let _ = feedback.send(std::mem::take(&mut decision)); }
                            // Its reply alone: every window shows what it would be told.
                            Reply::done(&json!(completion.request)).send(&mut json!({"type": "state"}), |message| { remote::settle(message, &mut remote_pending); windows.send(message) })?;
                        }
                        Ok((mut state, mut fronts)) => {
                            if !in_viewer { answered_rows = state["panels"].clone(); }
                            stale.extend(held_back(&completion.cohorts, |id| stale.contains(id) || stale_targets.contains(id)));
                            if superseded && completion.request != 0 { state["error"] = json!(superseded_error); }
                            if !in_viewer { state["share"] = share.state(); }
                            // Each document offers its own data: the opened Figure's, or the apparatus's.
                            bindings.decorate(&mut state,&runtime,|signal| if in_viewer { viewer_offers(document, archive.as_deref(), &manual_data, signal) }
                                else { !archive::viewer_owned(signal) });
                            let previous = accepted["panels"].as_array().ok_or("Accepted state has no panels")?;
                            let rows = state["panels"].as_array_mut().ok_or("Scientific response has no panels")?;
                            let mut retained = Vec::with_capacity(rows.len());
                            for mut panel in rows.drain(..) {
                                let id = panel["id"].as_str().ok_or("Panel has no identity")?;
                                let target_invalid=stale_targets.contains(id)
                                    || (current_authorities.contains_key(id) && !completion.authorities.contains_key(id));
                                if target_invalid {
                                    fronts.remove(id);
                                    if current_authorities.contains_key(id) {
                                        if let Some(old) = previous.iter().find(|old|old["id"]==id) { retained.push(old.clone()); }
                                    }
                                } else {
                                    decision.targets.insert(id.to_owned());
                                    if stale.contains(id) {
                                        fronts.remove(id);
                                        let old=previous.iter().find(|old|old["id"]==id);
                                        // Keep authored controls, but every visible
                                        // fact continues to describe the old front.
                                        for field in ["structure","source_signal","focus","frame","data_binding_epoch","kind"] {
                                            if let Some(old)=old {panel[field]=old[field].clone();}
                                            else if field!="kind" {panel[field]=Value::Null;}
                                        }
                                        panel["axes"]=old.map(|row|row[FORM]["axes"].clone()).unwrap_or_else(||json!([]));
                                        panel["fit"]["computed"]=old.map(|row|row["fit"]["computed"].clone()).unwrap_or_else(||json!({}));
                                    }
                                    retained.push(panel);
                                }
                            }
                            // A returned full state may omit a panel whose binding
                            // changed while this job ran. Keep only its last whole
                            // accepted row, never new axes/metadata over old pixels.
                            for old in previous {
                                let Some(id) = old["id"].as_str() else { continue; };
                                if current_authorities.contains_key(id)
                                    && (stale.contains(id) || !completion.authorities.contains_key(id))
                                    && !retained.iter().any(|panel|panel["id"]==id) {
                                    retained.push(old.clone());
                                }
                            }
                            *rows = retained;
                            fronts.retain(|id,_|rows.iter().any(|panel|panel["id"]==id.as_str()) && !stale.contains(id)
                                && (!current_authorities.contains_key(id) || completion.authorities.contains_key(id)));
                            if matches!(completion.action.as_str(),"present_archive"|"close") {
                                decision.targets.extend(previous.iter().filter_map(|row|row["id"].as_str().map(str::to_owned)));
                            } else if completion.action=="close_panel" && !superseded {
                                decision.targets.extend(completion.target.iter().cloned());
                            }
                            decision.fronts.extend(fronts.keys().cloned());
                            if let Some(feedback) = feedback.take() { let _ = feedback.send(std::mem::take(&mut decision)); }
                            // A pointer's picture shows the data already on screen: the panel's interval runs on.
                            if !in_viewer && completion.action != "pointer" { cadence.presented(fronts.keys()); }
                            sequence += 1;
                            trace::point("job.accept",||json!({"job":completion.ticket,"sequence":sequence,
                                "fronts":fronts.keys().collect::<Vec<_>>(),"request":completion.request}));
                            for panel in state["panels"].as_array_mut().ok_or("Scientific response has no panels")? {
                                science::split_form(panel);
                                if let Some(caption) = panel["id"].as_str().and_then(panels::viewer_caption) { panel["caption_id"] = json!(caption); }
                                let id = panel["id"].as_str().ok_or("Panel has no identity")?;
                                if let Some(front) = fronts.get(id) {
                                    panel["frame"] = json!({"width":front.width,"height":front.height,"sequence":sequence});
                                } else if let Some(old) = accepted["panels"].as_array().and_then(|panels| panels.iter().find(|p| p["id"] == id)) {
                                    panel["frame"] = old["frame"].clone();
                                }
                            }
                            let ids: Vec<_> = state["panels"].as_array().unwrap().iter().filter_map(|p| p["id"].as_str().map(str::to_owned)).collect();
                            // A panel and its Edit share one configuration (v2's one panel state):
                            // what an operator changed on either is given to the other.
                            if let Some(changed) = completion.target.as_deref().filter(|_| !in_viewer && completion.request != 0) {
                                let twin = changed.strip_prefix(panels::EDIT_PREFIX).map(str::to_owned).unwrap_or_else(|| panels::edit_of(changed));
                                let target = |id: &str| state["panels"].as_array().and_then(|rows| rows.iter().find(|row| row["id"] == id)).map(|row| row["target"].clone());
                                if let (true, Some(source), Some(other)) = (bindings.has(&twin), target(changed), target(&twin)) {
                                    let mut patch = json!({"id":0, "action":"configure", "panel":twin});
                                    for key in ["semantic", "parameters", "fit", "size", "selectors", "viewport", "facet_focus", "classifier_thresholds"] {
                                        if source[key] != other[key] { patch[key] = source[key].clone(); }
                                    }
                                    if patch.as_object().is_some_and(|fields| fields.len() > 3) { queue.push_back(patch); }
                                }
                            }
                            if !in_viewer {
                                // A panel that has drawn is no longer preparing: its console line goes.
                                workbench.panels_drawn(fronts.keys().map(String::as_str));
                                // A prepared panel's document now holds the target it was added with.
                                pending_targets.retain(|panel, _| !ids.contains(panel));
                                // The workbench's view of the new rows is made at the presentation (present.rs).
                                presentation.mark(present::Owner::Workbench);
                            }
                            // The opened Figure's record: the info pane's tabs and its Flow.
                            if let Some(archive) = archive.as_ref().filter(|archive| state["document"]["path"] == archive.path()) {
                                // The record the viewer already holds moves on, not copied again (it is the Figure's whole provenance).
                                if completion.action != "present_archive" && accepted["document"]["path"] == archive.path() && !accepted["document"]["info"].is_null() {
                                    for part in ["record", "info", "flow"] { state["document"][part] = accepted["document"][part].take(); }
                                } else { show_record(&mut state, archive); }
                                for signal in state["signals"].as_array_mut().into_iter().flatten() {
                                    if let Some(label) = signal["id"].as_str().and_then(|id| archive.label(id)) { signal["label"] = json!(label); }
                                }
                            } else if !accepted["document"]["info"].is_null() {
                                // The Figure has gone: its page lets its record go too.
                                state[RECORD_UNSENT] = json!(true);
                            }
                            if let Some((drafts, targets, board)) = viewer_data.as_mut() {
                                for signal in state["signals"].as_array_mut().into_iter().flatten() {
                                    if let Some((_, name)) = manual_data.iter().find(|(applied, _)| signal["id"] == applied.as_str()) { signal["label"] = json!(name); }
                                }
                                // A preview's document now holds the recipe it started from.
                                targets.retain(|panel, _| !ids.contains(panel));
                                // Its processors' rows stay as their last turn made them; what can be added, as the catalogue says.
                                state["logic"] = accepted["logic"].take();
                                state["processor_types"] = workbench.pure_processors();
                                if let Some((_, editor, applies, path)) = drafts.saving.take_if(|(request, ..)| *request == completion.request) {
                                    if state["saved"]["exists"].is_array() {
                                        // Nothing written: the window names those files and asks, and Overwrite saves this archive again, told to.
                                        state["saved"]["path"] = json!(path);
                                    }
                                    let archive_name = state["saved"].as_array().into_iter().flatten().filter_map(Value::as_str).find(|path| path.to_ascii_lowercase().ends_with(".npz"))
                                        .map(|path| std::path::Path::new(path).file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default());
                                    if let (Some(draft), Some(name)) = (drafts.get_mut(&editor), archive_name) { let current = draft.applies == applies; draft.saved(&name, current); }
                                }
                                drafts.settle(&state["panels"]);
                                state["data"] = drafts.state();
                                settle_board(board, &mut state);
                            }
                            // The worker's answer is this message's (reply.rs), not the document's.
                            let reply = Reply::take(&mut state);
                            drawn.retain(|id, _| ids.contains(id) || other.contains(id));
                            for (id, front) in &fronts { drawn.entry(id.clone()).or_default().front = Some(front.clone()); }
                            let taken = |id: &String| ids.contains(id) && !stale.contains(id) && !stale_targets.contains(id) && completion.authorities.contains_key(id);
                            for (id, seen) in completion.shown.into_iter().filter(|(id, _)| taken(id)) { drawn.entry(id).or_default().shows = Some(seen); }
                            for (id, seen) in completion.given.into_iter().filter(|(id, _)| taken(id)) { drawn.entry(id).or_default().given = Some(seen); }
                            if in_viewer {
                                *accepted = state;
                                viewer_message(accepted, reply, |message| { remote::settle(message, &mut remote_pending); windows.send_to(&windows::Kind::FigureViewer(document), message) })?;
                                let mut kept = ids.clone();
                                kept.extend(other.iter().cloned());
                                kept.push(pulse_host::PREVIEW_PANEL.to_owned());
                                kept.extend(slm.panels());
                                windows.retain_panels(&kept)?;
                                for (id, front) in fronts { windows.submit(id, sequence, front)?; }
                            } else {
                                // The live board is presented at the beat (present.rs), its pictures after their rows; its reply at once.
                                present::replace_answer(accepted, state, &mut answered_sections);
                                presentation.board(fronts.into_iter().map(|(id, front)| (id, (sequence, front))));
                                presentation.reply(reply);
                            }
                        }
                        Err(error) => {
                            let error = if superseded { superseded_error.to_owned() } else { error };
                            if let Some((drafts, _, _)) = viewer_data.as_mut() {
                                if let Some((_, editor, ..)) = drafts.saving.take_if(|(request, ..)| *request == completion.request) {
                                    if let Some(draft) = drafts.get_mut(&editor) { let name = draft.name().to_owned(); draft.refused(format!("cannot save {name}: {error}")); }
                                    accepted["data"] = drafts.state();
                                }
                            }
                            let reply = Reply::to(&json!(completion.request), Err(error.clone()));
                            if in_viewer {
                                viewer_message(accepted, reply, |message| { remote::settle(message, &mut remote_pending); windows.send_to(&windows::Kind::FigureViewer(document), message) })?;
                            } else { presentation.reply(reply); }
                            eprintln!("{}", json!({"type":"scientific-error","request":completion.request,"error":error}));
                        }
                    }
                    if let Some(feedback)=feedback {let _=feedback.send(decision);}
                    if closing && queue.is_empty() {
                        if let Some(worker) = worker.take() { let _ = worker.join(); }
                        document_closed = true;
                    }
                    }
                }
                Event::UserEvent(AppEvent::PluginsClosed) => *flow = ControlFlow::Exit,
                Event::UserEvent(AppEvent::WorkerError(error)) => {
                    worker_failed = Some(error.clone());
                    if closing { *flow = ControlFlow::Exit; }
                    return Err(error);
                }
                Event::UserEvent(AppEvent::InvalidMessage(error)) => return Err(format!("Invalid UI command: {error}")),
                Event::UserEvent(AppEvent::DerivationError(error)) => return Err(format!("Scientific derivation: {error}")),
                Event::UserEvent(AppEvent::Remote(call)) => {
                    // The signal it reads, or that the panel it names shows.
                    let of = call.params["panel"].as_str().map_or_else(|| call.params["signal"].as_str(), |panel| followed(&bindings, &viewers, panel));
                    let then = of.map(|signal| runtime.moment(signal)).unwrap_or_default();
                    early.push(remote::Early::new(call, then));
                }
                Event::UserEvent(AppEvent::Answer(call)) => {
                    let answer = |result: Result<zlc_bus::door::ToolOutput, String>| { let _ = call.reply.send(result); };
                    if closing { answer(Err(CLOSING.into())); return Ok(()); }
                    let note = call.params["panel"].as_str().filter(|_| remote::reads_a_panel(&call.name)).and_then(|panel| followed(&bindings, &viewers, panel))
                        .and_then(|signal| remote::stale(&runtime, signal));
                    match call.name.as_str() {
                        "get_state" => {
                            // The live document as it is held, its stale views made (present.rs; it is still told at the beat).
                            let stale = presentation.take_stale();
                            build_live(&stale, &mut accepted, &workbench, &runtime, &bindings, &pending_targets);
                            answer(remote::get_state(&call.params, &accepted, &viewer_states(&viewers), |section| match section {
                                StateSection::Pulse => Some(pulse.facts()),
                                StateSection::Share => Some(share.state()),
                                StateSection::Windows => Some(listed_windows(&windows, &viewers)),
                                _ => None,
                            }).map(|json| zlc_bus::door::ToolOutput { json, png: None }));
                        }
                        "list_signals" => answer(remote::list_signals(&runtime, &call.params).map(|json| zlc_bus::door::ToolOutput { json, png: None })),
                        "list_runs" => answer(remote::list_runs(workbenches(&workbench, &viewers), &call.params).map(|json| zlc_bus::door::ToolOutput { json, png: None })),
                        "get_run" => answer(remote::get_run(workbenches(&workbench, &viewers), &call.params).map(|json| zlc_bus::door::ToolOutput { json, png: None })),
                        "fit_models" => answer(Ok(zlc_bus::door::ToolOutput { json: run_fit::fit_models(), png: None })),
                        "save_image" | "get_window_image" => {
                            // The same picture the window's Save image… writes; the reply carries it too
                            // (get_window_image: only the reply, v2 lab_screenshot).
                            // The file named, else the next free name in today's folder (looked for with the writing, off this thread).
                            let path = (call.name == "save_image").then(|| (call.params["path"].as_str().map(|path| root.join(path)), workbench.workspace().today()));
                            // The named window's picture (MCP addresses windows by name); the Task Console's by default.
                            let shown = call.params.get("window").filter(|window| !window.is_null()).map_or(Ok(windows::Kind::TaskConsole), windows::Kind::named);
                            let reply = call.reply.clone();
                            let captured = shown.and_then(|shown| windows.capture(&shown, move |png| {
                                let _ = reply.send(png.and_then(|png| Ok(zlc_bus::door::ToolOutput { json: match path {
                                    Some((named, today)) => write_image(&named.unwrap_or_else(|| fresh_image_path(&today)), &png)?,
                                    None => { let (width, height) = pixels::png_size(&png).unwrap_or_default(); json!({"width": width, "height": height}) }
                                }, png: Some(png) })));
                            }));
                            if let Err(error) = captured { answer(Err(error)); }
                        }
                        "close_experiment" => {
                            // v2 lab_close(experiment): unsaved drafts first say so; then as the window's close button.
                            let shown = pulse.state();
                            let unsaved: Vec<&str> = [("dirty", "the pulse"), ("config", "its Config values"), ("subpulse", "a subpulse")].into_iter()
                                .filter(|(key, _)| if *key == "dirty" { shown["dirty"] == true } else { shown[*key]["dirty"] == true }).map(|(_, what)| what).collect();
                            if !unsaved.is_empty() && call.params["discard_changes"] != true {
                                answer(Err(format!("The Pulse Editor has unsaved changes to {}: save them (pulse_save, pulse_config, pulse_subpulse) or close with discard_changes true",
                                                   unsaved.join(", "))));
                                return Ok(());
                            }
                            answer(Ok(zlc_bus::door::ToolOutput { json: json!({"closing": true}), png: None }));
                            let _ = self_proxy.send_event(AppEvent::Close("close_experiment".into()));
                        }
                        "get_panel_image" => {
                            let panel = call.params["panel"].as_str().unwrap_or("");
                            let row = remote::row(std::iter::once(&accepted).chain(viewers.values().map(|viewer| &viewer.state)), panel);
                            let shows = drawn.get(panel);
                            let picture = if panel == pulse_host::PREVIEW_PANEL { pulse.picture().map(|(_, front)| front) } else {
                                shows.and_then(|shows| shows.front.as_ref()).ok_or_else(|| row.map_or_else(|| remote::no_panel(panel), |row|
                                    format!("{panel} has no picture: {}", row["error"].as_str().or(row["message"].as_str()).unwrap_or("it is not drawn yet"))))
                            };
                            match picture {
                                Ok(front) => {
                                    // Which data it is of (the open pulse's is of none), and what of it could not be drawn.
                                    let mut facts = shows.and_then(|shows| shows.shows.as_ref()).map_or_else(|| json!({}), |seen| { let mut of = remote::publication(&seen.key); of["signal"] = json!(&*seen.key.signal); of });
                                    for (key, value) in [("panel", json!(panel)), ("width", json!(front.width)), ("height", json!(front.height))] { facts[key] = value; }
                                    if let Some(error) = row.and_then(|row| row["error"].as_str()) { facts["error"] = json!(error); }
                                    if let Some(note) = note { facts["note"] = json!(note); }
                                    // Encoded off this thread (pixels::off_thread).
                                    let (front, reply) = (front.clone(), call.reply.clone());
                                    pixels::off_thread(move || { let _ = reply.send(remote::png(&front).map(|png| zlc_bus::door::ToolOutput { png: Some(png), json: facts })); });
                                }
                                Err(why) => answer(Err(why)),
                            }
                        }
                        "wait" => {
                            // What the panels publish, as they are now.
                            build_live(&presentation.take_stale(), &mut accepted, &workbench, &runtime, &bindings, &pending_targets);
                            match remote::waiter(&call, &boards(&accepted, &workbench, &viewers), &runtime) {
                                Ok(waiter) => waiters.push(waiter),
                                Err(error) => answer(Err(error)),
                            }
                        }
                        _ => {
                            let there = remote::named(&call.params,
                                &|panel| std::iter::once(&bindings).chain(viewers.values().filter(|viewer| !viewer.closing).map(|viewer| &viewer.bindings)).any(|set| set.has(panel)),
                                &|node| workbenches(&workbench, &viewers).any(|held| held.has_node(node)), &|device| workbench.has_device(device));
                            next_remote += 1;
                            let row = call.params["panel"].as_str().and_then(|panel| remote::row(std::iter::once(&accepted).chain(viewers.values().map(|viewer| &viewer.state)), panel));
                            match there.and_then(|()| remote::command_for(&call, next_remote, row, &root)) {
                                Ok(command) => {
                                    remote_pending.ask(next_remote, &call, note);
                                    self_proxy.send_event(AppEvent::Command { window: None, command }).map_err(|_| "event loop closed".to_owned())?;
                                }
                                Err(error) => answer(Err(error)),
                            }
                        }
                    }
                }
                Event::UserEvent(AppEvent::RecordRead { document, saved }) => {
                    // Unless another Figure has replaced it meanwhile.
                    if let Some(viewer) = viewers.get_mut(&document) {
                        if let Some(archive) = viewer.archive.clone().filter(|archive| archive.holds(&saved) && viewer.state["document"]["path"] == archive.path()) {
                            show_record(&mut viewer.state, &archive);
                            viewer_message(&mut viewer.state, Reply::default(), |message| windows.send_to(&windows::Kind::FigureViewer(document), message))?;
                        }
                    }
                }
                Event::UserEvent(AppEvent::MadeSafe { request, failures }) => {
                    accepted["stop_all"] = if failures.is_empty() { json!({"state": "safe"}) } else { json!({"state": "not_safe", "failures": failures}) };
                    let host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted, queue: &mut queue, targets: &mut pending_targets };
                    workbench.made_safe(request, &failures, &host);
                    tell_replies(&mut workbench, &mut presentation);
                }
                Event::UserEvent(AppEvent::ImageSaved { request, result }) => { if !closing { presentation.reply(Reply::to(&json!(request), result)); } }
                // A dialog answered: its command runs with the chosen path, else its window is told nothing was chosen.
                Event::UserEvent(AppEvent::Answered { ask, answer }) => match windows.answered(ask, answer) {
                    dialog::Answered::Run { window, command } => self_proxy.send_event(AppEvent::Command { window, command }).map_err(|_| "event loop closed".to_owned())?,
                    dialog::Answered::Reply { window: Some(window), reply } => windows.send_to(&window, &reply)?,
                    dialog::Answered::Reply { window: None, reply } => windows.send(&reply)?,
                },
                Event::UserEvent(AppEvent::Title { window, title }) => windows.set_title(&window, &title),
                Event::UserEvent(AppEvent::Caption { window, message }) => { windows.send_to(&window, &message)?; }
                Event::UserEvent(AppEvent::Activate(window)) => windows.activate(&window),
                Event::UserEvent(AppEvent::PageLoaded(window)) => windows.loaded(&window),
                Event::UserEvent(AppEvent::ShareChanged) => {
                    accepted["share"] = share.state();
                    presentation.mark(present::Owner::Live);
                }
                Event::UserEvent(AppEvent::RuntimeChanged) => {
                    // A viewer's panel derived a signal (v2: a saved Figure's board keeps its
                    // selector outputs): its document lists it and its consumers redraw.
                    if viewers.values().any(|viewer| !viewer.closing && !viewer.bindings.is_empty()) {
                        let sources = runtime.signals();
                        for (number, viewer) in viewers.iter_mut().filter(|(_, viewer)| !viewer.closing && !viewer.bindings.is_empty()) {
                            viewer.follow_derived(*number, &sources);
                        }
                    }
                    if !closing {
                        for (number, viewer) in viewers.iter_mut().filter(|(_, viewer)| viewer.logic.is_some()) {
                            viewer.logic_turn(*number, &runtime, &queue, &mut windows, &mut remote_pending, |logic, scope| logic.runtime_changed(scope))?;
                        }
                    }
                    // Previews open on what is published.
                    let mut host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted,
                        queue: &mut queue, targets: &mut pending_targets };
                    if workbench.on_runtime(&mut host) {
                        workbench_host::deliver(&mut workbench, &builtin, &mut host);
                        presentation.mark(present::Owner::Workbench);
                    }
                    tell_replies(&mut workbench, &mut presentation);
                }
                Event::UserEvent(AppEvent::Made { document, request, failed }) => {
                    if let Some(request) = request { remote_pending.made(request, failed); }
                    if let Some(viewer) = viewers.get_mut(&document) {
                        viewer.drawing -= 1;
                        // What its nodes wait for may be there now, or be made of another panel's region and drawn next.
                        if !closing { viewer.logic_turn(document, &runtime, &queue, &mut windows, &mut remote_pending, |logic, scope| logic.runtime_changed(scope))?; }
                    }
                }
                // A device editor's draft, told by its device: its window's state (an SLM Editor's, and its pictures).
                Event::UserEvent(AppEvent::Plugin(zlc_plugin_host::HostEvent::Notice { instance, name, value, lent })) => {
                    let Some(editor) = windows::Editor::of_notice(&name) else { return Ok(()) };
                    if editor != windows::Editor::Slm {
                        // The notice whole, as its page's section of the same name: what the page shows, kept for a page not up yet.
                        let kind = windows::Kind::Editor(editor, instance.clone());
                        let mut message = json!({"type": "state"});
                        message[name.as_str()] = json!({"device": instance, "notice": value});
                        if !closing { windows.send_to(&kind, &message)?; }
                        editors.insert(kind, message);
                        return Ok(());
                    }
                    crate::trace::point("slm.notice", || json!({"device": instance}));
                    let message = slm.notice(&instance, &value, &lent)?;
                    if !closing { windows.send_to(&windows::Kind::Editor(windows::Editor::Slm, instance), &message)?; }
                }
                Event::UserEvent(AppEvent::Slm(drawn)) => {
                    if let Some((device, message, fronts)) = slm.drawn(drawn) {
                        let kind = windows::Kind::Editor(windows::Editor::Slm, device);
                        if !closing {
                            windows.send_to(&kind, &message)?;
                            remote::settle(&message, &mut remote_pending);
                            for (panel, sequence, front) in fronts { windows.submit(panel, sequence, front)?; }
                        }
                    }
                }
                // A Viewer's node's facts are its Viewer's; a Viewer already gone hears nothing, and its run asks in vain.
                Event::UserEvent(AppEvent::Plugin(event)) if viewer_logic::viewer_of_event(&event).is_some() => {
                    let number = viewer_logic::viewer_of_event(&event).expect("the guard");
                    match viewers.get_mut(&number).filter(|viewer| viewer.logic.is_some() && !closing) {
                        Some(viewer) => viewer.logic_turn(number, &runtime, &queue, &mut windows, &mut remote_pending, |logic, scope| logic.host_event(event, scope))?,
                        None => if let zlc_plugin_host::HostEvent::Request { ticket, .. } = event { builtin.respond(ticket, Err("its Figure Viewer has closed".into())); },
                    }
                }
                Event::UserEvent(AppEvent::ViewerWorkbench { viewer: number, event }) => {
                    if let Some(viewer) = viewers.get_mut(&number).filter(|_| !closing) {
                        viewer.logic_turn(number, &runtime, &queue, &mut windows, &mut remote_pending, |logic, scope| logic.answered(event, scope))?;
                    }
                }
                // Plugin facts (host events, answers of calls made off this turn) reach the workbench here.
                Event::UserEvent(event @ (AppEvent::Plugin(_) | AppEvent::Workbench(_) | AppEvent::CatalogReady)) => {
                    let mut events = match event {
                        AppEvent::Plugin(event) => builtin.host_event(event),
                        AppEvent::Workbench(event) => std::iter::once(event).chain(builtin.replay()).collect(),
                        _ => {
                            trace::point("startup.catalog", || json!({}));
                            builtin.catalog_ready();
                            workbench.refresh_catalog();
                            types_known = true;
                            // What the open Viewers can add is known now.
                            for (number, viewer) in viewers.iter_mut().filter(|(_, viewer)| !viewer.closing) {
                                viewer.state["processor_types"] = workbench.pure_processors();
                                if !closing { viewer_message(&mut viewer.state, Reply::default(), |message| windows.send_to(&windows::Kind::FigureViewer(*number), message))?; }
                            }
                            Vec::new()
                        }
                    };
                    // A sequencer lost, with its computer or its world side, lets its board go: the device is held failed.
                    for event in &mut events {
                        if let zlc_workbench::Event::Failed { instance, .. } | zlc_workbench::Event::Displaced { instance, .. } = event { pulse.lose_device(instance); }
                    }
                    let mut host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted,
                        queue: &mut queue, targets: &mut pending_targets };
                    for event in events { workbench.on_event(event, &mut host); }
                    workbench_host::deliver(&mut workbench, &builtin, &mut host);
                    workbench.on_runtime(&mut host);
                    presentation.mark(present::Owner::Workbench);
                    tell_replies(&mut workbench, &mut presentation);
                    tell_editor_claims(&mut pulse, &workbench);
                    presentation.mark(present::Owner::Pulse);
                    // What the sequencer states of itself (its trigger lanes, how often each rises in what it holds)
                    // reaches the workbench when it changes, as any device's facts do.
                    if let Some((instance, facts)) = pulse.device_facts() { let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Facts { instance, facts })); }
                }
                // v2 _route_exact_panel_selection: an Edit's region is its panel's.
                Event::UserEvent(AppEvent::Selection(note)) => {
                    let panel = note.panel.strip_prefix(panels::EDIT_PREFIX).unwrap_or(&note.panel).to_owned();
                    if workbench.panel_selection(&panel, &note.signal, note.selection.as_ref(), &note.context) { presentation.mark(present::Owner::Workbench); }
                }
                Event::UserEvent(AppEvent::RebaseNeeded) => {pending.store(true,Ordering::Release); for viewer in viewers.values_mut() { viewer.pending = true; }}
                Event::UserEvent(AppEvent::Pulse(event)) => {
                    match event {
                        pulse_host::PulseEvent::Outcome(outcome) => pulse.deliver(outcome),
                        pulse_host::PulseEvent::Reply { request, result } => presentation.reply(Reply::to(&json!(request), result)),
                        pulse_host::PulseEvent::Touched => pulse.touched(),
                        pulse_host::PulseEvent::Filed(filed) => pulse.filed(*filed),
                        pulse_host::PulseEvent::FilesChanged => pulse.files_changed(),
                        pulse_host::PulseEvent::Opened { instance, result, took, faults } => {
                            let event = match pulse.device_opened(&instance, &workbench.device_label(&instance), result) {
                                Ok(point) => zlc_workbench::Event::Opened { instance: instance.clone(), working_point: zlc_workbench::with_open_time(point, took) },
                                Err(error) => zlc_workbench::Event::Failed { instance: instance.clone(), error },
                            };
                            let event = zlc_workbench::Event::met_serial_faults(&instance, faults, event);
                            let _ = self_proxy.send_event(AppEvent::Workbench(event));
                        }
                        pulse_host::PulseEvent::Closed { instance, error } => {
                            let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Closed { instance, error }));
                        }
                        pulse_host::PulseEvent::Preview { result, key } => {
                            if let Some((sequence, front)) = pulse.preview_drawn(result, key) {
                                windows.submit(pulse_host::PREVIEW_PANEL.to_owned(), sequence, front)?;
                            }
                        }
                        pulse_host::PulseEvent::Gesture(result) => {
                            if let Some((sequence, front)) = pulse.gestured(result) {
                                windows.submit(pulse_host::PREVIEW_PANEL.to_owned(), sequence, front)?;
                            }
                        }
                        pulse_host::PulseEvent::PreviewSaved { request, result } => pulse.preview_saved(request, result),
                        pulse_host::PulseEvent::Log { instance, line } => {
                            let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Log { instance, line }));
                        }
                        // Who holds the board changed: its `held_by` fact reaches the workbench now, as any device's facts do.
                        pulse_host::PulseEvent::Owner { instance, owner } => {
                            pulse.owner_changed(&instance, owner);
                            if let Some((instance, facts)) = pulse.device_facts() { let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Facts { instance, facts })); }
                        }
                        // Closing: the end of this turn reads it (PulseHost::shut_down).
                        pulse_host::PulseEvent::ShutDown => {}
                    }
                    // An answer is told at the end of this turn; a change answering nothing at the beat (present.rs).
                    // The view is made only when something it shows changed (PulseHost::view).
                    presentation.mark(present::Owner::Pulse);
                }
                Event::UserEvent(AppEvent::Native(request)) => match request {
                    workbench_host::NativeRequest::Open { instance, type_id, parameters, context } => pulse.open_device(&instance, &type_id, &parameters, &context),
                    workbench_host::NativeRequest::Close { instance } => pulse.close_device(&instance),
                    // The board for the bench a Start records: read off the turn, within the bound.
                    workbench_host::NativeRequest::Call { ticket, op } if op == "snapshot" => {
                        let (read, proxy) = (pulse.bench_snapshot(zlc_workbench::SNAPSHOT_WAIT), self_proxy.clone());
                        let spawned = std::thread::Builder::new().name("zlc-pulse-bench-wait".into())
                            .spawn(move || { let _ = proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Answered { ticket, result: read() })); });
                        if let Err(error) = spawned {
                            let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Answered { ticket, result: Err(error.to_string()) }));
                        }
                    }
                    workbench_host::NativeRequest::Call { ticket, op } => {
                        let answer = if op == "fields" { json!([]) } else { json!({}) };
                        let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Answered { ticket, result: Ok(answer) }));
                    }
                    // The local board's UART, found before it opens: off the turn (a port may take seconds to open), bounded.
                    workbench_host::NativeRequest::Resolve { ticket, instance, type_id, parameters, excluded } => {
                        let proxy = self_proxy.clone();
                        let spawned = std::thread::Builder::new().name("zlc-pulse-resolve".into()).spawn(move || {
                            // With each port its probe could not open (a refused one offers its USB device's restart).
                            let watch = zlc_pulse::serial::FaultWatch::start();
                            let result = pulse_host::resolve(&type_id, &parameters, &excluded, pulse_host::RESOLVE_WAIT);
                            let event = zlc_workbench::Event::met_serial_faults(&instance, pulse_host::serial_faults(&watch), zlc_workbench::Event::Answered { ticket, result });
                            let _ = proxy.send_event(AppEvent::Workbench(event));
                        });
                        if let Err(error) = spawned {
                            let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Answered { ticket, result: Err(error.to_string()) }));
                        }
                    }
                    // Remote for the pulse board on this computer: its own server admits the other
                    // computers, and the fabric announces it as a sequencer.hardware at that server.
                    workbench_host::NativeRequest::Publish { ticket, instance, role, published } => {
                        let result = (|| -> Result<Value, String> {
                            let bench = builtin.bench().ok_or("This computer is not on the bench fabric")?;
                            let host = plugins.as_ref().map_err(|error| error.clone())?;
                            if !published {
                                bench.publish(host, &instance, &role, false)?;
                                pulse.admit_peers(&instance, false)?;
                                return Ok(json!({}));
                            }
                            let port = pulse.admit_peers(&instance, true)?;
                            bench.publish_own(host, &instance, &role, pulse_host::ANNOUNCED_AS, "Pulse board", json!({"port": port}))
                                .inspect_err(|_| { let _ = pulse.admit_peers(&instance, false); })
                        })();
                        let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Answered { ticket, result }));
                    }
                },
                Event::UserEvent(AppEvent::PulsePoll) => {
                    if !closing {
                        // An Apply or Close that waited 30 s for the runs it stopped gives up and says so; a client that waited
                        // as long for how its command comes out is told that it goes on.
                        let mut host = workbench_host::DesktopHost { runtime: &runtime, bindings: &mut bindings, accepted: &accepted,
                            queue: &mut queue, targets: &mut pending_targets };
                        if workbench.poll(std::time::Instant::now(), &mut host) { presentation.mark(present::Owner::Workbench); }
                        tell_replies(&mut workbench, &mut presentation);
                        for (number, viewer) in viewers.iter_mut().filter(|(_, viewer)| viewer.logic.as_ref().is_some_and(viewer_logic::Logic::owes)) {
                            viewer.logic_turn(*number, &runtime, &queue, &mut windows, &mut remote_pending, |logic, scope| logic.poll(scope))?;
                        }
                        tell_editor_claims(&mut pulse, &workbench);
                        // What the sequencer states of itself (its trigger lanes, how often each rises in what it holds)
                        // reaches the workbench when it changes, as any device's facts do.
                        if let Some((instance, facts)) = pulse.device_facts() { let _ = self_proxy.send_event(AppEvent::Workbench(zlc_workbench::Event::Facts { instance, facts })); }
                        pulse.poll();
                        presentation.mark(present::Owner::Pulse);
                    }
                }
                _ => {}
            }
            // A panel held inside its update interval may now take its new data.
            if cadence.owed(std::time::Instant::now()) { pending.store(true, Ordering::Release); }
            if active.is_none() && worker_failed.is_none() {
                let mut inputs = Vec::new();
                // A Figure that has been read goes first, once its page's device ratio is the worker's.
                let read = viewers.iter().filter(|_| !closing).find_map(|(number, viewer)| {
                    let up = windows.get(&windows::Kind::FigureViewer(*number)).is_some_and(|window| window.ready)
                        && !queue.iter().any(|command| command["action"] == "ready" && command["_document"] == *number);
                    viewer.candidate.as_ref().filter(|_| up).map(|candidate| json!({"id":candidate.request,"action":"present_archive","_document":number}))
                });
                // v2 Pause freezes only the picture: the live board's new data waits (pending stays set) until Resume.
                let live = !closing && !workbench.paused() && pending.load(Ordering::Acquire);
                // A Viewer whose panels read what has moved on (a node's result, a region's).
                let viewer_due = viewers.iter().filter(|_| !closing).find(|(_, viewer)| viewer.due()).map(|(number, _)| *number);
                let board = if !live || read.is_some() || !board_turn(queue.front(), viewer_due.is_some(), board_last) { None } else if bindings.is_empty() {
                    pending.store(false, Ordering::Release);
                    presentation.mark(present::Owner::Signals);
                    None
                } else {
                    // Only the panels past their interval take the new data (v2 BoardScheduler);
                    // while none may, the data waits for the first that may.
                    cadence.plan(&workbench.panel_intervals(), std::time::Instant::now())
                        .map(|held| json!({"id":0,"action":"sync_panels","held":held}))
                };
                let synced = board.is_some();
                let command = read.or(board).or_else(|| queue.pop_front()).or_else(|| viewer_due.map(|number| {
                    viewers.get_mut(&number).expect("found above").pending = false;
                    json!({"id":0,"action":"sync_panels","_document":number})
                }));
                if let Some(mut command) = command {
                    asked = command["id"].clone();
                    board_last = synced;
                    let document = command.as_object_mut().and_then(|object| object.remove("_document")).and_then(|document| document.as_u64()).unwrap_or(0) as u32;
                    let in_viewer = document != 0;
                    // A client is answered, and a Viewer's nodes go on, once all it makes is made. A pointer resting on it
                    // changes nothing of what its panels make.
                    let request = remote::of_client(&asked);
                    let counted = viewers.get_mut(&document).filter(|_| !hovering(&command)).map(|viewer| viewer.drawing += 1);
                    let drawing = (counted.is_some() || request.is_some()).then(|| {
                        let proxy = std::sync::Mutex::new(self_proxy.clone());
                        science::Making::new(move |failed| if let Ok(proxy) = proxy.lock() { let _ = proxy.send_event(AppEvent::Made { document, request, failed }); })
                    });
                    let (shown, set) = match viewers.get(&document) { Some(viewer) => (&viewer.state, &viewer.bindings), None => (&accepted, &bindings) };
                    // Authoring belongs to the native accepted panel, not to a
                    // solver cache. A missing fit RESULT cannot erase its request.
                    // A panel the workbench added (a layout, a preview) is prepared with its target;
                    // a data preview starts from the archive recipe its copy kept.
                    let prepared = pending_targets.iter().filter(|_| !in_viewer)
                        .chain(viewers.get(&document).into_iter().flat_map(|viewer| viewer.targets.iter()));
                    let (targets, target_requests) = panels::authored(shown, prepared, &command);
                    let figure = viewers.get(&document).and_then(|viewer| viewer.drawing_of(&command)).map(|candidate| candidate.data.clone());
                    command["targets"] = Value::Object(figure.as_ref().map_or(targets, |figure| figure.targets()));
                    command["target_requests"]=Value::Object(target_requests);
                    command["published_outputs"]=Value::Object(workbench.published_outputs());
                    if let Some(figure) = &figure {
                        inputs = figure.inputs();
                    } else if command["action"] == "sync_panels" && in_viewer {
                        if let Some(viewer) = viewers.get_mut(&document) {
                            viewer.bindings.sync_generations(&runtime);
                            viewer.bindings.follow_runs(&runtime, &viewer.state, &Default::default());
                            inputs = viewer.bindings.capture(&runtime,&command["targets"],&viewer.state,&Default::default());
                        }
                    } else if command["action"] == "sync_panels" {
                        bindings.sync_generations(&runtime);
                        // Clear before the atomic read: a commit during/after it
                        // leaves pending set for the next turn, not a lost tail.
                        pending.store(false, Ordering::Release);
                        bindings.follow_runs(&runtime, &accepted, &workbench.panel_overlays());
                        inputs = bindings.capture(&runtime,&command["targets"],&accepted,&workbench.panel_overlays());
                    } else if !matches!(command["action"].as_str(),Some("describe"|"save"|"open"|"close"|"close_panel"|"ready"|"get_fit")) {
                        if let Some(panel)=command["panel"].as_str() {
                            let overlays = if in_viewer { Default::default() } else { workbench.panel_overlays() };
                            inputs=set.capture(&runtime,&command["targets"],shown,&overlays).into_iter().filter(|input|input.panel==panel).collect();
                        }
                    }
                    ticket += 1;
                    trace::point("job.dispatch",||json!({"job":ticket,"action":command["action"],"queue":queue.len(),
                        "inputs":inputs.iter().map(|input|json!({"panel":input.panel,"window":input.window,"epoch":input.epoch,
                            "source":input.read.as_ref().map(|read|trace::key(read.key())),
                            "overlay":input.overlay.as_ref().map(|read|trace::key(read.key()))})).collect::<Vec<_>>()}));
                    if !in_viewer { panels::journal_drawn(&inputs); cadence.dispatch(std::time::Instant::now()); }
                    let selected = viewers.get(&document).map_or(&bindings, |viewer| viewer.drawing_of(&command).map_or(&viewer.bindings, |candidate| &candidate.bindings));
                    if let Err(error) = sender.send(science::Job{ticket,command,inputs,authorities:selected.authorities(),
                        intents:selected.intent_authorities(),archive:figure,document,drawing}) {
                        worker_failed = Some(error.to_string());
                        if closing { *flow = ControlFlow::Exit; }
                        return Err(worker_stopped(&error.to_string()));
                    }
                    active = Some(asked.clone());
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            eprintln!("{}", json!({"type":"desktop-error","error":error}));
            presentation.reply(Reply::to(&asked, Err(error)));
        }
        if let Some(why) = &worker_failed {
            // Nor what it was at and what waits for it.
            let at = active.take().and_then(|request| remote::of_client(&request));
            undone.extend(at.into_iter().chain(given_up(&mut queue, &mut viewers)).map(|request| (request, worker_stopped(why))));
        }
        for (request, why) in undone { presentation.reply(Reply::to(&json!(request), Err(why))); }
        // show_window's answers waiting for their windows: shown, or gone or hidden again before they were.
        shows.retain(|(kind, request)| {
            let answer = match windows.showing(kind) {
                windows::Showing::Drawing => return true,
                windows::Showing::Shown => Ok(json!({"windows": listed_windows(&windows, &viewers)})),
                windows::Showing::Hidden => Err(format!("The {} window was hidden again before it was shown", kind.key())),
                windows::Showing::Gone => Err(format!("The {} window closed before it was shown", kind.key())),
            };
            presentation.reply(Reply::to(request, answer));
            false
        });
        // What is due told (present.rs): a reply at the end of its turn; any other change at a beat, not while closing.
        let now = std::time::Instant::now();
        if presentation.due(now, beat_turn && !closing) {
            let presented = present(presentation.take(now), &mut accepted, &mut windows, &mut remote_pending, &mut pulse,
                |due, state| build_live(due, state, &workbench, &runtime, &bindings, &pending_targets),
                |state| panel_ids(state).into_iter().chain(viewers.values().flat_map(|viewer| panel_ids(&viewer.state)))
                    .chain([pulse_host::PREVIEW_PANEL.to_owned()]).chain(slm.panels()).collect());
            if let Err(error) = presented { eprintln!("{}", json!({"type":"desktop-error","error":format!("Cannot present: {error}")})); }
        }
        // A Figure Viewer made for a client's `open` that was refused goes again.
        let refused = std::mem::take(&mut remote_pending.refused);
        for (number, _) in viewers.iter().filter(|(_, viewer)| !viewer.closing && viewer.made_for.is_some_and(|request| refused.contains(&request))) {
            let _ = self_proxy.send_event(AppEvent::CloseWindow(windows::Kind::FigureViewer(*number)));
        }
        // What a client last changed (the Device Manager), once it is done.
        if let Some(mut change) = remote_pending.changed.take() {
            change["at"] = json!(zlc_core::process::local_time(zlc_core::journal::now_us()));
            accepted["clients"]["last"] = change;
            presentation.mark(present::Owner::Live);
        }
        // v2's opening rules: Init opens TaskConsole in front of Devices; Shut down puts Devices back.
        let now = matches!(accepted["apparatus"]["action"].as_str(), Some("apply" | "shut_down"));
        if now != initialized && !closing {
            initialized = now;
            let shown = if now { windows.show(&windows::Kind::TaskConsole, target) } else { windows.hide(&windows::Kind::TaskConsole); windows.show(&windows::Kind::Devices, target) };
            if let Err(error) = shown { eprintln!("{}", json!({"type":"desktop-error","error":error})); }
        }
        // A run's point review is open from when it asks until it is answered or over, whether or not there are windows.
        let asked = point_reviews(&accepted);
        if asked != reviews && !closing {
            let gone = reviews.keys().filter(|node| !asked.contains_key(*node)).map(|node| json!({"id": 0, "action": "close_point_review", "node": node}));
            let new = asked.iter().filter(|(node, request)| reviews.get(*node) != Some(request)).map(|(node, request)| json!({"id": 0, "action": "open_point_review", "node": node, "request": request}));
            for command in gone.chain(new) { let _ = self_proxy.send_event(AppEvent::Command { window: None, command }); }
            reviews = asked;
        }
        for kind in windows.kinds().cloned().collect::<Vec<_>>() {
            if let windows::Kind::Control(device) | windows::Kind::Log(device) | windows::Kind::Editor(_, device) = &kind {
                if !live_device(&accepted, device) { windows.close(&kind); slm.forget(device); editors.remove(&kind); }
            }
        }
        // Why a panel draws nothing more by itself, if it does not.
        let rests = |panel: &str| worker_failed.as_deref().map(worker_stopped)
            .or_else(|| (workbench.paused() && bindings.has(panel)).then(|| "the board is paused (set_board {paused: false})".to_owned()));
        // Why who is to publish a signal does not.
        let failed = |signal: &str| boards(&accepted, &workbench, &viewers).iter().find_map(|board| board.nodes?.failed(signal).map(str::to_owned));
        // A client's call is taken up once what it is of is there: the plugin types read, the pulse or its panel drawn, the
        // editor of its node made of the draft it has (as it is, when that takes longer than a client waits), and what is
        // read of a signal, or of a panel, with all there was of it as it was asked.
        for asked in std::mem::take(&mut early) {
            use remote::Turn::{Later, Never, Now};
            let (call, panel) = (&asked.call, asked.call.params["panel"].as_str().unwrap_or_default());
            let board = std::iter::once((&bindings, &accepted)).chain(viewers.values().filter(|viewer| !viewer.closing).map(|viewer| (&viewer.bindings, &viewer.state)))
                .find(|(set, _)| set.has(panel));
            let turn = if closing { Now }
                else if call.name == "read_signal" {
                    match remote::taken(&runtime, &call.params, &asked.then, &rests, &failed) {
                        // Its numbers are told of what is held, off this thread and no picture's (pixels::off_thread): there may be many.
                        Ok(taken) => {
                            let (root, reply) = (root.clone(), call.reply.clone());
                            let _ = std::thread::Builder::new().name("zlc-read".into()).spawn(move || { let _ = reply.send(taken.told(&root)); });
                            continue;
                        }
                        Err(turn) => turn,
                    }
                }
                else if !types_known && zlc_workbench::Workbench::handles(&call.name) { Later("The plugin types are still being read".into()) }
                else if pulse_undrawn(call, &mut pulse) { Later("The pulse is still being drawn".into()) }
                else if let Some(node) = call.params["node"].as_str().filter(|_| call.name == "get_state" && std::time::Instant::now() < asked.until)
                    .filter(|node| workbenches(&workbench, &viewers).any(|held| held.editor_to_come(node))) { Later(format!("The editor of {node} is still being made")) }
                else if let Some((set, state)) = board {
                    match (state["panels"].as_array().and_then(|rows| rows.iter().find(|row| row["id"] == panel)), set.follows(panel).filter(|_| remote::reads_a_panel(&call.name)), rests(panel)) {
                        (None, _, None) => Later(format!("{panel} is still to be drawn the first time")),
                        (None, Some(_), Some(still)) => Never(format!("{panel} is not drawn: {still}")),
                        (Some(row), Some(signal), _) => {
                            let of = drawn.get(panel);
                            remote::Shown { panel, signal, shows: of.and_then(|of| of.shows.as_ref()), given: of.and_then(|of| of.given.as_ref()),
                                            error: row["error"].as_str(), says: row["message"].as_str() }.read(&runtime, &asked.then, &rests)
                        }
                        _ => Now,
                    }
                } else { Now };
            match turn {
                Now => { let _ = self_proxy.send_event(AppEvent::Answer(asked.call)); }
                Later(_) if std::time::Instant::now() < asked.until => early.push(asked),
                Later(why) | Never(why) => { let _ = asked.call.reply.send(Err(why)); }
            }
        }
        if !waiters.is_empty() {
            let boards = boards(&accepted, &workbench, &viewers);
            remote::check_waiters(&boards, &remote::known(&boards, &rests), &runtime, &mut waiters, std::time::Instant::now());
        }
        // Closing: once the document and the board have closed, the plugins close on a thread of their own;
        // the turn keeps answering what a stopping run asks until they have, then the application ends.
        if closing && document_closed && pulse.shut_down() && !plugins_closing && *flow != ControlFlow::Exit {
            plugins_closing = true;
            match &plugins {
                Ok(host) => {
                    let (host, closed) = (host.clone(), self_proxy.clone());
                    let spawned = std::thread::Builder::new().name("zlc-plugins-close".into())
                        .spawn(move || { host.shutdown(); let _ = closed.send_event(AppEvent::PluginsClosed); });
                    if spawned.is_err() { *flow = ControlFlow::Exit; }
                }
                Err(_) => *flow = ControlFlow::Exit,
            }
        }
        // The turn at which a held panel may take its new data, the windows are next told what is pending, or a client's time is up.
        beat.arm([cadence.wake_at(), presentation.wake_at().filter(|_| !closing)].into_iter().flatten().chain(waiters.iter().map(|waiter| waiter.until))
            .chain(early.iter().map(|asked| asked.until)).min());
        if *flow == ControlFlow::Exit {
            share.stop();
            // Whichever way it ends, a board close begun is waited for (the board SAFE before the process
            // goes) and every plugin closes: at once when the close sequence has already closed them.
            pulse.await_shutdown();
            if let Ok(host) = &plugins { host.shutdown(); }
            runtime.close();
            viewers.clear();
            if let Some(listener) = watch_listener.take() {
                if listener.join().is_err() { eprintln!("Runtime change listener panicked"); }
            }
            trace::flush();
            // What was written to the run log so far is in its file before the process ends.
            diagnostics::drain();
            // The last act: what every part said while closing (a plugin's close, its process's end) is on disk.
            journal_ended(if worker_failed.is_some() { "scientific worker failed" } else { "closed" }, json!({"closed_by": closed_by}));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Figure Viewer is drawn again when a signal of its own begins anew, publishes and ends, and for nothing else.
    #[test]
    fn a_viewer_is_drawn_again_when_a_signal_of_its_own_moves_on() {
        use zlc_core::runtime::{Declaration, Storage};
        let (runtime, schema) = (Runtime::new(), zlc_plot::host::fixtures::image_schema());
        let mut viewer = Viewer::new(1);
        let mut drawn = || { viewer.follow_derived(1, &runtime.signals()); std::mem::take(&mut viewer.pending) };
        // After each step of a run that publishes `signal` once.
        let mut run = |signal: &str| {
            let run = runtime.begin(signal, vec![Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
            let begun = drawn();
            runtime.commit(&run, &zlc_plot::host::fixtures::event(&schema, signal, 0, Vec::new())).unwrap();
            let published = drawn();
            runtime.seal(&run, json!({})).unwrap();
            [begun, published, drawn(), drawn()]
        };
        for _ in 0..2 { assert_eq!(run("@logic/figure-1-derive/derived"), [true, true, true, false]); }
        assert_eq!(run("@logic/figure-2-derive/derived"), [false; 4]);
    }

    /// A Viewer is drawn when nothing of it is being done, waits or has moved on, be that told or not yet. Another's work
    /// is not its own, nor is a pointer resting on it work, and without a panel there is nothing to draw.
    #[test]
    fn a_viewer_is_drawn_when_nothing_of_it_is_left_to_draw() {
        let (runtime, schema) = (Runtime::new(), zlc_plot::host::fixtures::image_schema());
        let mut viewer = Viewer::new(1);
        let panel = viewer.bindings.add(&runtime, "", "image").unwrap();
        let mut queue: VecDeque<Value> = [json!({"action": "configure", "_document": 2}), json!({"action": "configure"}),
            json!({"action": "pointer", "event": "move", "button": null, "_document": 1})].into();
        assert!(viewer.drawn(1, &runtime, &queue) && !viewer.drawn(2, &runtime, &queue));
        queue.push_back(json!({"action": "pointer", "event": "move", "button": null, "buttons": ["left"], "_document": 1}));
        assert!(!viewer.drawn(1, &runtime, &queue), "a region is being drawn");
        queue.clear();
        let region = runtime.begin("figure-1-1/roi", zlc_plot::host::fixtures::latest("@logic/figure-1-1/roi_mean", &schema), json!({})).unwrap();
        assert!(!viewer.drawn(1, &runtime, &queue), "what it makes has moved on");
        (viewer.pending, viewer.drawing) = (false, 1);
        assert!(!viewer.drawn(1, &runtime, &queue));
        viewer.drawing = 0;
        assert!(viewer.drawn(1, &runtime, &queue));
        // Its last panel closes, and what that made leaves.
        viewer.bindings.remove(&panel);
        runtime.retire(&region).unwrap();
        assert!(viewer.drawn(1, &runtime, &queue));
    }

    /// A panel that cannot be drawn is no part of what its shot's others wait for.
    #[test]
    fn only_a_superseded_picture_holds_its_shots_others_back() {
        let shots = [vec!["image".to_owned(), "sites".into(), "grid".into()], vec!["other".into()]];
        assert!(held_back(&shots, |_| false).is_empty());
        assert_eq!(held_back(&shots, |id| id == "sites").into_iter().collect::<Vec<_>>(), ["grid", "image", "sites"]);
    }

    /// Beside a board whose data is always due, a waiting pointer and a Viewer's drawing each go every other time; any other
    /// command goes at once.
    #[test]
    fn a_busy_board_takes_turns_with_what_waits() {
        let (pointer, save) = (json!({"action": "pointer"}), json!({"action": "save"}));
        let turns = |next: Option<&Value>, viewer_due: bool| [false, true].map(|board_last| board_turn(next, viewer_due, board_last));
        assert_eq!(turns(None, false), [true, true]);
        assert_eq!((turns(None, true), turns(Some(&pointer), false), turns(Some(&pointer), true)), ([true, false], [true, false], [true, false]));
        assert_eq!(turns(Some(&save), true), [false, false]);
    }

    /// A Figure Viewer's page reads a save's answer where the Task Console's does: the
    /// message's own `saved` section, not inside `viewer`; the viewer's document keeps it.
    #[test]
    fn a_viewer_message_carries_the_save_answer_as_its_own_section() {
        let refused = json!({"exists": [r"C:\d\a.png", r"C:\d\a.npz"]});
        let mut viewer = json!({"panels": [], "saved": refused});
        let sent = viewer_message(&mut viewer, Reply::done(&json!(7)), |message| message.clone());
        assert_eq!(sent["saved"], refused);
        assert!(sent["viewer"].get("saved").is_none(), "{sent}");
        assert_eq!((sent["request"].clone(), viewer["saved"].clone(), viewer["panels"].clone()), (json!(7), refused.clone(), json!([])), "the document is given back whole");
        assert!(viewer.get("request").is_none() && sent["viewer"].get("request").is_none(), "the reply is the message's, not the document's: {viewer}");
        // What the page is sent (windows.send_to): `saved` a section of its own.
        let text = delta::Sent::default().encode(sent.as_object().unwrap(), |_| true, |_| true).unwrap();
        let page: Value = serde_json::from_str(&text).unwrap();
        assert!(page["changes"].as_array().unwrap().iter().any(|change| change[0] == json!(["saved"]) && change[1] == refused), "{text}");
    }

    /// The record goes to a page when it changed, or when the page is new; every other
    /// message leaves it out and the host's document keeps it.
    #[test]
    fn a_viewer_page_is_sent_a_figures_record_once() {
        let opened = |viewer: &mut Value, path: &str, tab: &str| {
            viewer["document"] = json!({"path": path, "title": "Figure Viewer", "record": "read", "info": [[tab, [["events", "many"]]]], "flow": {"nodes": [tab], "edges": []}});
            viewer[RECORD_UNSENT] = json!(true);
        };
        let mut sent = delta::Sent::default();
        let mut message = |viewer: &mut Value, request: u64| -> (Value, String) {
            let text = viewer_message(viewer, Reply::done(&json!(request)), |message| {
                assert!(message["viewer"]["document"].get("info").is_none() && message["viewer"]["document"].get("flow").is_none(), "{message}");
                sent.encode(message.as_object().unwrap(), |_| true, |_| true)
            }).unwrap();
            (serde_json::from_str(&text).unwrap(), text)
        };
        let told = |page: &Value, path: Value| page["changes"].as_array().unwrap().iter().find(|change| change[0] == path).map(|change| change[1].clone());
        let mut viewer = json!({"panels": [], "signals": []});

        opened(&mut viewer, "a.npz", "Logic");
        let (first, _) = message(&mut viewer, 1);
        let record = told(&first, json!(["record"])).expect("the first message has it");
        assert_eq!((record["info"][0][0].clone(), record["flow"]["nodes"][0].clone()), (json!("Logic"), json!("Logic")));
        assert_eq!(told(&first, json!(["viewer"])).unwrap()["document"]["record"], "read", "how far it is read stays the document's");

        let held = viewer["document"].clone();
        let (second, text) = message(&mut viewer, 2);
        assert_eq!((&second["request"], &second["changes"]), (&json!(2), &json!([])), "{text}");
        assert!(!text.contains("Logic"), "{text}");
        assert_eq!(viewer["document"], held, "the host's document keeps it whole");
        assert_eq!(viewer["document"].as_object().unwrap().keys().collect::<Vec<_>>(), ["path", "title", "record", "info", "flow"], "and in its order");
        assert!(viewer.get(RECORD_UNSENT).is_none(), "{viewer}");

        // Another file (or the same one refreshed, which reads again) replaces what the page holds.
        opened(&mut viewer, "b.npz", "Other");
        let (third, text) = message(&mut viewer, 3);
        assert_eq!(told(&third, json!(["record", "info", 0, 0])), Some(json!("Other")), "{text}");

        // The Figure gone: the page's record goes.
        viewer["document"] = json!({"path": "", "title": "Figure Viewer"});
        viewer[RECORD_UNSENT] = json!(true);
        let (fourth, text) = message(&mut viewer, 4);
        assert!(fourth["changes"].as_array().unwrap().iter().any(|change| change[0] == json!(["record", "info"]) && change.as_array().unwrap().len() == 1), "{text}");
        assert!(viewer["document"].get("info").is_none(), "no part appears in a document without it: {viewer}");
    }

    /// A Figure Viewer's board says what its panels publish, as the live board does.
    #[test]
    fn a_viewers_board_says_what_its_panels_publish() {
        let mut state = json!({"signals": [{"id": "@logic/figure-1-1/roi_frame", "owner": "figure-1-1/roi", "shape": "(1) × (1) × (9 × 7)"}],
            "panels": [{"id": "figure-1-1", "kind": "image", "binding": {"signal": "@figure/1/data"}, "selection_outputs": [["roi_frame", "ROI frame"], ["roi_sum", "Sum"]], "fit": {"selected": ""}}]});
        settle_board(&mut Vec::new(), &mut state);
        assert_eq!(state["board"]["panels"][0]["form"]["outputs"], json!([
            {"name": "roi_frame", "label": "ROI frame", "live": true, "shape": "(1) × (1) × (9 × 7)", "signal": "@logic/figure-1-1/roi_frame", "published": true},
            {"name": "roi_sum", "label": "Sum", "live": false, "shape": null, "signal": "@logic/figure-1-1/roi_sum", "published": true}]));
    }

    /// A page made again (a reload) holds nothing: its first state has the record whole.
    #[test]
    fn a_reloaded_viewer_page_is_sent_the_record_again() {
        let mut viewer = json!({"document": {"path": "a.npz", "record": "read", "info": [["Logic", []]], "flow": {"nodes": [], "edges": []}}, RECORD_UNSENT: true});
        let mut sent = delta::Sent::default();
        assert!(viewer_message(&mut viewer, Reply::default(), |message| sent.encode(message.as_object().unwrap(), |_| true, |_| true)).unwrap().contains("Logic"));
        assert!(viewer_message(&mut viewer, Reply::default(), |message| sent.encode(message.as_object().unwrap(), |_| true, |_| true)).is_none_or(|text| !text.contains("Logic")));
        sent.reset();
        viewer[RECORD_UNSENT] = json!(true);
        assert!(viewer_message(&mut viewer, Reply::default(), |message| sent.encode(message.as_object().unwrap(), |_| true, |_| true)).unwrap().contains("Logic"));
    }
}
