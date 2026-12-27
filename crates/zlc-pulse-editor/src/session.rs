//! The editor's board: connecting, On Pulse, Hold/Step, Stop, Sync and the
//! board's own answers (v2 `PulseEditorPresenter`'s hardware half). Nothing
//! here blocks the window: device work leaves as a [`Job`] the host runs on
//! its device lane (one at a time, in order), SAFE on a lane of its own; each
//! comes back as an [`Outcome`] for [`Editor::deliver`]. A Stop ends the play or
//! the Sync before it: that is answered at once, and what its lane still makes
//! of it is not heard. How a pulse ended the board knows, and tells
//! ([`Editor::board_touched`]).
use std::cell::RefCell;
use std::sync::Arc;

use serde_json::{Value, json};
use zlc_pulse::binding::{apply_config_values, resolve_subpulse_sources};
use zlc_pulse::board::{Board, Fate, Leave, STOPPED};
use zlc_pulse::compile::{CompiledProgram, compile_sequence};
use zlc_pulse::device::{AppliedState, BoardDescription};
use zlc_pulse::json::Json;
use zlc_pulse::model::{Sequence, Target};
use zlc_pulse::remote::DEFAULT_PORT;
use zlc_pulse::scan::{ScanTable, prepare_scan_application, resolve_scan_point, scan_columns_for, scan_rows_from_wire, wire_rows};
use zlc_pulse::{Error, Kind};

use crate::editor::{Answer, CONNECTION_GIVEN, CONNECTION_OFFLINE, CONNECTION_REMOTE, CONNECTION_VIRTUAL, Editor, EditorState};
use crate::project::period_counts;
use crate::text::{SEPARATOR, counted, number};

/// What the board says it is doing, asked rather than remembered (`BoardState`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoardState {
    pub attached: bool,
    /// False when attached but not answering: "I cannot tell" is an answer.
    pub answering: bool,
    pub firing: bool,
    pub loaded: bool,
    pub cursor: Option<u32>,
    pub applied_digest: String,
    pub run_repeats: u64,
    pub scan_repeats: u64,
    pub fault: String,
}

impl BoardState {
    /// `_board_state_for(sequencer)`: one snapshot, one round trip. Whether it plays: what was fired here says it, and
    /// while nothing was, the board.
    pub fn of(board: &Board) -> BoardState {
        let said = board.snapshot();
        let playing = board.playing();
        match said {
            Err(error) => BoardState { attached: true, answering: false, firing: playing == Some(true), fault: error.message, ..Default::default() },
            Ok(snapshot) => BoardState {
                attached: true, answering: true,
                firing: playing.unwrap_or_else(|| snapshot.get("firing").and_then(Json::as_bool) == Some(true)),
                loaded: snapshot.get("loaded").and_then(Json::as_bool).unwrap_or(false),
                cursor: snapshot.get("cursor").and_then(Json::as_int).map(|cursor| cursor as u32),
                applied_digest: snapshot.get("applied_digest").and_then(Json::as_str).unwrap_or("").to_owned(),
                run_repeats: snapshot.get("run_repeats").and_then(Json::as_int).unwrap_or(1) as u64,
                scan_repeats: snapshot.get("scan_repeats").and_then(Json::as_int).unwrap_or(1) as u64,
                fault: String::new(),
            },
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"attached": self.attached, "answering": self.answering, "firing": self.firing, "loaded": self.loaded, "cursor": self.cursor,
               "applied_digest": self.applied_digest, "run_repeats": self.run_repeats, "scan_repeats": self.scan_repeats, "fault": self.fault})
    }
}

/// What an attached board said about itself, and what was dialled.
#[derive(Clone)]
pub struct Facts { pub description: BoardDescription, pub name: String }

type Work = Box<dyn FnOnce() -> Outcome + Send>;

/// Work for one of the host's lanes.
pub enum Job {
    /// The device lane: one at a time, in order.
    Device { work: Work },
    /// SAFE, beside whatever the device lane is doing.
    Safe { work: Work },
    /// The scan program (Python), run by the host's interpreter: `then` is given its table, or why there is none.
    Program { source: String, then: Box<dyn FnOnce(Result<Option<ScanTable>, String>) -> Outcome + Send> },
}

impl Job {
    pub(crate) fn program(client: bool, source: String, fields: Vec<(String, String)>) -> Job {
        let run = source.clone();
        Job::Program { source, then: Box::new(move |table| Outcome { client, came: Came::Program { source: run, fields, table } }) }
    }
}

/// What a command set going on a lane, over with that lane's answer: a board command, by its number, or the scan program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Going { Board(u64), Program }

const UNCONNECTED: &str = "This editor is not connected to a sequencer";
const UNSAVED: &str = "This editor has unsaved changes; save them, or pass discard_changes=true to replace them with the board's pulse";

/// What a play gesture was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Drive { Fire, Hold(usize) }

/// What the editor's command on the device lane does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Doing { Connecting, Starting, Holding, Syncing }

impl Doing {
    pub(crate) fn words(self) -> &'static str {
        match self { Doing::Connecting => "Connecting...", Doing::Starting => "Starting...", Doing::Holding => "Holding...", Doing::Syncing => "Syncing..." }
    }
}

/// One lane's answer, and whether a client asked for it: who is told what came of it.
pub struct Outcome { client: bool, came: Came }

enum Came {
    Connected { operation: u64, mode: String, endpoint: String, released: Option<String>, result: Result<Option<(Arc<Board>, BoardState)>, String> },
    /// `result`: the FIRE's command id.
    Drove { operation: u64, drive: Drive, revision: u64, result: Result<u32, String>, state: BoardState,
            source: Arc<Sequence>, rows: Vec<Vec<u64>>, finite: bool },
    /// `board`: the board this Stop made safe (a Connect may have replaced it since).
    Stopped { operation: u64, result: Result<(), String>, state: BoardState, board: Arc<Board> },
    Synced { operation: u64, discard: bool, result: Result<(Option<AppliedState>, BoardState), String> },
    Polled { operation: u64, epoch: u64, state: BoardState },
    Program { source: String, fields: Vec<(String, String)>, table: Result<Option<ScanTable>, String> },
}

/// The editor's side of its board.
#[derive(Default)]
pub struct BoardLink {
    pub board: Option<Arc<Board>>,
    pub facts: Option<Facts>,
    /// The bare board's target and clock, shown while no pulse is open.
    pub board_target: Option<Arc<Target>>,
    pub board_step_ns: Option<f64>,
    pub state: BoardState,
    pub mode: String,
    pub endpoint: String,
    pub status: String,
    pub word: &'static str,
    /// The apparatus device the board belongs to, when it is one: the
    /// connection is the session's, not this editor's.
    pub locked: Option<String>,
    /// The command on the device lane, by its number, and what it does: until it is delivered, or a Stop ends it.
    pub(crate) busy: Option<(u64, Doing)>,
    /// A Stop has not been answered yet.
    pub stopping: bool,
    /// The number of the latest board command.
    pub(crate) operation: u64,
    /// Bumped when the board changed: a status answer asked before it is stale.
    pub(crate) poll_epoch: u64,
    /// The FIRE this editor sent last, by its command id, until its end is heard: what became of it the board says.
    pub(crate) fired: Option<u32>,
    /// The run that claims the board, when one does.
    pub claimed_by: Option<String>,
    pub held_point: Option<usize>,
    pub held_program: Option<(u64, String)>,
    /// The table text of what was loaded: digest, column names, each row's words.
    pub applied_scan: Option<(String, Vec<String>, Vec<Vec<String>>)>,
    pub(crate) digest: RefCell<(u64, String)>,
    pub(crate) poll_in_flight: bool,
    pub(crate) changed: bool,
}

impl BoardLink {
    pub fn connection_json(&self) -> Value {
        let choices = match &self.locked {
            Some(label) => json!([{"label": label, "value": CONNECTION_GIVEN, "endpoint_editable": false}]),
            None => json!([{"label": "Virtual (sim)", "value": CONNECTION_VIRTUAL, "endpoint_editable": false},
                           {"label": "Remote server", "value": CONNECTION_REMOTE, "endpoint_editable": true},
                           {"label": "Offline (edit only)", "value": CONNECTION_OFFLINE, "endpoint_editable": false}]),
        };
        json!({"choices": choices, "selected": if self.locked.is_some() { CONNECTION_GIVEN } else if self.mode.is_empty() { CONNECTION_OFFLINE } else { &self.mode },
               "endpoint": self.endpoint, "status": if self.status.is_empty() { "not connected" } else { &self.status },
               "status_word": if self.status.is_empty() { "idle" } else { self.word }, "locked": self.locked.is_some()})
    }

    /// `_status_token`: the dot's answer.
    pub fn status_token(&self, editor: &Editor) -> (&'static str, &'static str) {
        let state = &self.state;
        let token = if !state.attached { "idle" } else if !state.answering { "unreachable" } else if state.firing {
            if self.busy.is_none() && (editor.synchronized() || self.holding_this_pulse(editor)) { "running-synced" } else { "running-stale" }
        } else if editor.state.sequence.is_some() { "dirty-ready" } else { "idle" };
        let word = match token { "running-synced" => "running", "running-stale" => "warning", "unreachable" => "error", _ => "idle" };
        (token, word)
    }

    fn holding_this_pulse(&self, editor: &Editor) -> bool {
        self.state.firing && self.held_program.as_ref() == Some(&(editor.revision, self.state.applied_digest.clone()))
            && (self.state.run_repeats, self.state.scan_repeats) == (0, 1)
    }

    /// `_render_run_state`'s control facts.
    pub fn control(&self, editor: &Editor) -> Value {
        let attached = self.board.is_some();
        let live = attached && editor.state.sequence.is_some();
        let idle = self.busy.is_none() && !self.stopping;
        let ok = editor.config_error.is_empty();
        json!({"running": self.state.firing, "synchronized": self.busy.is_none() && editor.synchronized(), "file_dirty": editor.dirty(),
               "can_run": live && idle && ok && self.claimed_by.is_none(), "can_stop": attached && !self.stopping,
               "can_sync": attached && idle, "can_hold": live && idle && ok && self.claimed_by.is_none(),
               "can_step": live && !editor.state.section.scan_rows.is_empty() && idle && ok && self.claimed_by.is_none(),
               "claimed_by": self.claimed_by, "held_point": self.held_point})
    }
}

fn parse_endpoint(endpoint: &str) -> Result<(String, u16), String> {
    let text = endpoint.trim();
    if text.is_empty() { return Err("give the pulse server's address as host:port".into()); }
    match text.rsplit_once(':') {
        Some((host, port)) => Ok((host.trim().to_owned(), port.trim().parse().map_err(|_| format!("{port:?} is not a TCP port"))?)),
        None => Ok((text.to_owned(), DEFAULT_PORT)),
    }
}

/// `_drive_program`: stop what plays (when it plays, or always for Hold), load, fire; the FIRE's command id. With the
/// board's `leave` of when the gesture was made: a Stop since then ends it.
fn drive(board: &Arc<Board>, leave: &Leave, program: Arc<CompiledProgram>, source: Arc<Sequence>, rows: Vec<Vec<u64>>, run_repeats: u64,
         scan_repeats: u64, halt_first: bool) -> zlc_pulse::Result<u32> {
    if halt_first || BoardState::of(board).firing { board.safe()?; }
    board.load(leave, program, Some(source), rows)?;
    Ok(board.fire(leave, run_repeats, scan_repeats)?.1)
}

/// Let `board` go: what went wrong with that, and what may still play there.
fn let_go(board: &Board) -> Option<String> {
    let left = board.close().err()?.message;
    let plays = if board.playing() == Some(true) { " Its pulse server makes it safe once a client disconnects, if it still runs and can; if not, THAT SEQUENCE IS \
                                                    STILL PLAYING and the board must be stopped another way." } else { "" };
    Some(format!("The previous board was let go, but {left}.{plays}"))
}

/// The table words of what a scan loaded: each axis in its own decimals,
/// a digit-wide minus, padded with figure spaces to its widest.
fn applied_scan_text(source: &Sequence, rows: &[Vec<u64>], digest: &str, geometry: &zlc_pulse::wire::StreamerParams)
    -> Option<(String, Vec<String>, Vec<Vec<String>>)> {
    if rows.is_empty() || source.scan_bindings().is_empty() { return None; }
    let columns = scan_columns_for(source, geometry).ok()?;
    let wire: Vec<Vec<i128>> = rows.iter().map(|row| row.iter().map(|v| *v as i128).collect()).collect();
    let values = scan_rows_from_wire(&wire, &columns);
    let mut texts: Vec<Vec<String>> = Vec::new();
    for column in 0..columns.len() {
        let axis: Vec<f64> = values.iter().map(|row| row[column]).collect();
        let mut shown: Vec<String> = axis.iter().map(|v| zlc_core::pyfmt::format_g(*v, 12)).collect();
        if shown.iter().any(|text| text.contains('e')) {
            let digits = shown.iter().map(|text| text.split('e').next().unwrap_or("").chars().filter(char::is_ascii_digit).count()).max().unwrap_or(1);
            shown = axis.iter().map(|v| zlc_core::pyfmt::format_e(*v, digits.saturating_sub(1))).collect();
        } else {
            let decimals = shown.iter().map(|text| text.split_once('.').map_or(0, |(_, fraction)| fraction.len())).max().unwrap_or(0);
            shown = axis.iter().map(|v| format!("{v:.decimals$}")).collect();
        }
        let shown: Vec<String> = shown.into_iter().map(|text| text.replace('-', "\u{2012}")).collect();
        let widest = shown.iter().map(|text| text.chars().count()).max().unwrap_or(0);
        texts.push(shown.into_iter().map(|text| format!("{}{text}", "\u{2007}".repeat(widest - text.chars().count()))).collect());
    }
    let rows_text = (0..values.len()).map(|row| texts.iter().map(|column| column[row].clone()).collect()).collect();
    Some((digest.to_owned(), columns.iter().map(|c| c.name.clone()).collect(), rows_text))
}

impl Editor {
    fn device_available(&mut self) -> Result<(), String> {
        if self.link.busy.is_some() || self.link.stopping { return Err("A pulse command is already in progress".into()); }
        Ok(())
    }

    /// The number of a board command begun now: it is answered by how that comes out.
    fn begin_board(&mut self) -> u64 {
        self.link.operation += 1;
        self.begun = Some(Going::Board(self.link.operation));
        self.link.operation
    }

    /// Put a command on the device lane: `work` makes its outcome, under its number.
    fn submit_device(&mut self, doing: Doing, work: impl FnOnce(u64) -> Came + Send + 'static) {
        let (operation, client) = (self.begin_board(), self.client);
        self.link.busy = Some((operation, doing));
        self.summary_note = None;
        self.jobs.push(Job::Device { work: Box::new(move || Outcome { client, came: work(operation) }) });
    }

    /// The jobs the last commands produced, for the host's lanes.
    pub fn take_jobs(&mut self) -> Vec<Job> { std::mem::take(&mut self.jobs) }

    /// What the last command set going, if it is not answered with that.
    pub fn begun(&self) -> Option<Going> { self.begun }

    /// How what was set going came out, since this was last asked.
    pub fn take_settled(&mut self) -> Vec<(Going, Answer)> { std::mem::take(&mut self.settled) }

    /// Whether the attached board changed since the last call (the host
    /// moves Stop all's SAFE action with it), and the board now.
    pub fn take_board_change(&mut self) -> Option<Option<Arc<Board>>> {
        if !std::mem::take(&mut self.link.changed) { return None; }
        Some(self.link.board.clone())
    }

    pub fn board(&self) -> Option<&Arc<Board>> { self.link.board.as_ref() }
    pub fn connection_locked(&self) -> bool { self.link.locked.is_some() }

    /// The run that claims the sequencer, which the editor then may not drive.
    /// The run that claims the board now; true when that changed.
    pub fn set_claimed_by(&mut self, run: Option<String>) -> bool { std::mem::replace(&mut self.link.claimed_by, run) != self.link.claimed_by }

    // ------------------------------------------------------------- the attached board
    /// `board` is this editor's now: the open pulse is put on it, or a new one started for it.
    fn adopt(&mut self, board: Arc<Board>, state: BoardState, mode: &str, endpoint: &str) {
        let description = board.description().clone();
        let name = board.name().to_owned();
        self.link.board = Some(board);
        self.link.fired = None;
        self.link.changed = true;
        self.link.facts = Some(Facts { description: description.clone(), name: name.clone() });
        self.link.mode = mode.to_owned();
        self.link.endpoint = endpoint.to_owned();
        self.revision += 1;
        if self.state.sequence.is_none() {
            self.link.board_target = Some(description.target.clone());
            self.link.board_step_ns = Some(description.time_step_ns());
            if let Err(why) = self.start_new_pulse() { self.warn(why); }
        } else {
            self.align_sequence_to(&description);
        }
        self.link.state = state;
        // v2 _connection_name: what was dialled -- "given", "virtual", "remote <endpoint>".
        let label = if mode == CONNECTION_GIVEN { mode.to_owned() } else { name };
        self.link.status = [label, counted(description.target.ports.len(), "port"), counted(description.target.raw_lanes.len(), "lane"),
                            format!("{} MHz", number(description.clock_hz / 1e6))].join(SEPARATOR);
        self.link.word = "running";
    }

    fn forget(&mut self) {
        if self.link.board.is_some() { self.link.changed = true; }
        self.link.board = None;
        self.link.facts = None;
        self.link.board_target = None;
        self.link.board_step_ns = None;
        self.link.state = BoardState::default();
        self.revision += 1;
    }

    /// The apparatus opened its sequencer device: the session's board.
    pub fn attach_given(&mut self, board: Arc<Board>, label: &str) {
        if let Some(old) = self.link.board.take() && self.link.locked.is_none() && let Some(left) = let_go(&old) { self.warn(left); }
        self.link.locked = Some(label.to_owned());
        // v2 PE:1306: the session's board brings its own Config (the device row's file), which this editor shows as loaded.
        self.config_loaded_path = board.config().source();
        self.config_loaded_values = board.config().values();
        if !self.config_dirty() {
            self.config_path = self.config_loaded_path.clone();
            self.config_rows = Self::rows_of(&self.config_loaded_values);
            self.config_saved_rows = self.config_rows.clone();
        }
        let state = BoardState::of(&board);
        self.adopt(board, state, CONNECTION_GIVEN, "");
    }

    /// The apparatus closed it: the editor is offline again.
    pub fn detach_given(&mut self) {
        if self.link.locked.take().is_none() { return; }
        self.forget();
        self.link.mode = CONNECTION_OFFLINE.into();
        self.link.status = "edit only".into();
        self.link.word = "idle";
    }

    /// `connect_to(mode, endpoint)`, on the device lane.
    pub fn connect(&mut self, mode: &str, endpoint: &str) -> Result<Value, String> {
        if self.link.locked.is_some() { return Err("the experiment session owns this connection".into()); }
        if ![CONNECTION_VIRTUAL, CONNECTION_REMOTE, CONNECTION_OFFLINE].contains(&mode) { return Err(format!("unknown connection mode {mode:?}")); }
        self.device_available()?;
        let target = if mode == CONNECTION_REMOTE { Some(parse_endpoint(endpoint)?) } else { None };
        let previous = self.link.board.clone();
        if let Some(previous) = &previous { previous.let_go(); }
        let (mode_owned, endpoint_owned) = (mode.to_owned(), endpoint.to_owned());
        self.submit_device(Doing::Connecting, move |operation| {
            let released = previous.and_then(|previous| let_go(&previous));
            let result = match (mode_owned.as_str(), target) {
                (CONNECTION_OFFLINE, _) => Ok(None),
                (CONNECTION_REMOTE, Some((host, port))) => Board::remote(&host, port).map(Some),
                _ => Board::virtual_board(None).map(Some),
            }.map(|board| board.map(|board| { let state = BoardState::of(&board); (board, state) }))
             .map_err(|error| error.message);
            Came::Connected { operation, mode: mode_owned, endpoint: endpoint_owned, released, result }
        });
        Ok(json!({"accepted": true}))
    }

    /// `_execution_request`: the executable document, its wire rows and sweeps.
    fn execution_request(&self) -> zlc_pulse::Result<(Arc<Sequence>, Vec<Vec<u64>>, u64)> {
        let source = self.execution_sequence()?;
        let schema: Vec<(String, String)> = source.scan_bindings().iter().map(|b| (b.field_id(), b.unit.clone())).collect();
        let section = &self.state.section;
        if !section.scan_rows.is_empty() && section.scan_fields != schema {
            return Err(Error::new(Kind::Value, "Scan fields or units changed. Generate or open the scan table again."));
        }
        let armed = !section.scan_rows.is_empty() && !source.scan_bindings().is_empty();
        let (geometry, _) = self.compiler_target()?;
        let rows = if armed { wire_rows(&prepare_scan_application(&source, &section.scan_rows, &geometry)?.1)? } else { Vec::new() };
        Ok((Arc::new(source), rows, if armed { section.scan_repeats } else { 1 }))
    }

    fn require_board(&self) -> Result<Arc<Board>, String> {
        if let Some(holder) = &self.link.claimed_by { return Err(format!("device is in use by {holder}")); }
        self.link.board.clone().ok_or_else(|| UNCONNECTED.to_owned())
    }

    /// The attached board's leave to play, of now ([`Board::leave`]).
    pub fn leave(&self) -> Option<Leave> { self.link.board.as_ref().map(|board| board.leave()) }

    /// `request_fire`: On Pulse, with the board's leave of when it was asked for.
    pub(crate) fn fire(&mut self, leave: Option<Leave>) -> Result<Value, String> {
        self.device_available()?;
        if self.state.sequence.is_none() { return Err("No pulse is open".into()); }
        let (board, leave) = (self.require_board()?, leave.ok_or(UNCONNECTED)?);
        // Infinite Run repeats holds the first point. A multi-point scan uses
        // Scan repeats for indefinite cycling; reflect the finite point dwell in the draft.
        if self.scan_armed() && self.state.section.scan_rows.len() > 1 && self.state.sequence.as_ref().is_some_and(|s| s.run_repeats == 0) {
            let sequence = self.state.sequence.as_ref().unwrap().with(|parts| parts.run_repeats = 1).map_err(|error| error.message)?;
            self.edit_state(Some(Arc::new(sequence)), |_| {});
        }
        let (source, rows, sweeps) = self.execution_request().map_err(|error| format!("Cannot load this pulse: {}", error.message))?;
        let (geometry, clock) = self.compiler_target().map_err(|e| e.message)?;
        let run_repeats = source.run_repeats;
        let finite = run_repeats > 0 && sweeps > 0;
        let revision = self.revision;
        self.submit_device(Doing::Starting, move |operation| {
            let result = compile_sequence(&source, &geometry, clock)
                .and_then(|program| drive(&board, &leave, Arc::new(program), source.clone(), rows.clone(), run_repeats, sweeps, false)).map_err(|error| error.message);
            Came::Drove { operation, drive: Drive::Fire, revision, result, state: BoardState::of(&board), source, rows, finite }
        });
        Ok(json!({"accepted": true}))
    }

    /// `hold_scan_point` (None: the row the board is on) and `step_scan_point`.
    pub(crate) fn hold(&mut self, delta: Option<i64>, leave: Option<Leave>) -> Result<Value, String> {
        self.device_available()?;
        if self.state.sequence.is_none() { return Err("No pulse is open".into()); }
        let (board, leave) = (self.require_board()?, leave.ok_or(UNCONNECTED)?);
        if !self.scan_armed() { return Err(if delta.is_some() { "Nothing is held to step" } else { "There is no scan to hold a point of" }.into()); }
        let count = self.state.section.scan_rows.len();
        let point = delta.map(|delta| (self.link.held_point.unwrap_or(0) as i64 + delta).clamp(0, count as i64 - 1) as usize);
        let (source, effective) = match self.scan_points() {
            Ok(prepared) => prepared,
            Err(error) => {
                let held = point.unwrap_or(0);
                self.link.held_point = Some(held);
                self.say_scan(format!("Cannot hold that point: {}", error.message), "error");
                return Err(format!("Cannot hold scan point {}: {}", held + 1, error.message));
            }
        };
        let (geometry, clock) = self.compiler_target().map_err(|e| e.message)?;
        let revision = self.revision;
        self.submit_device(Doing::Holding, move |operation| {
            let at = point.map_or_else(|| board.cursor().map(|cursor| cursor.map_or(0, |cursor| cursor as usize % count.max(1))), Ok);
            let held = at.as_ref().copied().unwrap_or(0);
            let resolved = at.and_then(|held| resolve_scan_point(&source, Some(&effective[held]))).map(Arc::new);
            let result = resolved.and_then(|resolved| compile_sequence(&resolved, &geometry, clock).map(|program| (resolved, Arc::new(program))));
            let (result, source) = match result {
                Ok((resolved, program)) => (drive(&board, &leave, program, resolved.clone(), Vec::new(), 0, 1, true), resolved),
                Err(error) => (Err(error), Arc::new(source)),
            };
            Came::Drove { operation, drive: Drive::Hold(held), revision, result: result.map_err(|error| error.message), state: BoardState::of(&board),
                             source, rows: Vec::new(), finite: false }
        });
        Ok(json!({"accepted": true}))
    }

    /// `stop`: the board's Stop ([`Board::stop`]): SAFE now, whatever the board is doing, never queued behind a command. A
    /// run holding the board refuses it, as v2's device use did: its node is stopped instead, and its own Stop makes the
    /// board safe. The play or the Sync before it is over; a Connect goes on, as only that takes the old board away.
    pub fn stop(&mut self) -> Result<Value, String> {
        let board = self.require_board()?;
        if let Some((ended, _)) = self.link.busy.take_if(|(_, doing)| *doing != Doing::Connecting) { self.settle(Going::Board(ended), Err(STOPPED.into())); }
        let (operation, client) = (self.begin_board(), self.client);
        // Its answer says what became of the pulse.
        self.link.fired = None;
        self.link.stopping = true;
        let safe = board.stop();
        self.jobs.push(Job::Safe { work: Box::new(move || {
            let result = safe().map(|_| ()).map_err(|error| error.message);
            Outcome { client, came: Came::Stopped { operation, result, state: BoardState::of(&board), board } }
        }) });
        Ok(json!({"accepted": true}))
    }

    /// `sync_from_sequencer`: what the board holds back into the editor;
    /// `discard` lets it replace unsaved work (v2 asked first).
    pub fn sync(&mut self, discard: bool) -> Result<Value, String> {
        self.device_available()?;
        let board = self.link.board.clone().ok_or(UNCONNECTED)?;
        self.submit_device(Doing::Syncing, move |operation| {
            let result = board.applied().map(|applied| (applied, BoardState::of(&board))).map_err(|error| error.message);
            Came::Synced { operation, discard, result }
        });
        Ok(json!({"accepted": true}))
    }

    /// `ask_run_state`: one status question when nothing else is in flight.
    pub fn poll(&mut self) {
        if self.link.poll_in_flight || self.link.busy.is_some() || self.link.stopping { return; }
        let Some(board) = self.link.board.clone() else { return };
        self.link.poll_in_flight = true;
        let (operation, epoch) = (self.link.operation, self.link.poll_epoch);
        self.jobs.push(Job::Device { work: Box::new(move || Outcome { client: false, came: Came::Polled { operation, epoch, state: BoardState::of(&board) } }) });
    }

    /// What the board holds or plays changed, whoever changed it or by ending: whether it plays is known at once, and
    /// a status answer asked before it is stale, so ask again. The editor's own command in flight brings its own state.
    pub fn board_touched(&mut self) {
        self.link.poll_epoch += 1;
        if let (None, Some(firing)) = (&self.link.busy, self.link.board.as_ref().and_then(|board| board.playing())) {
            self.adopt_board_state(BoardState { firing, ..self.link.state.clone() });
        }
        self.poll();
    }

    /// The draft as Hold plays a row of it: the executable pulse with the
    /// armed table's fields, and the table quantized as the board plays it.
    fn scan_points(&self) -> zlc_pulse::Result<(Sequence, Vec<Vec<f64>>)> {
        let sequence = self.state.sequence.as_ref().ok_or_else(|| Error::new(Kind::Runtime, "no pulse is open"))?;
        let resolved = self.resolved(sequence)?;
        let source = self.played_scan(&zlc_pulse::binding::resolve_api_parameters(&resolved, None)?)?;
        let (geometry, _) = self.compiler_target()?;
        let effective = prepare_scan_application(&source, &self.state.section.scan_rows, &geometry)?.0;
        Ok((source, effective))
    }

    /// `_validate_control`: compile what On Pulse would play, with the loaded
    /// Config, without touching the board.
    pub fn validate(&self) -> Result<Value, String> {
        let (source, rows, sweeps) = self.execution_request().map_err(|e| e.message)?;
        let filled = apply_config_values(&source, &self.active_config_values(), None).map_err(|e| e.message)?.0;
        let program = self.compile(&filled).map_err(|e| e.message)?;
        Ok(json!({"valid": true, "revision": self.revision, "digest": program.digest(), "duration_seconds": program.duration_seconds,
                  "scan_rows": rows, "scan_repeats": sweeps,
                  "scope": "compilation using loaded Config values; not applied board evidence"}))
    }

    /// `synchronized`: is the board holding what the editor shows?
    pub fn synchronized(&self) -> bool {
        let state = &self.link.state;
        if state.applied_digest.is_empty() || self.state.sequence.is_none() { return false; }
        let shown = {
            let mut cache = self.link.digest.borrow_mut();
            if cache.0 != self.revision + 1 {
                let digest = self.execution_sequence().and_then(|source| self.effective_sequence(&source))
                    .and_then(|effective| self.compile(&effective)).map(|program| program.digest()).unwrap_or_default();
                *cache = (self.revision + 1, digest);
            }
            cache.1.clone()
        };
        if shown.is_empty() || shown != state.applied_digest { return false; }
        if !state.firing { return true; }
        let sweeps = if self.scan_armed() { self.state.section.scan_repeats } else { 1 };
        self.execution_sequence().is_ok_and(|source| state.run_repeats == source.run_repeats && state.scan_repeats == sweeps)
    }

    /// What became of the FIRE this editor sent last, while it is the board's last.
    fn own(&self) -> Option<Fate> {
        let last = self.link.board.as_ref()?.last_fire()?;
        (last.command_id? == self.link.fired?).then_some(last.fate)
    }

    /// What the board does now; whether that changes what the window shows. That a pulse of this editor's failed, or could
    /// not be followed to its end, is told once.
    fn adopt_board_state(&mut self, state: BoardState) -> bool {
        let changed = state != self.link.state;
        self.link.state = state;
        let Some(Fate::Reported(report)) = self.own() else { return changed };
        self.link.fired = None;
        let Some(failure) = report.failure() else { return changed };
        let said = format!("The pulse {failure}");
        self.summary_note = Some(said.clone());
        self.unasked(|editor| editor.warn(said));
        true
    }

    /// v2 `_drive_lease`: a command of this editor's goes on, or its own pulse plays, so no run may take the board
    /// ("device is in use by PulseGUI"). One that is only not known to be over holds nobody off: the board itself
    /// takes nothing new until it has been made safe, and may have to be reconnected for that.
    pub fn drives(&self) -> bool {
        self.link.claimed_by.is_none() && (self.link.busy.is_some() || self.link.stopping || self.own() == Some(Fate::Playing))
    }

    /// One lane's answer, applied if still current; whether what the window shows may have
    /// changed. A status answer that finds the board as it was changes nothing: the window's view
    /// is not made again for it (the status poll asks twice a second).
    pub fn deliver(&mut self, outcome: Outcome) -> bool { self.carry_out(outcome.client, |editor| editor.take_in(outcome.came)) }

    fn take_in(&mut self, came: Came) -> bool {
        match came {
            Came::Polled { operation, epoch, state } => {
                self.link.poll_in_flight = false;
                // The board has changed since it was asked.
                if epoch != self.link.poll_epoch { self.poll(); return false; }
                return operation == self.link.operation && self.link.busy.is_none() && self.adopt_board_state(state);
            }
            Came::Connected { operation, mode, endpoint, released, result } => {
                // Delivered whatever came since (v2 always_deliver): the old board is
                // hung up and the new one dialled, and only this takes the one and drops the other.
                self.command_delivered(operation);
                if let Some(left) = released { self.unasked(|editor| editor.warn(left)); }
                self.forget();
                let came = match result {
                    Ok(None) => {
                        self.link.mode = CONNECTION_OFFLINE.into();
                        self.link.endpoint = endpoint;
                        self.link.status = "edit only".into();
                        self.link.word = "idle";
                        self.report("Disconnected; this editor is now edit only".into())
                    }
                    Ok(Some((board, state))) => {
                        self.adopt(board, state, &mode, &endpoint);
                        Ok(json!({"report": self.link.status}))
                    }
                    Err(error) => {
                        self.link.mode = CONNECTION_OFFLINE.into();
                        self.link.endpoint = endpoint.clone();
                        self.link.status = format!("failed: {error}");
                        self.link.word = "error";
                        let name = if mode == CONNECTION_REMOTE { format!("remote {endpoint}") } else { mode };
                        self.refuse(format!("Cannot connect to {name}: {error}"))
                    }
                };
                self.settle(Going::Board(operation), came);
            }
            Came::Drove { operation, drive, revision, result, state, source, rows, finite } => {
                if !self.command_delivered(operation) { return false; }
                if let Ok(command_id) = result {
                    self.link.fired = Some(command_id);
                    if drive == Drive::Fire { self.summary_note = Some("Started".into()); }
                }
                self.adopt_board_state(state.clone());
                // v2: what the board reports holding IS what this revision plays -- its Config
                // filled in -- not the digest of the editor's own compile.
                let digest = state.applied_digest.clone();
                let came = match (result, drive) {
                    (Ok(fired), Drive::Fire) => {
                        self.link.held_point = None;
                        let geometry = self.compiler_target().map(|(g, _)| g).ok();
                        self.link.applied_scan = geometry.and_then(|geometry| applied_scan_text(&source, &rows, &digest, &geometry));
                        if revision == self.revision { *self.link.digest.borrow_mut() = (revision + 1, digest); }
                        Ok(json!({"command_id": fired, "until_stop": !finite}))
                    }
                    (Ok(_), Drive::Hold(held)) => {
                        let count = self.state.section.scan_rows.len();
                        self.link.held_point = Some(held);
                        self.link.held_program = Some((revision, digest));
                        self.say_scan(format!("Held at scan point {} of {count}", crate::text::figure_padded(&(held + 1).to_string(), &count.to_string())), "task");
                        Ok(json!({"held_point": held, "points": count}))
                    }
                    (Err(error), Drive::Fire) => {
                        let message = format!("Firing stopped: {error}");
                        self.summary_note = Some(message.clone());
                        self.failed(message)
                    }
                    (Err(error), Drive::Hold(held)) => {
                        self.link.held_point = Some(held);
                        self.say_scan(format!("Cannot hold that point: {error}"), "error");
                        self.failed(format!("Cannot hold scan point {}: {error}", held + 1))
                    }
                };
                self.settle(Going::Board(operation), came);
            }
            Came::Stopped { operation, result, state, board } => {
                // No command but another Stop is taken while a Stop goes on: the latest is the last one.
                if operation == self.link.operation { self.link.stopping = false; }
                // Where a Connect goes on, or has come meanwhile, the board this Stop made safe is
                // no longer this editor's, and the Connect says what became of it.
                let here = self.link.busy.is_none() && self.link.board.as_ref().is_some_and(|current| Arc::ptr_eq(current, &board));
                let worked = result.is_ok() && state.answering && !state.firing;
                if here { self.adopt_board_state(state); }
                let came = if worked { if here { self.summary_note = Some("Stopped".into()); } Ok(json!({"stopped": true})) }
                else {
                    let message = match result { Err(error) => format!("Stop failed: {error}"), Ok(()) => "The board did not confirm SAFE".into() };
                    if here { self.summary_note = Some(message.clone()); self.failed(message) } else { Err(message) }
                };
                self.settle(Going::Board(operation), came);
            }
            Came::Synced { operation, discard, result } => {
                if !self.command_delivered(operation) { return false; }
                let came = match result {
                    Err(error) => self.refuse(format!("Cannot sync from the board: {error}")),
                    Ok((applied, state)) => { self.adopt_board_state(state); self.adopt_applied(applied, discard) }
                };
                self.settle(Going::Board(operation), came);
            }
            Came::Program { source, fields, table } => self.scan_program_finished(&source, &fields, table),
        }
        true
    }

    /// What was asked of the board did not come about: where that still plays, or may, the operator is told whoever asked.
    fn failed(&mut self, why: String) -> Answer {
        if self.link.state.firing { self.unasked(|editor| editor.refuse(why)) } else { self.refuse(why) }
    }

    /// A device command is through its lane; false when a Stop has ended it before, and answered for it.
    fn command_delivered(&mut self, operation: u64) -> bool { self.link.busy.take_if(|(going, _)| *going == operation).is_some() }

    /// `_adopt_applied`: the board's pulse as the draft (asked first when it
    /// would replace unsaved work; a board playing this draft, or one row of
    /// its scan as Hold and Step resolved it, keeps the draft and its table).
    fn adopt_applied(&mut self, applied: Option<AppliedState>, discard: bool) -> Answer {
        let Some(applied) = applied else { return self.refuse("The board has no pulse applied yet; there is nothing to sync".into()) };
        let Some(source) = applied.source.clone() else {
            return self.refuse("The board is holding a compiled program it was given without its pulse, so there is nothing an editor can show".into());
        };
        let adopted = applied.authored_source.clone().unwrap_or_else(|| source.clone());
        // The board's wire carries no bracket names: the copy is read under this draft's.
        let adopted = match self.state.sequence.as_ref() { Some(current) => adopted.bracket_names_of(current), None => adopted };
        let playing_this = self.state.sequence.as_ref().is_some_and(|current| {
            **current == *adopted || self.execution_sequence().is_ok_and(|execution| execution == *adopted)
        });
        if playing_this {
            return self.report(format!("Synced from the board{SEPARATOR}{}", period_counts(&source.periods)));
        }
        if let Some(held) = self.link.held_point.filter(|_| self.scan_armed()) {
            let point = self.scan_points().ok().and_then(|(source, effective)| {
                effective.get(held).and_then(|row| resolve_scan_point(&source, Some(row)).ok())
            });
            if point.is_some_and(|point| point == *adopted) {
                return self.report(format!("The board is holding scan point {} of this pulse; the draft and its scan table are kept", held + 1));
            }
        }
        if self.dirty() && !discard {
            if self.client { return self.refuse(UNSAVED.into()); }
            // v2 asked whether to discard (confirm_pulse_discard): the window asks, then syncs again.
            self.ask_sync_discard();
            return Err(UNSAVED.into());
        }
        let geometry = self.compiler_target().map(|(g, _)| g).ok();
        let rows: Vec<Vec<f64>> = match (&geometry, applied.rows.is_empty()) {
            (Some(geometry), false) => scan_columns_for(&source, geometry).map(|columns| {
                let wire: Vec<Vec<i128>> = applied.rows.iter().map(|row| row.iter().map(|v| *v as i128).collect()).collect();
                scan_rows_from_wire(&wire, &columns)
            }).unwrap_or_default(),
            _ => Vec::new(),
        };
        let fields: Vec<(String, String)> = if rows.is_empty() { Vec::new() } else {
            resolve_subpulse_sources(&source, None).map(|s| s.scan_bindings().iter().map(|b| (b.field_id(), b.unit.clone())).collect()).unwrap_or_default()
        };
        let scan_dirty = !self.state.section.scan_source.is_empty();
        let sweeps = applied.scan_repeats;
        let points = applied.rows.len();
        let mut candidate = EditorState { sequence: Some(adopted), section: self.state.section.clone() };
        candidate.section.scan_rows = rows;
        candidate.section.scan_fields = fields;
        candidate.section.scan_source_dirty = scan_dirty;
        candidate.section.scan_repeats = sweeps;
        self.accept_state(candidate);
        self.report(format!("Synced from the board{SEPARATOR}{}{}", period_counts(&source.periods),
                            if points > 0 { format!("{SEPARATOR}{}", counted(points, "scan point")) } else { String::new() }))
    }
}
