//! The pulse board an application drives: the virtual board (the device on
//! its memory twin, played at wall time into a simulated world) or a remote
//! pulse server. One surface for both, the one the editor's On Pulse, a
//! node's `pulse_run` and Stop all use.
//!
//! The virtual board is v2's `VirtualPulseStreamer`: the real `PulseStreamer`
//! on a memory transport that does not finish by itself, and a playback thread
//! that advances STATUS and CURSOR the way the RTL does, one run at a time,
//! handing each run to the [`World`] (the simulation's `simulation.board`).
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};

use zlc_core::journal::{self, json, Value};

use crate::codec::sequence_to_tree;
use crate::compile::CompiledProgram;
use crate::device::{AppliedState, BoardDescription, ConfigHolder, DoneReport, PulseStreamer, SafeReadback, Snapshot};
use crate::error::{Error, Kind, Result, repr};
use crate::json::Json;
use crate::manifest::target_from_config;
use crate::model::Sequence;
use crate::remote::RemotePulseStreamer;
use crate::schedule::{run_duration_seconds, trigger_edge_ticks, trigger_windows_by_channel};
use crate::transport::{Event, MemoryRegisterTransport, RegisterTransport};
use crate::wire::{STATUS_DONE, STATUS_ERROR, STATUS_RUNNING, load_streamer_config, require_streamer_config};

/// The world side of the virtual board: what one played run does.
pub trait World: Send + Sync {
    /// Play one run from now (its [`run_timeline`]); answer when its physical
    /// duration has passed or `stop` was set. `begins`: when the board begins it,
    /// in ticks of its own clock, by which one run follows another without a gap
    /// however late this computer comes to play it.
    fn play_run(&self, timeline: &Json, begins: u64, stop: &Arc<Event>) -> Result<()>;
    /// The board went SAFE.
    fn safe(&self) {}
}

fn int(value: impl Into<i128>) -> Json { Json::Int(value.into()) }

/// One run's timeline for the world (`SimulationWorld.fire`'s input): every
/// digital output's high windows and every DAC bus's actions, in board ticks.
pub fn run_timeline(program: &CompiledProgram, point: Option<&[u64]>) -> Result<Json> {
    let table: Option<Vec<Vec<u64>>> = point.map(|point| vec![point.to_vec()]);
    let channels: Vec<&str> = program.logical_digital_outputs.iter().map(|(key, _)| key.as_str()).collect();
    let windows = trigger_windows_by_channel(program, &channels, table.as_deref(), 1, 1)?;
    let point = point.unwrap_or(&[]);
    let durations = program.resolved_durations(point)?;
    let visits = program.frame_visits(point, None)?;
    let mut buses = Vec::new();
    for (bus_index, name) in program.bus_names.iter().enumerate() {
        let safe = program.bus_safe_values[bus_index];
        let delay = program.bus_delays.iter().find(|item| item.bus_index as usize == bus_index).map_or(0, |item| item.delay_ticks);
        let actions: Vec<_> = program.bus_actions.iter().filter(|action| action.bus_index as usize == bus_index).collect();
        let steps = visits.iter().filter_map(|(row, start)| actions.iter().find(|action| action.row as usize == *row).map(|action| {
            Json::Array(vec![int(*start as i128), int(durations[*row]), Json::str(action.mode.name()), int(program.resolved_bus_value(action, point))])
        })).collect();
        let final_value = actions.iter().max_by_key(|action| action.row).map_or(safe, |action| program.resolved_bus_value(action, point));
        buses.push(Json::object(vec![("name", Json::str(name)), ("safe", int(safe)), ("delay_ticks", int(delay)), ("final", int(final_value)),
                                     ("steps", Json::Array(steps))]));
    }
    let seconds = run_duration_seconds(program, table.as_deref(), 1, 1)?;
    Ok(Json::object(vec![
        ("clock_hz", Json::Float(program.clock_hz)),
        ("duration_ticks", int((seconds * program.clock_hz).round_ties_even() as i128)),
        ("windows", Json::Object(windows.into_iter().map(|(name, spans)| {
            (name, Json::Array(spans.into_iter().map(|(start, end)| Json::Array(vec![int(start as i128), int(end as i128)])).collect()))
        }).collect())),
        ("buses", Json::Array(buses)),
    ]))
}

fn guard<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> { mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) }

/// One FIRE as its world plays it, until its end or until `stop` is set; `finished` once its thread is through with it.
#[derive(Clone)]
struct Playback { stop: Arc<Event>, finished: Arc<Event>, error: Arc<Mutex<Option<String>>> }

/// The device on its memory twin, played at wall time.
pub struct VirtualBoard {
    streamer: PulseStreamer,
    memory: Arc<MemoryRegisterTransport>,
    world: Mutex<Option<Arc<dyn World>>>,
    playback: Mutex<Option<Playback>>,
}

impl VirtualBoard {
    /// The deployed board's geometry and wiring (its streamer config and
    /// manifest), on a memory twin; opened.
    pub fn open(config_path: Option<&Path>) -> Result<VirtualBoard> {
        let found = load_streamer_config(config_path)?;
        let Some(source) = found.source.clone() else {
            return Err(Error::new(Kind::Runtime, "no streamer config was found, so the virtual board geometry is unknown"));
        };
        let config = require_streamer_config(&source)?;
        let target = target_from_config(&config, None, None)?;
        let memory = Arc::new(MemoryRegisterTransport::new(&config.params, false, false)?);
        let streamer = PulseStreamer::new(memory.clone() as Arc<dyn RegisterTransport>, config.params, config.clock_hz, target)?;
        streamer.open()?;
        Ok(VirtualBoard { streamer, memory, world: Mutex::new(None), playback: Mutex::new(None) })
    }

    pub fn set_world(&self, world: Option<Arc<dyn World>>) { *guard(&self.world) = world; }

    /// What the device says; it plays for as long as its world does, too.
    fn snapshot(&self) -> Snapshot {
        let said = self.streamer.snapshot();
        Snapshot { firing: said.firing || guard(&self.playback).as_ref().is_some_and(|playback| !playback.finished.is_set()), ..said }
    }

    /// FIRE, and its command id. The world has it to play from when it is sent: a SAFE from then on ends it there.
    fn fire(&self, run_repeats: u64, scan_repeats: u64, sending: impl FnOnce() -> Result<()>) -> Result<(AppliedState, u32)> {
        let playback = Playback { stop: Event::new(), finished: Event::new(), error: Arc::default() };
        let fired = self.streamer.fire_announcing(run_repeats, scan_repeats, || {
            sending()?;
            *guard(&self.playback) = Some(playback.clone());
            Ok(())
        });
        let playing = fired.and_then(|applied| {
            let (played, memory, world) = (playback.clone(), self.memory.clone(), guard(&self.world).clone());
            let (program, rows) = (applied.program.clone(), applied.rows.clone());
            std::thread::Builder::new().name("zlc-virtual-world".into()).spawn(move || {
                let outcome = play(&program, &rows, run_repeats, scan_repeats, world.as_deref(), &played.stop, &memory);
                if let Err((failure, cursor)) = outcome {
                    *guard(&played.error) = Some(failure.message);
                    let _ = memory.publish_execution_readback(STATUS_ERROR, cursor);
                }
                played.finished.set();
            }).map_err(|failure| Error::new(Kind::Runtime, format!("cannot start the virtual world playback: {failure}")))?;
            Ok((applied, self.streamer.fire_command_id()))
        });
        // No world plays what came to nothing.
        if playing.is_err() { playback.finished.set(); }
        playing
    }

    /// The report of FIRE `command_id` (None: the last) once it is over; None when it was stopped.
    fn wait_done(&self, command_id: Option<u32>) -> Result<Option<DoneReport>> {
        let playback = guard(&self.playback).clone();
        let Some(report) = self.streamer.wait_done(None, command_id)? else { return Ok(None) };
        let Some(Playback { finished, error, .. }) = playback.filter(|_| report.ended()) else { return Ok(Some(report)) };
        // The next FIRE needs its thread gone, too.
        finished.wait(None);
        // Its status says only that the world failed it.
        Ok(Some(match guard(&error).take() {
            Some(failure) => DoneReport { observer_error: format!("virtual world playback failed: {failure}"), ..report },
            None => report,
        }))
    }

    fn safe(&self) -> Result<SafeReadback> {
        let readback = self.streamer.safe();
        let playback = guard(&self.playback).clone();
        let stopped = playback.is_none_or(|Playback { stop, finished, .. }| { stop.set(); finished.wait(Some(Duration::from_secs(2))) });
        if let Some(world) = guard(&self.world).clone() { world.safe(); }
        let readback = readback?;
        if !stopped { return Err(Error::new(Kind::Runtime, "virtual world playback did not stop")); }
        Ok(readback)
    }
}

/// The clock of this program's virtual boards, in ticks of `clock_hz`.
fn board_clock(clock_hz: f64) -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    (START.get_or_init(Instant::now).elapsed().as_secs_f64() * clock_hz) as u64
}

/// Wait out one run's physical duration, or until stopped. `begins`: when the board begins it, then when it
/// begins the next.
fn play_one(program: &CompiledProgram, point: Option<&[u64]>, world: Option<&dyn World>, stop: &Arc<Event>,
            timelines: &mut Vec<Option<Json>>, row: usize, begins: &mut u64) -> Result<bool> {
    if stop.is_set() { return Ok(false); }
    let started = Instant::now();
    if let Some(world) = world {
        if timelines[row].is_none() { timelines[row] = Some(run_timeline(program, point)?); }
        let timeline = timelines[row].as_ref().expect("made");
        world.play_run(timeline, *begins, stop)?;
        *begins += timeline.get("duration_ticks").and_then(Json::as_int).expect("a timeline has its length") as u64;
    }
    let table: Option<Vec<Vec<u64>>> = point.map(|point| vec![point.to_vec()]);
    let duration = Duration::from_secs_f64(run_duration_seconds(program, table.as_deref(), 1, 1)?.max(0.0));
    Ok(!stop.wait(Some(duration.saturating_sub(started.elapsed()))))
}

/// The RTL's walk: each row for `run_repeats` runs (0: the first row until
/// Stop), the table `scan_repeats` times (0: until Stop); CURSOR counts row
/// visits, DONE after the last.
fn play(program: &CompiledProgram, rows: &[Vec<u64>], run_repeats: u64, scan_repeats: u64, world: Option<&dyn World>, stop: &Arc<Event>,
        memory: &MemoryRegisterTransport) -> std::result::Result<(), (Error, u32)> {
    let points: Vec<Option<&[u64]>> = if rows.is_empty() { vec![None] } else { rows.iter().map(|row| Some(row.as_slice())).collect() };
    let mut timelines = vec![None; points.len()];
    let mut begins = board_clock(program.clock_hz);
    let mut cursor: u32 = 0;
    let fail = |error: Error, cursor: u32| (error, cursor);
    if run_repeats == 0 {
        while play_one(program, points[0], world, stop, &mut timelines, 0, &mut begins).map_err(|e| fail(e, cursor))? {}
        return Ok(());
    }
    let mut sweep = 0;
    while scan_repeats == 0 || sweep < scan_repeats {
        for (row, point) in points.iter().enumerate() {
            for _ in 0..run_repeats {
                if !play_one(program, *point, world, stop, &mut timelines, row, &mut begins).map_err(|e| fail(e, cursor))? { return Ok(()); }
            }
            if stop.is_set() { return Ok(()); }
            if scan_repeats != 0 && sweep + 1 == scan_repeats && row + 1 == points.len() {
                let _ = memory.publish_execution_readback(STATUS_DONE, cursor);
                return Ok(());
            }
            cursor = cursor.wrapping_add(1);
            if !memory.publish_execution_readback(STATUS_RUNNING, cursor).map_err(|e| fail(e, cursor))? { return Ok(()); }
        }
        sweep += 1;
    }
    Ok(())
}

enum Link { Virtual(VirtualBoard), Remote(RemotePulseStreamer) }

impl Link {
    fn safe(&self) -> Result<SafeReadback> { match self { Link::Virtual(board) => board.safe(), Link::Remote(client) => client.safe() } }
}

/// What became of a FIRE. The board follows each it sends to its end and keeps its last one's: a FIRE is over when
/// it has ended, whether or not anybody asked, and whoever asks is told, as often as it asks.
#[derive(Clone, Debug, PartialEq)]
pub enum Fate {
    /// The board plays it.
    Playing,
    /// Its report: one that failed has been made safe since. One that could not be followed to its end
    /// ([`DoneReport::ended`]), or did not go safe, may still play, until more is known.
    Reported(DoneReport),
    /// The board was made safe, here or for another client of its server, before it ended: it reports nothing.
    Safed,
}

impl Fate {
    /// Whether the FIRE is known to be over.
    pub fn over(&self) -> bool { match self { Fate::Playing => false, Fate::Reported(report) => report.ended(), Fate::Safed => true } }
}

/// A FIRE of this application's, and what became of it: it plays from when it is sent until it is known to be over.
#[derive(Clone, Debug, PartialEq)]
pub struct Fired {
    /// Its own among all that this program sends, to whatever board, from when it is sent.
    pub number: u64,
    /// By which its board knows it, once that has answered.
    pub command_id: Option<u32>,
    pub fate: Fate,
}

impl Fired {
    /// What a sentence calls it.
    pub fn name(&self) -> String { self.command_id.map_or_else(|| "a FIRE the board has not answered".to_owned(), |command_id| format!("FIRE {command_id}")) }

    /// That it may still play, and why nobody knows; None while it plays, and once it is over.
    fn lost(&self) -> Option<String> {
        let Fate::Reported(report) = &self.fate else { return None };
        report.failure().filter(|_| !report.ended()).map(|failure| format!("{} {failure}", self.name()))
    }
}

/// Counts [`Fired::number`].
static FIRES: AtomicU64 = AtomicU64::new(1);

/// Why what a Stop has ended came to nothing, and what was asked of a board that is let go.
pub const STOPPED: &str = "a Stop came after this was asked for and ended it";
pub const LET_GO: &str = "the board this was asked of has been let go";

/// Leave to play on a board, taken when a play is asked for ([`Board::leave`]) and shown when it begins. It stands until it
/// is taken back, and then says why. The board's next Stop takes back all that it has given ([`Board::stop`]): what was asked
/// for before that, begun or not, plays no more. A board let go gives none that stands ([`Board::let_go`]).
#[derive(Clone, Default)]
pub struct Leave(Arc<OnceLock<&'static str>>);

impl Leave {
    fn stands(&self) -> Result<()> { self.0.get().map_or(Ok(()), |why| Err(Error::new(Kind::Interrupted, *why))) }

    /// Why a LOAD or a FIRE came to nothing: what took its leave back and cut it off, rather than what that made of it on the way.
    fn cut(&self, error: Error) -> Error { self.stands().err().unwrap_or(error) }
}

/// What the board holds and plays, as whoever aligns to its triggers needs it (`revision` counts every change), and
/// when that was sent and answered (this computer's clock, microseconds since the Unix epoch).
#[derive(Clone)]
struct Play {
    revision: u64,
    /// What the board said it holds after its last LOAD or FIRE.
    held: Option<AppliedState>,
    /// Whether the last FIRE was of what it holds: not once something else has been loaded.
    fired: bool,
    run_repeats: u64,
    scan_repeats: u64,
    sent_us: u64,
    answered_us: u64,
    /// The last FIRE, kept through a LOAD.
    last: Option<Fired>,
}

impl Play {
    /// `pulse_schedule`'s word: what the board holds has not been fired (`loaded`), or what became of its FIRE, which
    /// plays until it is known to be over -- and until then nothing else is loaded.
    fn state(&self) -> &'static str {
        match &self.last {
            Some(last) if !last.fate.over() => "playing",
            Some(Fired { fate: Fate::Safed, .. }) if self.fired => "stopped",
            Some(_) if self.fired => "done",
            _ if self.held.is_some() => "loaded",
            _ => "none",
        }
    }

    /// Nothing new is sent while the last FIRE is not known to be over.
    fn free(&self) -> Result<()> {
        let Some(last) = self.last.as_ref().filter(|last| !last.fate.over()) else { return Ok(()) };
        Err(Error::new(Kind::Runtime, match last.lost() {
            Some(lost) => format!("{lost}; nothing new is sent to the board until it has been made safe (pulse_stop) or connected again"),
            None => format!("{} is still playing, so nothing new is sent to the board; pulse_wait_done answers once it has ended, pulse_stop ends it now", last.name()),
        }))
    }

    /// What is known now of FIRE `number`, while that is the last: it moves only on, from playing to lost to over. Whether
    /// it did.
    fn told(&mut self, number: u64, now: Fate) -> bool {
        let Some(last) = self.last.as_mut().filter(|last| last.number == number && !last.fate.over()) else { return false };
        let news = now.over() || (last.fate == Fate::Playing && now != Fate::Playing);
        if news { last.fate = now; }
        news
    }

    /// What became of the last FIRE, which did not report: what its board says of it now (`said`, a snapshot that plays
    /// nothing), or `why` nothing is known.
    fn without_report(&self, said: Option<&Json>, why: String) -> Fate {
        let command_id = self.last.as_ref().and_then(|last| last.command_id).unwrap_or(0);
        let waited = Duration::from_micros(journal::now_us().saturating_sub(self.sent_us));
        let report = DoneReport::without(command_id, waited, said.unwrap_or(&Json::Null), why);
        // A board that neither plays nor says how it ended was made safe.
        if !report.ended() && report.status & STATUS_RUNNING == 0 { Fate::Safed } else { Fate::Reported(report) }
    }
}

/// What is played, and whoever is told each change of it ([`Board::on_change`]): under one lock, so that who finds a
/// change finds it told. `stopping`: how many are making the board safe now ([`Safing`]). `leave`: what a play that is asked
/// for now has to show when it begins.
struct Kept { play: Play, watchers: Vec<Box<dyn Fn(u64) -> bool + Send>>, stopping: u32, leave: Leave }

/// The board is being made safe, counted in [`Kept::stopping`] from when that is asked for until it is done or given up:
/// nothing is fired meanwhile, and nobody else says what became of the last FIRE.
struct Safing<B: Deref<Target = Board>>(B);

impl<B: Deref<Target = Board>> Drop for Safing<B> {
    fn drop(&mut self) {
        guard(&self.0.kept).stopping -= 1;
        self.0.changed.notify_all();
    }
}

/// One scan point as a trigger lane plays it: when the lane rises after the point begins, and
/// how long the point lasts (seconds, exact multiples of the board's tick).
pub struct TriggerPoint { pub rising: Vec<f64>, pub duration: f64 }

/// The rising edges of `lane` (a raw lane, `ch11`, or a port key) at every point of `rows`, in
/// the order the table is played. An edge a lane delay carries past its point's end stays with
/// the point that made it.
pub fn trigger_points(program: &CompiledProgram, rows: &[Vec<u64>], lane: &str) -> Result<Vec<TriggerPoint>> {
    let table = (!rows.is_empty()).then_some(rows);
    let edges = trigger_edge_ticks(program, &[lane], table, 1, 1, None)?.remove(0).1;
    let mut rising = edges.into_iter().step_by(2).peekable();
    let single = [Vec::new()];
    let played: &[Vec<u64>] = if rows.is_empty() { &single } else { rows };
    let (mut points, mut start) = (Vec::with_capacity(played.len()), 0u128);
    for (index, row) in played.iter().enumerate() {
        let ticks = program.frame_ticks(row)?;
        let (end, last) = (start + ticks, index + 1 == played.len());
        let mut offsets = Vec::new();
        while let Some(tick) = rising.next_if(|tick| last || *tick < end) { offsets.push((tick - start) as f64 / program.clock_hz); }
        points.push(TriggerPoint { rising: offsets, duration: ticks as f64 / program.clock_hz });
        start = end;
    }
    Ok(points)
}

/// One attached board, as the application holds it.
pub struct Board { link: Link, description: BoardDescription, name: String, kept: Mutex<Kept>,
                   /// Told whenever what is kept changed.
                   changed: Condvar,
                   /// The schedules worked out from what the board holds (revision, lane, points): each is walked once,
                   /// however many readers it has.
                   schedules: Mutex<Vec<(u64, String, Json)>> }

const NOTHING: Play = Play { revision: 0, held: None, fired: false, run_repeats: 0, scan_repeats: 0, sent_us: 0, answered_us: 0, last: None };

/// Between two questions after a FIRE that is not known to be over.
const AGAIN: Duration = Duration::from_secs(1);

/// How long a remote server may take to answer a connect.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

impl Board {
    /// Shared from the start: by the application, and by whoever waits for the end of what it plays.
    fn new(link: Link, description: BoardDescription, name: String) -> Arc<Board> {
        let kept = Kept { play: NOTHING, watchers: Vec::new(), stopping: 0, leave: Leave::default() };
        Arc::new(Board { link, description, name, kept: Mutex::new(kept), changed: Condvar::new(), schedules: Mutex::default() })
    }

    pub fn virtual_board(config_path: Option<&Path>) -> Result<Arc<Board>> {
        let board = VirtualBoard::open(config_path)?;
        let description = board.streamer.describe()?;
        Ok(Self::new(Link::Virtual(board), description, "virtual".into()))
    }

    /// A pulse server at `host:port` (v2's `pulse_server` or `zlc-pulse-server`).
    pub fn remote(host: &str, port: u16) -> Result<Arc<Board>> {
        let client = RemotePulseStreamer::new(host, port, None, CONNECT_TIMEOUT)?;
        client.open()?;
        let description = match client.describe() { Ok(description) => description, Err(error) => { let _ = client.close(); return Err(error); } };
        Ok(Self::new(Link::Remote(client), description, format!("remote {host}:{port}")))
    }

    /// Take a remote board back after another client held it (the server SAFEs
    /// the one it drops first); a virtual board is always this application's.
    /// Whatever this application last played was stopped meanwhile, and the
    /// board holds what it now says it holds.
    pub fn rejoin(&self) -> Result<()> {
        let Link::Remote(client) = &self.link else { return Ok(()) };
        self.ending(Fate::Safed, || {
            client.refuse(None);
            client.disconnect();
            client.open()
        })?;
        self.holds(journal::now_us());
        Ok(())
    }

    /// Another client of the board's pulse server holds it (`reason`: who, and what takes it
    /// back), or it no longer does (None). Held elsewhere, this application's client sends the
    /// server nothing -- a request would take the board over -- and every call answers `reason`;
    /// what this application last played was stopped by the takeover (the server names another
    /// owner once it has made the board safe), and what the board holds now is not this
    /// application's to tell. A virtual board is always this application's.
    pub fn hold_elsewhere(&self, reason: Option<String>) {
        let Link::Remote(client) = &self.link else { return };
        if reason.is_none() || client.refusal().is_some() { return client.refuse(reason); }
        let _ = self.ending(Fate::Safed, || { client.refuse(reason); Ok(()) });
        self.change(|Kept { play, .. }| { play.held = None; true });
    }

    /// Why this application's client sends the board nothing now ([`Board::hold_elsewhere`]).
    pub fn held_elsewhere(&self) -> Option<String> {
        match &self.link { Link::Virtual(_) => None, Link::Remote(client) => client.refusal() }
    }

    /// This application's end of the board's command lane while connected (`ip:port`): the
    /// address the board's pulse server names when this application owns the board.
    pub fn client_address(&self) -> Option<std::net::SocketAddr> {
        match &self.link { Link::Virtual(_) => None, Link::Remote(client) => client.local_address() }
    }

    /// Do what makes the board safe. Then what this application played has stopped, and of a FIRE that was not over `then` is
    /// what became; when it could not be done, that FIRE may still play. Until then nobody else says what
    /// became of it, and nothing is fired: the last FIRE is the one that this has ended.
    fn ending<T>(&self, then: Fate, make_safe: impl FnOnce() -> Result<T>) -> Result<T> {
        guard(&self.kept).stopping += 1;
        let _safing = Safing(self);
        let made = make_safe();
        self.change(|Kept { play, .. }| {
            let Some(number) = play.last.as_ref().map(|last| last.number) else { return false };
            let now = match (&made, then) {
                (Ok(_), then) => then,
                (Err(error), Fate::Reported(failed)) => play.without_report(None, format!("{}; the board did not go safe: {}", failed.fault(), error.message)),
                (Err(error), _) => play.without_report(None, format!("the board did not go safe: {}", error.message)),
            };
            play.told(number, now)
        });
        made
    }

    /// What did not come about may have begun all the same: the board is made safe, and `error` says so where it was not,
    /// and why, unless both failed on the board's connection, whose end `error` is.
    pub(crate) fn cleared(&self, mut error: Error) -> Error {
        if let Err(safe) = self.safe() {
            error.message += "; SAFE also failed";
            if (error.kind, safe.kind) != (Kind::Connection, Kind::Connection) { error.message += &format!(": {}", safe.message); }
        }
        error
    }

    /// What the board holds from `sent_us` on is what it says it holds, and nobody here has fired that.
    fn holds(&self, sent_us: u64) {
        let held = self.applied().ok().flatten();
        self.change(|Kept { play, .. }| { *play = Play { revision: play.revision, held, sent_us, last: play.last.take(), ..NOTHING }; true });
    }

    /// What was dialled: "virtual" or "remote host:port".
    pub fn name(&self) -> &str { &self.name }
    pub fn description(&self) -> &BoardDescription { &self.description }
    pub fn is_virtual(&self) -> bool { matches!(self.link, Link::Virtual(_)) }

    /// The world a virtual board plays into (ignored by a remote one).
    pub fn set_world(&self, world: Option<Arc<dyn World>>) { if let Link::Virtual(board) = &self.link { board.set_world(world); } }

    pub fn config(&self) -> &ConfigHolder {
        match &self.link { Link::Virtual(board) => board.streamer.config(), Link::Remote(client) => client.config() }
    }

    /// Leave for a play that is asked for now.
    pub fn leave(&self) -> Leave { guard(&self.kept).leave.clone() }

    /// What is kept, once nobody is making the board safe: whoever is says first what became of the last FIRE.
    fn settled(&self) -> MutexGuard<'_, Kept> {
        self.changed.wait_while(guard(&self.kept), |kept| kept.stopping > 0).unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether what has this `leave` may begin: not once that has been taken back, nor while the last FIRE is not known to be
    /// over. What is asked for after a Stop begins once that has made the board safe.
    fn begins(&self, leave: &Leave) -> Result<()> {
        leave.stands()?;
        let kept = self.settled();
        leave.stands()?;
        kept.play.free()
    }

    /// LOAD a program (and its table), with the `leave` of the play it is for. Refused once a Stop has taken that back, and
    /// while the last FIRE is not known to be over; one that fails leaves the board safe.
    pub fn load(&self, leave: &Leave, program: Arc<CompiledProgram>, source: Option<Arc<Sequence>>, rows: Vec<Vec<u64>>) -> Result<()> {
        self.begins(leave)?;
        let (began, sent_us, row_count) = (Instant::now(), journal::now_us(), rows.len());
        let loaded = match &self.link { Link::Virtual(board) => board.streamer.load(program, source, rows), Link::Remote(client) => client.load(program, source, rows) };
        self.say("load", json!({"rows": row_count, "ms": began.elapsed().as_secs_f64() * 1e3, "error": loaded.as_ref().err().map(|error| error.message.clone())}));
        let loaded = loaded.map_err(|error| self.cleared(leave.cut(error)));
        self.holds(sent_us);
        loaded
    }

    /// What is kept is now as `to` leaves it. When what the board holds or plays has changed (`to` says, and so does
    /// this), that is a new revision, told to every watcher in the order the changes were made.
    fn change(&self, to: impl FnOnce(&mut Kept) -> bool) -> bool {
        let mut kept = guard(&self.kept);
        let changed = to(&mut kept);
        if changed {
            kept.play.revision += 1;
            kept.play.answered_us = journal::now_us();
            let revision = kept.play.revision;
            kept.watchers.retain(|watcher| watcher(revision));
        }
        drop(kept);
        self.changed.notify_all();
        changed
    }

    /// Counts every LOAD, FIRE, stop and report: what a reader of the schedule compares.
    pub fn revision(&self) -> u64 { guard(&self.kept).play.revision }

    /// Each later change of what the board holds or plays, as it happens: the new revision. Told
    /// by whoever changed it, never asked for; the channel ends when the board is dropped, and a
    /// watcher that drops its end is forgotten at the next change.
    pub fn changes(&self) -> mpsc::Receiver<u64> {
        let (watcher, changes) = mpsc::channel();
        self.on_change(move |revision| watcher.send(revision).is_ok());
        changes
    }

    /// `told` hears each later change of what the board holds or plays (its new revision), from
    /// whoever made it, until it answers false. It passes that on, and asks the board nothing.
    pub fn on_change(&self, told: impl Fn(u64) -> bool + Send + 'static) { guard(&self.kept).watchers.push(Box::new(told)); }

    /// The digital lanes a camera can be triggered from: (raw lane, port key, label), in the target's order.
    pub fn trigger_lanes(&self) -> Vec<(String, String, String)> {
        self.description.target.ports.iter().filter(|port| port.kind == crate::model::PortKind::Digital && port.lanes.len() == 1)
            .map(|port| (port.lanes[0].clone(), port.key.clone(), port.label.clone())).collect()
    }

    /// How often each trigger lane rises in one shot of what the board holds (its table's first
    /// point); None while it holds nothing. With the revision that count is of.
    pub fn trigger_counts(&self) -> Result<(u64, Option<Vec<usize>>)> {
        let Play { revision, held, .. } = guard(&self.kept).play.clone();
        let Some(applied) = held else { return Ok((revision, None)) };
        let lanes = self.trigger_lanes();
        let names: Vec<&str> = lanes.iter().map(|(lane, ..)| lane.as_str()).collect();
        let first: Vec<Vec<u64>> = applied.rows.first().cloned().into_iter().collect();
        let edges = trigger_edge_ticks(&applied.program, &names, (!first.is_empty()).then_some(first.as_slice()), 1, 1, None)?;
        Ok((revision, Some(edges.into_iter().map(|(_, ticks)| ticks.len().div_ceil(2)).collect())))
    }

    /// `pulse_schedule`: what the board holds or plays, for whoever is triggered by `lane`:
    /// `{revision, state: none|loaded|playing|stopped|done, command_id, run_repeats, scan_repeats,
    /// sent_us, answered_us, lane, points: [{rising: [s], duration: s}]}`. A shot is one play of one
    /// point; each point is played `run_repeats` times before the next, the table `scan_repeats`
    /// times (0: without end). A reader that follows it watches [`Board::changes`].
    pub fn trigger_schedule(&self, lane: &str) -> Result<Json> {
        if !self.trigger_lanes().iter().any(|(raw, key, _)| raw == lane || key == lane) {
            return Err(Error::new(Kind::Value, format!("the board has no trigger lane {}", repr(lane))));
        }
        let play = guard(&self.kept).play.clone();
        let mut facts = vec![("revision", int(play.revision)), ("state", Json::str(play.state())),
            ("command_id", play.last.as_ref().and_then(|last| last.command_id.filter(|_| play.fired)).map_or(Json::Null, int)),
            ("run_repeats", int(play.run_repeats)), ("scan_repeats", int(play.scan_repeats)),
            ("sent_us", int(play.sent_us)), ("answered_us", int(play.answered_us)), ("lane", Json::str(lane))];
        let known = guard(&self.schedules).iter().find(|(revision, of, _)| *revision == play.revision && of == lane).map(|(.., points)| points.clone());
        let points = match known {
            Some(points) => points,
            None => {
                let points = match &play.held {
                    Some(applied) => trigger_points(&applied.program, &applied.rows, lane)?,
                    None => Vec::new(),
                };
                let points = Json::Array(points.into_iter().map(|point| Json::object(vec![
                    ("rising", Json::Array(point.rising.into_iter().map(Json::Float).collect())), ("duration", Json::Float(point.duration))])).collect());
                let mut schedules = guard(&self.schedules);
                schedules.retain(|(revision, ..)| *revision == play.revision);
                schedules.push((play.revision, lane.to_owned(), points.clone()));
                points
            }
        };
        facts.push(("points", points));
        Ok(Json::object(facts))
    }

    /// One line of the journal for this board: what was asked of it and what it answered.
    fn say(&self, event: &str, mut facts: Value) {
        facts["board"] = json!(self.name);
        journal::note("board", event, facts);
    }

    /// FIRE what is loaded, with the `leave` of the play it is; the confirmed application and its command id. Refused once
    /// a Stop has taken that back, while the last FIRE is not known to be over, and while the board is being made safe; one
    /// that fails leaves the board safe. It plays from when it is sent: where neither its answer nor that of the SAFE after
    /// it comes, the board may play it still.
    pub fn fire(self: &Arc<Self>, leave: &Leave, run_repeats: u64, scan_repeats: u64) -> Result<(AppliedState, u32)> {
        self.begins(leave)?;
        let number = FIRES.fetch_add(1, Ordering::Relaxed);
        // Whoever follows it is there before it is sent, and begins once this is through with it: no FIRE is without one.
        let (through, began) = mpsc::channel::<()>();
        let board = Arc::downgrade(self);
        std::thread::Builder::new().name("zlc-pulse-report".into()).spawn(move || { let _ = began.recv(); Board::follow(&board, number); })
            .map_err(|error| Error::new(Kind::Runtime, format!("nothing was fired: its end could not be waited for ({error})")))?;
        let mut sent = (Instant::now(), journal::now_us());
        let sending = || {
            let kept = &mut *guard(&self.kept);
            leave.stands()?;
            if kept.stopping > 0 { return Err(Error::new(Kind::Runtime, "the board was made safe while this FIRE was being prepared; it was not sent")); }
            let play = &mut kept.play;
            play.free()?;
            sent = (Instant::now(), journal::now_us());
            (play.sent_us, play.last) = (sent.1, Some(Fired { number, command_id: None, fate: Fate::Playing }));
            Ok(())
        };
        let fired = match &self.link {
            Link::Virtual(board) => board.fire(run_repeats, scan_repeats, sending),
            Link::Remote(client) => client.fire_announcing(run_repeats, scan_repeats, sending),
        };
        // Said once the board has answered: `ms` earlier is when the FIRE was sent.
        self.say("fire", json!({"run_repeats": run_repeats, "scan_repeats": scan_repeats, "ms": sent.0.elapsed().as_secs_f64() * 1e3,
            "command_id": fired.as_ref().ok().map(|(_, id)| *id), "error": fired.as_ref().err().map(|error| error.message.clone())}));
        let fired = fired.map_err(|error| { let error = self.cleared(leave.cut(error)); self.holds(sent.1); error });
        if let Ok((applied, command_id)) = &fired {
            // It has its command id now, and what became of it meanwhile stands.
            self.change(|Kept { play, .. }| {
                let Some(last) = play.last.take_if(|last| last.number == number) else { return false };
                *play = Play { revision: play.revision, held: Some(applied.clone()), fired: true, run_repeats, scan_repeats, sent_us: sent.1, answered_us: 0,
                               last: Some(Fired { command_id: Some(*command_id), ..last }) };
                true
            });
        }
        drop(through);
        fired
    }

    /// The last FIRE this application has sent to the board.
    pub fn last_fire(&self) -> Option<Fired> { guard(&self.kept).play.last.clone() }

    /// Whether the board plays what this application fired last: it does until that is known to be over. None: nothing
    /// was fired here, and only the board can say.
    pub fn playing(&self) -> Option<bool> { guard(&self.kept).play.last.as_ref().map(|last| !last.fate.over()) }

    /// FIRE `number`, while it is the last and not known to be over.
    fn unended(&self, number: u64) -> Option<Fired> { self.settled().play.last.clone().filter(|last| last.number == number && !last.fate.over()) }

    /// What became of FIRE `fired`, whose wait gave no report: the board plays it no more, or (`lost`) could not be asked
    /// or will not say.
    fn unreported(&self, fired: &Fired, lost: Option<Error>) -> Fate {
        let known = |said: Option<&Json>, why: String| guard(&self.kept).play.without_report(said, why);
        match lost {
            Some(error) if error.kind != Kind::Connection => known(None, error.message),
            // One that was not answered was made safe or never begun: an end that the board speaks of is of the one before it.
            lost if fired.command_id.is_none() => lost.map_or(Fate::Safed, |error| known(None, error.message)),
            lost => match self.snapshot() {
                Ok(said) if said.get("firing").and_then(Json::as_bool) == Some(true) => Fate::Playing,
                // It plays no more: the board still knows how it ended, though its report was lost on the way here.
                Ok(said) => known(Some(&said), lost.map_or_else(|| "it plays no more and gave no report".into(), |error| error.message)),
                Err(unsaid) => known(None, lost.unwrap_or(unsaid).message),
            },
        }
    }

    /// FIRE `number` has failed, as `report` says: the board is made safe, whoever fired it, and it is over then. Whether it
    /// is. `tried`: how that went the last time, as the journal has it.
    fn failed(&self, number: u64, report: DoneReport, tried: &mut Option<Option<Error>>) -> bool {
        let _safing = {
            let mut kept = self.settled();
            // Made safe by another hand meanwhile: the board may play the next one.
            if kept.play.last.as_ref().is_none_or(|last| last.number != number || last.fate.over()) { return true; }
            kept.stopping += 1;
            Safing(self)
        };
        if tried.is_none() { self.reported(&report); }
        let began = Instant::now();
        let left = self.ending(Fate::Reported(report), || self.link.safe()).err();
        let over = left.is_none();
        if tried.as_ref() != Some(&left) { self.made_safe(began, left.as_ref()); }
        *tried = Some(left);
        over
    }

    /// The journal's line of a report, when it is read: `elapsed_seconds` after its FIRE is when the board itself was done,
    /// or was found to be.
    fn reported(&self, report: &DoneReport) {
        self.say("report", json!({"command_id": report.command_id, "status": report.status, "elapsed_seconds": report.elapsed_seconds,
            "cursor": report.cursor, "underflow": report.underflow, "observer_error": report.observer_error}));
    }

    /// The journal's line of a SAFE.
    fn made_safe(&self, began: Instant, error: Option<&Error>) {
        self.say("safe", json!({"ms": began.elapsed().as_secs_f64() * 1e3, "error": error.map(|error| error.message.clone())}));
    }

    /// Follow FIRE `number` to its end, and keep what became of it; one that has failed is over once the board has been made
    /// safe ([`Board::failed`]). The board gives a report once: here alone it is asked, and asked again for as long as the
    /// FIRE is not known to be over, unless whoever serves it will not say. That ends with the next FIRE too.
    fn follow(board: &Weak<Board>, number: u64) {
        let mut tried = None;
        while let Some(board) = board.upgrade() {
            let Some(fired) = board.unended(number) else { return };
            let waited = match &board.link { Link::Virtual(board) => board.wait_done(fired.command_id), Link::Remote(client) => client.wait_done(None, fired.command_id) };
            let refused = waited.as_ref().is_err_and(|error| error.kind != Kind::Connection);
            let now = match waited {
                Ok(Some(report)) => Fate::Reported(report),
                // The board is no longer this application's, and its server has made it safe.
                Err(error) if error.kind == Kind::Interrupted => Fate::Safed,
                unsaid => {
                    if board.unended(number).is_none() { return; }
                    board.unreported(&fired, unsaid.err())
                }
            };
            let over = match now {
                Fate::Reported(report) if report.failed() => board.failed(number, report, &mut tried),
                now => {
                    let news = board.change(|Kept { play, .. }| play.told(number, now.clone()));
                    if let (true, Fate::Reported(report)) = (news, &now) { board.reported(report); }
                    now.over()
                }
            };
            if over || refused { return; }
            drop(board);
            std::thread::sleep(AGAIN);
        }
    }

    /// `pulse_wait_done`: FIRE `command_id`'s report, waited for at most `timeout` (None: until it is over); `None`
    /// while it plays. One that was stopped, or is not the board's last, is refused rather than waited on.
    pub fn wait_report(&self, command_id: u32, timeout: Option<Duration>) -> Result<Option<DoneReport>> {
        let until = timeout.map(|timeout| Instant::now() + timeout);
        let mut kept = guard(&self.kept);
        loop {
            let why = match &kept.play.last {
                None => "this board has not fired it".to_owned(),
                Some(last) if last.command_id != Some(command_id) => format!("the board's last is {}", last.name()),
                Some(Fired { fate: Fate::Reported(report), .. }) => return Ok(Some(report.clone())),
                Some(Fired { fate: Fate::Safed, .. }) => "the board was made safe before it finished".to_owned(),
                Some(Fired { fate: Fate::Playing, .. }) => {
                    let left = until.map(|until| until.saturating_duration_since(Instant::now()));
                    if left == Some(Duration::ZERO) { return Ok(None); }
                    // Without a limit it is told of the end; with one, looked at once more when that is reached.
                    kept = match left {
                        None => self.changed.wait(kept).unwrap_or_else(|poisoned| poisoned.into_inner()),
                        Some(left) => self.changed.wait_timeout(kept, left).unwrap_or_else(|poisoned| poisoned.into_inner()).0,
                    };
                    continue;
                }
            };
            return Err(Error::new(Kind::Runtime, format!("FIRE {command_id} can no longer report: {why}")));
        }
    }

    pub fn cursor(&self) -> Result<Option<u32>> {
        match &self.link { Link::Virtual(board) => board.streamer.cursor(), Link::Remote(client) => client.cursor() }
    }

    /// Stop: from now on nothing plays that was asked for before, begun or not, and what is asked for after it begins once
    /// the board is safe. What this answers makes it so, and may wait for that: to be run off a window's turn.
    #[must_use = "the board is made safe by what a Stop answers"]
    pub fn stop(self: &Arc<Self>) -> impl FnOnce() -> Result<SafeReadback> + Send + 'static {
        let safing = {
            let mut kept = guard(&self.kept);
            // A board let go gives no other.
            if kept.leave.0.set(STOPPED).is_ok() { kept.leave = Leave::default(); }
            kept.stopping += 1;
            Safing(self.clone())
        };
        move || safing.0.safe()
    }

    /// The board is let go: from now on it gives no leave that stands, and none that it has given does. What plays there goes
    /// on until the board is made safe, by its [`Board::close`] at the latest.
    pub fn let_go(&self) { let _ = guard(&self.kept).leave.0.set(LET_GO); }

    /// SAFE now; a FIRE that plays is stopped and will not report. One that would not stop may still play. What has leave
    /// to play begins after it all the same: that is the board's Stop to take back.
    pub fn safe(&self) -> Result<SafeReadback> {
        let began = Instant::now();
        let readback = self.ending(Fate::Safed, || self.link.safe());
        self.made_safe(began, readback.as_ref().err());
        readback
    }

    /// What the board says it holds and does (`snapshot()`).
    pub fn snapshot(&self) -> Result<Json> {
        match &self.link { Link::Virtual(board) => Ok(board.snapshot().to_json()), Link::Remote(client) => client.snapshot() }
    }

    pub fn applied(&self) -> Result<Option<AppliedState>> {
        match &self.link { Link::Virtual(board) => Ok(board.streamer.applied()), Link::Remote(client) => client.applied() }
    }

    /// SAFE, then let the connection go. Its error says what may still play there, where anything may: the board did not go
    /// safe, or (a `ConnectionError`) the connection had gone before, so that nobody could be told to make it so.
    pub fn close(&self) -> Result<()> {
        self.let_go();
        let closed = self.ending(Fate::Safed, || match &self.link {
            Link::Virtual(board) => { let _ = board.safe(); board.streamer.close() }
            Link::Remote(client) => client.close(),
        });
        closed.or_else(|error| match self.last_fire().and_then(|last| last.lost()) {
            Some(lost) => Err(Error::new(error.kind, lost)),
            None if error.kind == Kind::Connection => Ok(()),
            None => Err(error),
        })
    }
}

// ------------------------------------------------------------ for a run's caller
/// A board's proven facts as an archive keeps them (v2 `_description_snapshot`).
pub fn description_snapshot(description: &BoardDescription) -> Json {
    Json::object(vec![
        ("clock_hz", Json::Float(description.clock_hz)), ("time_step_ns", Json::Float(description.time_step_ns())),
        ("layout_fingerprint", int(description.layout_fingerprint())),
        ("target_abi_fingerprint", Json::str(description.target.abi_fingerprint())),
        ("geometry", Json::Object(crate::wire::PARAM_FIELDS.iter()
            .map(|name| ((*name).to_owned(), int(description.geometry.get(name).unwrap_or(0)))).collect())),
        ("target", crate::codec::target_to_tree(&description.target)),
    ])
}

/// The board facts, state and played program an archive keeps of one run
/// (v2 `sequencer_archive_snapshot`).
pub fn archive_snapshot(board: &Board, applied: &AppliedState) -> Result<Json> {
    let description = board.description();
    let config = board.config().values();
    let state = board.snapshot()?;
    let keep = ["opened", "config_source", "loaded", "firing", "run_repeats", "scan_repeats", "cursor", "scan_count", "scan_next_chunk",
                "underflow", "status", "applied_digest"];
    let selected = state.as_object().map(|items| items.iter().filter(|(key, _)| keep.contains(&key.as_str())).cloned().collect()).unwrap_or_default();
    let program = &applied.program;
    let mut items = vec![
        ("description", description_snapshot(description)),
        ("config", Json::Object(config.iter().map(|(key, (value, unit))| (key.clone(), Json::Array(vec![Json::Float(*value), Json::str(unit)]))).collect())),
        ("state", Json::Object(selected)),
        ("program", Json::object(vec![
            ("digest", Json::str(program.digest())), ("clock_hz", Json::Float(program.clock_hz)),
            ("duration_seconds", Json::Float(program.duration_seconds)),
            ("loops", Json::Array(program.loops.iter().map(|lp| Json::Array(vec![int(lp.0 as i128), int(lp.1 as i128), int(lp.2 as i128)])).collect())),
            ("rows", Json::Array(applied.rows.iter().map(|row| Json::Array(row.iter().map(|value| int(*value)).collect())).collect())),
            ("run_repeats", int(applied.run_repeats)), ("scan_repeats", int(applied.scan_repeats)),
        ])),
    ];
    if let Some(source) = &applied.source { items.push(("pulse", sequence_to_tree(source))); }
    Ok(Json::object(items))
}
