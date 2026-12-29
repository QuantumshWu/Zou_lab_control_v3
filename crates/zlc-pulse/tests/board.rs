//! The virtual board (the device on its memory twin, played at wall time into
//! a world) and the run surface nodes use. The deployed board's manifest
//! ships with this crate (`fpga/`); no hardware.
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use zlc_pulse::binding::resolve_api_parameters;
use zlc_pulse::board::{Board, Fate, Fired, World, run_timeline};
use zlc_pulse::run::{ApiValues, ScanRows, describe_document, describe_sequence, done_json, load_sequence, read_document};
use zlc_pulse::compile::compile_sequence;
use zlc_pulse::device::DoneReport;
use zlc_pulse::json::Json;
use zlc_pulse::transport::{Event, MemoryRegisterTransport};
use zlc_pulse::wire::{STATUS_DONE, STATUS_ERROR, STATUS_RUNNING, STATUS_UNDERFLOW};

mod line;
use line::Line;

/// A play of `document`, asked for now.
fn run_document(board: &Arc<Board>, document: &Path, values: &ApiValues, scan: Option<&ScanRows>, run_repeats: u64, scan_repeats: u64) -> zlc_pulse::Result<Json> {
    zlc_pulse::run::run_document(board, &board.leave(), document, values, scan, run_repeats, scan_repeats)
}

fn pulses() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("pulses") }

#[derive(Default)]
struct Recorder { runs: Mutex<Vec<Json>>, begins: Mutex<Vec<u64>>, safes: Mutex<u32> }

impl World for Recorder {
    fn play_run(&self, timeline: &Json, begins: u64, stop: &Arc<Event>) -> zlc_pulse::Result<()> {
        self.runs.lock().unwrap().push(timeline.clone());
        self.begins.lock().unwrap().push(begins);
        // The world paces itself: it answers when the run has played.
        let ticks = timeline.get("duration_ticks").and_then(Json::as_int).unwrap() as f64;
        let clock = timeline.get("clock_hz").and_then(Json::as_f64).unwrap();
        stop.wait(Some(Duration::from_secs_f64(ticks / clock)));
        Ok(())
    }
    fn safe(&self) { *self.safes.lock().unwrap() += 1; }
}

#[test]
fn run_timelines_equal_the_worlds_v2_derivation() {
    // D_tools/golden/out_world_v2.timelines.json: v2's program read the way
    // v2's SimulationWorld.fire read it (D's v2_timeline.py), per test pulse.
    let Some(golden) = std::env::var_os("ZLC_PULSE_WORLD_GOLDEN") else { return };
    let golden = zlc_pulse::json::parse(&std::fs::read_to_string(golden).unwrap(), "golden").unwrap();
    let board = Board::virtual_board(None).unwrap();
    let description = board.description().clone();
    for (name, expected) in golden.as_object().unwrap() {
        let (_path, sequence) = read_document(&pulses().join(name)).unwrap();
        let resolved = resolve_api_parameters(&sequence, None).unwrap();
        let program = compile_sequence(&resolved, &description.geometry, description.clock_hz).unwrap();
        let ours = run_timeline(&program, None).unwrap();
        for key in ["clock_hz", "duration_ticks", "buses"] { assert_eq!(ours.get(key), expected.get(key), "{name}: {key}"); }
        for (channel, windows) in expected.get("windows").unwrap().as_object().unwrap() {
            assert_eq!(ours.get("windows").unwrap().get(channel), Some(windows), "{name}: {channel} windows");
        }
    }
    board.close().unwrap();
}

#[test]
fn the_virtual_board_plays_each_run_into_its_world_at_wall_time() {
    let board = Board::virtual_board(None).unwrap();
    let world = Arc::new(Recorder::default());
    board.set_world(Some(world.clone()));
    let document = pulses().join("imaging_template.json");
    let description = describe_document(&document).unwrap();
    let fields = description.get("api_fields").unwrap().as_array().unwrap();
    assert_eq!(fields[0].get("field_id").and_then(Json::as_str), Some("duration:long_before"));
    // 0.01 s for long_before (declared in s); the receipt says it in the field's unit.
    let started = Instant::now();
    let receipt = run_document(&board, &document, &[("duration:long_before".into(), (10.0, "ms".into()))], None, 2, 1).unwrap();
    assert_eq!(receipt.get("api_values").unwrap().get("duration:long_before").and_then(Json::as_f64), Some(0.01));
    let command_id = receipt.get("command_id").and_then(Json::as_int).unwrap() as u32;
    assert!(board.wait_report(command_id, Some(Duration::from_millis(1))).unwrap().is_none(), "still playing");
    let report = board.wait_report(command_id, Some(Duration::from_secs(5))).unwrap().expect("a report");
    let elapsed = started.elapsed().as_secs_f64();
    let answer = done_json(Some(&report));
    assert_eq!(answer.get("status").and_then(Json::as_str), Some("done"), "{answer:?}");
    let runs = world.runs.lock().unwrap().len();
    assert_eq!(runs, 2, "one timeline per run");
    let ticks = world.runs.lock().unwrap()[0].get("duration_ticks").and_then(Json::as_int).unwrap() as f64;
    assert!(elapsed >= 2.0 * ticks / 50e6, "two runs take their physical time: {elapsed} s");
    let begins = world.begins.lock().unwrap().clone();
    assert_eq!(begins[1] - begins[0], ticks as u64, "on the board one run follows the other without a gap");
    assert!(board.safe().unwrap().stable());

    // Run until Stop: SAFE ends the run being played and tells the world.
    let receipt = run_document(&board, &document, &[], None, 0, 1).unwrap();
    let command_id = receipt.get("command_id").and_then(Json::as_int).unwrap() as u32;
    std::thread::sleep(Duration::from_millis(150));
    assert!(world.begins.lock().unwrap()[2] >= begins[1] + ticks as u64, "the next play begins after this one");
    let stopping = Instant::now();
    assert!(board.safe().unwrap().stable());
    assert!(stopping.elapsed() < Duration::from_millis(500), "SAFE reached the run being played");
    assert_eq!(last(&board), Some((Some(command_id), Fate::Safed)), "a stopped run reports nothing");
    assert!(*world.safes.lock().unwrap() >= 2);
    let snapshot = board.snapshot().unwrap();
    assert_eq!(snapshot.get("firing").and_then(Json::as_bool), Some(false));
    board.close().unwrap();
}

fn command_id(receipt: &Json) -> u32 { receipt.get("command_id").and_then(Json::as_int).unwrap() as u32 }

/// The last FIRE, by the command id it was answered with, and what became of it.
fn last(board: &Board) -> Option<(Option<u32>, Fate)> { board.last_fire().map(|last| (last.command_id, last.fate)) }

/// What became of the last FIRE once that is over, which the board finds out by itself.
fn over(board: &Board) -> Fate {
    let until = Instant::now() + Duration::from_secs(10);
    loop {
        let fate = board.last_fire().unwrap().fate;
        if fate.over() { return fate; }
        assert!(Instant::now() < until, "nobody knows that it is over: {fate:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn refusal(result: zlc_pulse::Result<Option<zlc_pulse::device::DoneReport>>) -> String {
    match result { Err(error) => error.message, Ok(report) => panic!("expected a refusal, got {report:?}") }
}

#[test]
fn the_board_keeps_what_became_of_its_last_fire_for_whoever_asks() {
    let board = Board::virtual_board(None).unwrap();
    let document = pulses().join("imaging_template.json");
    let fire = |repeats: u64| run_document(&board, &document, &[], None, repeats, 1).map(|receipt| command_id(&receipt));
    assert!(refusal(board.wait_report(7, Some(Duration::from_millis(1)))).contains("this board has not fired it"));
    let changes = board.changes();
    let first = fire(1).unwrap();
    // While it plays, the next FIRE is refused and says why.
    let busy = fire(1).unwrap_err().message;
    assert!(busy.contains(&format!("FIRE {first} is still playing")), "{busy}");
    assert!(board.wait_report(first, Some(Duration::from_millis(1))).unwrap().is_none(), "still playing");
    // It ends, and nobody has asked: that is told, and the board is free.
    while !board.last_fire().unwrap().fate.over() { changes.recv_timeout(Duration::from_secs(5)).expect("its end is told"); }
    let second = fire(1).unwrap();
    assert_ne!(first, second);
    assert!(refusal(board.wait_report(first, None)).contains(&format!("the board's last is FIRE {second}")));
    // Everybody is told the same, however often.
    let reports: Vec<_> = (0..3).map(|_| { let board = board.clone(); std::thread::spawn(move || board.wait_report(second, Some(Duration::from_secs(5))).unwrap()) }).collect();
    let reports: Vec<DoneReport> = reports.into_iter().map(|waiter| waiter.join().unwrap().expect("its report")).collect();
    assert!(reports.iter().all(|report| *report == reports[0] && report.command_id == second), "{reports:?}");
    assert_eq!(last(&board), Some((Some(second), Fate::Reported(reports[0].clone()))));
    // A LOAD leaves it.
    let held = board.applied().unwrap().unwrap();
    board.load(&board.leave(), held.program.clone(), held.source.clone(), Vec::new()).unwrap();
    assert_eq!(board.wait_report(second, None).unwrap(), Some(reports[0].clone()));
    // A board that could not be read to its end said nothing of a failure, and may still play; one that failed did, read to it or not.
    for (status, word) in [(STATUS_DONE, "done"), (STATUS_RUNNING, "unread"), (STATUS_RUNNING | STATUS_ERROR, "error"), (STATUS_UNDERFLOW, "underflow")] {
        let observer_error = if word == "done" { "" } else { "TimeoutError: no answer" }.into();
        let report = DoneReport { status, observer_error, ..reports[0].clone() };
        assert_eq!((done_json(Some(&report)).get("status").and_then(Json::as_str), Fate::Reported(report).over()), (Some(word), word != "unread"));
    }
    // A waiter blocked on a FIRE that Stop ends is answered at once, not at its timeout.
    let third = fire(0).unwrap();
    let waiter = { let board = board.clone(); std::thread::spawn(move || (Instant::now(), board.wait_report(third, Some(Duration::from_secs(20))))) };
    std::thread::sleep(Duration::from_millis(100));
    board.safe().unwrap();
    let (started, result) = waiter.join().unwrap();
    assert!(started.elapsed() < Duration::from_secs(3), "the waiter was released by SAFE");
    assert!(refusal(result).contains(&format!("FIRE {third} can no longer report")));
    assert_eq!(last(&board), Some((Some(third), Fate::Safed)));
    assert!(refusal(board.wait_report(third, None)).contains("the board was made safe"));
    // After SAFE the board fires again.
    let fourth = fire(1).unwrap();
    assert!(board.wait_report(fourth, Some(Duration::from_secs(5))).unwrap().is_some());
    board.close().unwrap();
}

/// A Stop takes back the leave of all that was asked for before it, wherever that has come to: not begun, loaded, or
/// playing. What the board does to make itself safe on the way of a play takes no one's leave.
#[test]
fn a_stop_ends_whatever_was_asked_for_before_it() {
    let board = Board::virtual_board(None).unwrap();
    let document = pulses().join("imaging_template.json");
    let sequence = read_document(&document).unwrap().1;
    let load = |leave| load_sequence(&board, leave, &sequence, &[], None);
    let (first, second) = (board.leave(), board.leave());
    load(&first).unwrap();
    board.safe().unwrap();
    load(&first).unwrap();
    let playing = board.fire(&first, 0, 1).unwrap().1;
    // From when it is asked for, before the board has been told.
    let safe = board.stop();
    let refused = zlc_pulse::run::run_document(&board, &second, &document, &[], None, 1, 1).unwrap_err();
    assert_eq!((refused.kind, refused.message.as_str()), (zlc_pulse::Kind::Interrupted, zlc_pulse::board::STOPPED));
    assert_eq!(last(&board), Some((Some(playing), Fate::Playing)), "what is refused reaches nothing");
    safe().unwrap();
    assert_eq!(last(&board), Some((Some(playing), Fate::Safed)));
    // Between its LOAD and its FIRE.
    let third = board.leave();
    load(&third).unwrap();
    board.stop()().unwrap();
    assert_eq!(board.fire(&third, 0, 1).unwrap_err().message, zlc_pulse::board::STOPPED);
    assert_eq!(last(&board), Some((Some(playing), Fate::Safed)), "nothing was fired");
    // As it loads or fires: the Stop's answer is the end of it.
    for wait in 0..20 {
        let play = { let (board, leave, document) = (board.clone(), board.leave(), document.clone()); std::thread::spawn(move || zlc_pulse::run::run_document(&board, &leave, &document, &[], None, 0, 1)) };
        std::thread::sleep(Duration::from_micros(500 * wait));
        board.stop()().unwrap();
        assert_ne!(board.playing(), Some(true), "stopped {wait} half milliseconds after it was asked for");
        if let Err(why) = play.join().unwrap() { assert_eq!(why.message, zlc_pulse::board::STOPPED); }
        assert_ne!(board.playing(), Some(true), "nor after its asker has been answered");
    }
    // Asked for after it, a play begins once the board is safe, and is not ended by it.
    let safe = board.stop();
    let after = { let (board, leave, document) = (board.clone(), board.leave(), document.clone()); std::thread::spawn(move || zlc_pulse::run::run_document(&board, &leave, &document, &[], None, 0, 1)) };
    std::thread::sleep(Duration::from_millis(100));
    assert!(!after.is_finished(), "that Stop goes on");
    safe().unwrap();
    let next = command_id(&after.join().unwrap().unwrap());
    assert_eq!(last(&board), Some((Some(next), Fate::Playing)));
    // One that nobody carries out keeps nobody off the board.
    drop(board.stop());
    board.safe().unwrap();
    let next = command_id(&run_document(&board, &document, &[], None, 0, 1).unwrap());
    // A board let go gives no leave that stands, before a Stop of it or after.
    let early = board.leave();
    board.let_go();
    assert_eq!(last(&board), Some((Some(next), Fate::Playing)), "until it is made safe");
    let late = board.leave();
    board.stop()().unwrap();
    let given = [early, late, board.leave()];
    for leave in &given { assert_eq!(load(leave).unwrap_err().message, zlc_pulse::board::LET_GO); }
    assert_eq!(last(&board), Some((Some(next), Fate::Safed)));
    board.close().unwrap();
}

/// What becomes of the words that pass on the way to a server.
#[derive(Clone, Copy)]
enum Way {
    Clear,
    /// The first answer with this in it does not arrive: its connection ends instead.
    Loses(&'static str),
    /// An older server: it will not say what became of a FIRE that it has not answered, and does not say that this plays.
    Older,
}

/// A board in memory behind a [`Line`] on a server of its own, which plays each FIRE at once (`plays`) or not at all; and
/// the `way` to it, that can be cut: its port, and the cut, of the one connection that comes from an address or of everything.
fn served(plays: bool, way: Way) -> (Arc<Line>, zlc_pulse::remote::PulseRemoteServer, u16, impl Fn(Option<SocketAddr>)) {
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    let found = zlc_pulse::wire::load_streamer_config(None).unwrap();
    let config = zlc_pulse::wire::require_streamer_config(found.source.as_ref().unwrap()).unwrap();
    let target = zlc_pulse::manifest::target_from_config(&config, None, None).unwrap();
    let line = Arc::new(Line::new(MemoryRegisterTransport::new(&config.params, plays, false).unwrap()));
    let streamer = zlc_pulse::device::PulseStreamer::new(line.clone(), config.params, config.clock_hz, target).unwrap();
    streamer.open().unwrap();
    let mut server = zlc_pulse::remote::PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
    server.start().unwrap();
    let port = server.address().port();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let own = listener.local_addr().unwrap().port();
    let ends = Arc::new(Mutex::new(Some(Vec::<(SocketAddr, [TcpStream; 2])>::new())));
    let (open, gone) = (ends.clone(), Arc::new(AtomicBool::new(false)));
    std::thread::spawn(move || for near in listener.incoming().flatten() {
        let mut open = open.lock().unwrap();
        let Some(ends) = open.as_mut() else { return };
        let far = TcpStream::connect(("127.0.0.1", port)).unwrap();
        for (from, to, answers) in [(&near, &far, false), (&far, &near, true)] {
            let (mut from, mut to, gone) = (from.try_clone().unwrap(), to.try_clone().unwrap(), gone.clone());
            std::thread::spawn(move || {
                let mut bytes = vec![0; 1 << 16];
                while let Ok(count @ 1..) = from.read(&mut bytes) {
                    let said = &mut bytes[..count];
                    let find = |said: &[u8], word: &str| said.windows(word.len()).position(|part| part == word.as_bytes());
                    match way {
                        Way::Loses(lost) if answers && find(said, lost).is_some() && !gone.swap(true, Ordering::SeqCst) => break,
                        Way::Older => {
                            let (word, by) = if answers { ("\"firing\":true", "\"firing\":null") } else { ("\"wait_done\"", "\"wait_d0ne\"") };
                            if let Some(at) = find(said, word) { said[at..at + word.len()].copy_from_slice(by.as_bytes()); }
                        }
                        _ => {}
                    }
                    if to.write_all(said).is_err() { break; }
                }
                for end in [from, to] { let _ = end.shutdown(Shutdown::Both); }
            });
        }
        ends.push((near.peer_addr().unwrap(), [near, far]));
    });
    (line, server, own, move |only| {
        let mut ends = ends.lock().unwrap();
        for (from, pair) in ends.iter().flatten() {
            if only.is_none_or(|only| only == *from) { for end in pair { let _ = end.shutdown(Shutdown::Both); } }
        }
        if only.is_none() { *ends = None; }
    })
}

/// A pulse whose report is lost on the way here has ended all the same: the board still says how.
#[test]
fn a_pulse_whose_report_is_lost_is_known_to_have_ended() {
    let (_line, mut server, port, _cut) = served(true, Way::Loses("DoneReport"));
    let board = Board::remote("127.0.0.1", port).unwrap();
    let id = command_id(&run_document(&board, &pulses().join("imaging_template.json"), &[], None, 1, 1).unwrap());
    let report = board.wait_report(id, Some(Duration::from_secs(10))).unwrap().expect("how it ended");
    assert_eq!((report.outcome(), report.failure(), report.command_id, board.playing()), ("done", None, id, Some(false)));
    assert!(server.streamer().wait_done(Some(Duration::ZERO), Some(id)).unwrap().is_none(), "its server had given its report, once");
    assert_eq!(report.command_seconds, 0.0, "and this is not that report");
    server.close();
    board.close().expect("nothing plays there, and there is nobody to let go of");
}

/// A server that will not say what became of a FIRE is not asked again, and what it says of its board is not taken for
/// that: the pulse may still play until the board is made safe.
#[test]
fn a_server_that_will_not_say_is_not_taken_to_have_stopped_the_pulse() {
    let (line, mut server, port, _cut) = served(false, Way::Older);
    let board = Board::remote("127.0.0.1", port).unwrap();
    let unanswered = |are: bool| { line.fire_lost.store(are, Ordering::SeqCst); line.safe_lost.store(are, Ordering::SeqCst); };
    load_sequence(&board, &board.leave(), &read_document(&pulses().join("imaging_template.json")).unwrap().1, &[], None).unwrap();
    unanswered(true);
    board.fire(&board.leave(), 0, 1).unwrap_err();
    assert_eq!(board.snapshot().unwrap().get("firing"), Some(&Json::Null), "it does not say that this plays");
    let until = Instant::now() + Duration::from_secs(10);
    while Arc::weak_count(&board) > 0 { assert!(Instant::now() < until, "it is asked still"); std::thread::sleep(Duration::from_millis(20)); }
    assert_eq!((board.playing(), line.board.status()), (Some(true), STATUS_RUNNING));
    unanswered(false);
    board.safe().unwrap();
    assert_eq!((last(&board), line.board.status()), (Some((None, Fate::Safed)), 0));
    board.close().unwrap();
    server.close();
}

/// Of a board on a server: a pulse is over once another client has the board, whose server stopped it first. One whose
/// server can no longer be reached may still play: a Stop that does not reach the board says nothing else, and nothing
/// new is sent to it.
#[test]
fn a_pulse_lost_with_its_connection_is_not_taken_for_a_stopped_one() {
    let (_line, mut server, port, cut) = served(false, Way::Clear);
    let board = Board::remote("127.0.0.1", port).unwrap();
    let document = pulses().join("imaging_template.json");
    let fire = || command_id(&run_document(&board, &document, &[], None, 0, 1).unwrap());
    assert_eq!(board.playing(), None, "nothing was fired here: the board says");
    let first = fire();
    assert_eq!(board.playing(), Some(true));
    let other = zlc_pulse::remote::RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(5)).unwrap();
    other.open().unwrap();
    assert!(refusal(board.wait_report(first, Some(Duration::from_secs(5)))).contains("the board was made safe"));
    assert_eq!((last(&board), board.playing()), (Some((Some(first), Fate::Safed)), Some(false)));
    other.close().unwrap();
    board.rejoin().unwrap();
    let second = fire();
    cut(None);
    let report = board.wait_report(second, Some(Duration::from_secs(10))).unwrap().expect("what is known of it");
    assert_eq!((done_json(Some(&report)).get("status").and_then(Json::as_str), report.ended(), board.playing()), (Some("unread"), false, Some(true)), "{}", report.fault());
    board.safe().unwrap_err();
    assert_eq!(last(&board), Some((Some(second), Fate::Reported(report))));
    let refused = run_document(&board, &document, &[], None, 0, 1).unwrap_err().message;
    let lost = format!("FIRE {second} could not be followed to its end and may still play: ");
    assert!(refused.contains(&lost), "{refused}");
    // Nor does letting it go: there is nobody to make the board safe.
    let left = board.close().unwrap_err();
    assert!(left.kind == zlc_pulse::Kind::Connection && left.message.starts_with(&lost), "{}", left.message);
    assert_eq!(board.playing(), Some(true));
    server.close();
}

/// Whose connection to its server breaks has its board made safe by that server, and what it played is over once the
/// server says that this was done: not before, and whatever a Stop came to meanwhile. Where it failed the pulse is followed
/// on, to its own end or until the board is made safe.
#[test]
fn a_pulse_whose_owner_is_cut_off_is_over_once_its_server_has_made_the_board_safe() {
    let (line, mut server, port, cut) = served(false, Way::Clear);
    let board = Board::remote("127.0.0.1", port).unwrap();
    let document = pulses().join("imaging_template.json");
    let fire = || command_id(&run_document(&board, &document, &[], None, 0, 1).unwrap());
    let first = fire();
    let turn = Event::new();
    *line.safe_waits.lock().unwrap() = Some(turn.clone());
    cut(Some(board.client_address().unwrap()));
    // Longer than one wait of the server's: it answers that the board is not safe yet.
    assert_eq!(board.wait_report(first, Some(Duration::from_millis(1500))).unwrap(), None);
    assert_eq!((board.snapshot().is_err(), board.playing(), line.board.status()), (true, Some(true), STATUS_RUNNING));
    board.safe().unwrap_err();
    assert_eq!((board.playing(), line.board.status()), (Some(true), STATUS_RUNNING), "a Stop that does not reach the board");
    turn.set();
    assert_eq!((over(&board), line.board.status()), (Fate::Safed, 0));
    assert!(refusal(board.wait_report(first, None)).contains("the board was made safe"));
    for ends in [true, false] {
        board.rejoin().unwrap();
        let id = fire();
        line.safe_lost.store(true, Ordering::SeqCst);
        cut(Some(board.client_address().unwrap()));
        assert_eq!(board.wait_report(id, Some(Duration::from_millis(1500))).unwrap(), None, "it plays on");
        assert_eq!((board.playing(), line.board.status()), (Some(true), STATUS_RUNNING));
        if ends {
            line.board.publish_execution_readback(STATUS_DONE, 0).unwrap();
            let report = board.wait_report(id, Some(Duration::from_secs(5))).unwrap().expect("how it ended");
            assert_eq!((report.outcome(), report.failure(), report.command_id), ("done", None, id));
        }
        line.safe_lost.store(false, Ordering::SeqCst);
        board.rejoin().unwrap();
        assert_eq!((last(&board).unwrap().1 == Fate::Safed, line.board.status()), (!ends, if ends { STATUS_DONE } else { 0 }), "one that has ended is safe");
    }
    board.wait_report(fire(), Some(Duration::ZERO)).unwrap();
    board.close().unwrap();
    server.close();
}

/// A FIRE plays from when it is sent. One whose answer does not come is made safe; where that is not answered either, the
/// board may play it, and nothing new is sent there.
#[test]
fn a_pulse_whose_fire_is_not_answered_plays_until_the_board_is_known_to_be_safe() {
    let (line, mut server, port, _cut) = served(false, Way::Clear);
    let board = Board::remote("127.0.0.1", port).unwrap();
    let document = pulses().join("imaging_template.json");
    let fire = || run_document(&board, &document, &[], None, 0, 1);
    let lane = board.trigger_lanes()[0].0.clone();
    let schedule = || { let said = board.trigger_schedule(&lane).unwrap(); (said.get("state").and_then(Json::as_str).unwrap().to_owned(), said.get("command_id").and_then(Json::as_int)) };
    let first = command_id(&fire().unwrap());
    board.safe().unwrap();
    line.fire_lost.store(true, Ordering::SeqCst);
    assert!(fire().unwrap_err().message.contains("FIRE was not answered"));
    assert_eq!((board.playing(), line.board.status(), schedule()), (Some(false), 0, ("loaded".to_owned(), None)), "made safe: what it holds has not been fired");
    assert!(refusal(board.wait_report(first, None)).contains("the board's last is a FIRE the board has not answered"));
    line.safe_lost.store(true, Ordering::SeqCst);
    let failed = fire().unwrap_err().message;
    assert!(failed.contains("FIRE was not answered") && failed.contains("SAFE also failed"), "{failed}");
    assert_eq!((board.playing(), line.board.status(), schedule()), (Some(true), STATUS_RUNNING, ("playing".to_owned(), None)));
    assert!(server.streamer().snapshot().firing, "and so says whoever sent it to the board");
    line.fire_lost.store(false, Ordering::SeqCst);
    line.safe_lost.store(false, Ordering::SeqCst);
    let refused = fire().unwrap_err().message;
    assert!(refused.starts_with("a FIRE the board has not answered could not be followed to its end and may still play: ") && refused.contains("the board did not go safe: "), "{refused}");
    assert_eq!(line.board.status(), STATUS_RUNNING, "what is refused reaches nothing");
    board.safe().unwrap();
    assert_eq!((board.playing(), line.board.status(), server.streamer().snapshot().firing), (Some(false), 0, false));
    let next = command_id(&fire().unwrap());
    assert_eq!((last(&board), schedule()), (Some((Some(next), Fate::Playing)), ("playing".to_owned(), Some(next.into()))));
    // Nor does one end that the board is let go with and that does not stop.
    line.safe_lost.store(true, Ordering::SeqCst);
    let left = board.close().unwrap_err();
    assert!(left.message.starts_with(&format!("FIRE {next} could not be followed to its end and may still play: ")) && left.message.contains("the board did not go safe: "), "{}", left.message);
    assert_ne!(left.kind, zlc_pulse::Kind::Connection);
    assert_eq!((board.playing(), line.board.status()), (Some(true), STATUS_RUNNING));
    server.close();
}

/// A FIRE is one from when it is sent: one whose connection breaks before its answer is here is followed to its end like
/// any other, and one that could not be sent leaves the last, and what became of that.
#[test]
fn a_fire_is_known_by_its_sending_and_not_by_its_answer() {
    let (line, mut server, port, _cut) = served(false, Way::Loses(r#""result":{"command_id""#));
    let board = Board::remote("127.0.0.1", port).unwrap();
    let document = pulses().join("imaging_template.json");
    load_sequence(&board, &board.leave(), &read_document(&document).unwrap().1, &[], None).unwrap();
    let turn = Event::new();
    *line.safe_waits.lock().unwrap() = Some(turn.clone());
    let broken = board.fire(&board.leave(), 0, 1).unwrap_err().message;
    assert!(broken.starts_with("the connection to the pulse server ended") && broken.ends_with("; SAFE also failed"), "why once: {broken}");
    let sent = board.last_fire().unwrap();
    assert_eq!((sent.command_id, board.playing(), line.board.status()), (None, Some(true), STATUS_RUNNING), "the board plays it");
    turn.set();
    assert_eq!((over(&board), line.board.status()), (Fate::Safed, 0));
    let unsent = board.fire(&board.leave(), 0, 1).unwrap_err().message;
    assert_eq!(board.last_fire(), Some(Fired { fate: Fate::Safed, ..sent.clone() }), "{unsent}");
    board.rejoin().unwrap();
    let next = command_id(&run_document(&board, &document, &[], None, 0, 1).unwrap());
    assert_eq!(last(&board), Some((Some(next), Fate::Playing)));
    assert_ne!(board.last_fire().unwrap().number, sent.number);
    board.close().unwrap();
    server.close();
}

/// What a pulse that failed puts out stands until its board is safe: the board sees to that, whoever fired it, and then
/// the pulse is over, by its own report. That is no Stop: what was asked for before it plays. Where the board does not go
/// safe the pulse may still play, and it is tried until it does.
#[test]
fn a_pulse_that_failed_is_over_once_its_board_is_safe() {
    let (line, mut server, port, _cut) = served(false, Way::Clear);
    let board = Board::remote("127.0.0.1", port).unwrap();
    let document = pulses().join("imaging_template.json");
    let fails = || line.board.publish_execution_readback(STATUS_ERROR, 0).unwrap();
    let first = command_id(&run_document(&board, &document, &[], None, 0, 1).unwrap());
    let leave = board.leave();
    fails();
    let report = board.wait_report(first, Some(Duration::from_secs(10))).unwrap().expect("how it ended");
    assert_eq!((report.outcome(), board.playing(), line.board.status()), ("error", Some(false), 0));
    let second = command_id(&zlc_pulse::run::run_document(&board, &leave, &document, &[], None, 0, 1).expect("asked for before that"));
    line.safe_lost.store(true, Ordering::SeqCst);
    fails();
    let left = board.wait_report(second, Some(Duration::from_secs(20))).unwrap().expect("what is known of it").failure().unwrap();
    assert!(left.starts_with("could not be followed to its end and may still play: ") && left.contains("the board reported an error; the board did not go safe: "), "{left}");
    assert_eq!((board.playing(), line.board.status()), (Some(true), STATUS_ERROR));
    line.safe_lost.store(false, Ordering::SeqCst);
    assert!(matches!(over(&board), Fate::Reported(report) if report.outcome() == "error" && report.command_id == second));
    assert_eq!(line.board.status(), 0);
    board.close().unwrap();
    server.close();
}

/// A world that fails a pulse ends it, with what failed it; the board then plays the next.
#[test]
fn a_pulse_its_world_fails_reports_why() {
    struct Broken;
    impl World for Broken { fn play_run(&self, _timeline: &Json, _begins: u64, _stop: &Arc<Event>) -> zlc_pulse::Result<()> { Err(zlc_pulse::Error::new(zlc_pulse::Kind::Runtime, "the simulation is gone")) } }
    let board = Board::virtual_board(None).unwrap();
    board.set_world(Some(Arc::new(Broken)));
    let document = pulses().join("imaging_template.json");
    let id = command_id(&run_document(&board, &document, &[], None, 1, 1).unwrap());
    let report = board.wait_report(id, Some(Duration::from_secs(5))).unwrap().expect("its report");
    assert_eq!(done_json(Some(&report)).get("status").and_then(Json::as_str), Some("error"));
    assert_eq!(board.snapshot().unwrap().get("status").and_then(Json::as_int), Some(0), "the board is safe by then");
    assert!(report.fault().contains("virtual world playback failed: the simulation is gone"), "{}", report.fault());
    board.set_world(None);
    let id = command_id(&run_document(&board, &document, &[], None, 1, 1).unwrap());
    assert_eq!(board.wait_report(id, Some(Duration::from_secs(5))).unwrap().expect("its report").fault(), "");
    board.close().unwrap();
}

#[test]
fn a_run_plays_a_scan_table_and_its_receipt_says_what_plays_when() {
    let board = Board::virtual_board(None).unwrap();
    let world = Arc::new(Recorder::default());
    board.set_world(Some(world.clone()));
    let document = pulses().join("imaging_template.json");
    let description = describe_document(&document).unwrap();
    let field = description.get("api_fields").unwrap().as_array().unwrap()[1].clone();
    assert_eq!(field.get("field_id").and_then(Json::as_str), Some("duration:short"));
    for key in ["value", "is_dac", "limit_lo", "limit_hi"] { assert!(field.get(key).is_some(), "api field fact {key}"); }
    assert!(description.get("scan_fields").unwrap().as_array().unwrap().is_empty(), "the template carries no scan slot");
    // Marked Scan, a slot says the value it holds in the pulse, where a plan's default sweep is centred.
    let (_path, sequence) = read_document(&document).unwrap();
    let marked = sequence.with(|parts| for binding in &mut parts.bindings { binding.scan |= binding.field_id() == "duration:short"; }).unwrap();
    let slots = describe_sequence(&marked).unwrap().get("scan_fields").unwrap().as_array().unwrap().to_vec();
    assert_eq!(slots.len(), 1);
    assert_eq!(slots[0].get("value").and_then(Json::as_f64), field.get("value").and_then(Json::as_f64));
    // The table's rows are said in the field's own unit (s) and quantized to the board's 20 ns tick.
    let table = ScanRows { fields: vec!["duration:short".into()], rows: vec![vec![0.002], vec![0.003_000_001]] };
    let receipt = run_document(&board, &document, &[], Some(&table), 1, 1).unwrap();
    let played = receipt.get("scan").unwrap();
    assert_eq!(played.get("rows").unwrap().as_array().unwrap()[1].as_array().unwrap()[0].as_f64(), Some(0.003));
    let timing = receipt.get("timing").unwrap();
    let short = timing.get("periods").unwrap().as_array().unwrap().iter().find(|p| p.get("period_id").and_then(Json::as_str) == Some("short")).unwrap();
    assert_eq!(short.get("duration_ticks").and_then(Json::as_int), Some(100_000), "the first row's 2 ms at 50 MHz");
    let id = command_id(&receipt);
    board.wait_report(id, Some(Duration::from_secs(5))).unwrap().expect("its report");
    let runs = world.runs.lock().unwrap();
    assert_eq!(runs.len(), 2, "one run per row");
    let ticks: Vec<i128> = runs.iter().map(|run| run.get("duration_ticks").and_then(Json::as_int).unwrap()).collect();
    assert_eq!(ticks[1] - ticks[0], 50_000, "the second row plays 1 ms longer");
    drop(runs);
    // A field the pulse does not have is refused before anything is sent.
    let wrong = ScanRows { fields: vec!["duration:nope".into()], rows: vec![vec![0.002]] };
    assert!(run_document(&board, &document, &[], Some(&wrong), 1, 1).unwrap_err().message.contains("is not a field of this pulse"));
    board.close().unwrap();
}

#[test]
fn the_board_says_when_a_lane_rises_in_each_shot_and_which_play_that_is() {
    let board = Board::virtual_board(None).unwrap();
    let lanes = board.trigger_lanes();
    assert!(!lanes.is_empty(), "the target's digital ports");
    assert!(board.trigger_schedule("ch99").unwrap_err().message.contains("no trigger lane 'ch99'"), "whether or not anything is held");
    let nothing = board.trigger_schedule(&lanes[0].0).unwrap();
    assert_eq!((nothing.get("state").and_then(Json::as_str), nothing.get("points").and_then(Json::as_array).map(|points| points.len())), (Some("none"), Some(0)));
    assert_eq!(board.trigger_counts().unwrap().1, None, "nothing held: no count");

    // A watcher is told each change as it happens, by whoever made it.
    let changes = board.changes();
    let document = pulses().join("imaging_template.json");
    let receipt = run_document(&board, &document, &[("duration:long_before".into(), (10.0, "ms".into()))], None, 2, 1).unwrap();
    let (revision, counts) = board.trigger_counts().unwrap();
    let counts = counts.expect("a program is held");
    let at = counts.iter().position(|count| *count > 0).expect("a lane that rises");
    let schedule = board.trigger_schedule(&lanes[at].0).unwrap();
    assert_eq!(schedule.get("state").and_then(Json::as_str), Some("playing"));
    assert_eq!(schedule.get("revision").and_then(Json::as_int), Some(revision as i128));
    assert_eq!(schedule.get("command_id").and_then(Json::as_int), Some(command_id(&receipt) as i128));
    assert_eq!((schedule.get("run_repeats").and_then(Json::as_int), schedule.get("scan_repeats").and_then(Json::as_int)), (Some(2), Some(1)));
    let sent = schedule.get("sent_us").and_then(Json::as_int).unwrap();
    assert!(sent > 0 && sent <= schedule.get("answered_us").and_then(Json::as_int).unwrap(), "when the FIRE was sent and answered");
    let points = schedule.get("points").and_then(Json::as_array).unwrap();
    assert_eq!(points.len(), 1, "an unscanned pulse is one point");
    let rising: Vec<f64> = points[0].get("rising").and_then(Json::as_array).unwrap().iter().map(|edge| edge.as_f64().unwrap()).collect();
    let duration = points[0].get("duration").and_then(Json::as_f64).unwrap();
    assert_eq!(rising.len(), counts[at], "one rising edge per trigger the count names");
    assert!(rising.windows(2).all(|pair| pair[0] < pair[1]) && rising.iter().all(|edge| (0.0..duration).contains(edge)), "{rising:?} in {duration}");
    let timing = receipt.get("timing").unwrap();
    let clock = timing.get("clock_hz").and_then(Json::as_f64).unwrap();
    assert_eq!(duration, timing.get("duration_ticks").and_then(Json::as_int).unwrap() as f64 / clock, "the shot the receipt times");
    assert_eq!(changes.try_iter().last(), Some(revision), "the LOAD and the FIRE were told, the FIRE last");
    // The port's key names the same lane.
    let by_key = board.trigger_schedule(&lanes[at].1).unwrap();
    assert_eq!(by_key.get("points"), schedule.get("points"));

    // The play ends, and every later change is a new revision.
    board.wait_report(command_id(&receipt), Some(Duration::from_secs(5))).unwrap().expect("a report");
    let done = board.trigger_schedule(&lanes[at].0).unwrap();
    assert_eq!(done.get("state").and_then(Json::as_str), Some("done"));
    assert!(done.get("revision").and_then(Json::as_int).unwrap() > revision as i128);
    assert_eq!(changes.try_iter().collect::<Vec<_>>(), vec![board.revision()], "the report was told, once");
    assert!(changes.try_recv().is_err(), "nothing changes while nothing is done");
    run_document(&board, &document, &[], None, 0, 1).unwrap();
    assert_eq!(board.trigger_schedule(&lanes[at].0).unwrap().get("run_repeats").and_then(Json::as_int), Some(0), "played until stopped");
    board.safe().unwrap();
    assert_eq!(board.trigger_schedule(&lanes[at].0).unwrap().get("state").and_then(Json::as_str), Some("stopped"));
    board.close().unwrap();
}
