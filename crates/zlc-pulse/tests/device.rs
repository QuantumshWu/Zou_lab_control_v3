//! The device, its transports and the remote protocol against the in-memory
//! board twin: the same twin v2 tests its device with. No hardware.
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use zlc_pulse::compile::compile_sequence;
use zlc_pulse::device::PulseStreamer;
use zlc_pulse::model::{AnalogStep, Binding, FieldRef, OutputDelay, Period, PortSpec, Sequence, SequenceParts, Target};
use zlc_pulse::num::Num;
use zlc_pulse::remote::{PulseRemoteServer, RemotePulseStreamer};
use zlc_pulse::transport::{MemoryRegisterTransport, RegisterTransport};
use zlc_pulse::uart::{LoopbackLink, UartRegisterTransport};
use zlc_pulse::wire::{CMD_SAFE, STATUS_DONE, STATUS_RUNNING, StreamerParams, ctrl, region_bases};

mod line;
use line::Line;

fn geometry() -> StreamerParams { StreamerParams { channel_count: 11, bus_count: 2, bus_width: 3, bank_size: 2, ..StreamerParams::default() } }

fn target() -> Arc<Target> {
    let lanes: Vec<String> = ["d0", "d1", "d2", "a0", "a1", "a2", "c0", "b0", "b1", "b2", "c1"].iter().map(|s| s.to_string()).collect();
    let s = |items: &[&str]| items.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let ports = vec![
        PortSpec::new("cooling", "digital", &s(&["d0"]), "cooling", None, None, None, None, None).unwrap(),
        PortSpec::new("probe", "digital", &s(&["d1"]), "", None, None, None, None, None).unwrap(),
        PortSpec::new("camera", "digital", &s(&["d2"]), "", None, None, None, None, None).unwrap(),
        PortSpec::new("dipole", "dac", &s(&["a0", "a1", "a2"]), "", Some(0), None, None, None, Some("clk0")).unwrap(),
        PortSpec::new("clk0", "clock", &s(&["c0"]), "", None, None, None, None, None).unwrap(),
        PortSpec::new("bias", "dac", &s(&["b0", "b1", "b2"]), "", Some(1), None, None, None, Some("clk1")).unwrap(),
        PortSpec::new("clk1", "clock", &s(&["c1"]), "", None, None, None, None, None).unwrap(),
    ];
    Target::new(&lanes, ports, Vec::new()).unwrap()
}

fn sequence(scan: bool) -> Sequence {
    let state = |bits: [u8; 3]| { let mut states = bits.to_vec(); states.extend([0; 8]); states };
    let periods = vec![
        Period::new("load", Num::Int(40), "ns", state([1, 0, 0]), vec![AnalogStep::new("dipole", "edge", Num::Int(2)).unwrap()], "", "period").unwrap(),
        Period::new("image", Num::Int(60), "ns", state([0, 1, 1]), vec![AnalogStep::new("bias", "ramp", Num::Int(-3)).unwrap()], "", "period").unwrap(),
        Period::new("rest", Num::Int(20), "ns", state([0, 0, 0]), vec![], "", "period").unwrap(),
    ];
    let mut parts = SequenceParts::new(target(), periods);
    parts.delays = vec![OutputDelay::new("probe", Num::Int(40), "ns").unwrap()];
    if scan { parts.bindings = vec![Binding::new(FieldRef::duration("load"), "ns", true, "default", "").unwrap()]; }
    Sequence::new(parts).unwrap()
}

#[test]
fn load_fire_wait_and_safe_on_the_memory_twin() {
    let board = Arc::new(MemoryRegisterTransport::new(&geometry(), true, true).unwrap());
    let streamer = PulseStreamer::new(board.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let sequence = Arc::new(sequence(false));
    let program = Arc::new(compile_sequence(&sequence, &geometry(), 50e6).unwrap());
    streamer.load(program.clone(), Some(sequence.clone()), Vec::new()).unwrap();
    assert_eq!(board.word(ctrl::PROG_COUNT), 3);
    assert_eq!(streamer.snapshot().applied_digest, program.digest());
    let applied = streamer.fire(2, 1).unwrap();
    assert_eq!(applied.run_repeats, 2);
    assert_eq!(board.word(ctrl::RUN_REPEAT_COUNT), 2);
    let report = streamer.wait_done(Some(Duration::from_secs(2)), None).unwrap().expect("a report");
    assert_eq!(report.status, STATUS_DONE);
    assert!(report.fault().is_empty(), "{}", report.fault());
    // A second load of the same program writes no new image.
    let batches = board.write_batches().len();
    streamer.load(program, Some(sequence), Vec::new()).unwrap();
    assert!(board.write_batches()[batches..].iter().all(|batch| batch.iter().all(|(a, _)| *a == ctrl::COMMAND || *a == ctrl::COMMAND_ID)));
    assert!(streamer.safe().unwrap().stable());
    streamer.close().unwrap();
    assert!(!board.is_started());
}

/// That the board cannot be looked at is said, once, and is no end: it is looked at until it says itself that it plays no
/// more, a Stop that does not reach it or not. How it ended is said of what it was seen to play, and of nothing else.
#[test]
fn a_fire_is_followed_until_the_board_itself_says_that_it_is_over() {
    let line = Arc::new(Line::new(MemoryRegisterTransport::new(&geometry(), false, false).unwrap()));
    let streamer = PulseStreamer::new(line.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let sequence = Arc::new(sequence(false));
    streamer.load(Arc::new(compile_sequence(&sequence, &geometry(), 50e6).unwrap()), Some(sequence), Vec::new()).unwrap();
    let news = || streamer.wait_done(Some(Duration::from_secs(2)), None).unwrap();
    let ends = || line.board.publish_execution_readback(STATUS_DONE, 0).unwrap();
    streamer.fire(1, 1).unwrap();
    line.deaf.store(true, Ordering::SeqCst);
    let unread = news().expect("that it cannot be looked at");
    assert_eq!((unread.ended(), unread.status, streamer.snapshot().firing), (false, STATUS_RUNNING, true));
    assert!(unread.fault().starts_with("pulse observer failed: TimeoutError: a read was not answered; the line failed "), "{}", unread.fault());
    line.safe_lost.store(true, Ordering::SeqCst);
    let waiter = { let streamer = streamer.clone(); std::thread::spawn(move || streamer.wait_done(Some(Duration::from_millis(300)), None).unwrap()) };
    assert_eq!(streamer.safe().unwrap_err().message, "SAFE was not answered");
    assert_eq!((waiter.join().unwrap(), streamer.snapshot().firing), (None, true), "that is known, and a Stop that failed changes nothing");
    line.deaf.store(false, Ordering::SeqCst);
    ends();
    let report = news().expect("how it ended");
    assert_eq!((report.outcome(), report.failure(), report.poll_failures > 1, streamer.snapshot().firing), ("done", None, true, false));
    // Another hand makes the board safe, or resets it.
    streamer.fire(1, 1).unwrap();
    line.board.command(CMD_SAFE, 900, 1, 1, None, None).unwrap();
    assert_eq!((news(), streamer.snapshot().firing), (None, false));
    // The board has not had it, and says how the one before it ended.
    streamer.fire(1, 1).unwrap();
    ends();
    assert_eq!(news().expect("its report").status, STATUS_DONE);
    line.fire_unsent.store(true, Ordering::SeqCst);
    streamer.fire(1, 1).unwrap_err();
    assert_eq!((news(), streamer.snapshot().firing, streamer.snapshot().status), (None, false, STATUS_DONE));
    // The board has it, though its answer was lost.
    line.fire_unsent.store(false, Ordering::SeqCst);
    line.fire_lost.store(true, Ordering::SeqCst);
    streamer.fire(1, 1).unwrap_err();
    while streamer.snapshot().status != STATUS_RUNNING { assert!(streamer.snapshot().firing); std::thread::sleep(Duration::from_millis(1)); }
    ends();
    assert_eq!(news().map(|report| (report.outcome(), report.command_id)), Some(("done", streamer.fire_command_id())));
    line.safe_lost.store(false, Ordering::SeqCst);
    streamer.close().unwrap();
}

#[test]
fn a_streamed_scan_refills_each_released_bank() {
    let line = Arc::new(Line::new(MemoryRegisterTransport::new(&geometry(), false, false).unwrap()));
    let board = &line.board;
    let streamer = PulseStreamer::new(line.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let sequence = Arc::new(sequence(true));
    let program = Arc::new(compile_sequence(&sequence, &geometry(), 50e6).unwrap());
    let rows: Vec<Vec<u64>> = (1..=7).map(|ticks| vec![ticks]).collect();
    streamer.load(program, Some(sequence), rows.clone()).unwrap();
    streamer.fire(1, 1).unwrap();
    let scan_base = region_bases(&geometry()).scan as u32;
    let bank_words = (geometry().bank_size * geometry().scan_words()) as u32;
    // Chunks 0 and 1 are resident at FIRE.
    assert_eq!(board.word(scan_base), 1);
    assert_eq!(board.word(scan_base + bank_words), 3);
    // The board plays on: entering chunk 1 releases bank 0 for chunk 2, and so on. What a line that fails has not
    // written is written once it can be.
    for cursor in 1..7u32 {
        line.mute.store(cursor == 2, Ordering::SeqCst);
        board.publish_execution_readback(STATUS_RUNNING, cursor).unwrap();
        if cursor == 2 {
            let unread = streamer.wait_done(Some(Duration::from_secs(2)), None).unwrap().expect("that the bank could not be filled");
            assert!(!unread.ended() && unread.fault().contains("a write was not answered"), "{}", unread.fault());
            assert_eq!(board.word(ctrl::BANK0_CHUNK), 0);
            continue;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    assert_eq!(board.word(ctrl::BANK0_CHUNK), 2);
    assert_eq!(board.word(ctrl::BANK1_CHUNK), 3);
    assert_eq!(board.word(scan_base), 5, "bank 0 holds chunk 2");
    assert_eq!(board.word(scan_base + bank_words), 7, "bank 1 holds chunk 3");
    board.publish_execution_readback(STATUS_DONE, 6).unwrap();
    let report = streamer.wait_done(Some(Duration::from_secs(2)), None).unwrap().expect("a report");
    assert_eq!((report.cursor, report.failure()), (Some(6), None));
    streamer.close().unwrap();
}

#[test]
fn a_layout_mismatch_refuses_the_board() {
    let board = Arc::new(MemoryRegisterTransport::with_layout(0x5A00_0001, true, false));
    let streamer = PulseStreamer::new(board.clone(), geometry(), 50e6, target()).unwrap();
    let error = streamer.open().unwrap_err();
    assert!(error.message.starts_with("geometry/layout mismatch: device=0x5A000001"), "{error}");
    assert!(!board.is_started());
}

#[test]
fn the_uart_transport_recovers_lost_and_damaged_frames() {
    let board = Arc::new(MemoryRegisterTransport::new(&geometry(), true, false).unwrap());
    let mut link = LoopbackLink::new(board.clone());
    link.drop_replies.extend([1, 4]);
    link.damage_requests.extend([6]);
    let transport: Arc<dyn RegisterTransport> = Arc::new(UartRegisterTransport::new(Box::new(link), Duration::from_secs(2)));
    let streamer = PulseStreamer::new(transport.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let sequence = Arc::new(sequence(false));
    let program = Arc::new(compile_sequence(&sequence, &geometry(), 50e6).unwrap());
    streamer.load(program, Some(sequence), Vec::new()).unwrap();
    streamer.fire(1, 1).unwrap();
    let report = streamer.wait_done(Some(Duration::from_secs(5)), None).unwrap().expect("a report");
    assert_eq!(report.status, STATUS_DONE);
    assert!(transport.resends() >= 3, "{} resends", transport.resends());
    streamer.close().unwrap();
}

/// A loopback line whose OS handle can be lost (a USB bridge dropped) and whose port then refuses
/// `refusals` opens before it is back.
struct DroppingLink { inner: LoopbackLink, control: Arc<std::sync::Mutex<(bool, usize)>>, opens: Arc<std::sync::atomic::AtomicUsize> }

impl zlc_pulse::uart::UartLink for DroppingLink {
    fn open(&mut self) -> zlc_pulse::error::Result<()> {
        self.opens.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut control = self.control.lock().unwrap();
        if control.1 > 0 {
            control.1 -= 1;
            return Err(zlc_pulse::error::Error::new(zlc_pulse::error::Kind::Io, "COM10 could not be opened: not present (os error 2)"));
        }
        control.0 = false;
        self.inner.open()
    }
    fn close(&mut self) -> zlc_pulse::error::Result<()> { self.inner.close() }
    fn port(&self) -> String { "COM10".into() }
    fn baud(&self) -> u64 { self.inner.baud() }
    fn write_batch(&mut self, requests: &[Vec<u8>], deadline: std::time::Instant, stop: Option<&zlc_pulse::transport::Event>)
                   -> zlc_pulse::error::Result<Vec<Vec<u8>>> {
        if self.control.lock().unwrap().0 {
            return Err(zlc_pulse::error::Error::new(zlc_pulse::error::Kind::Io, "Cannot set UART timeouts: Access is denied. (os error 5)"));
        }
        self.inner.write_batch(requests, deadline, stop)
    }
}

#[test]
fn a_lost_uart_handle_is_reopened_and_the_layout_read_back() {
    let board = Arc::new(MemoryRegisterTransport::new(&geometry(), true, true).unwrap());
    let control = Arc::new(std::sync::Mutex::new((false, 0usize)));
    let opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let link = DroppingLink { inner: LoopbackLink::new(board.clone()), control: control.clone(), opens: opens.clone() };
    let transport: Arc<dyn RegisterTransport> = Arc::new(UartRegisterTransport::new(Box::new(link), Duration::from_secs(2)));
    let streamer = PulseStreamer::new(transport.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    assert_eq!(opens.load(std::sync::atomic::Ordering::SeqCst), 1);

    // The handle fails; the port is back after three refused opens, within the request's deadline.
    *control.lock().unwrap() = (true, 3);
    let reads_before = board.read_log().len();
    assert!(streamer.safe().unwrap().stable());
    assert_eq!(opens.load(std::sync::atomic::Ordering::SeqCst), 1 + 4, "three refused opens, then the one that worked");
    assert_eq!(board.read_log()[reads_before], ctrl::LAYOUT_ID, "the layout word is read back before anything else is sent");

    // Another board behind the port: refused, and refused again on the next request.
    board.write_words(&[(ctrl::LAYOUT_ID, 0x5A00_0001)], None, None).unwrap();
    *control.lock().unwrap() = (true, 0);
    for _ in 0..2 {
        let error = transport.read_word(ctrl::STATUS, None, None).unwrap_err();
        assert!(error.message.starts_with("geometry/layout mismatch after the UART link was reopened: device=0x5A000001"), "{error}");
    }
}

#[test]
fn a_remote_client_owns_the_board_until_a_newcomer_takes_it_safe() {
    let board = Arc::new(MemoryRegisterTransport::new(&geometry(), false, false).unwrap());
    let streamer = PulseStreamer::new(board.clone(), geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let finish = |board: Arc<MemoryRegisterTransport>| std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        board.publish_execution_readback(STATUS_DONE, 0).unwrap();
    });
    let mut server = PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
    server.start().unwrap();
    let port = server.address().port();
    let client = RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(2)).unwrap();
    client.open().unwrap();
    let description = client.describe().unwrap();
    assert_eq!(description.target.abi_fingerprint(), target().abi_fingerprint());
    let sequence = Arc::new(sequence(false));
    let program = Arc::new(compile_sequence(&sequence, &description.geometry, description.clock_hz).unwrap());
    client.load(program.clone(), Some(sequence), Vec::new()).unwrap();
    let applied = client.fire(3, 1).unwrap();
    finish(board.clone());
    assert_eq!(applied.run_repeats, 3);
    let report = client.wait_done(Some(Duration::from_secs(3)), None).unwrap().expect("a report");
    assert_eq!(report.status, STATUS_DONE);
    let held = client.applied().unwrap().expect("an application");
    assert_eq!(held.program.digest(), program.digest());
    assert_eq!(*held.program, *program);
    // A second client takes over only after SAFE; the first hears it lost the board.
    let newcomer = RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(2)).unwrap();
    newcomer.open().unwrap();
    assert!(newcomer.safe().unwrap().stable());
    assert!(client.snapshot().is_err(), "the replaced client no longer owns the board");
    // Whoever still waits for its pulse is told that it was stopped: an error, as every client takes it.
    let stopped = client.wait_done(Some(Duration::ZERO), None).unwrap_err();
    assert_eq!((stopped.kind, stopped.message.as_str()), (zlc_pulse::Kind::Interrupted, "InterruptedError: the board was made safe when this client's ownership ended"));
    newcomer.load(program.clone(), None, Vec::new()).unwrap();
    newcomer.fire(0, 1).unwrap();
    assert_eq!(board.status(), STATUS_RUNNING);
    assert!(newcomer.wait_done(Some(Duration::from_millis(20)), None).unwrap().is_none(), "it plays on");
    newcomer.disconnect();
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(board.status(), 0, "a lost owner leaves the board SAFE");
    server.close();
}

/// The server tells whoever embeds it each change of the board's owner, naming the client by its
/// end of the command lane; a replaced client says why its lane ended on every later call; a client
/// held off (another holds the board) sends nothing, Stop included, and only lets its connection go.
#[test]
fn the_server_tells_each_change_of_owner_and_a_held_off_client_sends_nothing() {
    let board = Arc::new(MemoryRegisterTransport::new(&geometry(), false, false).unwrap());
    let streamer = PulseStreamer::new(board, geometry(), 50e6, target()).unwrap();
    streamer.open().unwrap();
    let mut server = PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
    let (told, owners) = std::sync::mpsc::channel::<Option<String>>();
    let told = std::sync::Mutex::new(told);
    server.on_owner(move |owner| { let _ = told.lock().unwrap().send(owner.map(str::to_owned)); });
    server.start().unwrap();
    let port = server.address().port();
    let next = || owners.recv_timeout(Duration::from_secs(5)).expect("an owner change");
    let named = |client: &RemotePulseStreamer| Some(client.local_address().expect("connected").to_string());
    let first = RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(2)).unwrap();
    first.open().unwrap();
    assert_eq!(next(), named(&first));
    // A newcomer takes it over: nobody owns it while the takeover SAFE runs, then the newcomer.
    let newcomer = RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(2)).unwrap();
    newcomer.open().unwrap();
    assert_eq!((next(), next()), (None, named(&newcomer)));
    let ended = first.snapshot().unwrap_err();
    assert!(ended.message.starts_with("the connection to the pulse server ended"), "{ended}");
    assert_eq!(first.snapshot().unwrap_err().message, format!("remote PulseStreamer is not open: {}", ended.message), "said again, not forgotten");
    // Held off, it sends nothing: every call answers why, and its close only lets go.
    first.refuse(Some("held by the newcomer".into()));
    for error in [first.safe().unwrap_err(), first.snapshot().unwrap_err(), first.open().unwrap_err(), first.wait_done(Some(Duration::ZERO), None).unwrap_err()] {
        assert_eq!((error.kind, error.message.as_str()), (zlc_pulse::Kind::Runtime, "held by the newcomer"));
    }
    first.close().unwrap();
    assert!(newcomer.snapshot().is_ok(), "the newcomer still owns the board");
    newcomer.disconnect();
    assert_eq!(next(), None, "it let the board go");
    // No longer held off, it takes the board back.
    first.refuse(None);
    first.open().unwrap();
    assert_eq!(next(), named(&first));
    server.close();
    assert_eq!(next(), None, "the server's shutdown lets it go");
}
