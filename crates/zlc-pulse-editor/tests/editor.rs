//! The Pulse Editor's flows end to end on the virtual board, with the host's
//! lanes run in line: author, save, reopen; connect; On Pulse, Stop; how a
//! pulse ended; a scan table and Hold; Value Config. No hardware.
use serde_json::{Map, Value, json};
use zlc_pulse_editor::editor::{Deployed, Editor};
use zlc_pulse::board::{Board, Fate, Fired};
use zlc_pulse_editor::session::Job;

#[path = "../../zlc-pulse/tests/line/mod.rs"]
mod line;
use line::Line;

fn args(value: Value) -> Map<String, Value> { value.as_object().cloned().unwrap() }

/// The host's lanes, run here one after another.
fn settle(editor: &mut Editor) {
    loop {
        let jobs = editor.take_jobs();
        if jobs.is_empty() { return; }
        for job in jobs {
            let outcome = match job {
                Job::Device { work } | Job::Safe { work } => work(),
                Job::Program { then, .. } => then(Err("no interpreter in this test".into())),
            };
            editor.deliver(outcome);
        }
    }
}

/// As the host does when the board tells that what it played last is over, or lost.
fn ended(editor: &mut Editor) {
    let board = editor.board().unwrap().clone();
    let _ = board.wait_report(board.last_fire().unwrap().command_id.unwrap(), None);
    editor.board_touched();
    settle(editor);
}

/// As the host does: the file a command writes put on the disk, then its answer.
fn written(editor: &mut Editor, answer: zlc_pulse_editor::editor::Answer) -> zlc_pulse_editor::editor::Answer {
    let Some(write) = editor.take_write() else { return answer };
    let result = zlc_pulse::codec::write_file(&write.path, &write.bytes).map_err(|error| error.message);
    editor.written(write, result)
}

/// As the host does once a beat: the window is sent what there is to show, and its page has it.
fn shown(editor: &mut Editor) -> Value { handed_on(editor, true) }

/// What there is to show, handed on to a page that has it (`told`) or to none.
fn handed_on(editor: &mut Editor, told: bool) -> Value {
    let mut state = editor.state();
    let sent = state.clone();
    editor.recycle(&mut state, told);
    sent
}

/// The operator's command, given in a window that has been sent all before it.
fn command(editor: &mut Editor, action: &str, value: Value) -> Value {
    shown(editor);
    let answer = editor.command(action, &args(value), true);
    let answer = written(editor, answer);
    settle(editor);
    answer.unwrap_or_else(|error| panic!("{action}: {error}"))
}

fn temp(name: &str) -> std::path::PathBuf {
    let folder = std::env::temp_dir().join(format!("zlc_pulse_editor_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

#[test]
fn author_save_reopen_connect_fire_and_stop() {
    let folder = temp("flow");
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    editor.start_new_pulse().unwrap();
    let state = editor.state();
    assert_eq!(state["schedule"]["periods"].as_array().unwrap().len(), 2);
    assert_eq!(state["title"], "PulseGUI · untitled");
    assert_eq!(state["dirty"], false, "nothing of anybody's is lost with it");
    assert_eq!(state["preview"]["selectors"], true, "selectors default on");
    assert_eq!(state["status"], "idle", "no board: nothing runs yet");
    command(&mut editor, "pulse_edit", json!({"edit": "duration", "period_id": "period1", "value": "2.5", "unit": "µs"}));
    command(&mut editor, "pulse_edit", json!({"edit": "digital", "period_id": "period2", "port_key": "probe", "high": true}));
    command(&mut editor, "pulse_edit", json!({"edit": "period_add", "before_item": null}));
    let state = editor.state();
    assert_eq!(state["schedule"]["periods"][0]["duration"]["text"], "2.5");
    assert_eq!(state["schedule"]["periods"].as_array().unwrap().len(), 3);
    assert_eq!(state["dirty"], true);
    // A refused edit is said, and the pulse is kept.
    assert!(editor.command("pulse_edit", &args(json!({"edit": "duration", "period_id": "nope", "value": 1, "unit": "ns"})), true).is_err());
    assert_eq!(editor.state()["message"]["kind"], "warning");

    let path = folder.join("first.json");
    command(&mut editor, "pulse_save", json!({"path": path.display().to_string()}));
    let state = editor.state();
    assert_eq!(state["dirty"], false);
    assert_eq!(state["title"], "PulseGUI · first", "the file names the pulse");
    let mut reopened = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    command(&mut reopened, "pulse_open", json!({"path": path.display().to_string()}));
    let without_revision = |mut schedule: Value| { schedule["revision"] = Value::Null; schedule };
    assert_eq!(without_revision(reopened.state()["schedule"].clone()), without_revision(editor.state()["schedule"].clone()));

    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    let state = editor.state();
    assert!(state["connection"]["status"].as_str().unwrap().starts_with("virtual · "), "{}", state["connection"]);
    assert_eq!(state["control"]["can_run"], true);
    // Run repeats 0: the pulse plays until Stop.
    command(&mut editor, "pulse_fire", json!({}));
    let state = editor.state();
    assert_eq!(state["board"]["firing"], true, "{}", state["message"]);
    assert_eq!(state["status"], "running-synced");
    command(&mut editor, "pulse_edit", json!({"edit": "digital", "period_id": "period2", "port_key": "probe", "high": false}));
    assert_eq!(editor.state()["status"], "running-stale", "an edit makes the board older than the screen");
    command(&mut editor, "pulse_stop", json!({}));
    let state = editor.state();
    assert_eq!(state["board"]["firing"], false);
    assert_eq!(state["summary"], "Stopped");
    assert_eq!(state["status"], "dirty-ready");

    // Finite: two runs, then the board tells that they are over.
    command(&mut editor, "pulse_edit", json!({"edit": "run_repeats", "repeats": 2}));
    command(&mut editor, "pulse_fire", json!({}));
    ended(&mut editor);
    let state = editor.state();
    assert_eq!(state["board"]["firing"], false, "its two runs are played out");
    assert!(state["message"].is_null() || state["message"]["kind"] != "warning" || state["message"]["text"] != "", "{}", state["message"]);
    command(&mut editor, "pulse_connect", json!({"mode": "offline"}));
    assert_eq!(editor.state()["connection"]["status"], "edit only");
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn scan_table_hold_and_value_config() {
    let folder = temp("scan");
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    editor.start_new_pulse().unwrap();
    command(&mut editor, "pulse_edit", json!({"edit": "binding", "field_kind": "duration", "period_id": "period1", "scan": true, "source": "default"}));
    let table = folder.join("points.csv");
    std::fs::write(&table, "# a sweep\nduration:period1\n1000\n2000\n3000\n").unwrap();
    command(&mut editor, "pulse_scan", json!({"op": "load_array", "path": table.display().to_string()}));
    let state = editor.state();
    assert_eq!(state["scan"]["points"], 3, "{}", state["scan"]);
    assert!(state["scan"]["table_text"].as_str().unwrap().contains("2000"), "{}", state["scan"]["table_text"]);
    assert_eq!(state["schedule"]["scan_summary_text"], "1 slot · 3 points");
    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    command(&mut editor, "pulse_step", json!({"delta": 2}));
    let state = editor.state();
    assert_eq!(state["control"]["held_point"], 2);
    assert_eq!(state["board"]["firing"], true);
    assert!(state["scan"]["progress_text"].as_str().unwrap().starts_with("Held at scan point 3 of 3"), "{}", state["scan"]["progress_text"]);
    assert_eq!(state["status"], "running-synced", "a held row is this pulse");
    command(&mut editor, "pulse_stop", json!({}));
    // Saved under the Pulse's folder: one named column per driven field.
    let saved = command(&mut editor, "pulse_scan", json!({"op": "save_array"}));
    let path = saved["path"].as_str().unwrap().to_owned();
    command(&mut editor, "pulse_scan", json!({"op": "clear"}));
    command(&mut editor, "pulse_scan", json!({"op": "load_array", "path": path}));
    assert_eq!(editor.state()["scan"]["points"], 3);

    // Value Config: a saved value feeds a Config-bound field while Config is on.
    command(&mut editor, "pulse_edit", json!({"edit": "binding", "field_kind": "duration", "period_id": "period2", "scan": false, "source": "config"}));
    command(&mut editor, "pulse_config", json!({"op": "binding", "field_id": "duration:period2", "key": "wait"}));
    command(&mut editor, "pulse_config", json!({"op": "edit", "rows": [["wait", "4", "µs"]]}));
    let values = folder.join("config_values").join("current.json");
    command(&mut editor, "pulse_config", json!({"op": "save", "path": values.display().to_string()}));
    command(&mut editor, "pulse_config", json!({"op": "mode", "enabled": true}));
    let state = editor.state();
    let period = &state["schedule"]["periods"][1];
    assert_eq!(period["duration"]["source"], "config");
    assert_eq!(period["duration"]["config_active"], true, "{period}");
    assert_eq!(period["duration"]["text"], "4000", "the effective value is shown");
    assert_eq!(state["config"]["bindings"][0][5], "Applied");
    let validated = command(&mut editor, "pulse_validate", json!({}));
    assert_eq!(validated["valid"], true);
    let _ = std::fs::remove_dir_all(&folder);
}

fn connected(name: &str) -> (std::path::PathBuf, Editor) {
    let folder = temp(name);
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    editor.start_new_pulse().unwrap();
    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    (folder, editor)
}

/// A table of three points on period1's duration.
fn with_scan(editor: &mut Editor, folder: &std::path::Path) {
    command(editor, "pulse_edit", json!({"edit": "binding", "field_kind": "duration", "period_id": "period1", "scan": true, "source": "default"}));
    let table = folder.join("points.csv");
    std::fs::write(&table, "duration:period1\n1000\n2000\n3000\n").unwrap();
    command(editor, "pulse_scan", json!({"op": "load_array", "path": table.display().to_string()}));
}

/// A Stop ends an On Pulse that is still on the device lane: that is over at once and fires nothing, and the Stop is
/// answered as soon as the board is safe, whatever else that lane is at.
#[test]
fn a_stop_ends_an_on_pulse_still_on_its_way() {
    let (folder, mut editor) = connected("supersede");
    command(&mut editor, "pulse_fire", json!({}));
    let board = editor.board().unwrap().clone();
    let first = board.last_fire().unwrap();
    editor.take_settled();
    editor.command("pulse_fire", &args(json!({})), true).unwrap();
    let ended = editor.begun().unwrap();
    editor.command("pulse_stop", &args(json!({})), true).unwrap();
    assert_eq!(editor.state()["summary"], "Stopping...");
    assert_eq!(editor.take_settled(), [(ended, Err(zlc_pulse::board::STOPPED.into()))]);
    let (mut drive, mut stop) = (None, None);
    for job in editor.take_jobs() {
        match job {
            Job::Device { work } => drive = Some(work),
            Job::Safe { work } => stop = Some(work),
            _ => {}
        }
    }
    editor.deliver(stop.expect("the Stop's SAFE")());
    let stopped = |editor: &mut Editor| {
        let state = editor.state();
        assert_eq!((&state["busy"], &state["stopping"], &state["summary"], &state["control"]["can_run"]), (&json!(null), &json!(false), &json!("Stopped"), &json!(true)));
    };
    stopped(&mut editor);
    assert!(!editor.deliver(drive.expect("the On Pulse")()), "nothing more is heard of it");
    stopped(&mut editor);
    assert_eq!(board.last_fire(), Some(Fired { fate: Fate::Safed, ..first }), "it has fired nothing");
    command(&mut editor, "pulse_sync", json!({}));
    assert!(editor.state()["busy"].is_null());
    let _ = std::fs::remove_dir_all(&folder);
}

/// How its pulse ended the board tells the editor, whether it was to end or not: a failure is said. A pulse that can no
/// longer be followed is said, still taken to play, and holds nobody off the board.
#[test]
fn a_pulse_that_fails_or_is_lost_is_told() {
    struct Broken;
    impl zlc_pulse::board::World for Broken {
        fn play_run(&self, _timeline: &zlc_pulse::json::Json, _begins: u64, _stop: &std::sync::Arc<zlc_pulse::transport::Event>) -> zlc_pulse::Result<()> {
            Err(zlc_pulse::Error::new(zlc_pulse::Kind::Runtime, "the simulation is gone"))
        }
    }
    let said = |editor: &mut Editor| { let state = editor.state(); (state["message"]["kind"].clone(), state["message"]["text"].as_str().unwrap_or("").to_owned()) };
    let (folder, mut editor) = connected("lost_pulse");
    editor.board().unwrap().set_world(Some(std::sync::Arc::new(Broken)));
    for repeats in [1, 0] {
        command(&mut editor, "pulse_edit", json!({"edit": "run_repeats", "repeats": repeats}));
        command(&mut editor, "pulse_fire", json!({}));
        ended(&mut editor);
        let (kind, text) = said(&mut editor);
        assert!(kind == "warning" && text.starts_with("The pulse failed: ") && text.contains("the simulation is gone"), "{repeats}: {kind} {text}");
        let state = editor.state();
        assert_eq!((&state["board"]["firing"], state["summary"].as_str(), &state["stopping"], editor.drives()), (&json!(false), Some(text.as_str()), &json!(false), false), "{repeats}");
    }
    let board = Board::virtual_board(None).unwrap();
    let geometry = board.description().geometry;
    let line = std::sync::Arc::new(Line::new(zlc_pulse::transport::MemoryRegisterTransport::new(&geometry, false, false).unwrap()));
    let streamer = zlc_pulse::device::PulseStreamer::new(line.clone(), geometry, board.description().clock_hz, board.description().target.clone()).unwrap();
    streamer.open().unwrap();
    let mut server = zlc_pulse::remote::PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
    server.start().unwrap();
    let playing = |editor: &mut Editor| {
        command(editor, "pulse_connect", json!({"mode": "remote", "endpoint": server.address().to_string()}));
        command(editor, "pulse_fire", json!({}));
        assert!(editor.drives(), "its pulse plays");
    };
    // A board that does not stop as it is let go.
    playing(&mut editor);
    line.safe_lost.store(true, std::sync::atomic::Ordering::SeqCst);
    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    let (kind, text) = said(&mut editor);
    assert!(kind == "warning" && text.starts_with("The previous board was let go, but FIRE ") && text.contains(" may still play: ")
            && text.contains("the board did not go safe: ") && text.contains("STILL PLAYING"), "{kind} {text}");
    // Said whoever asked for another connection; what became of that is said after it to the operator who did.
    let nobody = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    for (elsewhere, then) in [(json!({"mode": "offline"}), "Disconnected; this editor is now edit only"),
                              (json!({"mode": "remote", "endpoint": nobody}), "Cannot connect to remote ")] {
        for operator in [true, false] {
            line.safe_lost.store(false, std::sync::atomic::Ordering::SeqCst);
            playing(&mut editor);
            line.safe_lost.store(true, std::sync::atomic::Ordering::SeqCst);
            shown(&mut editor);
            editor.take_settled();
            editor.command("pulse_connect", &args(elsewhere.clone()), operator).unwrap();
            settle(&mut editor);
            let (kind, text) = said(&mut editor);
            let whole = |text: &str| text.starts_with("The previous board was let go, but FIRE ") && text.contains("STILL PLAYING and the board must be stopped another way.");
            assert!(kind == "warning" && whole(&text) && text.contains(then) == operator, "{elsewhere}: {kind} {text}");
            let (_, answer) = editor.take_settled().pop().unwrap();
            let warned = editor.facts()["last_warning"].as_str().unwrap().to_owned();
            match answer {
                Ok(answer) => assert!(answer["report"] == then && warned.contains("STILL PLAYING") && answer["last_warning"] == warned.as_str(), "{answer}"),
                Err(why) => assert!(whole(&why) && why.contains(then) && why == warned, "{why}"),
            }
        }
    }
    line.safe_lost.store(false, std::sync::atomic::Ordering::SeqCst);
    // A play and a Stop of a client's that the board does not take while it plays.
    playing(&mut editor);
    line.safe_lost.store(true, std::sync::atomic::Ordering::SeqCst);
    for (action, failed) in [("pulse_fire", "SAFE was not answered\nFiring stopped: "), ("pulse_stop", "Stop failed: ")] {
        shown(&mut editor);
        editor.command(action, &Map::new(), false).unwrap();
        settle(&mut editor);
        let (kind, text) = said(&mut editor);
        assert!(kind == "warning" && text.contains(failed), "{action}: {kind} {text}");
    }
    line.safe_lost.store(false, std::sync::atomic::Ordering::SeqCst);
    // The board of a server that goes away while it plays.
    playing(&mut editor);
    server.close();
    ended(&mut editor);
    let (kind, text) = said(&mut editor);
    assert!(kind == "warning" && text.starts_with("The pulse could not be followed to its end and may still play: "), "{kind} {text}");
    let state = editor.state();
    assert_eq!((&state["board"]["answering"], &state["control"]["running"], editor.drives()), (&json!(false), &json!(true), false));
    // Letting that board go says so again: there was nobody to make it safe.
    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    let (kind, text) = said(&mut editor);
    assert!(kind == "warning" && text.starts_with("The previous board was let go, but FIRE ") && text.contains(" could not be followed to its end and may still play: "), "{kind} {text}");
    assert_eq!(editor.state()["control"]["running"], json!(false), "the next one plays nothing");
    let _ = std::fs::remove_dir_all(&folder);
}

/// What the editor says stands until the window's page has it, whatever is said next; a client's command leaves it as it is.
#[test]
fn nothing_said_is_lost_by_what_is_said_next() {
    let folder = temp("said");
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    editor.start_new_pulse().unwrap();
    let wrong = args(json!({"edit": "period_remove", "period_id": "none"}));
    let message = |editor: &mut Editor| shown(editor)["message"].clone();
    editor.warn("The board was let go");
    assert_eq!(editor.command("pulse_edit", &wrong, false).unwrap_err(), "this pulse has no period 'none'");
    for _ in 0..2 { editor.command("pulse_edit", &wrong, true).unwrap_err(); }
    editor.warn("The board was let go");
    let said = json!({"id": 4, "kind": "warning", "text": "The board was let go\nthis pulse has no period 'none'"});
    assert_eq!(handed_on(&mut editor, false)["message"], said, "no page is up");
    assert_eq!((message(&mut editor), message(&mut editor)), (said, Value::Null));
    // Shown: a new one stands alone, a confirmation as what it is.
    command(&mut editor, "pulse_save", json!({"path": folder.join("one.json").display().to_string()}));
    assert_eq!(message(&mut editor), json!({"id": 5, "kind": "info", "text": "Saved one.json"}));
    // It is saved once its file is written; one that cannot be is not said to be.
    editor.command("pulse_save", &args(json!({"path": folder.join("two.json").display().to_string()})), true).unwrap();
    assert_eq!(message(&mut editor), Value::Null, "nothing yet");
    let write = editor.take_write().unwrap();
    assert_eq!(editor.written(write, Err("the disk is full".into())).unwrap_err(), "Cannot save: the disk is full");
    assert_eq!(message(&mut editor), json!({"id": 6, "kind": "warning", "text": "Cannot save: the disk is full"}));
    let _ = std::fs::remove_dir_all(&folder);
}

/// An answer has what its own command warned of, and nothing that another's did meanwhile; a look has all of it. What a
/// client's command warns of is its answer's alone, whichever way it comes in.
#[test]
fn an_answer_has_only_what_its_own_command_warned_of() {
    let (folder, mut editor) = connected("own_words");
    let (wrong, refused) = (args(json!({"edit": "period_remove", "period_id": "none"})), "this pulse has no period 'none'");
    let file = folder.join("one.json").display().to_string();
    // A save, and a play that comes to nothing, each with another's refusal while it goes on.
    editor.board().unwrap().close().unwrap();
    for operator in [true, false] {
        editor.command("pulse_save", &args(json!({"path": file})), operator).unwrap();
        let write = editor.take_write().unwrap();
        assert_eq!(editor.command("pulse_edit", &wrong, !operator).unwrap_err(), refused);
        assert_eq!(editor.written(write, Ok(())), Ok(json!({"path": file})));
        editor.command("pulse_fire", &Map::new(), operator).unwrap();
        assert_eq!(editor.command("pulse_edit", &wrong, !operator).unwrap_err(), refused);
        editor.take_settled();
        settle(&mut editor);
        let came = editor.take_settled().pop().unwrap().1.unwrap_err();
        assert!(came.starts_with("Firing stopped: "), "{came}");
        assert_eq!(editor.facts()["last_warning"], format!("{refused}\n{came}"));
    }
    // A pulse a Figure recorded, whose delayed output this board has not.
    command(&mut editor, "pulse_connect", json!({"mode": "virtual"}));
    command(&mut editor, "pulse_edit", json!({"edit": "delay", "port_key": "cooling", "value": 1, "unit": "µs"}));
    command(&mut editor, "pulse_save", json!({"path": file}));
    let recorded = std::fs::read_to_string(&file).unwrap().replace("\"cooling\"", "\"gone\"");
    for operator in [true, false] {
        shown(&mut editor);
        let opened = editor.open_recorded(&recorded, true, operator).unwrap();
        let said = "This board has no matching gone; those outputs or bindings were dropped from the pulse rather than driven blind";
        assert_eq!(opened, json!({"path": null, "last_warning": said}));
        assert_eq!(editor.state()["message"]["text"], if operator { json!(said) } else { Value::Null });
    }
    let _ = std::fs::remove_dir_all(&folder);
}

/// Whoever asked is told what came of it, at once or once the board is through with it: of a client's command the window
/// has the summary line and no dialog. What the board still plays against what was asked, or may, the operator is told of.
#[test]
fn a_clients_board_command_is_answered_and_leaves_the_operator_alone() {
    let (folder, mut editor) = connected("asked");
    fn ask(editor: &mut Editor, action: &str, value: Value) -> (std::result::Result<Value, String>, Value, Value) {
        shown(editor);
        editor.take_settled();
        editor.command(action, &args(value), false).unwrap();
        settle(editor);
        let state = editor.state();
        (editor.take_settled().pop().unwrap().1, state["summary"].clone(), state["message"]["text"].clone())
    }
    let nothing = "The board has no pulse applied yet; there is nothing to sync";
    assert_eq!(ask(&mut editor, "pulse_sync", json!({})).0, Err(nothing.into()));
    command(&mut editor, "pulse_fire", json!({}));
    let (came, summary, said) = ask(&mut editor, "pulse_sync", json!({}));
    let report = came.unwrap()["report"].as_str().unwrap().to_owned();
    assert!(report.starts_with("Synced from the board"), "{report}");
    assert_eq!((summary, said), (json!(report), Value::Null));
    command(&mut editor, "pulse_edit", json!({"edit": "duration", "period_id": "period1", "value": "2.5", "unit": "µs"}));
    let (came, _, said) = ask(&mut editor, "pulse_sync", json!({}));
    assert!(came.unwrap_err().contains("pass discard_changes=true"), "what the client can do");
    assert_eq!(said, Value::Null);
    let _ = std::fs::remove_dir_all(&folder);
}

/// Nothing is saved before its file is written: one that cannot be written has changed nothing, and nothing that has come
/// about meanwhile is undone by it, or taken for saved.
#[test]
fn a_save_changes_nothing_before_its_file_is_written() {
    let (folder, mut editor) = connected("saves");
    let file = |name: &str| folder.join(name).display().to_string();
    let periods = editor.control_state()["authored"]["periods"].as_array().unwrap().iter().map(|p| p["period_id"].clone()).collect::<Vec<_>>();
    command(&mut editor, "pulse_subpulse", json!({"op": "group", "items": [["period", periods[1]]]}));
    let block = editor.control_state()["authored"]["components"][0]["component_id"].clone();
    command(&mut editor, "pulse_subpulse", json!({"op": "select", "component_id": block}));
    command(&mut editor, "pulse_config", json!({"op": "edit", "rows": [["wait", "4", "µs"]]}));
    let saves = [("pulse_save", json!({"path": file("pulse.json")})), ("pulse_config", json!({"op": "save", "path": file("values.json")})),
                 ("pulse_subpulse", json!({"op": "save_as", "component_id": block, "path": file("block.json")}))];
    let stands = |editor: &Editor| {
        let mut state = editor.control_state();
        state["last_warning"].take();
        (state, editor.board().unwrap().config().held())
    };
    for fails in [true, false] {
        for (action, value) in &saves {
            let before = stands(&editor);
            editor.command(action, &args(value.clone()), true).unwrap();
            assert_eq!(stands(&editor), before, "{action}: nothing yet");
            let write = editor.take_write().unwrap();
            if fails {
                assert_eq!(editor.written(write, Err("the disk is full".into())).unwrap_err(), "Cannot save: the disk is full");
                assert_eq!(stands(&editor), before, "{action}: as it was");
            } else { assert_eq!(editor.written(write, Ok(())), Ok(json!({"path": value["path"]})), "{action}"); }
        }
    }
    let state = editor.control_state();
    assert_eq!((&state["path"], &state["config"]["active_path"], &state["authored"]["components"][0]["path"]), (&saves[0].1["path"], &saves[1].1["path"], &saves[2].1["path"]));
    assert_eq!((&state["config"]["draft_dirty"], editor.board().unwrap().config().values()), (&json!(false), vec![("wait".into(), (4.0, "µs".into()))]));
    // What a Sync brings while a file is being written stays: that is not the pulse the file holds.
    let (_, mut editor) = connected("saves");
    let lasts = |editor: &mut Editor, value: &str| { command(editor, "pulse_edit", json!({"edit": "duration", "period_id": periods[0], "value": value, "unit": "µs"})); };
    for fails in [true, false] {
        lasts(&mut editor, "7");
        command(&mut editor, "pulse_fire", json!({}));
        command(&mut editor, "pulse_stop", json!({}));
        lasts(&mut editor, "9");
        editor.command("pulse_sync", &args(json!({"discard_changes": true})), true).unwrap();
        let sync = editor.take_jobs().into_iter().find_map(|job| if let Job::Device { work } = job { Some(work) } else { None }).unwrap();
        editor.command("pulse_save", &args(json!({"path": file("nine.json")})), true).unwrap();
        let write = editor.take_write().unwrap();
        editor.deliver(sync());
        assert_eq!(editor.written(write, if fails { Err("the disk is full".into()) } else { Ok(()) }).is_err(), fails);
        let state = editor.control_state();
        assert_eq!((&state["authored"]["periods"][0]["duration"], &state["dirty"]), (&json!(7), &json!(true)), "{fails}: {}", state["authored"]["periods"][0]);
        assert_eq!(state["path"], if fails { String::new() } else { file("nine.json") });
    }
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2: the digest the board reports after On Pulse is what this revision plays, its Config
/// filled in; the editor's own compile does not have the Config values.
#[test]
fn on_pulse_of_a_config_pulse_is_synchronized() {
    let (folder, mut editor) = connected("config_digest");
    command(&mut editor, "pulse_edit", json!({"edit": "binding", "field_kind": "duration", "period_id": "period2", "scan": false, "source": "config"}));
    command(&mut editor, "pulse_config", json!({"op": "binding", "field_id": "duration:period2", "key": "wait"}));
    command(&mut editor, "pulse_config", json!({"op": "edit", "rows": [["wait", "4", "µs"]]}));
    command(&mut editor, "pulse_config", json!({"op": "save", "path": folder.join("config_values").join("current.json").display().to_string()}));
    command(&mut editor, "pulse_config", json!({"op": "mode", "enabled": true}));
    command(&mut editor, "pulse_fire", json!({}));
    let state = editor.state();
    assert_eq!(state["control"]["synchronized"], true, "{}", state["board"]);
    assert_eq!(state["status"], "running-synced");
    command(&mut editor, "pulse_stop", json!({}));
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2 `_adopt_applied`: a board holding one row of this draft's scan (Hold, Step) keeps the
/// draft and its table.
#[test]
fn sync_while_holding_a_point_keeps_the_draft_and_its_table() {
    let (folder, mut editor) = connected("hold_sync");
    with_scan(&mut editor, &folder);
    command(&mut editor, "pulse_step", json!({"delta": 2}));
    command(&mut editor, "pulse_sync", json!({}));
    let state = editor.state();
    assert_eq!(state["scan"]["points"], 3);
    assert_eq!(state["message"]["text"], "The board is holding scan point 3 of this pulse; the draft and its scan table are kept");
    assert_eq!(editor.control_state()["authored"]["bindings"][0]["scan"], true);
    command(&mut editor, "pulse_stop", json!({}));
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2 `_render_scan_progress`: while the board plays the table and the Scan page is shown,
/// its line says which point the board is on.
#[test]
fn the_scan_page_says_where_the_board_is() {
    let (folder, mut editor) = connected("progress");
    with_scan(&mut editor, &folder);
    command(&mut editor, "pulse_edit", json!({"edit": "run_repeats", "repeats": 1}));
    command(&mut editor, "pulse_fire", json!({}));
    command(&mut editor, "pulse_page", json!({"page": "Scan"}));
    editor.poll();
    settle(&mut editor);
    let progress = editor.state()["scan"]["progress_text"].as_str().unwrap().to_owned();
    assert!(progress.starts_with("Scan: point ") && progress.contains(" / 3  "), "{progress}");
    command(&mut editor, "pulse_stop", json!({}));
    let _ = std::fs::remove_dir_all(&folder);
}

/// What a command set going is told for by its number, once: a play that a Stop came before did not come about, and each
/// Stop is a SAFE of its own.
#[test]
fn how_a_board_command_came_out_is_told_once() {
    use zlc_pulse_editor::session::Going;
    let (folder, mut editor) = connected("outcomes");
    editor.take_settled();
    let mut ask = |action: &str| { let taken = editor.command(action, &Map::new(), false); assert!(taken.is_ok(), "{action}: {taken:?}"); editor.begun().unwrap() };
    let (play, stop, again) = (ask("pulse_fire"), ask("pulse_stop"), ask("pulse_stop"));
    settle(&mut editor);
    let stopped = Ok(json!({"stopped": true}));
    assert_eq!(editor.take_settled(), [(play, Err(zlc_pulse::board::STOPPED.into())), (stop, stopped.clone()), (again, stopped)]);
    assert!(editor.take_settled().is_empty());
    assert_eq!((editor.command("pulse_validate", &Map::new(), false).is_ok(), editor.begun()), (true, None::<Going>));
    let _ = std::fs::remove_dir_all(&folder);
}

/// A client sees no page: its edit answers with what it changed, in the rows `pulse_state` has, and what the editor
/// let go because of it. One that names what the pulse does not have is refused, whichever it is.
#[test]
fn a_clients_edit_answers_with_what_it_changed() {
    let folder = temp("client");
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    let mut ask = |action: &str, value: Value| editor.command(action, &args(value), false);
    let ids = |rows: &Value, id: &str| rows.as_array().map(|rows| rows.iter().map(|row| row[id].as_str().unwrap().to_owned()).collect::<Vec<_>>()).unwrap_or_default();
    let new = ask("pulse_new", json!({})).unwrap();
    assert_eq!((ids(&new["authored"]["periods"], "period_id"), new["authored"]["order"].clone()),
               (vec!["period1".to_owned(), "period2".to_owned()], json!([["period", "period1"], ["period", "period2"]])));
    let mut edit = |value: Value| ask("pulse_edit", value);
    let added = edit(json!({"edit": "period_add", "before_item": null})).unwrap();
    assert_eq!((ids(&added["authored"]["periods"], "period_id"), added["authored"].get("ports")), (vec!["period3".to_owned()], None));
    // As the board's clock takes it, not as it was asked.
    let taken = edit(json!({"edit": "duration", "period_id": "period3", "value": -1, "unit": "ms"})).unwrap();
    assert!(taken["authored"]["periods"][0]["duration"].as_f64().unwrap() > 0.0, "{taken}");
    let high = edit(json!({"edit": "digital", "period_id": "period3", "port_key": "probe", "high": true})).unwrap();
    assert!(high["authored"]["periods"][0]["high"].as_array().unwrap().contains(&json!("probe")), "{high}");
    assert_eq!(edit(json!({"edit": "digital", "period_id": "period3", "port_key": "probe", "high": true})), Ok(Value::Null), "it was so");
    let bracket = edit(json!({"edit": "bracket_add", "start": "period3", "end": "period3", "count": 2})).unwrap();
    assert_eq!(ids(&bracket["authored"]["brackets"], "bracket_id"), ["bracket1"]);
    edit(json!({"edit": "binding", "field_kind": "duration", "period_id": "period3", "scan": true, "source": "default"})).unwrap();
    let gone = edit(json!({"edit": "period_remove", "period_id": "period3"})).unwrap();
    assert_eq!((gone["authored"]["periods_gone"].clone(), gone["authored"]["bindings_gone"].clone()), (json!(["period3"]), json!(["duration:period3"])));
    for wrong in [
        json!({"edit": "period_name", "period_id": "none", "name": "x"}), json!({"edit": "period_remove", "period_id": "none"}),
        json!({"edit": "remove_items", "items": [["period", "none"]]}), json!({"edit": "remove_items", "items": [["bracket", "none:start"]]}), json!({"edit": "remove_items", "items": [["bracket", "none"]]}),
        json!({"edit": "period_add", "before_item": ["period", "none"]}), json!({"edit": "bracket", "bracket_id": "none", "start": "period1", "end": "period1", "count": 2}),
        json!({"edit": "bracket_name", "bracket_id": "none", "name": "x"}), json!({"edit": "bracket_remove", "bracket_id": "none"}),
        json!({"edit": "digital", "period_id": "period1", "port_key": "none", "high": true}), json!({"edit": "analog", "period_id": "period1", "port_key": "none", "mode": "hold"}),
        json!({"edit": "delay", "port_key": "none", "value": 0, "unit": "ns"}), json!({"edit": "fill_port", "port_key": "none"}),
        json!({"edit": "port_label", "port_key": "none", "label": "x"}), json!({"edit": "visible_ports", "ports": ["none"]}),
    ] {
        let said = edit(wrong.clone()).unwrap_err();
        assert!(said.starts_with("this pulse has no ") && said.ends_with(" 'none'"), "{wrong}: {said}");
    }
    let _ = std::fs::remove_dir_all(&folder);
}

/// The status poll asks twice a second: an answer that finds the board as it was changes nothing
/// the window shows (no view is made of it); one that finds it changed does.
#[test]
fn a_status_answer_that_finds_the_board_as_it_was_changes_nothing_shown() {
    let (folder, mut editor) = connected("poll");
    // The status question asked, answered by the board, and delivered.
    let answer = |editor: &mut Editor| {
        let mut jobs = editor.take_jobs();
        assert_eq!(jobs.len(), 1, "one status question");
        let Job::Device { work } = jobs.remove(0) else { panic!("the status question is a device job") };
        editor.deliver(work())
    };
    let poll = |editor: &mut Editor| { editor.poll(); answer(editor) };
    assert!(!poll(&mut editor), "idle and idle again");
    assert!(!poll(&mut editor));
    // Something else drove the board: the next answer finds it playing.
    let board = editor.board().unwrap().clone();
    let sequence = editor.sequence().unwrap().clone();
    zlc_pulse::run::run_sequence(&board, &board.leave(), &sequence, &[], None, 0, 1).unwrap();
    editor.board_touched();
    assert!(answer(&mut editor), "the board now plays");
    board.safe().unwrap();
    assert!(poll(&mut editor), "stopped");
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2 device use: while a run holds the sequencer the editor's Stop is refused; the node's Stop
/// makes the board safe.
#[test]
fn stop_is_refused_while_a_run_holds_the_board() {
    let (folder, mut editor) = connected("claimed_stop");
    editor.set_claimed_by(Some("Calibration".into()));
    assert_eq!(editor.command("pulse_stop", &args(json!({})), true).unwrap_err(), "device is in use by Calibration");
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2 confirm_pulse_discard: Sync asks before the board's pulse replaces unsaved work; yes syncs again.
#[test]
fn sync_asks_before_replacing_unsaved_work() {
    let (folder, mut editor) = connected("sync_discard");
    command(&mut editor, "pulse_fire", json!({}));
    command(&mut editor, "pulse_edit", json!({"edit": "duration", "period_id": "period1", "value": "2.5", "unit": "µs"}));
    command(&mut editor, "pulse_sync", json!({}));
    let state = editor.state();
    assert_eq!(state["message"]["kind"], "sync_discard");
    assert_eq!(state["schedule"]["periods"][0]["duration"]["text"], "2.5", "nothing replaced yet");
    command(&mut editor, "pulse_sync", json!({"discard_changes": true}));
    let state = editor.state();
    assert!(state["message"]["text"].as_str().unwrap().starts_with("Synced from the board"), "{}", state["message"]);
    assert_ne!(state["schedule"]["periods"][0]["duration"]["text"], "2.5", "the board's pulse");
    command(&mut editor, "pulse_stop", json!({}));
    let _ = std::fs::remove_dir_all(&folder);
}

/// v2 PE:1306: the session's board brings its own Config; the editor shows it and pushes none of its own.
#[test]
fn the_session_board_keeps_its_own_config() {
    let folder = temp("given_config");
    let mut editor = Editor::new(Some(Deployed::load().unwrap()), folder.clone());
    command(&mut editor, "pulse_config", json!({"op": "edit", "rows": [["other", "1", "µs"]]}));
    command(&mut editor, "pulse_config", json!({"op": "save", "path": folder.join("mine.json").display().to_string()}));
    let board = Board::virtual_board(None).unwrap();
    board.config().load_values(&[("wait".into(), (4.0, "µs".into()))], "device row").unwrap();
    editor.attach_given(board.clone(), "sequencer");
    assert_eq!(board.config().values(), vec![("wait".to_owned(), (4.0, "µs".to_owned()))]);
    assert_eq!(editor.state()["config"]["active_path"], "device row");
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn infinite_scan_cycles_advance_after_program_generation_and_from_held_point() {
    use zlc_pulse::scan::ScanTable;
    let (folder, mut editor) = connected("infinite_scan");
    for period in ["period1", "period2"] {
        command(&mut editor, "pulse_edit", json!({"edit":"binding", "field_kind":"duration", "period_id":period, "scan":true, "source":"default"}));
    }
    command(&mut editor, "pulse_scan", json!({"op":"repeats", "repeats":0}));
    command(&mut editor, "pulse_scan", json!({"op":"edit_source", "source":"a = [1000, 2000, 3000]\nb = [5000 - x for x in a]\nscan_table = {'duration:period1': a, 'duration:period2': b}"}));
    editor.command("pulse_scan", &args(json!({"op":"run"})), true).unwrap();
    for job in editor.take_jobs() {
        if let Job::Program { then, .. } = job {
            editor.deliver(then(Ok(Some(ScanTable::Columns(vec![
                ("duration:period1".into(), vec![1000.,2000.,3000.]),
                ("duration:period2".into(), vec![4000.,3000.,2000.])])))));
        } else { panic!("expected scan program"); }
    }
    assert_eq!(editor.state()["scan"]["points"], 3);
    assert_eq!(editor.take_settled().last(), Some(&(zlc_pulse_editor::session::Going::Program, Ok(json!({"points": 3})))));
    for runs in [0, 4] {
        command(&mut editor, "pulse_step", json!({"delta":1}));
        command(&mut editor, "pulse_edit", json!({"edit":"run_repeats", "repeats":runs}));
        command(&mut editor, "pulse_fire", json!({}));
        let board=editor.board().unwrap().clone();
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(2);
        let mut advanced=false;
        while std::time::Instant::now()<deadline {
            let snapshot=board.snapshot().unwrap();
            if snapshot.get("cursor").and_then(|v| v.as_int()).unwrap_or(0)>0 {advanced=true;break;}
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        editor.poll();settle(&mut editor);
        assert_eq!(editor.state()["board"]["run_repeats"], if runs==0 {1} else {runs});
        assert_eq!(editor.state()["board"]["scan_repeats"],0);
        assert!(advanced,"On Pulse must advance the cursor with infinite whole-table repeats");
        command(&mut editor,"pulse_stop",json!({}));
    }
    let _=std::fs::remove_dir_all(folder);
}
