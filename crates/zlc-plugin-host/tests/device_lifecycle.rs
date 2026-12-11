//! A device's life across a real plugin process (needs ZLC_PLUGIN_PYTHON): in the session journal,
//! its process's start, each open with where and how long, what the device says of itself, and a
//! failure whole, with the plugin's Python traceback; and a device whose call never returns, let go
//! by ending its process.
mod support;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use zlc_core::control::SafeActions;
use zlc_core::journal;
use zlc_core::runtime::Runtime;
use zlc_plugin_host::{ErrorKind, HostConfig, HostEvent, PluginHost};

#[test]
fn an_open_is_kept_with_its_process_its_time_and_a_failure_whole() {
    let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else {
        eprintln!("ZLC_PLUGIN_PYTHON is not set: skipping the plugin process test");
        return;
    };
    let folder = std::env::temp_dir().join(format!("zlc-journal-lifecycle-{}", journal::now_us()));
    journal::open(&folder).unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = HostConfig { python: python.clone().into(), python_path: vec![root.join("../../science/src"), root.join("tests/plugins")],
        packages: vec!["zlc_test_plugins".into()], memory_limit_mib: Some(3072) };
    let host = PluginHost::new(config, Runtime::new(), SafeActions::new(), |_| {}).unwrap();
    support::install(&host).unwrap();

    // What the device says of itself comes back with its open.
    let opened = host.open("echo", "test.echo", json!({"gain": 2.0}), json!({})).unwrap();
    assert_eq!(opened["device_info"], json!({"model": "echo", "serial": "gain-2.0"}), "a fact with no value is left out");
    let pid = host.instances().into_iter().find(|(name, ..)| name == "echo").unwrap().2;
    // A device whose open raises: its failure, traceback and all.
    let held = folder.join("held.txt");
    let failed = host.open("broken", "test.failed_init", json!({"path": held}), json!({})).unwrap_err();
    assert!(failed.traceback.contains("initialization verification failed"), "{failed:?}");
    // A device another client holds: the processes with its SDK loaded are named. The "SDK" is a
    // copy of a system DLL under the fixture type's module name, loaded by a helper of this test.
    let sdk = folder.join(format!("zlc_fixture_sdk_{}.dll", std::process::id()));
    std::fs::copy(std::path::Path::new(&std::env::var("SystemRoot").unwrap()).join("System32").join("version.dll"), &sdk).unwrap();
    let helpers = zlc_core::process::Job::new(None).unwrap();
    let mut helper = helpers.spawn(std::process::Command::new(&python).args(["-c",
        "import ctypes, os, sys, time; ctypes.WinDLL(sys.argv[1]); print(os.getpid(), flush=True); time.sleep(60)"]).arg(&sdk)
        .stdout(std::process::Stdio::piped()), 0x0800_0000).unwrap();
    let mut said = String::new();
    std::io::BufRead::read_line(&mut std::io::BufReader::new(helper.stdout.take().unwrap()), &mut said).unwrap();
    let holder: u32 = said.trim().parse().expect("the helper's interpreter pid");
    let refused = host.open("held", "test.held", json!({}), json!({})).unwrap_err();
    let named = refused.holders.as_ref().expect("the holders, beside the refusal")["processes"].as_array().unwrap().clone();
    let found = named.iter().find(|process| process["pid"] == holder).unwrap_or_else(|| panic!("the helper among {named:#?}"));
    assert_eq!((&found["ours"], &found["modules"]), (&json!(true), &json!([sdk.file_name().unwrap().to_string_lossy()])));
    assert!(found["command_line"].as_str().is_some_and(|line| line.contains("ctypes.WinDLL")) && found["started_us"].as_u64().is_some(), "{found}");
    assert!(refused.message.contains(&format!("pid {holder} ")), "the operator reads who holds it: {}", refused.message);
    drop(helpers);
    let _ = helper.wait();
    host.close("echo").unwrap();

    let read = || -> Vec<Value> {
        let (session, _) = journal::sessions().unwrap();
        std::fs::read_to_string(&session).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect()
    };
    // The process's end is said by its reader once its output closes, a moment after it was retired.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let lines = loop {
        let lines = read();
        if lines.iter().any(|line| line["ev"] == "process_ended" && line["pid"] == pid) || std::time::Instant::now() > deadline { break lines; }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let said = |event: &str, instance: &str| lines.iter().find(|line| line["ev"] == event && line["instance"] == instance).cloned()
        .unwrap_or_else(|| panic!("no {event} of {instance} in {lines:#?}"));
    // The process the device opened in (discovery may have had one of its own before it).
    let started = lines.iter().find(|line| line["ev"] == "process_started" && line["pid"] == pid).expect("the process's start");
    assert_eq!(started["key"], "plugins");
    // It ended once nothing used it any more: asked to, not a crash, and it exited when asked.
    let ended = lines.iter().find(|line| line["ev"] == "process_ended" && line["pid"] == pid).expect("the process's end");
    assert_eq!((&ended["expected"], &ended["ended_by"]), (&json!(true), &json!("exited when asked")));

    let open = said("device_open", "echo");
    assert_eq!((&open["src"], &open["type_id"], &open["pid"], &open["outcome"], &open["error"]), (&json!("plugins"), &json!("test.echo"), &json!(pid), &json!("opened"), &Value::Null));
    assert!(open["ms"].as_f64().is_some_and(|ms| ms > 0.0), "how long it took: {open}");

    let broken = said("device_open", "broken");
    assert_eq!((&broken["outcome"], &broken["error"]["type"]), (&json!("failed"), &json!("builtins:RuntimeError")));
    let traceback = broken["error"]["traceback"].as_str().unwrap();
    assert!(traceback.starts_with("Traceback") && traceback.contains("initialization verification failed"), "the traceback whole: {traceback}");

    let held = said("device_open", "held");
    assert_eq!((&held["outcome"], &held["error"]["type"]), (&json!("failed"), &json!("zlc_plugin.wire:DeviceHeld")));
    assert!(held["error"]["holders"]["processes"].as_array().is_some_and(|named| named.iter().any(|process| process["pid"] == holder)), "{held}");

    let closed = said("device_close", "echo");
    assert_eq!((&closed["pid"], &closed["outcome"]), (&json!(pid), &json!("closed")));
    // The same lines, in the same order, in the rolling journal.
    let rolling: Vec<Value> = journal::segments().iter().flat_map(|path| std::fs::read_to_string(path).unwrap().lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>()).collect();
    assert!(lines.iter().all(|line| rolling.contains(line)), "every lifecycle line is in the hour's journal too");
    drop(host);
    std::fs::remove_dir_all(&folder).ok();
}

/// A call that never returns (a vendor SDK stuck in its driver): its instance is declared lost, its
/// process is ended within the release bound -- what the OS then closes is what the instance held --
/// while an instance in another process carries on; the instance its process also served is
/// displaced (opened again by the application); its close is answered, never "still releasing";
/// and it opens again at once. An open of the name while it is still being let go waits for that,
/// or for its process to be ended, and is never refused.
#[test]
fn a_device_whose_call_never_returns_is_let_go_by_ending_its_process() {
    let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else {
        eprintln!("ZLC_PLUGIN_PYTHON is not set: skipping the plugin process test");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = HostConfig { python: python.into(), python_path: vec![root.join("../../science/src"), root.join("tests/plugins")],
        packages: vec!["zlc_test_plugins".into()], memory_limit_mib: Some(3072) };
    let (sender, events) = mpsc::channel();
    let sender = std::sync::Mutex::new(sender);
    let host = PluginHost::new(config, Runtime::new(), SafeActions::new(), move |event| { let _ = sender.lock().unwrap().send(event); }).unwrap();
    support::install(&host).unwrap();
    let pid = |name: &str| host.instances().into_iter().find(|(open, ..)| open == name).map(|(.., pid)| pid);
    // The release bound (LOST_RELEASE, 10 s) and, past it, the watcher's tick and the kill's wait.
    let bound = Duration::from_secs(10) + Duration::from_secs(4);

    host.open("echo", "test.echo", json!({}), json!({})).unwrap();
    host.open("wedged", "test.wedged", json!({}), json!({})).unwrap();
    host.open("peer", "test.wedged", json!({}), json!({})).unwrap();
    let (shared, own) = (pid("echo").unwrap(), pid("wedged").unwrap());
    assert_ne!(shared, own, "an isolated type has a process of its own");
    assert_eq!(pid("peer"), Some(own), "its instances share it");
    assert_eq!(host.spi("peer", "answer", json!([]), json!({}), Duration::from_secs(5)).unwrap().value, json!(own));

    let wedged = host.spi("wedged", "wedge", json!([]), json!({}), Duration::from_millis(200)).err().expect("it overran");
    assert_eq!(wedged.kind, ErrorKind::Timeout, "{wedged}");
    let next = |until: Instant| -> HostEvent {
        events.recv_timeout(until.saturating_duration_since(Instant::now())).unwrap_or_else(|_| panic!("no event in time"))
    };
    // Declared lost once overdue past its grace; the process has the bound to let it go.
    let lost = loop {
        match next(Instant::now() + Duration::from_secs(15)) {
            HostEvent::Failed { instances, reason } => break (instances, reason, Instant::now()),
            _ => {}
        }
    };
    assert_eq!(lost.0, ["wedged"]);
    assert!(lost.1.contains("did not answer within its deadline") && lost.1.contains("is ended"), "{}", lost.1);
    // An instance in another process carries on meanwhile.
    host.spi("echo", "frame", json!([2, 1]), json!({}), Duration::from_secs(5)).unwrap();
    // Its call never returns: its process is ended within the bound, and the peer it also served
    // is displaced; the device's log says what released it.
    let (mut displaced, mut released) = (None, false);
    while displaced.is_none() || !released {
        match next(lost.2 + bound) {
            HostEvent::Displaced { instances, reason } => displaced = Some((instances, reason)),
            HostEvent::DeviceLog { instance, line } if instance == "wedged" => {
                assert!(line.contains(&format!("pid {own}")) && line.contains("ended to release it"), "{line}");
                released = true;
            }
            HostEvent::Failed { instances, reason } => panic!("{instances:?} failed: {reason}"),
            _ => {}
        }
    }
    let (instances, reason) = displaced.unwrap();
    assert_eq!(instances, ["peer"]);
    assert!(reason.contains("ended to release wedged"), "{reason}");
    assert!(lost.2.elapsed() < bound, "ended within the bound: {:?}", lost.2.elapsed());
    assert_eq!((pid("wedged"), pid("peer"), pid("echo")), (None, None, Some(shared)));
    host.spi("echo", "frame", json!([2, 1]), json!({}), Duration::from_secs(5)).unwrap();

    // Its close is answered at once, and it opens again at once, in a new process.
    let asked = Instant::now();
    host.close("wedged").unwrap();
    host.open("wedged", "test.wedged", json!({}), json!({})).unwrap();
    host.open("peer", "test.wedged", json!({}), json!({})).unwrap();
    assert!(asked.elapsed() < Duration::from_secs(10), "{:?}", asked.elapsed());
    let again = pid("wedged").unwrap();
    assert_ne!(again, own);
    assert_eq!(host.spi("wedged", "answer", json!([]), json!({}), Duration::from_secs(5)).unwrap().value, json!(again));

    // Lost again: an open of its name, at once, waits for its release (here, for its process to be
    // ended at the bound) and is never refused.
    let wedged = host.spi("wedged", "wedge", json!([]), json!({}), Duration::from_millis(200)).err().expect("it overran");
    assert_eq!(wedged.kind, ErrorKind::Timeout, "{wedged}");
    let lost = loop {
        match next(Instant::now() + Duration::from_secs(15)) {
            HostEvent::Failed { instances, .. } => break (instances, Instant::now()),
            _ => {}
        }
    };
    assert_eq!(lost.0, ["wedged"]);
    host.open("wedged", "test.wedged", json!({}), json!({})).unwrap();
    assert!(lost.1.elapsed() < bound, "opened once its process was ended: {:?}", lost.1.elapsed());
    let third = pid("wedged").unwrap();
    assert!(third != again && third != own);
    assert_eq!(host.spi("wedged", "answer", json!([]), json!({}), Duration::from_secs(5)).unwrap().value, json!(third));
    assert_eq!(pid("peer"), None, "the peer was displaced with that process");
    assert_eq!(pid("echo"), Some(shared));
    host.shutdown();
}
