//! The door of a running program: how an AI client's calls reach it, from this
//! computer and this Windows user only.
//!
//! Each program has one named pipe, `\\.\pipe\zou-lab-control.<folder>.<kind>.<number>`
//! (its process number). The name alone says that it runs and what it is, and
//! goes with the process: nothing is written down that could be out of date.
//! `<folder>` stands for the runtime folder it writes in (`checkout::local_root`),
//! by which it is looked for: a caller comes to the programs of its own
//! installation, never to another checkout's, nor to one that a test has started
//! with a folder of its own, nor that test to the one on the bench.
//!
//! One connection is one call. The caller sends a line of JSON, `{client, tool,
//! arguments}`, and is sent a line back: `{reply, picture?}` or `{refused}`. A
//! call that names no tool is answered by the door itself, with its facts, and
//! waits for nothing. No connection outlives its call, so there is no session to
//! lose; a connection that ends without its line says that the program ended
//! before it answered.
//!
//! `zlc-mcp` (mcp.rs) is the caller: it speaks the AI clients' protocol, and
//! this is all it needs of the program.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use zlc_core::control::Origin;

use crate::catalog::{self, Answered};
use crate::guide;

/// What a call returns: its reply, optionally a picture (PNG, or JPEG by its bytes).
#[derive(Debug, Default)]
pub struct ToolOutput { pub json: Value, pub png: Option<Vec<u8>> }

/// The program behind its door.
pub trait Host: Send + Sync + 'static {
    /// Run one checked command for `origin`.
    fn call(&self, origin: Origin, name: &str, params: Value) -> Result<ToolOutput, String>;
    /// What it says of itself without waiting for anything: its workspace, that it is closing.
    fn identity(&self) -> Map<String, Value> { Map::new() }
}

/// What a program with a door is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Experiment, FigureViewer, PulseEditor }

impl Kind {
    pub fn word(self) -> &'static str { match self { Kind::Experiment => "experiment", Kind::FigureViewer => "figure-viewer", Kind::PulseEditor => "pulse-editor" } }
}

/// What the doors of the programs that write in `folder` are called, however that is spelt: it has to be there.
fn doors(folder: &Path) -> std::io::Result<String> {
    Ok(format!("zou-lab-control.{}", crate::digest(folder.canonicalize()?.as_os_str().as_encoded_bytes().iter().copied())))
}

/// A running program's door, as its pipe's name says it.
#[derive(Clone, Debug, PartialEq)]
pub struct Found { pub kind: Kind, pub number: u32, pipe: String }

/// Why a call has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    /// The program is not running (any more); nothing was asked of it.
    Gone,
    /// It is another Windows user's; nothing was asked of it.
    Denied,
    /// It ended after it was asked and before it answered.
    Unanswered,
}

impl Found {
    fn new(doors: &str, kind: Kind, number: u32) -> Self { Self { kind, number, pipe: format!("{doors}.{}.{number}", kind.word()) } }

    fn named(doors: &str, pipe: &str) -> Option<Self> {
        let (kind, number) = pipe.strip_prefix(doors)?.strip_prefix('.')?.rsplit_once('.')?;
        let kind = [Kind::Experiment, Kind::FigureViewer, Kind::PulseEditor].into_iter().find(|known| known.word() == kind)?;
        Some(Self::new(doors, kind, number.parse().ok()?))
    }

    /// What it answers one call.
    pub fn ask(&self, call: &Value) -> Result<Value, Lost> { pipe::ask(&self.pipe, call) }
}

/// The doors open on this computer of the programs that write in `folder`, in the order of their numbers.
pub fn found(folder: &Path) -> Vec<Found> {
    // One that is not there has nobody writing in it.
    let Ok(doors) = doors(folder) else { return Vec::new() };
    let mut found: Vec<Found> = pipe::names().iter().filter_map(|name| Found::named(&doors, name)).collect();
    found.sort_by_key(|door| door.number);
    found
}

/// Open the door of program `number`, which writes in `folder`, to `host`, for as long as the process runs; `operate`:
/// whether callers may change anything, as the program has it when they call.
pub fn open(folder: &Path, kind: Kind, number: u32, host: Arc<dyn Host>, operate: Arc<AtomicBool>) -> std::io::Result<()> {
    std::fs::create_dir_all(folder)?;
    let desk = Desk { kind, number, host, operate, in_flight: AtomicU64::new(0), answered: Mutex::new(None) };
    pipe::serve(&Found::new(&doors(folder)?, kind, number).pipe, move |line| desk.answer(line))
}

/// What is behind a door: whom it lets do what, and how its calls stand.
struct Desk { kind: Kind, number: u32, host: Arc<dyn Host>, operate: Arc<AtomicBool>, in_flight: AtomicU64, answered: Mutex<Option<Instant>> }

/// One call as it comes in. What a newer caller adds to it is not read.
#[derive(Deserialize)]
struct Call { #[serde(default)] client: String, edition: Option<String>, tool: Option<String>, #[serde(default)] arguments: Map<String, Value> }

/// What a caller that may only look is told: in the program's facts, and when it asks for more.
const LOOK_ONLY: &str = "AI clients may only look at this ZLC now. Its operator decides that: May operate, in its Devices window under AI clients \
    (--mcp-read-only starts ZLC with it off).";

/// What a caller with the tools of another release is told where that shows: in the program's facts, and where it is
/// refused what this program does not know. A client that was open over an update keeps the tools it began with.
const ANOTHER_RELEASE: &str = "This AI client's zlc-mcp is of another release than the program, so its tools and guide need not be the program's. \
    Restart the AI client, once.";

impl Desk {
    fn answer(&self, line: &str) -> Value {
        let call: Call = match serde_json::from_str(line) { Ok(call) => call, Err(error) => return json!({"refused": format!("Not a call: {error}")}) };
        let note = call.edition.filter(|edition| edition != guide::edition()).map(|_| ANOTHER_RELEASE);
        let Some(tool) = call.tool else { return json!({"reply": self.facts(note)}) };
        match self.run(call.client, &tool, Value::Object(call.arguments), note) {
            Ok(output) => {
                // A reply is an object, as the clients' protocol has it: what is not one (a list, a device command's
                // number, nothing) stands in it as `result`, here, so that whoever reads a reply finds it in one place.
                let mut said = json!({"reply": if output.json.is_object() { output.json } else { json!({"result": output.json}) }});
                if let Some(image) = output.png {
                    let mime = if image.starts_with(&[0xFF, 0xD8, 0xFF]) { "image/jpeg" } else { "image/png" };
                    said["picture"] = json!({"mimeType": mime, "data": base64(&image)});
                }
                said
            }
            Err(error) => json!({"refused": error}),
        }
    }

    fn run(&self, client: String, tool: &str, arguments: Value, note: Option<&str>) -> Result<ToolOutput, String> {
        let unknown = |why: String| match note { Some(note) => format!("{why}. {note}"), None => why };
        let spec = catalog::find(tool).filter(|spec| spec.answered == Answered::Program).ok_or_else(|| unknown(format!("unknown tool {tool:?}")))?;
        spec.validate(&arguments).map_err(|error| unknown(spec.refused(error)))?;
        if !spec.read_only && !self.operate.load(Ordering::Acquire) { return Err(format!("{tool} changes the instrument. {LOOK_ONLY}")); }
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        // A defect that ends the call is not the program's end, which its caller would take silence for.
        let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.host.call(Origin::Remote(client), tool, arguments)))
            .unwrap_or_else(|_| Err(format!("ZLC failed on this {tool}: a defect, which its log tells. The program runs on; read the state before you go on.")));
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
        *self.answered.lock().unwrap() = Some(Instant::now());
        answer
    }

    /// Whether the program answers its callers can be told from these: calls in flight, and how long ago it answered one.
    fn facts(&self, note: Option<&str>) -> Value {
        let operate = self.operate.load(Ordering::Acquire);
        let mut facts = Map::from_iter([("experiment".to_owned(), json!(self.number)), ("kind".to_owned(), json!(self.kind.word())),
            ("clients_may".to_owned(), json!(if operate { "operate" } else { "look" })), ("calls_in_flight".to_owned(), json!(self.in_flight.load(Ordering::Acquire))),
            ("seconds_since_answer".to_owned(), json!(self.answered.lock().unwrap().map(|at| at.elapsed().as_secs_f64())))]);
        let notes: Vec<&str> = (!operate).then_some(LOOK_ONLY).into_iter().chain(note).collect();
        if !notes.is_empty() { facts.insert("note".to_owned(), json!(notes.join(" "))); }
        facts.extend(self.host.identity());
        Value::Object(facts)
    }
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = (u32::from(chunk[0]) << 16) | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8) | u32::from(*chunk.get(2).unwrap_or(&0));
        for (index, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            text.push(if index <= chunk.len() { TABLE[(group >> shift) as usize & 63] as char } else { '=' });
        }
    }
    text
}

/// Windows' named pipes.
#[cfg(windows)]
mod pipe {
    use std::fs::{File, OpenOptions};
    use std::io::{BufRead, BufReader, BufWriter, Error, Result, Write};
    use std::os::windows::{fs::OpenOptionsExt, io::{AsRawHandle, FromRawHandle}};
    use std::sync::Arc;
    use std::time::Duration;

    use serde_json::Value;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_ACCESS_DENIED, ERROR_PIPE_BUSY, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::Security::Authorization::{ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1};
    use windows_sys::Win32::Security::{GetTokenInformation, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX, SECURITY_IDENTIFICATION};
    use windows_sys::Win32::System::Pipes::{ConnectNamedPipe, CreateNamedPipeW, NMPWAIT_WAIT_FOREVER, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS,
                                             PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT, WaitNamedPipeW};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    use super::Lost;

    const PIPES: &str = r"\\.\pipe\";

    /// The names of all pipes on this computer.
    pub fn names() -> Vec<String> {
        std::fs::read_dir(PIPES).into_iter().flatten().flatten().filter_map(|entry| entry.file_name().into_string().ok()).collect()
    }

    fn wide(text: &str) -> Vec<u16> { text.encode_utf16().chain(Some(0)).collect() }

    pub fn ask(name: &str, call: &Value) -> std::result::Result<Value, Lost> {
        let path = format!("{PIPES}{name}");
        let pipe = loop {
            // The program learns who calls, and cannot act as them.
            match OpenOptions::new().read(true).write(true).security_qos_flags(SECURITY_IDENTIFICATION).open(&path) {
                Ok(pipe) => break pipe,
                // Between one caller and the next: until its next instance stands.
                // SAFETY: the name is NUL-terminated and outlives the call.
                Err(error) if error.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) => { unsafe { WaitNamedPipeW(wide(&path).as_ptr(), NMPWAIT_WAIT_FOREVER) }; }
                Err(error) => return Err(if error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) { Lost::Denied } else { Lost::Gone }),
            }
        };
        said(&pipe, call).map_err(|_| Lost::Unanswered)?;
        let mut line = String::new();
        BufReader::new(&pipe).read_line(&mut line).map_err(|_| Lost::Unanswered)?;
        serde_json::from_str(&line).map_err(|_| Lost::Unanswered)
    }

    /// Say `value` on a line of its own.
    fn said(pipe: &File, value: &Value) -> Result<()> {
        let mut out = BufWriter::with_capacity(64 << 10, pipe);
        serde_json::to_writer(&mut out, value)?;
        out.write_all(b"\n")?;
        out.flush()
    }

    /// Answer each caller of the pipe `name`, one line for its line, each on a thread of its own.
    pub fn serve(name: &str, answer: impl Fn(&str) -> Value + Send + Sync + 'static) -> Result<()> {
        let (path, access, answer) = (wide(&format!("{PIPES}{name}")), Access::of_this_user()?, Arc::new(answer));
        let mut waiting = instance(&path, &access, true)?;
        std::thread::Builder::new().name("zlc-door".into()).spawn(move || loop {
            // Whichever way it returns this instance has had its caller: one that came before it was waited for, or
            // that has left already, too.
            // SAFETY: the handle is this instance's, open for as long as the file holds it.
            unsafe { ConnectNamedPipe(waiting.as_raw_handle(), std::ptr::null_mut()) };
            // The next one stands before this caller is answered, so that there is always one to come to.
            let next = loop { match instance(&path, &access, false) { Ok(next) => break next, Err(_) => std::thread::sleep(Duration::from_millis(100)) } };
            let (caller, answer) = (std::mem::replace(&mut waiting, next), answer.clone());
            let _ = std::thread::Builder::new().name("zlc-door-call".into()).spawn(move || {
                let mut line = String::new();
                // What was said stays for the caller to read after this end is closed.
                if BufReader::new(&caller).read_line(&mut line).is_ok_and(|read| read > 0) { let _ = said(&caller, &answer(&line)); }
            });
        })?;
        Ok(())
    }

    /// One more instance of a pipe, to wait for a caller at; the first one also finds that the name was free.
    fn instance(path: &[u16], access: &Access, first: bool) -> Result<File> {
        let attributes = SECURITY_ATTRIBUTES { nLength: size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: access.0, bInheritHandle: 0 };
        // SAFETY: the name is NUL-terminated, the attributes and the descriptor outlive the call; the handle is owned by the file returned.
        unsafe {
            let handle = CreateNamedPipeW(path.as_ptr(), PIPE_ACCESS_DUPLEX | if first { FILE_FLAG_FIRST_PIPE_INSTANCE } else { 0 },
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, PIPE_UNLIMITED_INSTANCES, 64 << 10, 64 << 10, 0, &attributes);
            if handle == INVALID_HANDLE_VALUE { Err(Error::last_os_error()) } else { Ok(File::from_raw_handle(handle)) }
        }
    }

    /// Who may open a pipe: this Windows user, the computer's administrators and the system -- whether or not the one
    /// or the other program runs as administrator, and no program with less than a user's ordinary rights.
    struct Access(PSECURITY_DESCRIPTOR);

    // SAFETY: a descriptor is plain memory of this process, only read once made.
    unsafe impl Send for Access {}

    impl Access {
        fn of_this_user() -> Result<Self> {
            let text = wide(&format!("D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;{})S:(ML;;NW;;;ME)", this_user()?));
            let mut descriptor = std::ptr::null_mut();
            // SAFETY: the text is NUL-terminated; the descriptor it makes is freed when this is dropped.
            let made = unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(text.as_ptr(), SDDL_REVISION_1, &mut descriptor, std::ptr::null_mut()) };
            if made == 0 { Err(Error::last_os_error()) } else { Ok(Self(descriptor)) }
        }
    }

    impl Drop for Access {
        // SAFETY: made by the call that says to free it so.
        fn drop(&mut self) { unsafe { LocalFree(self.0); } }
    }

    /// This process's user, as a security identifier's text.
    fn this_user() -> Result<String> {
        // SAFETY: each handle and buffer is checked before it is read and freed here; the user's record is read from a
        // buffer of the size asked for, aligned for it.
        unsafe {
            let mut token = std::ptr::null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 { return Err(Error::last_os_error()); }
            let mut size = 0;
            GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut size);
            let mut user = vec![0u64; (size as usize).div_ceil(8)];
            let read = GetTokenInformation(token, TokenUser, user.as_mut_ptr().cast(), size, &mut size);
            let failed = Error::last_os_error();
            CloseHandle(token);
            if read == 0 { return Err(failed); }
            let mut text = std::ptr::null_mut();
            if ConvertSidToStringSidW((*user.as_ptr().cast::<TOKEN_USER>()).User.Sid, &mut text) == 0 { return Err(Error::last_os_error()); }
            let said = String::from_utf16_lossy(std::slice::from_raw_parts(text, (0..).take_while(|at| *text.add(*at) != 0).count()));
            LocalFree(text.cast());
            Ok(said)
        }
    }
}

/// The instruments, and so their programs, are on Windows.
#[cfg(not(windows))]
mod pipe {
    use serde_json::Value;

    use super::Lost;

    pub fn names() -> Vec<String> { Vec::new() }
    pub fn ask(_: &str, _: &Value) -> Result<Value, Lost> { Err(Lost::Gone) }
    pub fn serve(_: &str, _: impl Fn(&str) -> Value + Send + Sync + 'static) -> std::io::Result<()> { Err(std::io::ErrorKind::Unsupported.into()) }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{Read, Write};
    use std::path::PathBuf;

    use super::*;

    /// The runtime folder of one test's programs alone.
    pub struct Folder(PathBuf);
    impl Folder {
        pub fn of(test: &str) -> Self {
            let folder = std::env::temp_dir().join(format!("zlc-door-{}-{test}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }
    impl std::ops::Deref for Folder { type Target = Path; fn deref(&self) -> &Path { &self.0 } }
    impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

    pub fn may(operate: bool) -> Arc<AtomicBool> { Arc::new(AtomicBool::new(operate)) }

    fn program(folder: &Path, number: u32) -> Found { Found::new(&doors(folder).unwrap(), Kind::Experiment, number) }

    /// A program that ends over every call.
    pub fn ending(folder: &Path, number: u32) { pipe::serve(&program(folder, number).pipe, |_| panic!("the program ends")).unwrap(); }

    /// A program that answers with what it was asked, a picture of the bytes asked for, or not at all.
    struct Echo(&'static str);
    impl Host for Echo {
        fn call(&self, origin: Origin, name: &str, params: Value) -> Result<ToolOutput, String> {
            match name {
                "get_panel_image" => Ok(ToolOutput { json: json!({"panel": params["panel"]}), png: Some(vec![7; 5 << 20]) }),
                "get_fit" => panic!("a defect"),
                "device_query" => Ok(ToolOutput { json: json!([0.1, 0.2]), png: None }),
                "stop_node" => Err("No logic node".into()),
                _ => Ok(ToolOutput { json: json!({"tool": name, "params": params, "origin": origin.to_string()}), png: None }),
            }
        }
        fn identity(&self) -> Map<String, Value> { Map::from_iter([("workspace".to_owned(), json!(self.0))]) }
    }

    fn call(tool: &str, arguments: Value) -> Value { json!({"client": "assistant", "tool": tool, "arguments": arguments}) }

    #[test]
    fn a_door_is_found_by_its_name_and_answers_each_call_by_itself() {
        let folder = Folder::of("one");
        assert!(found(&folder).is_empty());
        open(&folder, Kind::Experiment, 7001, Arc::new(Echo("C:/lab")), may(true)).unwrap();
        let operate = may(false);
        open(&folder, Kind::FigureViewer, 42, Arc::new(Echo("C:/lab")), operate.clone()).unwrap();
        assert!(open(&folder, Kind::Experiment, 7001, Arc::new(Echo("another")), may(true)).is_err(), "its name is taken");
        // They are found by the folder they write in, however it is spelt, and by no other: one that is there, or is not.
        let (other, spelt) = (Folder::of("other"), folder.display().to_string().to_uppercase());
        open(&other, Kind::Experiment, 7001, Arc::new(Echo("C:/other")), may(true)).unwrap();
        assert_eq!((found(&folder.join("gone")), found(&other).len()), (Vec::new(), 1));
        assert_eq!([found(Path::new(&spelt)), found(&other.join("..").join(folder.file_name().unwrap()))], [found(&folder), found(&folder)]);
        let [figure, lab] = <[Found; 2]>::try_from(found(&folder)).unwrap();
        assert_eq!([(figure.kind, figure.number), (lab.kind, lab.number)], [(Kind::FigureViewer, 42), (Kind::Experiment, 7001)]);
        // Its facts, and a call: checked, run for the client that made it, its answer an object.
        let facts = lab.ask(&json!({})).unwrap()["reply"].clone();
        assert_eq!(facts, json!({"experiment": 7001, "kind": "experiment", "clients_may": "operate", "calls_in_flight": 0, "seconds_since_answer": null, "workspace": "C:/lab"}));
        assert_eq!(lab.ask(&call("get_state", json!({"node": "é \"x\"\n"}))).unwrap(),
                   json!({"reply": {"tool": "get_state", "params": {"node": "é \"x\"\n"}, "origin": "remote client 'assistant'"}}));
        assert_eq!(lab.ask(&call("device_query", json!({"device": "counter"}))).unwrap(), json!({"reply": {"result": [0.1, 0.2]}}));
        assert!(lab.ask(&json!({})).unwrap()["reply"]["seconds_since_answer"].is_number());
        // What is refused says why.
        let refused = |door: &Found, asked: Value| door.ask(&asked).unwrap()["refused"].as_str().unwrap().to_owned();
        assert_eq!(refused(&lab, call("stop_node", json!({"node": "gone"}))), "No logic node");
        assert!(refused(&lab, call("stop_node", json!({"nodes": 1}))).starts_with("invalid arguments for stop_node: unknown field `nodes`"));
        for name in ["stop_everything", "batch", "guide"] { assert!(refused(&lab, call(name, json!({}))).contains("unknown tool"), "{name}"); }
        assert!(refused(&lab, json!([1])).starts_with("Not a call"));
        // A caller of another release is told where that shows; one of this release is not.
        let of = |edition: &str, mut asked: Value| { asked["edition"] = json!(edition); asked };
        assert_eq!(lab.ask(&of("another", json!({}))).unwrap()["reply"]["note"], ANOTHER_RELEASE);
        for (tool, arguments) in [("start_everything", json!({})), ("stop_node", json!({"nodes": 1}))] {
            assert!(refused(&lab, of("another", call(tool, arguments.clone()))).ends_with(ANOTHER_RELEASE));
            assert!(!refused(&lab, of(guide::edition(), call(tool, arguments))).contains("release"));
        }
        assert_eq!(refused(&lab, of("another", call("stop_node", json!({"node": "gone"})))), "No logic node");
        assert_eq!(lab.ask(&of(guide::edition(), json!({}))).unwrap()["reply"].get("note"), None);
        // Whom it lets do what is as it stands at the call, and one that may only look is told where that is changed.
        assert_eq!(refused(&figure, call("stop_all", json!({}))), format!("stop_all changes the instrument. {LOOK_ONLY}"));
        let facts = |asked: Value| { let facts = figure.ask(&asked).unwrap()["reply"].clone(); (facts["clients_may"].clone(), facts["note"].clone()) };
        assert_eq!(facts(json!({})), (json!("look"), json!(LOOK_ONLY)));
        assert_eq!(facts(of("another", json!({}))), (json!("look"), json!(format!("{LOOK_ONLY} {ANOTHER_RELEASE}"))));
        assert_eq!(figure.ask(&call("get_state", json!({}))).unwrap()["reply"]["tool"], "get_state");
        operate.store(true, Ordering::Release);
        assert_eq!(figure.ask(&call("stop_all", json!({}))).unwrap()["reply"]["tool"], "stop_all");
        assert_eq!(facts(json!({})), (json!("operate"), Value::Null));
        // A defect that ends a call is told as one, and the program answers on.
        assert!(refused(&lab, call("get_fit", json!({"panel": "p"}))).starts_with("ZLC failed on this get_fit"));
        assert_eq!(lab.ask(&json!({})).unwrap()["reply"]["calls_in_flight"], 0);
        // One that ends over a call was asked; one that had ended before was not.
        ending(&folder, 7003);
        assert_eq!(program(&folder, 7003).ask(&call("get_state", json!({}))), Err(Lost::Unanswered));
        assert_eq!(program(&folder, 7002).ask(&json!({})), Err(Lost::Gone));
    }

    #[test]
    fn calls_run_side_by_side_and_a_large_answer_comes_whole() {
        let folder = Folder::of("many");
        open(&folder, Kind::Experiment, 1, Arc::new(Echo("")), may(true)).unwrap();
        let door = found(&folder).pop().unwrap();
        // One asks for 5 MiB and comes to read them only when forty others have been answered.
        let mut slow = std::fs::OpenOptions::new().read(true).write(true).open(format!(r"\\.\pipe\{}", door.pipe)).unwrap();
        writeln!(slow, "{}", call("get_panel_image", json!({"panel": "p"}))).unwrap();
        std::thread::scope(|scope| for index in 0..40 {
            let door = &door;
            scope.spawn(move || assert_eq!(door.ask(&call("get_state", json!({"panel": index.to_string()}))).unwrap()["reply"]["params"]["panel"], index.to_string()));
        });
        let mut said = String::new();
        slow.read_to_string(&mut said).unwrap();
        let answer: Value = serde_json::from_str(&said).unwrap();
        assert_eq!((answer["reply"].clone(), answer["picture"]["mimeType"].clone()), (json!({"panel": "p"}), json!("image/png")));
        assert_eq!(answer["picture"]["data"].as_str().unwrap().len(), (5usize << 20).div_ceil(3) * 4);
    }

    #[test]
    fn base64_matches_the_standard_alphabet() {
        for (bytes, text) in [(&b""[..], ""), (b"f", "Zg=="), (b"fo", "Zm8="), (b"foo", "Zm9v"), (b"foobar", "Zm9vYmFy"), (&[0xFF, 0xFE][..], "//4=")] {
            assert_eq!(base64(bytes), text);
        }
    }
}
