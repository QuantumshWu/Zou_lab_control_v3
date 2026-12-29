//! What `zlc-mcp` says to the AI client that started it: the Model Context
//! Protocol on stdin and stdout, a JSON message a line.
//!
//! It keeps nothing from one call to the next. The tools are the catalogue's,
//! the same whichever program runs, or none; a call is for the program it names
//! (door.rs). All that a client's model needs to know stands in the replies, as
//! text: the one thing every client passes on.
//!
//! In the protocol's revision 2026-07-28 each request says itself which client
//! makes it; the earlier ones begin with `initialize`. Both are answered in one
//! shape: a client leaves what its revision does not know in a result unread.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use zlc_core::checkout;

use crate::catalog::{self, Answered, COMMANDS, CommandSpec, EXPERIMENT, GuideTopic};
use crate::compose::{self, Answer, Wanted};
use crate::door::{self, Found, Lost};
use crate::guide;

const REVISION: &str = "2026-07-28";
/// The revisions that begin with `initialize`, the newest last.
const EARLIER: [&str; 4] = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];

/// How long a client may keep what is the same for as long as this process runs; an update brings another.
const KEPT_MILLISECONDS: u64 = 3_600_000;

/// How long a program may take to say what it is, which it does without waiting for anything.
const INTRODUCTION: Duration = Duration::from_secs(3);

/// A JSON-RPC error.
fn error(code: i64, message: impl Into<String>) -> Value { json!({"code": code, "message": message.into()}) }

/// The client of this process, and the runtime folder of the programs that it can reach.
struct Entry { folder: PathBuf, client: Mutex<String> }

impl Entry {
    fn new(folder: &Path) -> Self { Self { folder: folder.to_owned(), client: Mutex::new("mcp-client".into()) } }

    /// The result of a request, or its error; `wanted`: whether the client still waits for it.
    fn answer(&self, method: &str, params: &Value, wanted: Wanted) -> Result<Value, Value> {
        let said = |field: &str| &params["_meta"][format!("io.modelcontextprotocol/{field}")];
        if let Some(revision) = said("protocolVersion").as_str().filter(|revision| *revision != REVISION) {
            let mut refused = error(-32022, format!("Unsupported protocol version {revision}"));
            refused["data"] = json!({"supported": [REVISION], "requested": revision});
            return Err(refused);
        }
        // This revision has no session: each request of it says these two for itself.
        let required = ["protocolVersion", "clientCapabilities"];
        if method == "server/discover" || required.iter().any(|field| !said(field).is_null()) {
            if let Some(field) = required.iter().find(|field| said(field).is_null()) { return Err(error(-32602, format!("_meta lacks io.modelcontextprotocol/{field}"))); }
        }
        let server = json!({"name": "zlc-mcp", "version": env!("CARGO_PKG_VERSION")});
        match method {
            "initialize" => {
                if let Some(name) = params["clientInfo"]["name"].as_str() { *self.client.lock().unwrap() = name.to_owned(); }
                let revision = EARLIER.iter().find(|known| params["protocolVersion"].as_str() == Some(**known)).unwrap_or(&EARLIER[EARLIER.len() - 1]);
                Ok(json!({"protocolVersion": revision, "capabilities": {"tools": {}}, "serverInfo": server, "instructions": catalog::instructions()}))
            }
            "server/discover" => Ok(json!({"resultType": "complete", "supportedVersions": [REVISION], "capabilities": {"tools": {}}, "instructions": catalog::instructions(),
                "ttlMs": KEPT_MILLISECONDS, "cacheScope": "public", "_meta": {"io.modelcontextprotocol/serverInfo": server}})),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"resultType": "complete", "tools": COMMANDS.iter().map(CommandSpec::tool).collect::<Vec<_>>(), "ttlMs": KEPT_MILLISECONDS, "cacheScope": "public"})),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let spec = catalog::find(name).ok_or_else(|| error(-32602, format!("Unknown tool {name:?} (guide {{topic: \"tools\"}} names them all)")))?;
                let arguments = match &params["arguments"] {
                    Value::Null => Map::new(),
                    Value::Object(arguments) => arguments.clone(),
                    _ => return Err(error(-32602, format!("The arguments of {name} are an object"))),
                };
                let client = said("clientInfo")["name"].as_str().map_or_else(|| self.client.lock().unwrap().clone(), str::to_owned);
                Ok(result(self.call(spec, &client, arguments, wanted)))
            }
            _ => Err(error(-32601, format!("Method not found: {method}"))),
        }
    }

    fn call(&self, spec: &CommandSpec, client: &str, mut arguments: Map<String, Value>, wanted: Wanted) -> Result<Answer, String> {
        if spec.answered == Answered::Entry {
            return Ok(match spec.name {
                "guide" => guide::guide(spec.read::<GuideTopic>(Value::Object(arguments))?.topic.as_deref().unwrap_or("overview"))?,
                _ => {
                    spec.read::<catalog::Empty>(Value::Object(arguments))?;
                    let running = self.experiments();
                    if running.is_empty() { json!({"experiments": running, "note": self.none()}) } else { json!({"experiments": running}) }
                }
            }.into());
        }
        let number = arguments.get(EXPERIMENT).cloned().unwrap_or_default();
        let door = self.named(&number)?;
        for_one_program(spec.name, &mut arguments, &number)?;
        let ask = |tool: &str, arguments: Value| asked(&door, client, tool, arguments);
        match spec.name {
            "wait_for" => compose::wait_for(spec.read(Value::Object(arguments))?, &ask, wanted),
            "batch" => compose::batch(spec.read(Value::Object(arguments))?, &ask, wanted),
            name => ask(name, Value::Object(arguments)),
        }
    }

    /// The program a call names. One that names none is refused, however few run: the one running now need not be
    /// the one the caller has in mind (that has ended, and another workspace's runs).
    fn named(&self, number: &Value) -> Result<Found, String> {
        if let Some(door) = door::found(&self.folder).into_iter().find(|door| compose::same(number, &json!(door.number))) { return Ok(door); }
        let why = if number.is_null() { "Say which experiment this is for: `experiment`, its number".to_owned() } else { format!("No experiment {number} is running") };
        let running: Vec<String> = self.experiments().iter().map(|row| format!("{} ({}, {})", row[EXPERIMENT], row["kind"].as_str().unwrap_or_default(), row["workspace"].as_str().unwrap_or("not answering"))).collect();
        Err(format!("{why}. Nothing was done. {}", if running.is_empty() { self.none() } else { format!("Running now: {}.", running.join(", ")) }))
    }

    /// What a client is told while there is no program it can reach: one that does run is another installation's.
    fn none(&self) -> String { format!("No ZLC runs whose runtime folder is {}, and this zlc-mcp reaches no other. Its operator starts it.", self.folder.display()) }

    /// What each program running says of itself; one that says nothing in time is named all the same.
    fn experiments(&self) -> Vec<Value> {
        let found = door::found(&self.folder);
        let mut rows: Vec<Value> = found.iter().map(|door| json!({EXPERIMENT: door.number, "kind": door.kind.word(), "answers": false})).collect();
        let (told, said) = mpsc::channel();
        for (index, door) in found.into_iter().enumerate() {
            let told = told.clone();
            std::thread::spawn(move || told.send((index, door.ask(&json!({"edition": guide::edition()})))));
        }
        drop(told);
        let until = Instant::now() + INTRODUCTION;
        while let Ok((index, answer)) = said.recv_timeout(until.saturating_duration_since(Instant::now())) {
            match answer {
                Ok(mut facts) => rows[index] = facts["reply"].take(),
                Err(Lost::Denied) => rows[index]["clients_may"] = json!("nothing: it is another Windows user's"),
                Err(Lost::Gone | Lost::Unanswered) => rows[index] = Value::Null,
            }
        }
        rows.retain(|row| !row.is_null());
        rows
    }
}

/// Take the program's number out of a call's arguments, and out of what a wait_for or a batch asks in turn: that is asked
/// of the same program, which it may name again, but no other.
fn for_one_program(tool: &str, arguments: &mut Map<String, Value>, number: &Value) -> Result<(), String> {
    if let Some(own) = arguments.remove(EXPERIMENT).filter(|own| !compose::same(own, number)) {
        return Err(format!("This call is for experiment {number}, and its {tool} names {own}. Nothing was done: ask each in a call of its own."));
    }
    let steps: Vec<&mut Map<String, Value>> = match tool {
        "wait_for" => vec![arguments],
        "batch" => arguments.get_mut("calls").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut).collect(),
        _ => Vec::new(),
    };
    for step in steps {
        let tool = step.get("tool").and_then(Value::as_str).unwrap_or_default().to_owned();
        if let Some(arguments) = step.get_mut("arguments").and_then(Value::as_object_mut) { for_one_program(&tool, arguments, number)?; }
    }
    Ok(())
}

/// What the program behind `door` answers one call.
fn asked(door: &Found, client: &str, tool: &str, arguments: Value) -> Result<Answer, String> {
    let mut said = door.ask(&json!({"client": client, "edition": guide::edition(), "tool": tool, "arguments": arguments})).map_err(|lost| match lost {
        Lost::Gone => format!("Experiment {} has ended; {tool} was not asked of it.", door.number),
        Lost::Denied => format!("Experiment {} is another Windows user's; {tool} was not asked of it.", door.number),
        Lost::Unanswered => format!("Experiment {} ended before it answered {tool}. Whether that was done is not known: read the state before doing it again.", door.number),
    })?;
    if let Some(refused) = said["refused"].as_str() { return Err(refused.to_owned()); }
    Ok(Answer { reply: said["reply"].take(), pictures: said.get_mut("picture").map(Value::take).into_iter().collect() })
}

/// The result of a call: its reply as text and its pictures, or why it was refused.
fn result(answer: Result<Answer, String>) -> Value {
    let refused = answer.is_err();
    let (text, pictures) = match answer { Ok(answer) => (answer.reply.to_string(), answer.pictures), Err(why) => (why, Vec::new()) };
    let mut content = vec![json!({"type": "text", "text": text})];
    content.extend(pictures.into_iter().map(|mut picture| { picture["type"] = json!("image"); picture }));
    json!({"resultType": "complete", "content": content, "isError": refused})
}

/// Answer the client on stdin and stdout until stdin ends.
pub fn serve_stdio() -> std::io::Result<()> { serve(&checkout::local_root(), std::io::stdin().lock(), std::io::stdout()) }

/// The requests that still wait for an answer, and where it goes.
struct Client<W> { entry: Entry, waiting: Mutex<Vec<Value>>, out: Mutex<W> }

impl<W: Write> Client<W> {
    fn say(&self, id: Value, answer: Result<Value, Value>) {
        let (key, value) = match answer { Ok(result) => ("result", result), Err(error) => ("error", error) };
        let mut out = self.out.lock().unwrap();
        // A client that has gone reads no more, and ends stdin.
        let _ = writeln!(out, "{}", json!({"jsonrpc": "2.0", "id": id, key: value})).and_then(|()| out.flush());
    }
}

impl<W: Write + Send + 'static> Client<W> {
    /// One message. Each request is answered on a thread of its own, so that a long wait holds up no other.
    fn take(self: Arc<Self>, mut message: Value) {
        match (message.get("id").cloned(), message["method"].as_str().map(str::to_owned)) {
            (Some(id), Some(method)) => {
                self.waiting.lock().unwrap().push(id.clone());
                let params = message.get_mut("params").map(Value::take).unwrap_or_default();
                std::thread::spawn(move || {
                    let answer = self.entry.answer(&method, &params, &|| self.waiting.lock().unwrap().contains(&id));
                    let wanted = { let mut waiting = self.waiting.lock().unwrap(); waiting.iter().position(|one| *one == id).map(|at| waiting.swap_remove(at)) };
                    if let Some(id) = wanted { self.say(id, answer); }
                });
            }
            (None, Some(note)) => if note == "notifications/cancelled" { self.waiting.lock().unwrap().retain(|id| *id != message["params"]["requestId"]); },
            (id, None) => self.say(id.unwrap_or_default(), Err(error(-32600, "Not a request"))),
        }
    }
}

fn serve(folder: &Path, messages: impl BufRead, out: impl Write + Send + 'static) -> std::io::Result<()> {
    let client = Arc::new(Client { entry: Entry::new(folder), waiting: Mutex::new(Vec::new()), out: Mutex::new(out) });
    for line in messages.split(b'\n') {
        let line = line?;
        if line.iter().all(u8::is_ascii_whitespace) { continue; }
        let messages = match serde_json::from_slice(&line) {
            // Several at once, as 2025-03-26 has it.
            Ok(Value::Array(several)) if !several.is_empty() => several,
            Ok(one) => vec![one],
            Err(why) => { client.say(Value::Null, Err(error(-32700, why.to_string()))); continue; }
        };
        for message in messages { client.clone().take(message); }
    }
    Ok(())
}

/// The longest a call may take, in seconds, for a client that has a limit: the longest wait, and some.
const CALL_SECONDS: u64 = catalog::WAIT_SECONDS as u64 + 60;

/// How `client` is told of this program.
pub fn client_config(client: &str) -> Result<String, String> {
    let command = std::env::current_exe().map_err(|error| error.to_string())?;
    registration(client, &command, named_folder()?.as_deref())
}

/// The zlc-mcp at `command` as the entry of a list of `mcpServers`, for the programs that this one is of.
pub fn server(command: &Path) -> Result<Value, String> { Ok(entry(command, named_folder()?.as_deref())) }

fn named_folder() -> Result<Option<PathBuf>, String> { checkout::local_named().map(std::path::absolute).transpose().map_err(|error| error.to_string()) }

/// `folder`: the runtime folder of the programs it is for, where that is not its checkout's: a client starts it with no
/// more than it has been told.
fn entry(command: &Path, folder: Option<&Path>) -> Value {
    let mut server = json!({"type": "stdio", "command": command.display().to_string(), "args": []});
    if let Some(folder) = folder { server["env"] = json!({"ZLC_V3_LOCAL": folder.display().to_string()}); }
    server
}

fn registration(client: &str, command: &Path, folder: Option<&Path>) -> Result<String, String> {
    match client {
        "claude" => Ok(serde_json::to_string_pretty(&json!({"mcpServers": {"zlc": entry(command, folder)}})).unwrap()),
        "codex" => Ok(format!("[mcp_servers.zlc]\ncommand = {}\nargs = []\ntool_timeout_sec = {CALL_SECONDS}\n{}", Value::from(command.display().to_string()),
            folder.map(|folder| format!("env = {{ ZLC_V3_LOCAL = {} }}\n", Value::from(folder.display().to_string()))).unwrap_or_default())),
        _ => Err("client is claude or codex".into()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read};

    use zlc_core::control::Origin;

    use super::*;
    use crate::door::{Host, Kind, ToolOutput, open, tests::{Folder, ending, may}};

    /// A program that names its workspace in every reply, and whose run takes its time.
    struct Bench(&'static str);
    impl Host for Bench {
        fn call(&self, origin: Origin, name: &str, params: Value) -> Result<ToolOutput, String> {
            if name == "wait" { std::thread::sleep(Duration::from_millis(400)); }
            Ok(ToolOutput { json: json!({"bench": self.0, "tool": name, "params": params, "origin": origin.to_string()}), png: (name == "get_panel_image").then(|| b"\x89PNG".to_vec()) })
        }
        fn identity(&self) -> Map<String, Value> { Map::from_iter([("workspace".to_owned(), json!(self.0))]) }
    }

    fn call(entry: &Entry, tool: &str, arguments: Value) -> Value {
        entry.answer("tools/call", &json!({"name": tool, "arguments": arguments}), &|| true).unwrap()
    }
    fn reply(answer: &Value) -> Value { assert_eq!(answer["isError"], false, "{answer}"); serde_json::from_str(answer["content"][0]["text"].as_str().unwrap()).unwrap() }
    fn refusal(answer: &Value) -> &str { assert_eq!(answer["isError"], true, "{answer}"); answer["content"][0]["text"].as_str().unwrap() }

    #[test]
    fn a_call_is_for_the_program_it_names() {
        let folder = Folder::of("named");
        let entry = Entry::new(&folder);
        let none = format!("No ZLC runs whose runtime folder is {}, and this zlc-mcp reaches no other. Its operator starts it.", folder.display());
        assert_eq!(reply(&call(&entry, "list_experiments", json!({}))), json!({"experiments": [], "note": none}));
        assert!(reply(&call(&entry, "guide", json!({})))["content"].as_str().unwrap().contains("node_id"), "the guide needs no program");
        assert_eq!(refusal(&call(&entry, "get_state", json!({}))), format!("Say which experiment this is for: `experiment`, its number. Nothing was done. {none}"));
        // With one running too: it need not be the one the caller has in mind.
        open(&folder, Kind::Experiment, 7, Arc::new(Bench("C:/lab")), may(true)).unwrap();
        assert!(refusal(&call(&entry, "stop_all", json!({}))).ends_with("Nothing was done. Running now: 7 (experiment, C:/lab)."));
        assert_eq!(reply(&call(&entry, "get_state", json!({"experiment": 7, "node": "scan"}))), json!({"bench": "C:/lab", "tool": "get_state", "params": {"node": "scan"}, "origin": "remote client 'mcp-client'"}));
        open(&folder, Kind::FigureViewer, 5, Arc::new(Bench("C:/figures")), may(true)).unwrap();
        open(&folder, Kind::Experiment, 9, Arc::new(Bench("C:/other")), may(false)).unwrap();
        assert_eq!(reply(&call(&entry, "get_state", json!({"experiment": 5})))["bench"], "C:/figures");
        assert_eq!(refusal(&call(&entry, "stop_all", json!({"experiment": 8}))), "No experiment 8 is running. Nothing was done. Running now: 5 (figure-viewer, C:/figures), 7 (experiment, C:/lab), 9 (experiment, C:/other).");
        assert!(refusal(&call(&entry, "stop_all", json!({"experiment": 9}))).contains("may only look"));
        let steps = reply(&call(&entry, "batch", json!({"experiment": 9, "calls": [{"tool": "get_state"}, {"tool": "wait_for", "arguments": {"tool": "get_state", "path": ["bench"], "equals": "C:/other"}}, {"tool": "stop_all"}]})));
        assert_eq!((steps["stopped_at"].clone(), steps["results"][1]["result"]["timed_out"].clone()), (json!(2), json!(false)), "{steps}");
        // What it asks in turn may name the program again, but no other.
        let twice = |other: i64| call(&entry, "batch", json!({"experiment": 7, "calls": [{"tool": "get_state", "arguments": {"experiment": 7.0, "node": "scan"}},
            {"tool": "wait_for", "arguments": {"experiment": 7, "tool": "get_state", "arguments": {"experiment": other}, "path": ["bench"], "equals": "C:/lab"}}]}));
        let steps = reply(&twice(7));
        assert_eq!((steps["completed"].clone(), steps["results"][0]["result"]["params"].clone()), (json!(true), json!({"node": "scan"})), "{steps}");
        assert_eq!(refusal(&twice(9)), "This call is for experiment 7, and its get_state names 9. Nothing was done: ask each in a call of its own.");
        let answer = reply(&call(&entry, "list_experiments", json!({})));
        assert!(answer.get("note").is_none());
        let listed = answer["experiments"].clone();
        assert_eq!(listed.as_array().unwrap().iter().map(|row| (row["experiment"].as_u64().unwrap(), row["clients_may"].as_str().unwrap())).collect::<Vec<_>>(), [(5, "operate"), (7, "operate"), (9, "look")]);
        assert_eq!(listed.as_array().unwrap().iter().map(|row| row["note"].as_str().is_some_and(|note| note.contains("May operate"))).collect::<Vec<_>>(), [false, false, true]);
        assert!(listed[0].get("note").is_none() && listed[1].get("note").is_none(), "of one release with them, and they may operate");
        // One that ends over a call: what became of it is not known.
        ending(&folder, 11);
        assert!(refusal(&call(&entry, "get_fit", json!({"experiment": 11, "panel": "p"}))).contains("Whether that was done is not known"));
        for (tool, arguments) in [("guide", json!({"subject": "scan"})), ("list_experiments", json!({"all": true})), ("wait_for", json!({"experiment": 7})), ("start_node", json!({"experiment": 7}))] {
            assert!(refusal(&call(&entry, tool, arguments)).starts_with(&format!("invalid arguments for {tool}: ")), "{tool}");
        }
    }

    #[test]
    fn each_revision_of_the_protocol_is_answered() {
        let folder = Folder::of("revisions");
        open(&folder, Kind::Experiment, 3, Arc::new(Bench("C:/lab")), may(true)).unwrap();
        let entry = Entry::new(&folder);
        let ask = |method: &str, params: Value| entry.answer(method, &params, &|| true);
        // Before 2026-07-28: `initialize`, whose client is every later call's.
        for (asked, spoken) in [("2024-11-05", "2024-11-05"), ("2025-06-18", "2025-06-18"), ("2031-01-01", "2025-11-25")] {
            let begun = ask("initialize", json!({"protocolVersion": asked, "clientInfo": {"name": "assistant"}, "capabilities": {}})).unwrap();
            assert_eq!((begun["protocolVersion"].clone(), begun["capabilities"].clone(), begun["serverInfo"]["name"].clone()), (json!(spoken), json!({"tools": {}}), json!("zlc-mcp")));
            assert!(begun["instructions"].as_str().unwrap().contains("list_experiments"));
        }
        assert_eq!(ask("ping", Value::Null).unwrap(), json!({}));
        assert_eq!(reply(&ask("tools/call", json!({"name": "get_state", "arguments": {"experiment": 3}})).unwrap())["origin"], "remote client 'assistant'");
        // Since: each request says who asks, in which revision.
        let meta = |revision: &str| json!({"io.modelcontextprotocol/protocolVersion": revision, "io.modelcontextprotocol/clientCapabilities": {}, "io.modelcontextprotocol/clientInfo": {"name": "codex"}});
        let found = ask("server/discover", json!({"_meta": meta(REVISION)})).unwrap();
        assert_eq!((found["resultType"].clone(), found["supportedVersions"].clone(), found["_meta"]["io.modelcontextprotocol/serverInfo"]["name"].clone()), (json!("complete"), json!([REVISION]), json!("zlc-mcp")));
        let image = ask("tools/call", json!({"_meta": meta(REVISION), "name": "get_panel_image", "arguments": {"experiment": 3, "panel": "p"}})).unwrap();
        assert_eq!(reply(&image)["origin"], "remote client 'codex'");
        assert_eq!((image["content"][1].clone(), image["resultType"].clone()), (json!({"type": "image", "mimeType": "image/png", "data": "iVBORw=="}), json!("complete")));
        assert!(image.get("structuredContent").is_none(), "with it, a client drops the picture");
        let refused = ask("tools/list", json!({"_meta": meta("2027-01-01")})).unwrap_err();
        assert_eq!((refused["code"].clone(), refused["data"].clone()), (json!(-32022), json!({"supported": [REVISION], "requested": "2027-01-01"})));
        for (method, params, code) in [("resources/list", json!({}), -32601), ("tools/call", json!({"name": "stop_everything"}), -32602), ("tools/call", json!({"name": "get_state", "arguments": [1]}), -32602),
            ("server/discover", json!({}), -32602), ("tools/list", json!({"_meta": {"io.modelcontextprotocol/protocolVersion": REVISION}}), -32602)] {
            assert_eq!(ask(method, params).unwrap_err()["code"], code, "{method}");
        }
        // The tools are all there, whatever runs; each but those answered here names its program.
        let listed = ask("tools/list", json!({})).unwrap()["tools"].as_array().unwrap().clone();
        let names = |tool: &Value| tool["inputSchema"]["properties"]["experiment"]["type"] == "integer" && tool["inputSchema"]["required"].as_array().is_some_and(|required| required.contains(&json!("experiment")));
        let here: Vec<&str> = listed.iter().filter(|tool| !names(tool)).map(|tool| tool["name"].as_str().unwrap()).collect();
        assert_eq!((listed.len(), here), (COMMANDS.len(), vec!["guide", "list_experiments"]));
        assert!(listed.iter().all(|tool| tool["annotations"]["readOnlyHint"] == catalog::find(tool["name"].as_str().unwrap()).unwrap().read_only));
    }

    /// Bytes from the one side of a channel to the other.
    struct Lines(mpsc::Receiver<Vec<u8>>);
    impl Read for Lines {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let Ok(line) = self.0.recv() else { return Ok(0) };
            buffer[..line.len()].copy_from_slice(&line);
            Ok(line.len())
        }
    }
    struct Said(mpsc::Sender<Vec<u8>>);
    impl Write for Said {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> { let _ = self.0.send(bytes.to_vec()); Ok(bytes.len()) }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }

    #[test]
    fn requests_are_answered_as_they_are_done_and_one_taken_back_is_not() {
        let folder = Folder::of("stdio");
        open(&folder, Kind::Experiment, 3, Arc::new(Bench("C:/lab")), may(true)).unwrap();
        let ((ask, asked), (tell, told)) = (mpsc::channel(), mpsc::channel());
        let server = std::thread::spawn(move || serve(&folder, BufReader::new(Lines(asked)), Said(tell)));
        let send = |line: &str| ask.send(format!("{line}\r\n").into_bytes()).unwrap();
        let mut said = Vec::new();
        let mut next = || loop {
            if let Some(end) = said.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = said.drain(..=end).collect();
                return serde_json::from_slice::<Value>(&line).unwrap();
            }
            said.extend(told.recv_timeout(Duration::from_secs(10)).unwrap());
        };
        send(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        send("");
        send(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"wait","arguments":{"experiment":3,"node":"scan"}}}"#);
        send(r#"{"jsonrpc":"2.0","id":"two","method":"tools/call","params":{"name":"wait","arguments":{"experiment":3,"node":"scan"}}}"#);
        send(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"two","reason":"enough"}}"#);
        send(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"stop_all","arguments":{"experiment":3}}}"#);
        // The stop is answered while the waits go on; the one taken back never is.
        assert_eq!([next()["id"].clone(), next()["id"].clone()], [json!(3), json!(1)]);
        for (line, id, code) in [("{", Value::Null, -32700), ("[]", Value::Null, -32600), (r#"{"jsonrpc":"2.0","id":4}"#, json!(4), -32600), (r#"{"id":5,"method":"nothing"}"#, json!(5), -32601)] {
            send(line);
            let answer = next();
            assert_eq!((answer["id"].clone(), answer["error"]["code"].clone()), (id, json!(code)), "{line}");
        }
        send(r#"[{"jsonrpc":"2.0","id":6,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"},{"jsonrpc":"2.0","id":7,"method":"ping"}]"#);
        let mut both = [next()["id"].as_i64(), next()["id"].as_i64()];
        both.sort();
        assert_eq!(both, [Some(6), Some(7)], "several at once");
        drop(ask);
        server.join().unwrap().unwrap();
    }

    /// A client is told where this program is, and of the runtime folder that was named to it, which it would not know.
    #[test]
    fn a_client_is_told_all_that_this_program_is_started_with() {
        let (command, folder) = (Path::new(r"C:\zlc\bin\ai\zlc-mcp.exe"), Path::new(r"C:\bench two\local"));
        let claude = |folder| serde_json::from_str::<Value>(&registration("claude", command, folder).unwrap()).unwrap()["mcpServers"]["zlc"].clone();
        let server = json!({"type": "stdio", "command": r"C:\zlc\bin\ai\zlc-mcp.exe", "args": []});
        assert_eq!(claude(None), server);
        assert_eq!((claude(Some(folder))["env"].clone(), claude(Some(folder))["command"].clone()), (json!({"ZLC_V3_LOCAL": r"C:\bench two\local"}), server["command"].clone()));
        let codex = "[mcp_servers.zlc]\ncommand = \"C:\\\\zlc\\\\bin\\\\ai\\\\zlc-mcp.exe\"\nargs = []\ntool_timeout_sec = 1860\n";
        assert_eq!(registration("codex", command, None).unwrap(), codex);
        assert_eq!(registration("codex", command, Some(folder)).unwrap(), format!("{codex}env = {{ ZLC_V3_LOCAL = \"C:\\\\bench two\\\\local\" }}\n"));
        assert!(registration("other", command, None).is_err());
    }
}
