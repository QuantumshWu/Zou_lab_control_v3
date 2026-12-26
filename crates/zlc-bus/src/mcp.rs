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
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::catalog::{self, Answered, COMMANDS, CommandSpec, GuideTopic};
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

/// The argument that names the program a call is for (its number); the program never sees it.
const EXPERIMENT: &str = "experiment";

/// A JSON-RPC error.
fn error(code: i64, message: impl Into<String>) -> Value { json!({"code": code, "message": message.into()}) }

/// The client of this process, and the programs behind `doors` that it can reach.
struct Entry { doors: String, client: Mutex<String> }

impl Entry {
    fn new(doors: &str) -> Self { Self { doors: doors.to_owned(), client: Mutex::new("mcp-client".into()) } }

    /// The result of a request, or its error; `wanted`: whether the client still waits for it.
    fn answer(&self, method: &str, params: &Value, wanted: Wanted) -> Result<Value, Value> {
        let said = |field: &str| &params["_meta"][format!("io.modelcontextprotocol/{field}")];
        if let Some(revision) = said("protocolVersion").as_str().filter(|revision| *revision != REVISION) {
            let mut refused = error(-32022, format!("Unsupported protocol version {revision}"));
            refused["data"] = json!({"supported": [REVISION], "requested": revision});
            return Err(refused);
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
            "tools/list" => Ok(json!({"resultType": "complete", "tools": COMMANDS.iter().map(tool).collect::<Vec<_>>(), "ttlMs": KEPT_MILLISECONDS, "cacheScope": "public"})),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let spec = catalog::find(name).ok_or_else(|| error(-32602, format!("Unknown tool {name:?}")))?;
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
                "guide" => guide::guide(told::<GuideTopic>(spec, arguments)?.topic.as_deref().unwrap_or("overview"))?,
                _ => { told::<catalog::Empty>(spec, arguments)?; json!({"experiments": self.experiments()}) }
            }.into());
        }
        let door = self.named(arguments.remove(EXPERIMENT))?;
        let ask = |tool: &str, arguments: Value| asked(&door, client, tool, arguments);
        match spec.name {
            "wait_for" => compose::wait_for(told(spec, arguments)?, &ask, wanted),
            "batch" => compose::batch(told(spec, arguments)?, &ask, wanted),
            name => ask(name, Value::Object(arguments)),
        }
    }

    /// The program a call names. One that names none is refused, however few run: the one running now need not be
    /// the one the caller has in mind (that has ended, and another workspace's runs).
    fn named(&self, number: Option<Value>) -> Result<Found, String> {
        let number = number.unwrap_or_default();
        if let Some(door) = door::found(&self.doors).into_iter().find(|door| number == door.number) { return Ok(door); }
        let why = if number.is_null() { "Say which experiment this is for: `experiment`, its number".to_owned() } else { format!("No experiment {number} is running") };
        let running: Vec<String> = self.experiments().iter().map(|row| format!("{} ({}, {})", row[EXPERIMENT], row["kind"].as_str().unwrap_or_default(), row["workspace"].as_str().unwrap_or("not answering"))).collect();
        Err(format!("{why}. Nothing was done. Running now: {}.", if running.is_empty() { "none (its operator starts ZLC)".to_owned() } else { running.join(", ") }))
    }

    /// What each program running says of itself; one that says nothing in time is named all the same.
    fn experiments(&self) -> Vec<Value> {
        let found = door::found(&self.doors);
        let mut rows: Vec<Value> = found.iter().map(|door| json!({EXPERIMENT: door.number, "kind": door.kind.word(), "answers": false})).collect();
        let (told, said) = mpsc::channel();
        for (index, door) in found.into_iter().enumerate() {
            let told = told.clone();
            std::thread::spawn(move || told.send((index, door.ask(&json!({})))));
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

/// A command as the client's model reads it.
fn tool(spec: &CommandSpec) -> Value {
    let mut schema = spec.input_schema();
    if spec.answered != Answered::Entry {
        schema["properties"][EXPERIMENT] = json!({"type": "integer"});
        if schema["required"].is_null() { schema["required"] = json!([]); }
        schema["required"].as_array_mut().expect("a list").push(json!(EXPERIMENT));
    }
    json!({"name": spec.name, "description": spec.summary, "inputSchema": schema, "annotations": {"readOnlyHint": spec.read_only}})
}

/// The arguments of a command answered here.
fn told<T: DeserializeOwned>(spec: &CommandSpec, arguments: Map<String, Value>) -> Result<T, String> {
    serde_json::from_value(Value::Object(arguments)).map_err(|error| format!("invalid arguments for {}: {error}", spec.name))
}

/// What the program behind `door` answers one call.
fn asked(door: &Found, client: &str, tool: &str, arguments: Value) -> Result<Answer, String> {
    let mut said = door.ask(&json!({"client": client, "tool": tool, "arguments": arguments})).map_err(|lost| match lost {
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
pub fn serve_stdio() -> std::io::Result<()> { serve(door::DOORS, std::io::stdin().lock(), std::io::stdout()) }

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

/// Each request on a thread of its own, so that a long wait holds up no other.
fn serve(doors: &str, messages: impl BufRead, out: impl Write + Send + 'static) -> std::io::Result<()> {
    let client = Arc::new(Client { entry: Entry::new(doors), waiting: Mutex::new(Vec::new()), out: Mutex::new(out) });
    for line in messages.split(b'\n') {
        let line = line?;
        if line.iter().all(u8::is_ascii_whitespace) { continue; }
        let mut message: Value = match serde_json::from_slice(&line) {
            Ok(message) => message,
            Err(why) => { client.say(Value::Null, Err(error(-32700, why.to_string()))); continue; }
        };
        match (message.get("id").cloned(), message["method"].as_str().map(str::to_owned)) {
            (Some(id), Some(method)) => {
                client.waiting.lock().unwrap().push(id.clone());
                let (client, params) = (client.clone(), message.get_mut("params").map(Value::take).unwrap_or_default());
                std::thread::spawn(move || {
                    let answer = client.entry.answer(&method, &params, &|| client.waiting.lock().unwrap().contains(&id));
                    let wanted = { let mut waiting = client.waiting.lock().unwrap(); waiting.iter().position(|one| *one == id).map(|at| waiting.swap_remove(at)) };
                    if let Some(id) = wanted { client.say(id, answer); }
                });
            }
            (None, Some(note)) => if note == "notifications/cancelled" { client.waiting.lock().unwrap().retain(|id| *id != message["params"]["requestId"]); },
            (id, None) => client.say(id.unwrap_or_default(), Err(error(-32600, "Not a request"))),
        }
    }
    Ok(())
}

/// The longest a call may take, in seconds, for a client that has a limit: a wait of 1800 s, and some.
const CALL_SECONDS: u64 = 1860;

/// How `client` is told of this program.
pub fn client_config(client: &str) -> Result<String, String> {
    let command = std::env::current_exe().map_err(|error| error.to_string())?.display().to_string();
    match client {
        "claude" => Ok(serde_json::to_string_pretty(&json!({"mcpServers": {"zlc": {"type": "stdio", "command": command, "args": []}}})).unwrap()),
        "codex" => Ok(format!("[mcp_servers.zlc]\ncommand = {}\nargs = []\ntool_timeout_sec = {CALL_SECONDS}\n", Value::from(command))),
        _ => Err("client is claude or codex".into()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Read};

    use zlc_core::control::Origin;

    use super::*;
    use crate::door::{Host, Kind, ToolOutput, open, tests::doors};

    /// A program that names its workspace in every reply, and whose run takes its time.
    struct Bench(&'static str);
    impl Host for Bench {
        fn call(&self, origin: Origin, name: &str, params: Value) -> Result<ToolOutput, String> {
            if name == "wait" { std::thread::sleep(Duration::from_millis(400)); }
            if name == "get_fit" { panic!("the program ends"); }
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
        let doors = doors("named");
        let entry = Entry::new(&doors);
        assert_eq!(reply(&call(&entry, "list_experiments", json!({}))), json!({"experiments": []}));
        assert!(reply(&call(&entry, "guide", json!({})))["content"].as_str().unwrap().contains("node_id"), "the guide needs no program");
        assert_eq!(refusal(&call(&entry, "get_state", json!({}))), "Say which experiment this is for: `experiment`, its number. Nothing was done. Running now: none (its operator starts ZLC).");
        // With one running too: it need not be the one the caller has in mind.
        open(&doors, Kind::Experiment, 7, Arc::new(Bench("C:/lab")), true).unwrap();
        assert!(refusal(&call(&entry, "stop_all", json!({}))).ends_with("Nothing was done. Running now: 7 (experiment, C:/lab)."));
        assert_eq!(reply(&call(&entry, "get_state", json!({"experiment": 7, "node": "scan"}))), json!({"bench": "C:/lab", "tool": "get_state", "params": {"node": "scan"}, "origin": "remote client 'mcp-client'"}));
        open(&doors, Kind::FigureViewer, 5, Arc::new(Bench("C:/figures")), true).unwrap();
        open(&doors, Kind::Experiment, 9, Arc::new(Bench("C:/other")), false).unwrap();
        assert_eq!(reply(&call(&entry, "get_state", json!({"experiment": 5})))["bench"], "C:/figures");
        assert_eq!(refusal(&call(&entry, "stop_all", json!({"experiment": 8}))), "No experiment 8 is running. Nothing was done. Running now: 5 (figure-viewer, C:/figures), 7 (experiment, C:/lab), 9 (experiment, C:/other).");
        assert!(refusal(&call(&entry, "stop_all", json!({"experiment": 9}))).contains("--mcp-read-only"));
        let steps = reply(&call(&entry, "batch", json!({"experiment": 9, "calls": [{"tool": "get_state"}, {"tool": "wait_for", "arguments": {"tool": "get_state", "path": ["bench"], "equals": "C:/other"}}, {"tool": "stop_all"}]})));
        assert_eq!((steps["stopped_at"].clone(), steps["results"][1]["result"]["matched"].clone()), (json!(2), json!(true)), "{steps}");
        let listed = reply(&call(&entry, "list_experiments", json!({})))["experiments"].clone();
        assert_eq!(listed.as_array().unwrap().iter().map(|row| (row["experiment"].as_u64().unwrap(), row["clients_may"].as_str().unwrap())).collect::<Vec<_>>(), [(5, "operate"), (7, "operate"), (9, "look")]);
        // One that ends over a call: what became of it is not known.
        assert!(refusal(&call(&entry, "get_fit", json!({"experiment": 7, "panel": "p"}))).contains("Whether that was done is not known"));
        for (tool, arguments) in [("guide", json!({"subject": "scan"})), ("list_experiments", json!({"all": true})), ("wait_for", json!({"experiment": 7})), ("start_node", json!({"experiment": 7}))] {
            assert!(refusal(&call(&entry, tool, arguments)).starts_with(&format!("invalid arguments for {tool}: ")), "{tool}");
        }
    }

    #[test]
    fn each_revision_of_the_protocol_is_answered() {
        let doors = doors("revisions");
        open(&doors, Kind::Experiment, 3, Arc::new(Bench("C:/lab")), true).unwrap();
        let entry = Entry::new(&doors);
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
        for (method, params, code) in [("resources/list", json!({}), -32601), ("tools/call", json!({"name": "stop_everything"}), -32602), ("tools/call", json!({"name": "get_state", "arguments": [1]}), -32602)] {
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
        let doors = doors("stdio");
        open(&doors, Kind::Experiment, 3, Arc::new(Bench("C:/lab")), true).unwrap();
        let ((ask, asked), (tell, told)) = (mpsc::channel(), mpsc::channel());
        let server = std::thread::spawn(move || serve(&doors, BufReader::new(Lines(asked)), Said(tell)));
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
        drop(ask);
        server.join().unwrap().unwrap();
        assert!(client_config("claude").unwrap().contains("mcpServers") && client_config("codex").unwrap().starts_with("[mcp_servers.zlc]\ncommand = \"") && client_config("other").is_err());
    }
}
