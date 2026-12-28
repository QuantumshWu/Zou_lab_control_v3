//! LabTwin's list of this computer's MCP servers, from which its robots have them: whether ZLC is in it, and which one,
//! for the operator, who puts this one in or takes it out (the Devices window's AI clients card). The list is LabTwin's
//! and others write it too, so it is read afresh each time, and nothing of it changes but ZLC's entry.
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use zlc_workbench::workspace::{parse_strict, write_readable};

const SERVERS: &str = "mcpServers";
const NAME: &str = "zlc";

/// The list, on a computer that has LabTwin.
fn list() -> Option<PathBuf> {
    let folder = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("LabTwin");
    folder.is_dir().then(|| folder.join("mcp.json"))
}

/// What LabTwin is to start for this ZLC.
fn own() -> PathBuf { zlc_core::checkout::path("bin/ai/zlc-mcp.exe") }

/// The zlc-mcp the list has (`registered`, null for none), whether it is this ZLC's (`own`), or why the list cannot be
/// read (`error`); null without LabTwin.
pub fn state() -> Value { list().map_or(Value::Null, |list| shown(&list, &own())) }

/// This ZLC in the list, in the place of any other; or none.
pub fn register(on: bool) -> Result<(), String> {
    let list = list().ok_or("There is no LabTwin on this computer")?;
    put(&list, if on { Some(zlc_bus::mcp::server(&own())?) } else { None })
}

fn shown(list: &Path, own: &Path) -> Value {
    match read(list) {
        Ok(all) => {
            let registered = all[SERVERS][NAME]["command"].as_str();
            json!({"registered": registered, "own": registered.is_some_and(|command| Path::new(command) == own), "error": null})
        }
        Err(error) => json!({"registered": null, "own": false, "error": error}),
    }
}

fn put(list: &Path, entry: Option<Value>) -> Result<(), String> {
    let mut all = read(list)?;
    let servers = all[SERVERS].as_object_mut().expect("read gives them");
    match entry {
        Some(entry) => { servers.insert(NAME.into(), entry); }
        None => servers.retain(|name, _| name != NAME),
    }
    write_readable(list, &all).map(|_| ())
}

/// The list as it stands, its servers in it; one that is not there yet is empty. One that cannot be understood is an
/// error, and so is never written over.
fn read(list: &Path) -> Result<Value, String> {
    let text = match std::fs::read_to_string(list) {
        Err(error) if error.kind() == ErrorKind::NotFound => "{}".to_owned(),
        read => read.map_err(|error| format!("Cannot read {}: {error}", list.display()))?,
    };
    // LabTwin reads one with a byte order mark (Windows PowerShell writes it) as well.
    let mut all = parse_strict(text.trim_start_matches('\u{feff}'), &list.display().to_string())?;
    let servers = all.as_object_mut().map(|all| all.entry(SERVERS).or_insert_with(|| json!({})));
    if servers.is_some_and(|servers| servers.is_object()) { Ok(all) } else { Err(format!("{}: {SERVERS} is not an object", list.display())) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWN: &str = r"C:\zlc\bin\ai\zlc-mcp.exe";
    const OTHER: &str = r"D:\an older one\bin\ai\zlc-mcp.exe";

    /// A list of its own, gone with it.
    struct List(PathBuf);
    impl List {
        fn new(name: &str) -> Self {
            let folder = std::env::temp_dir().join(format!("zlc-labtwin-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            Self(folder.join("mcp.json"))
        }
        fn holding(name: &str, text: &str) -> Self { let list = Self::new(name); std::fs::write(&list.0, text).unwrap(); list }
        fn text(&self) -> String { std::fs::read_to_string(&self.0).unwrap() }
        fn shown(&self) -> Value { shown(&self.0, Path::new(OWN)) }
        fn put(&self, command: Option<&str>) -> Result<(), String> { put(&self.0, command.map(|command| zlc_bus::mcp::server(Path::new(command)).unwrap())) }
    }
    impl Drop for List { fn drop(&mut self) { let _ = std::fs::remove_dir_all(self.0.parent().unwrap()); } }

    /// Without a list there is none registered; the first one makes it, as LabTwin has it: UTF-8, no byte order mark.
    #[test]
    fn labtwins_list_is_made_with_the_first_and_says_which_zlc_it_has() {
        let list = List::new("made");
        assert_eq!(list.shown(), json!({"registered": null, "own": false, "error": null}));
        assert!(!list.0.exists(), "looking writes nothing");
        list.put(Some(OTHER)).unwrap();
        assert_eq!(list.shown(), json!({"registered": OTHER, "own": false, "error": null}));
        list.put(Some(OWN)).unwrap();
        assert_eq!(list.shown(), json!({"registered": OWN, "own": true, "error": null}));
        assert!(list.text().starts_with('{'));
        assert_eq!(serde_json::from_str::<Value>(&list.text()).unwrap()["mcpServers"]["zlc"]["args"], json!([]));
        assert_eq!(std::fs::read_dir(list.0.parent().unwrap()).unwrap().count(), 1, "nothing is left beside it");
    }

    /// Everything else in it stays as it is and where it is, whichever program wrote it.
    #[test]
    fn labtwins_list_keeps_all_that_is_not_zlcs() {
        let others = |zlc: &str| format!("{{\n  \"note\": \"上面的不动\",\n  \"mcpServers\": {{\n    \"weather\": {{\n      \"command\": \"w.exe\",\n      \"env\": {{\n        \"Z\": \"1\",\n        \"A\": \"2\"\n      }}\n    }},\n{zlc}    \"camera\": {{\n      \"url\": \"http://127.0.0.1:9/mcp\",\n      \"limit\": 2\n    }}\n  }},\n  \"after\": [\n    3\n  ]\n}}\n");
        let list = List::holding("kept", &format!("\u{feff}{}", others("    \"zlc\": {\n      \"command\": \"D:\\\\an older one\\\\bin\\\\ai\\\\zlc-mcp.exe\",\n      \"env\": {\n        \"ZLC_V3_LOCAL\": \"D:\\\\x\"\n      }\n    },\n")));
        assert_eq!((list.shown()["registered"].clone(), list.shown()["own"].clone()), (json!(OTHER), json!(false)));
        list.put(Some(OWN)).unwrap();
        let own = "    \"zlc\": {\n      \"type\": \"stdio\",\n      \"command\": \"C:\\\\zlc\\\\bin\\\\ai\\\\zlc-mcp.exe\",\n      \"args\": []\n    },\n";
        assert_eq!(list.text(), others(own), "in the other's place, with nothing of the other's");
        list.put(None).unwrap();
        assert_eq!(list.text(), others(""));
        assert_eq!(list.shown()["registered"], Value::Null);
    }

    /// What cannot be understood is said, with the file, and stays as it is.
    #[test]
    fn labtwins_list_that_cannot_be_understood_is_left_alone() {
        for (name, text) in [("cut", "{\"mcpServers\": {\"weather\""), ("shape", "{\"mcpServers\": []}"), ("other", "[1]"), ("twice", "{\"mcpServers\": {}, \"mcpServers\": {\"a\": {}}}"), ("empty", "")] {
            let list = List::holding(name, text);
            let error = list.shown()["error"].as_str().unwrap().to_owned();
            assert!(error.starts_with(&list.0.display().to_string()), "{error}");
            for command in [Some(OWN), None] { assert_eq!(list.put(command).unwrap_err(), error); }
            assert_eq!(list.text(), text);
        }
    }
}
