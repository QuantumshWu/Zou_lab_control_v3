//! The lab's file dialogs: the shell's (`zlc_shell::dialog`, the Common Item Dialog owned by the
//! asking window, on a thread of its own), opened where the workspace's rule places them
//! ([`dialog_start`]): a kind's own document, else its own folder.
//!
//! A command from the operator that needs a path and names none asks for it first (windows.rs `Windows::ask`):
//! the event loop and every other window go on while the dialog is up. Its answer comes back as an
//! event; [`Dialogs::answered`] gives the command again with the chosen path in it, to run as if the
//! operator had named it, or the reply a cancelled (or failed) dialog makes to its request.
use serde_json::{Value, json};
use zlc_workbench::workspace::dialog_start;

pub use zlc_shell::dialog::{Answer, Choose, Spec};

use crate::windows::Kind;

/// A command waiting for the path its dialog asks: the window that gave it, the command, where in
/// it the path goes (a JSON pointer), what else an answer sets (a save dialog that asked before
/// replacing a file says so), and the sections a reply without a path also carries.
pub struct Ask { window: Option<Kind>, command: Value, at: &'static str, marks: Vec<(&'static str, Value)>, unanswered: Value }

impl Ask {
    /// `command`, given in `window`, takes its path as `path`.
    pub fn new(window: Option<Kind>, command: Value) -> Self { Ask { window, command, at: "/path", marks: Vec::new(), unanswered: json!({}) } }
    /// The path goes at `pointer` instead.
    pub fn at(mut self, pointer: &'static str) -> Self { self.at = pointer; self }
    /// An answer also sets `value` at `pointer`.
    pub fn marking(mut self, pointer: &'static str, value: Value) -> Self { self.marks.push((pointer, value)); self }
    /// A reply without a path also carries these sections.
    pub fn unanswered(mut self, sections: Value) -> Self { self.unanswered = sections; self }

    /// The window that gave the command.
    pub fn window(&self) -> Option<&Kind> { self.window.as_ref() }

    /// The command as if the operator had named `path`.
    fn answered(mut self, path: String) -> Value {
        put(&mut self.command, self.at, json!(path));
        for (pointer, value) in std::mem::take(&mut self.marks) { put(&mut self.command, pointer, value); }
        self.command
    }

    /// The reply to the command's request when no path came: a null result, with the error when the dialog failed.
    fn reply(&self, error: Option<String>) -> Value {
        let mut reply = json!({"type": "state", "request": self.command["id"], "error": error, "result": null});
        if let (Some(reply), Some(sections)) = (reply.as_object_mut(), self.unanswered.as_object()) {
            for (section, value) in sections { reply.insert(section.clone(), value.clone()); }
        }
        reply
    }
}

/// Set `value` at the JSON `pointer` in `target`, making the objects on the way.
fn put(target: &mut Value, pointer: &str, value: Value) {
    let mut at = target;
    for key in pointer.split('/').skip(1) {
        if !at.is_object() { *at = json!({}); }
        at = at.as_object_mut().expect("an object").entry(key.replace("~1", "/").replace("~0", "~")).or_insert(Value::Null);
    }
    *at = value;
}

/// What a dialog's answer leads to: its command run with the path, or a reply to its window.
pub enum Answered { Run { window: Option<Kind>, command: Value }, Reply { window: Option<Kind>, reply: Value } }

/// The dialogs open now, one per window at most.
#[derive(Default)]
pub struct Dialogs { open: zlc_shell::dialog::Dialogs<Option<Kind>> }

impl Dialogs {
    /// Show `spec` for `ask`, owned by `parent` (the asking window), on a thread of its own; `post` takes
    /// its answer back to the event loop. Only the operator at a window is asked (v2 present=False): a client
    /// (`operator` false) or a run names its paths. A window whose dialog is open is refused another.
    pub fn ask(&mut self, parent: isize, spec: Spec, ask: Ask, operator: bool, post: impl FnOnce(Ask, Answer) + Send + 'static) -> Result<(), String> {
        if !operator || ask.command.get("_run").is_some() {
            return Err(format!("{} needs its path named: no dialog asks a client or a run", ask.command["action"].as_str().unwrap_or("this command")));
        }
        self.open.show(ask.window.clone(), parent, spec, dialog_start, move |answer| post(ask, answer))
    }

    #[cfg(test)]
    pub fn claim(&mut self, window: &Option<Kind>) -> Result<(), String> { self.open.claim(window.clone()) }

    /// Whether `window` has a dialog open.
    pub fn open(&self, window: &Kind) -> bool { self.open.is_open(&Some(window.clone())) }

    /// `ask`'s dialog answered: its window may ask again.
    pub fn answered(&mut self, ask: Ask, answer: Answer) -> Answered {
        self.open.release(&ask.window);
        match answer {
            Ok(Some(path)) => Answered::Run { window: ask.window.clone(), command: ask.answered(path) },
            Ok(None) => Answered::Reply { reply: ask.reply(None), window: ask.window },
            Err(error) => Answered::Reply { reply: ask.reply(Some(error)), window: ask.window },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    #[test]
    fn figure_filter_shows_archives_and_previews_together() {
        let offered = zlc_shell::dialog::types(crate::figure_file::FILTER);
        assert!(offered[0].1.contains("*.npz") && offered[0].1.contains("*.png") && offered[0].1.contains("*.jpg"));
        assert_eq!(offered[1].1, "*.npz");
        assert!(!offered[2].1.contains("*.npz"));
    }

    #[test]
    fn a_chosen_path_runs_the_command_as_if_named() {
        let mut dialogs = Dialogs::default();
        let ask = Ask::new(Some(Kind::Devices), json!({"id": 7, "action": "save_apparatus"})).marking("/replace_unread", json!(true));
        dialogs.claim(&ask.window).unwrap();
        let Answered::Run { window, command } = dialogs.answered(ask, Ok(Some("C:/a.json".into()))) else { panic!("a chosen path runs") };
        assert_eq!(window, Some(Kind::Devices));
        assert_eq!(command, json!({"id": 7, "action": "save_apparatus", "path": "C:/a.json", "replace_unread": true}));
        // A path inside the command (a data editor's Save as intent) goes where its site says.
        let ask = Ask::new(Some(Kind::FigureViewer(2)), json!({"id": 8, "action": "data_editor", "editor": "e1", "intent": {"op": "save_as", "note": "n"}}))
            .at("/intent/path").marking("/intent/asked", json!(true));
        let Answered::Run { command, .. } = dialogs.answered(ask, Ok(Some("C:/f.npz".into()))) else { panic!("a chosen path runs") };
        assert_eq!(command["intent"], json!({"op": "save_as", "note": "n", "path": "C:/f.npz", "asked": true}));
        assert_eq!(command["editor"], "e1");
    }

    #[test]
    fn a_window_has_one_dialog_at_a_time_and_others_go_on() {
        let mut dialogs = Dialogs::default();
        let pulse = Some(Kind::PulseEditor);
        dialogs.claim(&pulse).unwrap();
        assert!(dialogs.claim(&pulse).is_err(), "a second ask of the same window is refused");
        assert_eq!((dialogs.open(&Kind::PulseEditor), dialogs.open(&Kind::TaskConsole)), (true, false));
        dialogs.claim(&Some(Kind::TaskConsole)).unwrap();
        dialogs.answered(Ask::new(pulse.clone(), json!({"id": 1, "action": "pulse_open"})), Ok(None));
        assert_eq!((dialogs.open(&Kind::PulseEditor), dialogs.open(&Kind::TaskConsole)), (false, true));
        dialogs.claim(&pulse).unwrap();
    }

    #[test]
    fn no_dialog_asks_a_client_or_a_run() {
        let mut dialogs = Dialogs::default();
        let spec = || Spec::file("Save apparatus", "Apparatus (*.json)", true, PathBuf::new(), PathBuf::new());
        let refused = dialogs.ask(0, spec(), Ask::new(None, json!({"id": 3, "action": "save_apparatus"})), false, |_, _| {}).unwrap_err();
        assert!(refused.starts_with("save_apparatus needs its path named"), "{refused}");
        assert!(dialogs.ask(0, spec(), Ask::new(Some(Kind::TaskConsole), json!({"id": 4, "action": "save_apparatus", "_run": "r1"})), true, |_, _| {}).is_err());
        // Neither refusal holds the window.
        dialogs.claim(&None).unwrap();
        dialogs.claim(&Some(Kind::TaskConsole)).unwrap();
    }

    #[test]
    fn a_cancel_replies_null_to_its_request() {
        let mut dialogs = Dialogs::default();
        let ask = Ask::new(Some(Kind::TaskConsole), json!({"id": 9, "action": "choose_file", "title": "Pick"}));
        dialogs.claim(&ask.window).unwrap();
        let Answered::Reply { window, reply } = dialogs.answered(ask, Ok(None)) else { panic!("a cancel replies") };
        assert_eq!(window, Some(Kind::TaskConsole));
        assert_eq!(reply, json!({"type": "state", "request": 9, "error": null, "result": null}));
        // A site's own sections go with it (a data editor's Save as: nothing saved), and a failed dialog says why.
        let ask = Ask::new(Some(Kind::FigureViewer(1)), json!({"id": 10, "action": "data_editor"})).unanswered(json!({"saved": null}));
        let Answered::Reply { reply, .. } = dialogs.answered(ask, Err("File dialog: no".into())) else { panic!("a failure replies") };
        assert_eq!(reply, json!({"type": "state", "request": 10, "error": "File dialog: no", "result": null, "saved": null}));
    }

    /// A hardware-free native UI smoke test of the whole ask: the supplied folder contains
    /// synthetic NPZ/image pairs; cancel or choose one to complete the test.
    #[test]
    #[ignore = "interactive native figure picker; requires ZLC_FIGURE_PICKER_FIXTURE"]
    fn native_figure_picker_smoke() {
        let fixture = std::env::var_os("ZLC_FIGURE_PICKER_FIXTURE").expect("fixture folder");
        let folder = PathBuf::from(&fixture);
        assert!(folder.is_dir());
        let (sender, answers) = std::sync::mpsc::channel();
        let mut dialogs = Dialogs::default();
        let spec = Spec { choose: Choose::Figure(crate::figure_file::FILTER.into()), title: "Open figure".into(), start: folder.clone(), home: folder };
        dialogs.ask(0, spec, Ask::new(None, json!({"id": 1, "action": "open"})), true, move |ask, answer| { let _ = sender.send((ask, answer)); }).unwrap();
        let (ask, answer) = answers.recv().unwrap();
        if let Answered::Run { command, .. } = dialogs.answered(ask, answer) {
            assert!(crate::figure_file::archive_path(Path::new(command["path"].as_str().unwrap())).unwrap().is_file());
        }
    }
}
