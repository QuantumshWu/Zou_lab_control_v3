//! The operator's files: this program's folder among the user's documents (`home`), a path field's Browse…
//! (`choose_folder`, `choose_file`, as the lab desktop answers them) and a JSON document the page exports, saved
//! where the operator chooses (`save_json`: a scene, the solver's failure records). Each asks the shell's file
//! dialog (`zlc_shell::dialog`), owned by this window, on a thread of its own; its answer comes back to the window's
//! event loop, which replies to the page's request (`Files::answered`). The page never names a path to write: a
//! save writes the text it sent into the file the operator has just chosen in the dialog, and nowhere else.
use std::path::{Path,PathBuf};
use serde_json::{json,Value};
use zlc_shell::dialog::{Answer,Choose,Dialogs,Spec};
use zlc_workbench::workspace::dialog_start;

/// Where this program's files go until the operator says otherwise (a figure's folder, an export's): a folder beside
/// the program itself (the user, 2026-12-18), made by the first save into it.
pub fn home()->Result<PathBuf,String>{
    let exe=std::env::current_exe().map_err(|error|format!("Cannot find this program's folder: {error}"))?;
    exe.parent().map(|folder|folder.join("atom_workbench_files")).ok_or_else(||"This program has no folder".into())
}

/// Whether `command` is one of the file dialogs' (not the plots').
pub fn owns(command:&Value)->bool{matches!(command["action"].as_str(),Some("choose_folder"|"choose_file"|"save_json"))}

/// The dialog `command` asks, opening at its start (a path the page shows; a relative one is in `home`), else in `home`.
fn spec(command:&Value,home:&Path)->Spec{
    let start=command["start"].as_str().map(str::trim).filter(|path|!path.is_empty()).map_or_else(PathBuf::new,|path|home.join(path));
    let text=|key:&str|command[key].as_str().unwrap_or("").to_owned();
    match command["action"].as_str(){
        // The page's caption and suggested name, in this program's folder; the dialog asks before it replaces a file.
        Some("save_json")=>Spec{choose:Choose::Save("JSON (*.json)".into()),title:text("title"),start:home.join(text("name")),home:home.to_owned()},
        Some("choose_file")=>Spec{choose:if command["save"]==true{Choose::Save(text("filter"))}else{Choose::Open(text("filter"))},title:text("title"),start,home:home.to_owned()},
        _=>Spec{choose:Choose::Folder,title:text("title"),start,home:home.to_owned()},
    }
}

/// The reply to `command`'s request: `result` with no error, or `error` with a null result (lab dialog.rs `Ask`).
fn reply(command:&Value,result:Result<Value,String>)->Value{
    match result{Ok(result)=>json!({"type":"state","request":command["id"],"error":null,"result":result}),
        Err(error)=>json!({"type":"state","request":command["id"],"error":error,"result":null})}
}

/// The window's file dialog: one open at a time.
#[derive(Default)]
pub struct Files{dialogs:Dialogs<()>}
impl Files{
    /// Show `command`'s dialog, owned by `parent` (this window); its answer is given to `answered` with the command.
    /// None: it is up. Some: the reply to a command no dialog could be shown for.
    pub fn ask(&mut self,parent:isize,command:Value,answered:impl FnOnce(Value,Answer)+Send+'static)->Option<Value>{
        let spec=match home(){Ok(home)=>spec(&command,&home),Err(error)=>return Some(reply(&command,Err(error)))};
        let failed=command.clone();
        self.dialogs.show((),parent,spec,dialog_start,move|answer|answered(command,answer)).err().map(|error|reply(&failed,Err(error)))
    }
    /// `command`'s dialog answered: the window may ask again; the reply to its request.
    pub fn answered(&mut self,command:&Value,answer:Answer)->Value{self.dialogs.release(&());done(command,answer)}
}

/// What a dialog's answer does for `command`: a path chosen is replied (`{path}`), after a save wrote the page's text
/// into it; a cancel replies a null result; a dialog that could not be shown says why.
fn done(command:&Value,answer:Answer)->Value{
    reply(command,answer.and_then(|chosen|match chosen{
        None=>Ok(Value::Null),
        Some(path)=>{
            if command["action"]=="save_json"{std::fs::write(&path,command["text"].as_str().unwrap_or("")).map_err(|error|format!("Cannot write {path}: {error}"))?;}
            Ok(json!({"path":path}))
        }
    }))
}

#[cfg(test)]mod tests{
    use super::*;
    #[test]fn each_command_asks_its_own_dialog_in_this_programs_folder(){
        let home=PathBuf::from(r"C:\Zou_lab_control_v3\atom_workbench_files");
        let folder=spec(&json!({"id":3,"action":"choose_folder","title":"Choose where to save","start":r"D:\figures","dir":true}),&home);
        assert!(matches!(folder.choose,Choose::Folder));assert_eq!((folder.title.as_str(),folder.start.as_path(),folder.home.as_path()),("Choose where to save",Path::new(r"D:\figures"),home.as_path()));
        // An empty start opens in the program's folder; a relative one names a path in it.
        assert_eq!(spec(&json!({"action":"choose_folder","start":"  "}),&home).start,PathBuf::new());
        assert_eq!(spec(&json!({"action":"choose_folder","start":"scans"}),&home).start,home.join("scans"));
        assert!(matches!(spec(&json!({"action":"choose_file","filter":"Images (*.png)","start":""}),&home).choose,Choose::Open(filter) if filter=="Images (*.png)"));
        assert!(matches!(spec(&json!({"action":"choose_file","filter":"Data (*.npz)","save":true,"start":""}),&home).choose,Choose::Save(filter) if filter=="Data (*.npz)"));
        // A save offers its name in the program's folder, as JSON, under the page's caption; a path the page names is
        // not where it starts.
        let export=spec(&json!({"action":"save_json","title":"导出场景","name":"rb87-scene.json","path":r"C:\Windows\x.json","text":"{}"}),&home);
        assert!(matches!(export.choose,Choose::Save(filter) if filter=="JSON (*.json)"));
        assert_eq!((export.title.as_str(),export.start),("导出场景",home.join("rb87-scene.json")));
    }
    #[test]fn an_answer_replies_to_its_request_and_only_a_save_writes(){
        let folder=std::env::temp_dir().join(format!("atom-files-test-{}",std::process::id()));std::fs::create_dir_all(&folder).unwrap();
        let chosen=folder.join("mine.json").display().to_string();
        let mut files=Files::default();files.dialogs.claim(()).unwrap();
        // A cancel: a null result, nothing written; the window may ask again.
        let export=json!({"id":7,"action":"save_json","title":"导出场景","name":"mine.json","text":"{\"name\":\"mine\"}"});
        assert_eq!(files.answered(&export,Ok(None)),json!({"type":"state","request":7,"error":null,"result":null}));
        assert!(!Path::new(&chosen).exists());files.dialogs.claim(()).unwrap();
        // A chosen file: the scene the page sent is written there, and its path replied.
        assert_eq!(files.answered(&export,Ok(Some(chosen.clone()))),json!({"type":"state","request":7,"error":null,"result":{"path":chosen}}));
        assert_eq!(std::fs::read_to_string(&chosen).unwrap(),"{\"name\":\"mine\"}");
        // A Browse… answers the path alone; a dialog that failed says why.
        let browse=json!({"id":8,"action":"choose_folder","start":""});
        assert_eq!(done(&browse,Ok(Some(r"D:\figures".into()))),json!({"type":"state","request":8,"error":null,"result":{"path":r"D:\figures"}}));
        assert_eq!(done(&browse,Err("File dialog: no".into())),json!({"type":"state","request":8,"error":"File dialog: no","result":null}));
        // A file that cannot be written is said, not replied as saved.
        let refused=done(&export,Ok(Some(folder.join("missing").join("x.json").display().to_string())));
        assert!(refused["error"].as_str().unwrap().starts_with("Cannot write"),"{refused}");assert_eq!(refused["result"],Value::Null);
        let _=std::fs::remove_dir_all(&folder);
    }
    #[test]fn only_the_dialogs_commands_are_the_files(){
        for action in ["choose_folder","choose_file","save_json"]{assert!(owns(&json!({"action":action})));}
        for action in ["figure_folder","save","scan_plan","export_scene"]{assert!(!owns(&json!({"action":action})));}
    }
}
