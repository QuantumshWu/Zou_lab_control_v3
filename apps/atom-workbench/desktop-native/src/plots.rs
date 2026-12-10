//! The data plots: the lab desktop's plot engine and data path inside this executable
//! (`zlc_plot::host::service`: a Runtime the page commits a solve's result to, and the Figure
//! document that draws its panels). The window and the windowless service run the same
//! document on the same commands; only where the answer goes differs -- into the window's page
//! as shared pixels (host.rs), or out on stdout for a page served to a browser (`serve`).
use std::{io::{BufRead,Write},path::Path,sync::{mpsc,Arc}};
use serde_json::Value;
use zlc_plot::host::service::{served_frame,Answer,Service,PIXEL_ACKNOWLEDGEMENTS};

/// The plot fonts this executable carries (`fonts/` in its memory), where the engine looks for
/// its shipped fonts: beside the executable, by name, without a file being written.
pub fn provide_fonts(executable:&Path,assets:&crate::embedded_assets::Assets){
    let Some(folder)=executable.parent().map(|folder|folder.join("fonts"))else{return};
    for(name,bytes)in assets.under("fonts/"){zlc_text::files::provide(folder.join(name),Arc::new(bytes.to_vec()));}
}
/// Whether `command` is the plots' (the board's and the data's: it has an `action`), not a solver lane's (`op`).
pub fn owns(command:&Value)->bool{command["action"].is_string()}
/// Whether `command` only tells the window about pixels it was sent.
pub fn acknowledges(command:&Value)->bool{command["action"].as_str().is_some_and(|action|PIXEL_ACKNOWLEDGEMENTS.contains(&action))}
/// What the page's board could not do with something it was sent (transport.ts `report`): said on stderr, answered by nothing.
pub fn page_error(command:&Value)->bool{
    if command["action"]!="frontend_error"{return false;}
    eprintln!("Plot page: {}",command["error"].as_str().unwrap_or_default());true
}
/// The plot service of this program: with the plots, it answers the parameter scan's plan (scan.rs). Its labels are
/// mathtext: the page's names write `$\bar{n}$` and `$v_x$` (plot-data.ts), and a unit's powers are raised (µm⁻¹).
/// No text the operator typed reaches them: a scan's knob is named by its symbols (scan-parameters.ts), and a
/// curve's own label is shown literally, in its readout.
fn service()->Service{zlc_plot::render::labels::read_labels_as_mathtext();Service::new().answering(Box::new(crate::scan::query))}
/// The plots' own thread: each command to its end, in turn, its answer given to `deliver`.
pub fn spawn(deliver:impl Fn(Answer)+Send+'static)->mpsc::Sender<Value>{
    let(sender,receiver)=mpsc::channel::<Value>();
    std::thread::spawn(move||{let mut service=service();while let Ok(command)=receiver.recv(){deliver(service.execute(command));}});
    sender
}
/// `--plot-service`: the plots without a window. One command a line on stdin; on stdout its answer
/// and then each picture drawn for it (`served_frame`), a line each. Ends when stdin does.
pub fn serve()->Result<(),String>{
    let executable=std::env::current_exe().map_err(|error|error.to_string())?;
    if let Some(assets)=crate::embedded_assets::Assets::load(&executable)?{provide_fonts(&executable,&assets);}
    let mut service=service();let mut output=std::io::stdout().lock();
    for line in std::io::stdin().lock().lines(){
        let line=line.map_err(|error|error.to_string())?;if line.trim().is_empty(){continue;}
        let command:Value=serde_json::from_str(&line).map_err(|error|format!("Invalid command: {error}"))?;
        if acknowledges(&command)||page_error(&command){continue;}
        let answer=service.execute(command);
        let mut lines=vec![answer.message];
        for(panel,front)in &answer.fronts{lines.push(served_frame(panel,answer.sequence,front)?);}
        for line in lines{writeln!(output,"{line}").map_err(|error|error.to_string())?;}
        output.flush().map_err(|error|error.to_string())?;
    }
    Ok(())
}
