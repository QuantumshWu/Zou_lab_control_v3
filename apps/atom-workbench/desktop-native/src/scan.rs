//! The parameter scan's plan, as the lab authors one: the page's `scan_plan` query, answered by the lab's own scan
//! authoring (`zlc_workbench::scan::authoring`: Range / Values banks, a linked parameter's formula of x, the editor's
//! preview and its refusals) and scan geometry (`zlc_core::scan::Plan`). The page edits the plan document with the
//! lab's scan plan editor and solves the points; nothing of a plan is computed in the page. A region drawn on a scan's
//! plot narrows the plan as it narrows the lab's Seamless Scan's (`scan_select`: the authoring's `scan.select`).
use serde_json::{json,Value};
use zlc_core::scan::Scope;
use zlc_plot::host::service::scan_plan;
use zlc_workbench::scan::authoring;

/// The authoring's preview of a plan document (`rows` as written, `axis_facts`, `axes` as they play, `shape`,
/// `point_count`, `problem`), and for a plan that compiles its `points`: every point's values, a column per played
/// axis, in the order the points are played -- the last independent axis fastest.
fn preview(document:&Value)->Result<Value,String>{
    let mut preview=authoring::dispatch("scan.compile",&json!({"document":document,"mode":"preview"}))?;
    if preview["problem"]==""{
        // The geometry reads the axes alone: what an axis is called is the page's, said with its signals.
        let axes:Vec<Value>=preview["axes"].as_array().into_iter().flatten().map(|axis|{let mut axis=axis.clone();axis["identity"]=axis["port"].clone();axis["label"]=axis["port"].clone();axis}).collect();
        match scan_plan(&json!({"axes":axes})).and_then(|plan|plan.rows(Scope::All,0,plan.point_count())){
            Ok(points)=>preview["points"]=json!(points),
            Err(problem)=>preview["problem"]=json!(problem),
        }
    }
    Ok(preview)
}

/// `{action: "scan_select", document, selection, axes}`: the plan `document` the region `selection` (the plot's
/// selection document) was drawn over, narrowed to it -- `axes` are the scan's plot axes the region was drawn on
/// (`{port, identity, label, unit, values, coordinate_of?}`, as its signals were declared with them), each named in
/// the data as the scan's geometry names it. `{plan: null}`: the region names no axis of the plan; else the plan
/// it leaves -- the one drawn over where it narrows nothing -- with its `preview`.
fn select(command:&Value)->Result<Value,String>{
    let plan=scan_plan(&json!({"axes":command["axes"]}))?;
    let axes:Vec<Value>=plan.axis_ids().iter().zip(plan.axes()).map(|(id,axis)|
        json!({"id":id,"port":axis.port,"values":axis.values,"unit":if axis.unit.is_empty(){"1"}else{axis.unit.as_str()}})).collect();
    let selected=authoring::dispatch("scan.select",&json!({"document":command["document"],"axes":axes,"ranges":command["selection"]["ranges"]}))?;
    if selected["named"]!=true{return Ok(json!({"plan":null}));}
    let document=if selected["changed"]==true{selected["document"].clone()}else{command["document"].clone()};
    Ok(json!({"preview":preview(&document)?,"plan":document}))
}

/// The page's queries: `scan_plan` (`{action, document}`: the plan's `preview`), `scan_select` (`select`) and
/// `figure_folder`. None: not one of them.
pub fn query(command:&Value)->Option<Result<Value,String>>{
    match command["action"].as_str(){
        // Where a figure is saved until the operator says otherwise: this program's folder among the user's documents.
        Some("figure_folder")=>Some(std::env::var("USERPROFILE").map(|home|json!({"path":format!(r"{home}\Documents\Atom Workbench")})).map_err(|_|"This account has no profile folder".into())),
        Some("scan_plan")=>Some(preview(&command["document"])),
        Some("scan_select")=>Some(select(command)),
        _=>None,
    }
}
