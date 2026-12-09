//! The parameter scan's plan, as the lab authors one: the page's `scan_plan` query, answered by the lab's own scan
//! authoring (`zlc_workbench::scan::authoring`: Range / Values banks, a linked parameter's formula of x, the editor's
//! preview and its refusals) and scan geometry (`zlc_core::scan::Plan`). The page edits the plan document with the
//! lab's scan plan editor and solves the points; nothing of a plan is computed in the page.
use serde_json::{json,Value};
use zlc_core::scan::Scope;
use zlc_plot::host::service::scan_plan;
use zlc_workbench::scan::authoring;

/// The page's query `{action: "scan_plan", document}`: the authoring's preview of the plan document (`rows` as
/// written, `axis_facts`, `axes` as they play, `shape`, `point_count`, `problem`), and for a plan that compiles its
/// `points`: every point's values, a column per played axis, in the order the points are played -- the last
/// independent axis fastest. None: not this query.
pub fn query(command:&Value)->Option<Result<Value,String>>{
    // Where a figure is saved until the operator says otherwise: this program's folder among the user's documents.
    if command["action"]=="figure_folder"{
        return Some(std::env::var("USERPROFILE").map(|home|json!({"path":format!(r"{home}\Documents\Atom Workbench")})).map_err(|_|"This account has no profile folder".into()));
    }
    (command["action"]=="scan_plan").then(||{
        let mut preview=authoring::dispatch("scan.compile",&json!({"document":command["document"],"mode":"preview"}))?;
        if preview["problem"]==""{
            // The geometry reads the axes alone: what an axis is called is the page's, said with its signals.
            let axes:Vec<Value>=preview["axes"].as_array().into_iter().flatten().map(|axis|{let mut axis=axis.clone();axis["identity"]=axis["port"].clone();axis["label"]=axis["port"].clone();axis}).collect();
            match scan_plan(&json!({"axes":axes})).and_then(|plan|plan.rows(Scope::All,0,plan.point_count())){
                Ok(points)=>preview["points"]=json!(points),
                Err(problem)=>preview["problem"]=json!(problem),
            }
        }
        Ok(preview)
    })
}
