//! A client sees no more of what its command sets going than the reply: its reply is how that came out. The window shows
//! it as it goes, and is told at once that its command was taken.
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::{Host, Workbench, apparatus::{LiveState, MAINTENANCE_WAIT}, logic::{Node, being_checked}};

/// What a client's command sets going, with what stood before it.
pub(crate) enum Going {
    /// A draft's check.
    Draft,
    /// A node's Start: how many of its Starts had come to anything (`Node::begun`).
    Start { begun: u64 },
    /// The end of a run.
    Stop { run: String },
    /// The end of every run there was.
    Everything { runs: Vec<String> },
    /// The end of a node.
    Removal,
    /// Devices opening and closing: all of them, or one.
    Devices { device: Option<String> },
    /// A board taking the place of the one there is, once what runs there has stopped, and its drafts' checks.
    Board,
    /// A recipe's nodes, started one after the other.
    Recipe,
}

/// The reply owed to a client: what its command sets going, the command's own reply once that is there, with the board it
/// asked for (`Board::number`), and until when that waits for the rest.
pub(crate) struct Owed { going: Going, said: Option<Value>, board: Option<Value>, until: Instant }

const REPLACED: &str = "another board has taken its place";

/// `said`, and `more`.
fn with(said: &Value, more: Value) -> Value {
    let mut told = said.as_object().cloned().unwrap_or_default();
    told.extend(more.as_object().cloned().unwrap_or_default());
    Value::Object(told)
}

/// `said` of a board that is in place: not whether it was at once, nor what it waited for.
fn placed(said: &Value) -> Value {
    said.as_object().into_iter().flatten().filter(|(key, _)| !matches!(key.as_str(), "replaced" | "waiting_for")).map(|(key, value)| (key.clone(), value.clone())).collect()
}

impl Workbench {
    /// A client's command, before it is applied.
    pub(crate) fn owe(&mut self, name: &str, params: &Value, request: u64) {
        let node = params["node"].as_str().and_then(|id| self.node(id));
        let going = match name {
            "add_node" | "edit_node" | "revert_node" | "check_node" => Going::Draft,
            "start_node" => Going::Start { begun: node.map_or(0, |node| node.begun) },
            "stop_node" => match node.and_then(|node| self.active_run(node)) { Some(run) => Going::Stop { run: run.id.clone() }, None => return },
            "stop_all" => Going::Everything { runs: self.runs.iter().filter(|run| !run.terminal()).map(|run| run.id.clone()).collect() },
            "remove_node" => Going::Removal,
            "apply_devices" | "close_device" | "shut_down_devices" => Going::Devices { device: params["device"].as_str().map(str::to_owned) },
            "run_recipe" if params["start"] != false => Going::Recipe,
            "load_layout" | "clear_board" | "run_recipe" => Going::Board,
            _ => return,
        };
        self.owed.insert(request, Owed { going, said: None, board: None, until: Instant::now() + MAINTENANCE_WAIT });
    }

    /// Whether a client waits for how its command comes out.
    pub fn owes(&self) -> bool { !self.owed.is_empty() }

    /// Give each client whose command has come out its reply; and the command's own, `timed_out`, to one that has waited its time.
    pub(crate) fn tell_outcomes(&mut self, now: Instant, host: &dyn Host) {
        for (request, reply) in std::mem::take(&mut self.replies) {
            match (self.owed.get_mut(&request), reply) {
                (Some(owed), Ok(mut said)) => {
                    owed.board = said.as_object_mut().and_then(|said| said.shift_remove("board"));
                    owed.said = Some(said);
                }
                (_, reply) => { self.owed.remove(&request); self.replies.push((request, reply)); }
            }
        }
        let told: Vec<(u64, Result<Value, String>)> = self.owed.iter().filter_map(|(request, owed)| {
            let said = owed.said.as_ref()?;
            let told = self.outcome(owed, said, host).or_else(|| (now >= owed.until).then(|| Ok(with(said, json!({"timed_out": true})))))?;
            Some((*request, told))
        }).collect();
        for (request, told) in told { self.owed.remove(&request); self.replies.push((request, told)); }
    }

    /// How it came out, `said` being the command's own reply; None while it goes on.
    fn outcome(&self, owed: &Owed, said: &Value, host: &dyn Host) -> Option<Result<Value, String>> {
        let id = said["node"].as_str().unwrap_or_default();
        let its = |number: u64| owed.board.as_ref().is_some_and(|board| *board == number);
        match &owed.going {
            Going::Draft => match self.node(id) {
                Some(node) => self.checked_issues(node, host).map(|issues| Ok(with(said, json!({"issues": issues})))),
                None => Some(Err(format!("{id} was removed"))),
            },
            Going::Start { begun } => self.started(id, *begun),
            Going::Stop { run } => {
                let ended = self.run(run)?;
                let error = ended.error.as_ref().map_or_else(|| json!({}), |error| json!({"error": error}));
                ended.terminal().then(|| Ok(with(&json!({"node": id, "run": run, "state": ended.state}), error)))
            }
            Going::Everything { runs } => {
                let runs: Vec<_> = runs.iter().filter_map(|run| self.run(run)).collect();
                runs.iter().all(|run| run.terminal()).then(|| Ok(with(said, json!({"runs": runs.iter().map(|run| (run.id.clone(), json!(run.state))).collect::<Map<_, _>>()}))))
            }
            Going::Removal => self.node(id).is_none().then(|| Ok(json!({"node": id, "removed": true}))),
            Going::Devices { device } => self.settling.is_none().then(|| {
                let failed = self.devices.iter().any(|(id, live)| live.state == LiveState::Failed && device.as_ref().is_none_or(|device| device == id));
                let (line, severity) = &self.report;
                if failed || *severity == "error" { return Err(line.clone()); }
                Ok(json!({"report": line, "devices": self.device_rows().iter()
                    .filter_map(|row| Some((row["instance_id"].as_str()?.to_owned(), row["state"].clone()))).collect::<Map<_, _>>()}))
            }),
            Going::Board => {
                if self.board.pending.as_ref().is_some_and(|(number, ..)| its(*number)) { return None; }
                if !its(self.board.number) { return Some(Err(REPLACED.into())); }
                let mut issues = Map::new();
                for node in &self.nodes {
                    let found = self.checked_issues(node, host)?;
                    if !found.is_empty() { issues.insert(node.id.clone(), json!(found)); }
                }
                Some(Ok(with(&placed(said), json!({"issues": issues}))))
            }
            Going::Recipe => {
                let Some(recipe) = self.board.recipe.as_ref().filter(|_| its(self.board.number)) else { return Some(Err(REPLACED.into())) };
                if let Some(why) = &recipe.ended { return Some(Err(why.clone())); }
                let entry = recipe.order.last().filter(|_| recipe.asked == recipe.order.len())?;
                Some(self.started(entry, 0)?.map(|started| with(&placed(said), started)).map_err(|why| format!("recipe: {entry} did not start: {why}")))
            }
        }
    }

    /// Why a draft cannot start, once it has been checked.
    fn checked_issues(&self, node: &Node, host: &dyn Host) -> Option<Vec<String>> {
        let issues = self.issues_from(node, &host.signals(), Some(0), host);
        (!issues.iter().any(|issue| being_checked(issue))).then_some(issues)
    }

    /// How a node's Start came out, `begun` of them having come to anything before: the run that began, that it follows its
    /// source, or why neither. (A run of the source it followed until then may begin meanwhile: that is not this Start's.)
    fn started(&self, id: &str, begun: u64) -> Option<Result<Value, String>> {
        let Some(node) = self.node(id) else { return Some(Err(format!("{id} was removed before it began"))) };
        if node.starting() { return None; }
        Some(if node.begun == begun { Err(node.error.clone().unwrap_or_else(|| format!("{} was stopped before it began", node.name))) }
            else if node.follow.is_some() { Ok(json!({"node": id, "phase": "following"})) }
            else { Ok(json!({"node": id, "run": node.run})) })
    }
}
