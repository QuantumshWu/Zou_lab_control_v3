//! What a client waits for: more of a signal, or a node's run. Which run that is, numbers say: which Start of the node it is
//! of and, of a processor that follows its source, which run of that. When it is looked at makes no difference.
use std::sync::Arc;

use zlc_core::runtime::{Moment, Outlook, Reach, Runtime, Standing};

use crate::logic::{Node, Run, split_signal};
use crate::Workbench;

/// Why a panel draws nothing more by itself, if it does not.
pub type Rests<'a> = dyn Fn(&str) -> Option<String> + 'a;

/// What the boards know of what is to come, and the Runtime does not ([`Outlook`]).
pub struct Known<'a> {
    /// What the nodes whose Start was accepted publish: runs that were asked for and are yet to begin.
    pub begin: Vec<Arc<str>>,
    /// That, and what comes of the runs that are not over ([`Workbench::to_come`]).
    pub come: Vec<Arc<str>>,
    /// What the panels publish, each with the signal its panel shows.
    pub made: Vec<(Arc<str>, Arc<str>)>,
    pub rests: &'a Rests<'a>,
}

impl Known<'_> {
    /// Whether nothing more comes of `signal` until somebody starts something: then why, where who makes it is held up.
    pub fn over(&self, runtime: &Runtime, signal: &str) -> Option<Option<String>> {
        let held = held(runtime, signal, &self.made, self.rests);
        (runtime.standing_while(signal, Outlook { asked: &self.come, made: &self.made, held: &held }) == Standing::Settled)
            .then(|| held.into_iter().next().map(|(_, why)| why))
    }
}

/// Of what `signal` is made of, itself first, that of which no more comes by itself: a panel makes it as it draws
/// (`Runtime::drawn`), and draws nothing. Each with why.
pub fn held(runtime: &Runtime, signal: &str, made: &[(Arc<str>, Arc<str>)], rests: &Rests) -> Vec<(Arc<str>, String)> {
    runtime.drawn(signal, made).into_iter().filter_map(|of| {
        let panel = split_signal(&of)?.0;
        let why = format!("{of} is made as {panel} draws: {}", rests(panel)?);
        Some((of, why))
    }).collect()
}

/// The run of `node` that is waited for.
pub struct Due { pub node: String, run: Which }

/// That one; or the first from the node's `start`th Start on that is made of all there was, as that was asked, of the signal
/// it follows (`of`).
enum Which { Run(String), Next { start: u64, of: Option<(String, Moment)> } }

impl Workbench {
    /// The run of `id` to wait for: `run`, where one is named; the one it is to have, by a Start that was accepted or by the
    /// source it follows; else its last.
    pub fn due(&self, id: &str, run: Option<&str>, runtime: &Runtime, known: &Known) -> Result<Due, String> {
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        let due = |run| Due { node: id.to_owned(), run };
        if let Some(run) = run {
            self.run(run).filter(|run| run.node == id).ok_or_else(|| format!("No run {run:?} of {id} in this session (list_runs names them)"))?;
            return Ok(due(Which::Run(run.to_owned())));
        }
        if !node.starting() && node.follow.is_none() {
            let why = node.error.as_ref().map(|error| format!(": {error}")).unwrap_or_default();
            return node.run.clone().map(Which::Run).map(due).ok_or_else(|| format!("{id} has no run to wait for, and none was asked for{why}"));
        }
        let of = (self.follows_sources && self.is_processor(node)).then(|| self.source(node))
            .map(|source| (source.to_owned(), runtime.moment_while(source, Outlook { asked: &known.begin, made: &known.made, held: &[] })));
        Ok(due(Which::Next { start: node.begun + u64::from(node.starting()), of }))
    }

    /// The run waited for, as it stands, once it has begun; or why it does not. None: it is yet to.
    pub fn came(&self, due: &Due, runtime: &Runtime, known: &Known) -> Option<Result<&Run, String>> {
        let (node, start, of) = match &due.run {
            Which::Run(run) => return self.run(run).map(Ok),
            Which::Next { start, of } => (self.node(&due.node)?, *start, of),
        };
        let none = |why: String| Some(Err(format!("No run of {} came: {why}", node.id)));
        if node.begun < start { return if node.starting() { None } else { none(node.unbegun()) }; }
        let run = node.run.as_deref().and_then(|run| self.run(run)).filter(|run| run.start >= start);
        // One of a Start given since is no less than what was asked for.
        let Some((source, then)) = of.as_ref().filter(|_| run.is_none_or(|run| run.start == start)) else { return run.map(Ok) };
        let held = held(runtime, source, &known.made, known.rests);
        match runtime.reach(source, run.and_then(|run| run.of.as_ref()), then, Outlook { asked: &known.begin, made: &known.made, held: &held }) {
            Reach::All => run.map(Ok),
            _ if node.starting() => None,
            Reach::Behind if node.follow.is_some() => None,
            Reach::Behind => none(node.unbegun()),
            // Said once the run of its source that came to nothing is known to be over, with why it did.
            Reach::Nothing => known.over(runtime, source).and_then(|why| {
                let why = why.or_else(|| self.failed(source).map(str::to_owned));
                none(format!("nothing newer came of {source}{}", why.map(|why| format!(": {why}")).unwrap_or_default()))
            }),
        }
    }

    /// What the nodes whose Start was accepted publish ([`Known::begin`]).
    pub fn to_begin(&self) -> Vec<Arc<str>> { self.outputs_of(self.nodes.iter().filter(|node| node.starting())) }

    /// That, and what the runs that are not over publish, or have published for them by a node they begin again (a scan's
    /// camera, at each of its points).
    pub fn to_come(&self) -> Vec<Arc<str>> {
        let under_way = self.nodes.iter().filter_map(|node| Some((node, self.active_run(node)?)));
        self.outputs_of(self.nodes.iter().filter(|node| node.starting())
            .chain(under_way.flat_map(|(node, run)| [Some(node), self.acquisition(node, &run.frozen.draft).and_then(|(_, name)| self.node(name))].into_iter().flatten())))
    }

    fn outputs_of<'a>(&'a self, nodes: impl Iterator<Item = &'a Node>) -> Vec<Arc<str>> {
        nodes.flat_map(|node| self.node_outputs(node)).map(|(signal, _)| signal.into()).collect()
    }

    /// The node here that publishes `signal`, and its run: the current, else the last.
    pub fn publisher(&self, signal: &str) -> Option<(&str, Option<&Run>)> {
        let node = self.nodes.iter().find(|node| self.node_outputs(node).iter().any(|(output, _)| output == signal))?;
        Some((&node.id, node.run.as_deref().and_then(|run| self.run(run))))
    }

    /// What went wrong last with the node here that publishes `signal`, if anything did.
    pub fn failed(&self, signal: &str) -> Option<&str> { self.node(self.publisher(signal)?.0)?.error.as_deref() }
}
