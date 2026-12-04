//! The stage log (a measurement tool; `03_engineering.md` §1): one line when a stage, a level or a decision is done -- what
//! was run, what was decided and on what -- so that a run that takes long shows at once where and why. Readers: the
//! person who reads a run's output (the measurement entry `tools/motion_measure.ps1` writes it to standard error);
//! no code reads it, and nothing of it is stored -- no run record, no saved result, no journal.
//!
//! - **One outlet** for every crate: the caller sets the sink (`set_sink`), the code says `line(stage, || ...)`.
//! - **Off**, the default: `line` reads one atomic flag and builds nothing; **on**, it formats the line and hands it to
//!   the sink. Neither changes a result: a line is made of numbers already computed.
//! - Only at the stages' and the decisions' level: never inside a step's or a node's loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

/// Where the lines go (the caller's).
pub type Sink = Box<dyn Fn(&str) + Send + Sync>;

static ON: AtomicBool = AtomicBool::new(false);
static SINK: RwLock<Option<Sink>> = RwLock::new(None);

/// Sets the sink, or none (off). The process's one: the lines of every thread go to it.
pub fn set_sink(sink: Option<Sink>) {
    let on = sink.is_some();
    *SINK.write().unwrap_or_else(|e| e.into_inner()) = sink;
    ON.store(on, Ordering::Release);
}

/// The sink writing each line to standard error.
pub fn to_stderr() -> Sink {
    Box::new(|line| eprintln!("{line}"))
}

/// Whether a sink is set: a caller that would gather a line's numbers only for the log asks first.
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// One line `[stage] what`, `what` built only when a sink is set.
pub fn line(stage: &str, what: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let text = format!("[{stage}] {}", what());
    if let Some(sink) = SINK.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        sink(&text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Off, a line builds nothing; on, it reaches the sink once, tagged with its stage.
    #[test]
    fn a_line_is_built_only_with_a_sink() {
        set_sink(None);
        line("test", || panic!("built while off"));
        let got = Arc::new(Mutex::new(Vec::new()));
        let into = got.clone();
        set_sink(Some(Box::new(move |l| into.lock().unwrap().push(l.to_string()))));
        line("pilot", || "level 0".into());
        set_sink(None);
        line("pilot", || panic!("built after off"));
        assert_eq!(*got.lock().unwrap(), vec!["[pilot] level 0".to_string()]);
    }
}
