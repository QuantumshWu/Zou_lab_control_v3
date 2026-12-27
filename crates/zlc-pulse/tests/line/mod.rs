//! A board in memory with a line to it that fails as asked.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use zlc_pulse::transport::{Event, MemoryRegisterTransport, RegisterTransport};
use zlc_pulse::wire::{CMD_FIRE, CMD_SAFE};
use zlc_pulse::{Error, Kind, Result};

pub struct Line {
    pub board: MemoryRegisterTransport,
    /// Nothing is read.
    pub deaf: AtomicBool,
    /// No data is written.
    pub mute: AtomicBool,
    /// A FIRE does not arrive...
    pub fire_unsent: AtomicBool,
    /// ... or it is carried out, and its answer lost.
    pub fire_lost: AtomicBool,
    /// A SAFE is not carried out...
    pub safe_lost: AtomicBool,
    /// ... or waits for its turn.
    pub safe_waits: Mutex<Option<Arc<Event>>>,
}

impl Line {
    pub fn new(board: MemoryRegisterTransport) -> Line {
        let no = || AtomicBool::new(false);
        Line { board, deaf: no(), mute: no(), fire_unsent: no(), fire_lost: no(), safe_lost: no(), safe_waits: Mutex::default() }
    }
}

fn unanswered<T>(word: &str, is: &AtomicBool) -> Option<Result<T>> {
    is.load(Ordering::SeqCst).then(|| Err(Error::new(Kind::Timeout, format!("{word} was not answered"))))
}

impl RegisterTransport for Line {
    fn start(&self) -> Result<()> { self.board.start() }
    fn close(&self) -> Result<()> { self.board.close() }
    fn write_words(&self, rows: &[(u32, u32)], stop: Option<&Event>, deadline: Option<Instant>) -> Result<()> {
        unanswered("a write", &self.mute).unwrap_or_else(|| self.board.write_words(rows, stop, deadline))
    }
    fn read_words(&self, offset: u32, count: u32, stop: Option<&Event>, deadline: Option<Instant>) -> Result<Vec<u32>> {
        unanswered("a read", &self.deaf).unwrap_or_else(|| self.board.read_words(offset, count, stop, deadline))
    }
    fn command(&self, code: u32, id: u32, runs: u32, scans: u32, stop: Option<&Event>, deadline: Option<Instant>) -> Result<(u32, u32)> {
        if code == CMD_SAFE {
            let turn = self.safe_waits.lock().unwrap().clone();
            if let Some(turn) = turn { turn.wait(None); }
            if let Some(lost) = unanswered("SAFE", &self.safe_lost) { return lost; }
        }
        if code == CMD_FIRE && let Some(unsent) = unanswered("FIRE", &self.fire_unsent) { return unsent; }
        let answer = self.board.command(code, id, runs, scans, stop, deadline);
        if code == CMD_FIRE && let Some(lost) = unanswered("FIRE", &self.fire_lost) { return lost; }
        answer
    }
}
