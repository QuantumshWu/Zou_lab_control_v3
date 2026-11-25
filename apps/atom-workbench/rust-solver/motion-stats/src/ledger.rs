//! The error ledger (spec `15_stats.md` §6; owner of "E²、停、标出" and of the judgement "停",
//! `20_ownership.md` §1–§2).
//!
//! - Per output and per quantity under a target: E² = A² + c² + S².
//!   - A: the selection's model error (`17_select.md`) plus the strict bounds of the unresolved, the uncounted, the
//!     dropped and the table deviation;
//!   - c: the step error the pilot read in the window holding the output;
//!   - S: the output's own statistical interval.
//! - **Stop**: every quantity under a target, at every analysis time and output, within its target by the evidence
//!   (§3), the family taken whole: every output after t = 0, every quantity under a target.
//! - **Flagging**: the outputs the evidence puts beyond the target go into `Solution::beyond`; the result's state is
//!   this verdict.
//! - **The ledger's shape**: as the contract's `..\contract.md` §2.2 `approximations`: `{totals: {population:
//!   {error, target}, temperature: {error, target}}, items: [{label, estimate, action}], flagged?, note?}`.

use crate::decide::{Read, Verdict};

/// A quantity under a target (skeleton-added).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantity {
    /// The shown row of a model state.
    Row(usize),
    Loss,
    /// The total temperature.
    Temperature,
    /// The push along a lab axis.
    Push(usize),
    /// The mean velocity along a lab axis.
    Velocity(usize),
}

/// One account E² = A² + c² + S² (spec §6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Account {
    /// A, the model error with the strict bounds (the quantity's unit).
    pub model: f64,
    /// c, the step error.
    pub step: f64,
    /// S, the statistical interval.
    pub statistics: f64,
    /// The target ε.
    pub target: f64,
}

/// One look: a quantity at an output with its account and its reading (spec §6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// The output (an index into the request's times).
    pub output: usize,
    pub quantity: Quantity,
    pub account: Account,
    /// The reading the evidence is taken on.
    pub read: Read,
}

/// A ledger item as the contract shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub label: String,
    /// ≥ 0.
    pub estimate: f64,
    pub action: String,
}

/// A total as the contract shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Total {
    pub error: f64,
    pub target: f64,
}

/// The contract's totals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    pub population: Total,
    pub temperature: Total,
}

/// The error ledger (spec §6).
#[derive(Clone, Debug, PartialEq)]
pub struct Ledger {
    pub items: Vec<Item>,
    pub totals: Totals,
    pub flagged: Option<String>,
    pub note: Option<String>,
    /// Every look the stop and the flags are taken on.
    looks: Vec<Look>,
}

impl Account {
    /// E = √(A² + c² + S²). Work: 6 + `DIVISION`.
    pub fn total(&self) -> f64 {
        todo!()
    }
}

impl Ledger {
    /// The ledger of the looks (spec §6). Work: none counted.
    pub fn new(looks: Vec<Look>) -> Ledger {
        todo!()
    }
    /// The stop's verdict over the family of every look after t = 0 (spec §6). Owner: judgement "停". Guarantee:
    /// Within only when every look is within its target by the evidence. Work: per look a `Read::judge`.
    pub fn stop(&self) -> Verdict {
        todo!()
    }
    /// The outputs the evidence puts beyond the target, ascending (`Solution::beyond`). Work: per look `Read::judge`.
    pub fn beyond(&self) -> Vec<usize> {
        todo!()
    }
    /// The looks.
    pub fn looks(&self) -> &[Look] {
        todo!()
    }
}
