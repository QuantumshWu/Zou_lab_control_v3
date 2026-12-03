//! The error ledger (spec `15_stats.md` §6; owner of "E²、停、标出" and of the judgement "停",
//! `20_ownership.md` §1–§2).
//!
//! - Per output and per quantity under a target: E² = A² + c² + S².
//!   - A: the selection's model error (`17_select.md`) plus the strict bounds of the unresolved, the uncounted, the
//!     dropped and the table deviation;
//!   - c: the step error the pilot read in the window holding the output;
//!   - S: the output's own statistical interval.
//! - **Stop** (FINAL_8state_pipeline §2.8): every look -- every quantity under a target at every output after t = 0 --
//!   has its whole account within its target, √(A² + c² + S²) ≤ ε, S the look's own interval: the error the result
//!   shows. No look passes on a lower end of its SE.
//! - **Flagging**: the outputs with a look beyond its target go into `Solution::beyond`; the result's state is this
//!   verdict.
//! - **The ledger's shape**: as the contract's `..\contract.md` §2.2 `approximations`: `{totals: {population:
//!   {error, target}, temperature: {error, target}}, items: [{label, estimate, action}], flagged?, note?}`.

use crate::decide::{Read, Verdict};
use motion_core::units::{POPULATION_TARGET, TEMPERATURE_TARGET};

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
    /// The look's reading: its SE and degrees of freedom (the product's chased looks and the pilot's count carry them).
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
        (self.model * self.model + self.step * self.step + self.statistics * self.statistics).sqrt()
    }
    /// √(A² + c²): the approximations' part, the contract's totals.
    fn a_priori(&self) -> f64 {
        (self.model * self.model + self.step * self.step).sqrt()
    }
}

impl Look {
    /// Beyond its target: the whole account √(A² + c² + S²) exceeds the target, or is no number (an unread look).
    fn beyond(&self) -> bool {
        !(self.account.total() <= self.account.target)
    }
}

impl Ledger {
    /// The ledger of the looks (spec §6). Precondition: the looks are the family -- every output after t = 0 and
    /// every quantity under a target there --, each account and target in its quantity's unit (the rows and the loss
    /// absolute, the total T in µK, the push and the velocity in theirs). Guarantee: `totals` the a-priori part
    /// √(A² + c²) where it takes the most of its target, with that target, over the rows and the loss and over the
    /// total T (none: zero error at `POPULATION_TARGET`, `TEMPERATURE_TARGET`); `flagged` the outputs `beyond` puts
    /// beyond, the worst with its parts as shares of its target; `items` empty and `note` none, for the caller's
    /// approximations and setup. Work: none counted.
    pub fn new(looks: Vec<Look>) -> Ledger {
        let largest = |of: &dyn Fn(Quantity) -> bool, none: f64| {
            looks
                .iter()
                .filter(|l| of(l.quantity))
                .max_by(|x, y| (x.account.a_priori() / x.account.target).total_cmp(&(y.account.a_priori() / y.account.target)))
                .map_or(Total { error: 0.0, target: none }, |l| Total { error: l.account.a_priori(), target: l.account.target })
        };
        let totals = Totals {
            population: largest(&|q| matches!(q, Quantity::Row(_) | Quantity::Loss), POPULATION_TARGET),
            temperature: largest(&|q| q == Quantity::Temperature, TEMPERATURE_TARGET),
        };
        let mut ledger = Ledger { items: vec![], totals, flagged: None, note: None, looks };
        let beyond: Vec<&Look> = ledger.looks.iter().filter(|l| l.beyond()).collect();
        if let Some(worst) = beyond.iter().max_by(|x, y| (x.account.total() / x.account.target).total_cmp(&(y.account.total() / y.account.target))) {
            let a = worst.account;
            let share = |x: f64| format!("{:.2}", x / a.target);
            ledger.flagged = Some(format!(
                "输出 {}：误差超出目标，最大为目标的 {} 倍（模型近似 {}、时间步长 {}、统计 {} 倍）",
                outputs_of(&beyond).iter().map(|k| k.to_string()).collect::<Vec<_>>().join("、"),
                share(a.total()),
                share(a.model),
                share(a.step),
                share(a.statistics)
            ));
        }
        ledger
    }
    /// The stop's verdict over every look after t = 0 (FINAL §2.8). Owner: judgement "停". Guarantee: Within when
    /// every look's whole account is within its target; Beyond when some look's is not. Work: a few per look.
    pub fn stop(&self) -> Verdict {
        if self.looks.iter().any(|l| l.beyond()) {
            Verdict::Beyond
        } else {
            Verdict::Within
        }
    }
    /// The `n` looks nearest their targets, as `stop` reads them: per look its index into `looks` and its whole
    /// account over its target (above 1: beyond). Readers: the stage log, the measurement entry. Work: a few per look.
    pub fn tightest(&self, n: usize) -> Vec<(usize, f64)> {
        let mut all: Vec<(usize, f64)> = self.looks.iter().enumerate().map(|(i, l)| (i, l.account.total() / l.account.target)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(n);
        all
    }
    /// The outputs with a look beyond its target, ascending, each once (`Solution::beyond`). Work: a few per look.
    pub fn beyond(&self) -> Vec<usize> {
        let beyond: Vec<&Look> = self.looks.iter().filter(|l| l.beyond()).collect();
        outputs_of(&beyond)
    }
    /// The looks.
    pub fn looks(&self) -> &[Look] {
        &self.looks
    }
}

/// The looks' outputs, ascending, each once.
fn outputs_of(looks: &[&Look]) -> Vec<usize> {
    let mut out: Vec<usize> = looks.iter().map(|l| l.output).collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests;
