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
use crate::estimate::{normal_tail, student_t_quantile, Spread};
use motion_core::units::{CONFIDENCE, POPULATION_TARGET, TEMPERATURE_TARGET};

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
        (self.model * self.model + self.step * self.step + self.statistics * self.statistics).sqrt()
    }
    /// √(A² + c²): the approximations' part, the contract's totals.
    fn a_priori(&self) -> f64 {
        (self.model * self.model + self.step * self.step).sqrt()
    }
}

impl Look {
    /// The account as the evidence reads it among `looks` looks at the family tail `tail` (spec §3): S at its least,
    /// the interval at one look times the SE's lower end over its SE (`Spread::interval_low`), no more than S itself.
    fn evidence(&self, tail: f64, looks: usize) -> Account {
        let low = Spread { se: self.read.se, nu: self.read.nu }.interval_low(tail, looks);
        // A lower end of none (no SE, or below one degree of freedom) is no evidence; else ν ≥ 1 or ∞.
        let least = if low == 0.0 { 0.0 } else { student_t_quantile(self.read.nu, 0.5 * tail) * low };
        Account { statistics: self.account.statistics.min(least), ..self.account }
    }
    /// Beyond its target by the evidence: the account with S at its least exceeds the target, or is no number.
    fn beyond(&self, tail: f64, looks: usize) -> bool {
        !(self.evidence(tail, looks).total() <= self.account.target)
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
        let (tail, m) = (normal_tail(CONFIDENCE).0, ledger.looks.len());
        let beyond: Vec<&Look> = ledger.looks.iter().filter(|l| l.beyond(tail, m)).collect();
        if let Some(worst) = beyond.iter().max_by(|x, y| (x.account.total() / x.account.target).total_cmp(&(y.account.total() / y.account.target))) {
            let a = worst.account;
            let share = |x: f64| format!("{:.2}", x / a.target);
            ledger.flagged = Some(format!(
                "输出 {}：误差按证据超出目标，最大为目标的 {} 倍（模型近似 {}、时间步长 {}、统计 {} 倍）",
                outputs_of(&beyond).iter().map(|k| k.to_string()).collect::<Vec<_>>().join("、"),
                share(a.total()),
                share(a.model),
                share(a.step),
                share(a.statistics)
            ));
        }
        ledger
    }
    /// The stop's verdict over the family of every look after t = 0 (spec §6). Owner: judgement "停". Guarantee:
    /// Within when every look is within its target by the evidence (the account with S at its least among the
    /// family's m looks, at the family's tail P(|N| > z)); Beyond when some look is not -- the evidence says its true
    /// error exceeds the target, so the run goes on. Work: per look one evidence (a quantile, cached).
    pub fn stop(&self) -> Verdict {
        let (tail, m) = (normal_tail(CONFIDENCE).0, self.looks.len());
        if self.looks.iter().any(|l| l.beyond(tail, m)) {
            Verdict::Beyond
        } else {
            Verdict::Within
        }
    }
    /// The `n` looks nearest their targets by the evidence, as `stop` reads them: per look its index into `looks` and
    /// its account with S at its least, over the target (above 1: beyond). Readers: the stage log. Work: per look one
    /// evidence.
    pub fn tightest(&self, n: usize) -> Vec<(usize, f64, f64)> {
        let (tail, m) = (normal_tail(CONFIDENCE).0, self.looks.len());
        let mut all: Vec<(usize, f64, f64)> = self
            .looks
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let e = l.evidence(tail, m);
                (i, e.total() / l.account.target, e.statistics)
            })
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(n);
        all
    }
    /// The outputs the evidence puts beyond the target, ascending, each once (`Solution::beyond`). Work: per look one
    /// evidence.
    pub fn beyond(&self) -> Vec<usize> {
        let (tail, m) = (normal_tail(CONFIDENCE).0, self.looks.len());
        let beyond: Vec<&Look> = self.looks.iter().filter(|l| l.beyond(tail, m)).collect();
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
