//! The error ledger (spec `15_stats.md` §6; owner of "E²、停、标出" and of the judgement "停",
//! `20_ownership.md` §1–§2).
//!
//! - Per output and per quantity under a target: E² = A² + c² + S².
//!   - A: the populations' model error (FINAL §2.7) plus the strict bounds of the uncounted, the dropped and the
//!     table deviation;
//!   - c: the step error the pilot read at the output;
//!   - S: the output's own statistical interval.
//!   - R, where the quantity's range settles the look: the most its whole error can be, the quantity lying in a known
//!     range -- E is then the smaller of √(A² + c² + S²) and R, a part unread included (`Account::range`). Where R is
//!     the whole error (`Look::range_only`) the estimate says nothing its range does not: the result gives no value
//!     there (motion-solve `result::withheld`).
//! - **Stop** (FINAL_8state_pipeline §2.8): every look -- every quantity under a target at every output after t = 0 --
//!   has its whole account within its target, √(A² + c² + S²) ≤ ε, S the look's own interval: the error the result
//!   shows. No look passes on a lower end of its SE.
//! - **Two kinds of flag** (`flag`): `flagged` says what is beyond its target -- a look whose whole account is a number
//!   above it (`Look::beyond`); `hints` say what the result cannot judge or holds otherwise -- a look whose account is no
//!   number (`Look::unread`: a part the run could not read, never booked as zero), and the caller's own hints. A look is
//!   one or the other, never both.
//! - **The ledger's shape**: the contract's `approximations` but its totals (the solve's result writes those): `items:
//!   [{label, estimate, action}], flagged?, hints?, note?` -- an item's `estimate` none where its part is unread.

use crate::decide::{Read, Verdict};

/// A quantity the solve reads: under a target (the rows, the total T) or reported alone (the loss, a group's sum).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    /// The shown row of a model state.
    Row(usize),
    /// The loss: a reported quantity -- read and booked at every output after t = 0 from the same evidence as the
    /// rows, in no decision and in no ledger's looks (`Ledger::reported`). Its account's `target` is the rows', the
    /// unit its step error is read in.
    Loss,
    /// The total temperature.
    Temperature,
    /// A group of shown rows' sum (the solve's g-th group, an F manifold's population): a reported quantity -- read and
    /// booked from the same evidence as the rows at the last output, with no target of its own, in no decision and in
    /// no ledger's looks (`Ledger::reported`). Its account's `target` is the rows', the unit its step error is read in.
    Group(usize),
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
    /// R, the range's bound on the whole error where it settles the look (within the target: the quantity's range
    /// alone holds it there, whatever the step and the count); infinite elsewhere -- a range beyond the target says
    /// nothing the parts do not, and the look is booked on its parts alone. Writer: motion-solve `looks::settled`.
    pub range: f64,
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
    /// ≥ 0; none where the part is unread: what has no number is none, never zero (a true zero is a number).
    pub estimate: Option<f64>,
    pub action: String,
}

/// A total as the contract shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Total {
    pub error: f64,
    pub target: f64,
}

/// The error ledger (spec §6).
#[derive(Clone, Debug, PartialEq)]
pub struct Ledger {
    pub items: Vec<Item>,
    /// What is beyond its target (`flag`): the outputs and the worst look's parts.
    pub flagged: Option<String>,
    /// What the result cannot judge or holds otherwise (`flag` and the caller's), each once.
    pub hints: Vec<String>,
    pub note: Option<String>,
    /// Every look the stop and the flags are taken on.
    looks: Vec<Look>,
    /// The reported quantities' looks (`Quantity::Loss` at every output, `Quantity::Group` at the last): their
    /// accounts alone -- in no stop, flag, item or total. Readers: the adapter's `endErrors.loss` and `endErrors.groups`.
    pub reported: Vec<Look>,
}

impl Account {
    /// The stop's test of a single account, also used by the pilot's projected counts.
    /// An unread total or target does not pass.
    pub fn within(&self) -> bool {
        self.total() <= self.target
    }
    /// √(A² + c² + S²), the parts' whole: no number where a part is unread. Work: 5 + `DIVISION`.
    pub fn parts(&self) -> f64 {
        (self.model * self.model + self.step * self.step + self.statistics * self.statistics).sqrt()
    }
    /// E = √(A² + c² + S²), no more than R where the range settles the look (`range`): R where a part is unread, the
    /// smaller where both are numbers. Work: 7 + `DIVISION`.
    pub fn total(&self) -> f64 {
        let parts = self.parts();
        if self.range.is_finite() {
            parts.min(self.range)
        } else {
            parts
        }
    }
}

impl Look {
    /// Beyond its target: the whole account √(A² + c² + S²) is a number above the target.
    pub fn beyond(&self) -> bool {
        let e = self.account.total();
        e.is_finite() && e > self.account.target
    }
    /// Unread: the whole account is no finite number -- a part the run could not read (an interval on fewer than two
    /// groups, a step error the pilot could not read), or no estimate at all (`estimated`).
    pub fn unread(&self) -> bool {
        !self.account.total().is_finite()
    }
    /// The quantity has an estimate at the output. A held atoms' quantity (T) with fewer than
    /// two atoms held has none; its look is in the family all the same, its target no number (the target follows the
    /// estimate: δT, the relative targets), and so unread.
    pub fn estimated(&self) -> bool {
        !self.account.target.is_nan()
    }
    /// Settled by its range (`Account::range`): within its target whatever its step and its count, so in no decision
    /// of either -- no trajectory count chases it, no step is chosen on it.
    pub fn settled(&self) -> bool {
        self.account.range.is_finite()
    }
    /// Given by its range alone: settled, and R its whole error -- a part unread, or the parts no smaller than R. The
    /// estimate then says nothing the range does not (for T: that it lies between zero and two thirds of the trap's
    /// depth, motion-solve `looks::settled`), so the result gives no value there (motion-solve `result::withheld`) and
    /// `flag`'s hint names the output. A settled look whose parts are the smaller is a reading like any other.
    pub fn range_only(&self) -> bool {
        self.settled() && !(self.account.parts() < self.account.range)
    }
}

impl Ledger {
    /// The ledger of the looks (spec §6). Precondition: the looks are the family -- every output after t = 0 and
    /// every quantity under a target there, a held atoms' quantity with no estimate among them (`Look::estimated`) --,
    /// each account and target in its quantity's unit (the rows absolute, the total T in µK). Guarantee: no flags (`flag` writes them); `items` empty and `note` none, for the
    /// caller's approximations and setup. Work: none counted.
    pub fn new(looks: Vec<Look>) -> Ledger {
        Ledger { items: vec![], flagged: None, hints: vec![], note: None, looks, reported: vec![] }
    }
    /// Writes the flags (spec intro): `flagged` the outputs `beyond` puts beyond with the worst look's parts as shares
    /// of its target; a hint naming the outputs with an unread look that has an estimate and which part it lacks; a
    /// hint naming the outputs whose held atoms' quantities have no estimate at all (fewer than two atoms held there:
    /// neither value nor error); a hint naming the outputs whose looks their range alone gives (`Look::range_only`: no
    /// value given there, the estimate saying nothing the range does not). `name` a quantity in words. Work: a few per
    /// look.
    pub fn flag(&mut self, name: &dyn Fn(Quantity) -> &'static str) {
        let beyond: Vec<&Look> = self.looks.iter().filter(|l| l.beyond()).collect();
        if let Some(worst) = beyond.iter().max_by(|x, y| (x.account.total() / x.account.target).total_cmp(&(y.account.total() / y.account.target))) {
            let a = worst.account;
            let share = |x: f64| format!("{:.2}", x / a.target);
            self.flagged = Some(format!(
                "输出 {}：误差最大为目标的 {} 倍（{}：模型 {}、步长 {}、统计 {}）",
                in_words(&outputs_of(&beyond)),
                share(a.total()),
                name(worst.quantity),
                share(a.model),
                share(a.step),
                share(a.statistics)
            ));
        }
        let kinds_of = |looks: &[&Look]| {
            let mut kinds: Vec<&str> = Vec::new();
            for l in looks {
                if !kinds.contains(&name(l.quantity)) {
                    kinds.push(name(l.quantity));
                }
            }
            kinds
        };
        let unread: Vec<&Look> = self.looks.iter().filter(|l| l.unread() && l.estimated()).collect();
        if !unread.is_empty() {
            let kinds = kinds_of(&unread);
            let mut parts: Vec<&str> = Vec::new();
            for l in &unread {
                for (what, x) in [("模型", l.account.model), ("步长", l.account.step), ("统计", l.account.statistics)] {
                    if !x.is_finite() && !parts.contains(&what) {
                        parts.push(what);
                    }
                }
            }
            self.hints.push(format!(
                "输出 {}：{}的误差读不出（{}）",
                in_words(&outputs_of(&unread)),
                kinds.join("、"),
                parts.join("、")
            ));
        }
        // Nothing to estimate is said as that, not as unread (no number for something there is) -- a third state, no
        // shortfall.
        let none: Vec<&Look> = self.looks.iter().filter(|l| !l.estimated()).collect();
        if !none.is_empty() {
            self.hints.push(format!(
                "输出 {}：留在光阱中的原子少于两个，没有{}",
                in_words(&outputs_of(&none)),
                kinds_of(&none).join("、")
            ));
        }
        // A value its range alone gives is not given, and said as that: no shortfall, as nothing to estimate is none.
        let ranged: Vec<&Look> = self.looks.iter().filter(|l| l.range_only()).collect();
        if !ranged.is_empty() {
            self.hints.push(format!(
                "输出 {}：留在光阱中的原子太少，不给{}（只知道它不超过阱深的 2/3）",
                in_words(&outputs_of(&ranged)),
                kinds_of(&ranged).join("、")
            ));
        }
    }
    /// The stop's verdict over every look after t = 0 (FINAL §2.8). Owner: judgement "停". Guarantee: Within when
    /// every look's whole account is within its target; Beyond when some look's is above it or no number (the caller
    /// chases only the looks a count can bring within). Work: a few per look.
    pub fn stop(&self) -> Verdict {
        if self.looks.iter().any(|l| !l.account.within()) {
            Verdict::Beyond
        } else {
            Verdict::Within
        }
    }
    /// The `n` looks nearest their targets, as `stop` reads them: per look its index into `looks` and its whole
    /// account over its target (above 1: beyond), a look with no estimate (`Look::estimated`) or a part unread (no
    /// total) left out. Readers: the stage log, the measurement entry. Work: a few per look.
    pub fn tightest(&self, n: usize) -> Vec<(usize, f64)> {
        let mut all: Vec<(usize, f64)> = self.looks.iter().enumerate().filter(|(_, l)| l.estimated()).map(|(i, l)| (i, l.account.total() / l.account.target)).filter(|(_, r)| r.is_finite()).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(n);
        all
    }
    /// The outputs with a look beyond its target, ascending, each once (`Solution::beyond`). Work: a few per look.
    pub fn beyond(&self) -> Vec<usize> {
        let beyond: Vec<&Look> = self.looks.iter().filter(|l| l.beyond()).collect();
        outputs_of(&beyond)
    }
    /// The outputs with an unread look, ascending, each once. Work: a few per look.
    pub fn unread(&self) -> Vec<usize> {
        let unread: Vec<&Look> = self.looks.iter().filter(|l| l.unread()).collect();
        outputs_of(&unread)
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

/// Ascending outputs in words: a run of three or more consecutive ones as "a–b", the rest one by one, joined by "、".
fn in_words(outputs: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < outputs.len() {
        let mut j = i;
        while j + 1 < outputs.len() && outputs[j + 1] == outputs[j] + 1 {
            j += 1;
        }
        if j - i >= 2 {
            parts.push(format!("{}–{}", outputs[i], outputs[j]));
        } else {
            parts.extend(outputs[i..=j].iter().map(|k| k.to_string()));
        }
        i = j + 1;
    }
    parts.join("、")
}

#[cfg(test)]
mod tests;
