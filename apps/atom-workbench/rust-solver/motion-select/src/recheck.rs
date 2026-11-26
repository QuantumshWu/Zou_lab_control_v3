//! The recheck, triggered by a verdict (spec `17_select.md` §6; owner of "复判" and of the judgement "复不复判",
//! `20_ownership.md` §1–§2) 【R2 §3.1】.
//!
//! - **When**: P complete without e_path, and incomplete or undecided with it.
//! - **How**: n paths from P's own pilot run-level trajectories, n the selection's last round's count, the strata
//!   alike; the reference's and P's A computed again, e_path now by x_P.
//! - **Result**: complete after the recheck, its A is used; incomplete, back to §4 for the next candidate.
//! - Whether it was done, and the A before and after, go into the run record (reader: the result's notes).
//! - Called by motion-solve after the pilot (`18_solve.md` §3).

use crate::convert::ModelErrors;
use crate::paths;
use crate::select::{errors, judge, of_model, Choice, Judgement, Look, Walks};
use motion_core::Work;
use motion_stats::Read;
use motion_step::{Outcome, Trajectory};

/// The recheck's result (spec §6).
#[derive(Clone, Debug)]
pub struct Recheck {
    /// Whether the condition held and the recheck was done.
    pub done: bool,
    /// The A before and after, per output time (empty when not done).
    pub before: Vec<ModelErrors>,
    pub after: Vec<ModelErrors>,
    pub judgement: Judgement,
}

/// The looks' reads with e_path added or not.
fn reads(looks: &[Look], e_path: Option<&[f64]>) -> (Vec<Read>, Vec<f64>) {
    let r = looks.iter().enumerate().map(|(i, l)| Read { x: l.read.x + e_path.map_or(0.0, |e| e[i]), ..l.read }).collect();
    (r, looks.iter().map(|l| l.target).collect())
}

/// Whether the recheck's condition holds (spec §6; judgement "复不复判"): complete without e_path and not with it.
pub(crate) fn wanted(accounts: &[ModelErrors], looks: &[Look], e_path: &[f64]) -> bool {
    let (without, targets) = reads(looks, None);
    let (with, _) = reads(looks, Some(e_path));
    judge(accounts, &without, &targets) == Judgement::Complete && judge(accounts, &with, &targets) != Judgement::Complete
}

/// The recheck on the pilot's run-level trajectories (spec §6; judgement "复不复判"). Precondition: `pilot_walks` P's
/// pilot trajectories with their readings; `walks` their replay (made for the pilot's runs on P). Guarantee: done exactly when the condition holds; the A recomputed on
/// paths drawn from them, e_path by x_P. Work: the paths' counted work.
pub fn recheck(choice: &Choice, pilot_walks: &[(Trajectory, Outcome)], walks: &dyn Walks) -> Result<(Recheck, Work), String> {
    let not_done = |j| Recheck { done: false, before: Vec::new(), after: Vec::new(), judgement: j };
    let Some(ctx) = choice.context.as_ref() else { return Ok((not_done(Judgement::Complete), Work::default())) };
    if !wanted(&choice.accounts, &ctx.looks, &ctx.e_path) {
        return Ok((not_done(Judgement::Complete), Work::default()));
    }
    // The start segments and, where T > 2L, the run's ends (spec §9.1), on the selection's windows' grid.
    let drawn = crate::select::draw(pilot_walks, &ctx.chosen, walks, ctx.n, ctx.length, ctx.run, ctx.anchor, ctx.memory)?;
    let drawn = crate::select::with_late(&drawn, pilot_walks, &ctx.chosen, walks, ctx.anchor, ctx.memory)?;
    let drawn = crate::select::at_spacing(&drawn, pilot_walks, walks, ctx.spacing, ctx.substeps)?;
    let (accounts, work) = paths::run(&drawn, &[&ctx.reference, &ctx.chosen])?;
    // e_path now by x_P: P's own terms (spec §6).
    let course = crate::convert::Course::of(pilot_walks, &ctx.times, ctx.reference.scene().hbar_over_mass());
    let of_p = of_model(&accounts, &ctx.atom, 1, &ctx.times, &ctx.floors, &course);
    let (after, looks) = errors(&accounts, 1, &ctx.times, &of_p);
    let e_path: Vec<f64> = looks
        .iter()
        .map(|l| after[l.output].entries.iter().find(|e| e.0 == l.quantity).map_or(0.0, |e| e.2))
        .collect();
    let (r, targets) = reads(&looks, Some(&e_path));
    let judgement = judge(&after, &r, &targets);
    Ok((Recheck { done: true, before: choice.accounts.clone(), after, judgement }, work))
}

#[cfg(test)]
mod tests;
