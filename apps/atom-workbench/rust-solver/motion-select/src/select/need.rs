//! The trajectories a candidate's looks need (spec `17_select.md` §3: N from R² = ε² − A² and N^{−1/2}), in real
//! trajectories: each look's per-trajectory spread σ read on the scout's own runs by the one estimator
//! (`motion_stats::estimate`, its jackknife SE times √n), N = (z·σ/R)², the largest over the looks. The prototype's
//! `Look::need` on the pilot's statistics, here on the scout's (the selection runs before the pilot).

use super::Look;
use motion_atom::GROUND;
use motion_core::units::{CONFIDENCE, GROUP};
use motion_stats::{estimate, Context, Estimate, Observation, Outputs, Quantity, Status};
use motion_step::{Fate, Outcome, Trajectory};

/// Per output time the scout's estimates (one `Outputs` each) and the trajectories counted there.
pub(crate) struct Spreads {
    outputs: Vec<(Outputs, usize)>,
}

/// One run's observation at t: its reading there (held), lost before it, or not counted.
fn observation(run: &(Trajectory, Outcome), t: f64) -> Observation {
    let (traj, o) = run;
    let group = traj.start.trajectory as usize / GROUP;
    let reading = o.readings.iter().find(|r| r.t == t);
    let lost = matches!(o.fate, Fate::Lost { t: l } if l <= t);
    let status = match reading {
        Some(r) if r.held => Status::Held,
        _ if lost => Status::Lost,
        _ => Status::Uncounted,
    };
    match reading {
        Some(r) => Observation { group, status, rows: r.rows.clone(), r: r.r, kappa: r.kappa, windows: r.windows.clone() },
        None => Observation { group, status, rows: vec![0.0; GROUND], r: [0.0; 3], kappa: [0.0; 3], windows: [None, None, None] },
    }
}

impl Spreads {
    /// The scout's estimates at every output time. Work: the estimator's, not counted (the selection's bookkeeping).
    pub(crate) fn of(runs: &[(Trajectory, Outcome)], times: &[f64], hbar_over_mass: f64) -> Spreads {
        let groups = runs.iter().map(|(t, _)| t.start.trajectory as usize / GROUP + 1).max().unwrap_or(0);
        let context = Context { hbar_over_mass, trap_frequencies: [0.0; 3] };
        let outputs = times
            .iter()
            .map(|&t| {
                let obs: Vec<Observation> = runs.iter().map(|r| observation(r, t)).collect();
                let counted = obs.iter().filter(|o| o.status != Status::Uncounted).count();
                (estimate(t, &obs, groups, &context).0, counted)
            })
            .collect();
        Spreads { outputs }
    }

    /// The scout's cloud path per lab axis at output k (`Outputs::path`, the held atoms' mean motion on each axis's
    /// window): the ‖x̄_P‖ the share-move bound takes; none without a held atom.
    pub(crate) fn path(&self, k: usize) -> [Option<f64>; 3] {
        self.outputs.get(k).map_or([None; 3], |(o, _)| o.path)
    }

    /// A look's per-trajectory spread σ = SE·√n on the scout, none where it has no SE.
    pub(crate) fn sigma(&self, look: &Look) -> Option<f64> {
        let (o, n) = self.outputs.get(look.output)?;
        let e: Option<&Estimate> = match look.quantity {
            Quantity::Row(s) => o.rows.get(s),
            Quantity::Loss => Some(&o.loss),
            Quantity::Temperature => o.temperature_total.as_ref(),
            Quantity::Push(a) => o.push[a].as_ref(),
            Quantity::Velocity(a) => o.velocity[a].as_ref(),
        };
        e.and_then(|e| e.se).map(|se| se * (*n as f64).sqrt())
    }

    /// The trajectories the looks need, N = max (z·σ/R)², R² = ε² − A², A of each look by `a_of` (its read's far or
    /// near end; the booked part alone for the prototype's need₀). Infinite where a look's A leaves no room; one at
    /// least.
    pub(crate) fn need(&self, looks: &[Look], a_of: &dyn Fn(&Look) -> f64) -> f64 {
        let q = CONFIDENCE;
        let mut most: f64 = 1.0;
        for l in looks {
            let a = a_of(l);
            let r2 = l.target * l.target - a * a;
            if r2 <= 0.0 {
                return f64::INFINITY;
            }
            if let Some(s) = self.sigma(l) {
                most = most.max((q * s).powi(2) / r2);
            }
        }
        most
    }
}

#[cfg(test)]
mod tests;
