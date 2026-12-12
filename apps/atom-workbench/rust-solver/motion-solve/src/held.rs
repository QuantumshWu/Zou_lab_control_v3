//! The atom held at the focus: the motion's special case without motion (spec `18_solve.md` §8).
//!
//! The same request reading, atom, scene, tweezer fold and model as a moving atom's (`setup::light`,
//! `motion_model::Model`), read at one node: r = 0, κ = 0, with no recoil (the atom's mass taken infinite), for the
//! whole run. What changes is what the motion paid for and the held atom does not need:
//! - **No sampling.** A moving atom's trajectories sample the jump histories because each history moves the atom
//!   differently. Held, every history sees the same node, so the average over them is the Lindblad equation of that
//!   node, computed once (`motion_step::Average`): no trajectory, no statistical error.
//! - **No reduction to the ground states.** The reduction is the price paid for sampling; the ensemble average is
//!   computed once and does not pay it: all 32 states are retained (`Model::build_whole`, the model the moving
//!   atom's model error is read against). What the model still folds or drops is what its one fold rule decides,
//!   booked as it books it.
//! - **The account** of each population at each output: A the model's strict bounds (the dropped beats' distance,
//!   the node's deviation along the populations' path); c the average's own error (the outputs' change between two
//!   consecutive readings, the initial correction, the linear solve, the transient's
//!   collocation and remaining tail, and the reduced decomposition's rounding); S = 0. The sampled
//!   trajectory uses `POPULATION_TARGET`.
//! - **The long-time means** p̄(T) (`Request::mean_horizons_us`): the state at T without the laboratory frame's
//!   oscillations, on the same operators, in the same run. Their numerical estimate includes the
//!   residual check of the harmonic solve. The adapter adds the density projection and compares the
//!   final estimate with the long-time population target.
//!
//! A result is never withheld: an output beyond its target is delivered with its error (the ledger's flag).

use crate::messages::{Outbox, Stage};
use crate::result::{totals, LongMean, RunRecord, Solution};
use crate::setup::light;
use motion_atom::{Request, STATES};
use motion_core::units::{LONGEST_TIME_US, POPULATION_TARGET};
use motion_core::larger;
use motion_model::{Making, Model, Retained};
use motion_stats::{Account, Item, Ledger, Look, Quantity, Read};
use motion_step::Average;
use std::time::Instant;

/// The pipeline of a held atom (module documentation).
pub(crate) fn pipeline(request: &Request, mut outbox: Outbox) -> Result<Solution, String> {
    let started = Instant::now();
    let mut record = RunRecord::default();
    outbox.stage(Stage::Model);
    let (atom, scene, tweezer, w) = light(request)?;
    record.stage_work.push(("场景".into(), w.0));
    record.dipole_residual = atom.dipole_residual;
    record.clusters = atom.clusters.iter().map(|c| c.states.clone()).collect();
    let times = &request.times_us;
    let horizons = &request.mean_horizons_us;
    let end = times.iter().chain(horizons).copied().fold(0.0, larger);
    let all = Retained { states: (0..STATES).collect() };
    // A held model may be reused at any supported output time. Price dropping terms
    // for the full supported interval so that even a cached mean and a longer trajectory
    // use identical operators. The account still reads the bound at each actual time.
    let (model, _) = Model::build_whole(scene, atom, tweezer, all, LONGEST_TIME_US)?;
    let focus = [0.0; 3];
    let node = model.point_node(focus, focus, 0.0, Making::default())?;
    record.stage_times_ms.push(("建模".into(), started.elapsed().as_secs_f64() * 1e3));
    let dropped = &model.structure().dropped_bound;
    record.dropped = Some((dropped.prefix.clone(), dropped.y, dropped.distance(end)));
    record.class_spreads = model.classes().iter().map(|c| c.spread).collect();

    let t1 = Instant::now();
    let mut average = Average::of(&node, model.state_lab_rates(), &model.same_frequency_axes())?;
    let averaged = crate::threads::par(|| average.run(&request.initial_density.data, times, horizons))?;
    record.stage_times_ms.push(("系综平均".into(), t1.elapsed().as_secs_f64() * 1e3));

    // The accounts (module documentation).
    let x_pop = node.deviation()[0];
    let initial: Vec<f64> = (0..STATES).map(|s| request.initial_density[(s, s)].re).collect();
    let mut rows = averaged.rows.clone();
    if let Some(first) = rows.first_mut() {
        *first = initial.clone();
    }
    let mut looks = Vec::new();
    let mut path = vec![0.0; STATES];
    let exact = Read { x: 0.0, se: 0.0, nu: f64::INFINITY };
    for k in 1..rows.len() {
        let c = averaged.changes[k] + averaged.roundings[k];
        for s in 0..STATES {
            path[s] += (rows[k][s] - rows[k - 1][s]).abs();
            let account = Account { model: dropped.distance(times[k]) + x_pop * path[s], step: c, statistics: 0.0, target: POPULATION_TARGET, range: f64::INFINITY };
            looks.push(Look { output: k, quantity: Quantity::Row(s), account, read: exact });
        }
    }
    let mut estimated_errors: Vec<Option<f64>> = vec![Some(0.0); rows.len()];
    for look in &looks {
        let e = &mut estimated_errors[look.output];
        *e = if look.unread() { None } else { e.map(|x| larger(x, look.account.total())) };
    }
    let means: Vec<LongMean> = averaged
        .means
        .iter()
        .map(|m| LongMean { time_us: m.time, populations: m.populations.clone(), density: m.density.clone(), error: m.change + m.rounding + dropped.distance(m.time) + x_pop })
        .collect();
    let most = |part: &dyn Fn(&Account) -> f64| looks.iter().map(|l| part(&l.account) / l.account.target).filter(|x| x.is_finite()).fold(0.0_f64, larger);
    let mut ledger = Ledger::new(looks.clone());
    // The reported quantities (`Quantity::Group`, `crate::row_groups`; no loss here): at the last output each group's sum with the
    // account a row has, formed for the sum -- the deviation on the sum's own path, the step error every member's
    // (a bound: the changes are each row's largest).
    if rows.len() > 1 {
        let last = rows.len() - 1;
        let c = averaged.changes[last] + averaged.roundings[last];
        let sum = |k: usize, members: &[usize]| members.iter().map(|&s| rows[k][s]).sum::<f64>();
        ledger.reported = crate::row_groups(&request.states)
            .iter()
            .enumerate()
            .map(|(g, (_, members))| {
                let path: f64 = (1..=last).map(|k| (sum(k, members) - sum(k - 1, members)).abs()).sum();
                let account = Account { model: dropped.distance(times[last]) + x_pop * path, step: members.len() as f64 * c, statistics: 0.0, target: POPULATION_TARGET, range: f64::INFINITY };
                Look { output: last, quantity: Quantity::Group(g), account, read: exact }
            })
            .collect();
    }
    ledger.items = vec![
        Item { label: "模型误差".into(), estimate: Some(most(&|a| a.model)), action: "32 态；删去与折叠的界".into() },
        Item { label: "数值误差".into(), estimate: Some(most(&|a| a.step)), action: "谐波读数变化、求解残差、瞬态修正与舍入".into() },
        Item { label: "统计误差".into(), estimate: Some(0.0), action: "不抽样".into() },
    ];
    ledger.flag(&|q| match q {
        Quantity::Row(_) => "布居",
        Quantity::Loss => "丢失",
        Quantity::Temperature => "总温度",
        Quantity::Group(_) => "布居之和",
    });
    let method = format!(
        "原子固定在焦点；32 态系综平均；谐波子空间 {} 维，{} 个拍频分量，{} 次读数{}",
        averaged.columns,
        averaged.harmonics,
        averaged.passes,
        if averaged.invariant { "，子空间已封闭" } else { "" }
    );
    let notes = vec![
        "其余光按旋转波近似，反转项未记账".to_string(),
        format!("偶极基拟合残差 {:.1e}", record.dipole_residual),
        format!("删去的拍：{} 个，界 D = {:.3e}", dropped.prefix.len(), dropped.distance(end)),
    ];
    record.stage_times_ms.push(("合计".into(), started.elapsed().as_secs_f64() * 1e3));
    let n = rows.len();
    Ok(Solution {
        populations: rows,
        estimated_errors,
        temperature_uk: Vec::new(),
        temperature_total_uk: Vec::new(),
        temperature_total_errors_uk: Vec::new(),
        mean_occupation: Vec::new(),
        trap_frequency_khz: [0.0; 3],
        loss_probability: vec![0.0; n],
        photons_per_atom: Vec::new(),
        velocity: Default::default(),
        position: Default::default(),
        classical: Vec::new(),
        trajectories: 0,
        time_step_us: 0.0,
        method,
        beyond: ledger.beyond(),
        totals: totals(ledger.looks(), &[]),
        approximations: ledger,
        notes,
        record,
        means,
        slowest_relaxation_us: averaged.slowest.map(|rate| 1.0 / rate),
    })
}

#[cfg(test)]
mod tests;
