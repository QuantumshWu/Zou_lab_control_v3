//! The protocol bridge to the solver (`motion_solve`): every rb87-full/2 request -- its model carries the scene block
//! (src/full-master-model.ts `MotionModel`), of an atom that moves in 3D or of one held at the focus -- mapped by
//! `motion_atom::Request::from_native` (the one JSON → request mapping and its checks), solved on the CPU, the
//! solution returned in the one result contract (contract §2.2), every checkpoint streamed first, and beside them
//! every stage of the solve's pipeline (`stage`).
//!
//! # Device
//! Only the CPU solver exists (SPEC §0, §9): every solve runs on the CPU; a request names no device and a result none.
//!
//! # Result contract
//! `states`, `timesUs`, `populations`, `populationAccuracy`, `diagnostics`, read by `normalizeDynamicsResult` in
//! src/solver-client.ts; main.rs adds `protocol` and `modelSchema`.
//! - `populations`: the rows P_s = E[held·ρ_s], the probability of being held and in each state -- FINAL §2.6, the
//!   solve's own rows, what its ledger books --, each row projected onto {P ≥ 0, ΣP = 1 − L} (`simplex_of`), so the
//!   states and the loss add up to one; the app shows them as they are. An atom held at the focus has no loss: its
//!   rows sum to one. A request for the long-time means alone has the single t = 0 row, the initial populations.
//! - `populationAccuracy` against the trajectory target (`POPULATION_TARGET`): each sample's total estimated
//!   error, the solve's `estimated_errors` -- the whole account the stop takes, FINAL §2.8 --, grown by its row's
//!   projection, null where it is unread; the samples whose error so grown exceeds the target `beyond`, those unread
//!   `unread`, either making the state partial, with `reason`; the state is the whole run's (FINAL §2.5, §2.8), so an
//!   output where the total T is beyond its target or unread makes it partial as well, its `reason` saying so --
//!   `motion_short`.
//!   The loss is reported, under no target: no sample's error, no state, no `beyond` reads it.
//!   `endErrors`: the last sample's error of each state (`states`, 32) and of the loss (`loss`, the ledger's reported
//!   look) -- that look's whole account, a state's grown by its own change in the projection; null where unread or
//!   without a look (an atom held at the focus has no loss). Reader: the scan's error bars (src/scan.ts `scanEvents`).
//! - `diagnostics`: `engine`, `traceError` -- |ΣP + L − 1| -- and `initialStateError` of the rows before the
//!   projection, `elapsedMs`, `method`, `approximations`: the ledger -- `totals`, `items` (each part's largest share of
//!   its target, `estimate` null where the part is unread: read by the app's table alone), `flagged` (what is beyond
//!   its target, any quantity), `hints` (what the result cannot judge or holds otherwise), `note` --, and on a
//!   checkpoint `estimatedRemainingMs`.
//! - `motion`, of a moving atom alone, read by `readMotionResult` in src/solver-types.ts: per lab axis T and its
//!   statistical interval (null where fewer than two groups read it; the interval for the reference scripts alone,
//!   motion-solve/refs/check.mjs -- the app shows a lab axis's T with no error, under no target), and n̄; T_total and
//!   its total error (null where it has no look or the look is unread); the trap's frequencies; the loss;
//!   `classical`; the momentum and position distributions (an output with no atom held left out of their `samples`);
//!   `photonsPerAtom`, per output the photons emitted per atom since t = 0 on the D2 line (780 nm) and the D1 line
//!   (795 nm), over every atom counted there, a lost one with what it emitted until its loss (motion-solve tally.rs
//!   `Tally::photons`; null where no trajectory is counted; under no target, no error; read by the app's photon
//!   panel, motion-chart.ts `photonSeries`); the trajectories and the run's step. A held atoms' value with no
//!   estimate -- T and T_total with fewer than two atoms held, n̄ with none -- is null with its error, never zero or
//!   the value before (the ledger's hints name those outputs); so are T, T_total, its error and n̄ where T's range
//!   alone gives it (motion-solve `result::withheld`: so few atoms held that T is known only to lie below two thirds of
//!   the trap's depth), no shortfall either (`motion_short`: its look is within its target). No mean velocity or push is given (the user,
//!   2026-12-04: neither is a controlled output). Every output but the loss and the rows describes the atom still
//!   held.
//! - `meanHorizons`, of an atom held at the focus whose request asks the long-time means: one entry per standard T
//!   (100 ms and 1 s), `{horizonUs, status: "time-average", reason, estimatedError, withinTolerance, populations,
//!   densityReal, densityImag}`: the state at T without the laboratory frame's oscillations (`motion_solve::LongMean`),
//!   projected onto the density matrices (`density_of`), the projection's change added to its error before
//!   comparison with `MEAN_TARGET`. With them the
//!   diagnostics `meanMethod`, `meanTraceError` and `meanPositivityError` of the entry the request names
//!   (`options.meanHorizonUs`, 1 s when absent) and `slowestRelaxationUs`, which the reader gates and shows.
//! The ledger's totals (`motion_solve::Totals`) hold the populations' (absolute) and T's (relative to T), each null
//! where no look of its kind has a number. The result's notes (`Solution::notes`: the model's range of validity and
//! the run record's items for the user) follow the ledger's `note`; the run record itself (`Solution::record`) goes
//! to stderr, the lane's log, once per solve -- it is no part of the result.
use motion_atom::{Request, MEAN_HORIZONS_US, STATES};
use motion_core::units::{MOST_TRAJECTORIES, POPULATION_TARGET};
use motion_core::{eigh, Mat, C64};
use motion_solve::{self as engine, Event, LongMean, Message, Round, Solution, Stage, Totals};
use motion_stats::{Distributions, Ledger, Quantity, Total};
use serde_json::{json, Value};
use std::time::Instant;

const ENGINE: &str = "rust-motion";

/// A group of states the populations' accuracy is also taken on: an F manifold, or every excited state.
pub(crate) struct Group {
    pub(crate) name: String,
    pub(crate) indices: Vec<usize>,
}

/// The groups of the 32 state labels `manifold-F-m`: the 8 F manifolds and the excited states together (the solve's,
/// `motion_solve::row_groups`).
pub(crate) fn groups(states: &[String]) -> Result<Vec<Group>, String> {
    for label in states {
        motion_atom::Level::parse(label)?;
    }
    let grouped = motion_solve::row_groups(states);
    let excited = grouped.iter().find(|(name, _)| name == "F:excited").map_or(0, |(_, members)| members.len());
    if grouped.len() != 9 || excited != 24 {
        return Err("Rb87 的态表应有 8 个基态和 24 个激发态，分属全部 8 个 F 流形".into());
    }
    Ok(grouped.into_iter().map(|(name, indices)| Group { name, indices }).collect())
}

/// What every result reports of its rows: the largest |row sum − 1| and the first row's largest deviation from the
/// initial populations. Neither withholds a result: a row's distance from the simplex is booked in that sample's error
/// by the projection (`result`), and the first row is the initial state by construction.
fn row_errors(rows: &[Vec<f64>], initial: &[f64]) -> (f64, f64) {
    let trace = rows.iter().map(|p| (p.iter().sum::<f64>() - 1.).abs()).fold(0_f64, f64::max);
    let initial_error = rows[0].iter().zip(initial).map(|(a, b)| (a - b).abs()).fold(0_f64, f64::max);
    (trace, initial_error)
}

/// The Euclidean projection of real values onto {x ≥ 0, Σx = `mass`} (`mass` ≥ 0; at 0 every value 0): the rows
/// P = E[held·ρ], whose mass is the held share 1 − L.
fn simplex_of(values: &[f64], mass: f64) -> Vec<f64> {
    if mass <= 0. {
        return vec![0.; values.len()];
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let (mut sum, mut threshold) = (0., 0.);
    for (index, &value) in sorted.iter().enumerate() {
        sum += value;
        let candidate = (sum - mass) / (index + 1) as f64;
        if value > candidate {
            threshold = candidate;
        } else {
            break;
        }
    }
    values.iter().map(|x| (x - threshold).max(0.)).collect()
}

/// The largest population difference over the states and the groups.
fn metric(a: &[f64], b: &[f64], groups: &[Vec<usize>]) -> f64 {
    let mut m = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0_f64, f64::max);
    for g in groups {
        m = m.max(g.iter().map(|&i| a[i] - b[i]).sum::<f64>().abs());
    }
    m
}

/// A long-time mean's state projected onto the density matrices: its Hermitian part's eigenvalues projected onto the
/// probability simplex (`simplex_of`), the eigenvectors kept. Returns the density and its smallest eigenvalue's
/// shortfall below zero after the projection (zero by construction, to rounding).
fn density_of(raw: &Mat) -> Result<(Mat, f64), String> {
    let n = raw.rows;
    let mut hermitian = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            hermitian[(i, j)] = (raw[(i, j)] + raw[(j, i)].conj()).scale(0.5);
        }
    }
    let (e, _) = eigh(&hermitian).map_err(|e| format!("长期密度矩阵的本征分解没有收敛（{} 次迭代）", e.iterations))?;
    let kept = simplex_of(&e.values, 1.0);
    let mut density = Mat::zeros(n, n);
    for (k, &p) in kept.iter().enumerate() {
        if p == 0.0 {
            continue;
        }
        for i in 0..n {
            let x = e.vectors[(i, k)].scale(p);
            for j in 0..n {
                density[(i, j)] = density[(i, j)].mul_add(x, e.vectors[(j, k)].conj());
            }
        }
    }
    for i in 0..n {
        for j in i..n {
            let z = if i == j { C64::real(density[(i, i)].re) } else { (density[(i, j)] + density[(j, i)].conj()).scale(0.5) };
            density[(i, j)] = z;
            density[(j, i)] = z.conj();
        }
    }
    let (again, _) = eigh(&density).map_err(|e| format!("长期密度矩阵的本征分解没有收敛（{} 次迭代）", e.iterations))?;
    Ok((density, (-again.values[0]).max(0.0)))
}

/// Absolute population error target for the held atom's long-time means (`MEAN_TOLERANCE` in src/types.ts).
const MEAN_TARGET: f64 = 1e-3;
/// What a long-time mean is, said with its entry.
const MEAN_REASON: &str = "T 时刻的态，快振荡已平均掉";
/// Said after it where its error is beyond the target.
const MEAN_OUTSIDE: &str = "；误差超出目标";

/// The `meanHorizons` entries of a held atom's means and the diagnostics of the one the request names.
fn mean_fields(means: &[LongMean], named: f64, groups: &[Vec<usize>], method: &str) -> Result<(Value, serde_json::Map<String, Value>), String> {
    let mut entries = Vec::new();
    let mut diagnostics = serde_json::Map::new();
    for mean in means {
        let (density, positivity) = density_of(&mean.density)?;
        let populations: Vec<f64> = (0..density.rows).map(|s| density[(s, s)].re).collect();
        let error = mean.error + metric(&mean.populations, &populations, groups);
        let within = error <= MEAN_TARGET;
        entries.push(json!({"horizonUs": mean.time_us, "status": "time-average", "reason": if within { MEAN_REASON.to_string() } else { format!("{MEAN_REASON}{MEAN_OUTSIDE}") },
            "estimatedError": error, "withinTolerance": within, "populations": populations,
            "densityReal": density.data.iter().map(|z| z.re).collect::<Vec<_>>(), "densityImag": density.data.iter().map(|z| z.im).collect::<Vec<_>>()}));
        if mean.time_us == named {
            diagnostics.insert("meanMethod".into(), json!(method));
            diagnostics.insert("meanTraceError".into(), json!((populations.iter().sum::<f64>() - 1.0).abs()));
            diagnostics.insert("meanPositivityError".into(), json!(positivity));
        }
    }
    Ok((json!(entries), diagnostics))
}
const AXES: [&str; 3] = ["x", "y", "z"];

fn per_axis<T: serde::Serialize + Copy>(values: &[[T; 3]]) -> Value {
    json!(AXES.iter().enumerate().map(|(a, name)| (name.to_string(), json!(values.iter().map(|v| v[a]).collect::<Vec<T>>()))).collect::<serde_json::Map<String, Value>>())
}
fn distributions(d: &[Distributions; 3], grid: &str) -> Value {
    json!(AXES.iter().zip(d).map(|(name, x)| (name.to_string(), json!({grid: x.grid, "samples": x.samples, "probabilities": x.probabilities}))).collect::<serde_json::Map<String, Value>>())
}
/// The ledger in the contract's shape, its totals the solution's (`Totals`), its flag and its hints, and its note
/// followed by the result's notes.
fn approximations(ledger: &Ledger, totals: &Totals, notes: &[String]) -> Value {
    // A kind with no total (no look of it has a number) is null, never a stand-in.
    let total = |t: Option<Total>| t.map_or(Value::Null, |t| json!({"error": t.error, "target": t.target}));
    let mut out = json!({"totals": {"population": total(totals.population), "temperature": total(totals.temperature)},
        "items": ledger.items.iter().map(|i| json!({"label": i.label, "estimate": i.estimate, "action": i.action})).collect::<Vec<_>>()});
    if let Some(reason) = &ledger.flagged {
        out["flagged"] = json!(reason);
    }
    if !ledger.hints.is_empty() {
        out["hints"] = json!(ledger.hints);
    }
    // One sentence after another: each ends with its own full stop (a note written without one gets it).
    let note: String = ledger.note.iter().chain(notes).map(|n| if n.ends_with('。') { n.clone() } else { format!("{n}。") }).collect();
    if !note.is_empty() {
        out["note"] = json!(note);
    }
    out
}

/// The result in the one contract; `remaining` marks a streamed checkpoint, with the solve's estimate of the wall time left
/// (ms) where it has one.
fn result(request: &Request, named_mean: f64, initial: &[f64], solution: &Solution, groups: &[Group], remaining: Option<Option<f64>>, started: Instant) -> Result<Value, String> {
    // A request for the means alone has the single t = 0 row, the initial populations.
    let alone = request.times_us.is_empty();
    let (zero, first, none, nothing) = (vec![0.0], vec![initial.to_vec()], vec![0.0], vec![Some(0.0)]);
    let times = if alone { &zero } else { &request.times_us };
    let rows = if alone { &first } else { &solution.populations };
    let loss = if alone { &none } else { &solution.loss_probability };
    let estimated_errors = if alone { &nothing } else { &solution.estimated_errors };
    let moving = request.temperature_uk.is_some();
    if rows.len() != times.len() || rows.iter().any(|row| row.iter().any(|x| !x.is_finite())) {
        return Err("算出的布居不是有限数（每个时刻应有 32 个态的布居）".into());
    }
    if estimated_errors.len() != times.len() || loss.len() != times.len() || estimated_errors.iter().flatten().chain(loss).any(|x| !x.is_finite()) {
        return Err("算出的估计误差或丢失概率不是有限数".into());
    }
    // The trace reads the engine's rows as they are, with the loss (ΣP + L = 1); the initial state's the 32 states alone.
    let whole: Vec<Vec<f64>> = rows.iter().zip(loss).map(|(row, &l)| row.iter().copied().chain([l]).collect()).collect();
    let (trace, initial_error) = row_errors(&whole, initial);
    // Published: each row projected onto {P ≥ 0, ΣP = 1 − L}, the projection's change (over the states and the groups)
    // added to that sample's error; an unread sample's error stays unread.
    let indices: Vec<Vec<usize>> = groups.iter().map(|g| g.indices.clone()).collect();
    let mut errors = estimated_errors.clone();
    let populations: Vec<Vec<f64>> = rows
        .iter()
        .zip(loss)
        .zip(&mut errors)
        .map(|((row, &l), error)| {
            let projected = simplex_of(row, 1.0 - l);
            if let Some(e) = error.as_mut() {
                *e += metric(row, &projected, &indices);
            }
            projected
        })
        .collect();
    let estimated = errors.iter().flatten().fold(0_f64, |a, &b| a.max(b));
    // The state: within where every sample's error -- the whole account, the stop's one number -- is a number within
    // the target; beyond those above it, unread those without one (FINAL §2.8).
    let beyond: Vec<usize> = (0..errors.len()).filter(|&k| errors[k].is_some_and(|e| e > POPULATION_TARGET)).collect();
    let unread: Vec<usize> = (0..errors.len()).filter(|&k| errors[k].is_none()).collect();
    // The whole run's state (FINAL §2.5, §2.8): partial too where the held atoms' quantity under a target -- the total
    // T -- has a look beyond its target or unread; those outputs, their words in the ledger's flag and hints. An output
    // with no T to estimate (fewer than two atoms held) falls short of nothing. The rows and the loss are the samples'
    // above.
    let short = motion_short(&solution.approximations);
    let converged = beyond.is_empty() && unread.is_empty() && short.beyond.is_empty() && short.unread.is_empty();
    let mut result = json!({"states": request.states, "timesUs": times, "populations": populations,
        "diagnostics": {"engine": ENGINE, "traceError": trace, "initialStateError": initial_error, "elapsedMs": started.elapsed().as_secs_f64() * 1000.,
            "method": solution.method, "approximations": approximations(&solution.approximations, &solution.totals, &solution.notes)}});
    if !alone {
        result["populationAccuracy"] = json!({"status": if converged {"estimated-converged"} else {"estimated-partial"}, "requestedTolerance": POPULATION_TARGET,
            "sampleErrors": errors, "estimatedMaximumError": estimated,
            "scope": {"states": STATES, "samples": times.len(), "groups": groups.iter().map(|g| &g.name).collect::<Vec<_>>()}});
        // The end's errors, one a state and the loss's (`endErrors`): each look's whole account at the last sample, a
        // state's grown by its own change in the projection; null where the look is unread or there is none. `groups`:
        // each F manifold's sum, and the excited states', with its own account (the ledger's reported looks, `motion_solve::row_groups`' order),
        // grown by the sum's change in the projection; the loss's its reported look's.
        let last = times.len() - 1;
        let total = |looks: &[motion_stats::Look], q: Quantity| looks.iter().find(|l| l.output == last && l.quantity == q).map(|l| l.account.total()).filter(|e| e.is_finite());
        let reported = |q: Quantity| total(&solution.approximations.reported, q);
        let derived: serde_json::Map<String, Value> = motion_solve::row_groups(&request.states)
            .into_iter()
            .enumerate()
            .map(|(g, (name, members))| {
                let moved = members.iter().map(|&s| populations[last][s] - rows[last][s]).sum::<f64>().abs();
                (name, json!(reported(Quantity::Group(g)).map(|e| e + moved)))
            })
            .collect();
        let of = |q: Quantity| total(solution.approximations.looks(), q);
        if last > 0 {
            let states: Vec<Option<f64>> = (0..STATES).map(|s| of(Quantity::Row(s)).map(|e| e + (populations[last][s] - rows[last][s]).abs())).collect();
            result["populationAccuracy"]["endErrors"] = json!({"states": states, "loss": reported(Quantity::Loss), "groups": derived});
        }
    }
    if !solution.means.is_empty() {
        let (entries, diagnostics) = mean_fields(&solution.means, named_mean, &indices, &solution.method)?;
        result["meanHorizons"] = entries;
        if let Value::Object(target) = &mut result["diagnostics"] {
            target.extend(diagnostics);
        }
        if let Some(slowest) = solution.slowest_relaxation_us.filter(|x| x.is_finite() && *x > 0.0) {
            result["diagnostics"]["slowestRelaxationUs"] = json!(slowest);
        }
    }
    if moving {
        result["motion"] = json!({"axis": "3d", "temperatureUK": per_axis(&solution.temperature_uk),
            "temperatureTotalUK": solution.temperature_total_uk, "temperatureTotalErrorUK": solution.temperature_total_errors_uk,
            "meanOccupation": per_axis(&solution.mean_occupation),
            "trapFrequencyKHz": json!({"x": solution.trap_frequency_khz[0], "y": solution.trap_frequency_khz[1], "z": solution.trap_frequency_khz[2]}),
            "lossProbability": solution.loss_probability, "classical": solution.classical.iter().map(|axes| axes.iter().all(|&inside| inside)).collect::<Vec<bool>>(),
            "momentum": distributions(&solution.velocity, "velocitiesMps"), "position": distributions(&solution.position, "positionsUm"),
            "photonsPerAtom": {"D2": solution.photons_per_atom.iter().map(|p| p.map(|p| p[0])).collect::<Vec<_>>(),
                "D1": solution.photons_per_atom.iter().map(|p| p.map(|p| p[1])).collect::<Vec<_>>()},
            "trajectories": solution.trajectories, "timeStepUs": solution.time_step_us});
    }
    if !alone {
        if !beyond.is_empty() {
            result["populationAccuracy"]["beyond"] = json!(beyond);
        }
        if !unread.is_empty() {
            result["populationAccuracy"]["unread"] = json!(unread);
        }
        if !converged {
            result["populationAccuracy"]["reason"] = json!(reason(times, &errors, &beyond, &unread, &short, solution.trajectories));
        }
    }
    if let Some(remaining) = remaining {
        result["progress"] = json!(true);
        if let Some(ms) = remaining.filter(|ms| ms.is_finite()) {
            result["diagnostics"]["estimatedRemainingMs"] = json!(ms.max(0.));
        }
    }
    Ok(result)
}

/// The outputs, each increasing, where the held atoms' quantity under a target (the total T) is short of it: `beyond`,
/// its look's whole account a number above its target; `unread`, no number (FINAL §2.5 line 92, §2.8: neither is
/// within, none taken as zero). An output with no estimate -- fewer than two atoms held, nothing to estimate
/// (`Look::estimated`) -- is short of nothing: the ledger's hint says so. Reporting alone: the state and the reason.
struct MotionShort {
    beyond: Vec<usize>,
    unread: Vec<usize>,
}
fn motion_short(ledger: &Ledger) -> MotionShort {
    use motion_stats::Quantity;
    let at = |short: &dyn Fn(f64, f64) -> bool| {
        let mut at: Vec<usize> = ledger
            .looks()
            .iter()
            .filter(|l| l.quantity == Quantity::Temperature && l.estimated())
            .filter(|l| short(l.account.total(), l.account.target))
            .map(|l| l.output)
            .collect();
        at.sort_unstable();
        at.dedup();
        at
    };
    MotionShort { beyond: at(&|total, target| total > target), unread: at(&|total, _| !total.is_finite()) }
}

/// Why the result is partial (contract §2.3), each shortfall in its own words: the worst sample beyond the target, by
/// how much and, at the trajectory cap, that no more trajectories were run; the samples whose error is unread; the
/// outputs where the total temperature is beyond its target, and those where its error is unread (`motion_short`;
/// the ledger's flag and hints say which and why).
fn reason(times: &[f64], errors: &[Option<f64>], beyond: &[usize], unread: &[usize], short: &MotionShort, trajectories: u64) -> String {
    let rows_beyond = beyond.iter().copied().max_by(|&a, &b| errors[a].unwrap_or(0.0).total_cmp(&errors[b].unwrap_or(0.0))).map(|k| {
        let ratio = errors[k].unwrap_or(f64::NAN) / POPULATION_TARGET;
        let capped = if trajectories >= MOST_TRAJECTORIES { format!("；轨迹数已到上限 {MOST_TRAJECTORIES}") } else { String::new() };
        format!("t = {} µs 布居误差为目标的 {ratio:.2} 倍{capped}", times[k])
    });
    let outputs = |at: &[usize], words: &str| at.first().map(|&k| format!("{} 个时刻（最早 t = {} µs）{words}", at.len(), times[k]));
    [rows_beyond, outputs(unread, "布居误差读不出"), outputs(&short.beyond, "温度超出目标"), outputs(&short.unread, "温度误差读不出")]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("；")
}

/// A stage of the solve's pipeline (`motion_solve::Stage`, `18_solve.md` §6) in the contract's shape: `step` --
/// "model", "scout", "pilot", "product" -- and `stepUs` the rung τ the scout, the pilot or the product runs
/// at; with a round (`motion_solve::Round`, a stage sent again), `ran`: the step's trajectories so far, and in the
/// product `overTarget`: the stop's number, absent where the ledger has none. Read by `readStage` in src/solver-client.ts for the app's course of a running solve (src/solve-progress.ts)
/// alone: no part of the result, kept nowhere.
fn stage(stage: &Stage, round: Option<Round>) -> Value {
    let (step, tau) = match *stage {
        Stage::Model => ("model", None),
        Stage::Scout { tau, .. } => ("scout", Some(tau)),
        Stage::Pilot { tau, .. } => ("pilot", Some(tau)),
        Stage::Product { tau, .. } => ("product", Some(tau)),
    };
    let mut out = json!({"step": step});
    if let Some(tau) = tau {
        out["stepUs"] = json!(tau);
        if let Some(round) = round {
            out["ran"] = json!(round.ran);
            if let Some(over) = round.over_target {
                out["overTarget"] = json!(over);
            }
        }
    }
    out
}

/// A request -- its whole native line mapped and checked by `motion_atom::Request::from_native` (the complete
/// 32-state model; a moving atom's a trajectory alone on a finite grid, a held atom's with or without its long-time
/// means) -- through the solver: every checkpoint published as it is made, every stage of its pipeline handed to
/// `staged` as it comes (`stage`), the final solution returned.
pub fn solve(line: &Value, publish: &mut dyn FnMut(&Value), staged: &mut dyn FnMut(&Value)) -> Result<Value, String> {
    let started = Instant::now();
    let (request, named) = mapped(line)?;
    solve_request(&request, named, started, publish, staged)
}

/// A native line's request, and the mean the app reads as its own (`options.meanHorizonUs`): one of the standard T,
/// 1 s when absent.
fn mapped(line: &Value) -> Result<(Request, f64), String> {
    let request = Request::from_native(line)?;
    let named = match line.get("options").and_then(|o| o.get("meanHorizonUs")).filter(|v| !v.is_null()) {
        None => MEAN_HORIZONS_US[MEAN_HORIZONS_US.len() - 1],
        Some(v) => v.as_f64().filter(|t| MEAN_HORIZONS_US.contains(t)).ok_or("长期布居的时刻 T 只能是 100 ms 或 1 s")?,
    };
    Ok((request, named))
}

/// A solve's final result in the protocol; its run record, once per solve, to the lane's log (stderr;
/// `20_ownership.md` §3).
fn finished(request: &Request, named: f64, solution: &Solution, started: Instant) -> Result<Value, String> {
    eprintln!("run record: {:?}", solution.record);
    let groups = groups(&request.states)?;
    let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
    result(request, named, &initial, solution, &groups, None, started)
}

/// A batch of requests -- a scan's points, each a native line as `solve` takes one -- through the solver as one
/// batch (`motion_solve::solve_batch`: side by side in the one pool, each point's result that of `solve` on its line
/// alone): `ended` is told each point's final result or its refusal as soon as that point is done, in whatever
/// order they end, with its place in `lines`; `staged` each stage of each point's pipeline; `published` each point's
/// checkpoints as a solve's (`solve_request`) -- a point's formal run sends nothing else for as long as a group of
/// trajectories takes, and the transports end a request that is silent (their deadline: 120 s). A checkpoint that
/// makes no result is that checkpoint lost alone. A line that maps to no request ends at once, the others run.
/// A result's `elapsedMs` counts from the batch's start.
pub fn solve_batch(lines: &[Value], ended: &mut dyn FnMut(usize, Result<Value, String>), staged: &mut dyn FnMut(usize, &Value), published: &mut dyn FnMut(usize, &Value)) {
    let started = Instant::now();
    let (mut places, mut requests, mut names) = (Vec::new(), Vec::new(), Vec::new());
    for (place, line) in lines.iter().enumerate() {
        match mapped(line) {
            Ok((request, named)) => {
                places.push(place);
                requests.push(request);
                names.push(named);
            }
            Err(refusal) => ended(place, Err(refusal)),
        }
    }
    engine::solve_batch(&requests, &mut |point, event| match event {
        Event::Message(Message::Stage(s)) => staged(places[point], &stage(&s, None)),
        Event::Message(Message::Round(s, round)) => staged(places[point], &stage(&s, Some(round))),
        Event::Message(Message::Checkpoint(checkpoint, remaining)) => {
            let request = &requests[point];
            let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
            if let Ok(value) = groups(&request.states).and_then(|groups| result(request, names[point], &initial, &checkpoint, &groups, Some(remaining), started)) {
                published(places[point], &value);
            }
        }
        Event::Ended(solution) => ended(places[point], solution.and_then(|solution| finished(&requests[point], names[point], &solution, started))),
    });
}

/// The solve of a mapped request in the protocol (`solve`): the checkpoints published, the stages handed on, the final
/// result returned.
fn solve_request(request: &Request, named: f64, started: Instant, publish: &mut dyn FnMut(&Value), staged: &mut dyn FnMut(&Value)) -> Result<Value, String> {
    let groups = groups(&request.states)?;
    let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
    // A checkpoint that does not make a result (a defect) is that checkpoint lost alone: the final result is delivered by
    // itself, whatever the checkpoints did, and says so in its ledger's hints (`lost_checkpoints`).
    let mut lost: (usize, Option<String>) = (0, None);
    let mut observe = |message: Message| match message {
        Message::Checkpoint(checkpoint, remaining) => match result(request, named, &initial, &checkpoint, &groups, Some(remaining), started) {
            Ok(value) => publish(&value),
            Err(e) => {
                lost.0 += 1;
                lost.1.get_or_insert(e);
            }
        },
        Message::Stage(s) => staged(&stage(&s, None)),
        Message::Round(s, round) => staged(&stage(&s, Some(round))),
    };
    let solution = engine::solve(request, &mut observe)?;
    let mut value = finished(request, named, &solution, started)?;
    lost_checkpoints(&mut value, lost);
    Ok(value)
}

/// The final result's hint that `lost.0` checkpoints made no result, with the first reason (`lost.1`), among the
/// ledger's hints (reader: the app's details and status line, as every hint, src/app.ts); nothing where none was lost.
fn lost_checkpoints(value: &mut Value, lost: (usize, Option<String>)) {
    let (count, Some(reason)) = lost else { return };
    let hint = format!("{count} 个中间结果没有生成（首个原因：{reason}）");
    let approximations = &mut value["diagnostics"]["approximations"];
    match approximations["hints"].as_array_mut() {
        Some(hints) => hints.push(json!(hint)),
        None => approximations["hints"] = json!([hint]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lost checkpoints are one hint of the final result, after the ledger's own, with their count and first reason;
    /// none lost, no hint.
    #[test]
    fn lost_checkpoints_are_a_hint_of_the_final_result() {
        let mut none = json!({"diagnostics": {"approximations": {"totals": {}}}});
        lost_checkpoints(&mut none, (0, None));
        assert!(none["diagnostics"]["approximations"].get("hints").is_none());
        let mut first = none.clone();
        lost_checkpoints(&mut first, (2, Some("原因".into())));
        let hints = first["diagnostics"]["approximations"]["hints"].as_array().unwrap();
        assert!(hints.len() == 1 && hints[0].as_str().unwrap().starts_with("2 个中间结果没有生成（首个原因：原因）"), "{hints:?}");
        let mut after = json!({"diagnostics": {"approximations": {"hints": ["账的提示"]}}});
        lost_checkpoints(&mut after, (1, Some("原因".into())));
        assert_eq!(after["diagnostics"]["approximations"]["hints"].as_array().unwrap().len(), 2);
        assert_eq!(after["diagnostics"]["approximations"]["hints"][0], json!("账的提示"));
    }

    /// The rows P are projected onto {P ≥ 0, ΣP = 1 − L}: a round-off below zero lifted, the mass the held share
    /// (1 of an atom that cannot be lost); every atom lost, every P 0.
    #[test]
    fn the_rows_are_projected_onto_the_held_share() {
        let row = [0.5, 0.31, -1e-9, 0.0];
        let p = simplex_of(&row, 0.8);
        assert!((p.iter().sum::<f64>() - 0.8).abs() < 1e-15 && p.iter().all(|&x| x >= 0.0), "{p:?}");
        let whole = simplex_of(&row, 1.0);
        assert!((whole.iter().sum::<f64>() - 1.0).abs() < 1e-15 && whole.iter().all(|&x| x >= 0.0), "{whole:?}");
        assert_eq!(simplex_of(&[1e-17, 0.0], 0.0), vec![0.0, 0.0]);
    }

    /// A mean exactly on its 0.1% target is within. The second one's projection pushes the total past the
    /// target even though both readings are well within the trajectory target.
    #[test]
    fn held_mean_target_includes_the_density_projection() {
        let means = [(MEAN_HORIZONS_US[0], 0.0), (MEAN_HORIZONS_US[1], 0.0005)].map(|(time_us, excess)| {
            let mut density = Mat::zeros(STATES, STATES);
            density[(0, 0)] = C64::real(1.0 + excess);
            density[(1, 1)] = C64::real(-excess);
            let populations = (0..STATES).map(|s| density[(s, s)].re).collect();
            LongMean { time_us, populations, density, error: 0.001 }
        });
        let (entries, _) = mean_fields(&means, MEAN_HORIZONS_US[1], &[], "test").unwrap();
        assert_eq!(entries[0]["withinTolerance"], json!(true));
        assert_eq!(entries[1]["withinTolerance"], json!(false));
        assert!(entries[1]["estimatedError"].as_f64().unwrap() < POPULATION_TARGET);
    }

    /// The testing scene two-level-rest with the atom held at the focus (2 µs, 3 outputs, then the means alone)
    /// through the protocol: the one contract without a motion block -- the rows summing to one, row 0 the initial
    /// diagonal, the errors against the trajectory target --; the means alone give the single t = 0 row, no
    /// population accuracy, and one entry per standard T whose density is a density matrix.
    #[test]
    fn a_held_testing_scene_goes_through_the_protocol() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.temperature_uk = None;
        request.times_us = vec![0.0, 1.0, 2.0];
        let named = MEAN_HORIZONS_US[1];
        let mut stages = Vec::new();
        let out = solve_request(&request, named, Instant::now(), &mut |_| panic!("a held atom has no checkpoint"), &mut |v| stages.push(v.clone())).unwrap();
        assert_eq!(stages.iter().map(|s| s["step"].as_str().unwrap()).collect::<Vec<_>>(), vec!["model"]);
        assert!(out.get("motion").is_none() && out.get("meanHorizons").is_none());
        let rows: Vec<Vec<f64>> = out["populations"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().all(|r| (r.iter().sum::<f64>() - 1.0).abs() <= 5e-6 && r.iter().all(|p| (0.0..=1.0).contains(p))));
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        assert_eq!(rows[0], initial);
        assert!(out["diagnostics"]["traceError"].as_f64().unwrap() <= 1e-7 && out["diagnostics"]["initialStateError"].as_f64().unwrap() <= 1e-10);
        let accuracy = &out["populationAccuracy"];
        assert_eq!(accuracy["requestedTolerance"], json!(POPULATION_TARGET));
        assert_eq!(accuracy["status"], json!("estimated-converged"), "{accuracy}");
        assert!(accuracy["estimatedMaximumError"].as_f64().unwrap() < POPULATION_TARGET);
        assert_eq!(out["diagnostics"]["engine"], json!(ENGINE));

        request.times_us = vec![];
        request.mean_horizons_us = MEAN_HORIZONS_US.to_vec();
        let out = solve_request(&request, named, Instant::now(), &mut |_| panic!("a held atom has no checkpoint"), &mut |_| {}).unwrap();
        assert_eq!(out["populations"].as_array().unwrap().len(), 1);
        assert_eq!(out["timesUs"], json!([0.0]));
        assert!(out.get("populationAccuracy").is_none() && out.get("motion").is_none());
        let means = out["meanHorizons"].as_array().unwrap();
        assert_eq!(means.iter().map(|m| m["horizonUs"].as_f64().unwrap()).collect::<Vec<_>>(), MEAN_HORIZONS_US.to_vec());
        for m in means {
            assert_eq!(m["status"], json!("time-average"));
            let p: Vec<f64> = m["populations"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            assert!((p.iter().sum::<f64>() - 1.0).abs() <= 5e-6 && p.iter().all(|x| (0.0..=1.0).contains(x)), "{p:?}");
            assert_eq!(m["withinTolerance"], json!(m["estimatedError"].as_f64().unwrap() <= MEAN_TARGET));
            assert_eq!(m["densityReal"].as_array().unwrap().len(), STATES * STATES);
        }
        let diagnostics = &out["diagnostics"];
        assert!(diagnostics["meanTraceError"].as_f64().unwrap() <= 5e-6 && diagnostics["meanPositivityError"].as_f64().unwrap() <= 1e-4, "{diagnostics}");
        assert!(diagnostics["meanMethod"].is_string());
    }

    /// The protocol end to end on the testing scene two-level-rest (2 µs, 3 outputs): the stages in order with their
    /// steps, the checkpoints marked, the final result in the one contract -- the rows P with the loss summing to one,
    /// row 0 the initial diagonal, the sample errors' largest the estimated maximum, the state the engine's
    /// verdict, the ledger's two totals, the motion block's keys -- no mean velocity, no push --, no device named.
    #[test]
    fn a_testing_scene_goes_through_the_protocol() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let (mut checkpoints, mut stages) = (Vec::new(), Vec::new());
        let out = solve_request(&request, MEAN_HORIZONS_US[1], Instant::now(), &mut |v| checkpoints.push(v.clone()), &mut |v| stages.push(v.clone())).unwrap();
        let steps: Vec<&str> = stages.iter().map(|s| s["step"].as_str().unwrap()).collect();
        assert_eq!(steps.first(), Some(&"model"));
        assert_eq!(steps.last(), Some(&"product"));
        assert!(stages.iter().filter(|s| ["scout", "pilot", "product"].contains(&s["step"].as_str().unwrap())).all(|s| s["stepUs"].as_f64().unwrap() > 0.0));
        assert!(checkpoints.iter().all(|c| c["progress"] == json!(true)));
        assert!(out["progress"].is_null());
        let rows: Vec<Vec<f64>> = out["populations"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
        assert_eq!(rows.len(), 3);
        let loss: Vec<f64> = out["motion"]["lossProbability"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert!(rows.iter().zip(&loss).all(|(r, l)| (r.iter().sum::<f64>() + l - 1.0).abs() <= 5e-6 && r.iter().all(|p| (0.0..=1.0).contains(p))));
        assert!(out["diagnostics"]["initialStateError"].as_f64().unwrap() <= 1e-10);
        let accuracy = &out["populationAccuracy"];
        let errors: Vec<f64> = accuracy["sampleErrors"].as_array().unwrap().iter().filter_map(|x| x.as_f64()).collect();
        assert_eq!(accuracy["estimatedMaximumError"].as_f64().unwrap(), errors.iter().fold(0.0_f64, |a, &b| a.max(b)));
        assert_eq!(accuracy["requestedTolerance"], json!(POPULATION_TARGET));
        assert_eq!(accuracy["status"] == json!("estimated-partial"), accuracy["beyond"].is_array() || accuracy["unread"].is_array());
        let totals = &out["diagnostics"]["approximations"]["totals"];
        assert!(totals["population"]["error"].is_number() && totals["population"]["target"].is_number(), "{totals}");
        assert!(totals["temperature"].is_null() || totals["temperature"]["error"].is_number() && totals["temperature"]["target"].is_number(), "{totals}");
        assert_eq!(totals.as_object().unwrap().len(), 2, "{totals}");
        assert!(out["diagnostics"].get("device").is_none() && out["diagnostics"].get("deviceNote").is_none());
        let motion = out["motion"].as_object().unwrap();
        for key in ["temperatureUK", "temperatureTotalUK", "lossProbability", "classical", "momentum", "position", "photonsPerAtom", "trajectories", "timeStepUs", "trapFrequencyKHz"] {
            assert!(motion.contains_key(key), "{key}");
        }
        for key in ["meanVelocityMps", "meanVelocityErrorMps", "meanVelocityTargetMps", "pushMps2", "pushErrorMps2", "pushTargetMps2"] {
            assert!(!motion.contains_key(key), "{key}");
        }
        assert!(motion["trajectories"].as_u64().unwrap() > 0);
    }

    /// A sample whose error the solve could not read (B3) is delivered unread -- its error null, listed in `unread`, the
    /// state partial with a reason -- and the rest as they are; never a refusal of the whole result.
    #[test]
    fn an_unread_sample_is_delivered_unread() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let groups = groups(&request.states).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        solution.estimated_errors[1] = None;
        let out = result(&request, MEAN_HORIZONS_US[1], &initial, &solution, &groups, None, Instant::now()).unwrap();
        let accuracy = &out["populationAccuracy"];
        assert!(accuracy["sampleErrors"][1].is_null() && accuracy["sampleErrors"][2].is_number());
        assert_eq!(accuracy["unread"], json!([1]));
        assert_eq!(accuracy["status"], json!("estimated-partial"));
        assert!(accuracy["reason"].as_str().unwrap().contains("读不出"));
    }

    /// The state is the whole run's (FINAL §2.5, §2.8): every population sample within, but a look of the total T
    /// unread (or beyond) -- the result partial, its reason naming those outputs, the
    /// population lists empty.
    #[test]
    fn an_unread_motion_look_makes_the_result_partial() {
        use motion_stats::{Look, Quantity};
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let groups = groups(&request.states).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        let within = result(&request, MEAN_HORIZONS_US[1], &initial, &solution, &groups, None, Instant::now()).unwrap();
        assert_eq!(within["populationAccuracy"]["status"], json!("estimated-converged"), "{}", within["populationAccuracy"]);
        // The loss is reported, under no target: no look of the family, its error bar its reported look's.
        assert!(solution.approximations.looks().iter().all(|l| l.quantity != Quantity::Loss));
        assert!(within["populationAccuracy"]["endErrors"]["loss"].is_number(), "{}", within["populationAccuracy"]["endErrors"]);
        let mut looks: Vec<Look> = solution.approximations.looks().to_vec();
        let k = looks.iter().position(|l| l.quantity == Quantity::Temperature && l.output == 2).expect("a total T look at output 2");
        looks[k].account.step = f64::NAN;
        solution.approximations = Ledger::new(looks);
        let out = result(&request, MEAN_HORIZONS_US[1], &initial, &solution, &groups, None, Instant::now()).unwrap();
        let accuracy = &out["populationAccuracy"];
        assert_eq!(accuracy["status"], json!("estimated-partial"));
        assert!(accuracy.get("beyond").is_none() && accuracy.get("unread").is_none(), "{accuracy}");
        assert!(accuracy["reason"].as_str().unwrap().contains("1 个时刻（最早 t = 2 µs）温度误差读不出"), "{accuracy}");
    }

    /// The total T's shortfalls, each said as what it is (2026-12-09): beyond its target, unread -- and an output with
    /// nothing to estimate (fewer than two atoms held: no target) is short of nothing; a result whose atoms are all lost
    /// at its end is no partial one for that. Built from looks alone: nothing is solved.
    #[test]
    fn the_temperatures_shortfalls_are_said_apart_and_no_estimate_is_none_of_them() {
        use motion_stats::{Account, Look, Read};
        let look = |output: usize, total: f64, target: f64| Look {
            output,
            quantity: Quantity::Temperature,
            account: Account { model: total, step: 0.0, statistics: 0.0, target, range: f64::INFINITY },
            read: Read { x: 0.0, se: 0.0, nu: 1.0 },
        };
        let (within, beyond, unread, nothing) = (look(1, 1.0, 2.0), look(2, 3.0, 2.0), look(3, f64::NAN, 2.0), look(4, f64::NAN, f64::NAN));
        let short = motion_short(&Ledger::new(vec![within, beyond, unread, nothing]));
        assert_eq!((short.beyond.as_slice(), short.unread.as_slice()), (&[2][..], &[3][..]));
        let none = motion_short(&Ledger::new(vec![within, nothing]));
        assert!(none.beyond.is_empty() && none.unread.is_empty(), "nothing to estimate is no shortfall");
        let times = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(reason(&times, &[Some(0.0); 5], &[], &[], &short, 88), "1 个时刻（最早 t = 2 µs）温度超出目标；1 个时刻（最早 t = 3 µs）温度误差读不出");
        // The populations' shortfalls, both said: the worst beyond, and the unread ones.
        let errors = [Some(0.0), Some(0.06), None, Some(0.01), Some(0.01)];
        assert_eq!(reason(&times, &errors, &[1], &[2], &none, 88), "t = 1 µs 布居误差为目标的 1.20 倍；1 个时刻（最早 t = 2 µs）布居误差读不出");
    }

    /// A held atoms' quantity with no estimate (fewer than two atoms held) is null in the result with its error --
    /// never zero, never the value before: T, n̄ -- and a kind without a total has a null total; the rest
    /// is delivered, the rows P (always read) among it.
    #[test]
    fn a_value_without_an_estimate_is_null() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let groups = groups(&request.states).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        solution.temperature_uk[2] = [None; 3];
        solution.temperature_total_uk[2] = None;
        solution.temperature_total_errors_uk[2] = None;
        solution.mean_occupation[2] = [None; 3];
        solution.totals.temperature = None;
        let out = result(&request, MEAN_HORIZONS_US[1], &initial, &solution, &groups, None, Instant::now()).unwrap();
        assert!(out["populations"][2].is_array() && out["populations"][1].is_array());
        let motion = &out["motion"];
        for key in ["temperatureUK", "meanOccupation"] {
            assert!(AXES.iter().all(|a| motion[key][a][2].is_null()), "{key}: {}", motion[key]);
        }
        for key in ["temperatureUK", "meanOccupation"] {
            assert!(AXES.iter().all(|a| motion[key][a][1].is_number()), "{key}: {}", motion[key]);
        }
        assert!(motion["temperatureTotalUK"][2].is_null() && motion["temperatureTotalUK"][1].is_number());
        assert!(motion["temperatureTotalErrorUK"][2].is_null());
        assert!(out["diagnostics"]["approximations"]["totals"]["temperature"].is_null());
        assert!(out["diagnostics"]["approximations"]["totals"]["population"]["error"].is_number());
    }
}
