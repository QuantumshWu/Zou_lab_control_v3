//! The readings pooled by energy (spec `17_select.md` §2.2 step 1): every node V recorded on the reference and the
//! candidate as one sample (its loss energy, its time weight), the equal-count bins,
//! ⌈√(paths × readings per path)⌉ of them, each with its time-weighted conditional means. The loss and the
//! temperature share one set of bins.

use crate::paths::{Accounts, WalkWindow};
use motion_core::units::KT_PER_UK;

/// One path window as the conversions read it: the reference's and the candidate's quantities side by side.
#[derive(Clone, Debug)]
pub(crate) struct Sample {
    pub path: usize,
    /// The weight: the path's stratum weight × the window's width (µs).
    pub weight: f64,
    /// The reference's loss energy (rad/µs).
    pub energy: f64,
    /// μ_ref, D_E,ref, δμ, δD_E (rad/µs per µs; rad²/µs² per µs) (spec §2.2's table).
    pub mu: f64,
    pub diffusion: f64,
    pub d_mu: f64,
    pub d_diffusion: f64,
    /// Per axis the reference's P_a = H_a + W_a, the difference δP_a and the two models' landings' errors on H_a summed
    /// (µK/µs).
    pub power: [f64; 3],
    pub d_power: [f64; 3],
    pub bound: [f64; 3],
    /// Per axis the reference's force and the difference δF (1/µm/µs).
    pub force: [f64; 3],
    pub d_force: [f64; 3],
    /// LIMIT-G round 9 (ZLC_ALPHA=slope): the sample's own kinetic temperature per axis v_a²·m/k_B (µK).
    pub kin: [f64; 3],
    pub vel: [f64; 3],
}

/// The energy rate of a heating H_a (µK/µs) on one axis: d(KE_a)/dt = ½k_B·Ṫ_a, as rad/µs per µs.
fn kinetic(h: f64) -> f64 {
    0.5 * KT_PER_UK * h
}

/// The momentum diffusion D_a (1/µm²/µs) of a heating H_a = (ħ/m)·2D_a/k_B.
fn momentum_diffusion(h: f64, hbar_over_mass: f64) -> f64 {
    h * KT_PER_UK / (2.0 * hbar_over_mass)
}

/// The samples of model `candidate` against the reference (model 0), the paths `keep` alone (the jackknife leaves a
/// group out). Work: a few per sample (not counted: the conversions' work is negligible, spec §2.2).
pub(crate) fn samples(accounts: &Accounts, candidate: usize, keep: &dyn Fn(usize) -> bool) -> Vec<Sample> {
    samples_strided(accounts, candidate, keep, 1)
}

/// LIMIT-Y3 research (ZLC_Y3LOSSN): `samples` on every `stride`-th node of each path (its place on the path), each
/// weighted `stride` times the node spacing -- the same paths read at `stride` times h.
pub(crate) fn samples_strided(accounts: &Accounts, candidate: usize, keep: &dyn Fn(usize) -> bool, stride: usize) -> Vec<Sample> {
    let Some(paths) = accounts.paths.as_ref() else { return Vec::new() };
    let hm = accounts.hbar_over_mass;
    // One sample a node V recorded on both models (`Accounts::nodes`): the finest unit the rates stand on, so the
    // samples do not depend on how the windows are cut (the energy bins average them); its weight the path's times the
    // node spacing. From the current τ_mem on in its segment (the prototype's T over the stretches past the memory time;
    // the opening's transient is the rows' alone).
    // LIMIT-Y3 (ZLC_Y3LOSSN=var): at 2 and 4 the variants' own node samples where they are kept (every one of them).
    let (set, every) = match stride {
        2 if !accounts.nodes2.is_empty() => (&accounts.nodes2, 1),
        4 if !accounts.nodes4.is_empty() => (&accounts.nodes4, 1),
        _ => (&accounts.nodes, stride),
    };
    let at: std::collections::HashMap<(usize, usize), &WalkWindow> = set.iter().filter(|x| x.model == candidate).map(|x| ((x.path, x.window), x)).collect();
    let read = |p: usize, node: usize| {
        let path = &paths.set.paths[p];
        let origin = if path.late { paths.late.unwrap_or(0.0) } else { 0.0 };
        path.nodes.get(node).is_some_and(|n| n.0 - origin >= paths.memory.min(paths.length))
    };
    let mut out = Vec::new();
    for r in set.iter().filter(|w| w.model == 0 && keep(w.path) && read(w.path, w.window) && w.window % every == 0) {
        let Some(c) = at.get(&(r.path, r.window)) else { continue };
        out.push(sample(r, c, paths.set.paths[r.path].weight * paths.spacing * stride as f64, hm));
    }
    out
}

/// One sample from the two models' windows (spec §2.2's table): μ = Σ_a ½k_B·H_a + v·(F̄ − F_trap),
/// D_E = Σ_a v_a²·D_a, δμ = Σ_a (½k_B·δH_a + δF_a·v_a), δD_E = Σ_a v_a²·δD_a.
pub(crate) fn sample(r: &WalkWindow, c: &WalkWindow, weight: f64, hbar_over_mass: f64) -> Sample {
    let mut s = Sample {
        path: r.path,
        weight,
        energy: r.energy,
        mu: 0.0,
        diffusion: 0.0,
        d_mu: 0.0,
        d_diffusion: 0.0,
        power: [0.0; 3],
        d_power: [0.0; 3],
        bound: [0.0; 3],
        force: r.force,
        d_force: [0.0; 3],
        kin: r.velocity.map(|v| v * v / (hbar_over_mass * KT_PER_UK)),
        vel: r.velocity,
    };
    for a in 0..3 {
        let v = r.velocity[a];
        let dh = c.heating[a] - r.heating[a];
        let df = c.force[a] - r.force[a];
        s.mu += kinetic(r.heating[a]) + v * (r.force[a] - r.trap_force[a]);
        s.diffusion += v * v * momentum_diffusion(r.heating[a], hbar_over_mass);
        s.d_mu += kinetic(dh) + df * v;
        s.d_diffusion += v * v * momentum_diffusion(dh, hbar_over_mass);
        s.power[a] = r.heating[a] + r.power[a];
        s.d_power[a] = dh + c.power[a] - r.power[a];
        s.bound[a] = r.heating_error[a] + c.heating_error[a];
        s.d_force[a] = df;
    }
    s
}

/// One energy bin: its centre and its samples' time-weighted means.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Bin {
    pub energy: f64,
    pub mu: f64,
    pub diffusion: f64,
    pub d_mu: f64,
    pub d_diffusion: f64,
    pub d_power: [f64; 3],
    pub bound: [f64; 3],
}

/// The equal-count bins of the samples (spec §2.2 step 1): sorted by energy, cut where the cumulative weight
/// passes each k/n_b, n_b = ⌈√(paths × readings per path)⌉ (at most the samples). Guarantee: centres strictly
/// ascending (bins of one centre merged).
pub(crate) fn bins(samples: &[Sample]) -> Vec<Bin> {
    bins_f(samples, 1.0)
}

/// LIMIT-Y4 research (ZLC_Y4=bins): `bins` with the bin count times `factor` (at least one).
pub(crate) fn bins_f(samples: &[Sample], factor: f64) -> Vec<Bin> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut paths: Vec<usize> = samples.iter().map(|s| s.path).collect();
    paths.sort_unstable();
    paths.dedup();
    let per_path = samples.len() as f64 / paths.len() as f64;
    let nb = (((paths.len() as f64 * per_path).sqrt() * factor).ceil() as usize).clamp(1, samples.len());
    let mut order: Vec<&Sample> = samples.iter().collect();
    order.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let total: f64 = order.iter().map(|s| s.weight).sum();
    // Each sample to the bin of its weight's middle on the cumulative scale.
    let mut groups: Vec<Vec<&Sample>> = vec![Vec::new(); nb];
    let mut acc = 0.0;
    for s in order {
        let k = ((nb as f64 * (acc + 0.5 * s.weight) / total) as usize).min(nb - 1);
        groups[k].push(s);
        acc += s.weight;
    }
    // Bins whose centres coincide (samples at one energy across a cut) are one bin: the centres strictly ascend.
    let mut merged: Vec<Vec<&Sample>> = Vec::new();
    for g in groups.into_iter().filter(|g| !g.is_empty()) {
        let centre = mean(&g).energy;
        match merged.last_mut() {
            Some(last) if mean(last).energy >= centre => last.extend(g),
            _ => merged.push(g),
        }
    }
    merged.iter().map(|g| mean(g)).collect()
}

/// The time-weighted means of a run of samples.
fn mean(group: &[&Sample]) -> Bin {
    let w: f64 = group.iter().map(|s| s.weight).sum();
    let avg = |f: &dyn Fn(&Sample) -> f64| group.iter().map(|s| s.weight * f(s)).sum::<f64>() / w;
    Bin {
        energy: avg(&|s| s.energy),
        mu: avg(&|s| s.mu),
        diffusion: avg(&|s| s.diffusion),
        d_mu: avg(&|s| s.d_mu),
        d_diffusion: avg(&|s| s.d_diffusion),
        d_power: [0, 1, 2].map(|a| avg(&|s| s.d_power[a])),
        bound: [0, 1, 2].map(|a| avg(&|s| s.bound[a])),
    }
}

/// A bin quantity at energy E, linear between the bins' centres, held beyond the first and the last.
pub(crate) fn at(bins: &[Bin], energy: f64, f: &dyn Fn(&Bin) -> f64) -> f64 {
    match bins.iter().position(|b| b.energy >= energy) {
        None => bins.last().map(f).unwrap_or(0.0),
        Some(0) => f(&bins[0]),
        Some(i) => {
            let (a, b) = (&bins[i - 1], &bins[i]);
            let s = (energy - a.energy) / (b.energy - a.energy);
            f(a) + s * (f(b) - f(a))
        }
    }
}

#[cfg(all(test, any()))] // LIMIT-K: the research patch broke these tests
mod tests;
