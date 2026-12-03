//! The level clusters (spec `11_atom_scene.md` §2.1; the parent module's # The level clusters).

use motion_core::smaller;
use super::{from_fn, largest_singular, lines, Cluster};
use crate::request::{frequency_of, Level, Request, GROUND, STATES};
use motion_core::units::{rounding, POPULATION_TARGET};
use motion_core::{Mat, Work, COMPLEX, C64};
use std::f64::consts::TAU;

/// The level clusters of the excited states (the parent module's # The level clusters), and every pair of clusters'
/// cross share within a line (indices into the clusters, i < j; pairs of no coupling left out): the tests' measurement,
/// read by nothing else and persisted nowhere. Per line, the groups start as H0's degenerate subspaces (within the
/// rounding γ₄ of the energies) and the two of the largest cross share are joined while it is above the population
/// target. Work: per pair of groups and carrier the products and σ_max's decompositions, counted as they run.
pub(crate) fn clusters(request: &Request, states: &[Level], energy: &[f64]) -> Result<(Vec<Cluster>, Vec<(usize, usize, f64)>, Work), String> {
    let mut work = Work(0.0);
    let axes: Vec<f64> = request.frequencies_mhz.iter().map(|f| TAU * f).collect();
    let width: Vec<f64> = (0..STATES).map(|s| (0..3).map(|a| (0..GROUND).map(|g| request.emission[a][(g, s)].norm_sqr()).sum::<f64>()).sum()).collect();
    // The carriers: the beams other than the tweezer by frequency, the tweezer's co-rotating coupling, its
    // counter-rotating one; each its beams' couplings (excited ← ground, at the focus: every beam's amplitude at its
    // largest) and its frequency at rest.
    let tw = request.trap_beam;
    let mut carriers: Vec<(Option<Vec<i32>>, f64, Vec<&Mat>)> = Vec::new();
    for (l, b) in request.beams.iter().enumerate() {
        let key = if l == tw { None } else { Some(b.frequency_index.clone()) };
        match carriers.iter_mut().find(|c| c.0.is_some() && c.0 == key) {
            Some(c) => c.2.push(&b.coupling),
            None => carriers.push((key, frequency_of(&axes, &b.frequency_index), vec![&b.coupling])),
        }
    }
    let tweezer = frequency_of(&axes, &request.beams[tw].frequency_index);
    carriers.push((None, -(tweezer + 2.0 * axes[axes.len() - 1]), vec![&request.beams[tw].counter_coupling]));
    // The share of B a state of A's span takes at second order: per carrier and pair of its beams (l, l′),
    // M_ts = Σ_g X_l[t, g] X_l′[s, g]* / max(Ω, |E_s − E_g − f + iΓ_s/2|) / (E_s − E_t), t ∈ B, s ∈ A,
    // Ω = Σ_l σ_max(X_l on (A ∪ B) × the ground states); the share (Σ σ_max(M))².
    let share = |a: &[usize], b: &[usize], work: &mut Work| -> Result<f64, String> {
        let union: Vec<usize> = a.iter().chain(b).copied().collect();
        let mut total = 0.0;
        for (_, f, beams) in &carriers {
            let mut omega = 0.0;
            for x in beams {
                let (sigma, w) = largest_singular(&from_fn(union.len(), GROUND, |i, g| x[(union[i], g)]))?;
                *work += w;
                omega += sigma;
            }
            if omega == 0.0 {
                continue;
            }
            for xl in beams {
                for xm in beams {
                    let m = from_fn(b.len(), a.len(), |i, j| {
                        let (t, s) = (b[i], a[j]);
                        let k = (0..GROUND).fold(C64::ZERO, |sum, g| sum + xl[(t, g)] * xm[(s, g)].conj() * (1.0 / omega.max(C64::new(energy[s] - energy[g] - f, 0.5 * width[s]).abs())));
                        k * (1.0 / (energy[s] - energy[t]))
                    });
                    *work += Work((a.len() * b.len() * GROUND) as f64 * COMPLEX);
                    let (sigma, w) = largest_singular(&m)?;
                    *work += w;
                    total += sigma;
                }
            }
        }
        Ok(total * total)
    };
    let cross = |a: &[usize], b: &[usize], work: &mut Work| -> Result<f64, String> { Ok(share(a, b, work)?.max(share(b, a, work)?)) };
    let mut out: Vec<Cluster> = Vec::new();
    let mut shares = Vec::new();
    for (manifold, line) in lines(states) {
        // The degenerate subspaces first (within the rounding of the energies), one group each.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for &s in &line {
            let degenerate = |t: usize| (energy[s] - energy[t]).abs() <= rounding(4) * energy[s].abs().max(energy[t].abs());
            let joined: Vec<usize> = (0..groups.len()).filter(|&i| groups[i].iter().any(|&t| degenerate(t))).collect();
            let mut group = vec![s];
            for &i in joined.iter().rev() {
                group.extend(groups.remove(i));
            }
            groups.push(group);
        }
        // Join the two groups of the largest cross share while it is above the population target.
        let n = groups.len();
        let mut table = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i + 1..n {
                table[i][j] = cross(&groups[i], &groups[j], &mut work)?;
            }
        }
        loop {
            let mut most = (0.0, 0, 0);
            for i in 0..groups.len() {
                for j in i + 1..groups.len() {
                    if table[i][j] > most.0 {
                        most = (table[i][j], i, j);
                    }
                }
            }
            if !(most.0 > POPULATION_TARGET) {
                break;
            }
            let (i, j) = (most.1, most.2);
            let joined = groups.remove(j);
            groups[i].extend(joined);
            table.remove(j);
            for row in table.iter_mut() {
                row.remove(j);
            }
            for k in (0..groups.len()).filter(|&k| k != i) {
                let x = cross(&groups[i], &groups[k], &mut work)?;
                table[i.min(k)][i.max(k)] = x;
            }
        }
        let lowest = |g: &[usize]| g.iter().map(|&s| energy[s]).fold(f64::INFINITY, smaller);
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_by(|&x, &y| lowest(&groups[x]).total_cmp(&lowest(&groups[y])));
        let first = out.len();
        for (place, &g) in order.iter().enumerate() {
            let mut group = groups[g].clone();
            group.sort_unstable();
            out.push(Cluster { states: group, line: manifold });
            for (other, &h) in order.iter().enumerate().skip(place + 1) {
                let x = table[g.min(h)][g.max(h)];
                if x > 0.0 {
                    shares.push((first + place, first + other, x));
                }
            }
        }
    }
    Ok((out, shares, work))
}
