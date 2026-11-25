//! Candidates and their nomination (spec `17_select.md` §1; owner of "提名、代理、结构链", `20_ownership.md` §1).
//!
//! - The explicit set is a union of clusters (`11_atom_scene.md` §2.1). G is the all-ground model, every excited
//!   state folded.
//! - **The proxy**: c_cluster = Γ·tr_cluster(n_e^ref − n_e^G), free, for the order alone, its sign not read; an
//!   instantaneous term only -- A is dominated by the state term, the units' contributions do not add.
//! - **The order**: clusters by |proxy| descending, read on the paths; the nominations its prefixes, cumulative
//!   candidates: G, G + the first cluster, G + the first two, …
//! - **The structural chain**: where G runs away at every scout start (scattering beyond any state of the atom,
//!   `14_step.md` §8) the paths do not get past their starts; the scout runs on the chain's next model, and so on up,
//!   the top one folding nothing. The choice is then made on that scout among the chain's models above it.
//!   (`02_pipeline.md` step 4 assigns the chain to `motion-model::structure`; `17_select.md` §1 publishes it here.)

use crate::paths::Accounts;
use motion_atom::{Atom, Cluster, GROUND};
use motion_model::Retained;

/// A candidate model (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub p: Retained,
    /// The clusters it holds explicit (indices into `Atom::clusters`).
    pub clusters: Vec<usize>,
    /// Its last cluster's |proxy| (1/µs), the order's key; 0 for G.
    pub proxy: f64,
}

/// The structural chain: G first, then each next model up, the last folding nothing (spec §1).
#[derive(Clone, Debug, PartialEq)]
pub struct Chain {
    pub models: Vec<Retained>,
}

/// The retained states of G with the clusters `clusters`: every ground state and the clusters' states, ascending.
pub(crate) fn retained(clusters: &[Cluster], picked: &[usize]) -> Retained {
    let mut states: Vec<usize> = (0..GROUND).collect();
    for &c in picked {
        states.extend(clusters[c].states.iter().copied());
    }
    states.sort_unstable();
    states.dedup();
    Retained { states }
}

impl Chain {
    /// The structural chain of the atom (spec §1): G, then G with the clusters added one at a time in the atom's
    /// order (`Atom::clusters`; before any scout there is no reading to order them by), the last holding every state.
    /// Guarantee: G first, every model's P a superset of the one before, the last all 32 states. Work: none counted.
    pub fn of(atom: &Atom) -> Chain {
        chain_of(&atom.clusters, atom.states.len())
    }
}

/// `Chain::of` on the clusters and the number of states.
pub(crate) fn chain_of(clusters: &[Cluster], states: usize) -> Chain {
    {
        let mut models = vec![retained(clusters, &[])];
        let all: Vec<usize> = (0..clusters.len()).collect();
        for k in 1..=all.len() {
            let r = retained(clusters, &all[..k]);
            if models.last() != Some(&r) {
                models.push(r);
            }
        }
        let top = Retained { states: (0..states).collect() };
        if models.last() != Some(&top) {
            models.push(top);
        }
        Chain { models }
    }
}

/// Γ_e = Σ_a Σ_g |C_a[g, e]|² of every state (1/µs; zero for the ground states).
pub(crate) fn decays(atom: &Atom) -> Vec<f64> {
    let n = atom.states.len();
    let mut gamma = vec![0.0; n];
    for c in &atom.emission {
        for g in 0..c.rows {
            for (e, v) in gamma.iter_mut().enumerate().take(c.cols) {
                let x = c[(g, e)];
                *v += x.re * x.re + x.im * x.im;
            }
        }
    }
    gamma.truncate(n);
    gamma
}

/// Every cluster's proxy c = Σ_{e∈cluster} Γ_e·(n_e^ref − n_e^G), the paths' weighted mean over their windows
/// (spec §1). Precondition: `accounts` of the reference (model 0) and G (model 1). Work: per window and state one
/// multiply-add.
pub(crate) fn proxies(accounts: &Accounts, clusters: &[Cluster], gamma: &[f64]) -> Vec<f64> {
    let weight = |path: usize| accounts.paths.as_ref().map(|p| p.set.paths[path].weight).unwrap_or(1.0);
    let mut proxy = vec![0.0; clusters.len()];
    let mut total = 0.0;
    for r in accounts.walks.iter().filter(|w| w.model == 0) {
        let Some(g) = accounts.walks.iter().find(|w| w.model == 1 && w.path == r.path && w.window == r.window) else { continue };
        let wgt = weight(r.path);
        total += wgt;
        for (c, cl) in clusters.iter().enumerate() {
            for &e in &cl.states {
                let (a, b) = (r.rows.get(e).copied().unwrap_or(0.0), g.rows.get(e).copied().unwrap_or(0.0));
                proxy[c] += wgt * gamma[e] * (a - b);
            }
        }
    }
    if total > 0.0 {
        for p in proxy.iter_mut() {
            *p /= total;
        }
    }
    proxy
}

/// The nominations in order, the cumulative prefixes by |proxy| descending (spec §1). Owner: "提名、代理".
/// Precondition: `accounts` the reference (model 0) and G (model 1) on the scout's paths. Guarantee: G first; ties
/// in |proxy| by the cluster's index. Work: the proxies', counted as none (a few per window).
pub fn nominate(accounts: &Accounts, atom: &Atom) -> Vec<Candidate> {
    nominate_of(accounts, &atom.clusters, &decays(atom))
}

/// `nominate` on the clusters and every state's decay Γ_e.
pub(crate) fn nominate_of(accounts: &Accounts, clusters: &[Cluster], gamma: &[f64]) -> Vec<Candidate> {
    let proxy = proxies(accounts, clusters, gamma);
    let mut order: Vec<usize> = (0..proxy.len()).collect();
    order.sort_by(|&a, &b| proxy[b].abs().total_cmp(&proxy[a].abs()).then(a.cmp(&b)));
    let mut out = vec![Candidate { p: retained(clusters, &[]), clusters: Vec::new(), proxy: 0.0 }];
    for k in 1..=order.len() {
        let picked = order[..k].to_vec();
        out.push(Candidate { p: retained(clusters, &picked), clusters: picked, proxy: proxy[order[k - 1]].abs() });
    }
    out
}

#[cfg(test)]
mod tests;
