//! The landings along one path, every model at the same node (spec `16_refold_paths.md` §12; `17_select.md` §2.3):
//! each window's landing time drawn uniformly in the window by the `Landing(window)` stream of the walk; the landing
//! node the one nearest it where every model is separated (a drawn node where one fell back to the whole sector
//! moves along the path to the nearest such node); per model ρ_L = Σ_c L_cρL_c†/λ there, n_opt by
//! `Landing::at`, and the white diffusion D_a = Σ_c b_c,a²·λ_c·n_opt (the directed kicks' extra variance by the
//! excess photons, at the drawn point's rate, so the window's ∫rate·Q dt is unbiased). Q's error: the first order
//! along the path |δn| (n's slope to the next such node times the distance from the node to the drawn time) and the
//! dual's k/k+1 error, carried to D alike.

use super::frame::{slow_with, Base};
use super::lab;
use super::Path;
use crate::landing::Landing;
use motion_model::riccati;
use motion_core::units::SEED;
use motion_core::{Mat, Purpose, Stream, Vec3, Work, C64};

/// One model's visited node as the landing reads it.
#[derive(Clone, Debug)]
pub(crate) struct NodeState {
    pub t: f64,
    pub separated: bool,
    /// The lab density there (trace one).
    pub rho: Mat,
}

/// One model's walk on a path as the landing reads it: its slow set's size, and its visited nodes.
pub(crate) struct Walk<'a> {
    /// The node's base at (t, r, κ) on the model (`frame::base`).
    pub make: Box<dyn Fn(f64, Vec3, Vec3) -> Result<(Base, Work), String> + 'a>,
    pub k: usize,
    /// The path's count of maps (`frame::slow_with`).
    pub maps: usize,
    pub nodes: Vec<NodeState>,
}

/// n_opt, its dual error and the kicks' Σ_c b_c,a²·λ_c at one node of one model; none where the node does not
/// separate or nothing scatters. Work: the node's, the landing's, counted.
fn at(walk: &Walk<'_>, node: (f64, Vec3, Vec3), rho: &Mat) -> (Option<(f64, f64, Vec3)>, Work) {
    let Ok((b, mut work)) = (walk.make)(node.0, node.1, node.2) else { return (None, Work::default()) };
    let (s, w) = slow_with(&b, walk.k, Some(walk.maps));
    work += w;
    let Some(s) = s else { return (None, work) };
    let n = rho.rows;
    let mut landed = Mat::zeros(n, n);
    let mut rate = 0.0;
    let mut kicks = [0.0; 3];
    for j in &b.lab.jumps {
        let (kick, lambda, w) = lab::kick(j, rho);
        work += w;
        let (lr, w1) = Mat::mul(&j.value, rho);
        let (lrl, w2) = Mat::mul(&lr, &j.value.adjoint());
        work += w1 + w2;
        work += landed.add_scaled(C64::ONE, &lrl);
        rate += lambda;
        for a in 0..3 {
            kicks[a] += kick[a] * kick[a] * lambda;
        }
    }
    if rate <= 0.0 {
        return (None, work);
    }
    for x in landed.data.iter_mut() {
        *x = x.scale(1.0 / rate);
    }
    let Some(mut full) = s.fold.full else { return (None, work) };
    // The landing reads the fast fibre: the dual made here (PLAN_FINAL §3.7 落点).
    match riccati::dual(&mut full) {
        Ok(w) => work += w,
        Err(_) => return (None, work),
    }
    let Ok((l, w)) = Landing::at(&b.sector, &full, &landed) else { return (None, work) };
    (Some((l.excess, l.error, kicks)), work + w)
}

/// A model's visited node at t.
fn state<'w>(w: &'w Walk<'_>, t: f64) -> Option<&'w NodeState> {
    w.nodes.iter().find(|s| s.t == t)
}

/// Per model and window the landing's white diffusion and its error (1/µm²/µs per axis), none where no node of the
/// window separates in every model. Work: two nodes' and landings' per model and window, counted.
pub(crate) fn diffusions(path: &Path, windows: &[(f64, f64)], walks: &[Walk<'_>]) -> (Vec<Vec<Option<(Vec3, Vec3)>>>, Work) {
    let mut work = Work::default();
    let mut out = vec![vec![None; windows.len()]; walks.len()];
    for (wi, &win) in windows.iter().enumerate() {
        let mut stream = Stream::new(SEED, Purpose::Landing(wi as u64), path.walk);
        let drawn = path.start + win.0 + (win.1 - win.0) * stream.uniform();
        let mut nodes: Vec<(f64, Vec3, Vec3)> = path
            .nodes
            .iter()
            .copied()
            .filter(|n| n.0 - path.start >= win.0 && n.0 - path.start <= win.1)
            .filter(|n| walks.iter().all(|w| state(w, n.0).is_some_and(|s| s.separated)))
            .collect();
        nodes.sort_by(|a, b| (a.0 - drawn).abs().total_cmp(&(b.0 - drawn).abs()).then(a.0.total_cmp(&b.0)));
        let Some(&first) = nodes.first() else { continue };
        let second = nodes.get(1).copied();
        for (m, w) in walks.iter().enumerate() {
            let rho0 = &state(w, first.0).expect("a separated node").rho;
            let (l0, wk) = at(w, first, rho0);
            work += wk;
            let Some((n0, err, kicks)) = l0 else { continue };
            let slope = match second {
                Some(nb) => {
                    let (l1, wk) = at(w, nb, &state(w, nb.0).expect("a separated node").rho);
                    work += wk;
                    l1.map_or(0.0, |(n1, _, _)| (n1 - n0) / (nb.0 - first.0))
                }
                None => 0.0,
            };
            let q_error = (slope * (drawn - first.0)).abs() + err;
            out[m][wi] = Some((kicks.map(|k| k * n0), kicks.map(|k| k * q_error)));
        }
    }
    (out, work)
}

#[cfg(test)]
mod tests;
