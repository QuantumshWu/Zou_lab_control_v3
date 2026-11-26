//! The landings along one path, every model at the same node (spec `16_refold_paths.md` §12; `17_select.md` §2.3):
//! each window's landing time drawn uniformly in the window by the `Landing(window)` stream of the walk, before the
//! scan; the node nearest it and the next one marked for the dual (F10) and read by every model's value variant as it
//! passes (`scan::landed`). Where a model fell back to the whole sector at the drawn node, the landing takes the
//! nearest node of the window where every model is separated, and only then are nodes made again for it (their count
//! neither counted nor recorded, §12). Per model ρ_L = Σ_c L_cρL_c†/λ there, n_opt by `Landing::at`, and the white
//! diffusion D_a = Σ_c b_c,a²·λ_c·n_opt (the directed kicks' extra variance by the excess photons, at the drawn point's
//! rate, so the window's ∫rate·Q dt is unbiased). Q's error: the first order along the path |δn| (n's slope to the
//! next node times the distance from the node to the drawn time) and the dual's k/k+1 error, carried to D alike.

use super::scan::{landed, Landed};
use super::site::Site;
use super::{site_making, Path, Paths};
use motion_core::units::SEED;
use motion_core::{Mat, Purpose, Stream, Vec3, Work};
use motion_model::riccati::Rates;
use motion_model::Model;
use std::collections::BTreeMap;

/// What a model's walk of a path leaves for the landings.
pub(crate) struct Seen<'a> {
    /// Per node made its slow set's size (none on the whole sector) and whether it separated.
    pub slow_at: &'a BTreeMap<usize, (Option<usize>, bool)>,
    /// V's ρ_lab per node read.
    pub rho_at: &'a BTreeMap<usize, std::sync::Arc<Mat>>,
    pub landed: &'a [Landed],
}

/// The window's drawn time and its nodes: the nearest one and the next (none past the path's end); none where the
/// window holds no node.
pub(crate) fn drawn(paths: &Paths, path: &Path, window: usize) -> Option<(usize, Option<usize>)> {
    Some(drawn_at(paths, path, window)?.1)
}

/// The drawn time and `drawn`'s nodes.
fn drawn_at(paths: &Paths, path: &Path, window: usize) -> Option<(f64, (usize, Option<usize>))> {
    let win = paths.windows[window];
    // Seeded by the window's place in the grid (spec §9.1, §12): its draw stands as the windows before it go unread.
    let mut stream = Stream::new(SEED, Purpose::Landing(paths.window_ids[window]), path.walk);
    let t = win.0 + (win.1 - win.0) * stream.uniform();
    let inner: Vec<usize> = (0..path.nodes.len()).filter(|&i| super::inside(path.nodes[i].0, win)).collect();
    let near = inner.iter().copied().min_by(|&a, &b| (path.nodes[a].0 - t).abs().total_cmp(&(path.nodes[b].0 - t).abs()).then(a.cmp(&b)))?;
    let next = (near + 1 < path.nodes.len()).then_some(near + 1);
    Some((t, (near, next)))
}

/// A landing made again at node i of a model on its slow set there (§12's rare case). Work: the node's, counted.
fn again(model: &Model, reference: bool, path: &Path, i: usize, k: usize, rho: &Mat) -> (Option<Landed>, Work) {
    let (t, r, kappa) = path.nodes[i];
    let Ok(node) = model.point_node(r, kappa, t, super::site::BARE) else { return (None, Work::default()) };
    let mut work = node.work();
    let making = site_making(model, reference);
    let (rates, w) = Rates::of(&node, kappa.map(|x| making.hbar_over_mass * x), t);
    work += w;
    let Ok((Some(site), w)) = Site::make(&node, None, &rates, None, &making, k, false, true, false) else { return (None, work) };
    work += w;
    let l = landed(&site, rho, &mut work).map(|l| Landed { node: i, ..l });
    (l, work)
}

/// Per model and window the landing's white diffusion and its error (1/µm²/µs per axis), none where no node of the
/// window separates in every model. Work: the nodes made again, counted.
pub(crate) fn diffusions(paths: &Paths, path: &Path, models: &[&Model], seen: &[Seen<'_>]) -> Result<(Vec<Vec<Option<(Vec3, Vec3)>>>, Work), String> {
    let mut work = Work::default();
    let mut out = vec![vec![None; paths.windows.len()]; seen.len()];
    let all_separated = |i: usize| seen.iter().all(|s| s.slow_at.get(&i).is_some_and(|x| x.1));
    for (wi, &win) in paths.windows.iter().enumerate() {
        let Some((t_drawn, (near, next))) = drawn_at(paths, path, wi) else { continue };
        let read = |s: &Seen<'_>, i: usize| s.landed.iter().find(|l| l.node == i).copied();
        // The drawn node where every model separated and read it; else the nearest such node of the window, made again.
        let (first, second): (usize, Option<usize>) = if all_separated(near) && seen.iter().all(|s| read(s, near).is_some()) {
            (near, next.filter(|&j| all_separated(j)))
        } else {
            let mut inner: Vec<usize> = (0..path.nodes.len()).filter(|&i| super::inside(path.nodes[i].0, win) && all_separated(i)).collect();
            inner.sort_by(|&a, &b| (path.nodes[a].0 - t_drawn).abs().total_cmp(&(path.nodes[b].0 - t_drawn).abs()).then(a.cmp(&b)));
            let Some(&f) = inner.first() else { continue };
            (f, (f + 1 < path.nodes.len() && all_separated(f + 1)).then_some(f + 1))
        };
        for (m, s) in seen.iter().enumerate() {
            let at = |i: usize, work: &mut Work| -> Option<Landed> {
                if let Some(l) = read(s, i) {
                    return Some(l);
                }
                let (k, _) = *s.slow_at.get(&i)?;
                let rho = s.rho_at.get(&i)?;
                let (l, w) = again(models[m], m == 0, path, i, k?, rho);
                *work += w;
                l
            };
            let Some(l0) = at(first, &mut work) else { continue };
            let slope = match second {
                Some(j) => at(j, &mut work).map_or(0.0, |l1| (l1.excess - l0.excess) / (path.nodes[j].0 - path.nodes[first].0)),
                None => 0.0,
            };
            let q_error = (slope * (t_drawn - path.nodes[first].0)).abs() + l0.error;
            out[m][wi] = Some((l0.kicks.map(|k| k * l0.excess), l0.kicks.map(|k| k * q_error)));
        }
    }
    Ok((out, work))
}
