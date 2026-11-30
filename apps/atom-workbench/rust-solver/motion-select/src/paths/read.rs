//! The readings (spec `16_refold_paths.md` §9.9): a variant's state lifted by its manifold, dressed to the lab, the
//! shown rows read by the node's lift, the rates and forces by the node's own operators (L_c, F_tot, D_loc). No
//! functional is made ahead per node. Work: per reading the unembed (T_blk + n³) and the rows' and operators' n².

use super::site::Site;
use motion_atom::GROUND;
use motion_core::{Mat, Vec3, Work, C64, COMPLEX};

/// One variant's readings at a node.
#[derive(Clone, Debug)]
pub(crate) struct Read {
    pub t: f64,
    /// The shown rows over the trace.
    pub rows: Vec<f64>,
    /// F̄ (1/µm/µs) and D_loc (1/µm²/µs) per axis.
    pub force: Vec3,
    pub diffusion: Vec3,
    /// The lab density (n × n, trace one), kept on V's reads alone: its one later reader is the landings' (a window's
    /// node made again, `landed::diffusions`); the other variants' have none past their node (the record and the
    /// landing there read V's as it is made). Shared with the path's walk (`PathModel::rho_at`), not copied.
    pub rho: Option<std::sync::Arc<Mat>>,
    /// The ground populations (Σ = 1).
    pub populations: [f64; GROUND],
    /// The state's trace before the normalization.
    pub trace: f64,
    /// The photon rate tr(Γρ) (1/µs).
    pub rate: f64,
    /// The variant's accumulated lattice rounding to here, relative (the cells' estimates summed, spec §9.5): the
    /// floor below which §7.4's q̂ is not read.
    pub round: f64,
}

/// The rows (lift·ρ·lift†)_ss of the unnormalized lab density of a full dressed coordinate w, and Re tr ρ. Work: the
/// unembed and rows·n² `COMPLEX`, counted.
pub(crate) fn rows_of(site: &Site, w: &[C64]) -> (Vec<C64>, f64, Work) {
    let (rho, mut work) = site.sector.unembed(w);
    let (rows, tr, w2) = rows_of_lab(site, &rho);
    work += w2;
    (rows, tr, work)
}

/// `rows_of` on a lab density at hand.
fn rows_of_lab(site: &Site, rho: &Mat) -> (Vec<C64>, f64, Work) {
    let n = rho.rows;
    let lift = &site.lift;
    let mut rows = Vec::with_capacity(lift.rows);
    for s in 0..lift.rows {
        let mut acc = C64::ZERO;
        for i in 0..n {
            let li = lift[(s, i)];
            if li == C64::ZERO {
                continue;
            }
            let mut inner = C64::ZERO;
            for j in 0..n {
                inner = inner.mul_add(rho[(i, j)], lift[(s, j)].conj());
            }
            acc = acc.mul_add(li, inner);
        }
        rows.push(acc);
    }
    let tr: f64 = (0..n).map(|i| rho[(i, i)].re).sum();
    (rows, tr, Work(COMPLEX * (lift.rows * n * n) as f64))
}

/// The readings of a full dressed coordinate w at a site: the rows, and with `temperature` F̄ and D_loc (the value
/// variant's, from the node's probes; zero where the node holds none); and the lab density (trace one) apart, the
/// read holding none (the caller keeps V's, `Read::rho`). Work: as `rows_of`, the operators' n², counted.
pub(crate) fn reading(site: &Site, w: &[C64], temperature: bool) -> (Read, Mat, Work) {
    let (mut rho, mut work) = site.sector.unembed(w);
    let (rows, tr, wk) = rows_of_lab(site, &rho);
    work += wk;
    for e in rho.data.iter_mut() {
        *e = e.scale(1.0 / tr);
    }
    let rows = rows.iter().map(|r| r.re / tr).collect();
    let lab = &site.lab;
    // tr(Oρ) = tr((O†)†ρ): read as Σ O_ij ρ_ji.
    let read = |o: &Mat, work: &mut Work| -> f64 {
        let mut s = C64::ZERO;
        for i in 0..o.rows {
            for j in 0..o.cols {
                s = s.mul_add(o[(i, j)], rho[(j, i)]);
            }
        }
        *work += Work(COMPLEX * (o.rows * o.cols) as f64);
        s.re
    };
    let rate = read(&lab.decay, &mut work);
    let (mut force, mut diffusion) = ([0.0; 3], [0.0; 3]);
    if let (true, Some(f), Some(d)) = (temperature, &lab.force, &lab.diffusion) {
        force = [0, 1, 2].map(|a| read(&f[a], &mut work));
        diffusion = [0, 1, 2].map(|a| read(&d[a], &mut work));
        // LIMIT-G round 9 (ZLC_FASTK): the explicit model's fast part, as the step adds it: Re tr(K_a F_a ρ) −
        // tr(K_a ρ)·tr(F_a ρ) (K_a Hermitian; the step's 2·sym(...) on the second moment's rate, D half of it).
        if let Some(k) = &lab.fast {
            for a in 0..3 {
                let (kf, w) = Mat::mul(&k[a], &f[a]);
                work += w;
                diffusion[a] += read(&kf, &mut work) - read(&k[a], &mut work) * force[a];
            }
        }
    }
    let mut populations = [0.0; GROUND];
    let g = GROUND.min(rho.rows);
    let total: f64 = (0..g).map(|i| rho[(i, i)].re).sum();
    for (i, p) in populations.iter_mut().enumerate().take(g) {
        *p = rho[(i, i)].re / total;
    }
    (Read { t: site.t, rows, force, diffusion, rho: None, populations, trace: tr, rate, round: 0.0 }, rho, work)
}
