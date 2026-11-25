//! The value variant's scan record and the temperature's two backward sweeps per axis that read it alone (spec
//! `16_refold_paths.md` §9.6, §9.9; `17_select.md` §2.3).
//!
//! Per visited node the record holds: the cell's propagation U in two halves (from the boundary before the node to it,
//! and from it to the boundary after), the hand-over T to the next node (§9.6), the state x/tr on the node's
//! coordinates, the force covectors f_a and the J_lin sources src_a on them (3 + 3), and for the J_M bound
//! Var_ρ(F_a) and the two s × s forms M, K of Var_ρ(y) = ¼·y†M·y + ½·Re(yᵀK·y) − (Re y·x)² (the coordinator's
//! decision of 2026-11-25 on §9.9: H = (O_y + O_y†)/2 holds y and ȳ; M_kj = tr(E_jE_k†ρ) + tr(E_k†E_jρ),
//! K_jk = tr(E_jE_kρ), E_j the lab operator of coordinate j's unit functional); the loss energy, the trap's force and
//! curvature, the path's velocity, D_loc and F̄ there. ρ_lab itself (§9.9's list) is not kept: its one reader, the
//! J_M bound, reads it through Var_ρ(F_a) and the forms, made at the forward scan.
//!
//! The sweeps (17 §2.3): y_a(u) = ∫_u^L R_a(s, u)·F_tot,a(s)ᵀ·𝒰(s, u) ds through the nodes' maps
//! U_in(k + 1)·T_k·U_out(k), R_a(s, u) = Φ_κy(s)·(−Φ_yκ(u)) + Φ_κκ(s)·Φ_yy(u) (det Φ = 1, two separable terms, so two
//! sweeps per axis); J_lin(u) = 2·Re y_a(u)·src_a(u); the J_M bound 2√(Var_ρ F_a·Var_ρ y_a).

use super::cell::{tangent, times};
use super::parts::{slow_functional, take};
use super::read::Read;
use super::site::{Kind, Site, V};
use motion_core::units::KT_PER_UK;
use motion_core::{Mat, Vec3, Work, C64, COMPLEX, MOVED};
use motion_model::Model;

/// One visited node's record (module text).
#[derive(Clone, Debug)]
pub(crate) struct Record {
    pub t: f64,
    /// From the boundary before the node to it, and from it to the boundary after (none at the path's ends).
    pub u_in: Option<Mat>,
    pub u_out: Option<Mat>,
    /// The hand-over to the next node.
    pub hand: Option<Mat>,
    pub x: Vec<C64>,
    pub force: [Vec<C64>; 3],
    pub source: [Vec<C64>; 3],
    pub var_force: Vec3,
    pub m: Mat,
    pub k: Mat,
    pub energy: f64,
    pub trap_force: Vec3,
    pub curvature: Vec3,
    pub velocity: Vec3,
    pub diffusion: Vec3,
    pub mean_force: Vec3,
}

/// Var_ρ of an operator's Hermitian part (O + O†)/2. Work: one n³ product and the traces, counted.
pub(crate) fn variance(o: &Mat, rho: &Mat, work: &mut Work) -> f64 {
    let n = o.rows;
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] = (o[(i, j)] + o[(j, i)].conj()).scale(0.5);
        }
    }
    let (h2, w) = Mat::mul(&h, &h);
    *work += w;
    let m = trace_with(&h, rho, work).re;
    (trace_with(&h2, rho, work).re - m * m).max(0.0)
}

/// tr(A·ρ) = Σ A_ij ρ_ji. Work: n² `COMPLEX`.
fn trace_with(a: &Mat, rho: &Mat, work: &mut Work) -> C64 {
    let mut s = C64::ZERO;
    for i in 0..a.rows {
        for j in 0..a.cols {
            s = s.mul_add(a[(i, j)], rho[(j, i)]);
        }
    }
    *work += Work(COMPLEX * (a.rows * a.cols) as f64);
    s
}

/// The places a site's coordinates stand for: P's on the slow block, every place on the whole sector.
fn places(site: &Site) -> Vec<usize> {
    match &site.kind {
        Kind::Slow(s) => s.p().to_vec(),
        Kind::Whole(_) => (0..site.sector.dimension).collect(),
    }
}

/// The two forms M (Hermitian) and K (symmetric) of Var_ρ(y) on a site's coordinates (module text), by the rank-one
/// factors of each coordinate's unit functional, E_j = u_j·v_j† (`Sector::unit_factors`):
/// K_ab = tr(E_aE_bρ) = (v_a†u_b)·(v_b†ρu_a), M_ab = tr(E_bE_a†ρ) + tr(E_a†E_bρ) = (v_b†v_a)·(u_a†ρu_b) + (u_a†u_b)·(v_b†ρv_a).
/// Work: the factors, ρu_j and ρv_j (2k·n²), the six k²·n inner products, counted.
pub(crate) fn forms(site: &Site, rho: &Mat) -> (Mat, Mat, Work) {
    let mut work = Work::default();
    let at = places(site);
    let k = at.len();
    let n = rho.rows;
    let mut u = Vec::with_capacity(k);
    let mut v = Vec::with_capacity(k);
    let mut ru = Vec::with_capacity(k);
    let mut rv = Vec::with_capacity(k);
    for &place in &at {
        let (uj, vj, w) = site.sector.unit_factors(place);
        work += w;
        let (a, w1) = rho.apply(&uj);
        let (b, w2) = rho.apply(&vj);
        work += w1 + w2;
        u.push(uj);
        v.push(vj);
        ru.push(a);
        rv.push(b);
    }
    // x†y.
    let dot = |x: &[C64], y: &[C64]| x.iter().zip(y).fold(C64::ZERO, |acc, (a, b)| acc.mul_add(a.conj(), *b));
    let mut m = Mat::zeros(k, k);
    let mut kk = Mat::zeros(k, k);
    for a in 0..k {
        for b in 0..k {
            kk[(a, b)] = dot(&v[a], &u[b]) * dot(&v[b], &ru[a]);
            m[(a, b)] = dot(&v[b], &v[a]) * dot(&u[a], &ru[b]) + dot(&u[a], &u[b]) * dot(&v[b], &rv[a]);
        }
    }
    work += Work(6.0 * COMPLEX * (k * k * n) as f64);
    (m, kk, work)
}

/// Var_ρ(y) by the forms: ¼·y†M·y + ½·Re(yᵀK·y) − (Re y·x)². Work: two k² products.
pub(crate) fn variance_of(y: &[C64], m: &Mat, k: &Mat, x: &[C64], work: &mut Work) -> f64 {
    let (my, w1) = m.apply(y);
    let (ky, w2) = k.apply(y);
    *work += w1 + w2;
    let mut a = C64::ZERO;
    let mut b = C64::ZERO;
    let mut mean = C64::ZERO;
    for i in 0..y.len() {
        a = a.mul_add(y[i].conj(), my[i]);
        b = b.mul_add(y[i], ky[i]);
        mean = mean.mul_add(y[i], x[i]);
    }
    (0.25 * a.re + 0.5 * b.re - mean.re * mean.re).max(0.0)
}

/// The record at a site of the value variant's state x and its reading (module text); its U and T filled in by the
/// scan. Work: the covectors', the sources', the forms' and the scene's, counted.
pub(crate) fn record(site: &Site, x: &[C64], read: &Read, model: &Model) -> (Record, Work) {
    let mut work = Work::default();
    let rho = &read.rho;
    let n = rho.rows;
    let xn: Vec<C64> = x.iter().map(|c| c.scale(1.0 / read.trace)).collect();
    let z = match &site.kind {
        Kind::Slow(s) => Some(s.lift(V, 0.0, &mut work)),
        Kind::Whole(_) => None,
    };
    let covector = |o: &Mat, work: &mut Work| -> Vec<C64> {
        let (f, w) = site.sector.functional(o);
        *work += w;
        match (&site.kind, &z) {
            (Kind::Slow(s), Some(z)) => slow_functional(&f, s.p(), &s.q, z, work),
            _ => f,
        }
    };
    let probes = site.lab.force.as_ref().expect("a scanned node holds its probes");
    let force = [0, 1, 2].map(|a| covector(&probes[a], &mut work));
    let at = places(site);
    // The J_lin sources src_a = Σ_c b_c,a·L_cρL_c† − (Σ_c b_c,a·λ_c)·ρ: each channel's kick (its three axes at once)
    // and L_cρL_c† (no axis in it) made once.
    let mut src = [Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)];
    let mut mean = [0.0; 3];
    // Per channel one product A = ρL†, and L_cρL_c† = L·A from it; its rate tr(LρL†) = tr(L·A) and its kick
    // b_a = Im tr(ρL†∂_aL)/rate = Im tr(∂_aL·A)/rate (cyclic) as traces of A -- two n³ a channel, not `lab::kick`'s four
    // and the source's two.
    for j in &site.lab.jumps {
        let (adj, w0) = (j.value.adjoint(), Work(MOVED * (n * n) as f64));
        let (a_mat, w1) = Mat::mul(rho, &adj);
        let (lrl, w2) = Mat::mul(&j.value, &a_mat);
        work += w0 + w1 + w2;
        let rate = trace_with(&j.value, &a_mat, &mut work).re;
        let mut bk = [0.0; 3];
        if rate > 0.0 {
            for (a, b) in bk.iter_mut().enumerate() {
                *b = trace_with(&j.gradient[a], &a_mat, &mut work).im / rate;
            }
        }
        for a in 0..3 {
            mean[a] += bk[a] * rate;
            work += src[a].add_scaled(C64::real(bk[a]), &lrl);
        }
    }
    let source = [0, 1, 2].map(|a| {
        work += src[a].add_scaled(C64::real(-mean[a]), rho);
        let (wv, w) = site.sector.embed(&src[a]);
        work += w;
        take(&wv, &at)
    });
    let var_force = [0, 1, 2].map(|a| variance(&probes[a], rho, &mut work));
    let (m, k, w) = forms(site, rho);
    work += w;
    let depths = model.depths();
    let (loss, w) = model.scene().loss_energy(&depths, &site.r, &site.kappa, &read.populations);
    work += w;
    let (wells, w) = model.scene().trap_potential(&depths, &site.r);
    work += w;
    let mut trap_force = [0.0; 3];
    let mut curvature = [0.0; 3];
    for (well, &pg) in wells.iter().zip(read.populations.iter()) {
        for a in 0..3 {
            trap_force[a] -= pg * well.gradient[a];
            curvature[a] += pg * well.hessian[a][a];
        }
    }
    let record = Record {
        t: site.t,
        u_in: None,
        u_out: None,
        hand: None,
        x: xn,
        force,
        source,
        var_force,
        m,
        k,
        energy: loss.energy,
        trap_force,
        curvature,
        velocity: site.v,
        diffusion: read.diffusion,
        mean_force: read.force,
    };
    (record, work)
}

/// What the temperature reads per recorded node and axis (17 §2.3), µK/µs: H_a = (ħ/m)(2D_loc + J_lin)/k_B, W_a =
/// 2v_aF̄_a/k_B, the J_M bound (ħ/m)·2√(Var F·Var y)/k_B; and the loss energy and the trap force.
pub(crate) struct Sweep {
    pub heating: Vec<Vec3>,
    pub power: Vec<Vec3>,
    pub bound: Vec<Vec3>,
}

/// The row vector z·M. Work: rows·cols `COMPLEX`.
fn row_times(z: &[C64], m: &Mat, work: &mut Work) -> Vec<C64> {
    let mut out = vec![C64::ZERO; m.cols];
    for (r, &zr) in z.iter().enumerate() {
        for (c, o) in out.iter_mut().enumerate() {
            *o = o.mul_add(zr, m[(r, c)]);
        }
    }
    *work += Work(COMPLEX * (m.rows * m.cols) as f64);
    out
}

/// The map from record k's coordinates to record k + 1's: U_in(k + 1)·T_k·U_out(k). Work: two products, counted.
fn step(a: &Record, b: &Record, work: &mut Work) -> Result<Mat, String> {
    let (Some(out), Some(hand), Some(inn)) = (&a.u_out, &a.hand, &b.u_in) else { return Err("a record without its maps".into()) };
    let (m1, w1) = Mat::mul(hand, out);
    let (m2, w2) = Mat::mul(inn, &m1);
    *work += w1 + w2;
    Ok(m2)
}

/// The two backward sweeps per axis over consecutive records (module text). Work: the maps', the sweeps' and the
/// bounds', counted.
pub(crate) fn sweep(records: &[Record], hbar_over_mass: f64) -> Result<(Sweep, Work), String> {
    let mut work = Work::default();
    let hm = hbar_over_mass;
    let m = records.len();
    let t: Vec<f64> = records.iter().map(|r| r.t).collect();
    let weight: Vec<f64> = (0..m)
        .map(|k| {
            let lo = if k > 0 { t[k - 1] } else { t[k] };
            let hi = if k + 1 < m { t[k + 1] } else { t[k] };
            0.5 * (hi - lo)
        })
        .collect();
    let mut maps = Vec::with_capacity(m.saturating_sub(1));
    for k in 0..m.saturating_sub(1) {
        maps.push(step(&records[k], &records[k + 1], &mut work)?);
    }
    let mut phi = vec![[[[1.0, 0.0], [0.0, 1.0]]; 3]; m];
    for k in 1..m {
        for a in 0..3 {
            phi[k][a] = times(&tangent(records[k - 1].curvature[a], t[k] - t[k - 1], hm), &phi[k - 1][a]);
        }
    }
    let mut heating = vec![[0.0; 3]; m];
    let mut power = vec![[0.0; 3]; m];
    let mut bound = vec![[0.0; 3]; m];
    for (k, r) in records.iter().enumerate() {
        for a in 0..3 {
            power[k][a] = 2.0 * r.velocity[a] * r.mean_force[a] / KT_PER_UK;
        }
    }
    for a in 0..3 {
        let mut z: [Vec<C64>; 2] = [Vec::new(), Vec::new()];
        for k in (0..m).rev() {
            let r = &records[k];
            let dim = r.x.len();
            let later: [Vec<C64>; 2] = if k + 1 < m { [0, 1].map(|j| row_times(&z[j], &maps[k], &mut work)) } else { [vec![C64::ZERO; dim], vec![C64::ZERO; dim]] };
            let (b1, b2) = (-phi[k][a][0][1], phi[k][a][0][0]);
            let y: Vec<C64> = later[0].iter().zip(&later[1]).map(|(x, w)| x.scale(b1) + w.scale(b2)).collect();
            let mut j_lin = C64::ZERO;
            for (yi, si) in y.iter().zip(&r.source[a]) {
                j_lin = j_lin.mul_add(*yi, *si);
            }
            work += Work(COMPLEX * dim as f64);
            heating[k][a] = hm * (2.0 * r.diffusion[a] + 2.0 * j_lin.re) / KT_PER_UK;
            if r.var_force[a] > 0.0 && y.iter().any(|c| *c != C64::ZERO) {
                let var_y = variance_of(&y, &r.m, &r.k, &r.x, &mut work);
                bound[k][a] = hm * 2.0 * (r.var_force[a] * var_y).sqrt() / KT_PER_UK;
            }
            for (j, alpha) in [phi[k][a][1][0], phi[k][a][1][1]].into_iter().enumerate() {
                let mut zn: Vec<C64> = r.force[a].iter().map(|x| x.scale(alpha * weight[k])).collect();
                if k + 1 < m {
                    for (o, l) in zn.iter_mut().zip(&later[j]) {
                        *o += *l;
                    }
                }
                z[j] = zn;
            }
        }
    }
    Ok((Sweep { heating, power, bound }, work))
}
