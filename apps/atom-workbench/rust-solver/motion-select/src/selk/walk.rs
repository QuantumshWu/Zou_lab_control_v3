//! LIMIT-K: the value variant's frozen walk on `KNode`s, the product's scheme (`scan::advance` and `read::reading` with
//! ZLC_NOORDERS + ZLC_LEAN): per stretch a → b, e^{Λ_a δ}, the hand-over to b's dressed basis on the lifted state, its
//! slow places, e^{Λ_b δ}; at each node the lifted state read in the lab. Every multiply-add counted.

use super::kernel::KNode;
use motion_atom::GROUND;
use motion_core::{Lu, Mat, C64};

/// One node's readings (the product's `Read`'s numbers).
#[derive(Clone, Debug, Default)]
pub(crate) struct KRead {
    pub t: f64,
    pub rows: Vec<f64>,
    pub rate: f64,
    pub force: [f64; 3],
    pub diffusion: [f64; 3],
    /// The K_f part of `diffusion` alone.
    pub fast: [f64; 3],
    pub trace: f64,
}

/// e^{Λδ}·x by Taylor in ⌈‖Λδ‖₁⌉ segments, each to round-off. Returns the multiply-adds.
pub(crate) fn expmv(lambda: &Mat, delta: f64, x: &[C64]) -> (Vec<C64>, f64) {
    let s = lambda.rows;
    let norm = (0..s).map(|j| (0..s).map(|i| lambda.data[i * s + j].abs()).sum::<f64>()).fold(0.0, f64::max) * delta.abs();
    let segs = (norm.ceil() as usize).max(1);
    let h = delta / segs as f64;
    let mut sum = x.to_vec();
    let mut term = vec![C64::ZERO; s];
    let mut next = vec![C64::ZERO; s];
    let mut cm = 0.0;
    for _ in 0..segs {
        term.copy_from_slice(&sum);
        let mut k = 1.0;
        loop {
            for i in 0..s {
                let row = &lambda.data[i * s..(i + 1) * s];
                let mut acc = C64::ZERO;
                for (a, b) in row.iter().zip(&term) {
                    acc = acc.mul_add(*a, *b);
                }
                next[i] = acc.scale(h / k);
            }
            cm += (s * s) as f64;
            let (mut tn, mut sn) = (0.0f64, 0.0f64);
            for (sv, nv) in sum.iter_mut().zip(&next) {
                *sv += *nv;
                tn = tn.max(nv.abs());
                sn = sn.max(sv.abs());
            }
            std::mem::swap(&mut term, &mut next);
            if tn <= 1e-17 * sn || k > 60.0 {
                break;
            }
            k += 1.0;
        }
    }
    (sum, cm)
}

/// The full dressed coordinate (m × m) of a slow state x on a node: x on P, X·x on Q. Returns the multiply-adds.
pub(crate) fn lifted(nd: &KNode, x: &[C64], lag: bool) -> (Mat, f64) {
    lifted_at(nd, x, lag, 0.0)
}

/// ZLC_KINTERP: the A variant's cell with the node's Λ̃₁ (the product's Magnus cell, Λ̃₂ = 0) and the lift
/// X̃ + δẊ + X¹ at the offset δ (no Ẍ).
pub(crate) fn interp() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("ZLC_KINTERP").is_ok())
}

/// The lift at the offset δ from the node (δẊ where ZLC_KINTERP and X¹ is made).
pub(crate) fn lifted_at(nd: &KNode, x: &[C64], lag: bool, delta: f64) -> (Mat, f64) {
    let with_dot = lag && delta != 0.0 && interp();
    let (m, s) = (nd.m, nd.p.len());
    let mut full = Mat::zeros(m, m);
    for (j, &pl) in nd.p.iter().enumerate() {
        full.data[pl] = x[j];
    }
    for (fi, &pl) in nd.q.iter().enumerate() {
        let row = &nd.x.data[fi * s..(fi + 1) * s];
        let mut acc = C64::ZERO;
        for (a, b) in row.iter().zip(x) {
            acc = acc.mul_add(*a, *b);
        }
        if lag {
            // X¹ (the A variant's lift X̃ + X¹ at the node).
            for (a, b) in nd.x1.data[fi * s..(fi + 1) * s].iter().zip(x) {
                acc = acc.mul_add(*a, *b);
            }
        }
        if with_dot {
            let mut dacc = C64::ZERO;
            for (a, b) in nd.xdot.data[fi * s..(fi + 1) * s].iter().zip(x) {
                dacc = dacc.mul_add(*a, *b);
            }
            acc += dacc.scale(delta);
        }
        full.data[pl] = acc;
    }
    (full, ((1 + lag as usize) * nd.q.len() * s) as f64)
}

/// V·ρ̂·V† (the block's lab density, m × m). Returns the multiply-adds.
pub(crate) fn unembed(nd: &KNode, rhat: &Mat) -> (Mat, f64) {
    let (t1, _) = Mat::mul(&nd.v, rhat);
    let (rho, _) = Mat::mul(&t1, &nd.v.adjoint());
    let m = nd.m;
    (rho, 2.0 * (m * m * m) as f64)
}

/// The start on a node: the point of its manifold whose lifted bare ground block is the target's least-squares match
/// (the product's `start::enter`, `Target::Ground`). `ground` GROUND × GROUND row-major.
pub(crate) fn enter(nd: &KNode, ground: &[C64], lag: bool) -> Result<Vec<C64>, String> {
    let g = GROUND.min(nd.n);
    let s = nd.p.len();
    let gl: Vec<usize> = (0..g).map(|i| nd.local[i]).collect();
    let b: Vec<C64> = (0..g * g).map(|e| ground[(e / g) * GROUND + e % g]).collect();
    let mut a = Mat::zeros(g * g, s);
    for j in 0..s {
        let mut e = vec![C64::ZERO; s];
        e[j] = C64::ONE;
        let (full, _) = lifted(nd, &e, lag);
        let (rho, _) = unembed(nd, &full);
        for i in 0..g {
            for l in 0..g {
                a[(i * g + l, j)] = rho[(gl[i], gl[l])];
            }
        }
    }
    let ah = a.adjoint();
    let (ata, _) = Mat::mul(&ah, &a);
    let (atb, _) = ah.apply(&b);
    let (lu, _) = Lu::factor(&ata).map_err(|_| "singular normal matrix".to_string())?;
    let (sigma, _) = lu.solve(&Mat { rows: s, cols: 1, data: atb });
    Ok(sigma.data)
}

/// The stretch a → b (module text). Returns the state on b and the multiply-adds.
pub(crate) fn advance(a: &KNode, b: &KNode, x: &[C64], lag: bool) -> (Vec<C64>, f64) {
    advance_n(a, b, x, lag, 1)
}

/// `advance` with the cells' sub-steps per half (the product's: as many as the stride, V's sub-step length).
pub(crate) fn advance_n(a: &KNode, b: &KNode, x: &[C64], lag: bool, nsub: usize) -> (Vec<C64>, f64) {
    let delta = 0.5 * (b.t - a.t);
    if lag && interp() {
        // The product's cell (Magnus, Λ̃₀ = Λ_lag, Λ̃₁, Λ̃₂ = 0), one sub-step each half.
        let z = Mat::zeros(a.p.len(), a.p.len());
        let (ca, _) = crate::paths::cell::cells(&a.lambda_lag, &a.ltilde1, &z).unwrap();
        let (x1, _, _) = ca.advance(x, 0.0, delta, nsub).unwrap();
        let (full, mut cm) = lifted_at(a, &x1, lag, delta);
        let (k, _) = Mat::mul(&b.w, &a.v);
        let (t1, _) = Mat::mul(&k, &full);
        let (rb, _) = Mat::mul(&t1, &k.adjoint());
        cm += 3.0 * (a.m * a.m * a.m) as f64;
        let x2: Vec<C64> = b.p.iter().map(|&pl| rb.data[pl]).collect();
        let zb = Mat::zeros(b.p.len(), b.p.len());
        let (cb, _) = crate::paths::cell::cells(&b.lambda_lag, &b.ltilde1, &zb).unwrap();
        let (x3, _, _) = cb.advance(&x2, -delta, 0.0, nsub).unwrap();
        return (x3, cm);
    }
    let (x1, mut cm) = expmv(if lag { &a.lambda_lag } else { &a.lambda }, delta, x);
    let (full, c) = lifted(a, &x1, lag);
    cm += c;
    // K = W_b·V_a; ρ̂_b = K·ρ̂_a·K†, read on P_b.
    let (k, _) = Mat::mul(&b.w, &a.v);
    let (t1, _) = Mat::mul(&k, &full);
    let (rb, _) = Mat::mul(&t1, &k.adjoint());
    let m = a.m;
    cm += 3.0 * (m * m * m) as f64;
    let x2: Vec<C64> = b.p.iter().map(|&pl| rb.data[pl]).collect();
    let (x3, c) = expmv(if lag { &b.lambda_lag } else { &b.lambda }, delta, &x2);
    (x3, cm + c)
}

/// The readings at a node (the product's `read::reading` on the value variant). Returns the multiply-adds too.
pub(crate) fn read(nd: &KNode, x: &[C64], lag: bool) -> (KRead, f64) {
    let (full, mut cm) = lifted(nd, x, lag);
    let (mut rho, c) = unembed(nd, &full);
    cm += c;
    let m = nd.m;
    let tr: f64 = (0..m).map(|i| rho[(i, i)].re).sum();
    for z in rho.data.iter_mut() {
        *z = z.scale(1.0 / tr);
    }
    let st = &nd.states;
    let mut rows = vec![0.0; motion_atom::STATES.max(nd.n)];
    for (l, &i) in st.iter().enumerate() {
        rows[i] = rho[(l, l)].re;
    }
    rows.truncate(motion_atom::STATES);
    // tr(Oρ) = Σ O_ij ρ_ji on the block.
    let rd = |o: &Mat| -> C64 {
        let mut acc = C64::ZERO;
        for a in 0..m {
            for b in 0..m {
                acc = acc.mul_add(o[(st[a], st[b])], rho[(b, a)]);
            }
        }
        acc
    };
    let rate = rd(&nd.lab.decay).re;
    cm += (m * m) as f64;
    let mut force = [0.0; 3];
    let mut diffusion = [0.0; 3];
    let mut fast = [0.0; 3];
    if let (Some(f), Some(dd)) = (&nd.lab.force, &nd.lab.diffusion) {
        for a in 0..3 {
            force[a] = rd(&f[a]).re;
            diffusion[a] = rd(&dd[a]).re;
            cm += 2.0 * (m * m) as f64;
            if let Some(k) = &nd.kf {
                // Re tr(K_a·F_a·ρ) − tr(K_a·ρ)·F̄_a on the block.
                let mut kb = Mat::zeros(m, m);
                let mut fb = Mat::zeros(m, m);
                for i in 0..m {
                    for j in 0..m {
                        kb[(i, j)] = k[a][(st[i], st[j])];
                        fb[(i, j)] = f[a][(st[i], st[j])];
                    }
                }
                let (kf, _) = Mat::mul(&kb, &fb);
                let mut t1 = C64::ZERO;
                let mut t2 = C64::ZERO;
                for i in 0..m {
                    for j in 0..m {
                        t1 = t1.mul_add(kf[(i, j)], rho[(j, i)]);
                        t2 = t2.mul_add(kb[(i, j)], rho[(j, i)]);
                    }
                }
                fast[a] = t1.re - t2.re * force[a];
                diffusion[a] += fast[a];
                cm += (m * m * m) as f64 + 2.0 * (m * m) as f64;
            }
        }
    }
    (KRead { t: nd.t, rows, rate, force, diffusion, fast, trace: tr }, cm)
}
