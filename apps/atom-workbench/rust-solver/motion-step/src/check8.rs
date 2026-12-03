//! CHECK8 research (the order pair's dense prototype; `CHECK_8state_model_error.md` §3). Off unless `install` was
//! called and `ORDER` is 2 or 4; off, nothing here runs and every step is bit for bit as before.
//!
//! On a G model's middle node the rest slot is replaced by the amplitude elimination of the 32-state model F's own
//! node at the same (r, κ, t) (F's point fold, the Doppler frame −(ħ/m)(K_s·κ + |K_s|²/2) on its diagonal):
//! - order 2 (the pair's "current order"): G_Q M₁ − M₁ H_K = −V, Ĝ = H_K + W M₁, L_c = L_KK + L_KQ M₁;
//! - order 4 (one order more): M = M₁ + M₃, G_Q M₃ − M₃ H_K = M₁ (W M₁); the physical metric S = 1 + A, A = M₁†M₁, to
//!   first order in the coordinates x = S^½u: Ĝ_x = Ĝ₄ + ½[A, Ĝ₂], L_x = L₄(1 − ½A); the jump's slip
//!   x' = (1 + ½A + N₁M₁)φ, N₁G_Q − H_K N₁ = W, φ the landing state (the law starts at ln‖x'‖²); the shown rows on
//!   (1 − ½A)x, the lift M(1 − ½A).
//! H written is the Hermitian part of Ĝ + (i/2)ΣL†L; the decay remade from the written channels. The channels go to G's
//! own classes element by element: per axis and element the dense total over F's channels, shared among G's classes in
//! the proportions of G's own rest-slot elements (the next order's correction applied to every carrier path alike).
//! The gradients are the same formulas' derivatives (F's ∇H; Sylvester for ∇M).

use motion_core::{eig_no_kappa, C64};
use motion_model::{Making, Model, Node, Probing};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub struct Check8 {
    pub f: Arc<Model>,
    pub hm: f64,
}
static CTX: OnceLock<Check8> = OnceLock::new();
/// 0 off; 2 the dense current order; 4 one order more.
pub static ORDER: AtomicU8 = AtomicU8::new(0);
pub static CALLS: AtomicU64 = AtomicU64::new(0);
pub static SLIPS: AtomicU64 = AtomicU64::new(0);
/// The largest modulus of a dense channel element with no place in G's layout, and of A's largest element (×1e12 as u64).
pub static OUTSIDE: Mutex<f64> = Mutex::new(0.0);
pub static NS: AtomicU64 = AtomicU64::new(0);

pub fn install(f: Arc<Model>, hm: f64) {
    let _ = CTX.set(Check8 { f, hm });
}
pub fn set_order(order: u8) {
    ORDER.store(order, Ordering::Relaxed);
}
/// While set, every step is this module's (the existing step), not the prototype kernel: both halves of the pair alike.
pub static PLAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline]
pub(crate) fn plain() -> bool {
    PLAIN.load(Ordering::Relaxed)
}
#[inline]
pub(crate) fn on() -> bool {
    ORDER.load(Ordering::Relaxed) != 0 && CTX.get().is_some()
}

/// This thread's current middle node's slip operator and (1 − ½A), order 4 only.
struct Extra {
    slip: Vec<C64>,
    sminus: Vec<C64>,
}
thread_local! {
    static EXTRA: RefCell<Option<Extra>> = const { RefCell::new(None) };
}

// ---- small dense helpers (row-major) ----
#[derive(Clone)]
struct D {
    r: usize,
    c: usize,
    v: Vec<C64>,
}
impl D {
    fn zeros(r: usize, c: usize) -> D {
        D { r, c, v: vec![C64::ZERO; r * c] }
    }
    fn eye(n: usize) -> D {
        let mut d = D::zeros(n, n);
        for i in 0..n {
            d.v[i * n + i] = C64::ONE;
        }
        d
    }
    fn at(&self, i: usize, j: usize) -> C64 {
        self.v[i * self.c + j]
    }
    fn block(src: &[C64], n: usize, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) -> D {
        let (r, c) = (rows.len(), cols.len());
        let mut d = D::zeros(r, c);
        for (i, ii) in rows.clone().enumerate() {
            for (j, jj) in cols.clone().enumerate() {
                d.v[i * c + j] = src[ii * n + jj];
            }
        }
        d
    }
    fn mul(&self, b: &D) -> D {
        assert_eq!(self.c, b.r);
        if self.r * self.c * b.c > 20_000 {
            let (m, _) = motion_core::Mat::mul(&self.mat(), &b.mat());
            return D::of(&m);
        }
        let mut o = D::zeros(self.r, b.c);
        for i in 0..self.r {
            for k in 0..self.c {
                let a = self.v[i * self.c + k];
                if a == C64::ZERO {
                    continue;
                }
                for j in 0..b.c {
                    o.v[i * b.c + j] = o.v[i * b.c + j] + a * b.v[k * b.c + j];
                }
            }
        }
        o
    }
    fn adj(&self) -> D {
        let mut o = D::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                o.v[j * self.r + i] = self.v[i * self.c + j].conj();
            }
        }
        o
    }
    fn add(&self, b: &D) -> D {
        D { r: self.r, c: self.c, v: self.v.iter().zip(&b.v).map(|(x, y)| *x + *y).collect() }
    }
    fn sub(&self, b: &D) -> D {
        D { r: self.r, c: self.c, v: self.v.iter().zip(&b.v).map(|(x, y)| *x - *y).collect() }
    }
    fn scale(&self, s: C64) -> D {
        D { r: self.r, c: self.c, v: self.v.iter().map(|x| *x * s).collect() }
    }
    fn mat(&self) -> motion_core::Mat {
        motion_core::Mat { rows: self.r, cols: self.c, data: self.v.clone() }
    }
    fn of(m: &motion_core::Mat) -> D {
        D { r: m.rows, c: m.cols, v: m.data.clone() }
    }
    fn herm(&self) -> D {
        self.add(&self.adj()).scale(C64::real(0.5))
    }
}

/// A X − X B = C and Y A − B Y = C' by the two eigen-decompositions (A = U a U⁻¹, B = V b V⁻¹).
struct Syl {
    a: Vec<C64>,
    u: D,
    ui: D,
    b: Vec<C64>,
    w: D,
    wi: D,
}
impl Syl {
    fn new(a: &D, b: &D) -> Result<Syl, String> {
        let (ea, _) = eig_no_kappa(&a.mat()).map_err(|e| format!("check8 eig {e:?}"))?;
        let (eb, _) = eig_no_kappa(&b.mat()).map_err(|e| format!("check8 eig {e:?}"))?;
        Ok(Syl { a: ea.values, u: D::of(&ea.right), ui: D::of(&ea.left), b: eb.values, w: D::of(&eb.right), wi: D::of(&eb.left) })
    }
    /// A X − X B = C.
    fn right(&self, c: &D) -> D {
        let mut t = self.ui.mul(c).mul(&self.w);
        for i in 0..t.r {
            for j in 0..t.c {
                t.v[i * t.c + j] = t.v[i * t.c + j] / (self.a[i] - self.b[j]);
            }
        }
        self.u.mul(&t).mul(&self.wi)
    }
    /// Y A − B Y = C (Y is B-rows × A-cols).
    fn left(&self, c: &D) -> D {
        let mut t = self.wi.mul(c).mul(&self.u);
        for i in 0..t.r {
            for j in 0..t.c {
                t.v[i * t.c + j] = t.v[i * t.c + j] / (self.a[j] - self.b[i]);
            }
        }
        self.w.mul(&t).mul(&self.ui)
    }
}

/// The rewrite of a G model's middle node (module head). Precondition: `on()`, the node the G model's, unsplit.
pub(crate) fn rewrite(mid: &mut Node) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let ctx = CTX.get().expect("check8 installed");
    let order = ORDER.load(Ordering::Relaxed);
    let (r, kappa, t) = (mid.r, mid.kappa, mid.t);
    let f = ctx.f.point_node(r, kappa, t, Making { lift: false, probes: Probing::NONE })?;
    let nf = f.dimension();
    let n = mid.dimension();
    if n != motion_atom::GROUND || nf != motion_atom::STATES {
        return Err("check8: G of 8 states and F of 32 only".into());
    }
    let nq = nf - n;
    // F's rest slot with the Doppler frame on its diagonal.
    let waves = ctx.f.state_waves();
    let w: Vec<f64> = waves.iter().map(|k| ctx.hm * (k[0] * kappa[0] + k[1] * kappa[1] + k[2] * kappa[2] + 0.5 * (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]))).collect();
    let mut a: Vec<C64> = f.generator(0).to_vec();
    for s in 0..nf {
        a[s * nf + s] = a[s * nf + s] - C64::real(w[s]);
    }
    let hk = D::block(&a, nf, 0..n, 0..n);
    let v = D::block(&a, nf, n..nf, 0..n);
    let wk = D::block(&a, nf, 0..n, n..nf);
    let gq = D::block(&a, nf, n..nf, n..nf);
    let da: [Vec<C64>; 3] = std::array::from_fn(|i| f.gradient(i, 0).to_vec());
    let dhk: [D; 3] = std::array::from_fn(|i| D::block(&da[i], nf, 0..n, 0..n));
    let dv: [D; 3] = std::array::from_fn(|i| D::block(&da[i], nf, n..nf, 0..n));
    let dwk: [D; 3] = std::array::from_fn(|i| D::block(&da[i], nf, 0..n, n..nf));
    let dgq: [D; 3] = std::array::from_fn(|i| D::block(&da[i], nf, n..nf, n..nf));
    let syl = Syl::new(&gq, &hk)?;
    let m1 = syl.right(&v.scale(C64::real(-1.0)));
    let h2 = wk.mul(&m1);
    let dm1: [D; 3] = std::array::from_fn(|i| syl.right(&dv[i].scale(C64::real(-1.0)).sub(&dgq[i].mul(&m1)).add(&m1.mul(&dhk[i]))));
    let dh2: [D; 3] = std::array::from_fn(|i| dwk[i].mul(&m1).add(&wk.mul(&dm1[i])));
    let (m, dm) = if order == 4 {
        let m3 = syl.right(&m1.mul(&h2));
        let dm3: [D; 3] = std::array::from_fn(|i| syl.right(&dm1[i].mul(&h2).add(&m1.mul(&dh2[i])).sub(&dgq[i].mul(&m3)).add(&m3.mul(&dhk[i]))));
        (m1.add(&m3), std::array::from_fn::<D, 3, _>(|i| dm1[i].add(&dm3[i])))
    } else {
        (m1.clone(), dm1.clone())
    };
    let mut frame = D::zeros(n, n);
    for s in 0..n {
        frame.v[s * n + s] = C64::real(w[s]);
    }
    let red2 = hk.add(&wk.mul(&m1)).add(&frame);
    let red = hk.add(&wk.mul(&m)).add(&frame);
    let dred: [D; 3] = std::array::from_fn(|i| dhk[i].add(&dwk[i].mul(&m)).add(&wk.mul(&dm[i])));
    let dred2: [D; 3] = std::array::from_fn(|i| dhk[i].add(&dwk[i].mul(&m1)).add(&wk.mul(&dm1[i])));
    // The metric and the coordinates (order 4).
    let (am, dam) = if order == 4 {
        (m1.adj().mul(&m1), std::array::from_fn::<D, 3, _>(|i| dm1[i].adj().mul(&m1).add(&m1.adj().mul(&dm1[i]))))
    } else {
        (D::zeros(n, n), std::array::from_fn::<D, 3, _>(|_| D::zeros(n, n)))
    };
    let half = C64::real(0.5);
    let sminus = D::eye(n).sub(&am.scale(half));
    let gx = red.add(&am.mul(&red2).sub(&red2.mul(&am)).scale(half));
    let dgx: [D; 3] = std::array::from_fn(|i| dred[i].add(&dam[i].mul(&red2).add(&am.mul(&dred2[i])).sub(&dred2[i].mul(&am)).sub(&red2.mul(&dam[i])).scale(half)));
    // F's rest-slot channels reduced, per axis the dense total.
    let mut tot: [D; 3] = std::array::from_fn(|_| D::zeros(n, n));
    let mut dtot: [[D; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| D::zeros(n, n)));
    let mut lsum = D::zeros(n, n); // Σ L_x†L_x
    let mut dlsum: [D; 3] = std::array::from_fn(|_| D::zeros(n, n));
    for ch in f.channels() {
        for part in &ch.components {
            if part.slot != 0 {
                continue;
            }
            let lf = &part.value.data;
            let lkk = D::block(lf, nf, 0..n, 0..n);
            let lkq = D::block(lf, nf, 0..n, n..nf);
            let lr = lkk.add(&lkq.mul(&m));
            let lr2 = lkk.add(&lkq.mul(&m1));
            let lx = lr.mul(&sminus);
            let dlx: [D; 3] = std::array::from_fn(|i| {
                let g = &part.gradient[i].data;
                let dl = D::block(g, nf, 0..n, 0..n).add(&D::block(g, nf, 0..n, n..nf).mul(&m)).add(&lkq.mul(&dm[i]));
                dl.mul(&sminus).sub(&lr2.mul(&dam[i]).scale(half))
            });
            let ax = ch.axis;
            tot[ax] = tot[ax].add(&lx);
            for i in 0..3 {
                dtot[ax][i] = dtot[ax][i].add(&dlx[i]);
            }
            lsum = lsum.add(&lx.adj().mul(&lx));
            for i in 0..3 {
                dlsum[i] = dlsum[i].add(&dlx[i].adj().mul(&lx)).add(&lx.adj().mul(&dlx[i]));
            }
        }
    }
    let ih = C64::new(0.0, 0.5);
    let h = gx.add(&lsum.scale(ih)).herm();
    let dh: [D; 3] = std::array::from_fn(|i| dgx[i].add(&dlsum[i].scale(ih)).herm());
    // G's own rest-slot elements per (class, axis): the proportions.
    let nclass = mid.classes().len();
    let mut own: Vec<[Option<(Vec<C64>, [Vec<C64>; 3])>; 3]> = (0..nclass).map(|_| [None, None, None]).collect();
    let mut gtot: [Vec<C64>; 3] = std::array::from_fn(|_| vec![C64::ZERO; n * n]);
    let mut dgtot: [[Vec<C64>; 3]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| vec![C64::ZERO; n * n]));
    for ci in 0..nclass {
        let comps = mid.classes()[ci].components.len();
        for k in 0..comps {
            let (lay, vals, grads) = mid.component(ci, k);
            if lay.slot != 0 {
                continue;
            }
            let ax = lay.axis as usize;
            let entry = own[ci][ax].get_or_insert_with(|| (vec![C64::ZERO; n * n], std::array::from_fn(|_| vec![C64::ZERO; n * n])));
            for (e, &(b, aa)) in lay.entries.iter().enumerate() {
                let q = b as usize * n + aa as usize;
                entry.0[q] = entry.0[q] + vals[e];
                gtot[ax][q] = gtot[ax][q] + vals[e];
                for i in 0..3 {
                    entry.1[i][q] = entry.1[i][q] + grads[e][i];
                    dgtot[ax][i][q] = dgtot[ax][i][q] + grads[e][i];
                }
            }
        }
    }
    // A lift of the node's size where it has one (n_Q rows in F's Q order = the fold plan's q for the full set).
    let liftv: Option<Vec<C64>> = if mid.lift().is_some() { Some(m.mul(&sminus).v) } else { None };
    let _ = nq;
    let channels = |ci: usize, ax: usize| -> Option<(Vec<C64>, [Vec<C64>; 3])> {
        let (gv, gg) = own[ci][ax].as_ref()?;
        let mut val = vec![C64::ZERO; n * n];
        let mut grad: [Vec<C64>; 3] = std::array::from_fn(|_| vec![C64::ZERO; n * n]);
        for q in 0..n * n {
            let tg = gtot[ax][q];
            if tg.norm_sqr() == 0.0 {
                // no G element here: the dense total goes to the first class that holds the axis (counted outside below)
                continue;
            }
            let rho = tot[ax].v[q] / tg;
            val[q] = gv[q] * rho;
            for i in 0..3 {
                let drho = (dtot[ax][i].v[q] - rho * dgtot[ax][i][q]) / tg;
                grad[i][q] = gg[i][q] * rho + gv[q] * drho;
            }
        }
        Some((val, grad))
    };
    // What the dense totals hold where G has no element.
    let mut outside = 0.0f64;
    for ax in 0..3 {
        for q in 0..n * n {
            if gtot[ax][q].norm_sqr() == 0.0 {
                outside = outside.max(tot[ax].v[q].abs());
            }
        }
    }
    // G's structure: where G's rest slot and its gradients are exactly zero the dense values are dropped (the step's
    // blocks have no element between them), their largest modulus counted outside.
    let (mut h, mut dh) = (h, dh);
    {
        let g0 = mid.generator(0).to_vec();
        let gg: [Vec<C64>; 3] = std::array::from_fn(|i| mid.gradient(i, 0).to_vec());
        for q in 0..n * n {
            if g0[q] == C64::ZERO && gg.iter().all(|g| g[q] == C64::ZERO) {
                outside = outside.max(h.v[q].abs());
                h.v[q] = C64::ZERO;
                for i in 0..3 {
                    dh[i].v[q] = C64::ZERO;
                }
            }
        }
    }
    if std::env::var("ZLC_K8_DEBUG").is_ok() && CALLS.load(Ordering::Relaxed) < 3 {
        let g0 = mid.generator(0);
        let d0 = mid.decay(0);
        let hg: Vec<C64> = (0..n * n).map(|q| g0[q] + ih * d0[q]).collect();
        let dmax = (0..n * n).map(|q| (hg[q] - h.v[q]).abs()).fold(0.0, f64::max);
        let gmax = hg.iter().map(|z| z.abs()).fold(0.0, f64::max);
        eprintln!("CHECK8DBG order {order} |H - H_G| {dmax:.3e} of {gmax:.3e}; diag G {:?}", (0..n).map(|i| format!("{:.3}", hg[i * n + i].re)).collect::<Vec<_>>());
        eprintln!("CHECK8DBG            diag D {:?}", (0..n).map(|i| format!("{:.3}", h.v[i * n + i].re)).collect::<Vec<_>>());
        for ax in 0..3 {
            let dd = (0..n * n).map(|q| (tot[ax].v[q] - gtot[ax][q]).abs()).fold(0.0, f64::max);
            let gm = gtot[ax].iter().map(|z| z.abs()).fold(0.0, f64::max);
            eprintln!("CHECK8DBG axis {ax} channel total |D - G| {dd:.3e} of {gm:.3e}");
        }
        for i in 0..3 {
            let gg = mid.gradient(i, 0);
            let dd = (0..n * n).map(|q| (gg[q] - dh[i].v[q]).abs()).fold(0.0, f64::max);
            let gm = gg.iter().map(|z| z.abs()).fold(0.0, f64::max);
            eprintln!("CHECK8DBG grad {i} |dH - dH_G| {dd:.3e} of {gm:.3e}");
        }
    }
    // Research diagnosis (`ZLC_K8_ID`): `id` G's own values written back, `h` the dense H with G's channels, `l` G's H
    // with the dense channels.
    let idm = std::env::var("ZLC_K8_ID").unwrap_or_default();
    if idm == "id" || idm == "l" {
        let g0 = mid.generator(0);
        let d0 = mid.decay(0);
        h.v = (0..n * n).map(|q| g0[q] + ih * d0[q]).collect();
        for i in 0..3 {
            dh[i].v = mid.gradient(i, 0).to_vec();
        }
    }
    let own_ch = |ci: usize, ax: usize| -> Option<(Vec<C64>, [Vec<C64>; 3])> { own[ci][ax].clone() };
    let dhs: [&[C64]; 3] = [&dh[0].v, &dh[1].v, &dh[2].v];
    if idm == "id" || idm == "h" {
        mid.check8_rewrite(&h.v, dhs, &own_ch, None);
    } else {
        mid.check8_rewrite(&h.v, dhs, &channels, liftv.as_deref());
    }
    {
        let mut o = OUTSIDE.lock().unwrap();
        *o = o.max(outside);
    }
    let extra = if order == 4 {
        // N₁: N G_Q − H_K N = W.
        let n1 = syl.left(&wk);
        let slip = D::eye(n).add(&am.scale(half)).add(&n1.mul(&m1));
        Some(Extra { slip: slip.v, sminus: sminus.v })
    } else {
        None
    };
    EXTRA.with(|e| *e.borrow_mut() = extra);
    CALLS.fetch_add(1, Ordering::Relaxed);
    NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

/// The jump's slip on the landing state φ (normalized): x' = J φ, returned normalized with ln‖x'‖² (order 4); none
/// otherwise.
pub(crate) fn slip(x: &[C64]) -> Option<(Vec<C64>, f64)> {
    EXTRA.with(|e| {
        let e = e.borrow();
        let ex = e.as_ref()?;
        let n = x.len();
        let mut y = vec![C64::ZERO; n];
        for i in 0..n {
            for j in 0..n {
                y[i] = y[i] + ex.slip[i * n + j] * x[j];
            }
        }
        let nrm: f64 = y.iter().map(|c| c.norm_sqr()).sum();
        for c in y.iter_mut() {
            *c = c.scale(1.0 / nrm.sqrt());
        }
        SLIPS.fetch_add(1, Ordering::Relaxed);
        Some((y, nrm.ln()))
    })
}

/// The shown rows' ground amplitudes (1 − ½A)x (order 4); x itself otherwise.
pub(crate) fn shown(x: &[C64]) -> Vec<C64> {
    EXTRA.with(|e| {
        let e = e.borrow();
        match e.as_ref() {
            None => x.to_vec(),
            Some(ex) => {
                let n = x.len();
                (0..n).map(|i| (0..n).fold(C64::ZERO, |acc, j| acc + ex.sminus[i * n + j] * x[j])).collect()
            }
        }
    })
}

/// A non-G model's step: the thread's extra cleared.
pub(crate) fn clear() {
    EXTRA.with(|e| *e.borrow_mut() = None);
}

// ---------------------------------------------------------------------------------------------------------------
// The reading (`ORDER` = 10; CHECK_8state_model_error.md §3.2): no second trajectory. On every step of G's own
// trajectory, at its middle point, the ground block's generator of G (its node's rest slot and every channel
// component, the secular Liouvillian) and the drive series of the 32-state model F's Liouvillian on the ground block
// (Riccati graph ρ_full = ρ_P + Xρ_P, X = Σ_k X_k, Λ = L_PP + L_PQ X, orders 2, 4 and 8) are made; an unconditioned
// ground density matrix is carried by each through the step (e^{Λτ}, from the trajectory's own start state); at the
// reading steps each one's physical populations (ground block and, through X or G's lift, the excited ones,
// normalized by the physical trace) are recorded per (trajectory, time).

/// The readings: (trajectory, time, populations per model [G, O2, O4, O8] × 32).
pub static READINGS: Mutex<Vec<(u64, f64, [[f64; 32]; 4])>> = Mutex::new(Vec::new());
pub static READ_NS: AtomicU64 = AtomicU64::new(0);
pub static READ_CALLS: AtomicU64 = AtomicU64::new(0);
pub static READ_FAILS: AtomicU64 = AtomicU64::new(0);
/// The reading to order 6 too (its fourth model).
pub static K6: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The reading's parts (ns, thread time): F's node, the series, the carry.
pub static READ_PARTS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

struct Carry {
    traj: u64,
    t: f64,
    rho: [Vec<C64>; 4],
    /// The step's end state, committed when the next step starts there: (t_end, ρ's, the stops' times, populations).
    pending: Option<(f64, [Vec<C64>; 4], Vec<f64>, [[f64; 32]; 4])>,
}
thread_local! {
    static CARRY: RefCell<Option<Carry>> = const { RefCell::new(None) };
}

pub(crate) fn reading_on() -> bool {
    ORDER.load(Ordering::Relaxed) == 10 && CTX.get().is_some()
}

fn commit(c: &mut Carry) {
    if let Some((t_end, rho, stops, pops)) = c.pending.take() {
        c.t = t_end;
        c.rho = rho;
        if !stops.is_empty() {
            let mut r = READINGS.lock().unwrap();
            for t in stops {
                r.push((c.traj, t, pops));
            }
        }
    }
}

/// At the end of a run, every thread's pending step committed (the trajectories' last steps).
pub fn flush() {
    CARRY.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            commit(c);
        }
    });
}

/// The Liouvillian (row-major vec, n² × n²) of Ĝ and the channels: −i(Ĝρ − ρĜ†) + Σ LρL†.
fn liou(g: &D, ls: &[D]) -> D {
    let n = g.r;
    let nn = n * n;
    let mut l = D::zeros(nn, nn);
    let mi = C64::new(0.0, -1.0);
    for i in 0..n {
        for j in 0..n {
            let row = i * n + j;
            for k in 0..n {
                // Ĝ ρ: (i,j) += Ĝ[i,k] ρ[k,j]
                let x = g.at(i, k);
                if x != C64::ZERO {
                    l.v[row * nn + k * n + j] = l.v[row * nn + k * n + j] + mi * x;
                }
                // −ρ Ĝ†: (i,j) −= ρ[i,k] conj(Ĝ[j,k])
                let y = g.at(j, k).conj();
                if y != C64::ZERO {
                    l.v[row * nn + i * n + k] = l.v[row * nn + i * n + k] - mi * y;
                }
            }
        }
    }
    for lc in ls {
        for i in 0..n {
            for k in 0..n {
                let a = lc.at(i, k);
                if a == C64::ZERO {
                    continue;
                }
                for j in 0..n {
                    for m in 0..n {
                        let b = lc.at(j, m).conj();
                        if b == C64::ZERO {
                            continue;
                        }
                        l.v[(i * n + j) * nn + k * n + m] = l.v[(i * n + j) * nn + k * n + m] + a * b;
                    }
                }
            }
        }
    }
    l
}

/// e^{Λτ}ρ by Λ's eigen-decomposition.
fn propagate(lam: &D, tau: f64, rho: &[C64]) -> Result<Vec<C64>, String> {
    let (e, _) = eig_no_kappa(&lam.mat()).map_err(|e| format!("check8 eig {e:?}"))?;
    let (s, si) = (D::of(&e.right), D::of(&e.left));
    let x = D { r: rho.len(), c: 1, v: rho.to_vec() };
    let mut y = si.mul(&x);
    for (k, l) in e.values.iter().enumerate() {
        y.v[k] = y.v[k] * (*l * C64::real(tau)).exp();
    }
    Ok(s.mul(&y).v)
}

/// The step's reading (module head of this part). Precondition: `reading_on()`, G's middle node.
pub(crate) fn reading(mid: &Node, model: &Model, traj: u64, t0: f64, tau: f64, psi: &[C64], stops: &[f64]) -> Result<(), String> {
    let clock = std::time::Instant::now();
    let ctx = CTX.get().expect("check8 installed");
    let n = mid.dimension();
    let (r, kappa, t) = (mid.r, mid.kappa, mid.t);
    let n2 = n * n;
    // The carry: a new trajectory starts from its start state; a retried step drops the pending end.
    CARRY.with(|cell| -> Result<(), String> {
        let mut cell = cell.borrow_mut();
        let fresh = match cell.as_ref() {
            Some(c) => c.traj != traj,
            None => true,
        };
        if fresh {
            if let Some(c) = cell.as_mut() {
                commit(c);
            }
            let mut rho = vec![C64::ZERO; n2];
            let norm: f64 = psi.iter().map(|z| z.norm_sqr()).sum();
            for i in 0..n {
                for j in 0..n {
                    rho[i * n + j] = psi[i] * psi[j].conj() * C64::real(1.0 / norm);
                }
            }
            *cell = Some(Carry { traj, t: t0, rho: [rho.clone(), rho.clone(), rho.clone(), rho], pending: None });
        }
        let c = cell.as_mut().unwrap();
        if let Some(p) = &c.pending {
            if (p.0 - t0).abs() <= 1e-9 * (1.0 + t0.abs()) {
                commit(c);
            } else {
                c.pending = None;
            }
        }
        if (c.t - t0).abs() > 1e-9 * (1.0 + t0.abs()) {
            return Err(format!("check8 reading: carry at {} but the step starts at {t0}", c.t));
        }
        // G's ground generator, the Doppler frame on its diagonal.
        let hm = ctx.hm;
        let wv = |k: &motion_core::Vec3| hm * (k[0] * kappa[0] + k[1] * kappa[1] + k[2] * kappa[2] + 0.5 * (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]));
        let mut gg = D { r: n, c: n, v: mid.generator(0).to_vec() };
        for (s, k) in model.state_waves().iter().enumerate() {
            gg.v[s * n + s] = gg.v[s * n + s] - C64::real(wv(k));
        }
        let gls: Vec<D> = mid.channels().iter().flat_map(|ch| ch.components.iter().map(|p| D::of(&p.value))).collect();
        let lam_g = liou(&gg, &gls);
        // F's node and its drive series on the ground block.
        let tf = std::time::Instant::now();
        let f = ctx.f.point_node(r, kappa, t, Making { lift: false, probes: Probing::NONE })?;
        READ_PARTS[0].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let ts = std::time::Instant::now();
        let nf = f.dimension();
        let nq = nf - n;
        let mut a = D { r: nf, c: nf, v: f.generator(0).to_vec() };
        for (s, k) in ctx.f.state_waves().iter().enumerate() {
            a.v[s * nf + s] = a.v[s * nf + s] - C64::real(wv(k));
        }
        let hk = D::block(&a.v, nf, 0..n, 0..n);
        let w = D::block(&a.v, nf, 0..n, n..nf);
        let v = D::block(&a.v, nf, n..nf, 0..n);
        let gq = D::block(&a.v, nf, n..nf, n..nf);
        let fch: Vec<(D, D)> = f
            .channels()
            .iter()
            .flat_map(|ch| ch.components.iter().map(|p| (D::block(&p.value.data, nf, 0..n, 0..n), D::block(&p.value.data, nf, 0..n, n..nf))))
            .collect();
        // D on P.
        let lkk: Vec<D> = fch.iter().map(|x| x.0.clone()).collect();
        let dmat = liou(&hk, &lkk);
        let (ed, _) = eig_no_kappa(&dmat.mat()).map_err(|e| format!("check8 eig {e:?}"))?;
        let (ds, dsi) = (D::of(&ed.right), D::of(&ed.left));
        let ehk = eig_no_kappa(&hk.mat()).map_err(|e| format!("check8 eig {e:?}"))?.0;
        let ehka = eig_no_kappa(&hk.adj().mat()).map_err(|e| format!("check8 eig {e:?}"))?.0;
        let egq = eig_no_kappa(&gq.mat()).map_err(|e| format!("check8 eig {e:?}"))?.0;
        let egqa = eig_no_kappa(&gq.adj().mat()).map_err(|e| format!("check8 eig {e:?}"))?.0;
        // Q's flat layout: eg (nq×n) | ge (n×nq) | ee (nq×nq); a map from P is a dense (dq × n²) matrix, column ab.
        let (seg, sge, see) = (nq * n, n * nq, nq * nq);
        let dq = seg + sge + see;
        let split = |col: &[C64]| -> (D, D, D) {
            (D { r: nq, c: n, v: col[..seg].to_vec() }, D { r: n, c: nq, v: col[seg..seg + sge].to_vec() }, D { r: nq, c: nq, v: col[seg + sge..].to_vec() })
        };
        let join = |eg: &D, ge: &D, ee: &D, out: &mut [C64]| {
            out[..seg].copy_from_slice(&eg.v);
            out[seg..seg + sge].copy_from_slice(&ge.v);
            out[seg + sge..].copy_from_slice(&ee.v);
        };
        let column = |m: &D, j: usize| -> Vec<C64> { (0..m.r).map(|i| m.v[i * m.c + j]).collect() };
        let set_column = |m: &mut D, j: usize, col: &[C64]| {
            for i in 0..m.r {
                m.v[i * m.c + j] = col[i];
            }
        };
        let mi = C64::new(0.0, -1.0);
        let pi = C64::new(0.0, 1.0);
        let solve2 = |left: &motion_core::Eig, right: &motion_core::Eig, cmat: &D, delta: C64| -> D {
            let (u, ui) = (D::of(&left.right), D::of(&left.left));
            let (rr, rri) = (D::of(&right.right), D::of(&right.left));
            let mut tm = ui.mul(cmat).mul(&rr);
            for i in 0..tm.r {
                for j in 0..tm.c {
                    tm.v[i * tm.c + j] = tm.v[i * tm.c + j] / (mi * (left.values[i] - right.values[j]) - delta);
                }
            }
            u.mul(&tm).mul(&rri)
        };
        // A X − X D = C in D's eigenbasis: C̃ = C S, column j blockwise, X = X̃ S⁻¹.
        let syl = |c: &D| -> D {
            let ct = c.mul(&ds);
            let mut yt = D::zeros(dq, n2);
            for j in 0..n2 {
                let (eg, ge, ee) = split(&column(&ct, j));
                let dlt = ed.values[j];
                let mut col = vec![C64::ZERO; dq];
                join(&solve2(&egq, &ehka, &eg, dlt), &solve2(&ehk, &egqa, &ge, dlt), &solve2(&egq, &egqa, &ee, dlt), &mut col);
                set_column(&mut yt, j, &col);
            }
            yt.mul(&dsi)
        };
        let vd = v.adj();
        let wd = w.adj();
        // R0 + B1 (from Q to P) and E1 (Q to Q) applied column by column.
        let r0 = |eg: &D, ge: &D, ee: &D| {
            let mut acc = D::zeros(n, n);
            for (lk, lq) in &fch {
                acc = acc.add(&lk.mul(ge).mul(&lq.adj())).add(&lq.mul(eg).mul(&lk.adj())).add(&lq.mul(ee).mul(&lq.adj()));
            }
            acc
        };
        let b1 = |eg: &D, ge: &D| w.mul(eg).sub(&ge.mul(&wd)).scale(mi);
        // R0 and B1 as dense (n² × dq) matrices, once a node.
        let mut r0m = D::zeros(n2, dq);
        for (lk, lq) in &fch {
            for a_ in 0..n {
                for b_ in 0..n {
                    let row = (a_ * n + b_) * dq;
                    for e in 0..nq {
                        let la = lq.v[a_ * nq + e];
                        let lb = lq.v[b_ * nq + e].conj();
                        for g in 0..n {
                            // eg (e, g): lq[a,e]·conj(lk[b,g]); ge (g, e): lk[a,g]·conj(lq[b,e])
                            r0m.v[row + e * n + g] = r0m.v[row + e * n + g] + la * lk.v[b_ * n + g].conj();
                            r0m.v[row + seg + g * nq + e] = r0m.v[row + seg + g * nq + e] + lk.v[a_ * n + g] * lb;
                        }
                        if la != C64::ZERO {
                            for e2 in 0..nq {
                                r0m.v[row + seg + sge + e * nq + e2] = r0m.v[row + seg + sge + e * nq + e2] + la * lq.v[b_ * nq + e2].conj();
                            }
                        }
                    }
                }
            }
        }
        let mut b1m = D::zeros(n2, dq);
        for a_ in 0..n {
            for b_ in 0..n {
                let row = (a_ * n + b_) * dq;
                for e in 0..nq {
                    // −i W[a,e] x_eg[e,b]
                    b1m.v[row + e * n + b_] = b1m.v[row + e * n + b_] + mi * w.v[a_ * nq + e];
                    // +i x_ge[a,e] conj(W[b,e])
                    b1m.v[row + seg + a_ * nq + e] = b1m.v[row + seg + a_ * nq + e] + pi * w.v[b_ * nq + e].conj();
                }
            }
        }
        let to_p = |x: &D, with_r0: bool, with_b1: bool| -> D {
            if with_r0 && !with_b1 {
                return r0m.mul(x);
            }
            if with_b1 && !with_r0 {
                return b1m.mul(x);
            }
            let mut m = D::zeros(n2, n2);
            for j in 0..n2 {
                let (eg, ge, ee) = split(&column(x, j));
                let mut img = D::zeros(n, n);
                if with_r0 {
                    img = img.add(&r0(&eg, &ge, &ee));
                }
                if with_b1 {
                    img = img.add(&b1(&eg, &ge));
                }
                set_column(&mut m, j, &img.v);
            }
            m
        };
        let e1 = |x: &D| -> D {
            let mut m = D::zeros(dq, n2);
            for j in 0..n2 {
                let (_eg, ge, ee) = split(&column(x, j));
                let eg = _eg;
                let mut col = vec![C64::ZERO; dq];
                join(&ee.mul(&wd).scale(pi), &w.mul(&ee).scale(mi), &v.mul(&ge).sub(&eg.mul(&vd)).scale(mi), &mut col);
                set_column(&mut m, j, &col);
            }
            m
        };
        // C1: column ab = (eg: −iV E_ab, ge: +i E_ab V†) — the first order's right side is −C1.
        let mut c1m = D::zeros(dq, n2);
        for ab in 0..n2 {
            let mut e = D::zeros(n, n);
            e.v[ab] = C64::ONE;
            let mut col = vec![C64::ZERO; dq];
            join(&v.mul(&e).scale(pi), &e.mul(&vd).scale(mi), &D::zeros(nq, nq), &mut col);
            set_column(&mut c1m, ab, &col);
        }
        // `ZLC_K8_K6`: the series to order 6 too (the fourth model O6: the reading's own truncation, two passes).
        let six = K6.load(Ordering::Relaxed);
        let kmax: usize = if six { 6 } else { 4 };
        let mut xs: Vec<D> = vec![D::zeros(0, 0), syl(&c1m)];
        let mut pr: Vec<D> = vec![D::zeros(0, 0), to_p(&xs[1], true, false)];
        let mut pb: Vec<D> = vec![D::zeros(0, 0), to_p(&xs[1], false, true)];
        for k in 2..=kmax {
            let mut c = e1(&xs[k - 1]).scale(C64::real(-1.0));
            for i in 1..k {
                // X_i (R0 X_{k−i} + B1 X_{k−1−i})
                let mut inner = pr[k - i].clone();
                if k - 1 - i >= 1 {
                    inner = inner.add(&pb[k - 1 - i]);
                }
                c = c.add(&xs[i].mul(&inner));
            }
            xs.push(syl(&c));
            pr.push(to_p(&xs[k], true, false));
            pb.push(to_p(&xs[k], false, true));
        }
        let mut lam = dmat.clone();
        let mut lams: Vec<D> = Vec::new();
        for k in 1..=kmax {
            lam = lam.add(&pr[k]);
            if k >= 2 {
                lam = lam.add(&pb[k - 1]);
            }
            if k == 2 || k == 4 || k == 6 {
                lams.push(lam.clone());
            }
        }
        if !six {
            lams.push(lams[1].clone());
        }
        READ_PARTS[1].fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let tp = std::time::Instant::now();
        // Propagate the four.
        let mut next: [Vec<C64>; 4] = std::array::from_fn(|_| Vec::new());
        next[0] = propagate(&lam_g, tau, &c.rho[0])?;
        for m in 0..3 {
            next[m + 1] = propagate(&lams[m], tau, &c.rho[m + 1])?;
        }
        // Populations at the step's end where it reads.
        let mut pops = [[0.0f64; 32]; 4];
        if !stops.is_empty() {
            // G: ground diagonal and the lift's M ρ M†, normalized.
            let rg = D { r: n, c: n, v: next[0].clone() };
            let mut p = [0.0f64; 32];
            for i in 0..n {
                p[i] = rg.v[i * n + i].re;
            }
            if let Some((lift, _)) = mid.lift() {
                let q = lift.len() / n;
                let mm = D { r: q, c: n, v: lift.to_vec() };
                let ex = mm.mul(&rg).mul(&mm.adj());
                let qs = &model.fold_plan().q;
                for (k, &s) in qs.iter().enumerate().take(q) {
                    p[s] = ex.v[k * q + k].re;
                }
            }
            let tot: f64 = p.iter().sum();
            for x in p.iter_mut() {
                *x /= tot;
            }
            pops[0] = p;
            for (mi_, kk) in [2usize, 4, if six { 6 } else { 4 }].iter().enumerate() {
                let rp = D { r: n, c: n, v: next[mi_ + 1].clone() };
                let mut xsum = D::zeros(dq, n2);
                for k in 1..=*kk {
                    xsum = xsum.add(&xs[k]);
                }
                let img = xsum.mul(&D { r: n2, c: 1, v: rp.v.clone() });
                let mut p = [0.0f64; 32];
                for i in 0..n {
                    p[i] = rp.v[i * n + i].re;
                }
                for e in 0..nq {
                    p[n + e] = img.v[seg + sge + e * nq + e].re;
                }
                let tot: f64 = p.iter().sum();
                for x in p.iter_mut() {
                    *x /= tot;
                }
                pops[mi_ + 1] = p;
            }
        }
        READ_PARTS[2].fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        c.pending = Some((t0 + tau, next, stops.to_vec(), pops));
        Ok(())
    })?;
    READ_CALLS.fetch_add(1, Ordering::Relaxed);
    READ_NS.fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}
