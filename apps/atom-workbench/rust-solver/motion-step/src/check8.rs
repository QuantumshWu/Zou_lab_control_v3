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
