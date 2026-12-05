//! The closed form of a step (or a piece of it) with no coupling inside it (FINAL_8state_pipeline §2.4; the
//! derivation LIMIT_F_stepkernel.md, round 26). With no beat slot carrying a number (or all of them booked), y is
//! constant over the step, x(s) = V E(s) y, E = e^{-iΛs}, and everything the step reads is a closed form in y and N(s) = ‖x(s)‖²:
//! - the law ln N(s)/N(0) and x(s) exactly at any s (the jump search, the readings, the middle and the end);
//! - the kick's pair sums Ŝ_ab = y_a ȳ_b ∫ e^{-iΔ_ab s} env_ab(s) ds, env_ab = e^{(Im λ_a + Im λ_b)s}/N(s), by the
//!   envelope's Legendre projection on m Gauss nodes and each pair's exact moments ∫P_l e^{-iκt} = 2(-i)^l j_l(κ):
//!   every pair the same way (no "on the nodes" against Filon, no cap, no rule).
//! N's own off-diagonal (non-orthogonal) components oscillate at the pairs' frequencies with relative size ε_cd up to
//! ~0.09 (tilt0): those m nodes resolve stay in the envelope; those they do not and whose square fits the account
//! are taken out of it and carried exactly to first order (-N_f/N_s², each term its own exact moments), each term
//! carried or booked by its bound. m from the account: the fewest that resolve every component whose square does not
//! fit, then +2 while the estimate (envelope truncation against the pair's own j_l, the booked terms, ε²) exceeds
//! tol times the kick's unit (the step's force scale times the piece's length, `kernel::force_scale`). One routine for
//! any piece: the whole step, the piece before a jump, the piece after it.
use motion_core::C64;

/// The most nodes a piece's kick takes: an accounting rule, not a capacity. The order loop (`kick_on`) raises m by 2
/// while its estimate exceeds b times the kick's unit and stops below this many nodes; the step books max(est/unit, b)·length
/// whatever m it stopped at, so a piece that stops here carries its own estimate in the account, booked as it is. Every
/// buffer is sized by the m the piece takes, not by this number.
const MOST_NODES: usize = 40;

/// The kick's unit on a piece: `unit_kick` (the force scale times the length) where given, else the kick's size; never
/// zero (a piece whose forms are all zero has no kick and no error, its estimate 0 over the least positive number).
fn unit(unit_kick: f64, kick: &[f64; 3]) -> f64 {
    let u = if unit_kick > 0.0 { unit_kick } else { kick.iter().fold(0.0f64, |a, b| a.max(b.abs())) };
    u.max(f64::MIN_POSITIVE)
}

/// A power of two past which the downward Bessel recurrence is scaled back by `SHRINK` (exactly, as a power of two:
/// the normalized values are the same bits): far below overflow for any step of the recurrence between two checks.
const BIG: f64 = 4.149515568880993e180; // 2^600
const SHRINK: f64 = 2.409919865102884e-181; // 2^-600

#[derive(Clone)]
pub(crate) struct Closed {
    pub n: usize,
    pub lam: Vec<C64>,
    pub v: Vec<C64>,
    pub w: Vec<C64>,
    /// the upper pairs a ≤ b within a block, as index arrays, and whether diagonal
    pub pa: Vec<usize>,
    pub pb: Vec<usize>,
    pub diag: Vec<bool>,
    pub nup: usize,
    /// per upper pair: the metric M_ab = (V†V)_ab, the kick's weights F_i[b][a], F_i[a][b]
    pub mab: Vec<C64>,
    pub fba: [Vec<C64>; 3],
    pub fab: [Vec<C64>; 3],
    pub fw: Vec<f64>,
    pub y: Vec<C64>,
    pub n0: f64,
    /// Legendre tables per m: L[m][l*m + i] = w_i (2l+1) P_l(t_i), and the nodes
    pub leg: Vec<Vec<f64>>,
    pub nodes: Vec<Vec<f64>>,
    pub tol: f64,
    /// the last kick's estimate (over the kick's unit) and m
    pub est: f64,
    pub m: usize,
    pub kick: [f64; 3],
    pub scale_now: f64,
    pub m_req: usize,
    pub m_floor: usize,
    pub kap: Vec<f64>,
    pub epsc: Vec<f64>,
    pub lres: Vec<usize>,
    pub b_jt: Vec<f64>,
    pub b_er: Vec<f64>,
    pub b_ei: Vec<f64>,
    pub b_or: Vec<f64>,
    pub b_oi: Vec<f64>,
    pub b_env: Vec<f64>,
    pub b_bl: Vec<f64>,
    pub b_terms: Vec<(f64, u32, u32, bool)>,
    /// The working vectors, sized by the step (states, upper pairs, nodes) and reused step after step.
    sc: Scratch,
}

/// `Closed`'s working vectors (module documentation): per state, per upper pair, per node.
#[derive(Clone, Default)]
struct Scratch {
    u: Vec<C64>,
    er: Vec<f64>,
    ei: Vec<f64>,
    or_: Vec<f64>,
    oi: Vec<f64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    vb: Vec<C64>,
    mm: Vec<C64>,
    ff: [Vec<C64>; 3],
    gb: Vec<C64>,
    t: Vec<C64>,
    fast: Vec<usize>,
    isfast: Vec<bool>,
    wgtp: Vec<f64>,
    ur: Vec<[f64; 4]>,
    ui: Vec<[f64; 4]>,
    g4: Vec<[f64; 4]>,
    zero: Vec<f64>,
    ki: Vec<f64>,
    pim: Vec<f64>,
    cr: Vec<f64>,
    ci: Vec<f64>,
    sr: Vec<f64>,
    si: Vec<f64>,
    shat: Vec<C64>,
    od: Vec<usize>,
    dn: Vec<usize>,
    ug: Vec<usize>,
    inv: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    sg: Vec<f64>,
    base: Vec<f64>,
    dabh: Vec<f64>,
    j: Vec<f64>,
    w: Vec<f64>,
    bq: Vec<f64>,
    order: Vec<u32>,
    cnt: Vec<u32>,
    start: Vec<u32>,
}

/// `v` cleared and refilled with `len` copies of `x`.
fn fill<T: Clone>(v: &mut Vec<T>, len: usize, x: T) {
    v.clear();
    v.resize(len, x);
}

/// `v` to `len` places, those it had kept as they are (no pass over them): for a vector whose every place is written
/// before it is read.
fn size<T: Clone + Default>(v: &mut Vec<T>, len: usize) {
    v.resize(len, T::default());
}

impl Default for Closed {
    fn default() -> Closed {
        Closed {
            n: 0,
            lam: Vec::new(),
            v: Vec::new(),
            w: Vec::new(),
            pa: Vec::new(),
            pb: Vec::new(),
            diag: Vec::new(),
            nup: 0,
            mab: Vec::new(),
            fba: [Vec::new(), Vec::new(), Vec::new()],
            fab: [Vec::new(), Vec::new(), Vec::new()],
            fw: Vec::new(),
            y: Vec::new(),
            n0: 0.0,
            leg: Vec::new(),
            nodes: Vec::new(),
            tol: 1e-8,
            est: 0.0,
            m: 0,
            kick: [0.0; 3],
            scale_now: 0.0,
            m_req: 0,
            m_floor: 4,
            kap: Vec::new(),
            epsc: Vec::new(),
            lres: Vec::new(),
            b_jt: Vec::new(),
            b_er: Vec::new(),
            b_ei: Vec::new(),
            b_or: Vec::new(),
            b_oi: Vec::new(),
            b_env: Vec::new(),
            b_bl: Vec::new(),
            b_terms: Vec::new(),
            sc: Scratch::default(),
        }
    }
}

/// j_0 … j_{m-1}(x) (spherical Bessel functions of the first kind) into out[..m], given sin x, cos x; Miller's
/// downward recurrence below |x| = m, upward above, the series for |x| < 1e-3. Any m: the downward recurrence is
/// scaled back by an exact power of two past `BIG`.
#[inline]
pub(crate) fn sbessel(x: f64, sn: f64, cs: f64, m: usize, out: &mut [f64]) {
    let ax = x.abs();
    let (s, c) = (sn * x.signum(), cs);
    if ax < 1e-3 {
        let x2 = ax * ax;
        let mut p = 1.0f64;
        let mut df = 1.0f64;
        for l in 0..m {
            df *= (2 * l + 1) as f64;
            out[l] = p / df * (1.0 - x2 / (2.0 * (2 * l + 3) as f64) + x2 * x2 / (8.0 * ((2 * l + 3) * (2 * l + 5)) as f64));
            p *= ax;
        }
    } else {
        let inv = 1.0 / ax;
        let j0 = s * inv;
        let j1 = (s * inv - c) * inv;
        if ax >= m as f64 {
            out[0] = j0;
            if m > 1 {
                out[1] = j1;
            }
            for l in 1..m.saturating_sub(1) {
                out[l + 1] = (2 * l + 1) as f64 * inv * out[l] - out[l - 1];
            }
        } else {
            // from 1e-300 at top = m + 16 + |x|; every 16 levels, past `BIG`, the recurrence and what it stored are
            // scaled back exactly: 16 levels grow it by at most ((2·top + 1)/10⁻³)^16 < 10^120, below overflow's
            // 10^308/BIG for any top below 10⁴
            // (the level's factor 2l + 1 carried as a float, exact, stepped down by 2)
            let top = m + 16 + ax as usize;
            let (mut f1, mut f0) = (0.0f64, 1e-300f64);
            let mut l = top;
            let mut k = (2 * top + 1) as f64;
            while l > m {
                let e = l.saturating_sub(16).max(m);
                for _ in e..l {
                    let fm = k * inv * f0 - f1;
                    f1 = f0;
                    f0 = fm;
                    k -= 2.0;
                }
                l = e;
                if f0.abs() > BIG {
                    f0 *= SHRINK;
                    f1 *= SHRINK;
                }
            }
            // now f0 = j_m (unnormalized), f1 = j_{m+1}
            let out = &mut out[..m];
            while l >= 1 {
                let e = l.saturating_sub(16);
                for v in out[e..l].iter_mut().rev() {
                    let fm = k * inv * f0 - f1;
                    f1 = f0;
                    f0 = fm;
                    *v = f0;
                    k -= 2.0;
                }
                l = e;
                if f0.abs() > BIG {
                    f0 *= SHRINK;
                    f1 *= SHRINK;
                    for v in out[l..].iter_mut() {
                        *v *= SHRINK;
                    }
                }
            }
            let norm = if j0.abs() > j1.abs() { j0 / out[0] } else { j1 / out[1] };
            for v in out[..m].iter_mut() {
                *v *= norm;
            }
        }
    }
    if x < 0.0 {
        for l in (1..m).step_by(2) {
            out[l] = -out[l];
        }
    }
}

/// Σ_l (−i)^l j_l B_l.
#[inline(always)]
fn contract(j: &[f64], b: &[f64], m: usize) -> C64 {
    let (mut r0, mut r2, mut i1, mut i3) = (0.0, 0.0, 0.0, 0.0);
    let mut l = 0;
    while l + 3 < m {
        r0 += j[l] * b[l];
        i1 += j[l + 1] * b[l + 1];
        r2 += j[l + 2] * b[l + 2];
        i3 += j[l + 3] * b[l + 3];
        l += 4;
    }
    while l < m {
        let v = j[l] * b[l];
        match l & 3 {
            0 => r0 += v,
            1 => i1 += v,
            2 => r2 += v,
            _ => i3 += v,
        }
        l += 1;
    }
    C64::new(r0 - r2, i3 - i1)
}

/// The kick from the pair sums Ŝ_p (one per upper pair): −Σ_p Re(F_i[b][a] Ŝ_p), plus Re(F_i[a][b] Ŝ̄_p) off the
/// diagonal.
#[inline(always)]
fn contract_kick(fba: &[Vec<C64>; 3], fab: &[Vec<C64>; 3], diag: &[bool], shat: &[C64]) -> [f64; 3] {
    let nup = shat.len();
    let fba = [&fba[0][..nup], &fba[1][..nup], &fba[2][..nup]];
    let fab = [&fab[0][..nup], &fab[1][..nup], &fab[2][..nup]];
    let diag = &diag[..nup];
    let mut kick = [0.0f64; 3];
    for p in 0..nup {
        for i in 0..3 {
            let mut f = (fba[i][p] * shat[p]).re;
            if !diag[p] {
                f += (fab[i][p] * shat[p].conj()).re;
            }
            kick[i] -= f;
        }
    }
    kick
}

impl Closed {
    /// The step's decomposition from the kernel (its lam, v, w, centred per block) and the step's forms
    /// F_i = V† ∂_iG V on the upper pairs (∂_iG V once per block column, then one dot per pair).
    pub fn prepare(&mut self, k: &crate::kernel::Kernel, inp: &crate::kernel::StepIn) {
        // no memory across steps (a step depends on its own inputs alone; the threads take steps in any order)
        self.m_floor = 0;
        let n = inp.n;
        self.n = n;
        self.lam.clone_from(&k.lam);
        self.v.clone_from(&k.v);
        self.w.clone_from(&k.w);
        fill(&mut self.y, n, C64::ZERO);
        // the upper pairs a ≤ b of every block, each place written below
        let nup: usize = inp.blocks.iter().map(|b| b.len() * (b.len() + 1) / 2).sum();
        self.nup = nup;
        size(&mut self.pa, nup);
        size(&mut self.pb, nup);
        size(&mut self.diag, nup);
        size(&mut self.mab, nup);
        size(&mut self.fw, nup);
        for i in 0..3 {
            size(&mut self.fba[i], nup);
            size(&mut self.fab[i], nup);
        }
        let mut p = 0;
        let gm = &inp.grads[0];
        let sc = &mut self.sc;
        for blk in inp.blocks {
            // the block in local indices: V_b, ∂_iG_b; M = V_b†V_b, F_i = V_b†(∂_iG_b V_b), all bs × bs
            let bs = blk.len();
            let bb = bs * bs;
            size(&mut sc.vb, bb);
            size(&mut sc.mm, bb);
            size(&mut sc.gb, bb);
            fill(&mut sc.t, bb, C64::ZERO);
            let (vb, mm, gb, t) = (&mut sc.vb[..bb], &mut sc.mm[..bb], &mut sc.gb[..bb], &mut sc.t[..bb]);
            for (r, &pr) in blk.iter().enumerate() {
                for (c, &pc) in blk.iter().enumerate() {
                    vb[r * bs + c] = self.v[pr * n + pc];
                }
            }
            for a in 0..bs {
                for b in a..bs {
                    let mut s = C64::ZERO;
                    for r in 0..bs {
                        s = s.mul_add(vb[r * bs + a].conj(), vb[r * bs + b]);
                    }
                    mm[a * bs + b] = s;
                }
            }
            for i in 0..3 {
                let g = gm[i];
                for (r, &pr) in blk.iter().enumerate() {
                    for (c, &pc) in blk.iter().enumerate() {
                        gb[r * bs + c] = g[pr * n + pc];
                    }
                }
                t.fill(C64::ZERO);
                for (t_r, g_r) in t.chunks_exact_mut(bs).zip(gb.chunks_exact(bs)) {
                    for (&gq, v_q) in g_r.iter().zip(vb.chunks_exact(bs)) {
                        for (ta, &va) in t_r.iter_mut().zip(v_q) {
                            *ta = ta.mul_add(gq, va);
                        }
                    }
                }
                fill(&mut sc.ff[i], bb, C64::ZERO);
                let ff = &mut sc.ff[i][..bb];
                for (b, f_b) in ff.chunks_exact_mut(bs).enumerate() {
                    for (v_r, t_r) in vb.chunks_exact(bs).zip(t.chunks_exact(bs)) {
                        let vc = v_r[b].conj();
                        for (fa, &ta) in f_b.iter_mut().zip(t_r) {
                            *fa = fa.mul_add(vc, ta);
                        }
                    }
                }
            }
            let mm = &sc.mm;
            for a in 0..bs {
                for b in a..bs {
                    self.pa[p] = blk[a];
                    self.pb[p] = blk[b];
                    self.diag[p] = a == b;
                    self.mab[p] = mm[a * bs + b];
                    let mut fw = 0.0f64;
                    for i in 0..3 {
                        let (fba, fab) = (sc.ff[i][b * bs + a], sc.ff[i][a * bs + b]);
                        self.fba[i][p] = fba;
                        self.fab[i][p] = fab;
                        fw = fw.max(fba.abs() + if a == b { 0.0 } else { fab.abs() });
                    }
                    self.fw[p] = fw;
                    p += 1;
                }
            }
        }
        fill(&mut self.kap, nup, 0.0);
        fill(&mut self.epsc, nup, 0.0);
        fill(&mut self.lres, nup, 0);
        self.tol = inp.tol;
        // the step's working vectors, sized here once for every piece and every kick of the step: per state (twice
        // the states for the two ends), per upper pair, per off-diagonal pair; `zero` is never written
        for v in [&mut sc.er, &mut sc.ei, &mut sc.or_, &mut sc.oi] {
            size(v, 2 * n);
        }
        fill(&mut sc.zero, (2 * n).max(nup), 0.0);
        for v in [&mut sc.a0, &mut sc.a1] {
            size(v, n);
        }
        size(&mut sc.u, n);
        for v in [&mut sc.ur, &mut sc.ui, &mut sc.g4] {
            size(v, n);
        }
        for v in [&mut sc.wgtp, &mut sc.ki, &mut sc.pim, &mut sc.cr, &mut sc.ci, &mut sc.sr, &mut sc.si, &mut sc.base, &mut sc.dabh] {
            size(v, nup);
        }
        size(&mut sc.fast, nup);
        size(&mut sc.isfast, nup);
        size(&mut sc.shat, nup);
        sc.od.clear();
        sc.od.extend((0..nup).filter(|&p| !self.diag[p]));
        let nod = sc.od.len();
        for v in [&mut sc.dn, &mut sc.ug] {
            size(v, nod);
        }
        for v in [&mut sc.inv, &mut sc.a, &mut sc.b, &mut sc.sg] {
            size(v, nod);
        }
    }

    /// y = W x0 for a piece starting at x0 (the kernel's frame at the piece's start).
    pub fn start(&mut self, x0: &[C64]) {
        let n = self.n;
        let x0 = &x0[..n];
        for (y, row) in self.y[..n].iter_mut().zip(self.w.chunks_exact(n)) {
            let mut s = C64::ZERO;
            for (w, x) in row.iter().zip(x0) {
                s = s.mul_add(*w, *x);
            }
            *y = s;
        }
        self.n0 = x0.iter().map(|c| c.norm_sqr()).sum();
    }

    /// u = E(s)∘y into the scratch's `u`.
    #[inline]
    fn u_at(&mut self, s: f64) {
        let n = self.n;
        let sc = &mut self.sc;
        let (er, ei, or_, oi) = (&mut sc.er[..n], &mut sc.ei[..n], &mut sc.or_[..n], &mut sc.oi[..n]);
        for ((r, i), l) in er.iter_mut().zip(ei.iter_mut()).zip(&self.lam[..n]) {
            *r = l.im * s;
            *i = -l.re * s;
        }
        crate::kernel::cexp_batch(er, ei, or_, oi);
        for (((u, y), r), i) in sc.u[..n].iter_mut().zip(&self.y[..n]).zip(&*or_).zip(&*oi) {
            *u = *y * C64::new(*r, *i);
        }
    }

    /// N(s) and dN/ds.
    #[inline]
    pub fn norm_d(&mut self, s: f64) -> (f64, f64) {
        self.u_at(s);
        let u = &self.sc.u;
        let (mut nn, mut dn) = (0.0, 0.0);
        for p in 0..self.nup {
            let (a, b) = (self.pa[p], self.pb[p]);
            let t = u[a].conj() * self.mab[p] * u[b];
            // d/ds ū_a u_b = −i(λ_b − λ̄_a) ū_a u_b
            let r = self.lam[b] - self.lam[a].conj();
            let d = C64::new(r.im, -r.re) * t;
            let wgt = if self.diag[p] { 1.0 } else { 2.0 };
            nn += wgt * t.re;
            dn += wgt * d.re;
        }
        (nn, dn)
    }

    pub fn x_at(&mut self, s: f64, out: &mut Vec<C64>) -> f64 {
        let n = self.n;
        self.u_at(s);
        let u = &self.sc.u;
        out.clear();
        out.resize(n, C64::ZERO);
        for r in 0..n {
            let mut acc = C64::ZERO;
            for a in 0..n {
                acc = acc.mul_add(self.v[r * n + a], u[a]);
            }
            out[r] = acc;
        }
        let nr: f64 = out.iter().map(|c| c.norm_sqr()).sum();
        (nr / self.n0).ln()
    }

    /// The first s in (0, len] with ln N(s)/N(0) = target (N falls monotonically), to tol_s.
    pub fn jump(&mut self, target: f64, len: f64, tol_s: f64) -> Option<f64> {
        let ln0 = self.n0.ln();
        let (ne, _) = self.norm_d(len);
        let res = if ne.ln() - ln0 > target {
            None
        } else {
            // safeguarded Newton on f(s) = ln N(s) − ln N0 − target, bracket [lo, hi]
            let (mut lo, mut hi) = (0.0f64, len);
            let mut s = len * (target / (ne.ln() - ln0)).clamp(0.0, 1.0);
            for _ in 0..60 {
                let (nn, dn) = self.norm_d(s);
                let f = nn.ln() - ln0 - target;
                if f > 0.0 { lo = s } else { hi = s }
                let step = f / (dn / nn);
                let mut sn = s - step;
                if !(sn > lo && sn < hi) {
                    sn = 0.5 * (lo + hi);
                }
                if (sn - s).abs() <= tol_s || hi - lo <= tol_s {
                    s = sn;
                    break;
                }
                s = sn;
            }
            Some(s)
        };
        res
    }

    fn table(&mut self, m: usize) {
        while self.leg.len() <= m {
            self.leg.push(Vec::new());
            self.nodes.push(Vec::new());
        }
        if !self.leg[m].is_empty() {
            return;
        }
        let r = crate::quadrature::rule(m);
        let mut l_tab = vec![0.0; m * m];
        for i in 0..m {
            let t = r.nodes[i];
            let (mut p0, mut p1) = (1.0f64, t);
            for l in 0..m {
                let p = if l == 0 { 1.0 } else if l == 1 { t } else {
                    let p2 = ((2 * l - 1) as f64 * t * p1 - (l - 1) as f64 * p0) / l as f64;
                    p0 = p1;
                    p1 = p2;
                    p2
                };
                l_tab[l * m + i] = r.weights[i] * (2 * l + 1) as f64 * p;
            }
        }
        self.leg[m] = l_tab;
        self.nodes[m] = r.nodes.to_vec();
    }

    /// The kick on [s0, s1] of the piece (s from the piece's start), m from the account (module comment). `unit_kick`
    /// is the kick's unit on the piece, the step's force scale times the piece's length (`kernel::force_scale`); est
    /// is booked over it, the kernel's unit (zero: over |kick|).
    ///
    /// The order adaptivity below moves only the work, never the account: the loop raises m by 2 until the estimate
    /// est ≤ b·unit or m reaches `MOST_NODES`, and the step books max(est/unit, b)·length whatever m it took (`self.est`,
    /// `step.rs`). So the start m and the constants that set it decide how many `kick_m` evaluations a piece costs; the
    /// number booked is b wherever the loop converges, and the last estimate, booked as it is, where it stops at `MOST_NODES`
    /// (there the start's parity decides whether the last m is 38 or 39). That holds as far as est is an estimate of
    /// the m-node result's error, which these constants do not touch.
    pub fn kick_on(&mut self, s0: f64, s1: f64, unit_kick: f64) -> [f64; 3] {
        let scale = unit_kick;
        self.ends(s0, s1);
        // The start: the fewest nodes resolving every component whose square does not fit (`m_req`, `ends`), at least
        // the floor the step's earlier pieces left (`m_floor`, reset each step by `prepare`), and at least 4: the
        // estimate reads the last two Legendre coefficients of the envelope (l = m − 2, m − 1), and below 4 they would
        // be its mean and slope (l ≤ 1), which every smooth envelope fills and which say nothing of the truncation.
        let mut m = self.m_req.max(self.m_floor).max(4);
        let mut retries = 0;
        let kick = loop {
            self.scale_now = scale;
            let (k, est) = self.kick_m(s0, s1, m);
            let sc = unit(scale, &k);
            self.est = est / sc;
            if est <= self.tol * sc || m + 2 > MOST_NODES - 1 {
                // The floor for the step's next piece (the piece after a jump; speed only, as above): after a retry,
                // one below the m that fitted; after a first try that fitted with a margin of 100, one lower than
                // before. 1e-2: one node fewer costs the envelope's Legendre tail about one factor κ/(2m + 1) ≤ 1 of
                // geometric decay, so a hundredfold margin makes the next piece likely to fit at m − 1 without a retry,
                // and a smaller margin would lower the floor into retries; a wrong guess costs one evaluation.
                if retries > 0 {
                    self.m_floor = (m - 1).max(4);
                } else if est < 1e-2 * self.tol * sc && self.m_floor > 4 {
                    self.m_floor -= 1;
                }
                break k;
            }
            m += 2;
            retries += 1;
        };
        self.m = m;
        self.kick = kick;
        kick
    }

    /// N's off-diagonal components on the piece: ε_p (at both ends, against the diagonal part of N) and κ_p; the
    /// fewest nodes resolving those whose square does not fit.
    fn ends(&mut self, s0: f64, s1: f64) {
        let n = self.n;
        let h = 0.5 * (s1 - s0);
        let sc = &mut self.sc;
        let (a0, a1) = (&mut sc.a0[..n], &mut sc.a1[..n]);
        {
            let (er, or_, oi) = (&mut sc.er[..2 * n], &mut sc.or_[..2 * n], &mut sc.oi[..2 * n]);
            for a in 0..n {
                er[a] = self.lam[a].im * s0;
                er[n + a] = self.lam[a].im * s1;
            }
            crate::kernel::cexp_batch(er, &sc.zero[..2 * n], or_, oi);
            for a in 0..n {
                let ya = self.y[a].abs();
                a0[a] = ya * or_[a];
                a1[a] = ya * or_[n + a];
            }
        }
        let (mut d0, mut d1) = (0.0f64, 0.0f64);
        let nup = self.nup;
        let (pa, pb, mab, lam) = (&self.pa[..nup], &self.pb[..nup], &self.mab[..nup], &self.lam[..n]);
        let (kapv, epsc, lres) = (&mut self.kap[..nup], &mut self.epsc[..nup], &mut self.lres[..nup]);
        for p in 0..nup {
            if self.diag[p] {
                let a = pa[p];
                d0 += a0[a] * a0[a] * mab[p].re;
                d1 += a1[a] * a1[a] * mab[p].re;
            }
        }
        let tol = self.tol;
        let mut mreq = 0usize;
        for p in 0..nup {
            let (a, b) = (pa[p], pb[p]);
            let kap = ((lam[a] - lam[b]).re * h).abs();
            kapv[p] = kap;
            if a == b {
                epsc[p] = 0.0;
                lres[p] = 0;
                continue;
            }
            let mm = 2.0 * mab[p].abs();
            let e = (mm * a0[a] * a0[b] / d0).max(mm * a1[a] * a1[b] / d1);
            epsc[p] = e;
            // the fewest Legendre degrees l resolving e^{iκt} to tol/ε: |j_l(κ)| ≤ κ^l/(2l+1)!!, so the tail from l
            // is within t_l/(1 − κ/(2l+3)), t_l = (2l+1)κ^l/(2l+1)!!, t_{l+1} = t_l·κ/(2l+1) (no transcendental)
            let mut l = 0usize;
            let mut t = 1.0f64;
            while l < MOST_NODES {
                let q = kap / (2 * l + 1) as f64;
                if q < 1.0 && e * t / (1.0 - q) <= tol {
                    break;
                }
                t *= kap / (2 * l + 1) as f64;
                l += 1;
            }
            lres[p] = l;
            if e * e > tol {
                mreq = mreq.max(l + 1);
            }
        }
        self.m_req = mreq.min(MOST_NODES - 2);
    }


    /// The kick at m nodes and its estimate (absolute) (module comment).
    fn kick_m(&mut self, s0: f64, s1: f64, m: usize) -> ([f64; 3], f64) {
        self.table(m);
        let n = self.n;
        let h = 0.5 * (s1 - s0);
        let nup = self.nup;
        let tol = self.tol;
        let mut er = std::mem::take(&mut self.b_er);
        let mut ei = std::mem::take(&mut self.b_ei);
        let mut or_ = std::mem::take(&mut self.b_or);
        let mut oi = std::mem::take(&mut self.b_oi);
        let mut env = std::mem::take(&mut self.b_env);
        let mut bl = std::mem::take(&mut self.b_bl);
        let mut terms = std::mem::take(&mut self.b_terms);
        let np4 = (nup + 3) & !3;
        // the per-node buffers: states × nodes, nodes × upper pairs (rows of `np4`, whole 4-wide lanes)
        for v in [&mut er, &mut ei, &mut or_, &mut oi] {
            if v.len() < m * n {
                v.resize(m * n, 0.0);
            }
        }
        for v in [&mut env, &mut bl] {
            if v.len() < m * np4 {
                v.resize(m * np4, 0.0);
            }
        }
        // the step's own vectors, read as slices of their lengths; the scratch sized by the step in `prepare`
        let (lam, yv) = (&self.lam[..n], &self.y[..n]);
        let (pa, pb, diag, mab, fw) = (&self.pa[..nup], &self.pb[..nup], &self.diag[..nup], &self.mab[..nup], &self.fw[..nup]);
        let (epsc, kapv, lres) = (&self.epsc[..nup], &self.kap[..nup], &self.lres[..nup]);
        let sc = &mut self.sc;
        if sc.j.len() < m {
            sc.j.resize(m, 0.0);
        }
        // the fast components and the unresolved ones that stay
        let (fast, isfast) = (&mut sc.fast[..nup], &mut sc.isfast[..nup]);
        isfast.fill(false);
        let mut nf = 0usize;
        let (mut eps2, mut stay) = (0.0f64, 0.0f64);
        for p in 0..nup {
            let e = epsc[p];
            if e == 0.0 {
                continue;
            }
            let tl = e;
            // the cheap bound says unresolved: the true tail from j_{m-1}(κ) when κ is below m - 2
            let kap = kapv[p];
            let unresolved = lres[p] > m - 1 && (kap + 2.0 >= m as f64 || {
                let (sn, cs) = kap.sin_cos();
                sbessel(kap, sn, cs, m, &mut sc.j);
                e * (2 * m - 1) as f64 * sc.j[m - 1].abs() / (1.0 - kap / (2 * m + 1) as f64) > tol
            });
            if unresolved {
                if e * e <= tol {
                    fast[nf] = p;
                    isfast[p] = true;
                    nf += 1;
                    eps2 += e * e;
                } else {
                    stay += tl;
                }
            }
        }
        {
            let nodes = &self.nodes[m];
            for i in 0..m {
                let s = s0 + h * (1.0 + nodes[i]);
                for a in 0..n {
                    er[i * n + a] = lam[a].im * s;
                    ei[i * n + a] = -lam[a].re * s;
                }
            }
        }
        crate::kernel::cexp_batch(&er[..m * n], &ei[..m * n], &mut or_[..m * n], &mut oi[..m * n]);
        let wgtp = &mut sc.wgtp[..nup];
        for p in 0..nup {
            wgtp[p] = if isfast[p] { 0.0 } else if diag[p] { 1.0 } else { 2.0 };
        }
        let (ur, ui, g4) = (&mut sc.ur[..n], &mut sc.ui[..n], &mut sc.g4[..n]);
        let mut i0 = 0;
        while i0 < m {
            for a in 0..n {
                let y = yv[a];
                for t in 0..4 {
                    let i = (i0 + t).min(m - 1);
                    let (e_r, e_i) = (or_[i * n + a], oi[i * n + a]);
                    ur[a][t] = y.re * e_r - y.im * e_i;
                    ui[a][t] = y.re * e_i + y.im * e_r;
                    g4[a][t] = (e_r * e_r + e_i * e_i).sqrt();
                }
            }
            let mut nn = [0.0f64; 4];
            for p in 0..nup {
                let (a, b) = (pa[p], pb[p]);
                let (m_r, m_i, w) = (mab[p].re, mab[p].im, wgtp[p]);
                for t in 0..4 {
                    let c_r = ur[a][t] * m_r + ui[a][t] * m_i;
                    let c_i = ur[a][t] * m_i - ui[a][t] * m_r;
                    let tt = c_r * ur[b][t] - c_i * ui[b][t];
                    nn[t] += w * tt;
                }
            }
            let mut inv = [0.0f64; 4];
            for t in 0..4 {
                inv[t] = 1.0 / nn[t];
            }
            for t in 0..(m - i0).min(4) {
                let row = &mut env[(i0 + t) * np4..(i0 + t) * np4 + nup];
                for p in 0..nup {
                    row[p] = g4[pa[p]][t] * g4[pb[p]][t] * inv[t];
                }
            }
            i0 += 4;
        }
        // B[l][p] = Σ_i L[l][i] env[i][p]
        let lt = &self.leg[m];
        for l in 0..m {
            let lrow = &lt[l * m..(l + 1) * m];
            let mut p = 0;
            while p < np4 {
                let c0 = lrow[0];
                let e0 = &env[p..p + 4];
                let mut acc = [c0 * e0[0], c0 * e0[1], c0 * e0[2], c0 * e0[3]];
                for i in 1..m {
                    let c = lrow[i];
                    let e = &env[i * np4 + p..i * np4 + p + 4];
                    for t in 0..4 {
                        acc[t] += c * e[t];
                    }
                }
                bl[l * np4 + p..l * np4 + p + 4].copy_from_slice(&acc);
                p += 4;
            }
        }
        let (zero, ki, pim) = (&sc.zero[..nup], &mut sc.ki[..nup], &mut sc.pim[..nup]);
        for p in 0..nup {
            let d = (lam[pa[p]] - lam[pb[p]]).re;
            ki[p] = d * h;
            pim[p] = -d * (s0 + h);
        }
        let (cr, ci) = (&mut sc.cr[..nup], &mut sc.ci[..nup]);
        crate::kernel::cexp_batch(zero, ki, cr, ci);
        let (sr, si) = (&mut sc.sr[..nup], &mut sc.si[..nup]);
        crate::kernel::cexp_batch(zero, pim, sr, si);
        let shat = &mut sc.shat[..nup];
        shat.fill(C64::ZERO);
        let mut est = 0.0f64;
        let mut ssum = 0.0f64;
        // the Bessel functions of every off-diagonal pair at once, lanes over the pairs (jt[l·nod + k], k over od):
        // the upward recurrence for |κ| ≥ m, Miller's downward from one common start for 1e-3 ≤ |κ| < m (each lane
        // scaled back exactly past `BIG`), the series below
        let mut jt = std::mem::take(&mut self.b_jt);
        let (od, nod) = (&sc.od[..], sc.od.len());
        let js = nod.max(1);
        if jt.len() < m * js {
            jt.resize(m * js, 0.0);
        }
        {
            let (dn, ug) = (&mut sc.dn[..nod], &mut sc.ug[..nod]);
            let (mut ndn, mut nug) = (0usize, 0usize);
            let mut top = 0usize;
            for k in 0..nod {
                let p = od[k];
                let ax = ki[p].abs();
                if ax < 1e-3 {
                    sbessel(ki[p], ci[p], cr[p], m, &mut sc.j);
                    for l in 0..m {
                        jt[l * js + k] = sc.j[l];
                    }
                } else if ax >= m as f64 {
                    ug[nug] = k;
                    nug += 1;
                } else {
                    dn[ndn] = k;
                    ndn += 1;
                    top = top.max(m + 16 + ax as usize);
                }
            }
            let (inv, a, b, sg) = (&mut sc.inv[..nod], &mut sc.a[..nod], &mut sc.b[..nod], &mut sc.sg[..nod]);
            if nug > 0 {
                for g in 0..nug {
                    let p = od[ug[g]];
                    let ax = ki[p].abs();
                    let s = ci[p] * ki[p].signum();
                    inv[g] = 1.0 / ax;
                    a[g] = s * inv[g];
                    b[g] = (s * inv[g] - cr[p]) * inv[g];
                    sg[g] = ki[p].signum();
                }
                for g in 0..nug {
                    jt[ug[g]] = a[g];
                    jt[js + ug[g]] = b[g] * sg[g];
                }
                for l in 1..m.saturating_sub(1) {
                    let c = (2 * l + 1) as f64;
                    let odd = (l + 1) % 2 == 1;
                    for g in 0..nug {
                        let nv = c * inv[g] * b[g] - a[g];
                        a[g] = b[g];
                        b[g] = nv;
                    }
                    for g in 0..nug {
                        jt[(l + 1) * js + ug[g]] = if odd { b[g] * sg[g] } else { b[g] };
                    }
                }
            }
            if ndn > 0 {
                for g in 0..ndn {
                    let p = od[dn[g]];
                    inv[g] = 1.0 / ki[p].abs();
                    a[g] = 1e-300;
                    b[g] = 0.0;
                }
                // the contiguous-lane version measured slower (out\i7_*: Bessels 458-541 against 390-400 ns), off.
                // After every 16 levels a lane past `BIG` is scaled back by 2^-600 with what it stored: 16 levels grow it
                // by at most ((2·top + 1)/10⁻³)^16 < 10^120 below overflow's 10^308/BIG for any top below 10⁴.
                let mut l = top;
                while l >= 1 {
                    let e = l.saturating_sub(16);
                    while l > e {
                        let c = (2 * l + 1) as f64;
                        for g in 0..ndn {
                            let fm = c * inv[g] * a[g] - b[g];
                            b[g] = a[g];
                            a[g] = fm;
                        }
                        if l - 1 < m {
                            for g in 0..ndn {
                                jt[(l - 1) * js + dn[g]] = a[g];
                            }
                        }
                        l -= 1;
                    }
                    for g in 0..ndn {
                        if a[g].abs() > BIG {
                            a[g] *= SHRINK;
                            b[g] *= SHRINK;
                            for r in l.min(m)..m {
                                jt[r * js + dn[g]] *= SHRINK;
                            }
                        }
                    }
                }
                for g in 0..ndn {
                    let k = dn[g];
                    let p = od[k];
                    let s = ci[p] * ki[p].signum();
                    let j0 = s * inv[g];
                    let j1 = (s * inv[g] - cr[p]) * inv[g];
                    let norm = if j0.abs() > j1.abs() { j0 / jt[k] } else { j1 / jt[js + k] };
                    let sgn = ki[p].signum();
                    for l in 0..m {
                        jt[l * js + k] *= if l % 2 == 1 { norm * sgn } else { norm };
                    }
                }
            }
        }
        for p in 0..nup {
            if diag[p] {
                let a = pa[p];
                shat[p] = C64::real(yv[a].norm_sqr() * bl[p] * h);
                ssum += shat[p].norm_sqr().sqrt() * fw[p];
            }
        }
        for k in 0..nod {
            let p = od[k];
            let (a, b) = (pa[p], pb[p]);
            let yy = yv[a] * yv[b].conj();
            let (mut r0, mut r2, mut i1, mut i3) = (0.0, 0.0, 0.0, 0.0);
            let mut l = 0;
            while l + 3 < m {
                r0 += jt[l * js + k] * bl[l * np4 + p];
                i1 += jt[(l + 1) * js + k] * bl[(l + 1) * np4 + p];
                r2 += jt[(l + 2) * js + k] * bl[(l + 2) * np4 + p];
                i3 += jt[(l + 3) * js + k] * bl[(l + 3) * np4 + p];
                l += 4;
            }
            while l < m {
                let v = jt[l * js + k] * bl[l * np4 + p];
                match l & 3 {
                    0 => r0 += v,
                    1 => i1 += v,
                    2 => r2 += v,
                    _ => i3 += v,
                }
                l += 1;
            }
            let integral = C64::new(r0 - r2, i3 - i1);
            let kap = ki[p].abs();
            let jm = jt[(m - 1) * js + k].abs().max(jt[(m - 2) * js + k].abs());
            let jw = if kap >= (m - 2) as f64 { jm.max(1.0 / kap) } else { jm };
            shat[p] = yy * C64::new(sr[p], si[p]) * integral.scale(h);
            ssum += shat[p].norm_sqr().sqrt() * fw[p];
            est += (yy.norm_sqr().sqrt() * h) * (bl[(m - 1) * np4 + p].abs() + bl[(m - 2) * np4 + p].abs()) * jw * fw[p];
        }
        self.b_jt = jt;
        est += stay * ssum;
        // the fast components to first order. Bound per (pair p, component q, sign):
        // |y_a y_b|·ε_q·h·max env_p·min(2, 2/|κ'|)·fw_p (×2 off the diagonal). Per component the sum of its bounds
        // with min(…) ≤ 2 first; the components whose total fits are booked whole, the others term by term, the
        // largest carried until the rest fits half the room.
        let mut kick = contract_kick(&self.fba, &self.fab, diag, shat);
        if nf > 0 {
            // first order in the fast components: the resonant term of each (pair p = its own component q, Δ_ab − Δ_cd
            // = 0) always carried -- a plain Gauss sum, no Bessel; every other term bounded by
            // |y_a y_b|·ε_q·h·max env_p·min(2, 2/|κ'|)·fw_p (×2 off the diagonal) and booked, the largest carried while
            // the rest does not fit half the room
            let room = 0.5 * tol * unit(self.scale_now, &kick);
            let base = &mut sc.base[..nup];
            for p in 0..nup {
                let emax = (0..m).fold(0.0f64, |x, i| x.max(env[i * np4 + p]));
                base[p] = yv[pa[p]].abs() * yv[pb[p]].abs() * h * emax * fw[p] * if diag[p] { 1.0 } else { 2.0 };
            }
            let wts = &lt[..m];
            for k in 0..nf {
                let q = fast[k];
                let (a, b) = (pa[q], pb[q]);
                let mut b0 = 0.0;
                for i in 0..m {
                    let e = env[i * np4 + q];
                    b0 += wts[i] * e * e;
                }
                let coef = mab[q].scale(yv[a].norm_sqr() * yv[b].norm_sqr());
                shat[q] -= coef.scale(b0 * h);
            }
            let dabh = &mut sc.dabh[..nup];
            for p in 0..nup {
                dabh[p] = (lam[pa[p]] - lam[pb[p]]).re * h;
            }
            let mut rest = 0.0f64;
            for k in 0..nf {
                let q = fast[k];
                let dq = dabh[q];
                // min(2, 2/|κ|) = 2/max(1, |κ|), branch-free over the pairs (vectorised)
                let mut acc = [0.0f64; 4];
                let mut p = 0;
                while p + 4 <= nup {
                    for l in 0..4 {
                        let km = (dabh[p + l] - dq).abs().max(1.0);
                        let kp = (dabh[p + l] + dq).abs().max(1.0);
                        acc[l] += base[p + l] * (2.0 / km + 2.0 / kp);
                    }
                    p += 4;
                }
                while p < nup {
                    let km = (dabh[p] - dq).abs().max(1.0);
                    let kp = (dabh[p] + dq).abs().max(1.0);
                    acc[0] += base[p] * (2.0 / km + 2.0 / kp);
                    p += 1;
                }
                let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                // the resonant term is carried
                s -= base[q] * 2.0;
                rest += epsc[q] * s;
            }
            if rest + est > room {
                terms.clear();
                for k in 0..nf {
                    let q = fast[k];
                    let dcd = (lam[pa[q]] - lam[pb[q]]).re;
                    for p in 0..nup {
                        let dab = (lam[pa[p]] - lam[pb[p]]).re;
                        for &plus in &[false, true] {
                            if !plus && p == q {
                                continue;
                            }
                            let kp = ((if plus { dab + dcd } else { dab - dcd }) * h).abs();
                            terms.push((base[p] * epsc[q] * (2.0f64).min(2.0 / kp.max(1e-300)), p as u32, q as u32, plus));
                        }
                    }
                }
                // the order by binary exponent buckets (one pass): whole buckets from the largest
                // down, each term carried once, until the rest fits (within a factor 2 of the greedy order)
                // (the buckets between the terms' least and greatest exponents only)
                size(&mut sc.cnt, 2048);
                size(&mut sc.start, 2048);
                let (cnt, start, order) = (&mut sc.cnt, &mut sc.start, &mut sc.order);
                let (mut elo, mut ehi) = (2047usize, 0usize);
                for t in terms.iter() {
                    let e = (t.0.to_bits() >> 52) as usize & 2047;
                    elo = elo.min(e);
                    ehi = ehi.max(e);
                }
                if elo <= ehi {
                    cnt[elo..=ehi].fill(0);
                    for t in terms.iter() {
                        cnt[(t.0.to_bits() >> 52) as usize & 2047] += 1;
                    }
                    let mut acc = 0u32;
                    for e in (elo..=ehi).rev() {
                        start[e] = acc;
                        acc += cnt[e];
                    }
                }
                size(order, terms.len());
                for (ti, t) in terms.iter().enumerate() {
                    let e = (t.0.to_bits() >> 52) as usize & 2047;
                    order[start[e] as usize] = ti as u32;
                    start[e] += 1;
                }
                let mut oi = 0usize;
                loop {
                    if rest + est <= room {
                        break;
                    }
                    let mut bi = usize::MAX;
                    let mut bv = 0.0f64;
                    while oi < order.len() && terms[order[oi] as usize].0 == 0.0 {
                        oi += 1;
                    }
                    if oi < order.len() {
                        bi = order[oi] as usize;
                        bv = terms[bi].0;
                        oi += 1;
                    }
                    let _ = bv;
                    if bi == usize::MAX {
                        break;
                    }
                    let (bound, p, q, plus) = terms[bi];
                    terms[bi].0 = 0.0;
                    let (p, q) = (p as usize, q as usize);
                    rest -= bound;
                    let (a, b) = (pa[p], pb[p]);
                    let (c, d) = (pa[q], pb[q]);
                    let dab = (lam[a] - lam[b]).re;
                    let dcd = (lam[c] - lam[d]).re;
                    let dd = if plus { dab + dcd } else { dab - dcd };
                    if sc.w.len() < m {
                        sc.w.resize(m, 0.0);
                        sc.bq.resize(m, 0.0);
                    }
                    let (w, bq) = (&mut sc.w[..m], &mut sc.bq[..m]);
                    for i in 0..m {
                        w[i] = env[i * np4 + p] * env[i * np4 + q];
                    }
                    for l in 0..m {
                        let lrow = &lt[l * m..(l + 1) * m];
                        let mut acc = 0.0;
                        for i in 0..m {
                            acc += lrow[i] * w[i];
                        }
                        bq[l] = acc;
                    }
                    let kap = dd * h;
                    let (sn, cs) = kap.sin_cos();
                    sbessel(kap, sn, cs, m, &mut sc.j);
                    let integral = contract(&sc.j, bq, m);
                    let coef = if plus { yv[a] * yv[b].conj() * yv[c] * yv[d].conj() * mab[q].conj() } else { yv[a] * yv[b].conj() * yv[c].conj() * yv[d] * mab[q] };
                    shat[p] -= coef * C64::cis(-dd * (s0 + h)) * integral.scale(h);
                }
            }
            est += rest.max(0.0) + eps2 * ssum;
            kick = contract_kick(&self.fba, &self.fab, diag, shat);
        }
        self.b_er = er;
        self.b_ei = ei;
        self.b_or = or_;
        self.b_oi = oi;
        self.b_env = env;
        self.b_bl = bl;
        self.b_terms = terms;
        (kick, est)
    }
}
