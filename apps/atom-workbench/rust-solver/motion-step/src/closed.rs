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
//! tol·|kick|. One routine for any piece: the whole step, the piece before a jump, the piece after it.
use motion_core::C64;

const MAXN: usize = 16;
const MAXM: usize = 40;
const MAXP: usize = 64;

#[derive(Clone)]
pub(crate) struct Closed {
    pub n: usize,
    pub lam: [C64; MAXN],
    pub v: [C64; MAXN * MAXN],
    pub w: [C64; MAXN * MAXN],
    /// the upper pairs a ≤ b within a block, as index arrays, and whether diagonal
    pub pa: [usize; MAXP],
    pub pb: [usize; MAXP],
    pub diag: [bool; MAXP],
    pub nup: usize,
    /// per upper pair: the metric M_ab = (V†V)_ab, the kick's weights F_i[b][a], F_i[a][b]
    pub mab: [C64; MAXP],
    pub fba: [[C64; MAXP]; 3],
    pub fab: [[C64; MAXP]; 3],
    pub fw: [f64; MAXP],
    pub y: [C64; MAXN],
    pub n0: f64,
    /// Legendre tables per m: L[m][l*m + i] = w_i (2l+1) P_l(t_i), and the nodes
    pub leg: Vec<Vec<f64>>,
    pub nodes: Vec<Vec<f64>>,
    pub tol: f64,
    /// the last kick's estimate (relative to the kick) and m
    pub est: f64,
    pub m: usize,
    pub kick: [f64; 3],
    pub scale_now: f64,
    pub m_req: usize,
    pub m_floor: usize,
    pub kap: [f64; MAXP],
    pub epsc: [f64; MAXP],
    pub lres: [usize; MAXP],
    pub aggr: bool,
    pub stay_est: f64,
    pub b_jt: Vec<f64>,
    pub b_er: Vec<f64>,
    pub b_ei: Vec<f64>,
    pub b_or: Vec<f64>,
    pub b_oi: Vec<f64>,
    pub b_env: Vec<f64>,
    pub b_bl: Vec<f64>,
    pub b_terms: Vec<(f64, u16, u16, bool)>,
}

impl Default for Closed {
    fn default() -> Closed {
        Closed {
            n: 0,
            lam: [C64::ZERO; MAXN],
            v: [C64::ZERO; MAXN * MAXN],
            w: [C64::ZERO; MAXN * MAXN],
            pa: [0; MAXP],
            pb: [0; MAXP],
            diag: [false; MAXP],
            nup: 0,
            mab: [C64::ZERO; MAXP],
            fba: [[C64::ZERO; MAXP]; 3],
            fab: [[C64::ZERO; MAXP]; 3],
            fw: [0.0; MAXP],
            y: [C64::ZERO; MAXN],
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
            kap: [0.0; MAXP],
            epsc: [0.0; MAXP],
            lres: [0; MAXP],
            aggr: false,
            stay_est: 0.0,
            b_jt: vec![0.0; MAXM * MAXP],
            b_er: vec![0.0; MAXN * MAXM],
            b_ei: vec![0.0; MAXN * MAXM],
            b_or: vec![0.0; MAXN * MAXM],
            b_oi: vec![0.0; MAXN * MAXM],
            b_env: vec![0.0; MAXP * MAXM],
            b_bl: vec![0.0; MAXP * MAXM],
            b_terms: Vec::with_capacity(4096),
        }
    }
}

/// j_0 … j_{m-1}(x) (spherical Bessel functions of the first kind) given sin x, cos x; Miller's downward
/// recurrence below |x| = m, upward above, the series for |x| < 1e-3.
#[inline]
fn sbessel(x: f64, sn: f64, cs: f64, m: usize, out: &mut [f64; MAXM]) {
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
            // no rescaling needed: from 1e-300 at top ≤ m + 16 + |x| the minimal solution grows by at most
            // Π(2l+1)/|x| ≤ 1e260 for |x| ≥ 1e-3, m ≤ 40
            let top = (m + 16 + ax as usize).min(127);
            let (mut f1, mut f0) = (0.0f64, 1e-300f64);
            let mut l = top;
            while l > m {
                let fm = (2 * l + 1) as f64 * inv * f0 - f1;
                f1 = f0;
                f0 = fm;
                l -= 1;
            }
            // now f0 = j_m (unnormalized), f1 = j_{m+1}
            while l >= 1 {
                let fm = (2 * l + 1) as f64 * inv * f0 - f1;
                f1 = f0;
                f0 = fm;
                out[l - 1] = f0;
                l -= 1;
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
fn contract(j: &[f64; MAXM], b: &[f64; MAXM], m: usize) -> C64 {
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

impl Closed {
    /// The step's decomposition from the kernel (its lam, v, w, centred per block) and the step's forms
    /// F_i = V† ∂_iG V on the upper pairs (∂_iG V once per block column, then one dot per pair).
    pub fn prepare(&mut self, k: &crate::kernel::Kernel, inp: &crate::kernel::StepIn) {
        // no memory across steps (a step depends on its own inputs alone; the threads take steps in any order)
        self.m_floor = 0;
        let n = inp.n;
        self.n = n;
        self.lam[..n].copy_from_slice(&k.lam[..n]);
        self.v[..n * n].copy_from_slice(&k.v[..n * n]);
        self.w[..n * n].copy_from_slice(&k.w[..n * n]);
        self.nup = 0;
        let gm = &inp.grads[0];
        for blk in inp.blocks {
            // the block in local indices: V_b, ∂_iG_b; M = V_b†V_b, F_i = V_b†(∂_iG_b V_b), all bs × bs
            let bs = blk.len();
            let mut vb = [C64::ZERO; 64];
            for (r, &pr) in blk.iter().enumerate() {
                for (c, &pc) in blk.iter().enumerate() {
                    vb[r * 8 + c] = self.v[pr * n + pc];
                }
            }
            let mut mm = [C64::ZERO; 64];
            for a in 0..bs {
                for b in a..bs {
                    let mut s = C64::ZERO;
                    for r in 0..bs {
                        s = s.mul_add(vb[r * 8 + a].conj(), vb[r * 8 + b]);
                    }
                    mm[a * 8 + b] = s;
                }
            }
            let mut ff = [[C64::ZERO; 64]; 3];
            for i in 0..3 {
                let g = gm[i];
                let mut gb = [C64::ZERO; 64];
                for (r, &pr) in blk.iter().enumerate() {
                    for (c, &pc) in blk.iter().enumerate() {
                        gb[r * 8 + c] = g[pr * n + pc];
                    }
                }
                let mut t = [C64::ZERO; 64];
                for r in 0..bs {
                    for q in 0..bs {
                        let gq = gb[r * 8 + q];
                        for a in 0..bs {
                            t[r * 8 + a] = t[r * 8 + a].mul_add(gq, vb[q * 8 + a]);
                        }
                    }
                }
                for b in 0..bs {
                    for r in 0..bs {
                        let vc = vb[r * 8 + b].conj();
                        for a in 0..bs {
                            ff[i][b * 8 + a] = ff[i][b * 8 + a].mul_add(vc, t[r * 8 + a]);
                        }
                    }
                }
            }
            for a in 0..bs {
                for b in a..bs {
                    let p = self.nup;
                    self.pa[p] = blk[a];
                    self.pb[p] = blk[b];
                    self.diag[p] = a == b;
                    self.mab[p] = mm[a * 8 + b];
                    let mut fw = 0.0f64;
                    for i in 0..3 {
                        let (fba, fab) = (ff[i][b * 8 + a], ff[i][a * 8 + b]);
                        self.fba[i][p] = fba;
                        self.fab[i][p] = fab;
                        fw = fw.max(fba.abs() + if a == b { 0.0 } else { fab.abs() });
                    }
                    self.fw[p] = fw;
                    self.nup += 1;
                }
            }
        }
        self.tol = inp.tol;
    }

    /// y = W x0 for a piece starting at x0 (the kernel's frame at the piece's start).
    pub fn start(&mut self, x0: &[C64]) {
        let n = self.n;
        for a in 0..n {
            let mut s = C64::ZERO;
            for p in 0..n {
                s = s.mul_add(self.w[a * n + p], x0[p]);
            }
            self.y[a] = s;
        }
        self.n0 = x0.iter().map(|c| c.norm_sqr()).sum();
    }

    #[inline]
    fn u_at(&self, s: f64, u: &mut [C64; MAXN]) {
        let n = self.n;
        let (mut er, mut ei, mut or_, mut oi) = ([0.0f64; MAXN], [0.0f64; MAXN], [0.0f64; MAXN], [0.0f64; MAXN]);
        for a in 0..n {
            er[a] = self.lam[a].im * s;
            ei[a] = -self.lam[a].re * s;
        }
        crate::kernel::cexp_batch(&er[..n], &ei[..n], &mut or_[..n], &mut oi[..n]);
        for a in 0..n {
            u[a] = self.y[a] * C64::new(or_[a], oi[a]);
        }
    }

    /// N(s) and dN/ds.
    #[inline]
    pub fn norm_d(&self, s: f64) -> (f64, f64) {
        let mut u = [C64::ZERO; MAXN];
        self.u_at(s, &mut u);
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

    pub fn x_at(&self, s: f64, out: &mut Vec<C64>) -> f64 {
        let n = self.n;
        let mut u = [C64::ZERO; MAXN];
        self.u_at(s, &mut u);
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
    pub fn jump(&self, target: f64, len: f64, tol_s: f64) -> Option<f64> {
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

    /// The kick on [s0, s1] of the piece (s from the piece's start), m from the account (module comment).
    ///
    /// The order adaptivity below moves only the work, never the account: the loop raises m by 2 until the estimate
    /// est ≤ b·|kick| or m reaches `MAXM`, and the step books max(est/|kick|, b)·length whatever m it took (`self.est`,
    /// `step.rs`). So the start m and the constants that set it decide how many `kick_m` evaluations a piece costs; the
    /// number booked is b wherever the loop converges, and the last estimate, booked as it is, where it stops at `MAXM`
    /// (there the start's parity decides whether the last m is 38 or 39). That holds as far as est is an estimate of
    /// the m-node result's error, which these constants do not touch.
    pub fn kick_on(&mut self, s0: f64, s1: f64, scale: f64) -> [f64; 3] {
        self.ends(s0, s1);
        // The start: the fewest nodes resolving every component whose square does not fit (`m_req`, `ends`), at least
        // the floor the step's earlier pieces left (`m_floor`, reset each step by `prepare`), and at least 4: the
        // estimate reads the last two Legendre coefficients of the envelope (l = m − 2, m − 1), and below 4 they would
        // be its mean and slope (l ≤ 1), which every smooth envelope fills and which say nothing of the truncation.
        let mut m = self.m_req.max(self.m_floor).max(4);
        let mut retries = 0;
        self.aggr = false;
        let kick = loop {
            self.scale_now = scale;
            let (k, est) = self.kick_m(s0, s1, m);
            let sc = scale.max(k.iter().fold(0.0f64, |a, b| a.max(b.abs())));
            self.est = est / sc.max(1e-300);
            if est <= self.tol * sc || m + 2 > MAXM - 1 {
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
            // Meant: where the booked unresolved components (`stay_est`) are the larger part of the estimate (0.5),
            // carry them to first order at the same m before raising m. As written it does nothing: `kick_m` does not
            // read `aggr`, and the branch cannot be reached -- `stay_est` > 0 needs a component with ε² > b and
            // `lres` > m − 1, but m ≥ `m_req` ≥ `lres` + 1 for every such component unless `m_req` is clipped at
            // MAXM − 2, where the test above has already stopped the loop. Neither 0.5 nor `aggr` changes any result.
            if !self.aggr && self.stay_est > 0.5 * est {
                self.aggr = true;
            } else {
                m += 2;
            }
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
        let (mut a0, mut a1) = ([0.0f64; MAXN], [0.0f64; MAXN]);
        {
            let (mut er, mut ei, mut or_, mut oi) = ([0.0f64; 2 * MAXN], [0.0f64; 2 * MAXN], [0.0f64; 2 * MAXN], [0.0f64; 2 * MAXN]);
            for a in 0..n {
                er[a] = self.lam[a].im * s0;
                er[n + a] = self.lam[a].im * s1;
            }
            let _ = &mut ei;
            crate::kernel::cexp_batch(&er[..2 * n], &ei[..2 * n], &mut or_[..2 * n], &mut oi[..2 * n]);
            for a in 0..n {
                let ya = self.y[a].abs();
                a0[a] = ya * or_[a];
                a1[a] = ya * or_[n + a];
            }
        }
        let (mut d0, mut d1) = (0.0f64, 0.0f64);
        for p in 0..self.nup {
            if self.diag[p] {
                let a = self.pa[p];
                d0 += a0[a] * a0[a] * self.mab[p].re;
                d1 += a1[a] * a1[a] * self.mab[p].re;
            }
        }
        let tol = self.tol;
        let mut mreq = 0usize;
        for p in 0..self.nup {
            let (a, b) = (self.pa[p], self.pb[p]);
            let kap = ((self.lam[a] - self.lam[b]).re * h).abs();
            self.kap[p] = kap;
            if a == b {
                self.epsc[p] = 0.0;
                self.lres[p] = 0;
                continue;
            }
            let mm = 2.0 * self.mab[p].abs();
            let e = (mm * a0[a] * a0[b] / d0).max(mm * a1[a] * a1[b] / d1);
            self.epsc[p] = e;
            // the fewest Legendre degrees l resolving e^{iκt} to tol/ε: |j_l(κ)| ≤ κ^l/(2l+1)!!, so the tail from l
            // is within t_l/(1 − κ/(2l+3)), t_l = (2l+1)κ^l/(2l+1)!!, t_{l+1} = t_l·κ/(2l+1) (no transcendental)
            let mut l = 0usize;
            let mut t = 1.0f64;
            while l < MAXM {
                let q = kap / (2 * l + 1) as f64;
                if q < 1.0 && e * t / (1.0 - q) <= tol {
                    break;
                }
                t *= kap / (2 * l + 1) as f64;
                l += 1;
            }
            self.lres[p] = l;
            if e * e > tol {
                mreq = mreq.max(l + 1);
            }
        }
        self.m_req = mreq.min(MAXM - 2);
    }

    #[inline(always)]
    fn contract_kick(&self, shat: &[C64; MAXP]) -> [f64; 3] {
        let mut kick = [0.0f64; 3];
        for p in 0..self.nup {
            for i in 0..3 {
                let mut f = (self.fba[i][p] * shat[p]).re;
                if !self.diag[p] {
                    f += (self.fab[i][p] * shat[p].conj()).re;
                }
                kick[i] -= f;
            }
        }
        kick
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
        // the fast components and the unresolved ones that stay
        let mut fast = [0usize; MAXP];
        let mut isfast = [false; MAXP];
        let mut nf = 0usize;
        let (mut eps2, mut stay) = (0.0f64, 0.0f64);
        for p in 0..nup {
            let e = self.epsc[p];
            if e == 0.0 {
                continue;
            }
            let tl = e;
            // the cheap bound says unresolved: the true tail from j_{m-1}(κ) when κ is below m - 2
            let kap = self.kap[p];
            let unresolved = self.lres[p] > m - 1 && (kap + 2.0 >= m as f64 || {
                let (sn, cs) = kap.sin_cos();
                let mut j = [0.0f64; MAXM];
                sbessel(kap, sn, cs, m, &mut j);
                e * (2 * m - 1) as f64 * j[m - 1].abs() / (1.0 - kap / (2 * m + 1) as f64) > tol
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
                    er[i * n + a] = self.lam[a].im * s;
                    ei[i * n + a] = -self.lam[a].re * s;
                }
            }
        }
        crate::kernel::cexp_batch(&er[..m * n], &ei[..m * n], &mut or_[..m * n], &mut oi[..m * n]);
        let mut wgtp = [0.0f64; MAXP];
        for p in 0..nup {
            wgtp[p] = if isfast[p] { 0.0 } else if self.diag[p] { 1.0 } else { 2.0 };
        }
        let mut i0 = 0;
        while i0 < m {
            let (mut ur, mut ui, mut g4) = ([[0.0f64; 4]; MAXN], [[0.0f64; 4]; MAXN], [[0.0f64; 4]; MAXN]);
            for a in 0..n {
                let y = self.y[a];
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
                let (a, b) = (self.pa[p], self.pb[p]);
                let (m_r, m_i, w) = (self.mab[p].re, self.mab[p].im, wgtp[p]);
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
                let row = &mut env[(i0 + t) * MAXP..(i0 + t) * MAXP + nup];
                for p in 0..nup {
                    row[p] = g4[self.pa[p]][t] * g4[self.pb[p]][t] * inv[t];
                }
            }
            i0 += 4;
        }
        // B[l][p] = Σ_i L[l][i] env[i][p]
        let lt = &self.leg[m];
        let np4 = (nup + 3) & !3;
        for l in 0..m {
            let lrow = &lt[l * m..(l + 1) * m];
            let mut p = 0;
            while p < np4 {
                let c0 = lrow[0];
                let e0 = &env[p..p + 4];
                let mut acc = [c0 * e0[0], c0 * e0[1], c0 * e0[2], c0 * e0[3]];
                for i in 1..m {
                    let c = lrow[i];
                    let e = &env[i * MAXP + p..i * MAXP + p + 4];
                    for t in 0..4 {
                        acc[t] += c * e[t];
                    }
                }
                bl[l * MAXP + p..l * MAXP + p + 4].copy_from_slice(&acc);
                p += 4;
            }
        }
        let zero = [0.0f64; MAXP];
        let mut ki = [0.0f64; MAXP];
        let mut pim = [0.0f64; MAXP];
        for p in 0..nup {
            let d = (self.lam[self.pa[p]] - self.lam[self.pb[p]]).re;
            ki[p] = d * h;
            pim[p] = -d * (s0 + h);
        }
        let (mut cr, mut ci) = ([0.0f64; MAXP], [0.0f64; MAXP]);
        crate::kernel::cexp_batch(&zero[..nup], &ki[..nup], &mut cr[..nup], &mut ci[..nup]);
        let (mut sr, mut si) = ([0.0f64; MAXP], [0.0f64; MAXP]);
        crate::kernel::cexp_batch(&zero[..nup], &pim[..nup], &mut sr[..nup], &mut si[..nup]);
        let mut shat = [C64::ZERO; MAXP];
        let mut est = 0.0f64;
        let mut ssum = 0.0f64;
        // the Bessel functions of every off-diagonal pair at once, lanes over the pairs (jt[l·MAXP + k], k over od):
        // the upward recurrence for |κ| ≥ m, Miller's downward from one common start for 1e-3 ≤ |κ| < m (no rescale
        // up to a start of 70), the series below
        let mut jt = std::mem::take(&mut self.b_jt);
        if jt.len() < MAXM * MAXP {
            jt.resize(MAXM * MAXP, 0.0);
        }
        let mut od = [0usize; MAXP];
        let mut nod = 0usize;
        for p in 0..nup {
            if !self.diag[p] {
                od[nod] = p;
                nod += 1;
            }
        }
        {
            let (mut dn, mut ndn, mut ug, mut nug) = ([0usize; MAXP], 0usize, [0usize; MAXP], 0usize);
            let mut top = 0usize;
            for k in 0..nod {
                let p = od[k];
                let ax = ki[p].abs();
                if ax < 1e-3 {
                    let mut j = [0.0f64; MAXM];
                    sbessel(ki[p], ci[p], cr[p], m, &mut j);
                    for l in 0..m {
                        jt[l * MAXP + k] = j[l];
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
            let (mut inv, mut a, mut b, mut sg) = ([0.0f64; MAXP], [0.0f64; MAXP], [0.0f64; MAXP], [0.0f64; MAXP]);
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
                    jt[MAXP + ug[g]] = b[g] * sg[g];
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
                        jt[(l + 1) * MAXP + ug[g]] = if odd { b[g] * sg[g] } else { b[g] };
                    }
                }
            }
            if ndn > 0 {
                if top <= 70 {
                    for g in 0..ndn {
                        let p = od[dn[g]];
                        inv[g] = 1.0 / ki[p].abs();
                        a[g] = 1e-300;
                        b[g] = 0.0;
                    }
                    // the contiguous-lane version measured slower (out\i7_*: Bessels 458-541 against 390-400 ns), off
                    for l in (1..=top).rev() {
                        let c = (2 * l + 1) as f64;
                        for g in 0..ndn {
                            let fm = c * inv[g] * a[g] - b[g];
                            b[g] = a[g];
                            a[g] = fm;
                        }
                        if l - 1 < m {
                            for g in 0..ndn {
                                jt[(l - 1) * MAXP + dn[g]] = a[g];
                            }
                        }
                    }
                    for g in 0..ndn {
                        let k = dn[g];
                        let p = od[k];
                        let ax = ki[p].abs();
                        let s = ci[p] * ki[p].signum();
                        let j0 = s * inv[g];
                        let j1 = (s * inv[g] - cr[p]) * inv[g];
                        let norm = if j0.abs() > j1.abs() { j0 / jt[k] } else { j1 / jt[MAXP + k] };
                        let sgn = ki[p].signum();
                        let _ = ax;
                        for l in 0..m {
                            jt[l * MAXP + k] *= if l % 2 == 1 { norm * sgn } else { norm };
                        }
                    }
                } else {
                    for g in 0..ndn {
                        let k = dn[g];
                        let p = od[k];
                        let mut j = [0.0f64; MAXM];
                        sbessel(ki[p], ci[p], cr[p], m, &mut j);
                        for l in 0..m {
                            jt[l * MAXP + k] = j[l];
                        }
                    }
                }
            }
        }
        for p in 0..nup {
            if self.diag[p] {
                let a = self.pa[p];
                shat[p] = C64::real(self.y[a].norm_sqr() * bl[p] * h);
                ssum += shat[p].norm_sqr().sqrt() * self.fw[p];
            }
        }
        for k in 0..nod {
            let p = od[k];
            let (a, b) = (self.pa[p], self.pb[p]);
            let yy = self.y[a] * self.y[b].conj();
            let (mut r0, mut r2, mut i1, mut i3) = (0.0, 0.0, 0.0, 0.0);
            let mut l = 0;
            while l + 3 < m {
                r0 += jt[l * MAXP + k] * bl[l * MAXP + p];
                i1 += jt[(l + 1) * MAXP + k] * bl[(l + 1) * MAXP + p];
                r2 += jt[(l + 2) * MAXP + k] * bl[(l + 2) * MAXP + p];
                i3 += jt[(l + 3) * MAXP + k] * bl[(l + 3) * MAXP + p];
                l += 4;
            }
            while l < m {
                let v = jt[l * MAXP + k] * bl[l * MAXP + p];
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
            let jm = jt[(m - 1) * MAXP + k].abs().max(jt[(m - 2) * MAXP + k].abs());
            let jw = if kap >= (m - 2) as f64 { jm.max(1.0 / kap) } else { jm };
            shat[p] = yy * C64::new(sr[p], si[p]) * integral.scale(h);
            ssum += shat[p].norm_sqr().sqrt() * self.fw[p];
            est += (yy.norm_sqr().sqrt() * h) * (bl[(m - 1) * MAXP + p].abs() + bl[(m - 2) * MAXP + p].abs()) * jw * self.fw[p];
        }
        self.b_jt = jt;
        est += stay * ssum;
        self.stay_est = stay * ssum;
        // the fast components to first order. Bound per (pair p, component q, sign):
        // |y_a y_b|·ε_q·h·max env_p·min(2, 2/|κ'|)·fw_p (×2 off the diagonal). Per component the sum of its bounds
        // with min(…) ≤ 2 first; the components whose total fits are booked whole, the others term by term, the
        // largest carried until the rest fits half the room.
        let mut kick = self.contract_kick(&shat);
        if nf > 0 {
            // first order in the fast components: the resonant term of each (pair p = its own component q, Δ_ab − Δ_cd
            // = 0) always carried -- a plain Gauss sum, no Bessel; every other term bounded by
            // |y_a y_b|·ε_q·h·max env_p·min(2, 2/|κ'|)·fw_p (×2 off the diagonal) and booked, the largest carried while
            // the rest does not fit half the room
            let scale = kick.iter().fold(self.scale_now, |a, b| a.max(b.abs()));
            let room = 0.5 * tol * scale.max(1e-300);
            let mut base = [0.0f64; MAXP];
            for p in 0..nup {
                let emax = (0..m).fold(0.0f64, |x, i| x.max(env[i * MAXP + p]));
                base[p] = self.y[self.pa[p]].abs() * self.y[self.pb[p]].abs() * h * emax * self.fw[p] * if self.diag[p] { 1.0 } else { 2.0 };
            }
            let wts = &lt[..m];
            for k in 0..nf {
                let q = fast[k];
                let (a, b) = (self.pa[q], self.pb[q]);
                let mut b0 = 0.0;
                for i in 0..m {
                    let e = env[i * MAXP + q];
                    b0 += wts[i] * e * e;
                }
                let coef = self.mab[q].scale(self.y[a].norm_sqr() * self.y[b].norm_sqr());
                shat[q] -= coef.scale(b0 * h);
            }
            let mut dabh = [0.0f64; MAXP];
            for p in 0..nup {
                dabh[p] = (self.lam[self.pa[p]] - self.lam[self.pb[p]]).re * h;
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
                rest += self.epsc[q] * s;
            }
            if rest + est > room {
                terms.clear();
                for k in 0..nf {
                    let q = fast[k];
                    let dcd = (self.lam[self.pa[q]] - self.lam[self.pb[q]]).re;
                    for p in 0..nup {
                        let dab = (self.lam[self.pa[p]] - self.lam[self.pb[p]]).re;
                        for &plus in &[false, true] {
                            if !plus && p == q {
                                continue;
                            }
                            let kp = ((if plus { dab + dcd } else { dab - dcd }) * h).abs();
                            terms.push((base[p] * self.epsc[q] * (2.0f64).min(2.0 / kp.max(1e-300)), p as u16, q as u16, plus));
                        }
                    }
                }
                // the order by binary exponent buckets (one pass): whole buckets from the largest
                // down, each term carried once, until the rest fits (within a factor 2 of the greedy order)
                let mut order: Vec<u16> = Vec::new();
                let mut cnt = [0u16; 2048];
                for t in terms.iter() {
                    cnt[(t.0.to_bits() >> 52) as usize & 2047] += 1;
                }
                let mut start = [0u16; 2049];
                let mut acc = 0u16;
                for e in (0..2048).rev() {
                    start[e] = acc;
                    acc += cnt[e];
                }
                order.resize(terms.len(), 0);
                for (ti, t) in terms.iter().enumerate() {
                    let e = (t.0.to_bits() >> 52) as usize & 2047;
                    order[start[e] as usize] = ti as u16;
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
                    let (a, b) = (self.pa[p], self.pb[p]);
                    let (c, d) = (self.pa[q], self.pb[q]);
                    let dab = (self.lam[a] - self.lam[b]).re;
                    let dcd = (self.lam[c] - self.lam[d]).re;
                    let dd = if plus { dab + dcd } else { dab - dcd };
                    let mut w = [0.0f64; MAXM];
                    for i in 0..m {
                        w[i] = env[i * MAXP + p] * env[i * MAXP + q];
                    }
                    let mut bq = [0.0f64; MAXM];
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
                    let mut j = [0.0f64; MAXM];
                    sbessel(kap, sn, cs, m, &mut j);
                    let integral = contract(&j, &bq, m);
                    let coef = if plus { self.y[a] * self.y[b].conj() * self.y[c] * self.y[d].conj() * self.mab[q].conj() } else { self.y[a] * self.y[b].conj() * self.y[c].conj() * self.y[d] * self.mab[q] };
                    shat[p] -= coef * C64::cis(-dd * (s0 + h)) * integral.scale(h);
                }
            }
            est += rest.max(0.0) + eps2 * ssum;
            kick = self.contract_kick(&shat);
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
