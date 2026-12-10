//! The zero-frequency series of the 32-state model F on G's ground block (FINAL_8state_pipeline §2.7;
//! CHECK_8state_model_error.md §5.1, the research prototype `check8.rs` `Zop`, ported without its switches), with
//! every slot of F's node.
//!
//! F's node at (r, κ, t) is Ĝ(t) = Σ_s Ĝ_s e^{−iω_s t} over its slots s (`Node::beats`), ω_s its beat's value less
//! the Doppler shift of its wave, ω_s = Ω_s − (ħ/m)K_s·κ (the step's frame, `motion_step` `ν_k`); the rest slot
//! (ω = 0) carries the Doppler frame −(ħ/m)(K_s·κ + |K_s|²/2) on its diagonal (`rest`). Its ground block K (n = 8)
//! and the rest Q: on the rest slot H_K = A_KK and G_Q = A_QQ, the free part; on every slot s the drive V_s = Ĝ_s,QK
//! and W_s = Ĝ_s,KQ. A density matrix is a sum of tones ρ = Σ_ν ρ_ν e^{−iνt}, ν a sum of slot frequencies; the
//! ground block p is the zero tone (the steady state U's rest slot is compared with). The Liouvillian's steady state
//! with ρ_QK etc. eliminated order by order in the drive is a series on p:
//! - q₁ = −(A + iν)⁻¹C₁p, q_{k+1} = −(A + iν)⁻¹E₁q_k, tone by tone, where on a Q-block x = (eg, ge, ee) the free
//!   part A acts as eg ↦ −i(G_Q·eg − eg·H_K†), ge ↦ −i(H_K·ge − ge·G_Q†), ee ↦ −i(G_Q·ee − ee·G_Q†); the drive into Q
//!   is C₁p = (−i·V_s·p on the tone ω_s, i·p·V_s† on −ω_s, 0) and within Q E₁q = (i·ee·W_s† on ν − ω_s, −i·W_s·ee on
//!   ν + ω_s, −i·V_s·ge on ν + ω_s and i·eg·V_s† on ν − ω_s), summed over the slots.
//! - S_m p = −i(H_K·p − p·H_K†) + J(p, Σ_{k≤m} q_k) + B₁(Σ_{k<m} q_k), each on the zero tone alone: B₁q = −i(W_s·eg
//!   on −ω_s − ·ge on ω_s·W_s†) the drive back, J the jumps from every block into the ground block (each channel's
//!   components, every element pair within a component), static in the frame, so the zero tone of Q alone.
//! - (A + iν)⁻¹ is one rule with the fold's (`motion_model` fold, M_c = (E_a + f_c − G₀)⁻¹): the denominator of a
//!   tone ν is the free part's eigenvalue difference less ν. The series is taken in the eigenbases G_Q = U·a·U⁻¹,
//!   H_K = Z·h·Z⁻¹, where it divides elementwise (eg by −i(a_i − h̄_j − ν), ge by −i(h_i − ā_j − ν), ee by
//!   −i(a_i − ā_j − ν)): a Q-block is x = U·x̃·Z† (eg), Z·x̃·U† (ge), U·x̃·U† (ee), p = Z·p̃·Z†, the drive
//!   Ṽ_s = U⁻¹·V_s·Z, W̃_s = Z⁻¹·W_s·U. The jumps act in the plain basis.
//! - A tone is named by its lab vector (`Beat::coordinates`, summed); its frequency is that of the first sum of slots
//!   that makes it, in the slots' order -- two sums of one lab vector differ in their waves by the same-frequency
//!   lattice alone, which the node takes at the point (`Beat::wave`) -- and the zero vector's is exactly 0.
//! - Within K and within Q only the rest slot acts, as in the fold's free part (its G₀ and E_a on the zero bond); the
//!   ground block keeps the zero tone alone, as U's rest slot is read.
//! - The odd orders are (eg, ge) alone and the even ee alone; a block that is zero is carried as none.
//! - The physical populations of p at order m (`populations`): the ground diagonal of p and the excited diagonal of
//!   the zero tone of Σ_{k≤m} ee_k (U·ẽ·U†), over tr p (their sum the point's weight).

use motion_atom::STATES;
use motion_core::{eig_no_kappa, Mat, Vec3, Work, C64, COMPLEX, DIVISION, MOVED};
use motion_model::{Model, Node};

/// A Q-block (eg nq × n, ge n × nq, ee nq × nq) in the eigenbases, each none where zero.
#[derive(Clone, Default)]
struct Blocks {
    eg: Option<Mat>,
    ge: Option<Mat>,
    ee: Option<Mat>,
}

/// A tone of Q: its lab vector, its frequency (rad/µs, module documentation) and its blocks.
#[derive(Clone)]
struct Tone {
    at: Vec<i32>,
    nu: f64,
    blocks: Blocks,
}

/// Q as a sum of tones, at most one per lab vector.
#[derive(Clone, Default)]
struct Q {
    tones: Vec<Tone>,
}

impl Q {
    /// The tone at `at` (made with frequency `nu` where it is not yet there).
    fn tone(&mut self, at: Vec<i32>, nu: f64) -> &mut Blocks {
        match self.tones.iter().position(|t| t.at == at) {
            Some(i) => &mut self.tones[i].blocks,
            None => {
                let nu = if at.iter().all(|&c| c == 0) { 0.0 } else { nu };
                self.tones.push(Tone { at, nu, blocks: Blocks::default() });
                &mut self.tones.last_mut().unwrap().blocks
            }
        }
    }

    /// The tone at `at`, if any.
    fn at(&self, at: &[i32]) -> Option<&Blocks> {
        self.tones.iter().find(|t| t.at == at).map(|t| &t.blocks)
    }
}

/// The product, its work added.
fn mul(a: &Mat, b: &Mat, work: &mut Work) -> Mat {
    let (m, w) = Mat::mul(a, b);
    *work += w;
    m
}

/// x·s, its work added.
fn scaled(mut x: Mat, s: C64, work: &mut Work) -> Mat {
    for z in &mut x.data {
        *z = *z * s;
    }
    *work += Work(x.data.len() as f64 * COMPLEX);
    x
}

/// acc += x where x is not none.
fn accumulate(acc: &mut Option<Mat>, x: &Option<Mat>, work: &mut Work) {
    if let Some(x) = x {
        match acc {
            Some(a) => *work += a.add_scaled(C64::ONE, x),
            None => *acc = Some(x.clone()),
        }
    }
}

/// The node's rest slot with the Doppler frame of its states' waves at κ on the diagonal (module documentation).
pub(super) fn rest(node: &Node, model: &Model, kappa: Vec3, hbar_over_mass: f64) -> Mat {
    let n = node.dimension();
    let mut a = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    for (s, k) in model.state_waves().iter().enumerate() {
        let wave = hbar_over_mass * (k[0] * kappa[0] + k[1] * kappa[1] + k[2] * kappa[2] + 0.5 * (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]));
        a.data[s * n + s] = a.data[s * n + s] - C64::real(wave);
    }
    a
}

/// A node's jump components, each its nonzero (row, column, value): of a split model the dressed L′ = L(1 − S)
/// (`Node::dressed_components`).
pub(super) fn components(node: &Node, model: &Model) -> Vec<Vec<(usize, usize, C64)>> {
    node.dressed_components(&model.split().layout.folded)
}

/// One slot's drive: its lab vector and frequency (module documentation), Ṽ_s, W̃_s and their adjoints, each none
/// where zero.
struct Drive {
    at: Vec<i32>,
    nu: f64,
    vt: Option<(Mat, Mat)>,
    wt: Option<(Mat, Mat)>,
}

/// The sum of two lab vectors, the second with sign `sign`.
fn shifted(at: &[i32], by: &[i32], sign: i32) -> Vec<i32> {
    at.iter().zip(by).map(|(a, b)| a + sign * b).collect()
}

/// F's series at one point (module documentation).
pub(super) struct Series {
    n: usize,
    nq: usize,
    hk: Mat,
    hk_adj: Mat,
    drives: Vec<Drive>,
    /// The zero tone's lab vector.
    zero: Vec<i32>,
    a: Vec<C64>,
    u: Mat,
    u_adj: Mat,
    h: Vec<C64>,
    z: Mat,
    z_adj: Mat,
    z_inv: Mat,
    z_inv_adj: Mat,
    /// Σ_c L_c ⊗ L̄_c into the ground block (row (i, j) of p's n²): from p (column k·n + m) and from Q's zero tone flat
    /// (eg | ge | ee, plain basis), sparse (row, column, value).
    from_p: Vec<(u32, u32, C64)>,
    from_q: Vec<(u32, u32, C64)>,
    flat: usize,
}

impl Series {
    /// The series of F's node at (r, κ, t) (module documentation). Precondition: `f` F's node there, `n` G's
    /// dimension. Err where a channel lands outside the ground block or an eigen-decomposition fails. Work: the
    /// decompositions' and the products'.
    pub fn new(f: &Node, model: &Model, kappa: Vec3, hbar_over_mass: f64, n: usize) -> Result<(Series, Work), String> {
        let mut work = Work::default();
        let a = rest(f, model, kappa, hbar_over_mass);
        let nf = a.rows;
        let nq = nf - n;
        let block = |m: &[C64], rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
            let mut out = Mat::zeros(rows.len(), cols.len());
            for (i, ii) in rows.clone().enumerate() {
                for (j, jj) in cols.clone().enumerate() {
                    out.data[i * cols.len() + j] = m[ii * nf + jj];
                }
            }
            out
        };
        let (hk, gq) = (block(&a.data, 0..n, 0..n), block(&a.data, n..nf, n..nf));
        work += Work((nf * nf) as f64 * MOVED);
        let (seg, sge) = (nq * n, n * nq);
        let flat = seg + sge + nq * nq;
        // Summed dense (each element pair of a component lands on one place), then kept sparse.
        let n2 = n * n;
        let (mut from_p, mut from_q) = (Mat::zeros(n2, n2), Mat::zeros(n2, flat));
        for c in f.dressed_components(&[]) {
            for &(ra, ci, x) in &c {
                if ra >= n {
                    return Err(format!("F 的跃迁落在基态块之外（行 {ra}）"));
                }
                for &(rb, cj, y) in &c {
                    let row = ra * n + rb;
                    let (m, column) = match (ci < n, cj < n) {
                        (true, true) => (&mut from_p, ci * n + cj),
                        (false, true) => (&mut from_q, (ci - n) * n + cj),
                        (true, false) => (&mut from_q, seg + ci * nq + (cj - n)),
                        (false, false) => (&mut from_q, seg + sge + (ci - n) * nq + (cj - n)),
                    };
                    let at = row * m.cols + column;
                    m.data[at] = m.data[at].mul_add(x, y.conj());
                }
                work += Work(c.len() as f64 * COMPLEX);
            }
        }
        work += Work((n2 * (n2 + flat)) as f64 * 2.0 * MOVED);
        let sparse = |m: Mat| -> Vec<(u32, u32, C64)> {
            let cols = m.cols;
            m.data.iter().enumerate().filter(|(_, v)| **v != C64::ZERO).map(|(k, v)| ((k / cols) as u32, (k % cols) as u32, *v)).collect()
        };
        let decompose = |m: &Mat, work: &mut Work| -> Result<motion_core::Eig, String> {
            let (e, w) = eig_no_kappa(m).map_err(|e| format!("F 的块分解失败：{e:?}"))?;
            *work += w;
            Ok(e)
        };
        let eq = decompose(&gq, &mut work)?;
        let ek = decompose(&hk, &mut work)?;
        let (u, u_inv) = (eq.right, eq.left);
        let (z, z_inv) = (ek.right, ek.left);
        // Every slot's drive (the rest slot's from the rest slot with its Doppler frame, whose K–Q blocks it leaves as
        // they are), at its frequency in the Doppler frame.
        let mut drives = Vec::new();
        for (s, beat) in f.beats().iter().enumerate() {
            let g = if s == 0 { &a.data[..] } else { f.generator(s) };
            if s > 0 {
                work += Work((2 * n * nq) as f64 * MOVED);
            }
            let (v, w) = (block(g, n..nf, 0..n), block(g, 0..n, n..nf));
            let nonzero = |m: &Mat| m.data.iter().any(|x| *x != C64::ZERO);
            let vt = nonzero(&v).then(|| {
                let x = mul(&mul(&u_inv, &v, &mut work), &z, &mut work);
                (x.adjoint(), x)
            });
            let wt = nonzero(&w).then(|| {
                let x = mul(&mul(&z_inv, &w, &mut work), &u, &mut work);
                (x.adjoint(), x)
            });
            if vt.is_none() && wt.is_none() {
                continue;
            }
            let nu = if s == 0 { 0.0 } else { beat.value - hbar_over_mass * (beat.wave[0] * kappa[0] + beat.wave[1] * kappa[1] + beat.wave[2] * kappa[2]) };
            drives.push(Drive { at: beat.coordinates.clone(), nu, vt: vt.map(|(adj, x)| (x, adj)), wt: wt.map(|(adj, x)| (x, adj)) });
        }
        let zero = vec![0; f.beats().first().map_or(0, |b| b.coordinates.len())];
        let series = Series {
            n,
            nq,
            hk_adj: hk.adjoint(),
            hk,
            drives,
            zero,
            a: eq.values,
            u_adj: u.adjoint(),
            u,
            h: ek.values,
            z_adj: z.adjoint(),
            z_inv_adj: z_inv.adjoint(),
            z,
            z_inv,
            from_p: sparse(from_p),
            from_q: sparse(from_q),
            flat,
        };
        Ok((series, work))
    }

    /// (A + iν)⁻¹ on Q̃, tone by tone, elementwise (module documentation).
    fn divide(&self, q: &mut Q, work: &mut Work) {
        let i = C64::I;
        for tone in &mut q.tones {
            let nu = C64::real(tone.nu);
            let div = |y: &mut Option<Mat>, l: &[C64], r: &[C64], work: &mut Work| {
                if let Some(y) = y {
                    for a in 0..y.rows {
                        for b in 0..y.cols {
                            let at = a * y.cols + b;
                            y.data[at] = i * y.data[at] / (l[a] - r[b].conj() - nu);
                        }
                    }
                    *work += Work((y.rows * y.cols) as f64 * (2.0 * COMPLEX + DIVISION));
                }
            };
            div(&mut tone.blocks.eg, &self.a, &self.h, work);
            div(&mut tone.blocks.ge, &self.h, &self.a, work);
            div(&mut tone.blocks.ee, &self.a, &self.a, work);
        }
    }

    /// The block `slot` += α·(a·b), the product made and scaled, then added (set where none).
    fn add_product(slot: &mut Option<Mat>, alpha: C64, a: &Mat, b: &Mat, work: &mut Work) {
        let x = scaled(mul(a, b, work), alpha, work);
        accumulate(slot, &Some(x), work);
    }

    /// x += α·a·b into the block `slot`, accumulated in place (made zero where none).
    fn add_in_place(slot: &mut Option<Mat>, rows: usize, cols: usize, alpha: C64, a: &Mat, b: &Mat, work: &mut Work) {
        let x = slot.get_or_insert_with(|| Mat::zeros(rows, cols));
        *work += Mat::mul_add(x, alpha, a, b);
    }

    /// C₁ on p̃ (module documentation).
    fn drive_in(&self, pt: &Mat, work: &mut Work) -> Q {
        let mut q = Q::default();
        for d in &self.drives {
            if let Some((vt, vt_adj)) = &d.vt {
                let eg = &mut q.tone(d.at.clone(), d.nu).eg;
                Self::add_product(eg, -C64::I, vt, pt, work);
                let ge = &mut q.tone(shifted(&self.zero, &d.at, -1), -d.nu).ge;
                Self::add_product(ge, C64::I, pt, vt_adj, work);
            }
        }
        q
    }

    /// E₁ on Q̃ (module documentation).
    fn drive_within(&self, q: &Q, work: &mut Work) -> Q {
        let nq = self.nq;
        let mut out = Q::default();
        for tone in &q.tones {
            for d in &self.drives {
                if let (Some(ee), Some((wt, wt_adj))) = (&tone.blocks.ee, &d.wt) {
                    let eg = &mut out.tone(shifted(&tone.at, &d.at, -1), tone.nu - d.nu).eg;
                    Self::add_product(eg, C64::I, ee, wt_adj, work);
                    let ge = &mut out.tone(shifted(&tone.at, &d.at, 1), tone.nu + d.nu).ge;
                    Self::add_product(ge, -C64::I, wt, ee, work);
                }
                if let Some((vt, vt_adj)) = &d.vt {
                    if let Some(ge) = &tone.blocks.ge {
                        let ee = &mut out.tone(shifted(&tone.at, &d.at, 1), tone.nu + d.nu).ee;
                        Self::add_in_place(ee, nq, nq, -C64::I, vt, ge, work);
                    }
                    if let Some(eg) = &tone.blocks.eg {
                        let ee = &mut out.tone(shifted(&tone.at, &d.at, -1), tone.nu - d.nu).ee;
                        Self::add_in_place(ee, nq, nq, C64::I, eg, vt_adj, work);
                    }
                }
            }
        }
        out
    }

    /// B₁ on Q̃, its zero tone, back in the plain basis (module documentation).
    fn drive_back(&self, q: &Q, work: &mut Work) -> Mat {
        let mut t = Mat::zeros(self.n, self.n);
        for d in &self.drives {
            let Some((wt, wt_adj)) = &d.wt else { continue };
            if let Some(eg) = q.at(&shifted(&self.zero, &d.at, -1)).and_then(|b| b.eg.as_ref()) {
                *work += Mat::mul_add(&mut t, -C64::I, wt, eg);
            }
            if let Some(ge) = q.at(&d.at).and_then(|b| b.ge.as_ref()) {
                *work += Mat::mul_add(&mut t, C64::I, ge, wt_adj);
            }
        }
        mul(&mul(&self.z, &t, work), &self.z_adj, work)
    }

    /// The jumps on p (plain) and on Q̃'s zero tone (taken back to the plain basis), into the ground block.
    fn jumps(&self, p: &Mat, q: &Q, work: &mut Work) -> Mat {
        let none = Blocks::default();
        let zero = q.at(&self.zero).unwrap_or(&none);
        let mut flat = Vec::with_capacity(self.flat);
        let mut plain = |x: &Option<Mat>, l: &Mat, r: &Mat, rows: usize, cols: usize, work: &mut Work| match x {
            Some(x) => flat.extend_from_slice(&mul(&mul(l, x, work), r, work).data),
            None => flat.extend(std::iter::repeat_n(C64::ZERO, rows * cols)),
        };
        plain(&zero.eg, &self.u, &self.z_adj, self.nq, self.n, work);
        plain(&zero.ge, &self.z, &self.u_adj, self.n, self.nq, work);
        plain(&zero.ee, &self.u, &self.u_adj, self.nq, self.nq, work);
        let mut out = Mat::zeros(self.n, self.n);
        for &(i, j, x) in &self.from_p {
            out.data[i as usize] = out.data[i as usize].mul_add(x, p.data[j as usize]);
        }
        for &(i, j, x) in &self.from_q {
            out.data[i as usize] = out.data[i as usize].mul_add(x, flat[j as usize]);
        }
        *work += Work((self.from_p.len() + self.from_q.len()) as f64 * COMPLEX);
        out
    }

    /// q̃₁..q̃_m on p (plain).
    fn orders(&self, p: &Mat, m: usize, work: &mut Work) -> Vec<Q> {
        let pt = mul(&mul(&self.z_inv, p, work), &self.z_inv_adj, work);
        let negate = |mut q: Q, work: &mut Work| {
            for tone in &mut q.tones {
                for x in [&mut tone.blocks.eg, &mut tone.blocks.ge, &mut tone.blocks.ee].into_iter().flatten() {
                    *x = scaled(std::mem::replace(x, Mat::zeros(0, 0)), -C64::ONE, work);
                }
            }
            q
        };
        let mut first = self.drive_in(&pt, work);
        self.divide(&mut first, work);
        let mut qs = vec![negate(first, work)];
        for _ in 2..=m {
            let mut next = self.drive_within(qs.last().unwrap(), work);
            self.divide(&mut next, work);
            qs.push(negate(next, work));
        }
        qs
    }

    /// Σ of the tones of `qs`, tone by tone.
    fn sum(qs: &[Q], work: &mut Work) -> Q {
        let mut all = Q::default();
        for q in qs {
            for tone in &q.tones {
                let into = all.tone(tone.at.clone(), tone.nu);
                for (acc, x) in [(&mut into.eg, &tone.blocks.eg), (&mut into.ge, &tone.blocks.ge), (&mut into.ee, &tone.blocks.ee)] {
                    accumulate(acc, x, work);
                }
            }
        }
        all
    }

    /// S_m p (module documentation). Precondition: p n × n. Work: the series' products.
    pub fn apply(&self, p: &Mat, m: usize) -> (Mat, Work) {
        let mut work = Work::default();
        let qs = self.orders(p, m, &mut work);
        let all = Self::sum(&qs, &mut work);
        let below = Self::sum(&qs[..m - 1], &mut work);
        let mut out = Mat::zeros(self.n, self.n);
        work += Mat::mul_add(&mut out, -C64::I, &self.hk, p);
        work += Mat::mul_add(&mut out, C64::I, p, &self.hk_adj);
        let jumped = self.jumps(p, &all, &mut work);
        work += out.add_scaled(C64::ONE, &jumped);
        let back = self.drive_back(&below, &mut work);
        work += out.add_scaled(C64::ONE, &back);
        (out, work)
    }

    /// The physical populations of p at order m (module documentation), indexed by the atom's states, over p's own
    /// trace (their sum the point's weight; the reading takes the ratio of means, `model_error` module documentation).
    /// Work: the series' products.
    pub fn populations(&self, p: &Mat, m: usize) -> ([f64; STATES], Work) {
        let mut work = Work::default();
        let qs = self.orders(p, m, &mut work);
        let mut out = [0.0; STATES];
        for i in 0..self.n {
            out[i] = p.data[i * self.n + i].re;
        }
        let all = Self::sum(&qs, &mut work);
        if let Some(ee) = all.at(&self.zero).and_then(|b| b.ee.as_ref()) {
            let ue = mul(&self.u, ee, &mut work);
            for e in 0..self.nq {
                let diagonal = (0..self.nq).fold(C64::ZERO, |acc, j| acc.mul_add(ue.data[e * self.nq + j], self.u_adj.data[j * self.nq + e]));
                out[self.n + e] = diagonal.re;
            }
            work += Work((self.nq * self.nq) as f64 * COMPLEX);
        }
        (out, work)
    }
}
