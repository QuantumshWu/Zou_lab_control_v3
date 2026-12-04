//! The zero-frequency series of the 32-state model F on G's ground block (FINAL_8state_pipeline §2.7;
//! CHECK_8state_model_error.md §5.1, the research prototype `check8.rs` `Zop`, ported without its switches).
//!
//! F's node at (r, κ, t), its rest slot A = F's generator with the Doppler frame −(ħ/m)(K_s·κ + |K_s|²/2) on its
//! diagonal, splits into the ground block K (n = 8) and the rest Q: H_K = A_KK, W = A_KQ, V = A_QK, G_Q = A_QQ. Its
//! Liouvillian's steady state with ρ_QK etc. eliminated order by order in the drive is a series on the ground block p:
//! - q₁ = −A⁻¹C₁p, q_{k+1} = −A⁻¹E₁q_k, where on a Q-block x = (eg, ge, ee) the free part A acts as
//!   eg ↦ −i(G_Q·eg − eg·H_K†), ge ↦ −i(H_K·ge − ge·G_Q†), ee ↦ −i(G_Q·ee − ee·G_Q†); the drive into Q is
//!   C₁p = (−i·V·p, i·p·V†, 0) and within Q E₁q = (i·ee·W†, −i·W·ee, −i(V·ge − eg·V†)).
//! - S_m p = −i(H_K·p − p·H_K†) + J(p, Σ_{k≤m} q_k) + B₁(Σ_{k<m} q_k), B₁q = −i(W·eg − ge·W†) the drive back, J the
//!   jumps from every block into the ground block (each channel's components, every element pair within a component).
//! - The series is taken in the eigenbases G_Q = U·a·U⁻¹, H_K = Z·h·Z⁻¹, where A⁻¹ divides elementwise
//!   (eg by −i(a_i − h̄_j), ge by −i(h_i − ā_j), ee by −i(a_i − ā_j)): a Q-block is x = U·x̃·Z† (eg), Z·x̃·U† (ge),
//!   U·x̃·U† (ee), p = Z·p̃·Z†, the drive Ṽ = U⁻¹·V·Z, W̃ = Z⁻¹·W·U. The jumps act in the plain basis.
//! - The odd orders are (eg, ge) alone and the even ee alone; a block that is zero is carried as none.
//! - The physical populations of p at order m (`populations`): the ground diagonal of p and the excited diagonal of
//!   Σ_{k≤m} ee_k (U·ẽ·U†), normalized by their sum.

use motion_atom::STATES;
use motion_core::{eig_no_kappa, Mat, Vec3, Work, C64, COMPLEX, DIVISION, MOVED};
use motion_model::{Model, Node};

/// A Q-block (eg nq × n, ge n × nq, ee nq × nq) in the eigenbases, each none where zero.
#[derive(Clone, Default)]
struct Q {
    eg: Option<Mat>,
    ge: Option<Mat>,
    ee: Option<Mat>,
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

/// A node's jump components, each its nonzero (row, column, value).
pub(super) fn components(node: &Node) -> Vec<Vec<(usize, usize, C64)>> {
    let mut out = Vec::new();
    for c in 0..node.classes().len() {
        for k in 0..node.classes()[c].components.len() {
            let (layout, values, _) = node.component(c, k);
            out.push(layout.entries.iter().zip(values).filter(|(_, v)| **v != C64::ZERO).map(|(&(b, a), v)| (b as usize, a as usize, *v)).collect());
        }
    }
    out
}

/// F's series at one point (module documentation).
pub(super) struct Series {
    n: usize,
    nq: usize,
    hk: Mat,
    hk_adj: Mat,
    vt: Mat,
    vt_adj: Mat,
    wt: Mat,
    wt_adj: Mat,
    a: Vec<C64>,
    u: Mat,
    u_adj: Mat,
    h: Vec<C64>,
    z: Mat,
    z_adj: Mat,
    z_inv: Mat,
    z_inv_adj: Mat,
    /// Σ_c L_c ⊗ L̄_c into the ground block (row (i, j) of p's n²): from p (column k·n + m) and from Q flat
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
        let block = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
            let mut m = Mat::zeros(rows.len(), cols.len());
            for (i, ii) in rows.clone().enumerate() {
                for (j, jj) in cols.clone().enumerate() {
                    m.data[i * cols.len() + j] = a.data[ii * nf + jj];
                }
            }
            m
        };
        let (hk, w, v, gq) = (block(0..n, 0..n), block(0..n, n..nf), block(n..nf, 0..n), block(n..nf, n..nf));
        work += Work((nf * nf) as f64 * MOVED);
        let (seg, sge) = (nq * n, n * nq);
        let flat = seg + sge + nq * nq;
        // Summed dense (each element pair of a component lands on one place), then kept sparse.
        let n2 = n * n;
        let (mut from_p, mut from_q) = (Mat::zeros(n2, n2), Mat::zeros(n2, flat));
        for c in components(f) {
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
        let vt = mul(&mul(&u_inv, &v, &mut work), &z, &mut work);
        let wt = mul(&mul(&z_inv, &w, &mut work), &u, &mut work);
        let series = Series {
            n,
            nq,
            hk_adj: hk.adjoint(),
            hk,
            vt_adj: vt.adjoint(),
            vt,
            wt_adj: wt.adjoint(),
            wt,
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

    /// A⁻¹ on Q̃, elementwise (module documentation).
    fn divide(&self, q: &Q, work: &mut Work) -> Q {
        let i = C64::I;
        let div = |y: &Option<Mat>, l: &[C64], r: &[C64], work: &mut Work| {
            y.as_ref().map(|y| {
                let mut x = y.clone();
                for a in 0..y.rows {
                    for b in 0..y.cols {
                        x.data[a * y.cols + b] = i * y.data[a * y.cols + b] / (l[a] - r[b].conj());
                    }
                }
                *work += Work((y.rows * y.cols) as f64 * (2.0 * COMPLEX + DIVISION));
                x
            })
        };
        Q { eg: div(&q.eg, &self.a, &self.h, work), ge: div(&q.ge, &self.h, &self.a, work), ee: div(&q.ee, &self.a, &self.a, work) }
    }

    /// C₁ on p̃.
    fn drive_in(&self, pt: &Mat, work: &mut Work) -> Q {
        let eg = scaled(mul(&self.vt, pt, work), -C64::I, work);
        let ge = scaled(mul(pt, &self.vt_adj, work), C64::I, work);
        Q { eg: Some(eg), ge: Some(ge), ee: None }
    }

    /// E₁ on Q̃.
    fn drive_within(&self, q: &Q, work: &mut Work) -> Q {
        let (eg, ge) = match &q.ee {
            Some(ee) => (Some(scaled(mul(ee, &self.wt_adj, work), C64::I, work)), Some(scaled(mul(&self.wt, ee, work), -C64::I, work))),
            None => (None, None),
        };
        let ee = match (&q.eg, &q.ge) {
            (None, None) => None,
            (eg_in, ge_in) => {
                let mut x = Mat::zeros(self.nq, self.nq);
                if let Some(g) = ge_in {
                    *work += Mat::mul_add(&mut x, -C64::I, &self.vt, g);
                }
                if let Some(e) = eg_in {
                    *work += Mat::mul_add(&mut x, C64::I, e, &self.vt_adj);
                }
                Some(x)
            }
        };
        Q { eg, ge, ee }
    }

    /// B₁ on Q̃, back in the plain basis.
    fn drive_back(&self, q: &Q, work: &mut Work) -> Mat {
        let mut t = Mat::zeros(self.n, self.n);
        if let Some(eg) = &q.eg {
            *work += Mat::mul_add(&mut t, -C64::I, &self.wt, eg);
        }
        if let Some(ge) = &q.ge {
            *work += Mat::mul_add(&mut t, C64::I, ge, &self.wt_adj);
        }
        mul(&mul(&self.z, &t, work), &self.z_adj, work)
    }

    /// The jumps on p (plain) and on Q̃ (taken back to the plain basis), into the ground block.
    fn jumps(&self, p: &Mat, q: &Q, work: &mut Work) -> Mat {
        let mut flat = Vec::with_capacity(self.flat);
        let mut plain = |x: &Option<Mat>, l: &Mat, r: &Mat, rows: usize, cols: usize, work: &mut Work| match x {
            Some(x) => flat.extend_from_slice(&mul(&mul(l, x, work), r, work).data),
            None => flat.extend(std::iter::repeat_n(C64::ZERO, rows * cols)),
        };
        plain(&q.eg, &self.u, &self.z_adj, self.nq, self.n, work);
        plain(&q.ge, &self.z, &self.u_adj, self.n, self.nq, work);
        plain(&q.ee, &self.u, &self.u_adj, self.nq, self.nq, work);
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
        let negate = |q: Q, work: &mut Work| Q { eg: q.eg.map(|x| scaled(x, -C64::ONE, work)), ge: q.ge.map(|x| scaled(x, -C64::ONE, work)), ee: q.ee.map(|x| scaled(x, -C64::ONE, work)) };
        let first = self.drive_in(&pt, work);
        let first = self.divide(&first, work);
        let mut qs = vec![negate(first, work)];
        for _ in 2..=m {
            let next = self.drive_within(qs.last().unwrap(), work);
            let next = self.divide(&next, work);
            qs.push(negate(next, work));
        }
        qs
    }

    /// S_m p (module documentation). Precondition: p n × n. Work: the series' products.
    pub fn apply(&self, p: &Mat, m: usize) -> (Mat, Work) {
        let mut work = Work::default();
        let qs = self.orders(p, m, &mut work);
        let (mut all, mut below) = (Q::default(), Q::default());
        for (k, q) in qs.iter().enumerate() {
            for (acc, x) in [(&mut all.eg, &q.eg), (&mut all.ge, &q.ge), (&mut all.ee, &q.ee)] {
                accumulate(acc, x, &mut work);
            }
            if k + 1 < m {
                for (acc, x) in [(&mut below.eg, &q.eg), (&mut below.ge, &q.ge), (&mut below.ee, &q.ee)] {
                    accumulate(acc, x, &mut work);
                }
            }
        }
        let mut out = Mat::zeros(self.n, self.n);
        work += Mat::mul_add(&mut out, -C64::I, &self.hk, p);
        work += Mat::mul_add(&mut out, C64::I, p, &self.hk_adj);
        let jumped = self.jumps(p, &all, &mut work);
        work += out.add_scaled(C64::ONE, &jumped);
        if below.eg.is_some() || below.ge.is_some() {
            let back = self.drive_back(&below, &mut work);
            work += out.add_scaled(C64::ONE, &back);
        }
        (out, work)
    }

    /// The physical populations of p at order m (module documentation), indexed by the atom's states. Work: the
    /// series' products.
    pub fn populations(&self, p: &Mat, m: usize) -> ([f64; STATES], Work) {
        let mut work = Work::default();
        let qs = self.orders(p, m, &mut work);
        let mut out = [0.0; STATES];
        for i in 0..self.n {
            out[i] = p.data[i * self.n + i].re;
        }
        let mut ee = None;
        for q in &qs {
            accumulate(&mut ee, &q.ee, &mut work);
        }
        if let Some(ee) = ee {
            let ue = mul(&self.u, &ee, &mut work);
            for e in 0..self.nq {
                let diagonal = (0..self.nq).fold(C64::ZERO, |acc, j| acc.mul_add(ue.data[e * self.nq + j], self.u_adj.data[j * self.nq + e]));
                out[self.n + e] = diagonal.re;
            }
            work += Work((self.nq * self.nq) as f64 * COMPLEX);
        }
        normalize(&mut out);
        (out, work)
    }

    /// The rows of `populations` before its normalization, as one linear map (module documentation): u(p) =
    /// Re(rows·vec(p)), p n × n row-major, rows (n + nq) × n² -- the ground diagonal's selectors, and per excited state e
    /// the functional Σ_{k even ≤ m} (U·q̃_k(p)·U†)_ee taken back through the series by its transposes (from q_m down, each
    /// order's own functional added on the way: one pass a state). The same numbers as `populations` to rounding, for
    /// a point read at many times (`model_error`'s outputs). Precondition: m even. Work: the products.
    pub fn population_rows(&self, m: usize) -> (Mat, Work) {
        let (n, nq) = (self.n, self.nq);
        let mut work = Work::default();
        let t = |x: &Mat| {
            let mut y = Mat::zeros(x.cols, x.rows);
            for i in 0..x.rows {
                for j in 0..x.cols {
                    y.data[j * x.rows + i] = x.data[i * x.cols + j];
                }
            }
            y
        };
        let (vt_t, vt_adj_t, wt_t, wt_adj_t, z_inv_t, z_inv_adj_t) = (t(&self.vt), t(&self.vt_adj), t(&self.wt), t(&self.wt_adj), t(&self.z_inv), t(&self.z_inv_adj));
        // A⁻¹ then the sign, elementwise: q = −i·y/(l_a − r̄_b) (`divide`, `orders`).
        let factor = |l: &[C64], r: &[C64]| {
            let mut x = Mat::zeros(l.len(), r.len());
            for a in 0..l.len() {
                for b in 0..r.len() {
                    x.data[a * r.len() + b] = -C64::I / (l[a] - r[b].conj());
                }
            }
            x
        };
        let (k_eg, k_ge, k_ee) = (factor(&self.a, &self.h), factor(&self.h, &self.a), factor(&self.a, &self.a));
        work += Work((2 * nq * n + nq * nq) as f64 * DIVISION);
        let times = |k: &Mat, g: &Mat, work: &mut Work| {
            let mut x = g.clone();
            for (a, b) in x.data.iter_mut().zip(&k.data) {
                *a = *a * *b;
            }
            *work += Work(x.data.len() as f64 * COMPLEX);
            x
        };
        let mut rows = Mat::zeros(n + nq, n * n);
        for i in 0..n {
            rows.data[i * n * n + i * n + i] = C64::ONE;
        }
        for e in 0..nq {
            // (U·ee·U†)_ee = Σ_{l,j} U_el·ee_lj·(U†)_je: the functional's coefficients on ee.
            let mut h = Mat::zeros(nq, nq);
            for l in 0..nq {
                for j in 0..nq {
                    h.data[l * nq + j] = self.u.data[e * nq + l] * self.u_adj.data[j * nq + e];
                }
            }
            work += Work((nq * nq) as f64 * COMPLEX);
            let mut ee = h.clone();
            let (mut eg, mut ge) = (Mat::zeros(nq, n), Mat::zeros(n, nq));
            for k in (1..m).rev() {
                if (k + 1) % 2 == 0 {
                    // From q_{k+1}'s ee to q_k's coherences: ee' = −i·Ṽ·ge + i·eg·Ṽ†.
                    let post = times(&k_ee, &ee, &mut work);
                    ge = scaled(mul(&vt_t, &post, &mut work), -C64::I, &mut work);
                    eg = scaled(mul(&post, &vt_adj_t, &mut work), C64::I, &mut work);
                } else {
                    // From q_{k+1}'s coherences to q_k's ee: eg' = i·ee·W̃†, ge' = −i·W̃·ee; q_k's own term added.
                    let (post_eg, post_ge) = (times(&k_eg, &eg, &mut work), times(&k_ge, &ge, &mut work));
                    ee = scaled(mul(&post_eg, &wt_adj_t, &mut work), C64::I, &mut work);
                    work += Mat::mul_add(&mut ee, -C64::I, &wt_t, &post_ge);
                    work += ee.add_scaled(C64::ONE, &h);
                }
            }
            // q₁ = C₁p̃ divided: eg = −i·Ṽ·p̃, ge = i·p̃·Ṽ†; p̃ = Z⁻¹·p·Z⁻†.
            let (post_eg, post_ge) = (times(&k_eg, &eg, &mut work), times(&k_ge, &ge, &mut work));
            let mut pt = scaled(mul(&vt_t, &post_eg, &mut work), -C64::I, &mut work);
            work += Mat::mul_add(&mut pt, C64::I, &post_ge, &vt_adj_t);
            let p = mul(&mul(&z_inv_t, &pt, &mut work), &z_inv_adj_t, &mut work);
            rows.data[(n + e) * n * n..(n + e + 1) * n * n].copy_from_slice(&p.data);
        }
        (rows, work)
    }
}

/// The populations divided by their sum.
pub(super) fn normalize(p: &mut [f64; STATES]) {
    let total: f64 = p.iter().sum();
    for x in p.iter_mut() {
        *x /= total;
    }
}
