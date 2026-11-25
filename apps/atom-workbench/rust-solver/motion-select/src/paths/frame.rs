//! One path node as every model sees it (spec `16_refold_paths.md` §2–§5, §7, §9): the node, its block
//! decomposition, the sector at the node's time, the readings' functionals, the slow set's cut, the exact fold on P,
//! the adiabatic order X¹ (and from the neighbours Ẍ and Z²). The node is the point fold (`Model::point_node`,
//! `13_node.md` §5); the sector, its basis and its fold are `riccati`'s.

use super::lab::{self, Lab};
use super::parts::{sub, sum, take};
use motion_atom::GROUND;
use motion_core::{Mat, Vec3, Work, C64};
use motion_model::riccati::{self, Fold, FoldErrors, Sector};
use motion_model::{decompose, refine_ground, BlockEig, Model, Node};

/// The readings' functionals at a node (d each, place order).
#[derive(Clone, Debug)]
pub(crate) struct Functionals {
    /// tr ρ.
    pub trace: Vec<C64>,
    /// The 32 shown rows.
    pub rows: Vec<Vec<C64>>,
    /// F_tot per lab axis.
    pub force: [Vec<C64>; 3],
    /// The local diffusion per lab axis.
    pub diffusion: [Vec<C64>; 3],
    /// ρ_ij of the ground block, i·GROUND + j.
    pub ground: Vec<Vec<C64>>,
}

/// The node, its basis and its readings, before any slow set (spec §2, §4).
pub(crate) struct Base {
    pub t: f64,
    pub r: Vec3,
    pub kappa: Vec3,
    /// The path's velocity there (µm/µs).
    pub v: Vec3,
    /// The node and its block decomposition: L̂̇·m is read through them (`Sector::derivative`), here and from the
    /// neighbours (L̈, spec §7.2).
    pub node: Node,
    pub eig: BlockEig,
    pub sector: Sector,
    pub lab: Lab,
    pub functionals: Functionals,
    /// The ground-like pairs sorted by |μ| ascending, and their |μ|.
    pub order: Vec<usize>,
    pub moduli: Vec<f64>,
    /// The ground-like populations (the cut's floor) and the optical gap (spec §4.3).
    pub floor: usize,
    pub gap: f64,
}

/// What the walk reads of a node's exact fold: X, Λ and the errors; the whole `Fold` only until the node's solves
/// are done (`slim`), and at the path's start node, whose dual the start reads (spec §10).
#[derive(Clone, Debug)]
pub(crate) struct Folded {
    pub x: Mat,
    pub lambda: Mat,
    pub errors: FoldErrors,
    pub full: Option<Fold>,
}

/// The slow block of a node on its P (spec §3, §7).
#[derive(Clone, Debug)]
pub(crate) struct Slow {
    pub p: Vec<usize>,
    pub q: Vec<usize>,
    pub fold: Folded,
    /// L_PQ (s × q), until `slim`.
    pub l_pq: Mat,
    /// L̂̇·[I; X] (d × s), until the neighbours have read L̈ (`slim`).
    pub l_dot_ix: Mat,
    /// Ẋ = −𝒮⁻¹Ric(L̇), X¹ = 𝒮⁻¹(Ẋ) (q × s); Ẍ and Z² by 𝒮 once the neighbours give L̈ (q × s).
    pub x_dot: Mat,
    pub x1: Mat,
    pub x_ddot: Option<Mat>,
    pub z2: Option<Mat>,
    /// Λ_lag = Λ + L_PQ·X¹, Λ̃₁ = (L̇[I; X])_P + L_PQ·Ẋ and Λ̃₂ = (L̈[I; X])_P + 2(L̇[0; Ẋ])_P + L_PQ·Ẍ (s × s): the slow
    /// generator's Taylor along the path about the node (spec §9).
    pub lambda_lag: Mat,
    pub lambda_dot: Mat,
    pub lambda_ddot: Option<Mat>,
    /// The largest 𝒮 solve error at this node (`FoldErrors::solves`, spec §3.3).
    pub solve_error: f64,
    /// The first map's check (spec §7.4; PLAN_FINAL l.364), read while the whole fold stands: per shown row its
    /// functional on [0; X̃_{k+1} − X̃_k] (rows × s), and Λ_{k+1} − Λ_k (s × s), by `Fold::x_step`, `Fold::lambda_step`.
    pub step_rows: Mat,
    pub step_lambda: Mat,
    /// τ_mem of this node's Λ (`memory`), whose 1/ν_min bounds the state term's span.
    pub memory: f64,
}

/// A path node for one model: its base and its slow block, or the whole sector where unseparated (spec §5).
pub(crate) struct Frame {
    pub base: Base,
    pub slow: Option<Slow>,
}

/// The n × n unit matrix E_ji (its reading tr(E_ji ρ) = ρ_ij).
fn unit(n: usize, j: usize, i: usize) -> Mat {
    let mut m = Mat::zeros(n, n);
    m[(j, i)] = C64::ONE;
    m
}

/// The node and its basis at (t, r, κ) on `model` (spec §2, §4.3). `reference`: refine on the ground-like subspace
/// (`13_node.md` §6). Work: the node's, the decomposition's, the sector's and the functionals', counted.
pub(crate) fn base(model: &Model, reference: bool, t: f64, r: Vec3, kappa: Vec3) -> Result<(Base, Work), String> {
    let node = model.point_node(&r, &kappa, t)?;
    let blocks = &model.structure().blocks;
    let states = &model.retained().states;
    let ground: Option<Vec<usize>> =
        reference.then(|| blocks.iter().map(|b| b.iter().filter(|&&i| states[i] < GROUND).count()).collect());
    base_of(node, blocks, ground.as_deref(), model.classes(), model.scene().hbar_over_mass())
}

/// `base` on a node at hand: its blocks, the reference's ground counts per block (refined where given), the photon
/// classes and ħ/m (µm²/µs). Work: as `base`.
pub(crate) fn base_of(
    node: Node,
    blocks: &[Vec<usize>],
    ground: Option<&[usize]>,
    classes: &[motion_model::Class],
    hbar_over_mass: f64,
) -> Result<(Base, Work), String> {
    let mut work = node.work();
    let (t, r, kappa) = (node.t, node.r, node.kappa);
    let n = node.dimension();
    let g0 = lab::mat_of(n, node.generator(0));
    let (mut eig, w) = decompose(&g0, blocks).map_err(|e| format!("the block decomposition did not converge ({e:?})"))?;
    work += w;
    if let Some(ground) = ground {
        work += refine_ground(&mut eig, &g0, ground).map_err(|e| format!("the ground refinement did not converge ({e:?})"))?;
    }
    let (sector, w) = Sector::of(&node, &eig, t)?;
    work += w;
    let (lab, w) = lab::at(&node, classes, t);
    work += w;
    let functional = |o: &Mat, work: &mut Work| {
        let (f, w) = sector.functional(o);
        *work += w;
        f
    };
    let trace = functional(&Mat::identity(n), &mut work);
    let mut rows = Vec::with_capacity(node.lift().rows);
    for s in 0..node.lift().rows {
        let (o, w) = lab::row(node.lift(), s);
        work += w;
        rows.push(functional(&o, &mut work));
    }
    let force = [0, 1, 2].map(|i| functional(&lab.force[i], &mut work));
    let diffusion = [0, 1, 2].map(|i| functional(&lab.diffusion[i], &mut work));
    let g = GROUND.min(n);
    let mut ground = Vec::with_capacity(g * g);
    for i in 0..g {
        for j in 0..g {
            ground.push(functional(&unit(n, j, i), &mut work));
        }
    }
    let v = [hbar_over_mass * kappa[0], hbar_over_mass * kappa[1], hbar_over_mass * kappa[2]];
    // The cut's inputs (spec §4.3).
    let pairs = sector.pairs();
    let mut order: Vec<usize> = (0..sector.dimension).filter(|&i| sector.ground_like[i]).collect();
    let abs: Vec<f64> = sector.mu.iter().map(|m| m.abs()).collect();
    order.sort_by(|&a, &b| abs[a].total_cmp(&abs[b]).then(a.cmp(&b)));
    let moduli = order.iter().map(|&i| abs[i]).collect();
    let floor = order.iter().filter(|&&i| pairs[i].0 == pairs[i].1).count();
    let gap = (0..sector.dimension).filter(|&i| !sector.ground_like[i]).map(|i| abs[i]).fold(f64::INFINITY, f64::min);
    let functionals = Functionals { trace, rows, force, diffusion, ground };
    Ok((Base { t, r, kappa, v, node, eig, sector, lab, functionals, order, moduli, floor, gap }, work))
}

/// The columns of [I; Z] (d × s) on the sector's places: P's unit columns, Q's rows Z (q × s; none for [I; 0]).
pub(crate) fn stacked(d: usize, p: &[usize], q: &[usize], z: Option<&Mat>) -> Mat {
    let s = p.len();
    let mut m = Mat::zeros(d, s);
    for (j, &i) in p.iter().enumerate() {
        m[(i, j)] = C64::ONE;
    }
    if let Some(z) = z {
        for (r, &i) in q.iter().enumerate() {
            for j in 0..s {
                m[(i, j)] = z[(r, j)];
            }
        }
    }
    m
}

/// [0; Z] (d × s): Q's rows Z, P's zero.
fn lower(d: usize, s: usize, q: &[usize], z: &Mat) -> Mat {
    let mut m = Mat::zeros(d, s);
    for (r, &i) in q.iter().enumerate() {
        for j in 0..s {
            m[(i, j)] = z[(r, j)];
        }
    }
    m
}

/// The P and Q rows of a d × s matrix.
fn rows_pq(m: &Mat, p: &[usize], q: &[usize]) -> (Mat, Mat) {
    let all: Vec<usize> = (0..m.cols).collect();
    (sub(m, p, &all), sub(m, q, &all))
}

/// a − b·c (shapes agreeing). Work: the product, counted.
fn minus_product(a: &Mat, b: &Mat, c: &Mat, work: &mut Work) -> Mat {
    let (bc, w) = Mat::mul(b, c);
    *work += w;
    Mat { rows: a.rows, cols: a.cols, data: a.data.iter().zip(&bc.data).map(|(x, y)| *x - *y).collect() }
}

/// The slow block of a base on the first k ground-like pairs by |μ| (spec §3, §5, §7.1): the fold without its dual
/// (`riccati::fold_slow`: the maps by riccati's one rule, the first closed, the second read for q̂, on while the ratio
/// is `MAP_AGAIN` or more; PLAN_FINAL §3.7 映射与次数 -- the walk reads no fast fibre, the dual is made where a start
/// or a landing reads it),
/// L̂̇·[I; X] by `Sector::derivative`, Ẋ = −𝒮⁻¹Ric(L̇), Ric(L̇) = (L̇[I; X])_Q − X(L̇[I; X])_P, X¹ = 𝒮⁻¹(Ẋ) (each solve
/// handed to the fold's sep_node), the per-node check, Λ_lag and Λ̃₁. `None` where the node is unseparated (the map, a
/// solve or the check). Work: the fold's, the derivative's, the solves' and the products', counted.
pub(crate) fn slow(base: &Base, k: usize) -> (Option<Slow>, Work) {
    let mut work = Work::default();
    let sector = &base.sector;
    let d = sector.dimension;
    let mut p: Vec<usize> = base.order[..k.min(base.order.len())].to_vec();
    p.sort_unstable();
    let (mut fold, w) = match riccati::fold_slow(sector, &p) {
        Ok(x) => x,
        Err(_) => return (None, work),
    };
    work += w;
    let q = fold.fast().to_vec();
    // L_PQ = B_P·C_Q: diag(μ) has nothing off the diagonal.
    let all_r: Vec<usize> = (0..sector.b.cols).collect();
    let (l_pq, w) = Mat::mul(&sub(&sector.b, &p, &all_r), &sub(&sector.c, &all_r, &q));
    work += w;
    let (l_dot_ix, w) = sector.derivative(&base.node, &base.eig, base.v, &stacked(d, &p, &q, Some(&fold.x)));
    work += w;
    let (a_p, a_q) = rows_pq(&l_dot_ix, &p, &q);
    // −Ric(L̇) = −(A_Q − X·A_P).
    let ric = minus_product(&a_q, &fold.x, &a_p, &mut work);
    let scale = frobenius(&a_q) + frobenius(&fold.x) * frobenius(&a_p);
    let minus_ric = Mat { rows: ric.rows, cols: ric.cols, data: ric.data.iter().map(|x| -*x).collect() };
    let (x_dot, e, w) = match riccati::solve_s(&fold, &minus_ric) {
        Ok(x) => x,
        Err(_) => return (None, work),
    };
    work += w;
    fold.read_separation(&e, scale);
    let x_dot_scale = frobenius(&x_dot);
    let (x1, e, w) = match riccati::solve_s(&fold, &x_dot) {
        Ok(x) => x,
        Err(_) => return (None, work),
    };
    work += w;
    fold.read_separation(&e, x_dot_scale);
    let mu_slow = take(&sector.mu, &p);
    if !riccati::separated(&fold, &mu_slow) {
        return (None, work);
    }
    let (lag, w) = Mat::mul(&l_pq, &x1);
    work += w;
    let lambda_lag = sum(&fold.lambda, &lag);
    let (b, w) = Mat::mul(&l_pq, &x_dot);
    work += w;
    let lambda_dot = sum(&a_p, &b);
    let solve_error = fold.errors.solves;
    // The first map's check: the rows on [0; ΔX̃] and ΔΛ = Λ_{k+1} − Λ_k column by column.
    let s_dim = p.len();
    let rows = &base.functionals.rows;
    let mut step_rows = Mat::zeros(rows.len(), s_dim);
    let dx = fold.x_step();
    for (r, f) in rows.iter().enumerate() {
        for (qi, &place) in q.iter().enumerate() {
            let fq = f[place];
            for j in 0..s_dim {
                step_rows[(r, j)] = step_rows[(r, j)].mul_add(fq, dx[(qi, j)]);
            }
        }
    }
    work += Work(motion_core::COMPLEX * (rows.len() * q.len() * s_dim) as f64);
    let mut step_lambda = Mat::zeros(s_dim, s_dim);
    for j in 0..s_dim {
        let mut e = vec![C64::ZERO; s_dim];
        e[j] = C64::ONE;
        let (col, w) = fold.lambda_step(&e);
        work += w;
        for (i, v) in col.into_iter().enumerate() {
            step_lambda[(i, j)] = v;
        }
    }
    let (memory, w) = super::memory_of_generator(&fold.lambda);
    work += w;
    let fold = Folded { x: fold.x.clone(), lambda: fold.lambda.clone(), errors: fold.errors, full: Some(fold) };
    let slow = Slow {
        p,
        q,
        fold,
        l_pq,
        l_dot_ix,
        x_dot,
        x1,
        x_ddot: None,
        z2: None,
        lambda_lag,
        lambda_dot,
        lambda_ddot: None,
        solve_error,
        step_rows,
        step_lambda,
        memory,
    };
    (Some(slow), work)
}

/// ‖A‖_F. Work: 3 per element + `DIVISION`.
fn frobenius(m: &Mat) -> f64 {
    m.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// The graph Z of frame `from`'s slow manifold seen in frame `to`'s basis (spec §7.2: the manifold's time Taylor
/// read between nodes in one basis): each column [e_j; Z e_j] taken to the lab, into `to`'s coordinates, split
/// [A; B], Z′ = B·A⁻¹. Precondition: both slow, equal s. Work: s unembeds and embeds, one s × s LU, counted.
pub(crate) fn transfer_graph(from: &Base, fs: &Slow, z: &Mat, to: &Base, ts: &Slow) -> Result<(Mat, Work), String> {
    let mut work = Work::default();
    let s = fs.p.len();
    let d = from.sector.dimension;
    let (sp, sq) = (ts.p.len(), ts.q.len());
    let mut a = Mat::zeros(sp, s);
    let mut b = Mat::zeros(sq, s);
    for j in 0..s {
        let mut xp = vec![C64::ZERO; s];
        xp[j] = C64::ONE;
        let xq: Vec<C64> = (0..fs.q.len()).map(|r| z[(r, j)]).collect();
        let full = super::parts::assemble(d, &fs.p, &fs.q, &xp, &xq);
        let (rho, w) = from.sector.unembed(&full);
        work += w;
        let (v, w) = to.sector.embed(&rho);
        work += w;
        for (r, &i) in ts.p.iter().enumerate() {
            a[(r, j)] = v[i];
        }
        for (r, &i) in ts.q.iter().enumerate() {
            b[(r, j)] = v[i];
        }
    }
    let (lu, w) = motion_core::Lu::factor(&a.adjoint()).map_err(|_| "the manifolds do not meet".to_string())?;
    work += w;
    // Z′ = B·A⁻¹ = (A⁻†·B†)†.
    let (zt, w) = lu.solve(&b.adjoint());
    work += w;
    Ok((zt.adjoint(), work))
}

/// L̂̇ of frame `m` at its time, applied to columns given in frame `to`'s coordinates and read back in them: each
/// column taken to the lab and into m's coordinates, L̂̇_m·(that) by `Sector::derivative`, back to `to`'s. Work: two
/// unembeds and embeds per column, the derivative's, counted.
fn derivative_seen(m: &Base, to: &Base, columns: &Mat, work: &mut Work) -> Mat {
    let d = to.sector.dimension;
    let mut there = Mat::zeros(d, columns.cols);
    for j in 0..columns.cols {
        let col: Vec<C64> = (0..d).map(|i| columns[(i, j)]).collect();
        let (rho, w) = to.sector.unembed(&col);
        *work += w;
        let (v, w) = m.sector.embed(&rho);
        *work += w;
        for (i, x) in v.into_iter().enumerate() {
            there[(i, j)] = x;
        }
    }
    let (dm, w) = m.sector.derivative(&m.node, &m.eig, m.v, &there);
    *work += w;
    let mut back = Mat::zeros(d, columns.cols);
    for j in 0..columns.cols {
        let col: Vec<C64> = (0..d).map(|i| dm[(i, j)]).collect();
        let (rho, w) = m.sector.unembed(&col);
        *work += w;
        let (v, w) = to.sector.embed(&rho);
        *work += w;
        for (i, x) in v.into_iter().enumerate() {
            back[(i, j)] = x;
        }
    }
    back
}

/// Ẍ, Ẋ¹, Z² and Λ̃₂ of frame `i` by the operator 𝒮 (spec §7.2–§7.3; the prototype's `refold.rs`: the Riccati
/// equation differentiated twice). L̈[I; X] is the one quantity the neighbours give: their L̂̇ read in this node's
/// coordinates, the centred difference (one-sided at a path's end). Then
/// 𝒮(Ẍ) = −Ric(L̈) − 2[(L̇[0; Ẋ])_Q − X(L̇[0; Ẋ])_P − Ẋ(L̇[I; X])_P] + 2Ẋ·L_PQ·Ẋ;
/// 𝒮(Ẋ¹) = Ẍ − 𝒮̇(X¹), 𝒮̇(Y) = (L̇[0; Y])_Q − X(L̇[0; Y])_P − Ẋ·L_PQ·Y − Y·Λ̃₁;
/// 𝒮(Z²) = Ẋ¹ + X¹·L_PQ·X¹; Λ̃₂ = (L̈[I; X])_P + 2(L̇[0; Ẋ])_P + L_PQ·Ẍ. Every solve handed to sep_node. A path of one
/// node gives no L̈: none of them is read there. A solve that does not converge leaves the node unseparated (§3.3).
/// Work: the derivatives', the transfers', the solves', counted.
pub(crate) fn neighbours(frames: &mut [Frame], i: usize) -> Work {
    let mut work = Work::default();
    let lo = if i > 0 { i - 1 } else { i };
    let hi = if i + 1 < frames.len() { i + 1 } else { i };
    if lo == hi || frames[i].slow.is_none() {
        return work;
    }
    let fi = &frames[i];
    let d = fi.base.sector.dimension;
    let si = fi.slow.as_ref().expect("separated");
    let Some(full) = si.fold.full.as_ref() else { return work };
    let (p, q, x, s) = (&si.p, &si.q, &si.fold.x, si.p.len());
    let ix = stacked(d, p, q, Some(x));
    // L̂̇ at the two ends, in this node's coordinates (this node's own where the end is itself).
    let at = |k: usize, work: &mut Work| if k == i { si.l_dot_ix.clone() } else { derivative_seen(&frames[k].base, &fi.base, &ix, work) };
    let e_lo = at(lo, &mut work);
    let e_hi = at(hi, &mut work);
    let dt = frames[hi].base.t - frames[lo].base.t;
    let l2 = Mat { rows: d, cols: s, data: e_hi.data.iter().zip(&e_lo.data).map(|(a, b)| (*a - *b).scale(1.0 / dt)).collect() };
    let (l2_p, l2_q) = rows_pq(&l2, p, q);
    let (a_p, _) = rows_pq(&si.l_dot_ix, p, q);
    let derive = |m: &Mat, work: &mut Work| {
        let (r, w) = fi.base.sector.derivative(&fi.base.node, &fi.base.eig, fi.base.v, &lower(d, s, q, m));
        *work += w;
        rows_pq(&r, p, q)
    };
    let mut errors: Vec<(riccati::SolveError, f64)> = Vec::new();
    let mut solve = |rhs: &Mat, scale: f64, work: &mut Work| -> Option<Mat> {
        let (y, e, w) = riccati::solve_s(full, rhs).ok()?;
        *work += w;
        errors.push((e, scale));
        Some(y)
    };
    // 𝒮(Ẍ).
    let (f_p, f_q) = derive(&si.x_dot, &mut work);
    let ric2 = minus_product(&l2_q, x, &l2_p, &mut work);
    let inner = {
        let a = minus_product(&f_q, x, &f_p, &mut work);
        minus_product(&a, &si.x_dot, &a_p, &mut work)
    };
    let (lx, w1) = Mat::mul(&si.l_pq, &si.x_dot);
    let (xlx, w2) = Mat::mul(&si.x_dot, &lx);
    work += w1 + w2;
    let rhs = Mat {
        rows: ric2.rows,
        cols: ric2.cols,
        data: ric2.data.iter().zip(&inner.data).zip(&xlx.data).map(|((r, n), m)| -*r - n.scale(2.0) + m.scale(2.0)).collect(),
    };
    let scale = frobenius(&ric2) + 2.0 * frobenius(&inner) + 2.0 * frobenius(&xlx);
    let Some(x_ddot) = solve(&rhs, scale, &mut work) else {
        frames[i].slow = None;
        return work;
    };
    // 𝒮(Ẋ¹) = Ẍ − 𝒮̇(X¹).
    let (g_p, g_q) = derive(&si.x1, &mut work);
    let (lx1, w) = Mat::mul(&si.l_pq, &si.x1);
    work += w;
    let s_dot = {
        let a = minus_product(&g_q, x, &g_p, &mut work);
        let b = minus_product(&a, &si.x_dot, &lx1, &mut work);
        minus_product(&b, &si.x1, &si.lambda_dot, &mut work)
    };
    let rhs1 = Mat { rows: s_dot.rows, cols: s_dot.cols, data: x_ddot.data.iter().zip(&s_dot.data).map(|(a, b)| *a - *b).collect() };
    let Some(x1_dot) = solve(&rhs1, frobenius(&x_ddot) + frobenius(&s_dot), &mut work) else {
        frames[i].slow = None;
        return work;
    };
    // 𝒮(Z²) = Ẋ¹ + X¹·L_PQ·X¹.
    let (x1lx1, w) = Mat::mul(&si.x1, &lx1);
    work += w;
    let Some(z2) = solve(&sum(&x1_dot, &x1lx1), frobenius(&x1_dot) + frobenius(&x1lx1), &mut work) else {
        frames[i].slow = None;
        return work;
    };
    // Λ̃₂.
    let (lxdd, w) = Mat::mul(&si.l_pq, &x_ddot);
    work += w;
    let two_f = Mat { rows: f_p.rows, cols: f_p.cols, data: f_p.data.iter().map(|x| x.scale(2.0)).collect() };
    let lambda_ddot = sum(&sum(&l2_p, &two_f), &lxdd);
    let s = frames[i].slow.as_mut().expect("separated");
    if let Some(full) = s.fold.full.as_mut() {
        for (e, scale) in &errors {
            full.read_separation(e, *scale);
        }
        s.fold.errors = full.errors;
    }
    s.solve_error = s.fold.errors.solves;
    s.x_ddot = Some(x_ddot);
    s.z2 = Some(z2);
    s.lambda_ddot = Some(lambda_ddot);
    work
}

/// A frame as the walk keeps it (spec §9: the walk needs a node's slow block, its readings and its basis, not the
/// matrices it was made of): on a separated node the d × d L̂̇, the whole `Fold` (Λ_F and the map's factors), L_PQ and
/// the refill's factors B, C are dropped; the whole sector's node keeps them for its cells. `keep_ground`: the ground
/// block's functionals and the whole fold stay (the start's node). Work: none.
pub(crate) fn slim(frame: &mut Frame, keep_ground: bool) {
    if let Some(s) = frame.slow.as_mut() {
        if !keep_ground {
            s.fold.full = None;
        }
        s.l_pq = Mat::default();
        s.l_dot_ix = Mat::default();
        frame.base.sector.b = Mat::default();
        frame.base.sector.c = Mat::default();
    }
    if !keep_ground {
        frame.base.functionals.ground = Vec::new();
    }
}

/// The frames of one model on a path's nodes at the slow set of k ground-like pairs (or all on the whole sector),
/// made one node after the other: node i's Ẍ and Z² read once node i + 1 stands, then node i slimmed (`slim`), so
/// at most two nodes hold their whole folds and L̂̇ at once (spec §7.2–§7.3, §9). The first separated node keeps its
/// ground functionals and its whole fold (the start, §10). Work: the nodes', the folds', the solves' and the
/// transfers', counted.
pub(crate) fn frames(
    nodes: &[(f64, Vec3, Vec3)],
    make: &dyn Fn(f64, Vec3, Vec3) -> Result<(Base, Work), String>,
    k: usize,
    whole: bool,
) -> Result<(Vec<Frame>, Work), String> {
    let mut work = Work::default();
    let mut out: Vec<Frame> = Vec::with_capacity(nodes.len());
    let mut start_seen = false;
    let finish = |out: &mut Vec<Frame>, i: usize, work: &mut Work, start_seen: &mut bool| {
        *work += neighbours(out, i);
        let keep = !*start_seen && (out[i].slow.is_some() || whole);
        *start_seen |= keep;
        slim(&mut out[i], keep || (!*start_seen));
    };
    for &(t, r, kappa) in nodes {
        let (b, w) = make(t, r, kappa)?;
        work += w;
        let s = if whole {
            None
        } else {
            let (s, w) = slow(&b, k);
            work += w;
            s
        };
        out.push(Frame { base: b, slow: s });
        let n = out.len();
        if n >= 2 {
            finish(&mut out, n - 2, &mut work, &mut start_seen);
        }
    }
    let n = out.len();
    if n >= 1 {
        finish(&mut out, n - 1, &mut work, &mut start_seen);
    }
    Ok((out, work))
}
