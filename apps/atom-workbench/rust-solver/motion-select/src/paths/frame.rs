//! One path node as every model sees it (spec `16_refold_paths.md` §2–§5, §7, §9): the node, its block
//! decomposition, the sector at the node's time, the readings' functionals, the slow set's cut, the exact fold on P,
//! the adiabatic order X¹ (and from the neighbours Ẍ and Z²). The node is the point fold (`Model::point_node`,
//! `13_node.md` §5); the sector, its basis and its fold are `riccati`'s.

use super::lab::{self, Lab};
use super::parts::{sub, sum, take};
use motion_atom::GROUND;
use motion_core::{Mat, Vec3, Work, C64};
use motion_model::riccati::{self, Fold, FoldErrors, Sector};
use motion_model::{decompose, refine_ground, Model, Node};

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
    pub sector: Sector,
    pub lab: Lab,
    pub functionals: Functionals,
    /// L̂̇ = ∂ₜL̂ + v·∇L̂ (d × d): needed to make the slow block, and by the whole sector's cells; dropped by `slim`
    /// once the node's slow block stands (a d × d per node is what the walk must not hold, spec §9).
    pub l_dot: Option<Mat>,
    /// The ground-like pairs sorted by |μ| ascending, and their |μ|.
    pub order: Vec<usize>,
    pub moduli: Vec<f64>,
    /// The ground-like populations (the cut's floor) and the optical gap (spec §4.3).
    pub floor: usize,
    pub gap: f64,
}

/// What the walk reads of a node's exact fold: X, Y, Λ and the errors; the whole `Fold` (its fast block Λ_F,
/// q × q, and the map's factors) only until the node's solves are done (`slim`).
#[derive(Clone, Debug)]
pub(crate) struct Folded {
    pub x: Mat,
    pub y: Mat,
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
    /// L_PQ (s × q).
    pub l_pq: Mat,
    /// Ẋ (q × s), X¹ = 𝒮⁻¹(Ẋ) (q × s), and from the neighbours Ẍ and Z² (q × s).
    pub x_dot: Mat,
    pub x1: Mat,
    pub x_ddot: Option<Mat>,
    pub z2: Option<Mat>,
    /// Λ_lag = Λ + L_PQ·X¹ and its time derivative along the path L̇_PP + L̇_PQ·X + L_PQ·Ẋ (s × s).
    pub lambda_lag: Mat,
    pub lambda_dot: Mat,
    /// The largest 𝒮 solve error at this node (`FoldErrors::solves`, spec §3.3).
    pub solve_error: f64,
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
    let (l_dot, w) = sector.derivative(&node, &eig, v);
    work += w;
    // The cut's inputs (spec §4.3).
    let pairs = sector.pairs();
    let mut order: Vec<usize> = (0..sector.dimension).filter(|&i| sector.ground_like[i]).collect();
    let abs: Vec<f64> = sector.mu.iter().map(|m| m.abs()).collect();
    order.sort_by(|&a, &b| abs[a].total_cmp(&abs[b]).then(a.cmp(&b)));
    let moduli = order.iter().map(|&i| abs[i]).collect();
    let floor = order.iter().filter(|&&i| pairs[i].0 == pairs[i].1).count();
    let gap = (0..sector.dimension).filter(|&i| !sector.ground_like[i]).map(|i| abs[i]).fold(f64::INFINITY, f64::min);
    let functionals = Functionals { trace, rows, force, diffusion, ground };
    Ok((Base { t, r, kappa, v, sector, lab, functionals, l_dot: Some(l_dot), order, moduli, floor, gap }, work))
}

/// The slow block of a base on the first k ground-like pairs by |μ| (spec §3, §5, §7.1): the fold, Ẋ = −𝒮⁻¹Ric(L̇),
/// X¹ = 𝒮⁻¹(Ẋ) (each solve handed to the fold's sep_node), the per-node check, Λ_lag and its derivative. `None`
/// where the node is unseparated (the map, a solve or the check). Work: the fold's, the solves' and the products',
/// counted.
pub(crate) fn slow(base: &Base, k: usize) -> (Option<Slow>, Work) {
    let mut work = Work::default();
    let sector = &base.sector;
    let mut p: Vec<usize> = base.order[..k.min(base.order.len())].to_vec();
    p.sort_unstable();
    let (mut fold, w) = match riccati::fold(sector, &p) {
        Ok(x) => x,
        Err(_) => return (None, work),
    };
    work += w;
    let q = fold.fast().to_vec();
    // L_PQ = B_P·C_Q: diag(μ) has nothing off the diagonal.
    let all_r: Vec<usize> = (0..sector.b.cols).collect();
    let (l_pq, w) = Mat::mul(&sub(&sector.b, &p, &all_r), &sub(&sector.c, &all_r, &q));
    work += w;
    // Ric(L̇) = L̇_QP + L̇_QQ·X − X·L̇_PP − X·L̇_PQ·X.
    let Some(ld) = base.l_dot.as_ref() else { return (None, work) };
    let l_qp = sub(ld, &q, &p);
    let (qq_x, w1) = Mat::mul(&sub(ld, &q, &q), &fold.x);
    let (x_pp, w2) = Mat::mul(&fold.x, &sub(ld, &p, &p));
    let (pq_x, w3) = Mat::mul(&sub(ld, &p, &q), &fold.x);
    let (x_pq_x, w4) = Mat::mul(&fold.x, &pq_x);
    work += w1 + w2 + w3 + w4;
    let scale = [&l_qp, &qq_x, &x_pp, &x_pq_x].iter().map(|m| frobenius(m)).sum::<f64>();
    let mut minus_ric = l_qp;
    for (((m, a), b), c) in minus_ric.data.iter_mut().zip(&qq_x.data).zip(&x_pp.data).zip(&x_pq_x.data) {
        *m = -(*m + *a - *b - *c);
    }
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
    let (a, w1) = Mat::mul(&sub(ld, &p, &q), &fold.x);
    let (b, w2) = Mat::mul(&l_pq, &x_dot);
    work += w1 + w2;
    let lambda_dot = sum(&sum(&sub(ld, &p, &p), &a), &b);
    let solve_error = fold.errors.solves;
    let fold = Folded { x: fold.x.clone(), y: fold.y.clone(), lambda: fold.lambda.clone(), errors: fold.errors, full: Some(fold) };
    let slow = Slow { p, q, fold, l_pq, x_dot, x1, x_ddot: None, z2: None, lambda_lag, lambda_dot, solve_error };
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

/// Ẍ and Z² of frame `i` from its neighbours (spec §7.2–§7.3): in frame i's basis, Ẍ by the second difference of the
/// graphs X, Ż¹ by the first difference of the transferred X + X¹ less X, then 𝒮(Z²) = Ż¹ + X¹·L_PQ·X¹. Neighbours
/// absent at a path's end take the one side. Work: the transfers, one solve, counted.
pub(crate) fn neighbours(frames: &mut [Frame], i: usize) -> Work {
    let mut work = Work::default();
    let lo = if i > 0 { i - 1 } else { i };
    let hi = if i + 1 < frames.len() { i + 1 } else { i };
    if lo == hi {
        return work;
    }
    let read = |k: usize, with_x1: bool, work: &mut Work| -> Option<Mat> {
        let (fk, fi) = (&frames[k], &frames[i]);
        let (sk, si) = (fk.slow.as_ref()?, fi.slow.as_ref()?);
        if sk.p.len() != si.p.len() {
            return None;
        }
        let z = if with_x1 { sum(&sk.fold.x, &sk.x1) } else { sk.fold.x.clone() };
        if k == i {
            return Some(z);
        }
        let (zt, w) = transfer_graph(&fk.base, sk, &z, &fi.base, si).ok()?;
        *work += w;
        Some(zt)
    };
    let (x_lo, x_hi, z_lo, z_hi) =
        match (read(lo, false, &mut work), read(hi, false, &mut work), read(lo, true, &mut work), read(hi, true, &mut work)) {
            (Some(a), Some(b), Some(c), Some(e)) => (a, b, c, e),
            _ => return work,
        };
    let (t_lo, t_i, t_hi) = (frames[lo].base.t, frames[i].base.t, frames[hi].base.t);
    let Some(si) = frames[i].slow.as_ref() else { return work };
    // Ẍ: the non-uniform second difference on (lo, i, hi); at an end the first difference has no second, none.
    let x_ddot = if lo < i && i < hi {
        let (h1, h2) = (t_i - t_lo, t_hi - t_i);
        let c_lo = 2.0 / (h1 * (h1 + h2));
        let c_i = -2.0 / (h1 * h2);
        let c_hi = 2.0 / (h2 * (h1 + h2));
        let data = x_lo.data.iter().zip(&si.fold.x.data).zip(&x_hi.data)
            .map(|((a, b), c)| a.scale(c_lo) + b.scale(c_i) + c.scale(c_hi)).collect();
        Some(Mat { rows: x_lo.rows, cols: x_lo.cols, data })
    } else {
        None
    };
    // Ż¹ = d(X + X¹ − X)/dt by the centred (or one-sided) difference.
    let dt = t_hi - t_lo;
    let z1_dot = Mat {
        rows: z_lo.rows,
        cols: z_lo.cols,
        data: z_hi.data.iter().zip(&x_hi.data).zip(z_lo.data.iter().zip(&x_lo.data))
            .map(|((zh, xh), (zl, xl))| ((*zh - *xh) - (*zl - *xl)).scale(1.0 / dt)).collect(),
    };
    let (a, w1) = Mat::mul(&si.l_pq, &si.x1);
    let (b, w2) = Mat::mul(&si.x1, &a);
    work += w1 + w2;
    let scale = frobenius(&z1_dot) + frobenius(&b);
    let rhs = sum(&z1_dot, &b);
    let Some(full) = si.fold.full.as_ref() else { return work };
    let z2 = match riccati::solve_s(full, &rhs) {
        Ok((z2, e, w)) => {
            work += w;
            if let Some(s) = frames[i].slow.as_mut() {
                if let Some(full) = s.fold.full.as_mut() {
                    full.read_separation(&e, scale);
                    s.fold.errors = full.errors;
                }
                s.solve_error = s.fold.errors.solves;
            }
            Some(z2)
        }
        Err(_) => {
            // A solve that does not converge: the node is unseparated (spec §3.3).
            frames[i].slow = None;
            return work;
        }
    };
    if let Some(s) = frames[i].slow.as_mut() {
        s.x_ddot = x_ddot;
        s.z2 = z2;
    }
    work
}

/// A frame as the walk keeps it (spec §9: the walk needs a node's slow block, its readings and its basis, not the
/// matrices it was made of): on a separated node the d × d L̂̇, the whole `Fold` (Λ_F and the map's factors), L_PQ and
/// the refill's factors B, C are dropped; the whole sector's node keeps them for its cells. `keep_ground`: the ground
/// block's functionals stay (the start's node). Work: none.
pub(crate) fn slim(frame: &mut Frame, keep_ground: bool) {
    if let Some(s) = frame.slow.as_mut() {
        s.fold.full = None;
        s.l_pq = Mat::default();
        frame.base.l_dot = None;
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
/// ground functionals (the start, §10). Work: the nodes', the folds', the solves' and the transfers', counted.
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
