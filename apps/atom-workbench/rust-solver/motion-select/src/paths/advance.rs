//! One model advanced along one path (spec `16_refold_paths.md` §9–§11; `17_select.md` §2.3): the state on P by
//! Λ_lag, read lifted by X + X¹ (and with X alone and with Z² for a₁ and e_ad), the whole sector where a node is
//! unseparated; the cells' maps kept for the temperature's two backward sweeps per axis.

use super::cell::{propagator, tangent, times};
use super::frame::{Frame, Slow};
use super::lab;
use super::parts::{assemble, dot, sum, take};
use motion_atom::GROUND;
use motion_core::units::KT_PER_UK;
use motion_core::{Lu, Mat, Vec3, Work, C64};
use motion_model::Model;

/// The readings at one visited node (spec §9).
#[derive(Clone, Debug)]
pub(crate) struct NodeRead {
    pub t: f64,
    /// The shown rows lifted by X, X + X¹ and X + X¹ + Z² (the last equal to the middle where Z² is not read), each
    /// over its own trace.
    pub rows: [Vec<f64>; 3],
    /// F̄ (1/µm/µs), the local diffusion D_loc (1/µm²/µs) per axis.
    pub force: Vec3,
    pub diffusion: Vec3,
    /// The lab density (n × n, trace one).
    pub rho: Mat,
    /// The ground populations (Σ = 1).
    pub populations: [f64; GROUND],
}

/// A model's walk along a path at one node stride and sub-step count.
pub(crate) struct Walked {
    pub reads: Vec<NodeRead>,
    /// The visited frames' indices.
    pub visited: Vec<usize>,
    /// Per cell k (visited[k] → visited[k + 1]) its map from the coordinates at k to those at k + 1.
    pub maps: Vec<Mat>,
    /// The coordinates at each visited node.
    pub states: Vec<Vec<C64>>,
}

/// The coordinates' dimension at a frame: s on the slow block, d on the whole sector.
pub(crate) fn dim(f: &Frame) -> usize {
    match &f.slow {
        Some(s) => s.p.len(),
        None => f.base.sector.dimension,
    }
}

/// The graph at a time offset δ after the node: X + δẊ + ½δ²Ẍ + X¹ (+ Z²) (spec §7.2–§7.3).
pub(crate) fn graph(s: &Slow, delta: f64, with_z2: bool) -> Mat {
    let mut z = sum(&s.fold.x, &s.x1);
    if delta != 0.0 {
        z.add_scaled(C64::real(delta), &s.x_dot);
        if let Some(xdd) = &s.x_ddot {
            z.add_scaled(C64::real(0.5 * delta * delta), xdd);
        }
    }
    if with_z2 {
        if let Some(z2) = &s.z2 {
            z = sum(&z, z2);
        }
    }
    z
}

/// The full dressed coordinate (d) of a state x on a frame, lifted by the graph z on the slow block. Work: q·s
/// `COMPLEX`.
pub(crate) fn lift(f: &Frame, x: &[C64], z: Option<&Mat>) -> (Vec<C64>, Work) {
    match (&f.slow, z) {
        (Some(s), Some(z)) => {
            let (xq, w) = z.apply(x);
            (assemble(f.base.sector.dimension, &s.p, &s.q, x, &xq), w)
        }
        _ => (x.to_vec(), Work::default()),
    }
}

/// The coordinates on a frame of a full dressed coordinate w: on the slow block the projection along the fast fibre,
/// ρ_P = (I − YX)⁻¹(w_P − Y·w_Q) (spec §3.4, §12: T = [[I, Y], [X, I]]); the whole sector w itself. Work: one s × s
/// LU and the products, counted.
pub(crate) fn project(f: &Frame, w: &[C64]) -> Result<(Vec<C64>, Work), String> {
    let Some(s) = &f.slow else { return Ok((w.to_vec(), Work::default())) };
    let mut work = Work::default();
    let (yw, w1) = s.fold.y.apply(&take(w, &s.q));
    let (yx, w2) = Mat::mul(&s.fold.y, &s.fold.x);
    work += w1 + w2;
    let mut m = Mat::identity(s.p.len());
    work += m.add_scaled(C64::real(-1.0), &yx);
    let rhs: Vec<C64> = take(w, &s.p).iter().zip(&yw).map(|(a, b)| *a - *b).collect();
    let (lu, w3) = Lu::factor(&m).map_err(|_| "the fast fibre meets the slow block".to_string())?;
    let (x, w4) = lu.solve(&super::parts::column(&rhs));
    work += w3 + w4;
    Ok((x.data, work))
}

/// The readings of a state x at a frame (spec §9: read on P, lifted by X + X¹). Work: the lifts, the functionals'
/// dots, one unembed, counted.
fn read(f: &Frame, x: &[C64]) -> Result<(NodeRead, Work), String> {
    let mut work = Work::default();
    let fun = &f.base.functionals;
    let lifts: [Option<Mat>; 3] = match &f.slow {
        Some(s) => [Some(s.fold.x.clone()), Some(graph(s, 0.0, false)), Some(graph(s, 0.0, true))],
        None => [None, None, None],
    };
    let mut rows: [Vec<f64>; 3] = Default::default();
    let mut full_best = Vec::new();
    for (k, z) in lifts.iter().enumerate() {
        let (full, w) = lift(f, x, z.as_ref());
        work += w;
        let tr = dot(&fun.trace, &full, &mut work).re;
        rows[k] = fun.rows.iter().map(|r| dot(r, &full, &mut work).re / tr).collect();
        if k == 2 {
            full_best = full;
        }
    }
    let tr = dot(&fun.trace, &full_best, &mut work).re;
    let force = [0, 1, 2].map(|i| dot(&fun.force[i], &full_best, &mut work).re / tr);
    let diffusion = [0, 1, 2].map(|i| dot(&fun.diffusion[i], &full_best, &mut work).re / tr);
    let (mut rho, w) = f.base.sector.unembed(&full_best);
    work += w;
    for e in rho.data.iter_mut() {
        *e = e.scale(1.0 / tr);
    }
    let mut populations = [0.0; GROUND];
    let g = GROUND.min(rho.rows);
    let total: f64 = (0..g).map(|i| rho[(i, i)].re).sum();
    for (i, p) in populations.iter_mut().enumerate().take(g) {
        *p = rho[(i, i)].re / total;
    }
    Ok((NodeRead { t: f.base.t, rows, force, diffusion, rho, populations }, work))
}

/// The generator and its derivative of a frame's coordinates: Λ_lag and Λ̇ on the slow block; L̂ = diag(μ) + B·C and
/// L̂̇ on the whole sector. Work: the B·C product, counted.
fn generator(f: &Frame) -> (Mat, Mat, Work) {
    match &f.slow {
        Some(s) => (s.lambda_lag.clone(), s.lambda_dot.clone(), Work::default()),
        None => {
            let sector = &f.base.sector;
            let (mut l, w) = Mat::mul(&sector.b, &sector.c);
            for (i, m) in sector.mu.iter().enumerate() {
                l[(i, i)] += *m;
            }
            (l, f.base.l_dot.clone(), w)
        }
    }
}

/// The map of one cell from frame a to frame b (spec §9): the propagator in a's coordinates by its generator's
/// first-order Taylor about a, then each column lifted by a's graph at the cell's end, taken to the lab, into b's
/// coordinates. Work: the propagator's, the columns' unembeds and embeds and projections, counted.
fn cell_map(fa: &Frame, fb: &Frame, substeps: usize) -> Result<(Mat, Work), String> {
    let mut work = Work::default();
    let c = fb.base.t - fa.base.t;
    let (g, g_dot, w) = generator(fa);
    work += w;
    let mut g_mid = g;
    work += g_mid.add_scaled(C64::real(0.5 * c), &g_dot);
    let (u, w) = propagator(&g_mid, &g_dot, c, substeps)?;
    work += w;
    let (na, nb) = (dim(fa), dim(fb));
    let z_end = fa.slow.as_ref().map(|s| graph(s, c, false));
    let mut t = Mat::zeros(nb, na);
    for k in 0..na {
        let mut e = vec![C64::ZERO; na];
        e[k] = C64::ONE;
        let (full, w) = lift(fa, &e, z_end.as_ref());
        work += w;
        let (rho, w) = fa.base.sector.unembed(&full);
        work += w;
        let (wv, w) = fb.base.sector.embed(&rho);
        work += w;
        let (xb, w) = project(fb, &wv)?;
        work += w;
        for (r, v) in xb.into_iter().enumerate() {
            t[(r, k)] = v;
        }
    }
    let (m, w) = Mat::mul(&t, &u);
    work += w;
    Ok((m, work))
}

/// The model advanced on the frames visited every `stride`-th from `x0` (the start's coordinates on frame 0) with
/// `substeps` sub-steps a cell (spec §9, §11). Work: the cells', the readings', counted.
pub(crate) fn walk(frames: &[Frame], x0: Vec<C64>, stride: usize, substeps: usize) -> Result<(Walked, Work), String> {
    let mut work = Work::default();
    let visited: Vec<usize> = (0..frames.len()).step_by(stride.max(1)).collect();
    let mut reads = Vec::with_capacity(visited.len());
    let mut maps = Vec::with_capacity(visited.len());
    let mut states = Vec::with_capacity(visited.len());
    let mut x = x0;
    for (k, &i) in visited.iter().enumerate() {
        let (r, w) = read(&frames[i], &x)?;
        work += w;
        reads.push(r);
        states.push(x.clone());
        if let Some(&j) = visited.get(k + 1) {
            let (m, w) = cell_map(&frames[i], &frames[j], substeps)?;
            work += w;
            let (next, w) = m.apply(&x);
            work += w;
            maps.push(m);
            x = next;
        }
    }
    Ok((Walked { reads, visited, maps, states }, work))
}

/// What the temperature reads per visited node and axis (`17_select.md` §2.3), in µK/µs: the heating H_a =
/// (ħ/m)(2D_loc + J_lin)/k_B, the mean force's power W_a = 2v_aF̄_a/k_B and the J_M bound (ħ/m)·2∫√(Var F·Var y)/k_B.
pub(crate) struct Sweep {
    pub heating: Vec<Vec3>,
    pub power: Vec<Vec3>,
    pub bound: Vec<Vec3>,
    /// The loss energy and the trap force −∇V_loss per node.
    pub energy: Vec<f64>,
    pub trap_force: Vec<Vec3>,
}

/// The operator O_y of a coordinate functional y on a frame: the full functional (y(I − YX)⁻¹, −y(I − YX)⁻¹Y) on the
/// slow block, then O_ji = y_full·embed(E_ij). Work: n² embeds and the dots, counted.
fn operator_of(f: &Frame, y: &[C64]) -> Result<(Mat, Work), String> {
    let mut work = Work::default();
    let sector = &f.base.sector;
    let d = sector.dimension;
    let full = match &f.slow {
        None => y.to_vec(),
        Some(s) => {
            let (yx, w) = Mat::mul(&s.fold.y, &s.fold.x);
            work += w;
            let mut m = Mat::identity(s.p.len());
            work += m.add_scaled(C64::real(-1.0), &yx);
            // y(I − YX)⁻¹ = ((I − YX)⁻ᵀ yᵀ)ᵀ.
            let mt = Mat { rows: m.cols, cols: m.rows, data: (0..m.cols * m.rows).map(|k| m[(k % m.rows, k / m.rows)]).collect() };
            let (lu, w) = Lu::factor(&mt).map_err(|_| "the fast fibre meets the slow block".to_string())?;
            work += w;
            let (yp, w) = lu.solve(&super::parts::column(y));
            work += w;
            // −y(I − YX)⁻¹·Y.
            let mut yq = vec![C64::ZERO; s.q.len()];
            for (r, &a) in yp.data.iter().enumerate() {
                for (c, o) in yq.iter_mut().enumerate() {
                    *o = o.mul_add(-a, s.fold.y[(r, c)]);
                }
            }
            assemble(d, &s.p, &s.q, &yp.data, &yq)
        }
    };
    let n = f.base.lab.n;
    let mut o = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut e = Mat::zeros(n, n);
            e[(i, j)] = C64::ONE;
            let (v, w) = sector.embed(&e);
            work += w;
            o[(j, i)] = dot(&full, &v, &mut work);
        }
    }
    Ok((o, work))
}

/// Var_ρ of an operator's Hermitian part H = (O + O†)/2: tr(H²ρ) − tr(Hρ)². Work: one n³ product, counted.
fn variance(o: &Mat, rho: &Mat, work: &mut Work) -> f64 {
    let n = o.rows;
    let mut h = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] = (o[(i, j)] + o[(j, i)].conj()).scale(0.5);
        }
    }
    let (h2, w) = Mat::mul(&h, &h);
    *work += w;
    // tr(Aρ) = Σ_ij A_ij ρ_ji = tr(A†·ρ)* … read directly.
    let tr = |a: &Mat, work: &mut Work| {
        let mut s = C64::ZERO;
        for i in 0..n {
            for j in 0..n {
                s = s.mul_add(a[(i, j)], rho[(j, i)]);
            }
        }
        *work += Work(motion_core::COMPLEX * (n * n) as f64);
        s.re
    };
    let m = tr(&h, work);
    (tr(&h2, work) - m * m).max(0.0)
}

/// The temperature's per-node readings along one walk (`17_select.md` §2.3): D_loc, W, and per axis two backward
/// sweeps of the adjoint y_a(u) = ∫_u^L R_a(s, u)·F_tot,a(s)ᵀ·𝒰(s, u) ds through the cells' maps, R_a(s, u) =
/// [Φ(s)Φ(u)⁻¹]_κκ = Φ_κy(s)·(−Φ_yκ(u)) + Φ_κκ(s)·Φ_yy(u) (det Φ = 1); J_lin(u) = 2·Re y_a(u)·src_a(u), src_a =
/// Σ_c b_c,a·L_cρL_c† − (Σ_c b_c,a λ_c)ρ, b_c,a the class's mean kick at the node; the J_M bound 2√(Var_ρ F_a·Var_ρ y_a).
/// Each path before its loss only (the walk is cut there). Work: the sweeps', the sources' and the bounds', counted.
pub(crate) fn sweep(model: &Model, frames: &[Frame], walked: &Walked, path_velocity: &[Vec3]) -> Result<(Sweep, Work), String> {
    let mut work = Work::default();
    let hm = model.scene().hbar_over_mass();
    let depths = model.depths();
    let m = walked.visited.len();
    let mut energy = Vec::with_capacity(m);
    let mut trap_force = Vec::with_capacity(m);
    let mut curvature = Vec::with_capacity(m);
    for (k, &i) in walked.visited.iter().enumerate() {
        let b = &frames[i].base;
        let p = &walked.reads[k].populations;
        let (loss, w) = model.scene().loss_energy(&depths, &b.r, &b.kappa, p);
        work += w;
        energy.push(loss.energy);
        let (wells, w) = model.scene().trap_potential(&depths, &b.r);
        work += w;
        let mut g = [0.0; 3];
        let mut hess = [0.0; 3];
        for (well, &pg) in wells.iter().zip(p.iter()) {
            for a in 0..3 {
                g[a] -= pg * well.gradient[a];
                hess[a] += pg * well.hessian[a][a];
            }
        }
        trap_force.push(g);
        curvature.push(hess);
    }
    // The cells' quadrature weights (trapezoid on the visited nodes).
    let t: Vec<f64> = walked.reads.iter().map(|r| r.t).collect();
    let weight: Vec<f64> = (0..m)
        .map(|k| {
            let lo = if k > 0 { t[k - 1] } else { t[k] };
            let hi = if k + 1 < m { t[k + 1] } else { t[k] };
            0.5 * (hi - lo)
        })
        .collect();
    // Φ(t_k) from the walk's first node, per axis.
    let mut phi = vec![[[[1.0, 0.0], [0.0, 1.0]]; 3]; m];
    for k in 1..m {
        for a in 0..3 {
            phi[k][a] = times(&tangent(curvature[k - 1][a], t[k] - t[k - 1], hm), &phi[k - 1][a]);
        }
    }
    let mut heating = vec![[0.0; 3]; m];
    let mut power = vec![[0.0; 3]; m];
    let mut bound = vec![[0.0; 3]; m];
    for k in 0..m {
        let v = path_velocity.get(k).copied().unwrap_or([0.0; 3]);
        for a in 0..3 {
            power[k][a] = 2.0 * v[a] * walked.reads[k].force[a] / KT_PER_UK;
        }
    }
    for a in 0..3 {
        // z_j(k) = α_j(k)·f_k·w_k + z_j(k + 1)·M_k, α₁ = Φ_κy, α₂ = Φ_κκ.
        let mut z: [Vec<C64>; 2] = [Vec::new(), Vec::new()];
        for k in (0..m).rev() {
            let f = &frames[walked.visited[k]];
            let fun = force_functional(f, a, &mut work);
            // y(k) from the later nodes only (s > u).
            let later: [Vec<C64>; 2] = if k + 1 < m {
                [0, 1].map(|j| row_times(&z[j], &walked.maps[k], &mut work))
            } else {
                [vec![C64::ZERO; dim(f)], vec![C64::ZERO; dim(f)]]
            };
            let (b1, b2) = (-phi[k][a][0][1], phi[k][a][0][0]);
            let y: Vec<C64> = later[0].iter().zip(&later[1]).map(|(x, w)| x.scale(b1) + w.scale(b2)).collect();
            // The source on this node's coordinates.
            let rho = &walked.reads[k].rho;
            let n = rho.rows;
            let mut src = Mat::zeros(n, n);
            let mut mean = 0.0;
            for j in &f.base.lab.jumps {
                let (bk, rate, w) = lab::kick(j, rho);
                work += w;
                mean += bk[a] * rate;
                let (lr, w1) = Mat::mul(&j.value, rho);
                let (lrl, w2) = Mat::mul(&lr, &j.value.adjoint());
                work += w1 + w2;
                work += src.add_scaled(C64::real(bk[a]), &lrl);
            }
            work += src.add_scaled(C64::real(-mean), rho);
            let (wv, w) = f.base.sector.embed(&src);
            work += w;
            let (sc, w) = project(f, &wv)?;
            work += w;
            let j_lin = 2.0 * dot(&y, &sc, &mut work).re;
            heating[k][a] = hm * (2.0 * walked.reads[k].diffusion[a] + j_lin) / KT_PER_UK;
            // The J_M bound, zero by structure where F_a has no variance on ρ (per node).
            let var_f = variance(&f.base.lab.force[a], rho, &mut work);
            if var_f > 0.0 && y.iter().any(|c| *c != C64::ZERO) {
                let (oy, w) = operator_of(f, &y)?;
                work += w;
                let var_y = variance(&oy, rho, &mut work);
                bound[k][a] = hm * 2.0 * (var_f * var_y).sqrt() / KT_PER_UK;
            }
            for (j, alpha) in [phi[k][a][1][0], phi[k][a][1][1]].into_iter().enumerate() {
                let mut zn: Vec<C64> = fun.iter().map(|x| x.scale(alpha * weight[k])).collect();
                if k + 1 < m {
                    for (o, l) in zn.iter_mut().zip(&later[j]) {
                        *o += *l;
                    }
                }
                z[j] = zn;
            }
        }
    }
    Ok((Sweep { heating, power, bound, energy, trap_force }, work))
}

/// The force functional on a frame's coordinates (lifted by X + X¹ on the slow block). Work: q·s `COMPLEX`.
fn force_functional(f: &Frame, a: usize, work: &mut Work) -> Vec<C64> {
    let full = &f.base.functionals.force[a];
    match &f.slow {
        Some(s) => super::parts::slow_functional(full, &s.p, &s.q, &graph(s, 0.0, false), work),
        None => full.clone(),
    }
}

/// The row vector z·M. Work: rows·cols `COMPLEX`.
fn row_times(z: &[C64], m: &Mat, work: &mut Work) -> Vec<C64> {
    let mut out = vec![C64::ZERO; m.cols];
    for (r, &zr) in z.iter().enumerate() {
        for (c, o) in out.iter_mut().enumerate() {
            *o = o.mul_add(zr, m[(r, c)]);
        }
    }
    *work += Work(motion_core::COMPLEX * (m.rows * m.cols) as f64);
    out
}
