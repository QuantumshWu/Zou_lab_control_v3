//! The momentum diffusion (spec `14_step.md` §7; owner of "动量扩散的二次型", and the reader of K_f,
//! `20_ownership.md` §1).
//!
//! - **The quadratic form**, read each step on the middle state x_m and added to κ along the trajectory's own Brownian
//!   path (`brownian.rs`). Per jump source (class, and part on a split model) with u_a = L_{c,a}x and its gradient:
//!   the rate r = Σ‖u_a‖², the absorption's mean m_i = Σ Im⟨u_a|∂_iu_a⟩ and second moment C_ij = Σ Re⟨∂_iu_a|∂_ju_a⟩
//!   (the channels' ½Σ sym(∇_aL†∇_bL) is C/2). A jump carries the conditional mean k = m/r as far as one photon's
//!   momentum goes (`photon.rs`), so the step carries the rest: the force F_s = m − r·k and the second moment's rate
//!   C − r·kkᵀ (positive semidefinite by Cauchy–Schwarz).
//! - **All-ground models add no K_f** 【R3 §2.2】.
//! - **Explicit models add the fast part** 【R3 §4.2】: 2·sym(Re⟨K_a x|F_tot,b x⟩/‖x‖² − ⟨K_a⟩⟨F_tot,b⟩),
//!   F_tot = −∇H_eff − (i/2)Σ(L†∇L − ∇L†L) (`total_force`), K_a once a step on the middle node (`fast_noise_on_step`):
//!   the sector of the node's states in its own dressed basis, the slow set every ground-like pair, the first map
//!   with its k/k+1 account (`riccati::fold_slow` and `riccati::dual`), the closed form `riccati::fast_noise`, and the first order along the
//!   path, +𝓡†𝓡†(Ḟ + 𝓛̇†K) (the node's own `fast_noise()` is never filled and not read); saturated to
//!   unseparated, the driven–spectator coherences moved into the fast set once. The account -- the map's error and
//!   (ν/κ_F,min)², relative, per unit time -- goes to the trajectory's `Outcome::fast_account`.
//! - The rate is factored (`factor`) and put through the step's Brownian increment and first moment in the reference's
//!   flow (`spreading`).

use crate::photon::{inner, sources, ChannelAt};
use crate::reference::{dot, stumpff, stumpff3, Reference};
use motion_core::units::rounding;
use motion_core::{Herm, Mat, Mat3, Vec3, Work, C64, COMPLEX, DIVISION};
use motion_model::riccati::{self, Dual, FastSolve, Fold, Rates, Sector};
use motion_atom::GROUND;
use motion_model::{decompose, Class, Node};

/// The step's momentum diffusion on the middle state x (spec §7). Owner: "动量扩散的二次型". Precondition:
/// `channels` the middle's channels (a source each (class, part), `photon::sources`); `gradient` the channels' second
/// moment ½Σ_c sym(∂_aL_c†∂_bL_c) on x, the node's one implementation (`Node::gradient_moment`, read on x); `fast`
/// the step's K_f with the probes F_tot (n × n, `Probes::force`) on explicit models, none on all-ground ones. Returns the second moment's rate
/// C = 2D (1/µm²/µs, symmetric positive semidefinite to round-off), the force F_s the jumps do not carry (1/µm/µs), and
/// the size its entries are summed from (for `factor`'s rounding). Work: per source and axis n² `COMPLEX` products,
/// the K_f terms' 6n² `COMPLEX`.
pub(crate) fn diffusion(
    channels: &[ChannelAt],
    classes: &[Class],
    gradient: &Mat3,
    fast: Option<(&[Herm; 3], &[Mat; 3])>,
    x: &[C64],
) -> (Mat3, Vec3, f64, Work) {
    let _p = crate::prof::section(crate::prof::Id::Diffusion);
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    // The second moment's rate C = 2·½Σ sym(∂L†∂L), the node's.
    let mut c2 = gradient.map(|row| row.map(|v| 2.0 * v));
    let mut scale = (0..3).map(|a| c2[a][a].abs()).fold(0.0_f64, f64::max);
    let mut drift = [0.0; 3];
    let mut work = 0.0;
    for (class, part) in sources(channels) {
        let cl = &classes[class];
        {
            let (mut r, mut m) = (0.0, [0.0; 3]);
            for ch in channels.iter().filter(|ch| ch.class == class && ch.part == part) {
                let u = ch.apply(0, x).0;
                let du: [Vec<C64>; 3] = std::array::from_fn(|i| ch.apply(1 + i, x).0);
                r += u.iter().map(|z| z.norm_sqr()).sum::<f64>();
                for i in 0..3 {
                    m[i] += inner(&u, &du[i]).im;
                }
                work += COMPLEX * (4 * ch.at.len() + 4 * n) as f64;
            }
            if r == 0.0 {
                continue;
            }
            let (r, m) = (r / norm, m.map(|v| v / norm));
            let mut k = m.map(|v| v / r);
            let size = dot(&k, &k).sqrt();
            if size > cl.absorbed {
                k = k.map(|v| v * cl.absorbed / size);
            }
            for i in 0..3 {
                drift[i] += m[i] - r * k[i];
                for j in 0..3 {
                    c2[i][j] -= r * k[i] * k[j];
                    scale = scale.max(r * k[i] * k[i]);
                }
            }
        }
    }
    if let Some((fast, force)) = fast {
        // F_tot,b x, the node's force probes.
        let ftot: [Vec<C64>; 3] = std::array::from_fn(|b| force[b].apply(x).0);
        work += 3.0 * COMPLEX * (n * n) as f64;
        let kx: [Vec<C64>; 3] = std::array::from_fn(|a| fast[a].0.apply(x).0);
        let mean_k: [f64; 3] = std::array::from_fn(|a| inner(x, &kx[a]).re / norm);
        let mean_f: [f64; 3] = std::array::from_fn(|b| inner(x, &ftot[b]).re / norm);
        let mut within = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                within[a][b] = inner(&kx[a], &ftot[b]).re / norm - mean_k[a] * mean_f[b];
            }
        }
        if pending_on() {
            LAST_WITHIN.with(|c| c.set(std::array::from_fn(|a| std::array::from_fn(|b| within[a][b] + within[b][a]))));
        }
        for a in 0..3 {
            for b in 0..3 {
                c2[a][b] += within[a][b] + within[b][a];
                scale = scale.max(within[a][a].abs() * 2.0);
            }
        }
        work += COMPLEX * (6 * n * n + 12 * n) as f64;
    }
    // Symmetrized to its rounding.
    for a in 0..3 {
        for b in a + 1..3 {
            let s = 0.5 * (c2[a][b] + c2[b][a]);
            (c2[a][b], c2[b][a]) = (s, s);
        }
    }
    (c2, drift, scale, Work(work + 60.0))
}

/// A node's per-slot n × n parts (`Probes::force`, `gradient`; the layout of `decay`) composed at the slots' phases:
/// Σ_k e^{−iΩ_k t}·P_k (n × n). Work: S·n² `COMPLEX`.
pub(crate) fn composed(parts: &[C64], phases: &[C64], n: usize) -> (Mat, Work) {
    let mut out = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
    for (k, ph) in phases.iter().enumerate() {
        for (e, v) in out.data.iter_mut().zip(&parts[k * n * n..(k + 1) * n * n]) {
            *e = e.mul_add(*ph, *v);
        }
    }
    (out, Work(COMPLEX * (phases.len() * n * n) as f64))
}

/// F_tot on a node at its slots' phases (n × n per lab axis): the node's `Probes::force` composed (`composed`).
/// Precondition: the node made with `Making { probes: motion_model::Probing::FORCE }` (or a set with the force). Work: 3 `composed`.
pub(crate) fn total_force(node: &Node, phases: &[C64]) -> Result<([Mat; 3], Work), String> {
    let probes = node.probes().ok_or("the node was made without its probes")?;
    let n = node.dimension();
    let mut work = 0.0;
    let out = std::array::from_fn(|a| {
        let (m, w) = composed(&probes.force[a], phases, n);
        work += w.0;
        m
    });
    Ok((out, Work(work)))
}

/// One node's fast part (`fast_part`): K_f, the fold and its dual (for the first order's solves), the map's
/// relative error and κ_F,min, the slowest decay of the fast set (1/µs).
pub(crate) struct FastPart {
    pub k: [Herm; 3],
    pub fold: Fold,
    pub dual: Dual,
    pub solve: FastSolve,
    pub map_error: f64,
    pub slowest: f64,
}

/// K_f of one node at time t (spec §7 steps 1–5, 9): the sector of the node's states in its own dressed basis (its
/// rest group's block decomposition, `motion_model::decompose`, both with the path's Doppler diagonal `doppler`), the slow set every ground-like pair, the first map with
/// its k/k+1 account (`riccati::fold_slow`: the closed first map, the plain second reading q̂, more only where the last ratio is `MAP_AGAIN` or more; `riccati::dual` likewise) and the closed form `riccati::fast_noise` on the
/// probes. Saturated to unseparated (step 9): the coherences between driven states (ground-like dressed states of a
/// block that holds an excited state) and spectators (those of an all-ground block) are moved into the fast set and the
/// fold made once more. Err: unseparated again, or the node's sector not made -- the trajectory fails ("快部分的光子
/// 不成", `18_solve.md` §5). Work: the parts', counted.
pub(crate) fn fast_part(node: &Node, blocks: &[Vec<usize>], t: f64, probes: &[Mat; 3], doppler: &[f64]) -> Result<(FastPart, Work), String> {
    let n = node.dimension();
    // The rest generator and the node's at t, each with the path's Doppler diagonal K_s·v (spec §7 steps 1–2,
    // AUDIT2_FINAL D13: the step's own frame, as its propagation's Ĥ₀).
    let mut g0 = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    let (mut g, wg) = riccati::generator_at(node, t);
    for (s, d) in doppler.iter().enumerate() {
        g0[(s, s)] += C64::real(*d);
        g[(s, s)] += C64::real(*d);
    }
    let mut work = wg.0 + 2.0 * n as f64;
    let _p = crate::prof::section(crate::prof::Id::KfDecompose);
    let (eig, w0) = decompose(&g0, blocks).map_err(|e| format!("the fast part's decomposition failed ({e:?})"))?;
    drop(_p);
    let _p = crate::prof::section(crate::prof::Id::KfSector);
    let (sector, w1) = Sector::of_generator(node, &g, &eig, t)?;
    drop(_p);
    let _p = crate::prof::section(crate::prof::Id::KfFoldSlow);
    work += w0.0 + w1.0;
    let slow: Vec<usize> = (0..sector.dimension).filter(|&k| sector.ground_like[k]).collect();
    let made = match riccati::fold_slow(&sector, &slow) {
        Ok(made) => made,
        Err(_) => {
            // The dressed states block after block (the sector's numbering): driven where the block holds an excited state.
            let driven: Vec<bool> = eig
                .eig
                .blocks
                .iter()
                .flat_map(|b| {
                    let excited = b.iter().any(|&i| i >= GROUND);
                    std::iter::repeat(excited).take(b.len())
                })
                .collect();
            let pairs = sector.pairs();
            let narrowed: Vec<usize> = slow
                .iter()
                .copied()
                .filter(|&k| {
                    let (a, b) = pairs[k];
                    driven[a] == driven[b]
                })
                .collect();
            work += 4.0 * sector.dimension as f64;
            riccati::fold_slow(&sector, &narrowed).map_err(|e| format!("the fast part is unseparated ({:?})", e.what))?
        }
    };
    drop(_p);
    let (fold, w2) = made;
    let (dual, wd) = riccati::dual(&fold).map_err(|e| format!("the fast part's dual is unseparated ({:?})", e.what))?;
    work += wd.0;
    let _p = crate::prof::section(crate::prof::Id::KfFastNoise);
    let (solve, ws) = riccati::fast_solve(&fold, &dual).map_err(|e| format!("the fast part is unseparated ({:?})", e.what))?;
    work += ws.0;
    let (k, w3) = riccati::fast_noise(&fold, &dual, &solve, probes);
    drop(_p);
    let in_p: std::collections::HashSet<usize> = fold.p.iter().copied().collect();
    let slowest = (0..sector.dimension).filter(|k| !in_p.contains(k)).map(|k| -sector.mu[k].re).fold(f64::INFINITY, f64::min);
    // The map's k/k+1 account (`Fold::err`) and the dual's own (`Dual::err`).
    let map_error = fold.err.max(dual.err);
    work += w2.0 + w3.0 + 2.0 * sector.dimension as f64;
    Ok((FastPart { k, fold, dual, solve, map_error, slowest }, Work(work)))
}

/// The explicit model's K_f on the step's middle with its first order along the path (spec §7 steps 1–7; R3 §4.2
/// item 8): one fold on the middle node, and K_f⁽¹⁾ = +𝓡_f†[K̇_f] with K̇_f = 𝓡_f†[Ḟ + 𝓛̇†K_f]. K is the future force
/// carried back, K(t) = ∫₀^∞ U†(t, t + s)[F(t + s)] ds (`riccati::fast_noise`: the fast part of ∫₀^∞⟨F(t)⟩dt, the
/// regression of ⟨F(t + s)F(t)⟩ forward from ρ(t)); with F(t + s) ≈ F + sḞ and 𝓛(t + s′) ≈ 𝓛 + s′𝓛̇ inside the
/// propagator, ∫₀^∞ s e^{𝓛†s}ds = 𝓡†² gives K + 𝓡†²Ḟ + 𝓡†²𝓛̇†𝓡†F = K + 𝓡†𝓡†(Ḟ + 𝓛̇†K): the old engine's
/// K + 𝓡_Q†𝓡_Q†(dF/ds + (d𝓛/ds)†K) with s the forward time along the path, and R3's 𝓡_f†[dK_f/dt]. Ḟ the probes'
/// slope from the end nodes' (`probe_slope`, forward), 𝓛̇†K in the lab basis (`Rates::of(node, v, t).adjoint`, at the
/// velocity v); 𝓡_f† each a `fast_noise` on the middle's fold, made on the generator with the path's Doppler diagonal
/// `doppler` (K_s·v per state, `fast_part`). Returns K and the step's account (relative, per unit
/// time): the fold's map error and the white-noise approximation's (ν/κ_F,min)², ν the step's largest beat rate
/// `beat`. Work: one fold, three closed forms, the adjoint derivative's products, counted.
pub(crate) fn fast_noise_on_step(
    node: &Node,
    blocks: &[Vec<usize>],
    t: f64,
    probes: &[Mat; 3],
    probe_slope: &[Mat; 3],
    velocity: Vec3,
    doppler: &[f64],
    beat: f64,
) -> Result<([Herm; 3], (f64, f64), Work), String> {
    let (mid, w0) = fast_part(node, blocks, t, probes, doppler)?;
    let _p = crate::prof::section(crate::prof::Id::KfFirstOrder);
    let (rates, wr) = Rates::of(node, velocity, t);
    let mut work = w0.0 + wr.0;
    let mut source: [Mat; 3] = std::array::from_fn(|_| Mat::default());
    for a in 0..3 {
        let (lk, w) = rates.adjoint(&mid.k[a].0);
        work += w.0;
        source[a] = Mat { rows: lk.rows, cols: lk.cols, data: lk.data.iter().zip(&probe_slope[a].data).map(|(x, y)| *x + *y).collect() };
    }
    // The source's functional once an axis (Ḟ with 𝓛̇†K, composed in the lab basis), K̇ kept on the places and the
    // second closed form taken on them (judgement round 14: no round trip through the lab basis), K⁽¹⁾ to the lab once.
    let mut f: [Vec<C64>; 3] = Default::default();
    for (slot, o) in f.iter_mut().zip(&source) {
        let (v, w) = riccati::functional(&mid.fold, o);
        work += w.0;
        *slot = v;
    }
    let (kdot, w2) = riccati::fast_noise_places(&mid.fold, &mid.dual, &mid.solve, &f);
    let (first, w3) = riccati::fast_noise_places(&mid.fold, &mid.dual, &mid.solve, &kdot);
    let mut k: [Herm; 3] = std::array::from_fn(|_| Herm(Mat::default()));
    for (a, slot) in k.iter_mut().enumerate() {
        let (h, w) = riccati::operator(&mid.fold, &first[a]);
        work += w.0;
        let km = &mid.k[a].0;
        *slot = Herm(Mat { rows: km.rows, cols: km.cols, data: km.data.iter().zip(&h.0.data).map(|(x, y)| *x + *y).collect() });
    }
    let white = if mid.slowest > 0.0 { (beat / mid.slowest).powi(2) } else { f64::INFINITY };
    Ok((k, (mid.map_error, white), Work(work + w2.0 + w3.0 + 10.0)))
}

/// A factor Λ of a second-moment rate C, ΛΛᵀ = C (positive semidefinite): the Cholesky factor with complete
/// pivoting, ended at a pivot within its rounding -- C's entries err by at most γ_N·S (S = `scale`, N = `links` the
/// operations behind an entry), so ‖ΔC‖₂ ≤ 3γ_N S, and after r columns a pivot moves by at most ‖ΔC‖₂(1 + ‖W‖₂²),
/// ‖W‖₂² ≤ (3 − r)(4^r − 1)/3 (Higham, Accuracy and Stability, Lemma 10.13): a largest pivot within that is no
/// direction of C, nor the rest. Work: about 30 + 3 `DIVISION`.
pub(crate) fn factor(rate: &Mat3, scale: f64, links: usize) -> (Mat3, Work) {
    let mut c = *rate;
    let (mut order, mut l) = ([0usize, 1, 2], [[0.0; 3]; 3]);
    for r in 0..3 {
        let largest = (r..3).max_by(|&x, &y| c[order[x]][order[x]].total_cmp(&c[order[y]][order[y]])).expect("an axis");
        order.swap(r, largest);
        let p = order[r];
        let moved = 3.0 * rounding(links) * scale * (1.0 + ((3 - r) * (4_usize.pow(r as u32) - 1)) as f64 / 3.0);
        if c[p][p].is_nan() || moved.is_nan() {
            return ([[f64::NAN; 3]; 3], Work(30.0));
        }
        if !(c[p][p] > moved) {
            break;
        }
        let root = c[p][p].sqrt();
        l[p][r] = root;
        for &i in &order[r + 1..] {
            l[i][r] = c[i][p] / root;
        }
        for &i in &order[r + 1..] {
            for &k in &order[r + 1..] {
                c[i][k] -= l[i][r] * l[k][r];
            }
        }
    }
    (l, Work(30.0 + 3.0 * DIVISION))
}

/// A diffusion's part of a step in the reference's flow: from ΛΔW and ΛΔZ (lab axes) the kick and the displacement
/// over ħ/m at the step's middle that end the step as the force Λ dW/ds spread over it does -- per principal axis,
/// x = (ħ/m)λτ², the increment by √((1 + c₁(x))/2) and the first moment by √(6c₃(x)); both 1 in free flight and
/// valid on a hyperbolic axis (c₁, c₃ entire). The energy the diffusion puts in is then (ħ/m)tr(C)τ/2 in the mean at
/// any ωτ, as a white force's in a harmonic well. Work: 3 Stumpff evaluations + 40.
pub(crate) fn spreading(reference: &Reference, hbar_over_mass: f64, tau: f64, increment: &Vec3, moment: &Vec3) -> (Vec3, Vec3) {
    let (mut push, mut shift) = ([0.0; 3], [0.0; 3]);
    for (e, lambda) in reference.axes.iter().zip(&reference.curvatures) {
        let x = hbar_over_mass * lambda * tau * tau;
        let kick = (0.5 * (1.0 + stumpff(x).1)).sqrt() * dot(e, increment);
        let lever = (6.0 * stumpff3(x)).sqrt() * dot(e, moment);
        for a in 0..3 {
            push[a] += kick * e[a];
            shift[a] += lever * e[a];
        }
    }
    (push, shift)
}

/// Λ·v.
pub(crate) fn through(l: &Mat3, v: &Vec3) -> Vec3 {
    std::array::from_fn(|a| l[a][0] * v[0] + l[a][1] * v[1] + l[a][2] * v[2])
}

#[cfg(test)]
mod tests;

/// LIMIT_S research (LIMIT_N2 §5, from LIMIT_N's `xstudy`): the explicit model's fast part's non-positive part kept
/// pending (`State::pending`) instead of factored with the channels' rate. On with `ZLC_NX_PENDING=1` (not with `ZLC_MSTEP` alone: explicit models run the existing step).
pub(crate) fn pending_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_NX_PENDING").as_deref() == Ok("1")) || PENDING_FORCE.load(std::sync::atomic::Ordering::Relaxed)
}
/// LIMIT_S part 2: the research tests' switch for `pending_on` within one process (off: the environment's alone).
pub(crate) static PENDING_FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LIMIT_S part 2: the research tests' record of each explicit step's Σ τ(ΛΛᵀ)_zz and Σ τ (`NX_SUMS` [4], [5]).
pub(crate) static NX_RECORD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
thread_local! {
    /// LIMIT_S part 2 (the tests of LIMIT_N2 §5.6), where `pending_on`: on the z axis Σ τ·W_zz (the fast part's rate
    /// as the step reads it), Σ drawn_zz, Σ Δpending_zz, the largest step's |drawn + Δpending − τW| over the step's
    /// |τW| (all elements), Σ τ(ΛΛᵀ)_zz (all the step injects, channels too), Σ τ.
    pub(crate) static NX_SUMS: std::cell::Cell<[f64; 6]> = const { std::cell::Cell::new([0.0; 6]) };
}

/// LIMIT_S part 2 (LIMIT_N2 §5.2 item 5): `factor` where its input must be positive semidefinite (the channels' part
/// with the drawn fast part): refused, the least eigenvalue given, where a direction is negative beyond the rounding
/// `factor` itself allows (its largest, after two columns: 3γ_N·S·6), instead of a Λ with ΛΛᵀ ≠ C.
pub(crate) fn factor_strict(rate: &Mat3, scale: f64, links: usize) -> Result<(Mat3, Work), f64> {
    let (values, _) = eigen3(rate);
    let least = values.iter().copied().fold(f64::INFINITY, f64::min);
    let allowed = 3.0 * rounding(links) * scale * 6.0;
    if !(least >= -allowed) {
        return Err(least);
    }
    Ok(factor(rate, scale, links))
}
thread_local! {
    /// The last `diffusion`'s fast part on the second moment's rate, within + withinᵀ (1/µm²/µs), where `pending_on`.
    pub(crate) static LAST_WITHIN: std::cell::Cell<motion_core::Mat3> = const { std::cell::Cell::new([[0.0; 3]; 3]) };
}

/// A symmetric 3 × 3 matrix's eigenvalues and unit eigenvectors (columns), by cyclic Jacobi rotations to round-off.
pub(crate) fn eigen3(m: &motion_core::Mat3) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (m[i][j] + m[j][i])));
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let size = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off == 0.0 || off <= 1e-17 * size {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The positive and the other part of a symmetric covariance (the old engine's `split`): they add up to it; an
/// eigenvalue that is not a number goes to the drawn part.
pub(crate) fn split3(c: &motion_core::Mat3) -> (motion_core::Mat3, motion_core::Mat3) {
    let (values, v) = eigen3(c);
    let (mut drawn, mut pending) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for (k, lambda) in values.iter().enumerate() {
        let part = if !(*lambda <= 0.0) { &mut drawn } else { &mut pending };
        for a in 0..3 {
            for b in 0..3 {
                part[a][b] += lambda * v[a][k] * v[b][k];
            }
        }
    }
    (drawn, pending)
}
