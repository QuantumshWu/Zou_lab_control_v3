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
use motion_model::riccati::{self, Dual, Fold, Rates, Sector};
use motion_atom::GROUND;
use motion_model::{decompose, BlockEig, Class, Node};

/// The step's momentum diffusion on the middle state x (spec §7). Owner: "动量扩散的二次型". Precondition:
/// `channels` the middle's channels (a source each (class, part), `photon::sources`); `fast` the step's K_f with the
/// probes F_tot (n × n, `total_force`) on explicit models, none on all-ground ones. Returns the second moment's rate
/// C = 2D (1/µm²/µs, symmetric positive semidefinite to round-off), the force F_s the jumps do not carry (1/µm/µs), and
/// the size its entries are summed from (for `factor`'s rounding). Work: per source and axis n² `COMPLEX` products,
/// the K_f terms' 6n² `COMPLEX`.
pub(crate) fn diffusion(
    channels: &[ChannelAt],
    classes: &[Class],
    fast: Option<(&[Herm; 3], &[Mat; 3])>,
    x: &[C64],
) -> (Mat3, Vec3, f64, Work) {
    let _p = crate::prof::section("diffusion");
    let n = x.len();
    let norm: f64 = x.iter().map(|c| c.norm_sqr()).sum();
    let mut c2 = [[0.0; 3]; 3];
    let mut drift = [0.0; 3];
    let mut scale = 0.0_f64;
    let mut work = 0.0;
    for (class, part) in sources(channels) {
        let cl = &classes[class];
        {
            let (mut r, mut m, mut c) = (0.0, [0.0; 3], [[0.0; 3]; 3]);
            for ch in channels.iter().filter(|ch| ch.class == class && ch.part == part) {
                let u = ch.value.apply(x).0;
                let du: [Vec<C64>; 3] = std::array::from_fn(|i| ch.gradient[i].apply(x).0);
                r += u.iter().map(|z| z.norm_sqr()).sum::<f64>();
                for i in 0..3 {
                    m[i] += inner(&u, &du[i]).im;
                    for j in 0..3 {
                        c[i][j] += inner(&du[i], &du[j]).re;
                    }
                }
                work += COMPLEX * (4 * n * n + 13 * n) as f64;
            }
            if r == 0.0 {
                continue;
            }
            let (r, m, c) = (r / norm, m.map(|v| v / norm), c.map(|row| row.map(|v| v / norm)));
            let mut k = m.map(|v| v / r);
            let size = dot(&k, &k).sqrt();
            if size > cl.absorbed {
                k = k.map(|v| v * cl.absorbed / size);
            }
            for i in 0..3 {
                drift[i] += m[i] - r * k[i];
                for j in 0..3 {
                    c2[i][j] += c[i][j] - r * k[i] * k[j];
                    scale = scale.max(c[i][i].abs() + r * k[i] * k[i]);
                }
            }
        }
    }
    if let Some((fast, force)) = fast {
        // F_tot,b x, the probes of `total_force`.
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

/// F_tot,b = −Σ_k e^{−iΩ_k t}∂_bĜ_k − (i/2)Σ_c(L_c†∂_bL_c − ∂_bL_c†L_c) on a node at the channels' time (n × n,
/// Hermitian), the force probes of K_f (spec §7 step 5). Work: per channel two n³ products per axis.
pub(crate) fn total_force(node: &Node, phases: &[C64], channels: &[ChannelAt]) -> ([Mat; 3], Work) {
    let _p = crate::prof::section("kf: probes");
    let n = node.dimension();
    let mut work = 0.0;
    let out = std::array::from_fn(|b| {
        let mut f = Mat { rows: n, cols: n, data: vec![C64::ZERO; n * n] };
        for (k, p) in phases.iter().enumerate() {
            for (e, g) in f.data.iter_mut().zip(node.gradient(b, k)) {
                *e = e.mul_add(-*p, *g);
            }
        }
        for c in channels {
            let (a1, w1) = Mat::adjoint_mul(&c.value, &c.gradient[b]);
            let (a2, w2) = Mat::adjoint_mul(&c.gradient[b], &c.value);
            work += w1.0 + w2.0;
            for ((e, x), y) in f.data.iter_mut().zip(&a1.data).zip(&a2.data) {
                *e = e.mul_add(C64::new(0.0, -0.5), *x - *y);
            }
        }
        work += COMPLEX * ((phases.len() + channels.len()) * n * n) as f64;
        f
    });
    (out, Work(work))
}

/// One node's fast part (`fast_part`): K_f, the fold, its sector and dressed basis (for the first order), the map's
/// relative error and κ_F,min, the slowest decay of the fast set (1/µs).
pub(crate) struct FastPart {
    pub k: [Herm; 3],
    pub fold: Fold,
    pub dual: Dual,
    pub sector: Sector,
    pub eig: BlockEig,
    pub map_error: f64,
    pub slowest: f64,
}

/// K_f of one node at time t (spec §7 steps 1–5, 9): the sector of the node's states in its own dressed basis (its
/// rest group's block decomposition, `motion_model::decompose`), the slow set every ground-like pair, the first map with
/// its k/k+1 account (`riccati::fold_slow`: the closed first map, the plain second reading q̂, more only where the last ratio is `MAP_AGAIN` or more; `riccati::dual` likewise) and the closed form `riccati::fast_noise` on the
/// probes. Saturated to unseparated (step 9): the coherences between driven states (ground-like dressed states of a
/// block that holds an excited state) and spectators (those of an all-ground block) are moved into the fast set and the
/// fold made once more. Err: unseparated again, or the node's sector not made -- the trajectory fails ("快部分的光子
/// 不成", `18_solve.md` §5). Work: the parts', counted.
pub(crate) fn fast_part(node: &Node, blocks: &[Vec<usize>], t: f64, probes: &[Mat; 3]) -> Result<(FastPart, Work), String> {
    let n = node.dimension();
    let g0 = Mat { rows: n, cols: n, data: node.generator(0).to_vec() };
    let _p = crate::prof::section("kf: decompose");
    let (eig, w0) = decompose(&g0, blocks).map_err(|e| format!("the fast part's decomposition failed ({e:?})"))?;
    drop(_p);
    let _p = crate::prof::section("kf: sector");
    let (sector, w1) = Sector::of(node, &eig, t)?;
    drop(_p);
    let _p = crate::prof::section("kf: fold_slow");
    let mut work = w0.0 + w1.0;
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
    let _p = crate::prof::section("kf: fast_noise");
    let (k, w3) = riccati::fast_noise(&fold, &dual, probes).map_err(|e| format!("the fast part is unseparated ({:?})", e.what))?;
    drop(_p);
    let in_p: std::collections::HashSet<usize> = fold.p.iter().copied().collect();
    let slowest = (0..sector.dimension).filter(|k| !in_p.contains(k)).map(|k| -sector.mu[k].re).fold(f64::INFINITY, f64::min);
    // The map's k/k+1 account, the decision's |D_k|/(1 − max(c, MAP_AGAIN)) (as `Dual::err`), and the dual's own.
    // Interim: read off the fold until riccati hands it on `Fold` (then this goes, read there).
    let size: f64 = fold.x.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let change: f64 = fold.dx.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let relative = if size > 0.0 { change / size } else { 0.0 };
    let ratio = fold.c.max(riccati::MAP_AGAIN);
    let grown = if ratio < 1.0 { relative / (1.0 - ratio) } else { f64::INFINITY };
    let map_error = grown.max(dual.err);
    work += 6.0 * (fold.x.data.len() + fold.dx.data.len()) as f64;
    work += w2.0 + w3.0 + 2.0 * sector.dimension as f64;
    Ok((FastPart { k, fold, dual, sector, eig, map_error, slowest }, Work(work)))
}

/// The explicit model's K_f on the step's middle with its first order along the path (spec §7 steps 1–7; R3 §4.2
/// item 8): one fold on the middle node, and K_f⁽¹⁾ = +𝓡_f†[K̇_f] with K̇_f = 𝓡_f†[Ḟ + 𝓛̇†K_f]. K is the future force
/// carried back, K(t) = ∫₀^∞ U†(t, t + s)[F(t + s)] ds (`riccati::fast_noise`: the fast part of ∫₀^∞⟨F(t)⟩dt, the
/// regression of ⟨F(t + s)F(t)⟩ forward from ρ(t)); with F(t + s) ≈ F + sḞ and 𝓛(t + s′) ≈ 𝓛 + s′𝓛̇ inside the
/// propagator, ∫₀^∞ s e^{𝓛†s}ds = 𝓡†² gives K + 𝓡†²Ḟ + 𝓡†²𝓛̇†𝓡†F = K + 𝓡†𝓡†(Ḟ + 𝓛̇†K): the old engine's
/// K + 𝓡_Q†𝓡_Q†(dF/ds + (d𝓛/ds)†K) with s the forward time along the path, and R3's 𝓡_f†[dK_f/dt]. Ḟ the probes'
/// slope from the end nodes' (`probe_slope`, forward), 𝓛̇†K in the lab basis (`Rates::of(node, v, t).adjoint`, at the
/// velocity v); 𝓡_f† each a `fast_noise` on the middle's fold. Returns K and the step's account (relative, per unit
/// time): the fold's map error and the white-noise approximation's (ν/κ_F,min)², ν the step's largest beat rate
/// `beat`. Work: one fold, three closed forms, the adjoint derivative's products, counted.
pub(crate) fn fast_noise_on_step(
    node: &Node,
    blocks: &[Vec<usize>],
    t: f64,
    probes: &[Mat; 3],
    probe_slope: &[Mat; 3],
    velocity: Vec3,
    beat: f64,
) -> Result<([Herm; 3], (f64, f64), Work), String> {
    let (mid, w0) = fast_part(node, blocks, t, probes)?;
    let _p = crate::prof::section("kf: first order");
    let (rates, wr) = Rates::of(node, velocity, t);
    let mut work = w0.0 + wr.0;
    let mut source: [Mat; 3] = std::array::from_fn(|_| Mat::default());
    for a in 0..3 {
        let (lk, w) = rates.adjoint(&mid.k[a].0);
        work += w.0;
        source[a] = Mat { rows: lk.rows, cols: lk.cols, data: lk.data.iter().zip(&probe_slope[a].data).map(|(x, y)| *x + *y).collect() };
    }
    let unseparated = |e: motion_model::riccati::Unseparated| format!("the fast part's first order is unseparated ({:?})", e.what);
    let (kdot, w2) = riccati::fast_noise(&mid.fold, &mid.dual, &source).map_err(unseparated)?;
    let kdot: [Mat; 3] = std::array::from_fn(|a| kdot[a].0.clone());
    let (first, w3) = riccati::fast_noise(&mid.fold, &mid.dual, &kdot).map_err(unseparated)?;
    let k = std::array::from_fn(|a| {
        let km = &mid.k[a].0;
        Herm(Mat { rows: km.rows, cols: km.cols, data: km.data.iter().zip(&first[a].0.data).map(|(x, y)| *x + *y).collect() })
    });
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
