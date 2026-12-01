//! LIMIT-K: the reference's node on its slow set, the product's definitions (`riccati::fold_slow`, `riccati::dual`,
//! `riccati::fast_noise`, LIMIT_Y2's K_f reuse) computed by dense products on the one block that holds the ground
//! states. Every complex multiply-add counted (`Tally::cmac`), every part timed.
//!
//! Notation: the block's m dressed states (V columns, W = V⁻¹ rows), its g ground states (bare), r = g², d = m² places
//! (a, b) at a·m + b, the slow set P (s places), the rest Q (q places), ν_a = −i·λ_a, μ_(ab) = ν_a + ν̄_b.
//! - Refill C (r × d): C_(ij),(ab) = Σ_c A_c[i,a]·conj(A_c[j,b]), A_c = L_c·V (g × m), channel by channel on its rows.
//! - Landing B (d × r): B_(ab),(ij) = W_g[a,i]·conj(W_g[b,j]), W_g = W's ground columns: a ground block G lands as
//!   W_g·G·W_g† (m × m), done for k columns by two products (`land`).
//! - X₁ = −(B_F·C_S) ⊘ (μ_f − μ_s); one map: W₁ = C_S + C_F·X₁, Z = B·W₁, Λ₁ = diag(μ_S) + Z_S, X₂ = (X₁·Z_S − Z_F) ⊘
//!   (μ_f − μ_s) (ΔX = X₂ − X₁, the sufficiency's).
//! - Dual Y₁ = (B_S·C_F) ⊘ (μ_f − μ_s)ᵀ, V₁ = C_F + C_S·Y₁, Λ_F = diag(μ_F) + B_F·V₁ by Woodbury (K = I + V₁·D⁻¹·B_F);
//!   K_f from the three force probes (`riccati::fast_noise_places`'s steps, q > s branch).

use crate::paths::lab::{self, Lab};
use motion_atom::GROUND;
use motion_core::{Lu, Mat, C64};
use motion_model::riccati::Rates;
use motion_model::{decompose, refine_ground, Node};
use super::ws::{self, WMat};
use std::time::Instant;

/// The parts, in `Tally`'s order.
pub(crate) const PARTS: [&str; 22] = ["eig", "lab", "kraus", "C", "X1", "map", "dualY", "K", "Kf", "rest", "rates", "Ldot", "solve", "decomp", "refine", "sector", "Lddot", "solve2", "L2raw", "L2a2", "L2fill", "L2prod"];
const NP: usize = 22;

/// Counted complex multiply-adds and seconds per part, over the nodes made.
#[derive(Default, Clone, Debug)]
pub(crate) struct Tally {
    pub cmac: [f64; NP],
    pub secs: [f64; NP],
    pub nodes: usize,
    /// LIMIT-K round 5: allocations by part (the test binary's allocator counts them on the thread, `NALLOC`).
    pub allocs: [f64; NP],
    pub last: u64,
    /// LIMIT-M6 (measurement only): summed over the nodes -- n, m, s, q, r, the channels, the fold map's steps, the
    /// two 𝒮 solves' steps (`DIMS`).
    pub dims: [f64; 8],
}

/// LIMIT-M6: the names of `Tally::dims`.
pub(crate) const DIMS: [&str; 8] = ["n", "m", "s", "q", "r", "nc", "maps", "solves"];

thread_local! {
    /// LIMIT-K round 5: this thread's allocations so far (counted by the selk test binary's allocator).
    pub(crate) static NALLOC: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Tally {
    fn add(&mut self, part: usize, cmac: f64, since: &mut Instant) {
        self.cmac[part] += cmac;
        let now = Instant::now();
        self.secs[part] += (now - *since).as_secs_f64();
        *since = now;
        let na = NALLOC.with(|c| c.get());
        self.allocs[part] += na.wrapping_sub(self.last) as f64;
        self.last = na;
    }
    pub(crate) fn total(&self) -> f64 {
        self.cmac.iter().sum()
    }
    pub(crate) fn merge(&mut self, o: &Tally) {
        for i in 0..NP {
            self.cmac[i] += o.cmac[i];
            self.secs[i] += o.secs[i];
            self.allocs[i] += o.allocs[i];
        }
        for i in 0..8 {
            self.dims[i] += o.dims[i];
        }
        self.nodes += o.nodes;
    }
    pub(crate) fn line(&self) -> String {
        let n = self.nodes.max(1) as f64;
        let mut s = String::new();
        let (mut tc, mut ts) = (0.0, 0.0);
        for i in 0..NP {
            s += &format!(" {}={:.3e}cmac/{:.1}us", PARTS[i], self.cmac[i] / n, self.secs[i] / n * 1e6);
            tc += self.cmac[i];
            ts += self.secs[i];
        }
        let al: String = (0..NP).map(|i| format!(" {}={:.0}", PARTS[i], self.allocs[i] / n)).collect();
        let dm: String = (0..8).map(|i| format!(" {}={:.2}", DIMS[i], self.dims[i] / n)).collect();
        format!("per node:{s} | total {:.3e} cmac {:.1} us ({:.3} ns/cmac) | allocs/node{al} total {:.0} | mean{dm} nodes {}", tc / n, ts / n * 1e6, ts / tc.max(1.0) * 1e9, self.allocs.iter().sum::<f64>() / n, self.nodes)
    }
}

/// What to make.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Opts {
    /// The slow set's size (the product's cut).
    pub k: usize,
    /// K_f (the dual, the fast block, the three probes).
    pub kf: bool,
    /// ΔX = X₂ − X₁ (the sufficiency's): X₁·Z_S and Z_F.
    pub judge: bool,
    /// The dual's second iterate Y₂ (the product computes it for its stop): for the check only.
    pub dual_map: bool,
}

/// LIMIT-M7 (measurement only, ZLC_M7T): sub-part timers inside the kernel's parts, per thread (seconds and calls).
pub(crate) const M7T_N: usize = 32;
thread_local! {
    pub(crate) static M7T: std::cell::RefCell<([f64; M7T_N], [u64; M7T_N])> = const { std::cell::RefCell::new(([0.0; M7T_N], [0; M7T_N])) };
}
pub(crate) fn m7t_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7T").is_ok())
}
/// LIMIT-M7 (ZLC_M7AND): the fold's map and the solves of 𝒮 by `iterate::fixed_point_m7` (Anderson's normal equations
/// kept up to date; the same iteration to round-off).
fn m7and() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7AND").is_ok())
}

/// Adds the time since `at` to sub-part `slot` and restarts `at` (nothing without ZLC_M7T).
#[inline]
pub(crate) fn m7t(slot: usize, at: &mut Instant) {
    if m7t_on() {
        let now = Instant::now();
        let d = now.duration_since(*at).as_secs_f64();
        *at = now;
        M7T.with(|c| {
            let mut c = c.borrow_mut();
            c.0[slot] += d;
            c.1[slot] += 1;
        });
    }
}

/// The node.
pub(crate) struct KNode {
    pub t: f64,
    pub n: usize,
    pub m: usize,
    /// The block's local states' node indices; per node index its local one (usize::MAX off the block).
    pub states: Vec<usize>,
    pub local: Vec<usize>,
    pub v: Mat,
    pub w: Mat,
    pub nu: Vec<C64>,
    pub p: Vec<usize>,
    pub q: Vec<usize>,
    pub mu_s: Vec<C64>,
    pub mu_f: Vec<C64>,
    /// X₁ (q × s), ΔX (q × s, empty without the judge), Λ₁ (s × s).
    pub x: Mat,
    pub dx: Mat,
    pub lambda: Mat,
    /// The dual's Y₁ (s × q) and Y₂ − Y₁ where made (checks).
    pub y: Mat,
    pub dy: Mat,
    /// K_f per axis (n × n lab, the Hermitian part), where made.
    pub kf: Option<[Mat; 3]>,
    pub lab: Lab,
    /// C_S (r × s), W_g (m × g) and, with ZLC_KKEEP, C_F (r × q): the matrix-free checks' inputs.
    pub c_s: Mat,
    pub wg: Mat,
    pub c_f: Mat,
    /// The sector's places in the product's order (full indices a*m + b).
    pub places: Vec<usize>,
    /// The motion's first adiabatic order (LIMIT_K §8.1), where made: Ẋ, X¹ (q × s), Λ_lag = Λ₁ + R_X¹ and
    /// Λ̃₁ = L̂̇_P + R_Ẋ (s × s), the two solves' steps.
    pub xdot: Mat,
    pub x1: Mat,
    pub lambda_lag: Mat,
    pub ltilde1: Mat,
    /// LIMIT-M2 (ZLC_M2ORD2): the cell's second order (the product's `site::slow`): Ẍ (q × s) and
    /// Λ̃₂ = L̂̈_P + 2(L̂̇·[0; Ẋ])_P + R_Ẍ (s × s); empty where not made.
    pub xddot: Mat,
    pub ltilde2: Mat,
    /// LIMIT-M2 (item 2): the dual's error by the product's rule where its second iterate was made (`Opts::dual_map`)
    /// and the product's dual stops there; None otherwise.
    pub dual_err: Option<f64>,
    pub steps: [usize; 2],
    /// The ground pairs (rows of C) and K = I + V₁·D⁻¹·B_F (r × r, where K_f is made): the landing's.
    pub rr: Vec<(usize, usize)>,
    pub kmat: Mat,
    /// LIMIT-K round 6 (item 1): (B·C_F)_S (s × q) where K_f is made (the dual's), kept for the sufficiency's rate part.
    pub bscf: Mat,
    /// LIMIT-M7 (ZLC_M7COMPACT): a kept node's sufficiency as two m × s covector blocks (`scanp::compact`), ΔX̃ and
    /// (B·C_F)_S let go: E_i, the diagonal of V·[0; ΔX̃x]·V†, and E_r, that of V's lift of (B·C_F)_S·ΔX̃x.
    pub suff: Option<(Mat, Mat)>,
}

/// The per-thread buffers (shaped on their own capacity: no allocation once they hold the largest node).
#[derive(Default)]
pub(crate) struct Scratch {
    cfull: Mat,
    gcat: Mat,
    tcat: Mat,
    tstack: Mat,
    yall: Mat,
    w1: Mat,
    xz: Mat,
    bs: Mat,
    bscf: Mat,
    mstack: Mat,
    ustack: Mat,
    yx: Mat,
    // The solves of 𝒮 (their own: `land` takes gcat, tcat, tstack beside them).
    sy: Mat,
    su: Mat,
    sl: Mat,
    sns: Mat,
    snf: Mat,
    sxn: Mat,
    syz: Mat,
    // LIMIT-M3 (item 2, ZLC_M3L2): G̈'s places and values on a touched block, L̈_c on a channel's pattern.
    gpl: Vec<usize>,
    gval: Vec<C64>,
    ldd: Vec<C64>,
}

fn shape(m: &mut Mat, rows: usize, cols: usize) {
    m.rows = rows;
    m.cols = cols;
    m.data.clear();
    m.data.resize(rows * cols, C64::ZERO);
}

/// The landing of k ground blocks: `cols` (r × k, column j the ground block row-major i·g + j) into `out` (k × d,
/// row j the landed m × m matrix W_g·G_j·W_g† in place order). Returns the counted multiply-adds.
fn land(wg: &Mat, wgh: &Mat, cols: &Mat, rr: &[(usize, usize)], g: usize, m: usize, sc_gcat: &mut Mat, sc_tcat: &mut Mat, sc_tstack: &mut Mat, out: &mut Mat) -> f64 {
    let k = cols.cols;
    let mut t7 = Instant::now();
    // Gcat (g × g·k): Gcat[i, j·g + l] = cols[(i·g + l), j].
    shape(sc_gcat, g, g * k);
    for (rho, &(i, l)) in rr.iter().enumerate() {
        let src = &cols.data[rho * k..(rho + 1) * k];
        for (j, z) in src.iter().enumerate() {
            sc_gcat.data[i * g * k + j * g + l] = *z;
        }
    }
    m7t(8, &mut t7);
    Mat::mul_into(wg, sc_gcat, sc_tcat);
    m7t(9, &mut t7);
    // Tstack (k·m × g): row j·m + a = Tcat[a, j·g .. j·g + g].
    shape(sc_tstack, k * m, g);
    for a in 0..m {
        for j in 0..k {
            let src = &sc_tcat.data[a * g * k + j * g..a * g * k + j * g + g];
            sc_tstack.data[(j * m + a) * g..(j * m + a) * g + g].copy_from_slice(src);
        }
    }
    m7t(10, &mut t7);
    Mat::mul_into(sc_tstack, wgh, out);
    m7t(11, &mut t7);
    out.rows = k;
    out.cols = m * m;
    (m * g * g * k + k * m * g * m) as f64
}

/// LIMIT-M7 (research, ZLC_M7LT): `land`'s output place-major -- the landed value of place (a, b) in column j at
/// (b·m + a)·k + j (`lx`), so a place's k columns are one contiguous run and the P and Q rows the kernel reads are
/// row copies, not reads d apart. The same products: Tcat' = W_g·G' (G' the columns as g × g·k, row i the ground rows
/// (i, l)'s columns in l order -- the columns' own memory where the ground pairs are all g² in order), T'' (g × m·k)
/// its runs moved, R = conj(W_g)·T'' (m × m·k): every element the same terms in the same order as `land`'s (the left
/// and right operands of a product swap, which leaves each FMA's product and the two sums' addition as they were),
/// so the same bits. Returns the counted multiply-adds (`land`'s).
#[allow(clippy::too_many_arguments)]
fn land_t(wg: &Mat, wgc: &Mat, cols: &Mat, rr: &[(usize, usize)], g: usize, m: usize, sc_gcat: &mut Mat, sc_tcat: &mut Mat, sc_tstack: &mut Mat, out: &mut Mat) -> f64 {
    let k = cols.cols;
    let mut t7 = Instant::now();
    let full = rr.len() == g * g && rr.iter().enumerate().all(|(rho, &(i, l))| rho == i * g + l);
    if full {
        sc_gcat.rows = g;
        sc_gcat.cols = g * k;
        sc_gcat.data.clear();
        sc_gcat.data.extend_from_slice(&cols.data[..g * g * k]);
    } else {
        shape(sc_gcat, g, g * k);
        for (rho, &(i, l)) in rr.iter().enumerate() {
            sc_gcat.data[i * g * k + l * k..i * g * k + l * k + k].copy_from_slice(&cols.data[rho * k..(rho + 1) * k]);
        }
    }
    m7t(8, &mut t7);
    Mat::mul_into(wg, sc_gcat, sc_tcat);
    m7t(9, &mut t7);
    // T'' (g × m·k): T''[l, a·k + j] = Tcat'[a, l·k + j].
    shape(sc_tstack, g, m * k);
    for a in 0..m {
        for l in 0..g {
            sc_tstack.data[l * m * k + a * k..l * m * k + a * k + k].copy_from_slice(&sc_tcat.data[a * g * k + l * k..a * g * k + l * k + k]);
        }
    }
    m7t(10, &mut t7);
    Mat::mul_into(wgc, sc_tstack, out);
    m7t(11, &mut t7);
    (m * g * g * k + k * m * g * m) as f64
}

/// LIMIT-M7 (ZLC_M7LT): where `land`'s (lt false) or `land_t`'s (lt true) output holds place pl's column j (k columns).
#[inline]
fn lx(lt: bool, pl: usize, j: usize, m: usize, k: usize) -> usize {
    if lt {
        (pl % m) * m * k + (pl / m) * k + j
    } else {
        j * m * m + pl
    }
}

/// The start and the column step of place pl's k columns in `land`'s or `land_t`'s output.
#[inline]
fn lrun(lt: bool, pl: usize, m: usize, k: usize) -> (usize, usize) {
    if lt {
        (lx(true, pl, 0, m, k), 1)
    } else {
        (pl, m * m)
    }
}

/// `land` or `land_t` by the switch.
#[allow(clippy::too_many_arguments)]
fn land_by(lt: bool, wg: &Mat, wgh: &Mat, wgc: &Mat, cols: &Mat, rr: &[(usize, usize)], g: usize, m: usize, sc_gcat: &mut Mat, sc_tcat: &mut Mat, sc_tstack: &mut Mat, out: &mut Mat) -> f64 {
    if lt {
        land_t(wg, wgc, cols, rr, g, m, sc_gcat, sc_tcat, sc_tstack, out)
    } else {
        land(wg, wgh, cols, rr, g, m, sc_gcat, sc_tcat, sc_tstack, out)
    }
}

/// LIMIT-M7 (ZLC_M7KROWS): `rows_t` in chunks of rows.
fn m7krows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7KROWS").is_ok())
}

/// LIMIT-M8 (item 4, ZLC_M8SIG): the sector's pattern check in one pass a part.
fn m8sig() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8SIG").is_ok())
}

/// LIMIT-M8 (ZLC_M8TILE): the kernel's strided element-wise loops in tiles.
fn m8tile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M8TILE").is_ok())
}

/// LIMIT-M7 (ZLC_M7LT).
pub(crate) fn m7lt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7LT").is_ok())
}

/// LIMIT-K item 4 (ZLC_KCBLK): C (or Ċ, `sym`) on the member block pairs alone. a1 (g·m × N) the left channels'
/// rows A_c[i, a] at (i·m + a, c), a2t (N × g·m) the right ones conjugated and transposed. Per member ground-block pair
/// (G, G') and member place-block pair (X, Y): M = a1[G×X rows]·a2t[:, G'×Y], C_(ij),(ab) = M[(i,a),(j,b)] (+ the
/// conjugate of the swapped product's [(j,b),(i,a)] where `sym`), written into C_S (r × s) and C_F (r × q) by the
/// row and place maps. Returns the counted multiply-adds.
#[allow(clippy::too_many_arguments)]
fn blocked(a1: &Mat, a2t: &Mat, sym: bool, gb: &[(usize, Vec<usize>)], xb: &[(usize, usize, usize)], member: &[bool], nbl: usize, m: usize, g: usize, row_of: &[usize], slot: &[(bool, usize)], out_s: &mut Mat, out_f: &mut Mat) -> f64 {
    let nc = a1.cols;
    let gm = a2t.cols;
    let mut cm = 0.0;
    let gather = |src: &Mat, rows: &[usize]| -> Mat {
        let mut l = Mat::zeros(rows.len(), nc);
        for (k, &r) in rows.iter().enumerate() {
            l.data[k * nc..(k + 1) * nc].copy_from_slice(&src.data[r * nc..(r + 1) * nc]);
        }
        l
    };
    let gather_t = |cols: &[usize]| -> Mat {
        let mut t = Mat::zeros(nc, cols.len());
        for c in 0..nc {
            for (k, &col) in cols.iter().enumerate() {
                t.data[c * cols.len() + k] = a2t.data[c * gm + col];
            }
        }
        t
    };
    let idx = |gl: &[usize], base: usize, len: usize| -> Vec<usize> { gl.iter().flat_map(|&i| (base..base + len).map(move |a| i * m + a)).collect() };
    for (bg1, g1) in gb {
        for (bg2, g2) in gb {
            if !member[bg1 * nbl + bg2] {
                continue;
            }
            for &(bx, ox, lx) in xb {
                for &(by, oy, ly) in xb {
                    if !member[bx * nbl + by] {
                        continue;
                    }
                    let r1 = idx(g1, ox, lx);
                    let r2 = idx(g2, oy, ly);
                    let (mm, _) = Mat::mul(&gather(a1, &r1), &gather_t(&r2));
                    cm += (r1.len() * r2.len() * nc) as f64;
                    let m2 = if sym {
                        cm += (r1.len() * r2.len() * nc) as f64;
                        Some(Mat::mul(&gather(a1, &r2), &gather_t(&r1)).0)
                    } else {
                        None
                    };
                    let (n1, n2) = (r1.len(), r2.len());
                    for (ii, &i) in g1.iter().enumerate() {
                        for (jj, &j) in g2.iter().enumerate() {
                            let row = row_of[i * g + j];
                            if row == usize::MAX {
                                continue;
                            }
                            for a in 0..lx {
                                for b in 0..ly {
                                    let (inp, k) = slot[(ox + a) * m + oy + b];
                                    if k == usize::MAX {
                                        continue;
                                    }
                                    let (u, v) = (ii * lx + a, jj * ly + b);
                                    let mut z = mm.data[u * n2 + v];
                                    if let Some(m2) = &m2 {
                                        z += m2.data[v * n1 + u].conj();
                                    }
                                    if inp {
                                        out_s.data[row * out_s.cols + k] = z;
                                    } else {
                                        out_f.data[row * out_f.cols + k] = z;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    cm
}

/// One node of the model (module text). Err where the block decomposition fails or the slow set is not one block's.
pub(crate) fn build(node: &Node, blocks: &[Vec<usize>], ground: &[usize], o: &Opts, sc: &mut Scratch, tally: &mut Tally) -> Result<KNode, String> {
    build_with(node, None, blocks, ground, o, sc, tally)
}

/// `build` with the motion's first order X¹ where `velocity` is given (the path's v at the node, µm/µs).
pub(crate) fn build_with(node: &Node, velocity: Option<[f64; 3]>, blocks: &[Vec<usize>], ground: &[usize], o: &Opts, sc: &mut Scratch, tally: &mut Tally) -> Result<KNode, String> {
    build_with2(node, velocity, None, blocks, ground, o, sc, tally)
}

/// LIMIT-M2 (ZLC_M2ORD2): the node's Rates and its neighbours' on the path (none past a path's end), made by the scan
/// once a node and shared with the neighbours; the cell's second order (Ẍ, Λ̃₂) is made from them.
pub(crate) struct Ord2<'a> {
    pub at: &'a Rates,
    pub lo: Option<&'a Rates>,
    pub hi: Option<&'a Rates>,
}

/// Â_x·m_xy + m_xy·Â_y† on the member block pairs, on all s columns of `cols` (s × d) at once, `scale` times, added
/// into `out` (s × d). Returns the counted multiply-adds.
#[allow(clippy::too_many_arguments)]
fn block_apply(ahat: &[WMat], cols: &Mat, scale: f64, out: &mut Mat, ublocks: &[usize], member: &[bool], base: &[usize], blocks: &[Vec<usize>], nbl: usize, s: usize, d: usize, m: usize) -> f64 {
    let lt = m7lt();
    let mut cm = 0.0;
    for &xb in ublocks {
        for &yb in ublocks {
            if !member[xb * nbl + yb] {
                continue;
            }
            let (ox, oy, bx, by) = (base[xb], base[yb], blocks[xb].len(), blocks[yb].len());
            let mut t7 = Instant::now();
            let mut wide = ws::zeros(bx, by * s);
            let mut tall = ws::zeros(bx * s, by);
            for a in 0..bx {
                for b in 0..by {
                    for j in 0..s {
                        let z = cols.data[j * d + (ox + a) * m + oy + b];
                        wide.data[a * by * s + j * by + b] = z;
                        tall.data[(j * bx + a) * by + b] = z;
                    }
                }
            }
            m7t(20, &mut t7);
            let left = ws::mul(&ahat[xb], &wide);
            let right = ws::mul(&tall, &ws::adjoint(&ahat[yb]));
            cm += ((bx * bx * by + bx * by * by) * s) as f64;
            m7t(21, &mut t7);
            for a in 0..bx {
                for b in 0..by {
                    for j in 0..s {
                        let z = left.data[a * by * s + j * by + b] + right.data[(j * bx + a) * by + b];
                        out.data[lx(lt, (ox + a) * m + oy + b, j, m, s)] += if scale == 1.0 { z } else { z.scale(scale) };
                    }
                }
            }
            m7t(22, &mut t7);
        }
    }
    cm
}

/// `build_with`, the cell's second order made too where `ord2` is given (LIMIT-M2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_with2(node: &Node, velocity: Option<[f64; 3]>, ord2: Option<&Ord2<'_>>, blocks: &[Vec<usize>], ground: &[usize], o: &Opts, sc: &mut Scratch, tally: &mut Tally) -> Result<KNode, String> {
    let t = node.t;
    let n = node.dimension();
    let mut at = Instant::now();
    tally.last = NALLOC.with(|c| c.get());
    // The rest generator, decomposed and refined on the ground-like subspace (the product's `Site::make` F3).
    let mut g0 = ws::zeros(n, n);
    for (slot, b) in node.beats().iter().enumerate() {
        let ph = C64::cis(-b.value * t);
        for (e, x) in g0.data.iter_mut().zip(node.generator(slot)) {
            *e = e.mul_add(*x, ph);
        }
    }
    tally.add(0, 0.0, &mut at);
    let (mut eig, _) = decompose(&g0, blocks).map_err(|e| format!("decompose {e:?}"))?;
    tally.add(13, 0.0, &mut at);
    if !NO_REFINE.with(|c| c.get()) {
        refine_ground(&mut eig, &g0, ground).map_err(|e| format!("refine {e:?}"))?;
    }
    tally.add(14, 0.0, &mut at);
    let g = GROUND.min(n);
    tally.add(0, 0.0, &mut at);
    // The node's operators at t (the product's `lab::at`: jumps, decay, F_tot, D_loc).
    // LIMIT-M7 (ZLC_M7LAB): made after the sector, Γ, F_tot and D_loc on its block alone (`lab::at_on`).
    let m7lab = lab::m7lab();
    let mut lab_slot = if m7lab { None } else { Some(lab::at(node, t).0) };
    tally.add(1, 0.0, &mut at);
    // The sector (`riccati::sector::spectrum_of`): the ground blocks' diagonal pairs closed under the jumps; the
    // blocks it touches (U), their dressed states one after the other, V and W block-diagonal on them.
    let nbl = eig.eig.blocks.len();
    // LIMIT-K round 5 (item 2): the sector's structure (the closure of the ground blocks' pairs under the jumps, the
    // touched blocks, the places and the ground pairs) depends on the blocks and on which channel elements are not
    // zero, not on their values: kept per thread and made again only where that pattern changes (checked every node
    // on a reused bit set, no allocation). ZLC_KNOCACHE: made every node (the round-4 way).
    // LIMIT-K round 8 (item 2): the cached structure shared (Rc), not cloned -- ten vectors a node.
    let st = sector_structure(node, &eig.eig.blocks, n, g)?;
    let (block_of, member, ublocks, states, base, m, local, places, rank, rr) = (&st.0[..], &st.1[..], &st.2[..], &st.3[..], &st.4[..], st.5, &st.6[..], &st.7[..], &st.8[..], &st.9[..]);
    let d = m * m;
    if m7lab {
        let t_lab = Instant::now();
        lab_slot = Some(lab::at_on(node, t, Some(states)).0);
        let dur = t_lab.elapsed();
        tally.secs[1] += dur.as_secs_f64();
        at += dur;
    }
    let lab = lab_slot.expect("the node's operators");
    let mut v = Mat::zeros(m, m);
    let mut w = Mat::zeros(m, m);
    let mut nu = vec![C64::ZERO; m];
    let mut like = vec![false; m];
    for &x in ublocks {
        let e = &eig.eig.eigs[x];
        let bl = &eig.eig.blocks[x];
        let (o0, bx) = (base[x], bl.len());
        for a in 0..bx {
            for c in 0..bx {
                v[(o0 + a, o0 + c)] = e.right[(a, c)];
                w[(o0 + a, o0 + c)] = e.left[(a, c)];
            }
            // nu = -i lambda (refined: the values against c_g already).
            nu[o0 + a] = C64::new(e.values[a].im, -e.values[a].re);
        }
        // Ground-like dressed states of the block: its n_g of largest ground weight (`blocks::ground_like_of`).
        let gloc: Vec<usize> = (0..bx).filter(|&l| bl[l] < g).collect();
        let weight: Vec<f64> = (0..bx)
            .map(|a| {
                let all: f64 = (0..bx).map(|i| e.right[(i, a)].norm_sqr()).sum();
                let on: f64 = gloc.iter().map(|&i| e.right[(i, a)].norm_sqr()).sum();
                if all > 0.0 { on / all } else { 0.0 }
            })
            .collect();
        let mut order: Vec<usize> = (0..bx).collect();
        order.sort_by(|&p, &q| weight[q].total_cmp(&weight[p]).then(p.cmp(&q)));
        for &a in &order[..gloc.len()] {
            like[o0 + a] = true;
        }
    }
    let gl: Vec<usize> = (0..g).map(|i| local[i]).collect();
    let mu: Vec<C64> = (0..d).map(|pl| nu[pl / m] + nu[pl % m].conj()).collect();
    // P: the k ground-like places of least |mu| (`site::slow_set`), in place order.
    let mut gp: Vec<usize> = places.iter().copied().filter(|&pl| like[pl / m] && like[pl % m]).collect();
    let abs: Vec<f64> = mu.iter().map(|z| z.abs()).collect();
    gp.sort_by(|&a, &b| abs[a].total_cmp(&abs[b]).then(rank[a].cmp(&rank[b])));
    let mut p: Vec<usize> = gp[..o.k.min(gp.len())].to_vec();
    p.sort_by_key(|&pl| rank[pl]);
    let mut in_p = vec![false; d];
    for &pl in &p {
        in_p[pl] = true;
    }
    let q: Vec<usize> = places.iter().copied().filter(|&pl| !in_p[pl]).collect();
    let (s, qn, r) = (p.len(), q.len(), rr.len());
    let mu_s: Vec<C64> = p.iter().map(|&pl| mu[pl]).collect();
    let mu_f: Vec<C64> = q.iter().map(|&pl| mu[pl]).collect();
    // den[f*s + j] = 1/(mu_f - mu_s).
    let mut den = ws::take_buf(qn * s);
    den.resize(qn * s, C64::ZERO);
    for fi in 0..qn {
        for j in 0..s {
            den[fi * s + j] = C64::ONE / (mu_f[fi] - mu_s[j]);
        }
    }
    tally.add(15, 0.0, &mut at);
    // A_c = L_c·V on the channel's ground rows.
    let mut kraus: Vec<(Vec<usize>, Vec<C64>)> = Vec::with_capacity(lab.jumps.len());
    let mut cm = 0.0;
    for j in &lab.jumps {
        let mut rows: Vec<usize> = Vec::new();
        for &(i, _) in &j.at {
            if i < g && !rows.contains(&i) {
                rows.push(i);
            }
        }
        rows.sort_unstable();
        let mut a = vec![C64::ZERO; rows.len() * m];
        for (e, &(i, c)) in j.at.iter().enumerate() {
            let lc = local[c];
            if i >= g || lc == usize::MAX {
                continue;
            }
            let ri = rows.binary_search(&i).unwrap();
            let x = j.value[e];
            let dst = &mut a[ri * m..(ri + 1) * m];
            for (z, vv) in dst.iter_mut().zip(&v.data[lc * m..(lc + 1) * m]) {
                *z = z.mul_add(x, *vv);
            }
        }
        cm += (j.at.len() * m) as f64;
        kraus.push((rows, a));
    }
    tally.add(2, cm, &mut at);
    // ZLC_KCBLK: the block maps (ground blocks with their eig block, place blocks (block, base, len), rows and places).
    let kcblk = envf(&KCBLK, "ZLC_KCBLK");
    // LIMIT-M2 (ZLC_M2BLK): the block maps made for C̈ too.
    static M2BLK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let m2blk = ord2.is_some() && envf(&M2BLK, "ZLC_M2BLK");
    // LIMIT-M3 (item 2, ZLC_M3L2): the second order's raw parts where they are read (`second_gdd_at`, `second_ldd_same`).
    static M3L2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let m3l2 = || envf(&M3L2, "ZLC_M3L2");
    let (mut gb, mut xb, mut row_of, mut slot): (Vec<(usize, Vec<usize>)>, Vec<(usize, usize, usize)>, Vec<usize>, Vec<(bool, usize)>) = Default::default();
    if kcblk || m2blk {
        for i in 0..g {
            match gb.iter_mut().find(|(b, _)| *b == block_of[i]) {
                Some((_, v)) => v.push(i),
                None => gb.push((block_of[i], vec![i])),
            }
        }
        xb = ublocks.iter().map(|&x| (x, base[x], eig.eig.blocks[x].len())).collect();
        row_of = vec![usize::MAX; g * g];
        for (row, &(i, l)) in rr.iter().enumerate() {
            row_of[i * g + l] = row;
        }
        slot = vec![(false, usize::MAX); d];
        for (j, &pl) in p.iter().enumerate() {
            slot[pl] = (true, j);
        }
        for (j, &pl) in q.iter().enumerate() {
            slot[pl] = (false, j);
        }
    }
    // C (r × d); then C_S (r × s), C_F (r × q). By one product (default): 𝒜 (g·m × N), 𝒜[(i, a), c] = A_c[i, a],
    // M = 𝒜·𝒜†, C_(ij),(ab) = M[(i, a), (j, b)]; or channel by channel on its rows (ZLC_KCROWS).
    let mut c_s = ws::zeros(r, s);
    let mut c_f = ws::zeros(r, qn);
    let mut cm = 0.0;
    if envf(&KCROWS, "ZLC_KCROWS") {
        shape(&mut sc.cfull, g * g, d);
        for (rows, a) in &kraus {
            for (ri, &i) in rows.iter().enumerate() {
                for (rj, &jj) in rows.iter().enumerate() {
                    let row = &mut sc.cfull.data[(i * g + jj) * d..(i * g + jj + 1) * d];
                    let ai = &a[ri * m..(ri + 1) * m];
                    let aj = &a[rj * m..(rj + 1) * m];
                    for x in 0..m {
                        let u = ai[x];
                        let dst = &mut row[x * m..(x + 1) * m];
                        for (z, y) in dst.iter_mut().zip(aj) {
                            *z = z.mul_add(u, y.conj());
                        }
                    }
                    cm += d as f64;
                }
            }
        }
        for (row, &(i, jj)) in rr.iter().enumerate() {
            let src = &sc.cfull.data[(i * g + jj) * d..(i * g + jj + 1) * d];
            for (j, &pl) in p.iter().enumerate() {
                c_s.data[row * s + j] = src[pl];
            }
            for (j, &pl) in q.iter().enumerate() {
                c_f.data[row * qn + j] = src[pl];
            }
        }
    } else {
        let nc = kraus.len();
        let gm = g * m;
        shape(&mut sc.gcat, gm, nc);
        shape(&mut sc.tcat, nc, gm);
        for (c, (rows, a)) in kraus.iter().enumerate() {
            for (ri, &i) in rows.iter().enumerate() {
                for x in 0..m {
                    let z = a[ri * m + x];
                    sc.gcat.data[(i * m + x) * nc + c] = z;
                    sc.tcat.data[c * gm + i * m + x] = z.conj();
                }
            }
        }
        if kcblk {
            cm += blocked(&sc.gcat, &sc.tcat, false, &gb, &xb, &member, nbl, m, g, &row_of, &slot, &mut c_s, &mut c_f);
        } else {
        Mat::mul_into(&sc.gcat, &sc.tcat, &mut sc.cfull);
        cm += (gm * gm * nc) as f64;
        let mm = &sc.cfull.data;
        for (row, &(i, jj)) in rr.iter().enumerate() {
            {
                for (j, &pl) in p.iter().enumerate() {
                    c_s.data[row * s + j] = mm[(i * m + pl / m) * gm + jj * m + pl % m];
                }
                for (j, &pl) in q.iter().enumerate() {
                    c_f.data[row * qn + j] = mm[(i * m + pl / m) * gm + jj * m + pl % m];
                }
            }
        }
    }
    }
    tally.add(3, cm, &mut at);
    // W_g (m × g) and W_g† (g × m).
    let mut wg = Mat::zeros(m, g);
    for a in 0..m {
        for i in 0..g {
            wg[(a, i)] = w[(a, gl[i])];
        }
    }
    let wgh = wg.adjoint();
    let lt7 = m7lt();
    let wgc = if lt7 { Mat { rows: m, cols: g, data: wg.data.iter().map(|z| z.conj()).collect() } } else { Mat::default() };
    // X₁ = −(B_F·C_S) ⊘ den.
    let mut cm = land_by(lt7, &wg, &wgh, &wgc, &c_s, &rr, g, m, &mut sc.gcat, &mut sc.tcat, &mut sc.tstack, &mut sc.yall);
    let mut x = ws::zeros(qn, s).into_mat();
    for (fi, &pl) in q.iter().enumerate() {
        let (b0, st) = lrun(lt7, pl, m, s);
        for j in 0..s {
            x.data[fi * s + j] = -(sc.yall.data[b0 + j * st] * den[fi * s + j]);
        }
    }
    cm += (qn * s) as f64;
    // LIMIT-K round 4: the product's map iterated where it is (ZLC_MAPS without ZLC_XLEVEL, `riccati::fold_slow`'s
    // fixed point from X₁, at least ZLC_MAPS steps): X̃ = its last iterate before the last map, c its last ratio.
    MAP_RATIO.with(|c| c.set(0.0));
    let mut map_steps = 0usize;
    if let Some(least) = maps_least() {
        let (mut wv, mut ga, mut ta, mut st, mut out) = (Mat::default(), Mat::default(), Mat::default(), Mat::default(), Mat::default());
        let mut xz = Mat::default();
        let mut zs = ws::zeros(s, s);
        let mut mcm = 0.0;
        let mut xm = ws::zeros(qn, s);
        let map = |xv: &[C64]| -> (Vec<C64>, (), motion_core::Work) {
            let mut t7 = Instant::now();
            xm.data.copy_from_slice(xv);
            m7t(0, &mut t7);
            Mat::mul_into(&c_f, &xm, &mut wv);
            m7t(1, &mut t7);
            for (z, y) in wv.data.iter_mut().zip(&c_s.data) {
                *z += *y;
            }
            m7t(2, &mut t7);
            mcm += (r * qn * s) as f64 + land_by(lt7, &wg, &wgh, &wgc, &wv, &rr, g, m, &mut ga, &mut ta, &mut st, &mut out);
            m7t(3, &mut t7);
            for (i, &pl) in p.iter().enumerate() {
                let (b0, stp) = lrun(lt7, pl, m, s);
                for j in 0..s {
                    zs.data[i * s + j] = out.data[b0 + j * stp];
                }
            }
            m7t(4, &mut t7);
            Mat::mul_into(&xm, &zs, &mut xz);
            mcm += (qn * s * s) as f64;
            m7t(5, &mut t7);
            let mut next = ws::take_buf(qn * s);
            if lt7 {
                for (fi, &pl) in q.iter().enumerate() {
                    let b0 = lx(true, pl, 0, m, s);
                    next.extend((0..s).map(|j| (xz.data[fi * s + j] - out.data[b0 + j]) * den[fi * s + j]));
                }
            } else {
                next.extend((0..qn * s).map(|e| (xz.data[e] - out.data[(e % s) * d + q[e / s]]) * den[e]));
            }
            m7t(6, &mut t7);
            (next, (), motion_core::Work::default())
        };
        let mut wk = motion_core::Work::default();
        let mut first = ws::take_buf(x.data.len());
        first.extend_from_slice(&x.data);
        let mut t7 = Instant::now();
        let it = if m7and() { motion_model::riccati::iterate::fixed_point_m7(first, places.len(), least, &mut wk, map) } else { motion_model::riccati::iterate::fixed_point(first, places.len(), least, &mut wk, map) }.ok_or("the fold's map does not converge")?;
        m7t(7, &mut t7);
        cm += mcm;
        map_steps = it.steps;
        if m7maps() && it.steps == least {
            M7_AT_LEAST.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        ws::give_buf(std::mem::replace(&mut x.data, it.x));
        ws::give_buf(it.next);
        MAP_RATIO.with(|c| c.set(it.ratio));
    }
    tally.add(4, cm, &mut at);
    // One map: W₁ = C_S + C_F·X₁, Z = B·W₁, Λ₁, X₂.
    Mat::mul_into(&c_f, &x, &mut sc.w1);
    for (z, y) in sc.w1.data.iter_mut().zip(&c_s.data) {
        *z += *y;
    }
    let mut cm = (r * qn * s) as f64;
    cm += land_by(lt7, &wg, &wgh, &wgc, &sc.w1, &rr, g, m, &mut sc.gcat, &mut sc.tcat, &mut sc.tstack, &mut sc.yall);
    let mut lambda = ws::zeros(s, s).into_mat();
    for (i, &pl) in p.iter().enumerate() {
        let (b0, stp) = lrun(lt7, pl, m, s);
        for j in 0..s {
            lambda.data[i * s + j] = sc.yall.data[b0 + j * stp];
        }
    }
    let mut dx = Mat::default();
    if o.judge {
        // X₂ = (X₁·Z_S − Z_F) ⊘ den (Z_S = Λ₁ − diag μ_S, before the diagonal goes in).
        Mat::mul_into(&x, &lambda, &mut sc.xz);
        cm += (qn * s * s) as f64;
        dx = ws::zeros(qn, s).into_mat();
        for (fi, &pl) in q.iter().enumerate() {
            let (b0, stp) = lrun(lt7, pl, m, s);
            for j in 0..s {
                let x2 = (sc.xz.data[fi * s + j] - sc.yall.data[b0 + j * stp]) * den[fi * s + j];
                dx.data[fi * s + j] = x2 - x.data[fi * s + j];
            }
        }
        cm += (qn * s) as f64;
    }
    let z_s = if velocity.is_some() { ws::copy(&lambda) } else { WMat(Mat::default()) };
    for i in 0..s {
        lambda.data[i * s + i] += mu_s[i];
    }
    tally.add(5, cm, &mut at);
    // X¹ (LIMIT_K §8.1; the product's `site::slow` F6, F8 to X¹): L̂̇ on [I; X₁]'s s columns once, 𝒮 solved twice
    // (Ẋ from −(L̂̇_Q − X·L̂̇_P), X¹ from Ẋ); Λ_lag = Λ₁ + R_X¹, Λ̃₁ = L̂̇_P + R_Ẋ.
    let (mut xdot, mut x1, mut lambda_lag, mut ltilde1, mut steps) = (Mat::default(), Mat::default(), Mat::default(), Mat::default(), [0usize; 2]);
    let (mut xddot, mut ltilde2) = (Mat::default(), Mat::default());
    if let Some(vel) = velocity {
        // LIMIT-M2: the scan's Rates where it made them (shared with the neighbours), else the node's own.
        let mut own = None;
        let rates: &Rates = match ord2 {
            Some(o2) => o2.at,
            None => own.insert(motion_model::riccati::Rates::of(node, vel, t).0),
        };
        tally.add(10, 0.0, &mut at);
        // Â_x = W_x·(−iĠ|_x)·V_x per touched block.
        let mut ahat: Vec<WMat> = (0..nbl).map(|_| WMat(Mat::default())).collect();
        let mut cm = 0.0;
        // LIMIT-M3 (decision 2): the counts the cell's second order would add here (`ORD2_WOULD`), part by part as
        // `ord2` counts them: Â₂ as Â, the fill twice Ċ's, the product on 2N, two r·q·s, two block parts, one landing,
        // 2·q·s², one more solve.
        let mut would = 0.0;
        for &xb in ublocks {
            let e = &eig.eig.eigs[xb];
            let bl = &eig.eig.blocks[xb];
            let bx = bl.len();
            let mut mx = ws::zeros(bx, bx);
            for i in 0..bx {
                for j in 0..bx {
                    let z = rates.gdot.data[bl[i] * n + bl[j]];
                    mx.data[i * bx + j] = C64::new(z.im, -z.re);
                }
            }
            let t1 = ws::mul(&e.left, &mx);
            let a = ws::mul(&t1, &e.right);
            cm += 2.0 * (bx * bx * bx) as f64;
            would += 2.0 * (bx * bx * bx) as f64;
            ahat[xb] = a;
        }
        // Ċ by one product: M = 𝒜̇·𝒜† (g·m × g·m over the N channels), Ċ_(ij),(ab) = M[(i,a),(j,b)] + conj(M[(j,b),(i,a)]).
        let nc = rates.channels.len();
        let gm = g * m;
        let c_fill = cm;
        shape(&mut sc.gcat, gm, nc);
        shape(&mut sc.tcat, nc, gm);
        for (c, ch) in rates.channels.iter().enumerate() {
            for (e, &(i, kk)) in ch.at.iter().enumerate() {
                let lk = local[kk];
                if i >= g || lk == usize::MAX {
                    continue;
                }
                let (l, ld) = (ch.l[e], ch.ldot[e]);
                let vrow = &v.data[lk * m..(lk + 1) * m];
                for a in 0..m {
                    let z = &mut sc.gcat.data[(i * m + a) * nc + c];
                    *z = z.mul_add(ld, vrow[a]);
                    let y = &mut sc.tcat.data[c * gm + i * m + a];
                    *y = y.mul_add(l, vrow[a]);
                }
            }
            cm += (2 * ch.at.len() * m) as f64;
        }
        would += 2.0 * (cm - c_fill);
        for z in sc.tcat.data.iter_mut() {
            *z = z.conj();
        }
        would += (gm * gm * 2 * nc) as f64 + 2.0 * (r * qn * s) as f64 + 2.0 * (qn * s * s) as f64;
        let mut cd_s = ws::zeros(r, s);
        let mut cd_f = ws::zeros(r, qn);
        if kcblk {
            cm += blocked(&sc.gcat, &sc.tcat, true, &gb, &xb, &member, nbl, m, g, &row_of, &slot, &mut cd_s, &mut cd_f);
        } else {
        Mat::mul_into(&sc.gcat, &sc.tcat, &mut sc.cfull);
        cm += (gm * gm * nc) as f64;
            let mm = &sc.cfull.data;
            let at2 = |i: usize, jj: usize, pl: usize| mm[(i * m + pl / m) * gm + jj * m + pl % m] + mm[(jj * m + pl % m) * gm + i * m + pl / m].conj();
            for (row, &(i, jj)) in rr.iter().enumerate() {
                for (j, &pl) in p.iter().enumerate() {
                    cd_s.data[row * s + j] = at2(i, jj, pl);
                }
                for (j, &pl) in q.iter().enumerate() {
                    cd_f.data[row * qn + j] = at2(i, jj, pl);
                }
            }
        }
        // Ċ·[I; X₁] (r × s), landed on every place (s × m²).
        Mat::mul_into(&cd_f, &x, &mut sc.su);
        cm += (r * qn * s) as f64;
        for (z, y) in sc.su.data.iter_mut().zip(&cd_s.data) {
            *z += *y;
        }
        let su = std::mem::take(&mut sc.su);
        let lc = land_by(lt7, &wg, &wgh, &wgc, &su, &rr, g, m, &mut sc.gcat, &mut sc.tcat, &mut sc.tstack, &mut sc.yall);
        cm += lc;
        would += lc;
        sc.su = su;
        // The block part on the member pairs: Â_x·m_xy + m_xy·Â_y† on all s columns at once.
        let mut cols = ws::zeros(s, d);
        for (j, &pl) in p.iter().enumerate() {
            cols.data[j * d + pl] = C64::ONE;
        }
        for (fi, &pl) in q.iter().enumerate() {
            for j in 0..s {
                cols.data[j * d + pl] = x.data[fi * s + j];
            }
        }
        let l1 = &mut sc.yall;
        let bc = block_apply(&ahat, &cols, 1.0, l1, ublocks, member, base, &eig.eig.blocks, nbl, s, d, m);
        cm += bc;
        would += 2.0 * bc;
        // L̂̇_P (s × s), L̂̇_Q (q × s); 𝒮(Ẋ) = −(L̂̇_Q − X·L̂̇_P).
        let mut l1p = ws::zeros(s, s);
        let mut l1q = ws::zeros(qn, s);
        for (i, &pl) in p.iter().enumerate() {
            let (b0, stp) = lrun(lt7, pl, m, s);
            for j in 0..s {
                l1p.data[i * s + j] = l1.data[b0 + j * stp];
            }
        }
        for (fi, &pl) in q.iter().enumerate() {
            let (b0, stp) = lrun(lt7, pl, m, s);
            for j in 0..s {
                l1q.data[fi * s + j] = l1.data[b0 + j * stp];
            }
        }
        let xl = ws::mul(&x, &l1p);
        cm += (qn * s * s) as f64;
        let mut rhs = l1q;
        for (z, y) in rhs.data.iter_mut().zip(&xl.data) {
            *z = -(*z - *y);
        }
        tally.add(11, cm, &mut at);
        let sv = Solver { x: &x, z_s: &z_s, c_f: &c_f, den: &den, wg: &wg, wgh: &wgh, rr: &rr, wgc: &wgc, p: &p, q: &q, g, m, dim: places.len() };
        SOLVE_ERR.with(|e| e.set(0.0));
        let (yd, rd, c1, n1) = sv.solve(&rhs, sc)?;
        if ord2.is_none() {
            let add = would + c1;
            let _ = ORD2_WOULD.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |b| Some((f64::from_bits(b) + add).to_bits()));
        }
        let (y1, r1, c2, n2) = sv.solve(&yd, sc)?;
        let mut lag = ws::copy(&lambda).into_mat();
        lag.add_scaled(C64::ONE, &r1);
        let mut lt = l1p.into_mat();
        lt.add_scaled(C64::ONE, &rd);
        ws::give(rd);
        ws::give(r1);
        tally.add(12, c1 + c2, &mut at);
        if let Some(o2) = ord2 {
            // LIMIT-M2 (the product's `site::slow` F7, F8 to Ẍ): L₂₃ = L̂̈·[I; X̃] + 2·L̂̇·[0; Ẋ], by one landing of
            // C̈·[I; X̃] + 2·Ċ_F·Ẋ and the block parts of Â₂ on [I; X̃] and of 2Â on [0; Ẋ]; 𝒮(Ẍ) = −(L₂₃_Q − X̃·L₂₃_P)
            // + 2·Ẋ·Λ̃₁ (= the product's −(L2_Q − X̃L2_P) − 2[(L3_Q − X̃L3_P) − Ẋ·L1_P] + 2Ẋ·R_Ẋ); Λ̃₂ = L₂₃_P + R_Ẍ.
            let mut cm = 0.0;
            let mut given = 0.0;
            let mut u = ws::zeros(r, s);
            let mut l23 = ws::zeros(s, d);
            if o2.lo.is_some() || o2.hi.is_some() {
                // LIMIT-M3 (item 2, ZLC_M3L2): the raw parts where they are read, else `second_parts` whole.
                let fast = m3l2() && (0..rates.channels.len()).all(|c| [o2.lo, o2.hi].into_iter().flatten().all(|o| o.channels.get(c).is_some_and(|x| x.at == rates.channels[c].at)));
                let (gdd, sparse) = if fast {
                    (Mat::default(), Vec::new())
                } else {
                    let (gdd, sparse, _) = motion_model::riccati::second_parts(n, o2.lo, rates, o2.hi)?;
                    (gdd, sparse)
                };
                tally.add(18, 0.0, &mut at);
                let c_a2 = cm;
                // Â₂_x = W_x·(−iG̈|_x)·V_x per touched block.
                let mut ahat2: Vec<WMat> = (0..nbl).map(|_| WMat(Mat::default())).collect();
                for &xb in ublocks {
                    let e = &eig.eig.eigs[xb];
                    let bl = &eig.eig.blocks[xb];
                    let bx = bl.len();
                    let mut mx = ws::zeros(bx, bx);
                    if fast {
                        sc.gpl.clear();
                        for i in 0..bx {
                            for j in 0..bx {
                                sc.gpl.push(bl[i] * n + bl[j]);
                            }
                        }
                        sc.gval.clear();
                        sc.gval.resize(bx * bx, C64::ZERO);
                        motion_model::riccati::second_gdd_at(o2.lo, rates, o2.hi, &sc.gpl, &mut sc.gval)?;
                        for (z, y) in mx.data.iter_mut().zip(&sc.gval) {
                            *z = C64::new(y.im, -y.re);
                        }
                    } else {
                    for i in 0..bx {
                        for j in 0..bx {
                            let z = gdd.data[bl[i] * n + bl[j]];
                            mx.data[i * bx + j] = C64::new(z.im, -z.re);
                        }
                    }
                    }
                    let t1 = ws::mul(&e.left, &mx);
                    ahat2[xb] = ws::mul(&t1, &e.right);
                    cm += 2.0 * (bx * bx * bx) as f64;
                }
                tally.add(19, cm - c_a2, &mut at);
                let c_fill = cm;
                // C̈ = Σ_c L̈⊗L̄ + 2L̇⊗L̇̄ + L⊗L̈̄ by one product: M = [𝒜̈, 𝒜̇]·[𝒜; 𝒜̇]† (g·m × g·m over 2N),
                // C̈_(ij),(ab) = M[(i,a),(j,b)] + conj(M[(j,b),(i,a)]) (𝒜̇𝒜̇† Hermitian: its two halves are the 2L̇⊗L̇̄).
                let nc = if fast { rates.channels.len() } else { sparse.len() };
                let gm = g * m;
                shape(&mut sc.gcat, gm, 2 * nc);
                shape(&mut sc.tcat, 2 * nc, gm);
                for c in 0..nc {
                    let (pat, ldd, ldot, l): (&[(usize, usize)], &[C64], &[C64], &[C64]) = if fast {
                        motion_model::riccati::second_ldd_same(o2.lo, rates, o2.hi, c, &mut sc.ldd);
                        let ch = &rates.channels[c];
                        (&ch.at, &sc.ldd, &ch.ldot, &ch.l)
                    } else {
                        let (pat, [ldd, ldot, l]) = &sparse[c];
                        (pat, ldd, ldot, l)
                    };
                    for (e, &(i, kk)) in pat.iter().enumerate() {
                        let lk = local[kk];
                        if i >= g || lk == usize::MAX {
                            continue;
                        }
                        let vrow = &v.data[lk * m..(lk + 1) * m];
                        for a in 0..m {
                            let row = (i * m + a) * 2 * nc;
                            sc.gcat.data[row + c] = sc.gcat.data[row + c].mul_add(ldd[e], vrow[a]);
                            sc.gcat.data[row + nc + c] = sc.gcat.data[row + nc + c].mul_add(ldot[e], vrow[a]);
                            sc.tcat.data[c * gm + i * m + a] = sc.tcat.data[c * gm + i * m + a].mul_add(l[e], vrow[a]);
                            sc.tcat.data[(nc + c) * gm + i * m + a] = sc.tcat.data[(nc + c) * gm + i * m + a].mul_add(ldot[e], vrow[a]);
                        }
                    }
                    cm += (4 * pat.len() * m) as f64;
                }
                for z in sc.tcat.data.iter_mut() {
                    *z = z.conj();
                }
                tally.add(20, cm - c_fill, &mut at);
                let c_prod = cm;
                let mut cdd_f = ws::zeros(r, qn);
                if m2blk {
                    // C̈_S into u, C̈_F, on the member block pairs alone.
                    cm += blocked(&sc.gcat, &sc.tcat, true, &gb, &xb, &member, nbl, m, g, &row_of, &slot, &mut u, &mut cdd_f);
                } else {
                Mat::mul_into(&sc.gcat, &sc.tcat, &mut sc.cfull);
                cm += (gm * gm * 2 * nc) as f64;
                let mm = &sc.cfull.data;
                let at2 = |i: usize, jj: usize, pl: usize| mm[(i * m + pl / m) * gm + jj * m + pl % m] + mm[(jj * m + pl % m) * gm + i * m + pl / m].conj();
                // C̈·[I; X̃] (r × s).
                for (row, &(i, jj)) in rr.iter().enumerate() {
                    for (j, &pl) in p.iter().enumerate() {
                        u.data[row * s + j] = at2(i, jj, pl);
                    }
                    for (j, &pl) in q.iter().enumerate() {
                        cdd_f.data[row * qn + j] = at2(i, jj, pl);
                    }
                }
                }
                tally.add(21, cm - c_prod, &mut at);
                given = cm;
                let cx = ws::mul(&cdd_f, &x);
                cm += (r * qn * s) as f64;
                for (z, y) in u.data.iter_mut().zip(&cx.data) {
                    *z += *y;
                }
                cm += block_apply(&ahat2, &cols, 1.0, &mut l23, ublocks, member, base, &eig.eig.blocks, nbl, s, d, m);
            }
            // + 2·Ċ_F·Ẋ, landed with C̈·[I; X̃].
            let cfx = ws::mul(&cd_f, &yd);
            cm += (r * qn * s) as f64;
            for (z, y) in u.data.iter_mut().zip(&cfx.data) {
                *z += y.scale(2.0);
            }
            let mut landed = Mat::default();
            cm += land_by(lt7, &wg, &wgh, &wgc, &u, &rr, g, m, &mut sc.gcat, &mut sc.tcat, &mut sc.tstack, &mut landed);
            for (z, y) in l23.data.iter_mut().zip(&landed.data) {
                *z += *y;
            }
            // + 2·Â on [0; Ẋ].
            let mut cols3 = ws::zeros(s, d);
            for (fi, &pl) in q.iter().enumerate() {
                for j in 0..s {
                    cols3.data[j * d + pl] = yd.data[fi * s + j];
                }
            }
            cm += block_apply(&ahat, &cols3, 2.0, &mut l23, ublocks, member, base, &eig.eig.blocks, nbl, s, d, m);
            let mut l23p = ws::zeros(s, s);
            let mut rhs2 = ws::zeros(qn, s);
            for (i, &pl) in p.iter().enumerate() {
                let (b0, stp) = lrun(lt7, pl, m, s);
                for j in 0..s {
                    l23p.data[i * s + j] = l23.data[b0 + j * stp];
                }
            }
            for (fi, &pl) in q.iter().enumerate() {
                let (b0, stp) = lrun(lt7, pl, m, s);
                for j in 0..s {
                    rhs2.data[fi * s + j] = l23.data[b0 + j * stp];
                }
            }
            let xl = ws::mul(&x, &l23p);
            let xdl = ws::mul(&yd, &lt);
            cm += 2.0 * (qn * s * s) as f64;
            for ((z, a), b) in rhs2.data.iter_mut().zip(&xl.data).zip(&xdl.data) {
                *z = -(*z - *a) + b.scale(2.0);
            }
            tally.add(16, cm - given, &mut at);
            let (ydd, rdd, c3, _) = sv.solve(&rhs2, sc)?;
            let mut lt2 = l23p.into_mat();
            lt2.add_scaled(C64::ONE, &rdd);
            ws::give(rdd);
            tally.add(17, c3, &mut at);
            (xddot, ltilde2) = (ydd, lt2);
        }
        if let Some(mut r) = own {
            r.give_back();
        }
        (xdot, x1, lambda_lag, ltilde1, steps) = (yd, y1, lag, lt, [n1, n2]);
    }
    let mut y = Mat::default();
    let mut dy = Mat::default();
    let mut kf = None;
    let mut kmat_keep = Mat::default();
    let mut dual_err = None;
    if o.kf && lab.force.is_some() {
        // B_S (s × r): B_S[j, (i, l)] = W[c, gl_i]·conj(W[d', gl_l]), (c, d') = P_j.
        shape(&mut sc.bs, s, r);
        for (j, &pl) in p.iter().enumerate() {
            let (c, dd) = (pl / m, pl % m);
            for (rho, &(i, l)) in rr.iter().enumerate() {
                sc.bs.data[j * r + rho] = w[(c, gl[i])] * w[(dd, gl[l])].conj();
            }
        }
        // Y₁ = (B_S·C_F) ⊘ denᵀ (s × q).
        Mat::mul_into(&sc.bs, &c_f, &mut sc.bscf);
        y = ws::zeros(s, qn).into_mat();
        if m8tile() {
            // LIMIT-M8 (ZLC_M8TILE): the same element-wise products in tiles of 64 fast places, so den (q × s, read
            // down its columns here) is taken a tile at a time (64·s elements) instead of one element per line.
            let mut f0 = 0;
            while f0 < qn {
                let f1 = (f0 + 64).min(qn);
                for j in 0..s {
                    for fi in f0..f1 {
                        y.data[j * qn + fi] = sc.bscf.data[j * qn + fi] * den[fi * s + j];
                    }
                }
                f0 = f1;
            }
        } else {
        for j in 0..s {
            for fi in 0..qn {
                y.data[j * qn + fi] = sc.bscf.data[j * qn + fi] * den[fi * s + j];
            }
        }
        }
        let cm = (s * r * qn + s * qn) as f64;
        if o.dual_map {
            // The product's second iterate (its stop): V₁ = C_F + C_S·Y₁, Y₁·B_F, (B_S − Y₁B_F)·V₁ ⊘ denᵀ.
            let (mut v1, _) = Mat::mul(&c_s, &y);
            v1.add_scaled(C64::ONE, &c_f);
            // Y₁·B_F (s × r): row j: Σ_f Y[j, f]·W[a, gl_i]·conj(W[b, gl_l]), (a, b) = Q_f.
            let mut yb = Mat::zeros(s, r);
            for j in 0..s {
                let mut mm = Mat::zeros(m, m);
                for (fi, &pl) in q.iter().enumerate() {
                    mm.data[pl] = y.data[j * qn + fi];
                }
                // Wgᵀ·M·conj(Wg): (g × m)(m × m)(m × g).
                let wgt = Mat { rows: g, cols: m, data: (0..g * m).map(|e| wg[(e % m, e / m)]).collect() };
                let (t1, _) = Mat::mul(&wgt, &mm);
                let wgc = Mat { rows: m, cols: g, data: wg.data.iter().map(|z| z.conj()).collect() };
                let (t2, _) = Mat::mul(&t1, &wgc);
                // LIMIT-M2: the ground pairs of C's rows (all g² of them, row-major, where r = g²).
                for (rho, &(i, l)) in rr.iter().enumerate() {
                    yb.data[j * r + rho] = t2.data[i * g + l];
                }
            }
            let mut lead = sc.bs.clone();
            lead.add_scaled(-C64::ONE, &yb);
            let (top, _) = Mat::mul(&lead, &v1);
            dy = Mat::zeros(s, qn);
            for j in 0..s {
                for fi in 0..qn {
                    dy.data[j * qn + fi] = top.data[j * qn + fi] * den[fi * s + j] - y.data[j * qn + fi];
                }
            }
            // LIMIT-M2 (item 2): the product's dual stops at its second step where the change is at round-off or its
            // ratio to the first iterate below MAP_AGAIN (`iterate::fixed_point`); its value is then Y₁ and its error
            // `before_last(|Y₂ − Y₁|/|Y₁|, the same ratio)`. Not stopping there: None (the product's Site is made).
            let fro = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            let (change, size) = (fro(&dy.data), fro(&y.data));
            let ratio = if size > 0.0 { change / size } else { 0.0 };
            if change <= motion_core::units::rounding(places.len().max(1)) * size || ratio < motion_core::units::MAP_AGAIN || size == 0.0 {
                dual_err = Some(motion_model::riccati::iterate::before_last(if size > 0.0 { change / size } else { 0.0 }, ratio));
            }
        }
        tally.add(6, cm, &mut at);
        // K = I + V₁·D⁻¹·B_F (r × r), V₁ = C_F + C_S·Y₁: by its two parts, C_F·D⁻¹·B_F and C_S·(Y₁·D⁻¹·B_F). A row
        // block src (k × q) times D⁻¹·B_F lands transposed: per row ρ the m × m matrix M_ρ (src·D⁻¹ on Q), then
        // Wgᵀ·M_ρ·conj(Wg) -- two products over all rows at once.
        let dinv: Vec<C64> = mu_f.iter().map(|z| C64::ONE / *z).collect();
        let wgc = Mat { rows: m, cols: g, data: wg.data.iter().map(|z| z.conj()).collect() };
        let wgt = transpose(&wg);
        // LIMIT-M7 (research, ZLC_M7KROWS): the rows in chunks of eight -- every product element depends on its own row
        // and column alone (each sum in ascending inner index), so the same bits; the stacked m × m matrices of a chunk
        // (74 KB) stay in the core's cache instead of the whole source's (r rows: 590 KB).
        let rows_t = |src: &Mat, sc_m: &mut Mat, sc_u: &mut Mat, sc_v: &mut Mat, sc_r: &mut Mat| -> (WMat, f64) {
            if m7krows() {
                let nrows = src.rows;
                let mut out = ws::zeros(nrows, r);
                const CH: usize = 8;
                let mut r0 = 0;
                while r0 < nrows {
                    let nc = CH.min(nrows - r0);
                    shape(sc_m, nc * m, m);
                    for c in 0..nc {
                        for (fi, &pl) in q.iter().enumerate() {
                            sc_m.data[c * d + pl] = src.data[(r0 + c) * qn + fi] * dinv[fi];
                        }
                    }
                    Mat::mul_into(sc_m, &wgc, sc_u);
                    shape(sc_v, m, nc * g);
                    for c in 0..nc {
                        for a in 0..m {
                            sc_v.data[a * nc * g + c * g..a * nc * g + c * g + g].copy_from_slice(&sc_u.data[(c * m + a) * g..(c * m + a) * g + g]);
                        }
                    }
                    Mat::mul_into(&wgt, sc_v, sc_r);
                    for c in 0..nc {
                        for (rho, &(i, l)) in rr.iter().enumerate() {
                            out.data[(r0 + c) * r + rho] = sc_r.data[i * nc * g + c * g + l];
                        }
                    }
                    r0 += nc;
                }
                return (out, (nrows * qn + nrows * m * m * g + nrows * g * g * m) as f64);
            }
            let nrows = src.rows;
            shape(sc_m, nrows * m, m);
            for rho in 0..nrows {
                for (fi, &pl) in q.iter().enumerate() {
                    sc_m.data[rho * d + pl] = src.data[rho * qn + fi] * dinv[fi];
                }
            }
            Mat::mul_into(sc_m, &wgc, sc_u);
            shape(sc_v, m, nrows * g);
            for rho in 0..nrows {
                for a in 0..m {
                    sc_v.data[a * nrows * g + rho * g..a * nrows * g + rho * g + g].copy_from_slice(&sc_u.data[(rho * m + a) * g..(rho * m + a) * g + g]);
                }
            }
            Mat::mul_into(&wgt, sc_v, sc_r);
            let mut out = ws::zeros(nrows, r);
            for row in 0..nrows {
                for (rho, &(i, l)) in rr.iter().enumerate() {
                    out.data[row * r + rho] = sc_r.data[i * nrows * g + row * g + l];
                }
            }
            (out, (nrows * qn + nrows * m * m * g + nrows * g * g * m) as f64)
        };
        let (cfb, c1) = rows_t(&c_f, &mut sc.mstack, &mut sc.ustack, &mut sc.gcat, &mut sc.tcat);
        let (ydb, c2) = rows_t(&y, &mut sc.mstack, &mut sc.ustack, &mut sc.gcat, &mut sc.tcat);
        let csy = ws::mul(&c_s, &ydb);
        let mut kmat = cfb;
        kmat.add_scaled(C64::ONE, &csy);
        for i in 0..r {
            kmat.data[i * r + i] += C64::ONE;
        }
        kmat_keep = ws::copy(&kmat).into_mat();
        let kt = ws_transpose(&kmat);
        let (klu, _) = Lu::factor(&kt).map_err(|_| "K singular")?;
        // (I − Y₁X₁)ᵀ (s × s).
        Mat::mul_into(&y, &x, &mut sc.yx);
        let mut iyx = Mat::identity(s);
        iyx.add_scaled(-C64::ONE, &sc.yx);
        let iyxt = transpose(&iyx);
        let (slu, _) = Lu::factor(&iyxt).map_err(|_| "I − YX singular")?;
        let cm = c1 + c2 + (r * s * r) as f64 + (r * r * r) as f64 / 3.0 + (s * qn * s) as f64 + (s * s * s) as f64 / 3.0;
        tally.add(7, cm, &mut at);
        // The probes' functionals on the places f_(ab) = (V†·F·V)_ba (the block), then fast_noise_places in rows
        // (3 × q, 3 × s): every product a row block times a matrix.
        let force = lab.force.as_ref().unwrap();
        let vh = v.adjoint();
        let mut fpr = Mat::zeros(3, s);
        let mut rhs = ws::zeros(3, qn);
        let mut ob = Mat::zeros(m, m);
        for (ax, fa) in force.iter().enumerate() {
            for a in 0..m {
                for b in 0..m {
                    ob.data[a * m + b] = fa.data[states[a] * n + states[b]];
                }
            }
            let (t1, _) = Mat::mul(&vh, &ob);
            let (t2, _) = Mat::mul(&t1, &v);
            for (j, &pl) in p.iter().enumerate() {
                fpr.data[ax * s + j] = t2.data[(pl % m) * m + pl / m];
            }
            for (fi, &pl) in q.iter().enumerate() {
                rhs.data[ax * qn + fi] = t2.data[(pl % m) * m + pl / m];
            }
        }
        // rhs = f_Q + f_P·Y (the rows of f_Q + Yᵀf_P).
        rhs.add_scaled(C64::ONE, &ws::mul(&fpr, &y));
        // w = −Λ_F⁻ᵀ·rhs: z = D⁻¹rhs, bt = B_Fᵀz (rows_t), t = K⁻ᵀbt, u = V₁ᵀt, w = −(z − D⁻¹u).
        let (btr, _) = rows_t(&rhs, &mut sc.mstack, &mut sc.ustack, &mut sc.gcat, &mut sc.tcat);
        let (tt, _) = klu.solve(&transpose(&btr));
        let ttr = transpose(&tt);
        let mut u = ws::mul(&ttr, &c_f);
        let tcs = ws::mul(&ttr, &c_s);
        u.add_scaled(C64::ONE, &ws::mul(&tcs, &y));
        let mut wv = rhs;
        for ax in 0..3 {
            for fi in 0..qn {
                let e = ax * qn + fi;
                wv.data[e] = -((wv.data[e] - u.data[e]) * dinv[fi]);
            }
        }
        // k_Q = w + Yᵀ(I − YX)⁻ᵀXᵀw, k_P = −Xᵀk_Q (rows).
        let (xw, _) = Mat::mul(&wv, &x);
        let (zz, _) = slu.solve(&transpose(&xw));
        let mut kq = wv;
        kq.add_scaled(C64::ONE, &ws::mul(&transpose(&zz), &y));
        let (kp, _) = Mat::mul(&kq, &x);
        // The operators K = W†·k̃ᵀ·W (block), the Hermitian part, in the lab's n × n.
        let wh = w.adjoint();
        let mut ops: [Mat; 3] = Default::default();
        let mut ft = Mat::zeros(m, m);
        for a in 0..3 {
            for (j, &pl) in p.iter().enumerate() {
                ft.data[(pl % m) * m + pl / m] = -kp.data[a * s + j];
            }
            for (fi, &pl) in q.iter().enumerate() {
                ft.data[(pl % m) * m + pl / m] = kq.data[a * qn + fi];
            }
            let (t1, _) = Mat::mul(&wh, &ft);
            let (kk, _) = Mat::mul(&t1, &w);
            let mut h = ws::zeros(n, n).into_mat();
            for aa in 0..m {
                for bb in 0..m {
                    h.data[states[aa] * n + states[bb]] = (kk.data[aa * m + bb] + kk.data[bb * m + aa].conj()).scale(0.5);
                }
            }
            ops[a] = h;
        }
        let cm = 3.0 * (2.0 * (m * m * m) as f64) // functionals
            + 3.0 * (qn * s) as f64 // f_P·Y
            + 3.0 * (qn + g * m * m + g * g * m) as f64 // B_Fᵀz
            + 3.0 * (r * r) as f64 // K⁻ᵀ
            + 3.0 * (r * s + qn * r + qn * s) as f64 // V₁ᵀt
            + 3.0 * (2.0 * (s * qn) as f64 + (s * s) as f64 + (qn * s) as f64) // Xᵀw, solve, Yᵀz, Xᵀk
            + 3.0 * (2.0 * (m * m * m) as f64); // operators
        tally.add(8, cm, &mut at);
        kf = Some(ops);
    }
    tally.nodes += 1;
    for (i, v) in [n, m, s, qn, r, lab.jumps.len(), map_steps, steps[0] + steps[1]].into_iter().enumerate() {
        tally.dims[i] += v as f64;
    }
    let c_f = if envf(&KKEEP, "ZLC_KKEEP") || KEEP_CF.with(|c| c.get()) { c_f.into_mat() } else { Mat::default() };
    let c_s = c_s.into_mat();
    ws::give_buf(den);
    let bscf = if kf.is_some() {
        let cap = sc.bscf.data.len();
        std::mem::replace(&mut sc.bscf, Mat { rows: 0, cols: 0, data: ws::take_buf(cap) })
    } else {
        Mat::default()
    };
    Ok(KNode { t, n, m, states: states.to_vec(), local: local.to_vec(), v, w, nu, p, q, mu_s, mu_f, x, dx, lambda, y, dy, kf, lab, c_s, wg, c_f, places: places.to_vec(), xdot, x1, lambda_lag, ltilde1, xddot, ltilde2, dual_err, steps, rr: rr.to_vec(), kmat: kmat_keep, bscf, suff: None })
}

/// The sector's structure as `build_with` reads it: (block_of, member, the touched blocks, their states in order, each
/// block's base, m, local, the places in the product's order, their rank, the ground pairs).
type Structure = (Vec<usize>, Vec<bool>, Vec<usize>, Vec<usize>, Vec<usize>, usize, Vec<usize>, Vec<usize>, Vec<usize>, Vec<(usize, usize)>);

struct SecCache {
    blocks: Vec<Vec<usize>>,
    n: usize,
    g: usize,
    sig: Vec<u64>,
    made: std::rc::Rc<Structure>,
}

thread_local! {
    static SEC: std::cell::RefCell<(Option<SecCache>, Vec<u64>)> = const { std::cell::RefCell::new((None, Vec::new())) };
    /// LIMIT-K round 5: the structure made again (the pattern changed) and reused, for the measurements.
    pub(crate) static SEC_COUNTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// The bits of one map (a part's value or one gradient axis): which block pairs (to X from Y) its non-zero elements
/// join, nbl × nbl bits from `at`.
/// LIMIT-K round 7 (item 5): this thread's last sector's states (as a mask over the model's n) where its cache is of
/// these blocks.
pub(crate) fn last_sector_states(blocks: &[Vec<usize>], n: usize) -> Option<Vec<bool>> {
    SEC.with(|cell| {
        let g = cell.borrow();
        let c = g.0.as_ref()?;
        if c.n != n || c.blocks.as_slice() != blocks {
            return None;
        }
        let mut on = vec![false; n];
        for &i in &c.made.3 {
            on[i] = true;
        }
        Some(on)
    })
}

fn sig_of(views: &[motion_model::riccati::ChannelView<'_>], block_of: &[usize], nbl: usize, out: &mut Vec<u64>) {
    let words = (nbl * nbl).div_ceil(64);
    out.clear();
    if m8sig() {
        // LIMIT-M8 (item 4, ZLC_M8SIG): the same four maps of a part in one pass over its elements (the same bits).
        for ch in views {
            for part in &ch.parts {
                let at = out.len();
                out.resize(at + 4 * words, 0);
                for (e, &(i, c)) in part.at.iter().enumerate() {
                    let bit = block_of[c as usize] * nbl + block_of[i as usize];
                    let (w, b) = (bit / 64, 1u64 << (bit % 64));
                    if part.value[e] != C64::ZERO {
                        out[at + w] |= b;
                    }
                    let g = &part.grad[e];
                    for x in 0..3 {
                        if g[x] != C64::ZERO {
                            out[at + (1 + x) * words + w] |= b;
                        }
                    }
                }
            }
        }
        return;
    }
    for ch in views {
        for part in &ch.parts {
            for which in [None, Some(0), Some(1), Some(2)] {
                let at = out.len();
                out.resize(at + words, 0);
                for (i, c) in part.nonzero(which) {
                    let bit = block_of[c] * nbl + block_of[i];
                    out[at + bit / 64] |= 1u64 << (bit % 64);
                }
            }
        }
    }
}

fn sector_structure(node: &Node, blocks: &[Vec<usize>], n: usize, g: usize) -> Result<std::rc::Rc<Structure>, String> {
    static NOCACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let nocache = *NOCACHE.get_or_init(|| std::env::var("ZLC_KNOCACHE").is_ok());
    let nbl = blocks.len();
    let views = motion_model::riccati::channel_views(node);
    SEC.with(|cell| -> Result<std::rc::Rc<Structure>, String> {
        let mut guard = cell.borrow_mut();
        let (cache, sig) = &mut *guard;
        let same_blocks = cache.as_ref().is_some_and(|c| c.n == n && c.g == g && c.blocks.as_slice() == blocks);
        if same_blocks && !nocache {
            let c = cache.as_ref().expect("held");
            sig_of(&views, &c.made.0, nbl, sig);
            if *sig == c.sig {
                SEC_COUNTS.with(|k| { let (a, b) = k.get(); k.set((a, b + 1)); });
                return Ok(std::rc::Rc::clone(&c.made));
            }
        }
        // Made again: the round-4 code.
        let mut block_of = vec![usize::MAX; n];
        for (x, bl) in blocks.iter().enumerate() {
            for &i in bl {
                block_of[i] = x;
            }
        }
        let mut member = vec![false; nbl * nbl];
        let mut queue: Vec<(usize, usize)> = (0..nbl).filter(|&x| blocks[x].iter().any(|&i| i < g)).map(|x| (x, x)).collect();
        for &(x, y) in &queue {
            member[x * nbl + y] = true;
        }
        let mut maps: Vec<Vec<(usize, usize)>> = Vec::new();
        for ch in &views {
            for part in &ch.parts {
                maps.push(part.nonzero(None).collect());
                for ax in 0..3 {
                    maps.push(part.nonzero(Some(ax)).collect());
                }
            }
        }
        let targets: Vec<Vec<Vec<usize>>> = maps
            .iter()
            .map(|l| {
                let mut to = vec![false; nbl * nbl];
                for &(i, c) in l {
                    to[block_of[c] * nbl + block_of[i]] = true;
                }
                (0..nbl).map(|x| (0..nbl).filter(|&k| to[x * nbl + k]).collect()).collect()
            })
            .collect();
        while let Some((x, y)) = queue.pop() {
            for tg in &targets {
                for &tx in &tg[x] {
                    for &ty in &tg[y] {
                        if !member[tx * nbl + ty] {
                            member[tx * nbl + ty] = true;
                            queue.push((tx, ty));
                        }
                    }
                }
            }
        }
        let ublocks: Vec<usize> = (0..nbl).filter(|&x| (0..nbl).any(|y| member[x * nbl + y] || member[y * nbl + x])).collect();
        let mut states = Vec::new();
        let mut base = vec![usize::MAX; nbl];
        for &x in &ublocks {
            base[x] = states.len();
            states.extend_from_slice(&blocks[x]);
        }
        let m = states.len();
        let mut local = vec![usize::MAX; n];
        for (l, &i) in states.iter().enumerate() {
            local[i] = l;
        }
        if (0..g).any(|i| local[i] == usize::MAX) {
            return Err("a ground state off the sector".into());
        }
        let d = m * m;
        let mut places = Vec::new();
        for &x in &ublocks {
            for &y in &ublocks {
                if member[x * nbl + y] {
                    for la in 0..blocks[x].len() {
                        for lb in 0..blocks[y].len() {
                            places.push((base[x] + la) * m + base[y] + lb);
                        }
                    }
                }
            }
        }
        let mut rank = vec![usize::MAX; d];
        for (k, &pl) in places.iter().enumerate() {
            rank[pl] = k;
        }
        let rr: Vec<(usize, usize)> = (0..g).flat_map(|i| (0..g).map(move |l| (i, l))).filter(|&(i, l)| member[block_of[i] * nbl + block_of[l]]).collect();
        let made: std::rc::Rc<Structure> = std::rc::Rc::new((block_of, member, ublocks, states, base, m, local, places, rank, rr));
        SEC_COUNTS.with(|k| { let (a, b) = k.get(); k.set((a + 1, b)); });
        if !nocache {
            sig_of(&views, &made.0, nbl, sig);
            *cache = Some(SecCache { blocks: blocks.to_vec(), n, g, sig: sig.clone(), made: std::rc::Rc::clone(&made) });
        }
        Ok(made)
    })
}

/// LIMIT-M3 (decision 2): the counted complex multiply-adds the cell's second order would have added to the
/// first-order nodes made since the last `ord2_would_take` (f64 bits).
static ORD2_WOULD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// LIMIT-M3 (decision 2): the second order's would-be count since the last take (`ORD2_WOULD`), reset to nought.
pub(crate) fn ord2_would_take() -> f64 {
    f64::from_bits(ORD2_WOULD.swap(0, std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// LIMIT-K round 4: the node's largest 𝒮 solve error (the product's `Slow::solve_error`), read after `build_with`.
    pub(crate) static SOLVE_ERR: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    /// LIMIT-K round 6 (item 4): a candidate's node, made without the reference's ground refinement (the product's).
    pub(crate) static NO_REFINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// LIMIT-K round 6: the prototype's scan keeps C_F (its sufficiency reads it) without an environment read a node.
    pub(crate) static KEEP_CF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The fold map's last ratio of successive changes where it was iterated (ZLC_MAPS), else 0.
    pub(crate) static MAP_RATIO: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// A solve of 𝒮 on the node's block (the product's `riccati::solve_s`): Y with
/// (μ_f − μ_s)·Y + (B·C_F·Y)_F − X·(B·C_F·Y)_S − Y·Z_S = rhs, by the product's fixed point (closed-form first iterate
/// rhs ⊘ den, at least two steps, Anderson from the third); the value Y_{k+1} and R_S = (B·C_F·Y_{k+1})_S.
struct Solver<'a> {
    x: &'a Mat,
    z_s: &'a Mat,
    c_f: &'a Mat,
    den: &'a [C64],
    wg: &'a Mat,
    wgh: &'a Mat,
    rr: &'a [(usize, usize)],
    /// LIMIT-M7 (ZLC_M7LT): conj(W_g) where `land_t` lands.
    wgc: &'a Mat,
    p: &'a [usize],
    q: &'a [usize],
    g: usize,
    m: usize,
    dim: usize,
}

impl Solver<'_> {
    /// (Y, R_S, counted multiply-adds, steps).
    fn solve(&self, rhs: &Mat, sc: &mut Scratch) -> Result<(Mat, Mat, f64, usize), String> {
        let (qn, s, d) = (self.q.len(), self.p.len(), self.m * self.m);
        let mut cm = 0.0;
        let mut first = ws::take_buf(rhs.data.len());
        first.extend(rhs.data.iter().zip(self.den).map(|(a, r)| *a * *r));
        let mut work = motion_core::Work::default();
        let Scratch { gcat, tcat, tstack, sy, su, sl, sns, snf, sxn, syz, .. } = sc;
        let mut per = 0.0;
        let jacobi = |y: &[C64]| -> (Vec<C64>, (), motion_core::Work) {
            let mut t7 = Instant::now();
            shape(sy, qn, s);
            sy.data.copy_from_slice(y);
            m7t(12, &mut t7);
            Mat::mul_into(self.c_f, sy, su);
            m7t(13, &mut t7);
            let lt = m7lt();
            let c = land_by(lt, self.wg, self.wgh, self.wgc, su, self.rr, self.g, self.m, gcat, tcat, tstack, sl);
            m7t(14, &mut t7);
            shape(sns, s, s);
            shape(snf, qn, s);
            for (i, &pl) in self.p.iter().enumerate() {
                let (b0, stp) = lrun(lt, pl, self.m, s);
                for j in 0..s {
                    sns.data[i * s + j] = sl.data[b0 + j * stp];
                }
            }
            for (fi, &pl) in self.q.iter().enumerate() {
                let (b0, stp) = lrun(lt, pl, self.m, s);
                for j in 0..s {
                    snf.data[fi * s + j] = sl.data[b0 + j * stp];
                }
            }
            m7t(15, &mut t7);
            Mat::mul_into(self.x, sns, sxn);
            m7t(16, &mut t7);
            Mat::mul_into(sy, self.z_s, syz);
            m7t(17, &mut t7);
            per = (self.rr.len() * qn * s) as f64 + c + 2.0 * (qn * s * s) as f64;
            let mut next = ws::take_buf(qn * s);
            next.extend((0..qn * s).map(|k| (rhs.data[k] - (snf.data[k] - sxn.data[k] - syz.data[k])) * self.den[k]));
            m7t(18, &mut t7);
            (next, (), motion_core::Work::default())
        };
        let mut t7 = Instant::now();
        let it = if m7and() { motion_model::riccati::iterate::fixed_point_m7(first, self.dim, 2, &mut work, jacobi) } else { motion_model::riccati::iterate::fixed_point(first, self.dim, 2, &mut work, jacobi) }.ok_or("a solve of S did not converge")?;
        m7t(19, &mut t7);
        // g was called steps − 1 times (the first iterate is closed form).
        cm += per * (it.steps - 1) as f64;
        // The solve's error as the product's `solve_s` reads it: after_last(change/|Y|, ratio).
        let fro = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let size = fro(&it.next);
        let err = if size > 0.0 { motion_model::riccati::iterate::after_last(it.relative * fro(&it.x) / size, it.ratio) } else { 0.0 };
        SOLVE_ERR.with(|e| e.set(e.get().max(err)));
        ws::give_buf(it.x);
        let y = Mat { rows: qn, cols: s, data: it.next };
        Mat::mul_into(self.c_f, &y, su);
        let lt = m7lt();
        cm += (self.rr.len() * qn * s) as f64 + land_by(lt, self.wg, self.wgh, self.wgc, su, self.rr, self.g, self.m, gcat, tcat, tstack, sl);
        let mut r_s = ws::zeros(s, s).into_mat();
        for (i, &pl) in self.p.iter().enumerate() {
            let (b0, stp) = lrun(lt, pl, self.m, s);
            for j in 0..s {
                r_s.data[i * s + j] = sl.data[b0 + j * stp];
            }
        }
        Ok((y, r_s, cm, it.steps))
    }
}

/// mᵀ.
// LIMIT-K round 6 (item 2): the research switches read once (an environment read takes the process's lock and
// allocates; the kernel read six a node).
static KCBLK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static KCROWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static KKEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
fn envf(c: &std::sync::OnceLock<bool>, name: &str) -> bool {
    *c.get_or_init(|| std::env::var(name).is_ok())
}
/// LIMIT-M7 (ZLC_M7MAPS): the prototype's least number of maps set by the fold's account -- from the least at which the
/// two-level estimate stands (3: X₁ closed form, X₂ the plain map that reads ĉ, Anderson from the third), one more
/// each time e_fold decides a verdict (`select.rs`); per round whether a node stopped at the least.
pub(crate) fn m7maps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_M7MAPS").is_ok() && std::env::var("ZLC_XLEVEL").is_err())
}
/// The least now; 0 before the first read, which takes ZLC_M7MAPS's value where it is a number (a test of the way out
/// from fewer), else 3.
static M7_LEAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn m7_least() -> usize {
    let v = M7_LEAST.load(std::sync::atomic::Ordering::Relaxed);
    if v > 0 {
        return v;
    }
    let start = std::env::var("ZLC_M7MAPS").ok().and_then(|x| x.parse::<usize>().ok()).filter(|&k| k >= 2).unwrap_or(3);
    let _ = M7_LEAST.compare_exchange(0, start, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed);
    M7_LEAST.load(std::sync::atomic::Ordering::Relaxed)
}
static M7_AT_LEAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (the least number of maps now, whether a node's map stopped at it since the last call); clears the latter.
pub(crate) fn m7maps_state() -> (usize, bool) {
    (m7_least(), M7_AT_LEAST.swap(false, std::sync::atomic::Ordering::Relaxed))
}
pub(crate) fn m7maps_more() {
    m7_least();
    M7_LEAST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// ZLC_MAPS without ZLC_XLEVEL: the least number of maps.
fn maps_least() -> Option<usize> {
    if m7maps() {
        return Some(m7_least());
    }
    static M: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    // LIMIT-M6 (research, ZLC_M6MAPS=k): the prototype's least number of maps k, apart from the product's ZLC_MAPS
    // (which the product's own fold_slow reads too); unset: as ZLC_MAPS.
    *M.get_or_init(|| match (std::env::var("ZLC_M6MAPS").ok().and_then(|v| v.parse().ok()), std::env::var("ZLC_MAPS"), std::env::var("ZLC_XLEVEL")) {
        (Some(k), _, Err(_)) => Some(k),
        (None, Ok(least), Err(_)) => Some(least.parse().unwrap_or(2)),
        _ => None,
    })
}

/// `transpose` on the thread's resident storage (ZLC_K7WS).
fn ws_transpose(m: &Mat) -> WMat {
    let mut out = ws::zeros(m.cols, m.rows);
    for i in 0..m.rows {
        for j in 0..m.cols {
            out.data[j * m.rows + i] = m.data[i * m.cols + j];
        }
    }
    out
}

pub(crate) fn transpose(m: &Mat) -> Mat {
    let mut out = Mat::zeros(m.cols, m.rows);
    for i in 0..m.rows {
        for j in 0..m.cols {
            out.data[j * m.rows + i] = m.data[i * m.cols + j];
        }
    }
    out
}

impl KNode {
    /// LIMIT-K round 7 (item 1, ZLC_K7WS): what the prototype's scan reads no more, back to this thread's storage.
    pub(crate) fn give_unread(&mut self, cand: bool) {
        for m in [&mut self.y, &mut self.dy, &mut self.c_s, &mut self.kmat] {
            super::ws::give(std::mem::take(m));
        }
        if !cand {
            super::ws::give(std::mem::take(&mut self.c_f));
            super::ws::give(std::mem::take(&mut self.wg));
        }
        if let Some(k) = self.kf.take() {
            for m in k {
                super::ws::give(m);
            }
        }
        super::ws::give(std::mem::take(&mut self.lab.decay));
        for o in [self.lab.force.take(), self.lab.diffusion.take()].into_iter().flatten() {
            for m in o {
                super::ws::give(m);
            }
        }
    }

    /// LIMIT-K round 7 (item 1, ZLC_K7WS): every matrix back to this thread's storage.
    pub(crate) fn give_back(&mut self) {
        self.give_unread(false);
        for m in [&mut self.v, &mut self.w, &mut self.x, &mut self.dx, &mut self.lambda, &mut self.xdot, &mut self.x1, &mut self.lambda_lag, &mut self.ltilde1, &mut self.xddot, &mut self.ltilde2, &mut self.bscf] {
            super::ws::give(std::mem::take(m));
        }
    }
}

impl KNode {
    /// What a walk does not read let go: ΔX, the dual, C_S, C_F, W_g, the jumps, Ẋ and Λ̃₁ (kept with ZLC_KINTERP).
    pub(crate) fn slim(&mut self) {
        for m in [&mut self.dx, &mut self.y, &mut self.dy, &mut self.c_s, &mut self.wg, &mut self.c_f] {
            *m = Mat::default();
        }
        if !super::walk::interp() {
            self.xdot = Mat::default();
            self.ltilde1 = Mat::default();
        }
        self.lab.jumps = Vec::new();
        self.mu_f = Vec::new();
        self.places = Vec::new();
    }

    /// The bytes held (matrices and vectors; the struct's own words not counted).
    pub(crate) fn bytes(&self) -> usize {
        let m = |x: &Mat| 16 * x.data.len();
        let o = |x: &Option<[Mat; 3]>| x.as_ref().map_or(0, |a| a.iter().map(m).sum());
        let mats = [&self.v, &self.w, &self.x, &self.dx, &self.lambda, &self.y, &self.dy, &self.c_s, &self.wg, &self.c_f, &self.xdot, &self.x1, &self.lambda_lag, &self.ltilde1].iter().map(|x| m(x)).sum::<usize>();
        let lab = m(&self.lab.decay) + o(&self.lab.force) + o(&self.lab.diffusion) + o(&self.lab.fast) + self.lab.jumps.iter().map(|j| 16 * (j.at.len() + j.value.len() + j.gradient.iter().map(|g| g.len()).sum::<usize>())).sum::<usize>();
        let vecs = 8 * (self.states.len() + self.local.len() + self.p.len() + self.q.len() + self.places.len()) + 16 * (self.nu.len() + self.mu_s.len() + self.mu_f.len());
        mats + lab + o(&self.kf) + vecs + m(&self.bscf) + self.suff.as_ref().map_or(0, |e| m(&e.0) + m(&e.1))
    }
}

impl KNode {
    /// (B·C_F·u)_S for a fast vector u (q): the sufficiency's rate part (the product's B_S·C_F·ΔX̃ρ_P). Needs C_F and
    /// W_g kept (ZLC_KPROTO). Returns (s, counted multiply-adds).
    pub(crate) fn bs_cf(&self, u: &[C64]) -> (Vec<C64>, f64) {
        let (m, g) = (self.m, self.wg.cols);
        let (cu, _) = self.c_f.apply(u);
        let col = Mat { rows: cu.len(), cols: 1, data: cu };
        let (mut a, mut b, mut c, mut out) = (Mat::default(), Mat::default(), Mat::default(), Mat::default());
        let cm = land(&self.wg, &self.wg.adjoint(), &col, &self.rr, g, m, &mut a, &mut b, &mut c, &mut out);
        (self.p.iter().map(|&pl| out.data[pl]).collect(), cm + (self.c_f.rows * self.c_f.cols) as f64)
    }
}

impl KNode {
    /// The landing's excess photons n_opt per unit trace (the product's `Landing::at`) of a lab density `rho` (n × n)
    /// on this node: w = W·ρ·W†, ρ_P = (I − Y·X)⁻¹(w_P − Y·w_Q), b = w_Q − X·ρ_P, u = −Λ_F⁻¹·b by Woodbury
    /// (Λ_F = diag μ_F + B_F·V₁, K = I + V₁·D⁻¹·B_F), n = Σ_i (C·[Y·u; u])_(ii) / tr ρ. Needs the node unslimmed with
    /// K_f made. Returns (n, counted multiply-adds).
    pub(crate) fn landing(&self, rho: &Mat) -> (f64, f64) {
        let (m, s, qn, r, g) = (self.m, self.p.len(), self.q.len(), self.rr.len(), self.wg.cols);
        let mut rb = Mat::zeros(m, m);
        for a in 0..m {
            for b in 0..m {
                rb.data[a * m + b] = rho.data[self.states[a] * self.n + self.states[b]];
            }
        }
        let (t1, _) = Mat::mul(&self.w, &rb);
        let (wf, _) = Mat::mul(&t1, &self.w.adjoint());
        let wp: Vec<C64> = self.p.iter().map(|&pl| wf.data[pl]).collect();
        let wq: Vec<C64> = self.q.iter().map(|&pl| wf.data[pl]).collect();
        let (yx, _) = Mat::mul(&self.y, &self.x);
        let mut mm = Mat::identity(s);
        mm.add_scaled(-C64::ONE, &yx);
        let (yw, _) = self.y.apply(&wq);
        let rhs = Mat { rows: s, cols: 1, data: wp.iter().zip(&yw).map(|(a, b)| *a - *b).collect() };
        let (lu, _) = Lu::factor(&mm).expect("I - YX");
        let (rp, _) = lu.solve(&rhs);
        let (xr, _) = self.x.apply(&rp.data);
        let z: Vec<C64> = wq.iter().zip(&xr).zip(&self.mu_f).map(|((a, c), mu)| -(*a - *c) / *mu).collect();
        let (cfz, _) = self.c_f.apply(&z);
        let (yz, _) = self.y.apply(&z);
        let (csyz, _) = self.c_s.apply(&yz);
        let v1z: Vec<C64> = cfz.iter().zip(&csyz).map(|(a, b)| *a + *b).collect();
        let (klu, _) = Lu::factor(&self.kmat).expect("K");
        let (kz, _) = klu.solve(&Mat { rows: r, cols: 1, data: v1z });
        let mut gm = Mat::zeros(g, g);
        for (rho_i, &(i, l)) in self.rr.iter().enumerate() {
            gm.data[i * g + l] = kz.data[rho_i];
        }
        let (t2, _) = Mat::mul(&self.wg, &gm);
        let (landed, _) = Mat::mul(&t2, &self.wg.adjoint());
        let u: Vec<C64> = self.q.iter().enumerate().map(|(fi, &pl)| z[fi] - landed.data[pl] / self.mu_f[fi]).collect();
        let (yu, _) = self.y.apply(&u);
        let mut excess = C64::ZERO;
        for (row, &(i, l)) in self.rr.iter().enumerate() {
            if i != l {
                continue;
            }
            for j in 0..s {
                excess += self.c_s.data[row * s + j] * yu[j];
            }
            for fi in 0..qn {
                excess += self.c_f.data[row * qn + fi] * u[fi];
            }
        }
        let tr: f64 = (0..self.n).map(|i| rho.data[i * self.n + i].re).sum();
        let cm = 2.0 * (m * m * m) as f64 + (s * qn * s) as f64 + 2.0 * (s * qn) as f64 + (s * s * s) as f64 / 3.0 + (qn * s) as f64 + (r * qn + s * qn + r * s) as f64 + (r * r * r) as f64 / 3.0 + (m * g * g + m * g * m) as f64 + (s * qn) as f64 + (g * (s + qn)) as f64;
        (excess.re / tr, cm)
    }
}
