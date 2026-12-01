//! A path node as the scan holds it (spec `16_refold_paths.md` §9.3, §9.4, §9.7): `Site::make` is F3–F13, F1 and F2
//! done before (the point node and `riccati::Rates`). The slow block on P: the block decomposition and the sector (F3,
//! F4), the fold (F5), L̂̇ and L̂̈ (F6, F7), the five 𝒮 solves of the adiabatic orders (F8), the node check (F9), the
//! dual where a start or a landing reads it (F10), the three variants' cells (F11), the whole sector where the node
//! does not separate or its slow cells cost more (F12); what the scan does not read is let go here (F13: `Site`
//! holds only §9.7's list).

use super::cell::{cells, cells_on, Cell};
use super::lab::{self, Lab};
use super::parts::{sub, sum};
use motion_atom::GROUND;
use motion_core::{Mat, Vec3, Work, C64};
use motion_model::riccati::{self, DerivOp, Dual, Fold, Rates, Sector};
use motion_model::{decompose, refine_ground, BlockEig, Making as NodeMaking, Node};

/// A step's mark of the live heap (`crate::memory`: the tests' measurement with the `prof` feature); nothing otherwise.
macro_rules! mark {
    ($name:expr) => {
        #[cfg(all(test, feature = "prof"))]
        crate::memory::mark($name);
    };
}

/// The variants (spec §9.4), in the scan's fixed order.
pub(crate) const V: usize = 0;
pub(crate) const A: usize = 1;
pub(crate) const N: usize = 2;
pub(crate) const V2: usize = 3;
pub(crate) const V4: usize = 4;
pub(crate) const VF: usize = 5;
pub(crate) const VARIANTS: usize = 6;

/// A variant's node stride (spec §9.4).
pub(crate) fn stride(v: usize) -> usize {
    match v {
        V2 => 2,
        V4 => 4,
        _ => 1,
    }
}

/// A variant's sub-steps a half cell, V's being `base` (doubled while e_steps asks, §9.5).
pub(crate) fn substeps(v: usize, base: usize) -> usize {
    // The sub-step as long as V's in every variant (the coordinator's ruling of 2026-11-25 on §9.4): V₂'s and V₄'s
    // half cells are 2 and 4 times V's, so 2 and 4 sub-steps; V_F twice V's. e_nodes then reads the node spacing
    // alone, e_steps the sub-steps alone.
    base * match v {
        V2 | VF => 2,
        V4 => 4,
        _ => 1,
    }
}

/// A variant's cell and lift: 0 V's (Λ_Z², X̃ + … + X¹ + Z²), 1 A's (Λ_lag, without Z²), 2 N's (Λ_k, without X¹).
pub(crate) fn order_of(v: usize) -> usize {
    match v {
        A => 1,
        N => 2,
        _ => 0,
    }
}

/// What a model's nodes are made with: its blocks, the reference's ground counts per block (the refinement, `13_node.md`
/// §6; none for a candidate), ħ/m, and the shown rows' states: P's (the node's states, in order) and Q's (the lift's
/// rows, `FoldPlan::q`).
pub(crate) struct Making<'a> {
    pub blocks: &'a [Vec<usize>],
    pub ground: Option<Vec<usize>>,
    pub hbar_over_mass: f64,
    pub p_states: &'a [usize],
    pub q_states: &'a [usize],
}

/// The making of a scanned node (spec 16 §9.9): every variant reads its rows there (the lift) and the value variant its
/// force and D_loc for the temperature (the probes).
pub(crate) const READ: NodeMaking = NodeMaking { lift: true, probes: motion_model::Probing::ALL };

/// The making of a node nothing reads on (the cut's pre-scan, a rescan's bridge, a landing made again): no lift, no
/// probes.
pub(crate) const BARE: NodeMaking = NodeMaking { lift: false, probes: motion_model::Probing::NONE };

/// The shown rows' lift (32 × n): P's state p its own row e_p, Q's state q the node's lift row (`Node::lift`, n_Q × n),
/// none where the node holds no lift. Work: none counted (copies).
fn shown_lift(node: &Node, making: &Making<'_>) -> Mat {
    let n = node.dimension();
    let mut lift = Mat::zeros(motion_atom::STATES, n);
    for (p, &s) in making.p_states.iter().enumerate() {
        lift[(s, p)] = C64::ONE;
    }
    if let Some((l, _)) = node.lift() {
        for (q, &s) in making.q_states.iter().enumerate().take(l.len() / n.max(1)) {
            for p in 0..n {
                lift[(s, p)] = l[q * n + p];
            }
        }
    }
    lift
}

/// The slow block of a node on P (spec §9.7's list).
pub(crate) struct Slow {
    /// X̃, Λ_k, ΔX̃, c_k, q̂, B_S, C_S, C_F, P (slimmed: den and Z_S gone).
    pub fold: Fold,
    pub q: Vec<usize>,
    /// Ẋ, Ẍ, X¹, Z² (q × s).
    pub x_dot: Mat,
    pub x_ddot: Mat,
    pub x1: Mat,
    pub z2: Mat,
    /// The node's largest 𝒮 solve error (§3.3).
    pub solve_error: f64,
    /// τ_mem of Λ_k (its one decomposition, F9), 1/ν_min of the sufficiency.
    pub memory: f64,
    /// The three variants' cells: V (Λ_Z²), A (Λ_lag), N (Λ_k).
    pub cells: [Cell; 3],
    /// LIMIT-Y2 (ZLC_YSMALL): the sufficiency's two row maps made at the node (rows of the instantaneous part and of
    /// the rate, 32 × s each), where ΔX̃, B_S, C_S, C_F are let go.
    pub suff: Option<(Mat, Mat)>,
}

impl Slow {
    /// P's places.
    pub(crate) fn p(&self) -> &[usize] {
        &self.fold.p
    }

    /// The lift Z(δ) = X̃ + δẊ + ½δ²Ẍ (+ X¹ (+ Z²)) of the order o (0 V, 1 A, 2 N) at the offset δ (spec §9.4). Work:
    /// q·s per term, counted.
    pub(crate) fn lift(&self, o: usize, delta: f64, work: &mut Work) -> Mat {
        let mut z = self.fold.x.clone();
        // LIMIT-Y2 (ZLC_YSMALL): an order let go (empty) is the frozen node's nought.
        let held = |m: &Mat| !m.data.is_empty();
        if delta != 0.0 && !crate::study::kafrozen() {
            if held(&self.x_dot) {
                *work += z.add_scaled(C64::real(delta), &self.x_dot);
            }
            if held(&self.x_ddot) && !crate::study::kano2() {
                *work += z.add_scaled(C64::real(0.5 * delta * delta), &self.x_ddot);
            }
        }
        if o <= 1 && held(&self.x1) {
            *work += z.add_scaled(C64::ONE, &self.x1);
        }
        if o == 0 && held(&self.z2) && !crate::study::m2noz2() {
            *work += z.add_scaled(C64::ONE, &self.z2);
        }
        z
    }
}

/// What a node is advanced on: its slow block, or the whole sector's one cell (F12).
pub(crate) enum Kind {
    Slow(Box<Slow>),
    Whole(Cell),
}

/// A node as the scan holds it (spec §9.7).
pub(crate) struct Site {
    pub t: f64,
    pub r: Vec3,
    pub kappa: Vec3,
    pub v: Vec3,
    pub eig: BlockEig,
    pub sector: Sector,
    /// The readings' operators (L_c, F_tot, D_loc) and the shown rows' lift (`Node::lift`).
    pub lab: Lab,
    pub lift: Mat,
    pub kind: Kind,
    /// Whether the node separated (F9): a start may stand here, on the whole sector too where its slow cells cost more.
    pub sep: bool,
    /// The dual at a start or a landing node (F10, or made later where a start moves here, §3.4 补做).
    pub dual: Option<Dual>,
    /// LIMIT-Y2 (ZLC_YALL with ZLC_YPRE): V's stretch to the next node made with the nodes (U_out, T, U_out's rounding),
    /// its stretch in from the node before (U_in, its rounding), and the record's force covectors -- what V's walk
    /// reads, the same products on the same inputs.
    pub pre_v: Option<(Mat, Mat, f64)>,
    pub pre_in: Option<(Mat, f64)>,
    pub pre_force: Option<[Vec<C64>; 3]>,
    /// LIMIT-Y7 (ZLC_Y7=nodegap, brought from the Y7 line by LIMIT-M5): the node separates on no cut above P either --
    /// walked on the whole sector itself, its node check not a reason to grow the path's P.
    pub y7_nogap: bool,
}

impl Site {
    /// LIMIT-Y2 research (ZLC_YSIZE): the bytes the Site holds, by part.
    pub(crate) fn study_bytes(&self) -> Vec<(&'static str, usize)> {
        let m = |x: &Mat| 16 * x.data.len();
        let (c, basis, mu) = self.sector.study_bytes();
        let eig: usize = self.eig.eig.eigs.iter().map(|e| m(&e.right) + m(&e.left) + 24 * e.values.len()).sum();
        let lab = &self.lab;
        let ops = |o: &Option<[Mat; 3]>| o.as_ref().map_or(0, |a| a.iter().map(m).sum());
        let jumps: usize = lab.jumps.iter().map(|j| 16 * (j.at.len() + j.value.len() + j.gradient.iter().map(|g| g.len()).sum::<usize>())).sum();
        let mut out = vec![("sector C", c), ("dressed basis", basis), ("mu", mu), ("block eig", eig), ("lab F_tot", ops(&lab.force)), ("lab D_loc", ops(&lab.diffusion)), ("lab K_f", ops(&lab.fast)), ("lab decay", m(&lab.decay)), ("lab jumps", jumps), ("shown lift", m(&self.lift))];
        match &self.kind {
            Kind::Slow(s) => {
                let (x, dx, bc, rest) = s.fold.study_bytes();
                out.extend([("fold X", x), ("fold dX", dx), ("fold B_S C_S C_F", bc), ("fold rest", rest), ("orders (zero)", m(&s.x_dot) + m(&s.x_ddot) + m(&s.x1) + m(&s.z2)), ("cells", s.cells.iter().map(|c| c.study_bytes()).sum()), ("suff maps", s.suff.as_ref().map_or(0, |(a, b)| m(a) + m(b)))]);
            }
            Kind::Whole(c) => out.push(("whole cell", c.study_bytes())),
        }
        if let Some(d) = &self.dual {
            out.push(("dual Y", m(&d.y)));
        }
        out
    }

    /// Whether the node is separated (F9).
    pub(crate) fn separated(&self) -> bool {
        self.sep
    }

    /// LIMIT-Y7 (ZLC_Y7=nodegap): whether no cut above P separates the node (`y7_nogap`).
    pub(crate) fn y7_nogap(&self) -> bool {
        self.y7_nogap
    }

    /// Whether the node is advanced on its slow block (its fold at hand: a landing reads it).
    pub(crate) fn slow(&self) -> bool {
        matches!(self.kind, Kind::Slow(_))
    }

    /// F3–F13 (spec §9.3) of the node with its Rates `at` and its neighbours' (none at a path's end), the slow set of
    /// the `k` ground-like pairs of least |μ| (none where `whole`), the dual where `dual_wanted`. Guarantee: a
    /// separated node on P with its three cells, or the whole sector's cell (where it does not separate and P cannot
    /// grow, or where its slow cells cost more); none where it does not separate and P can still grow (`can_grow`: the
    /// cut is then not usable, §4.5, and P grows from the window's entry, §9.10, the coordinator's ruling of
    /// 2026-11-25 on §9.3 -- no whole sector's cell is paid for first). Err where the node does not decompose or even
    /// the whole sector's cell cannot be made. Work: every part's, counted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn make(node: &Node, lo: Option<&Rates>, at: &Rates, hi: Option<&Rates>, making: &Making<'_>, k: usize, whole: bool, dual_wanted: bool, can_grow: bool) -> Result<(Option<Site>, Work), String> {
        #[allow(unused_mut)]
        let mut y7_nogap = false;
        let t = at.t;
        let mut work = Work::default();
        let __t = crate::study::T::new();
        // F3, F4.
        let n = node.dimension();
        let (g0, _) = motion_model::riccati::generator_at(node, t);
        work += Work(motion_core::COMPLEX * (node.beats().len() * n * n) as f64);
        let (mut eig, w) = decompose(&g0, making.blocks).map_err(|e| format!("the block decomposition did not converge ({e:?})"))?;
        work += w;
        if let Some(ground) = &making.ground {
            work += refine_ground(&mut eig, &g0, ground).map_err(|e| format!("the ground refinement did not converge ({e:?})"))?;
        }
        __t.add("F3 decompose+refine", work.0);
        let __t = crate::study::T::new();
        let (sector, w) = Sector::of(node, &eig, t)?;
        work += w;
        __t.add("F4 sector C", w.0);
        if std::env::var("ZLC_DIMS").is_ok() && making.ground.is_some() {
            static ONCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if ONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2 {
                let p = slow_set(&sector, k);
                let blocks: Vec<usize> = making.blocks.iter().map(|b| b.len()).collect();
                eprintln!("DIMS n {} sector d {} slow s {} beats {} channels {} blocks {:?}", n, sector.dimension, p.len(), node.beats().len(), node.channels().len(), blocks);
            }
        }
        if std::env::var("ZLC_BEATDIAG").is_ok() && making.ground.is_some() && !whole {
            static NB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let beats: Vec<f64> = node.beats().iter().map(|b| b.value.abs()).filter(|&v| v > 0.0).collect();
            if !beats.is_empty() && NB.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 150 == 0 {
                let om = beats.iter().copied().fold(f64::INFINITY, f64::min);
                let period = 2.0 * std::f64::consts::PI / om;
                let mut evs: Vec<Vec<C64>> = Vec::new();
                for j in 0..8 {
                    let tj = t + period * j as f64 / 8.0;
                    let (gj, _) = motion_model::riccati::generator_at(node, tj);
                    let Ok((mut ej, _)) = decompose(&gj, making.blocks) else { break };
                    if let Some(ground) = &making.ground {
                        let _ = refine_ground(&mut ej, &gj, ground);
                    }
                    let Ok((sj, _)) = Sector::of(node, &ej, tj) else { break };
                    let pj = slow_set(&sj, k);
                    let Ok((fj, _)) = riccati::fold_slow(&sj, &pj) else { break };
                    let Ok((e, _)) = motion_core::eig(&fj.lambda) else { break };
                    let mut v = e.values.clone();
                    if let Some(first) = evs.first() {
                        // Matched to phase 0's eigenvalues, nearest first (no reordering artefact).
                        let first: &Vec<C64> = first;
                        let mut taken = vec![false; v.len()];
                        let mut m = vec![C64::ZERO; first.len()];
                        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
                        for (i, a) in first.iter().enumerate() { for (j, b) in v.iter().enumerate() { pairs.push(((*a - *b).norm_sqr(), i, j)); } }
                        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
                        let mut done = vec![false; first.len()];
                        for (_, i, j) in pairs { if !done[i] && !taken[j] { done[i] = true; taken[j] = true; m[i] = v[j]; } }
                        v = m;
                    } else {
                        v.sort_by(|a, b| a.re.total_cmp(&b.re));
                    }
                    evs.push(v);
                }
                if evs.len() == 8 {
                    let s = evs[0].len();
                    let mean: Vec<C64> = (0..s).map(|i| evs.iter().map(|v| v[i]).fold(C64::ZERO, |a, b| a + b).scale(1.0 / 8.0)).collect();
                    let dev = (0..s).map(|i| evs.iter().map(|v| (v[i] - mean[i]).norm_sqr().sqrt()).fold(0.0f64, f64::max)).collect::<Vec<f64>>();
                    let slowest = mean.iter().map(|z| z.re).filter(|&r| r < -1e-9).fold(f64::NEG_INFINITY, f64::max);
                    let maxdev = dev.iter().copied().fold(0.0f64, f64::max);
                    let maxabs = mean.iter().map(|z| z.norm_sqr().sqrt()).fold(0.0f64, f64::max);
                    eprintln!("BEATDIAG t {t:.2} beat {om:.3} rad/us period {period:.3} us: slow eigenvalues' modulation over a period max {maxdev:.3e} (largest |lambda| {maxabs:.3e}, slowest decay {slowest:.3e}); modulation/beat {:.3e}; per eigenvalue (re of mean, dev): {:?}", maxdev / om, mean.iter().zip(&dev).take(6).map(|(m, d)| format!("{:.3e}/{:.2e}", m.re, d)).collect::<Vec<_>>());
                }
            }
        }
        if std::env::var("ZLC_GRATE").is_ok() && making.ground.is_some() {
            static PREV: std::sync::Mutex<Option<(f64, Mat, [f64; 3])>> = std::sync::Mutex::new(None);
            static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let mut prev = PREV.lock().unwrap();
            if let Some((tp, gp, rp)) = prev.as_ref() {
                let dt = t - tp;
                if dt > 0.0 && dt < 1.0 && COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                    let gnd = |a: usize| making.p_states[a] < motion_atom::GROUND;
                    let mut parts = [0.0f64; 4];
                    for a in 0..n { for c in 0..n {
                        let dv = (g0[(a, c)] - gp[(a, c)]).norm_sqr();
                        let i = match (a == c, gnd(a) && gnd(c), gnd(a) || gnd(c)) { (true, true, _) => 0, (true, false, _) => 1, (false, true, _) => 2, (false, false, true) => 3, _ => 1 };
                        parts[i] += dv;
                    } }
                    // The differential diagonal: each ground (and each excited) diagonal's change less its group's mean.
                    let gidx: Vec<usize> = (0..n).filter(|&a| gnd(a)).collect();
                    let mean_g = gidx.iter().map(|&a| (g0[(a, a)] - gp[(a, a)]).re).sum::<f64>() / gidx.len().max(1) as f64;
                    let diff_g = gidx.iter().map(|&a| ((g0[(a, a)] - gp[(a, a)]).re - mean_g).powi(2)).sum::<f64>().sqrt();
                    let f2: Vec<usize> = gidx.iter().copied().filter(|&a| making.p_states[a] >= 3).collect();
                    let mean_f2 = f2.iter().map(|&a| (g0[(a, a)] - gp[(a, a)]).re).sum::<f64>() / f2.len().max(1) as f64;
                    let diff_f2 = f2.iter().map(|&a| ((g0[(a, a)] - gp[(a, a)]).re - mean_f2).powi(2)).sum::<f64>().sqrt();
                    eprintln!("GRATE2 t {t:.3} dt {dt:.4}: ground diagonal common {:.3e} differential {:.3e}, within F=2 differential {:.3e} rad/µs² ", mean_g / dt, diff_g / dt, diff_f2 / dt);
                    let dr = ((node.r[0] - rp[0]).powi(2) + (node.r[1] - rp[1]).powi(2) + (node.r[2] - rp[2]).powi(2)).sqrt();
                    eprintln!("GRATE t {t:.3} dt {dt:.4} |dr| {dr:.3e} µm: |dG/dt| diag ground {:.3e}, diag excited {:.3e}, off ground-ground {:.3e}, ground-excited {:.3e} rad/µs²", parts[0].sqrt() / dt, parts[1].sqrt() / dt, parts[2].sqrt() / dt, parts[3].sqrt() / dt);
                }
            }
            *prev = Some((t, g0.clone(), node.r));
        }
        if std::env::var("ZLC_KCOMP").is_ok() && n == 8 {
            static KDONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !node.beats().iter().all(|b| b.value == 0.0) && !KDONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                crate::study_floq::kernel_compare(node);
            }
        }
        if std::env::var("ZLC_FLOQ").is_ok() {
            static FDONE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
            let maxn = std::env::var("ZLC_FLOQ_MAXN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
            let fresh = { let mut d = FDONE.lock().unwrap(); if d.contains(&n) || n > maxn { false } else { d.push(n); true } };
            if fresh {
                let gs: Vec<usize> = (0..n).filter(|&j| making.p_states[j] < motion_atom::GROUND).collect();
                let t0 = std::time::Instant::now();
                crate::study_floq::floquet_test(node, &gs);
                eprintln!("FLOQ n {n}: test took {:.1} s", t0.elapsed().as_secs_f64());
            }
        }
        if std::env::var("ZLC_TERMS").is_ok() {
            static DONE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
            let fresh = { let mut d = DONE.lock().unwrap(); if d.contains(&n) { false } else { d.push(n); true } };
            if fresh {
                // The interaction frame of the static diagonal: ω_a = Re Ĝ_0,aa (the levels and the diagonal light
                // shifts at this node). Every other element of every slot k oscillates there at ν = Ω_k − (ω_a − ω_b)
                // (the element's phase e^{−iνt}); the diagonal of a slot k ≠ 0 at Ω_k.
                let s0 = node.generator(0);
                let om: Vec<f64> = (0..n).map(|a| s0[a * n + a].re).collect();
                let names: Vec<String> = making.p_states.iter().map(|&i| format!("{i}")).collect();
                let mut rows: Vec<(f64, String)> = Vec::new();
                for (k, b) in node.beats().iter().enumerate() {
                    let gk = node.generator(k);
                    for a in 0..n { for c in 0..n {
                        let g = gk[a * n + c].norm_sqr().sqrt();
                        if g < 1e-9 { continue; }
                        if a == c && k == 0 { continue; }
                        let nu = if a == c { b.value } else { b.value - (om[a] - om[c]) };
                        let ratio = if nu.abs() > 0.0 { g / nu.abs() } else { f64::INFINITY };
                        let kind = |s: usize| if making.p_states[s] < motion_atom::GROUND { "g" } else { "e" };
                        rows.push((ratio, format!("slot {k} (Ω {:.3}) {}{}->{}{} g {g:.3e} ν {nu:.3e} g/|ν| {ratio:.3e}", b.value, kind(a), names[a], kind(c), names[c])));
                    } }
                }
                rows.sort_by(|x, y| y.0.total_cmp(&x.0));
                eprintln!("TERMS n {n} t {t:.3}: diagonal ω (Re Ĝ_0,aa) = {:?}", om.iter().map(|w| format!("{w:.3}")).collect::<Vec<_>>());
                for (_, r) in rows.iter().take(40) {
                    eprintln!("TERMS n {n}: {r}");
                }
                eprintln!("TERMS n {n}: {} elements in all", rows.len());
            }
        }
        if crate::study::noorders() && !whole && !(crate::study::direct() && making.ground.is_some()) {
            let p = slow_set(&sector, k);
            if p.len() < sector.dimension {
                let __t = crate::study::T::new();
                let (m, w) = slow_frozen(&sector, &p, dual_wanted);
                work += w;
                __t.add("G slow frozen (F5,F9,F10,F11)", w.0);
                if let Made::Slow(s, dual) = m {
                    let __t = crate::study::T::new();
                    let (mut lab, w) = lab::at(node, t);
                    if std::env::var("ZLC_YKF").is_ok() {
                        // LIMIT-Y2: K_f off the node's own fold.
                        lab::with_fast_reuse(&mut lab, node, t, making.blocks, &sector, &s.fold, dual.as_ref(), making.p_states.iter().any(|&s| s >= motion_atom::GROUND), making.p_states, making.hbar_over_mass);
                    } else {
                    lab::with_fast(&mut lab, node, t, making.blocks, making.p_states.iter().any(|&s| s >= motion_atom::GROUND), making.p_states, making.hbar_over_mass);
                    }
                    work += w;
                    __t.add("F13 lab", w.0);
                    let v = at.velocity;
                    let mut site = Site { t, r: node.r, kappa: node.kappa, v, eig, sector, lab, lift: shown_lift(node, making), kind: Kind::Slow(s), sep: true, dual, pre_v: None, pre_in: None, pre_force: None, y7_nogap };
                    if !dual_wanted && std::env::var("ZLC_YSMALL").is_ok() {
                        let __t = crate::study::T::new();
                        compact(&mut site);
                        __t.add("=YSMALL compact", 0.0);
                    }
                    return Ok((Some(site), work));
                }
                if can_grow {
                    return Ok((None, work));
                }
            }
        }
        if crate::study::direct() && making.ground.is_some() {
            // LIMIT-B prototype: the reference on its whole sector directly, frozen at the node.
            let __t = crate::study::T::new();
            let (b, w) = refill_landing(&sector, &eig, n);
            work += w;
            let cell = super::cell::direct_cell(sector.mu.clone(), b, sector.c.clone());
            __t.add("D direct B", w.0);
            let __t = crate::study::T::new();
            let (mut lab, w) = lab::at(node, t);
                    lab::with_fast(&mut lab, node, t, making.blocks, making.p_states.iter().any(|&s| s >= motion_atom::GROUND), making.p_states, making.hbar_over_mass);
            work += w;
            __t.add("F13 lab", w.0);
            let v = at.velocity;
            let site = Site { t, r: node.r, kappa: node.kappa, v, eig, sector, lab, lift: shown_lift(node, making), kind: Kind::Whole(cell), sep: true, dual: None, pre_v: None, pre_in: None, pre_force: None, y7_nogap };
            return Ok((Some(site), work));
        }
        mark!("F3-F4 sector");
        let __t = crate::study::T::new();
        let (op, w) = sector.derivative_op(at);
        work += w;
        __t.add("F6 L-dot op build", w.0);
        mark!("F6 L-dot op");
        let __t = crate::study::T::new();
        let op2 = if lo.is_some() || hi.is_some() {
            let (o, w) = sector.second_derivative_op(lo, at, hi)?;
            work += w;
            __t.add("F7 L-ddot op build", w.0);
            Some(o)
        } else {
            None
        };
        mark!("F7 L-ddot op");
        let mut made = Made::Unseparated;
        // L̂̇ and L̂̈, held only while read: `slow` lets them go at their last use (round 17) and hands them back where
        // it fails before; the whole sector's cell makes them again where they are gone (the same numbers).
        let mut ops = Some((op, op2));
        if !whole {
            let p = slow_set(&sector, k);
            if p.len() == sector.dimension {
                // P every place, Q empty: no fold, the whole sector itself (structure, not cost).
                made = Made::Dearer;
            } else {
                let (op, op2) = ops.take().expect("the operators");
                let __t = crate::study::T::new();
                let (m, back, w) = slow(&sector, op, op2, &p, dual_wanted);
                work += w;
                __t.add("=F5-F11 slow total", w.0);
                made = m;
                ops = back;
            }
        }
        let sep = !matches!(made, Made::Unseparated);
        if !sep && !whole && can_grow {
            if !crate::study::y7("nodegap") {
                return Ok((None, work));
            }
            // LIMIT-Y7 (ZLC_Y7=nodegap): P grows only where a larger P separates this node. The cuts above P at this
            // node alone, each folded and checked; the first that separates hands the node back (P grows from the
            // window's entry, as before); none: the node is walked on the whole sector itself (§4.5 item 5), its
            // check no reason to grow the path's P. (The Y7 line's code, zlc_v4_select paths/site.rs, as it stands.)
            let c = super::CutInputs::of_places(sector.pairs(), &sector.mu, &sector.ground_like);
            let mut above = k;
            let mut some = false;
            while let Some(k2) = super::slow_set::cut(&c.moduli, c.floor, c.gap, above) {
                let p2 = slow_set(&sector, k2);
                if p2.len() >= sector.dimension {
                    break;
                }
                let (op, op2) = match ops.take() {
                    Some(held) => held,
                    None => {
                        let (op, w) = sector.derivative_op(at);
                        work += w;
                        let op2 = if lo.is_some() || hi.is_some() {
                            let (o, w) = sector.second_derivative_op(lo, at, hi)?;
                            work += w;
                            Some(o)
                        } else {
                            None
                        };
                        (op, op2)
                    }
                };
                let (m, back, w) = slow(&sector, op, op2, &p2, dual_wanted);
                work += w;
                ops = back;
                if !matches!(m, Made::Unseparated) {
                    some = true;
                    break;
                }
                above = k2;
            }
            if some {
                return Ok((None, work));
            }
            y7_nogap = true;
        }
        // The whole sector's cell, its operators held or made again (the same numbers).
        let whole_of = |ops: &mut Option<(DerivOp, Option<DerivOp>)>, work: &mut Work| -> Result<Cell, String> {
            let (op, op2) = match ops.take() {
                Some(held) => held,
                None => {
                    let (op, w) = sector.derivative_op(at);
                    *work += w;
                    let op2 = if lo.is_some() || hi.is_some() {
                        let (o, w) = sector.second_derivative_op(lo, at, hi)?;
                        *work += w;
                        Some(o)
                    } else {
                        None
                    };
                    (op, op2)
                }
            };
            let (cell, w) = whole_cell(&sector, &eig, &op, op2.as_ref())?;
            *work += w;
            Ok(cell)
        };
        let __t = crate::study::T::new();
        let __w0 = work.0;
        let (kind, dual) = match made {
            Made::Slow(s, dual) => {
                // F11's cost (spec 16 l.128; the prototype's, impl-s paths.rs l.1658–1675): the slow cells' Taylor work of
                // one step to the node's half cells and their doubles (V's and the coarse variants' offsets), against
                // the whole sector's cell's decomposition and transforms; where it is more, against that cell made, its
                // own Taylor work beside. Not finite counts as more.
                let offsets: Vec<f64> = lo.iter().map(|l| 0.5 * (l.t - t)).chain(hi.iter().map(|h| 0.5 * (h.t - t))).flat_map(|b| [b, 2.0 * b]).collect();
                let taylor = |c: &Cell, work: &mut Work| offsets.iter().map(|&b| c.taylor_work(b, work)).fold(0.0, f64::max);
                let mut slow_work = 0.0f64;
                if !crate::study::notaylor() {
                    for c in &s.cells {
                        slow_work = slow_work.max(taylor(c, &mut work));
                    }
                }
                let d = sector.dimension;
                if slow_work <= Cell::whole_work(d) {
                    (Kind::Slow(s), dual)
                } else {
                    let cell = whole_of(&mut ops, &mut work)?;
                    let whole = Cell::whole_work(d) + taylor(&cell, &mut work);
                    if slow_work <= whole {
                        (Kind::Slow(s), dual)
                    } else {
                        (Kind::Whole(cell), None)
                    }
                }
            }
            Made::Unseparated | Made::Dearer => (Kind::Whole(whole_of(&mut ops, &mut work)?), None),
        };
        drop(ops);
        __t.add("F11b taylor check/whole", work.0 - __w0);
        mark!("slow block held");
        // The readings' operators, made last: kept by the Site, read by no step of F5–F12.
        let __t = crate::study::T::new();
        let (mut lab, w) = lab::at(node, t);
        match (&kind, std::env::var("ZLC_YKF").is_ok()) {
            // LIMIT-Y2: K_f off the node's own fold.
            (Kind::Slow(sl), true) => lab::with_fast_reuse(&mut lab, node, t, making.blocks, &sector, &sl.fold, dual.as_ref(), making.p_states.iter().any(|&s| s >= motion_atom::GROUND), making.p_states, making.hbar_over_mass),
            _ => lab::with_fast(&mut lab, node, t, making.blocks, making.p_states.iter().any(|&s| s >= motion_atom::GROUND), making.p_states, making.hbar_over_mass),
        }
        work += w;
        __t.add("F13 lab", w.0);
        mark!("lab");
        let v = at.velocity;
        let site = Site { t, r: node.r, kappa: node.kappa, v, eig, sector, lab, lift: shown_lift(node, making), kind, sep, dual, pre_v: None, pre_in: None, pre_force: None, y7_nogap };
        mark!("Site made");
        Ok((Some(site), work))
    }
}

/// The first k ground-like pairs by |μ| ascending (spec §4.3), ascending by place. Work: none counted.
pub(crate) fn slow_set(sector: &Sector, k: usize) -> Vec<usize> {
    let (order, _) = ground_order(&sector.mu, &sector.ground_like);
    let mut p: Vec<usize> = order[..k.min(order.len())].to_vec();
    p.sort_unstable();
    p
}

/// The ground-like places (of μ `mu`, ground-like where `ground_like`) sorted by |μ| ascending and their |μ|. Work:
/// none counted.
pub(crate) fn ground_order(mu: &[C64], ground_like: &[bool]) -> (Vec<usize>, Vec<f64>) {
    let abs: Vec<f64> = mu.iter().map(|m| m.abs()).collect();
    let mut order: Vec<usize> = (0..mu.len()).filter(|&i| ground_like[i]).collect();
    order.sort_by(|&a, &b| abs[a].total_cmp(&abs[b]).then(a.cmp(&b)));
    let moduli = order.iter().map(|&i| abs[i]).collect();
    (order, moduli)
}

/// The sector's bare ground pairs (i, j), i, j < g = min(`GROUND`, n), in (i, j) order, whose blocks' pair is a member
/// (the rows of C, `riccati::Sector::c`). Work: none counted.
pub(crate) fn ground_pairs(sector: &Sector, eig: &BlockEig) -> Vec<(usize, usize)> {
    let blocks = &eig.eig.blocks;
    let n: usize = blocks.iter().map(|b| b.len()).sum();
    let nb = blocks.len();
    let mut block_of_state = vec![0; n];
    let mut block_of_dressed = Vec::with_capacity(n);
    for (x, b) in blocks.iter().enumerate() {
        for &i in b {
            block_of_state[i] = x;
            block_of_dressed.push(x);
        }
    }
    let mut member = vec![false; nb * nb];
    for &(a, b) in sector.pairs() {
        member[block_of_dressed[a] * nb + block_of_dressed[b]] = true;
    }
    let g = GROUND.min(n);
    let mut out = Vec::new();
    for i in 0..g {
        for j in 0..g {
            if member[block_of_state[i] * nb + block_of_state[j]] {
                out.push((i, j));
            }
        }
    }
    out
}

/// B (d × r) dense: B_(ab),(ij) = (W·E_ij·W†)_ab, each column the embed of a ground pair's unit matrix. Work: r embeds.
pub(crate) fn refill_landing(sector: &Sector, eig: &BlockEig, n: usize) -> (Mat, Work) {
    let pairs = ground_pairs(sector, eig);
    let d = sector.dimension;
    let mut b = Mat::zeros(d, pairs.len());
    let mut work = Work::default();
    for (col, &(i, j)) in pairs.iter().enumerate() {
        let mut e = Mat::zeros(n, n);
        e[(i, j)] = C64::ONE;
        let (v, w) = sector.embed(&e);
        work += w;
        for (row, x) in v.into_iter().enumerate() {
            b[(row, col)] = x;
        }
    }
    (b, work)
}

/// The columns of [I; Z] (d × s) on the sector's places (Z none: [I; 0]).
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

/// [0; Z] (d × s).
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

/// a − b·c, written over the product's own buffer. Work: the product, counted.
fn minus_product(a: &Mat, b: &Mat, c: &Mat, work: &mut Work) -> Mat {
    let (mut bc, w) = Mat::mul(b, c);
    *work += w;
    for (y, x) in bc.data.iter_mut().zip(&a.data) {
        *y = *x - *y;
    }
    bc
}

/// ‖A‖_F.
fn frobenius(m: &Mat) -> f64 {
    m.data.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
}

/// α·A + β·B.
fn combine(alpha: f64, a: &Mat, beta: f64, b: &Mat) -> Mat {
    Mat { rows: a.rows, cols: a.cols, data: a.data.iter().zip(&b.data).map(|(x, y)| x.scale(alpha) + y.scale(beta)).collect() }
}

/// L̂̈·m, zero where the path gives none (a path of one node).
fn second(sector: &Sector, op2: Option<&DerivOp>, m: &Mat) -> (Mat, Work) {
    match op2 {
        Some(o) => o.apply(sector, m),
        None => (Mat::zeros(m.rows, m.cols), Work::default()),
    }
}

/// What F5–F11 made of a node.
enum Made {
    Slow(Box<Slow>, Option<Dual>),
    /// The map, a solve, the node check, the dual or a cell failed (§5).
    Unseparated,
    /// P every place, Q empty: no fold, the whole sector itself (structure; the cost's verdict is `Site::make`'s).
    Dearer,
}

/// F5–F11 on P (spec §5, §9.3), the operators L̂̇ (`op`) and L̂̈ (`op2`) taken and let go at their last use; they are
/// handed back where the node fails before it (none where they are gone). Every intermediate is let go at its last
/// use (round 17: the live heap of a reference node within a core's cache). Work: counted.
#[allow(clippy::type_complexity)]
fn slow(sector: &Sector, op: DerivOp, op2: Option<DerivOp>, p: &[usize], dual_wanted: bool) -> (Made, Option<(DerivOp, Option<DerivOp>)>, Work) {
    let mut work = Work::default();
    let d = sector.dimension;
    // F5.
    let __t = crate::study::T::new();
    let Ok((mut fold, w)) = riccati::fold_slow(sector, p) else { return (Made::Unseparated, Some((op, op2)), work) };
    work += w;
    __t.add("F5 fold", w.0);
    mark!("F5 fold");
    let q = fold.fast().to_vec();
    let s = p.len();
    // F8: the five solves (spec §9.3), their sep readings kept for F9.
    let mut seps: Vec<Option<f64>> = Vec::new();
    let mut solve_error: f64 = 0.0;
    // LIMIT-M4 (item 4, ZLC_M4SOLVEERR): a solve's error is booked where its solution enters the reading -- Ẋ and X¹
    // always (the first-order cell), Ẍ where the cell is second order (Λ̃₂, ½δ²Ẍ) or V carries Z² (Ẋ¹'s right-hand
    // side), Ẋ¹ and Z² where V carries Z²; before, all five whatever the format.
    let m4 = crate::study::m4solveerr();
    let (book_xdd, book_z2) = (!m4 || !crate::study::kano2() || !crate::study::m2noz2(), !m4 || !crate::study::m2noz2());
    let mut solve = |fold: &Fold, rhs: &Mat, scale: f64, work: &mut Work, book: bool| -> Option<riccati::Solved> {
        let __t = crate::study::T::new();
        let (solved, w) = riccati::solve_s(fold, rhs, scale).ok()?;
        *work += w;
        __t.add("F8 solve_s (x5)", w.0);
        seps.push(solved.sep);
        if book {
            solve_error = solve_error.max(solved.err);
        }
        Some(solved)
    };
    let x = &fold.x;
    let ix = stacked(d, p, &q, Some(x));
    let (l1_p, l1_q) = {
        let __t = crate::study::T::new();
        let (l1, w) = op.apply(sector, &ix);
        work += w;
        __t.add("F8 apply (x4)", w.0);
        rows_pq(&l1, p, &q)
    };
    let (ric, scale) = {
        let ric = minus_product(&l1_q, x, &l1_p, &mut work);
        let scale = frobenius(&l1_q) + frobenius(x) * frobenius(&l1_p);
        (ric, scale)
    };
    drop(l1_q);
    mark!("F8 L1 apply");
    let Some(xd) = solve(&fold, &combine(-1.0, &ric, 0.0, &ric), scale, &mut work, true) else { return (Made::Unseparated, Some((op, op2)), work) };
    drop(ric);
    let (x_dot, r_xd) = (xd.y, xd.r_s);
    mark!("F8 X-dot");
    let (x1, r_x1) = if crate::study::nox1() {
        (Mat::zeros(x_dot.rows, x_dot.cols), Mat::zeros(s, s))
    } else {
        let Some(x1s) = solve(&fold, &x_dot, frobenius(&x_dot), &mut work, true) else { return (Made::Unseparated, Some((op, op2)), work) };
        (x1s.y, x1s.r_s)
    };
    mark!("F8 X1");
    let lambda_lag = sum(&fold.lambda, &r_x1);
    let l_tilde1 = sum(&l1_p, &r_xd);
    let (l2_p, l2_q) = {
        let __t = crate::study::T::new();
        let (l2, w) = second(sector, op2.as_ref(), &ix);
        work += w;
        __t.add("F8 apply (x4)", w.0);
        rows_pq(&l2, p, &q)
    };
    drop((ix, op2));
    let (l3_p, l3_q) = {
        let __t = crate::study::T::new();
        let (l3, w) = op.apply(sector, &lower(d, s, &q, &x_dot));
        work += w;
        __t.add("F8 apply (x4)", w.0);
        rows_pq(&l3, p, &q)
    };
    mark!("F8 L2 L3 apply");
    // 𝒮(Ẍ) = −(L2_Q − X̃L2_P) − 2[(L3_Q − X̃L3_P) − Ẋ·L1_P] + 2Ẋ·R_Ẋ.
    let (rhs, scale) = {
        let ric2 = minus_product(&l2_q, x, &l2_p, &mut work);
        drop(l2_q);
        let inner = {
            let a = minus_product(&l3_q, x, &l3_p, &mut work);
            minus_product(&a, &x_dot, &l1_p, &mut work)
        };
        drop((l3_q, l1_p));
        let (xr, w) = Mat::mul(&x_dot, &r_xd);
        work += w;
        let rhs = Mat {
            rows: ric2.rows,
            cols: ric2.cols,
            data: ric2.data.iter().zip(&inner.data).zip(&xr.data).map(|((r, n), m)| -*r - n.scale(2.0) + m.scale(2.0)).collect(),
        };
        let scale = frobenius(&ric2) + 2.0 * frobenius(&inner) + 2.0 * frobenius(&xr);
        (rhs, scale)
    };
    let Some(xdd) = solve(&fold, &rhs, scale, &mut work, book_xdd) else { return (Made::Unseparated, None, work) };
    drop(rhs);
    let (x_ddot, r_xdd) = (xdd.y, xdd.r_s);
    mark!("F8 X-ddot");
    let l_tilde2 = sum(&sum(&l2_p, &combine(2.0, &l3_p, 0.0, &l3_p)), &r_xdd);
    drop((l2_p, l3_p, r_xdd));
    // 𝒮̇X¹ = (L4_Q − X̃L4_P) − Ẋ·R_X¹ − X¹·Λ̃₁; Ẋ¹ = solve(Ẍ − 𝒮̇X¹).
    let (z2, lambda_z2) = if crate::study::nox1() {
        drop(op);
        (Mat::zeros(x_dot.rows, x_dot.cols), lambda_lag.clone())
    } else {
    let (l4_p, l4_q) = {
        let __t = crate::study::T::new();
        let (l4, w) = op.apply(sector, &lower(d, s, &q, &x1));
        work += w;
        __t.add("F8 apply (x4)", w.0);
        rows_pq(&l4, p, &q)
    };
    drop(op);
    let s_dot = {
        let a = minus_product(&l4_q, x, &l4_p, &mut work);
        let b = minus_product(&a, &x_dot, &r_x1, &mut work);
        minus_product(&b, &x1, &l_tilde1, &mut work)
    };
    drop((l4_p, l4_q));
    mark!("F8 L4 apply");
    let rhs1 = combine(1.0, &x_ddot, -1.0, &s_dot);
    let scale1 = frobenius(&x_ddot) + frobenius(&s_dot);
    drop(s_dot);
    let Some(x1d) = solve(&fold, &rhs1, scale1, &mut work, book_z2) else { return (Made::Unseparated, None, work) };
    drop(rhs1);
    // Z² = solve(Ẋ¹ + X¹·R_X¹), Λ_Z² = Λ_lag + R_Z².
    let (xrx, w) = Mat::mul(&x1, &r_x1);
    work += w;
    let rhs2 = sum(&x1d.y, &xrx);
    let scale2 = frobenius(&x1d.y) + frobenius(&xrx);
    drop((x1d, xrx));
    let Some(z2s) = solve(&fold, &rhs2, scale2, &mut work, book_z2) else { return (Made::Unseparated, None, work) };
    drop(rhs2);
    let (z2, r_z2) = (z2s.y, z2s.r_s);
    let lambda_z2 = sum(&lambda_lag, &r_z2);
    (z2, lambda_z2)
    };
    mark!("F8 X1-dot Z2");
    // F10 before F9: the dual's sep is one of the node's readings.
    let dual = if dual_wanted {
        let __t = crate::study::T::new();
        match riccati::dual(&fold) {
            Ok((dl, w)) => {
                work += w;
                __t.add("F10 dual", w.0);
                seps.push(dl.sep);
                Some(dl)
            }
            Err(_) => return (Made::Unseparated, None, work),
        }
    } else {
        None
    };
    // F9: the node check and Λ_k's one decomposition.
    let __t = crate::study::T::new();
    let (separated, e_k, w_k) = riccati::separated(&fold, &seps);
    work += w_k;
    __t.add("F9 separated eig", w_k.0);
    let Some(e_k) = e_k.filter(|_| separated) else { return (Made::Unseparated, None, work) };
    fold.slim();
    mark!("F9 slim");
    // F11: the three cells (each sub-step decomposes its own middle's generator, §9.5; whether they cost more than the
    // whole sector's cell is `Site::make`'s, by their Taylor work).
    // N's cell on F9's eig(Λ_k) (one decomposition, one place); V's and A's decompose their own Λ when advanced.
    let __t = crate::study::T::new();
    let (l_tilde1, l_tilde2) = if crate::study::kafrozen() { (Mat::zeros(s, s), Mat::zeros(s, s)) } else if crate::study::kano2() { (l_tilde1, Mat::zeros(s, s)) } else { (l_tilde1, l_tilde2) };
    let made = [cells(if crate::study::m2noz2() { &lambda_lag } else { &lambda_z2 }, &l_tilde1, &l_tilde2), cells(&lambda_lag, &l_tilde1, &l_tilde2), cells_on(&fold.lambda, &l_tilde1, &l_tilde2, &e_k, w_k)];
    let [Ok((cv, _)), Ok((ca, _)), Ok((cn, wn))] = made else { return (Made::Unseparated, None, work) };
    work += wn;
    __t.add("F11 cells", wn.0);
    let memory = riccati::memory(&e_k.values);
    let slow = Slow { fold, q, x_dot, x_ddot, x1, z2, solve_error, memory, cells: [cv, ca, cn], suff: None };
    mark!("F11 cells");
    (Made::Slow(Box::new(slow), dual), None, work)
}

/// LIMIT-G: F5, the dual, F9 and the cells with no adiabatic orders: X̃ and Λ_k alone, frozen at the node.
fn slow_frozen(sector: &Sector, p: &[usize], dual_wanted: bool) -> (Made, Work) {
    let mut work = Work::default();
    let Ok((mut fold, w)) = riccati::fold_slow(sector, p) else { return (Made::Unseparated, work) };
    work += w;
    let q = fold.fast().to_vec();
    let s = p.len();
    let mut seps: Vec<Option<f64>> = Vec::new();
    let dual = if dual_wanted {
        match riccati::dual(&fold) {
            Ok((dl, w)) => {
                work += w;
                seps.push(dl.sep);
                Some(dl)
            }
            Err(_) => return (Made::Unseparated, work),
        }
    } else {
        None
    };
    let (separated, e_k, w_k) = riccati::separated(&fold, &seps);
    work += w_k;
    let Some(e_k) = e_k.filter(|_| separated) else { return (Made::Unseparated, work) };
    fold.slim();
    let zero_s = Mat::zeros(s, s);
    let (cv, ca, cn, wn) = if crate::study::lean() {
        // LIMIT-G round 4: the frozen node's three cells are one (no order solved): made once on the separation's
        // eigen-decomposition, copied.
        // V's (order 0, read by V, V₂, V₄) on the separation's decomposition; A's and N's are never advanced (copied
        // from V), their copies carry no decomposition.
        let Ok((cv, wn)) = cells_on(&fold.lambda, &zero_s, &zero_s, &e_k, w_k) else { return (Made::Unseparated, work) };
        let (ca, cn) = (cv.clone(), cv.clone());
        (cv, ca, cn, wn)
    } else {
        let made = [cells(&fold.lambda, &zero_s, &zero_s), cells(&fold.lambda, &zero_s, &zero_s), cells_on(&fold.lambda, &zero_s, &zero_s, &e_k, w_k)];
        let [Ok((cv, _)), Ok((ca, _)), Ok((cn, wn))] = made else { return (Made::Unseparated, work) };
        (cv, ca, cn, wn)
    };
    work += wn;
    let memory = riccati::memory(&e_k.values);
    let zq = Mat::zeros(q.len(), s);
    let slow = Slow { fold, q, x_dot: zq.clone(), x_ddot: zq.clone(), x1: zq.clone(), z2: zq, solve_error: 0.0, memory, cells: [cv, ca, cn], suff: None };
    (Made::Slow(Box::new(slow), dual), work)
}

/// F12: L̂ = diag(μ) + B·C, L̂̇ and L̂̈ dense d × d in the dressed basis, one cell shared by every variant. Work: the
/// products, the derivatives and the cell's decomposition, counted.
fn whole_cell(sector: &Sector, eig: &BlockEig, op: &DerivOp, op2: Option<&DerivOp>) -> Result<(Cell, Work), String> {
    let d = sector.dimension;
    let n: usize = eig.eig.blocks.iter().map(|b| b.len()).sum();
    let (b, mut work) = refill_landing(sector, eig, n);
    let (mut l, w) = Mat::mul(&b, &sector.c);
    work += w;
    for (i, m) in sector.mu.iter().enumerate() {
        l[(i, i)] += *m;
    }
    let id = Mat::identity(d);
    let (l_dot, w) = op.apply(sector, &id);
    work += w;
    let (l_ddot, w) = second(sector, op2, &id);
    work += w;
    let (c, w) = cells(&l, &l_dot, &l_ddot)?;
    Ok((c, work + w))
}

/// LIMIT-Y2 research (ZLC_YSMALL): a frozen slow Site cut to what its advances and readings read (LIMIT_Y2 §2): the
/// zero orders, the A and N cells (copies of V's, never advanced on a frozen node), C (read only by a landing, a dual's
/// node, never compacted) let go; the sufficiency's two row maps made here (`sufficiency` reads them), so ΔX̃, B_S,
/// C_S, C_F let go too. Kept: X̃, the V cell, the basis and the block decomposition (the hand-over), the lab
/// operators and jumps (the readings and the record), the shown lift.
fn compact(site: &mut Site) {
    let Kind::Slow(s) = &mut site.kind else { return };
    let lift = &site.lift;
    let us: Vec<Vec<C64>> = (0..lift.rows).map(|r| (0..lift.cols).map(|j| lift[(r, j)].conj()).collect()).collect();
    let f = site.sector.study_rank1_rows(&us);
    let cols = |idx: &[usize]| -> Mat {
        let mut out = Mat::zeros(f.rows, idx.len());
        for r in 0..f.rows {
            for (c, &k) in idx.iter().enumerate() {
                out[(r, c)] = f[(r, k)];
            }
        }
        out
    };
    let (fp, fq) = (cols(s.p()), cols(&s.q));
    let (inst, _) = Mat::mul(&fq, &s.fold.dx);
    let (fqx, _) = Mat::mul(&fq, &s.fold.x);
    let mut phi = fp;
    let _ = phi.add_scaled(C64::ONE, &fqx);
    let (cfdx, _) = Mat::mul(&s.fold.c_f, &s.fold.dx);
    let (g, _) = Mat::mul(&s.fold.b_s, &cfdx);
    let (rate, _) = Mat::mul(&phi, &g);
    s.suff = Some((inst, rate));
    s.fold.dx = Mat::default();
    s.fold.b_s = Mat::default();
    s.fold.c_s = Mat::default();
    s.fold.c_f = Mat::default();
    s.x_dot = Mat::default();
    s.x_ddot = Mat::default();
    s.x1 = Mat::default();
    s.z2 = Mat::default();
    if crate::study::lean() {
        let one = Mat::zeros(1, 1);
        if let (Ok((a, _)), Ok((b, _))) = (super::cell::cells(&one, &one, &one), super::cell::cells(&one, &one, &one)) {
            s.cells[1] = a;
            s.cells[2] = b;
        }
    }
    site.sector.c = Mat::default();
}
