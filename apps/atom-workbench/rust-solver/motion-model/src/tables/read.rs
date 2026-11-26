//! The bought tables' data and the table node (spec `13_node.md` §2.5, §3.1–§3.4, §4, §8, §9): D2–D12 on the fold's
//! plan, the point's coefficients (D1) given. The point fold writes through the same functions (`direct_into`, `lay`,
//! `finish`; 12 §7.2 N7).

use super::fit::ranks;
use super::kernel::{sum_terms_levels, KernelSource, Slopes, Term, ROWS};
use crate::fold::{FoldPlan, FoldPoint as Point, TableTarget};
use crate::node::flat::{Making, Node};
use motion_core::{Work, C64, COMPLEX, ELEMENTARY, MOVED};
use std::sync::atomic::AtomicU64;

/// One piece of the bought tables (spec §2.5).
#[derive(Clone, Debug)]
pub(crate) struct TablePiece {
    pub range: [f64; 2],
    /// Void: covers nothing (its points refused).
    pub void: bool,
    pub m: usize,
    pub samples: Vec<f64>,
    /// [z·m + i]: ‖R_i‖₂ per amplitude sum and sample.
    pub sample_norms: Vec<f64>,
    /// Per amplitude sum max|c₁| + ‖S_b‖₂.
    pub drift: Vec<f64>,
    /// [ε_p, g_p].
    pub moved: [f64; 2],
    pub worst: [f64; 2],
    /// [t·O + J] = [E, E′].
    pub bounds: Vec<[f64; 2]>,
}

/// One segment's numbers (spec §2.5): per piece `[term][d][re | im][padded]`, the pieces one after another.
#[derive(Clone, Debug)]
pub(crate) struct SegmentTable {
    pub rank_w: usize,
    pub rank_z: usize,
    pub padded: usize,
    /// Per piece its start in `coef` (pieces + 1 entries; a void piece's length 0).
    pub offset: Vec<usize>,
    pub coef: Vec<f64>,
}

/// The bought tables (spec §2.5).
#[derive(Debug)]
pub struct Tables {
    /// O, the terms held (J = 0..O).
    pub(crate) held: usize,
    pub(crate) low: f64,
    pub(crate) pieces: Vec<TablePiece>,
    pub(crate) segments: Vec<SegmentTable>,
    pub(crate) dropped: f64,
    /// The tail share [rates, friction] (C11).
    pub(crate) share: [f64; 2],
    /// (J_r*, J_f*).
    pub(crate) pair: [usize; 2],
    pub(crate) refused: AtomicU64,
    pub(crate) beyond: AtomicU64,
}

impl Tables {
    /// The run record, its counters as they stand (a snapshot: the nodes are made in parallel; spec 20 §3).
    pub fn record(&self) -> super::TableRecord {
        super::glue::record(self)
    }
    /// The stage log's account of the tables (`motion_core::trace`): the pieces (void ones marked), each one's s range
    /// and its bounds [E, E′] at its worst, the terms held and chosen, the tail share, the dropped bound.
    pub fn describe(&self) -> String {
        let pieces: Vec<String> = self.pieces.iter().map(|p| if p.void { format!("[{:.4}, {:.4}] void", p.range[0], p.range[1]) } else { format!("[{:.4}, {:.4}] {:.1e}/{:.1e}", p.range[0], p.range[1], p.worst[0], p.worst[1]) }).collect();
        let worst = self.pieces.iter().filter(|p| !p.void).fold([0.0f64; 2], |w, p| [w[0].max(p.worst[0]), w[1].max(p.worst[1])]);
        format!(
            "{} pieces ({} void) from s = {:.4}, bounds at most [{:.1e}, {:.1e}]: {}; terms held {}, chosen {:?}, share [{:.2e}, {:.2e}], dropped {:.1e}",
            self.pieces.len(),
            self.pieces.iter().filter(|p| p.void).count(),
            self.low,
            worst[0],
            worst[1],
            pieces.join(", "),
            self.held,
            self.pair,
            self.share[0],
            self.share[1],
            self.dropped
        )
    }
    /// The piece holding s; none below `low` or on a void piece.
    pub fn piece_at(&self, s: f64) -> Option<usize> {
        if !(s >= self.low) || self.pieces.is_empty() {
            return None;
        }
        let i = self.pieces.partition_point(|p| p.range[1] < s).min(self.pieces.len() - 1);
        (!self.pieces[i].void).then_some(i)
    }
}

/// The table node's scratch (spec §9 `TableScratch`), grown, never shrunk.
#[derive(Default)]
pub(crate) struct TableScratch {
    /// Per family: leg φ_k′ or amplitude ψ_k^{(J)} at [J·r + k], each with its gradient.
    phi: Vec<Vec<(C64, [C64; 3])>>,
    /// Per atom (into the atoms) its value x and ∇x at the point.
    x: Vec<(C64, [C64; 3])>,
    /// Per amplitude sum ‖R(s)‖_z and ρ_z.
    norms: Vec<f64>,
    rho: Vec<f64>,
    /// powers[z·(O + 2) + J].
    powers: Vec<f64>,
    /// Per table its tail scale.
    scale: Vec<f64>,
    /// Per kind (0 generator, 1 jump, 2 lift) and group: [J·(O + 2)] grouped tails.
    grouped: [Vec<f64>; 3],
    t: Vec<f64>,
    dt: Vec<f64>,
    terms: Vec<Term>,
    /// Per segment its sums `[ROWS][padded]`.
    sums: Vec<Vec<f64>>,
    /// Per jump group W_g; per jump element W_e.
    weights: Vec<f64>,
    we: Vec<f64>,
    /// The values set aside for the kinds' largest before the lay (spec §8 D7, D11 `aside`): the generator's value slots
    /// and the jump elements.
    aside: Vec<C64>,
    /// D6's coefficients per basis vector of one direct output.
    direct: Vec<(C64, [C64; 3])>,
    /// D7's running sums per segment (the terms reached so far; the levels hold each J's) and the levels' term counts.
    whole: Vec<Vec<f64>>,
    after: Vec<usize>,
    /// D6's per element sums of one direct output.
    direct_sums: Vec<(C64, [C64; 3])>,
    /// D11's per family and term moduli' sums (`interpolation`), each family's first at `moduli_at`, and per kind its
    /// groups' four bounds.
    moduli: Vec<(f64, f64)>,
    moduli_at: Vec<usize>,
    groups: [Vec<f64>; KINDS],
    /// The generator cells the tables (places and conjugate places) and the directs write, each once, ascending: the
    /// cells `most` scans (`written_cells`); made once for the plan whose address `cells_of` holds.
    cells: Vec<u32>,
    cells_of: usize,
    aside_jump: Vec<C64>,
}

/// Why a point is not read off the tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    Below,
    Void,
    Diverges,
}

/// The kinds a node's elements fall in.
pub(crate) const KINDS: usize = 3;

fn kind_of(target: TableTarget) -> usize {
    match target {
        TableTarget::Generator => 0,
        TableTarget::Jump => 1,
        TableTarget::Lift => 2,
    }
}

/// The groups' count per kind.
fn group_counts(fold: &FoldPlan) -> [usize; KINDS] {
    let lift = fold.tables.iter().filter(|t| t.target == TableTarget::Lift).map(|t| t.group as usize + 1).max().unwrap_or(0);
    [fold.h_groups as usize, fold.jump_groups as usize, lift]
}

/// D3's atoms' values at the point: x_a = scale·factor·coefficient and ∇x_a. Work: 4 per atom.
fn atom_values(fold: &FoldPlan, point: &Point, x: &mut Vec<(C64, [C64; 3])>) -> Work {
    x.clear();
    for a in &fold.atoms.atoms {
        let (f, g) = point.factors[a.factor as usize];
        let c = a.scale * point.coefficients.get(a.coefficient as usize).copied().unwrap_or(0.0);
        x.push((f * c, [g[0] * c, g[1] * c, g[2] * c]));
    }
    Work(4.0 * COMPLEX * fold.atoms.atoms.len() as f64)
}

/// shift_a at the point: the family's Doppler-free shift less the atom's member's δ_m (R(z₀ − shift) = Σ shift^J R^{J+1}).
fn shift_at(fold: &FoldPlan, point: &Point, family: usize, i: usize) -> f64 {
    let fam = &fold.families[family];
    let m = fam.member[i] as usize;
    fam.shifts[i] - point.members.get(family).and_then(|v| v.get(m)).copied().unwrap_or(0.0)
}

/// D3: φ and ψ^{(J)} for J in `j0..j1` (each family's slot grown to the terms). Work: Σ_atoms (4 + 4r) per term.
fn coords(fold: &FoldPlan, point: &Point, sc: &mut TableScratch, j0: usize, j1: usize, held: usize) -> Work {
    let mut work = 0.0;
    sc.phi.resize(fold.families.len(), Vec::new());
    for (f, fam) in fold.families.iter().enumerate() {
        let r = fam.rank as usize;
        let leg = matches!(fam.kind, crate::fold::FamilyKind::Leg);
        let want = if leg { r } else { r * held };
        if sc.phi[f].len() < want {
            sc.phi[f].resize(want, (C64::ZERO, [C64::ZERO; 3]));
        }
        let range = if leg { if j0 == 0 { 0..1 } else { 0..0 } } else { j0..j1 };
        for j in range {
            for k in 0..r {
                sc.phi[f][j * r + k] = (C64::ZERO, [C64::ZERO; 3]);
            }
            for (i, &a) in fam.atoms.iter().enumerate() {
                let (x, g) = sc.x[a as usize];
                let p = if leg { 1.0 } else { shift_at(fold, point, f, i).powi(j as i32) };
                for k in 0..r {
                    let c = fam.coords[i][k] * p;
                    let slot = &mut sc.phi[f][j * r + k];
                    slot.0 += c * x;
                    for d in 0..3 {
                        slot.1[d] += c * g[d];
                    }
                }
                work += 4.0 + 4.0 * r as f64;
            }
        }
    }
    Work(COMPLEX * work)
}

/// D2: the piece and, per amplitude sum, ‖R(s)‖_z and ρ_z = δmax_z·‖R‖_z (spec §3.1). Work: 6 per sample and sum.
fn read_norms(fold: &FoldPlan, tables: &Tables, piece: usize, point: &Point, sc: &mut TableScratch) -> Result<Work, Refused> {
    let p = &tables.pieces[piece];
    let s = point.s;
    let nz = fold.amplitudes.len();
    sc.norms.resize(nz, 0.0);
    sc.rho.resize(nz, 0.0);
    for (z, sum) in fold.amplitudes.iter().enumerate() {
        let drift = p.drift[z];
        let norm = (0..p.m)
            .map(|i| {
                let r = p.sample_norms[z * p.m + i];
                let q = (s - p.samples[i]).abs() * r * drift;
                if q < 1.0 {
                    r / (1.0 - q)
                } else {
                    f64::INFINITY
                }
            })
            .fold(f64::INFINITY, f64::min);
        let f = sum.family as usize;
        let delta = (0..fold.families[f].atoms.len()).map(|i| shift_at(fold, point, f, i).abs()).fold(0.0, f64::max);
        let rho = delta * norm;
        if !(rho < 1.0) || !norm.is_finite() {
            return Err(Refused::Diverges);
        }
        sc.norms[z] = norm;
        sc.rho[z] = rho;
    }
    Ok(Work(6.0 * (nz * p.m) as f64))
}

/// D4 (spec §3.2): powers[z][J], scale[t], grouped[kind][g][J] for J = 0..O, and the column O + 1 the scale alone.
/// Work: Σ_z Σ_a (O + 2) + 4·tables + Σ_t 2(O + 2).
fn tail_prep(fold: &FoldPlan, tables: &Tables, point: &Point, sc: &mut TableScratch) -> Work {
    let row = tables.held + 2;
    let nz = fold.amplitudes.len();
    sc.powers.clear();
    sc.powers.resize(nz * row, 0.0);
    let mut work = 0usize;
    for (z, sum) in fold.amplitudes.iter().enumerate() {
        let f = sum.family as usize;
        let fam = &fold.families[f];
        for (i, &a) in fam.atoms.iter().enumerate() {
            let x = sc.x[a as usize].0.abs() * sum.column_norms.get(i).copied().unwrap_or(0.0);
            let shift = shift_at(fold, point, f, i).abs();
            let ra = shift * sc.norms[z];
            if !(ra < 1.0) {
                for j in 0..=tables.held {
                    sc.powers[z * row + j] = f64::INFINITY;
                }
            } else {
                let mut p = 1.0;
                for j in 0..=tables.held {
                    sc.powers[z * row + j] += x * p / (1.0 - ra);
                    p *= ra;
                }
            }
            sc.powers[z * row + row - 1] += x;
            work += row;
        }
    }
    let counts = group_counts(fold);
    for (k, g) in sc.grouped.iter_mut().enumerate() {
        g.clear();
        g.resize(counts[k] * row, 0.0);
    }
    sc.scale.clear();
    for t in &fold.tables {
        let z = t.amplitude as usize;
        let legs = match t.leg {
            Some(w) => {
                let leg = &fold.legs[w as usize];
                let f = leg.family as usize;
                (0..fold.families[f].rank as usize).map(|k| sc.phi[f][k].0.abs() * leg.row_norms.get(k).copied().unwrap_or(0.0)).sum()
            }
            None => 1.0,
        };
        let scale = sc.norms[z] * legs;
        sc.scale.push(scale);
        let kind = kind_of(t.target);
        let w_t = if kind == 1 { sc.weights.get(t.group as usize).copied().unwrap_or(1.0) } else { 1.0 };
        let g = t.group as usize;
        for j in 0..row {
            sc.grouped[kind][g * row + j] += w_t * scale * sc.powers[z * row + j];
        }
        work += 4 + 2 * row;
    }
    Work(work as f64)
}

/// The largest over a kind's groups of grouped[J]/most.
fn tail_of(sc: &TableScratch, kind: usize, row: usize, j: usize, most: f64) -> f64 {
    if most == 0.0 {
        return 0.0;
    }
    let g = &sc.grouped[kind];
    (0..g.len() / row).map(|i| g[i * row + j] / most).fold(0.0, f64::max)
}

/// D5: T_d(x) and T_d′(x)·2/(b − a) on a piece. Work: 6 per point.
fn chebyshev_at(range: [f64; 2], m: usize, s: f64, t: &mut Vec<f64>, dt: &mut Vec<f64>) -> Work {
    let [a, b] = range;
    let u = if b > a { (2.0 * s - a - b) / (b - a) } else { 0.0 };
    let scale = if b > a { 2.0 / (b - a) } else { 0.0 };
    t.clear();
    dt.clear();
    let (mut t0, mut t1, mut u0, mut u1) = (1.0f64, u, 0.0f64, 1.0f64);
    for k in 0..m {
        t.push(t0);
        dt.push(k as f64 * u0 * scale);
        let (tn, un) = (2.0 * u * t1 - t0, 2.0 * u * u1 - u0);
        (t0, t1) = (t1, tn);
        (u0, u1) = (u1, un);
    }
    Work(6.0 * m as f64)
}

/// D7 (with D9): the kernel on every wanted segment over the terms J in `j0..j1` in one pass (J-major), continuing the
/// segment's running sums (`whole`; zero at J = 0), the sums taken after each J into `sums[segment]` = [O levels][10]
/// [padded]: level j the sums over the terms J ≤ j (`level`). The same operations in the same order as one pass per
/// J. Work: the kernel's.
fn sum_levels(fold: &FoldPlan, tables: &Tables, piece: usize, sc: &mut TableScratch, making: Making, j0: usize, j1: usize) -> Work {
    let p = &tables.pieces[piece];
    let held = tables.held;
    let j1 = j1.min(held);
    let mut work = Work(0.0);
    sc.sums.resize(fold.segments.len(), Vec::new());
    sc.whole.resize(fold.segments.len(), Vec::new());
    for (k, seg) in fold.segments.iter().enumerate() {
        if seg.target == TableTarget::Lift && !making.lift {
            continue;
        }
        let st = &tables.segments[k];
        let padded = st.padded;
        if j0 == 0 {
            // The levels are written whole by the pass before they are read: sized, not cleared.
            if sc.sums[k].len() != held * ROWS * padded {
                sc.sums[k].resize(held * ROWS * padded, 0.0);
            }
            sc.whole[k].clear();
            sc.whole[k].resize(ROWS * padded, 0.0);
        }
        let (rw, rz) = ranks(fold, k);
        let zf = seg.amplitude_family as usize;
        sc.terms.clear();
        for j in j0..j1 {
            for kp in 0..rw {
                let (phi, dphi) = match seg.leg_family {
                    Some(wf) => sc.phi[wf as usize][kp],
                    None => (C64::ONE, [C64::ZERO; 3]),
                };
                for kz in 0..rz {
                    let (psi, dpsi) = sc.phi[zf][j * rz + kz];
                    let c = phi * psi;
                    let grad = [dphi[0] * psi + phi * dpsi[0], dphi[1] * psi + phi * dpsi[1], dphi[2] * psi + phi * dpsi[2]];
                    sc.terms.push(Term { index: (kp * rz + kz) * held + j, c, grad });
                }
            }
        }
        sc.after.clear();
        sc.after.extend((1..=j1 - j0).map(|j| j * rw * rz));
        let table = &st.coef[st.offset[piece]..st.offset[piece + 1]];
        let src = KernelSource { table, m: p.m, padded, t: &sc.t, slopes: Slopes::Basis(&sc.dt), inner: None };
        let terms = std::mem::take(&mut sc.terms);
        let block = ROWS * padded;
        work += sum_terms_levels(&src, &terms, &sc.after, &mut sc.sums[k][j0 * block..j1 * block], &mut sc.whole[k]);
        sc.terms = terms;
    }
    work
}

/// Segment `k`'s sums at `level` (J ≤ level) in `sums` (`sum_levels`): its `[10][padded]` block.
fn level(sums: &[Vec<f64>], k: usize, padded: usize, level: usize) -> &[f64] {
    &sums[k][level * ROWS * padded..(level + 1) * ROWS * padded]
}

/// The value and gradient of one segment element from the sums (the gradient with the slope times ∇s).
fn element(sums: &[f64], padded: usize, e: usize, grad_s: &[f64; 3]) -> (C64, [C64; 3]) {
    let v = C64::new(sums[e], sums[padded + e]);
    let y = C64::new(sums[2 * padded + e], sums[3 * padded + e]);
    let g = std::array::from_fn(|i| C64::new(sums[(4 + 2 * i) * padded + e], sums[(5 + 2 * i) * padded + e]) + y * grad_s[i]);
    (v, g)
}

/// Which of a node's parts `lay` writes: the dynamics (the generator and the jump elements, at the node's own terms)
/// or the lift (at the lift's own terms). The two are laid apart so that the generator's terms are the generator's
/// alone, whether or not the node is lifted (`14_step.md` §9: a reading is a bystander).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Dynamics,
    Lift,
}

/// D10 (spec §8): the segments' sums of one part into the node, added to what it holds -- H: ½v at its place, ½v̄ at
/// its conjugate place, the gradients alike; Jump: the jump element times its W_e (`we`, as the point fold writes it);
/// Lift at row·n + col. Additive: sums of further terms alone lay their increment. Work: per element 3 + 8·`MOVED`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lay(fold: &FoldPlan, (sums, at): (&[Vec<f64>], usize), segments_padded: &[usize], part: Part, grad_s: &[f64; 3], we: &[f64], node: &mut Node) -> Work {
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let mut count = 0usize;
    for t in &fold.tables {
        let seg = &fold.segments[t.segment as usize];
        if (seg.target == TableTarget::Lift) != (part == Part::Lift) {
            continue;
        }
        let padded = segments_padded[t.segment as usize];
        let sum = level(sums, t.segment as usize, padded, at);
        let size = (t.rows * t.cols) as usize;
        for e in 0..size {
            if t.place[e] == u32::MAX {
                continue;
            }
            let (v, g) = element(sum, padded, t.offset as usize + e, grad_s);
            let place = t.place[e] as usize;
            match t.target {
                TableTarget::Generator => {
                    let conj = t.conjugate_place[e] as usize;
                    node.elements[place] += v * 0.5;
                    node.elements[conj] += v.conj() * 0.5;
                    for i in 0..3 {
                        let off = (1 + i) * slots * n2;
                        node.elements[off + place] += g[i] * 0.5;
                        node.elements[off + conj] += g[i].conj() * 0.5;
                    }
                }
                TableTarget::Jump => {
                    let w = we[place];
                    node.jump[place] += v.scale(w);
                    for i in 0..3 {
                        node.jump_grad[place][i] += g[i].scale(w);
                    }
                }
                TableTarget::Lift => {
                    let q = node.lift.len() / 4;
                    node.lift[place] += v;
                    for i in 0..3 {
                        node.lift[(1 + i) * q + place] += g[i];
                    }
                }
            }
            count += 1;
        }
    }
    Work((3.0 + 8.0 * MOVED) * count as f64)
}

/// D6's direct terms (spec 12 §5.9): each direct output's value Σ_k (Σ_atoms coords·x)·basis_k at its places (every
/// element its own place, a jump element times its W_e, as the point fold writes them; a masked place skipped). `c`
/// and `out` the coefficients' and the elements' buffers (`direct_sums`). Work: per atom and basis vector, and per
/// element and basis vector, four `COMPLEX` (the value and three gradients).
pub(crate) fn direct_into(fold: &FoldPlan, x: &[(C64, [C64; 3])], we: &[f64], (c, out): (&mut Vec<(C64, [C64; 3])>, &mut Vec<(C64, [C64; 3])>), node: &mut Node) -> Work {
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let mut work = 0usize;
    for d in &fold.directs {
        let r = d.basis.len();
        c.clear();
        c.resize(r, (C64::ZERO, [C64::ZERO; 3]));
        for (i, &a) in d.atoms.iter().enumerate() {
            let (v, g) = x[a as usize];
            for k in 0..r {
                let q = d.coords[i][k];
                c[k].0 += q * v;
                for j in 0..3 {
                    c[k].1[j] += q * g[j];
                }
            }
            work += 4 * r;
        }
        let count = d.places.len();
        assert!(d.basis.iter().all(|b| b.len() >= count));
        work += 4 * r * d.places.iter().filter(|&&p| p != u32::MAX).count();
        // Per element Σ_k c_k·basis_k[e] (value and three gradients), two elements a vector (`direct_sums`).
        out.clear();
        out.resize(count, (C64::ZERO, [C64::ZERO; 3]));
        // SAFETY: every basis vector holds the `count` elements (asserted above), `out` is `count` long.
        unsafe { direct_sums(c, &d.basis, count, out) };
        for (e, &place) in d.places.iter().enumerate() {
            if place == u32::MAX {
                continue;
            }
            let (v, g) = out[e];
            let place = place as usize;
            match d.target {
                TableTarget::Generator => {
                    node.elements[place] += v;
                    for i in 0..3 {
                        node.elements[(1 + i) * slots * n2 + place] += g[i];
                    }
                }
                TableTarget::Jump => {
                    let w = we[place];
                    node.jump[place] += v.scale(w);
                    for i in 0..3 {
                        node.jump_grad[place][i] += g[i].scale(w);
                    }
                }
                TableTarget::Lift => {}
            }
        }
    }
    Work(COMPLEX * work as f64)
}

/// D6's sums: per element e < `count` its Σ_k c_k·basis_k[e] for the value and the three gradients into `out`, the
/// terms k in order; two elements a vector of four reals (re, im interleaved) with fused multiply-adds, the last odd
/// element alone. Safety: every basis vector at least `count` long, `out` `count` long.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn direct_sums(c: &[(C64, [C64; 3])], basis: &[Vec<C64>], count: usize, out: &mut [(C64, [C64; 3])]) {
    use std::arch::x86_64::{__m256d, _mm256_add_pd, _mm256_fmaddsub_pd, _mm256_mul_pd, _mm256_permute_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    // acc + z·b on two interleaved complex numbers b: re += z.re·b.re − z.im·b.im, im += z.re·b.im + z.im·b.re; z
    // given as its parts broadcast.
    #[inline(always)]
    unsafe fn onto(acc: __m256d, (zr, zi): (__m256d, __m256d), b: __m256d, swapped: __m256d) -> __m256d {
        _mm256_add_pd(acc, _mm256_fmaddsub_pd(zr, b, _mm256_mul_pd(zi, swapped)))
    }
    // C64 has no fixed layout: two numbers' parts set by name (the compiler loads them as they lie).
    #[inline(always)]
    unsafe fn two(z0: C64, z1: C64) -> __m256d {
        _mm256_set_pd(z1.im, z1.re, z0.im, z0.re)
    }
    // The coefficients broadcast once, a block of basis vectors at a time (a direct output has a few).
    const HELD: usize = 8;
    let mut wide = [[(_mm256_setzero_pd(), _mm256_setzero_pd()); 4]; HELD];
    for block in (0..c.len()).step_by(HELD) {
        let ks = block..(block + HELD).min(c.len());
        let held = ks.len();
        for (w, ck) in wide.iter_mut().zip(&c[ks.clone()]) {
            let z = |z: C64| (_mm256_set1_pd(z.re), _mm256_set1_pd(z.im));
            *w = [z(ck.0), z(ck.1[0]), z(ck.1[1]), z(ck.1[2])];
        }
        let basis = &basis[ks];
        for p in 0..count / 2 {
            let (e0, e1) = (2 * p, 2 * p + 1);
            let mut acc = if block == 0 {
                [_mm256_setzero_pd(); 4]
            } else {
                let (o0, o1) = (out[e0], out[e1]);
                [two(o0.0, o1.0), two(o0.1[0], o1.1[0]), two(o0.1[1], o1.1[1]), two(o0.1[2], o1.1[2])]
            };
            for (w, bk) in wide[..held].iter().zip(basis) {
                let b = two(*bk.get_unchecked(e0), *bk.get_unchecked(e1));
                let swapped = _mm256_permute_pd(b, 0b0101);
                for i in 0..4 {
                    acc[i] = onto(acc[i], w[i], b, swapped);
                }
            }
            let mut lanes = [[0.0f64; 4]; 4];
            for (l, a) in lanes.iter_mut().zip(acc) {
                _mm256_storeu_pd(l.as_mut_ptr(), a);
            }
            for (h, e) in [e0, e1].into_iter().enumerate() {
                let z = |l: &[f64; 4]| C64::new(l[2 * h], l[2 * h + 1]);
                out[e] = (z(&lanes[0]), [z(&lanes[1]), z(&lanes[2]), z(&lanes[3])]);
            }
        }
    }
    if count % 2 == 1 {
        let e = count - 1;
        let (mut v, mut g) = (C64::ZERO, [C64::ZERO; 3]);
        for (ck, bk) in c.iter().zip(basis) {
            let b = *bk.get_unchecked(e);
            v += ck.0 * b;
            for i in 0..3 {
                g[i] += ck.1[i] * b;
            }
        }
        out[e] = (v, g);
    }
}

/// D6's sums without AVX2 and FMA: the same sums element by element. Safety: as the vector form's.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
unsafe fn direct_sums(c: &[(C64, [C64; 3])], basis: &[Vec<C64>], count: usize, out: &mut [(C64, [C64; 3])]) {
    for e in 0..count {
        let (mut v, mut g) = (C64::ZERO, [C64::ZERO; 3]);
        for (ck, bk) in c.iter().zip(basis) {
            let b = bk[e];
            v += ck.0 * b;
            for i in 0..3 {
                g[i] += ck.1[i] * b;
            }
        }
        out[e] = (v, g);
    }
}

/// D8's look-ahead (spec §8 D7): the kinds' largest values with the first term's sums laid aside (the node holds the
/// directs only), the jumps weighed; the generator's over the places the tables and directs write. Work: per element
/// written `MOVED` + 3.
#[allow(clippy::too_many_arguments)]
fn most_values(fold: &FoldPlan, cells: &[u32], (sums, at): (&[Vec<f64>], usize), padded: &[usize], making: Making, node: &Node, sc_we: &[f64], aside: &mut Vec<C64>, aside_jump: &mut Vec<C64>) -> [[f64; 2]; KINDS] {
    let values = node.slots() * node.dimension() * node.dimension();
    aside.clear();
    aside.extend_from_slice(&node.elements[..values]);
    aside_jump.clear();
    aside_jump.extend_from_slice(&node.jump);
    let mut lift = 0.0f64;
    for t in &fold.tables {
        if t.target == TableTarget::Lift && !making.lift {
            continue;
        }
        let pd = padded[t.segment as usize];
        let sum = level(sums, t.segment as usize, pd, at);
        for e in 0..(t.rows * t.cols) as usize {
            if t.place[e] == u32::MAX {
                continue;
            }
            let at = t.offset as usize + e;
            let v = C64::new(sum[at], sum[pd + at]);
            let place = t.place[e] as usize;
            match t.target {
                TableTarget::Generator => {
                    aside[place] += v * 0.5;
                    aside[t.conjugate_place[e] as usize] += v.conj() * 0.5;
                }
                TableTarget::Jump => aside_jump[place] += v.scale(sc_we[place]),
                TableTarget::Lift => lift = lift.max(v.norm_sqr()),
            }
        }
    }
    // The largest |z|², its root once (as `kinds`).
    let mut most = [[0.0f64; 2]; KINDS];
    for &p in cells {
        most[0][0] = most[0][0].max(aside[p as usize].norm_sqr());
    }
    most[1][0] = aside_jump.iter().map(|v| v.norm_sqr()).fold(0.0, f64::max);
    most[2][0] = lift;
    for k in most.iter_mut() {
        k[0] = k[0].sqrt();
    }
    most
}

/// The lift's largest moduli [value, gradient] on the node as written (`kinds`' lift part), zero without the lift.
fn lift_most(node: &Node) -> [f64; 2] {
    if node.lift.is_empty() {
        return [0.0; 2];
    }
    let q = node.lift.len() / 4;
    [node.lift[..q].iter().map(|x| x.norm_sqr()).fold(0.0, f64::max).sqrt(), node.lift[q..].iter().map(|x| x.norm_sqr()).fold(0.0, f64::max).sqrt()]
}

/// most (spec §3.2, the s₂′ denominator; PLAN l.265): the largest moduli per kind [value, gradient] on the node as
/// written, the tables' and directs' terms in and before θ and the decay -- the generator's entries the tables (places
/// and conjugate places) and directs write, the jump elements (weighed), the lift. One pass over the written places,
/// the largest |z|² taken and its root once (the prototype's `largest`, impl-n fold_tabled.rs l.455–476). Work: three
/// per number scanned (counted by the caller, `node_into`).
pub(crate) fn kinds(cells: &[u32], node: &Node) -> [[f64; 2]; KINDS] {
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let sn2 = slots * n2;
    let mut sq = [[0.0f64; 2]; KINDS];
    let (values, grads) = node.elements.split_at(sn2);
    for &p in cells {
        let p = p as usize;
        sq[0][0] = sq[0][0].max(values[p].norm_sqr());
        let g = grads[p].norm_sqr().max(grads[sn2 + p].norm_sqr()).max(grads[2 * sn2 + p].norm_sqr());
        sq[0][1] = sq[0][1].max(g);
    }
    for (v, g) in node.jump.iter().zip(&node.jump_grad) {
        sq[1][0] = sq[1][0].max(v.norm_sqr());
        sq[1][1] = sq[1][1].max(g[0].norm_sqr().max(g[1].norm_sqr()).max(g[2].norm_sqr()));
    }
    if !node.lift.is_empty() {
        let q = node.lift.len() / 4;
        sq[2][0] = node.lift[..q].iter().map(|x| x.norm_sqr()).fold(0.0, f64::max);
        sq[2][1] = node.lift[q..].iter().map(|x| x.norm_sqr()).fold(0.0, f64::max);
    }
    sq.map(|k| k.map(f64::sqrt))
}

/// The generator cells the tables (places and conjugate places) and the directs write, each once, ascending (the
/// cells `kinds` and `most_values` scan; a masked place none).
fn written_cells(fold: &FoldPlan) -> Vec<u32> {
    let mut cells: Vec<u32> = fold
        .tables
        .iter()
        .filter(|t| t.target == TableTarget::Generator)
        .flat_map(|t| t.place.iter().chain(&t.conjugate_place))
        .chain(fold.directs.iter().filter(|d| d.target == TableTarget::Generator).flat_map(|d| d.places.iter()))
        .copied()
        .filter(|&p| p != u32::MAX)
        .collect();
    cells.sort_unstable();
    cells.dedup();
    cells
}

/// The node's strict interpolation bound per kind (spec §3.4): [values over most_value, gradients over most_gradient,
/// of the gradients the part through the values' bounds, the part through the slopes'], the largest over each kind's
/// groups, the dynamics' kinds (generator, jumps) only; and with `lift` = its own terms J_lift, the lift's absolute
/// bound on each element, the largest group's value column (the lift is read, not moved: the reading's account takes it
/// beside its tail, `Node::lift_tail`). Work: per family coordinate and term four `ELEMENTARY` (the moduli), per table
/// and term twelve (counted by the caller, `node_into`).
#[allow(clippy::too_many_arguments)]
fn interpolation(fold: &FoldPlan, tables: &Tables, piece: usize, point: &Point, sc: &mut TableScratch, j_node: usize, lift: Option<usize>, most: &[[f64; 2]; KINDS]) -> ([f64; 4], f64) {
    let p = &tables.pieces[piece];
    let counts = group_counts(fold);
    let terms_of = |kind: usize| if kind == 2 { lift.unwrap_or(0) } else { j_node }.min(tables.held);
    let terms = terms_of(0).max(terms_of(2));
    // Per family and term the moduli's sums (Σ_k |c_k|, Σ_k max_i |∇_i c_k|), once (the prototype's `moduli`, impl-n
    // fold_tabled.rs l.1944–1961); a leg family's at its one term.
    let mut mods = std::mem::take(&mut sc.moduli);
    mods.clear();
    for (f, fam) in fold.families.iter().enumerate() {
        let r = fam.rank as usize;
        let leg = matches!(fam.kind, crate::fold::FamilyKind::Leg);
        let at = mods.len();
        for j in 0..if leg { 1 } else { terms } {
            mods.push((0..r).fold((0.0, 0.0), |(a, b), k| {
                let (v, g) = sc.phi[f][j * r + k];
                (a + v.abs(), b + g.iter().map(|x| x.abs()).fold(0.0, f64::max))
            }));
        }
        sc.moduli_at.resize(fold.families.len(), 0);
        sc.moduli_at[f] = at;
    }
    let mut groups = std::mem::take(&mut sc.groups);
    for (k, g) in groups.iter_mut().enumerate() {
        g.clear();
        g.resize(4 * counts[k], 0.0);
    }
    let ds = point.grad_s.iter().map(|x| x.abs()).fold(0.0, f64::max);
    for (ti, t) in fold.tables.iter().enumerate() {
        let kind = kind_of(t.target);
        if kind == 2 && lift.is_none() {
            continue;
        }
        let (phi, dphi) = match t.leg {
            Some(w) => mods[sc.moduli_at[fold.legs[w as usize].family as usize]],
            None => (1.0, 0.0),
        };
        let zf = fold.amplitudes[t.amplitude as usize].family as usize;
        let w_t = if kind == 1 { sc.weights.get(t.group as usize).copied().unwrap_or(1.0) } else { 1.0 };
        let g = 4 * t.group as usize;
        let acc = &mut groups[kind];
        for j in 0..terms_of(kind) {
            let (psi, dpsi) = mods[sc.moduli_at[zf] + j];
            let [e, ep] = p.bounds[ti * tables.held + j];
            acc[g] += w_t * phi * psi * e;
            let (through, slope) = (w_t * (dphi * psi + phi * dpsi) * e, w_t * phi * psi * ep * ds);
            acc[g + 1] += through + slope;
            acc[g + 2] += through;
            acc[g + 3] += slope;
        }
    }
    // Per kind its groups' [value, gradient, through, slope] four apart: the largest of each.
    let mut out = [0.0f64; 4];
    let top = |k: usize, i: usize| groups[k].iter().skip(i).step_by(4).copied().fold(0.0, f64::max);
    let lifted = top(2, 0);
    for k in 0..KINDS - 1 {
        let top = |i: usize| top(k, i);
        if most[k][0] > 0.0 {
            out[0] = out[0].max(top(0) / most[k][0]);
        }
        if most[k][1] > 0.0 {
            out[1] = out[1].max(top(1) / most[k][1]);
            out[2] = out[2].max(top(2) / most[k][1]);
            out[3] = out[3].max(top(3) / most[k][1]);
        }
    }
    (sc.moduli, sc.groups) = (mods, groups);
    (out, lifted)
}

/// The jump groups' W_g = max over the group's elements of W_e (spec §3.2), and X for x_W (spec 12 §5.10).
fn group_weights(fold: &FoldPlan, point: &Point, sc: &mut TableScratch) {
    sc.weights.clear();
    sc.weights.resize(fold.jump_groups as usize, 0.0);
    sc.we.clear();
    sc.we.extend((0..fold.jump_elements.len()).map(|e| fold.photon_weight_at(e, point)));
    for t in fold.tables.iter().filter(|t| t.target == TableTarget::Jump) {
        for &e in t.place.iter().filter(|&&e| e != u32::MAX) {
            let w = sc.we[e as usize];
            let g = &mut sc.weights[t.group as usize];
            *g = g.max(w);
        }
    }
}

/// What a table node needs beside the plan and the point: the tweezer's truncation (Δ_T, Δ_Λ) at the point's terms
/// (spec 12 §5.2) and the members' spread X (12 §5.10). The static diagonal's −f(θ_s) is the plan's `frame_diagonal`.
pub(crate) struct NodeInputs {
    pub truncation: [f64; 2],
    pub member_spread: f64,
}

/// How the node takes its terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TermsRule {
    Exactly(usize),
    Share([f64; 2]),
}

/// What a table node made, beside the node: its tails [rates at J, friction at J − 1], ΔG's part, J, beyond.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Made {
    pub tail: [f64; 2],
    pub shifted: f64,
    /// The node's interpolation bound [values, gradients, gradients through the values, through the slopes].
    pub interpolation: [f64; 4],
    pub terms: usize,
    pub beyond: bool,
    /// The piece read and the kinds' largest [value, gradient] (generator, jump, lift).
    pub piece: usize,
    pub most: [[f64; 2]; KINDS],
}

#[cfg(test)]
thread_local! {
    /// Per stage of the table node (D2, D3–D4, D5, D6, D7, D8, D9–D11's loop, D10, D11, D12) its time, the tests'
    /// profile.
    pub(crate) static STAGES: std::cell::RefCell<[(f64, f64); 16]> = const { std::cell::RefCell::new([(0.0, 0.0); 16]) };
}
#[cfg(test)]
thread_local! {
    /// The last table node as written before D12 (θ, the decay) with the `most` it read (the tests' check of `most`),
    /// kept only while `KEEP_BEFORE_D12` is set (the timings do not pay the copy).
    pub(crate) static BEFORE_D12: std::cell::RefCell<Option<(Node, [[f64; 2]; KINDS])>> = const { std::cell::RefCell::new(None) };
    pub(crate) static KEEP_BEFORE_D12: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn stage(k: usize, clock: &mut std::time::Instant, work: Work, last: &mut f64) {
    let now = std::time::Instant::now();
    STAGES.with(|s| {
        let mut s = s.borrow_mut();
        s[k].0 += (now - *clock).as_secs_f64();
        s[k].1 += work.0 - *last;
    });
    *clock = now;
    *last = work.0;
}
#[cfg(not(test))]
fn stage(_: usize, _: &mut (), _: Work, _: &mut f64) {}

/// D2–D12 (spec §8): the table node at the point into `node` (taken from the pool and started by the caller). Refused
/// where the tables do not read the point. `split` the model's split where it splits: D12 then hands the node, at −θ
/// and without the decay, to `split_into_flat`, which makes the decay after the dressing. Work: the node's `work`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn node_into(fold: &FoldPlan, tables: &Tables, point: &Point, making: Making, rule: TermsRule, inputs: &NodeInputs, split: Option<&crate::split::Split>, sc: &mut TableScratch, node: &mut Node) -> Result<Made, Refused> {
    let mut work = Work(0.0);
    #[cfg(test)]
    let mut clock = std::time::Instant::now();
    #[cfg(not(test))]
    let mut clock = ();
    let mut last = 0.0f64;
    if sc.cells_of != fold as *const FoldPlan as usize {
        sc.cells = written_cells(fold);
        sc.cells_of = fold as *const FoldPlan as usize;
    }
    // The counted work of the passes that only compare and add (most₀, most, D11's moduli and groups), by their sizes.
    let non_lift: usize = fold.tables.iter().filter(|t| making.lift || t.target != TableTarget::Lift).map(|t| (t.rows * t.cols) as usize).sum();
    let values = node.slots() * node.dimension() * node.dimension();
    let (cells, jumps) = (sc.cells.len(), node.jump.len());
    let most0_work = Work(MOVED * (values + jumps) as f64 + (3.0 + MOVED) * non_lift as f64 + 3.0 * (cells + jumps) as f64);
    let most_work = Work(3.0 * (4 * (cells + jumps) + node.lift.len()) as f64);
    // D2.
    let piece = match tables.piece_at(point.s) {
        Some(p) => p,
        None => return Err(if point.s < tables.low { Refused::Below } else { Refused::Void }),
    };
    work += read_norms(fold, tables, piece, point, sc)?;
    stage(0, &mut clock, work, &mut last);
    // D3 (the terms J < J*, the bought pair's larger: the kernel's one pass reads them), the weights, D4.
    let reach = tables.pair[0].max(tables.pair[1]).clamp(1, tables.held);
    work += atom_values(fold, point, &mut sc.x);
    stage(12, &mut clock, work, &mut last);
    work += coords(fold, point, sc, 0, reach, tables.held);
    stage(13, &mut clock, work, &mut last);
    group_weights(fold, point, sc);
    work += Work(24.0 * node.jump.len() as f64);
    stage(14, &mut clock, work, &mut last);
    // D4 needs ψ at J = 0 only (its powers are of the atoms' shifts).
    work += tail_prep(fold, tables, point, sc);
    stage(1, &mut clock, work, &mut last);
    // D5.
    let p = &tables.pieces[piece];
    let (mut t, mut dt) = (std::mem::take(&mut sc.t), std::mem::take(&mut sc.dt));
    work += chebyshev_at(p.range, p.m, point.s, &mut t, &mut dt);
    (sc.t, sc.dt) = (t, dt);
    stage(2, &mut clock, work, &mut last);
    // D6.
    let (mut cbuf, mut obuf) = (std::mem::take(&mut sc.direct), std::mem::take(&mut sc.direct_sums));
    work += direct_into(fold, &sc.x, &sc.we, (&mut cbuf, &mut obuf), node);
    (sc.direct, sc.direct_sums) = (cbuf, obuf);
    stage(3, &mut clock, work, &mut last);
    // D7 with D9 (【判定 第十三轮】): the kernel once over J < J*, the sums at each J kept (`sum_levels`); most₀ reads
    // the level J = 0 -- the same numbers as a pass of the first term alone, before any choice of J.
    work += sum_levels(fold, tables, piece, sc, making, 0, reach);
    let mut reached = reach;
    stage(4, &mut clock, work, &mut last);
    let padded: Vec<usize> = tables.segments.iter().map(|s| s.padded).collect();
    let row = tables.held + 2;
    // most₀: the values with the first term laid aside.
    let most_with = |sc: &mut TableScratch, node: &Node| -> [[f64; 2]; KINDS] {
        let (mut aside, mut aside_jump) = (std::mem::take(&mut sc.aside), std::mem::take(&mut sc.aside_jump));
        let most = most_values(fold, &sc.cells, (&sc.sums, 0), &padded, making, node, &sc.we, &mut aside, &mut aside_jump);
        (sc.aside, sc.aside_jump) = (aside, aside_jump);
        most
    };
    let most0 = most_with(sc, node);
    work += most0_work;
    // The tails [rates at j, friction at j − 1] of the given kinds: the generator's and the jumps' choose the node's
    // terms, the lift's its own (a reading is a bystander: the lift never adds a term to the generator).
    let lift_kind = kind_of(TableTarget::Lift);
    let tails_of = |sc: &TableScratch, most: &[[f64; 2]; KINDS], j: usize, lift: bool| -> [f64; 2] {
        let mut x = [0.0f64; 2];
        for k in (0..KINDS).filter(|&k| (k == lift_kind) == lift) {
            x[0] = x[0].max(tail_of(sc, k, row, j, most[k][0]));
            x[1] = x[1].max(tail_of(sc, k, row, j.saturating_sub(1), most[k][0]));
        }
        x
    };
    let tails = |sc: &TableScratch, most: &[[f64; 2]; KINDS], j: usize| tails_of(sc, most, j, false);
    // D8.
    let mut j = match rule {
        TermsRule::Exactly(j) => j.clamp(1, tables.held),
        TermsRule::Share(share) => {
            let t1 = tails(sc, &most0, 1);
            if t1[0] <= share[0] && t1[1] <= share[1] {
                1
            } else {
                let grown = 1.0 + t1[0];
                (2..=tables.held).find(|&j| {
                    let x = tails(sc, &most0, j);
                    x[0] / grown <= share[0] && x[1] / grown <= share[1]
                })
                .unwrap_or(tables.held)
            }
        }
    };
    stage(5, &mut clock, work, &mut last);
    // A J beyond J*: its terms on, continuing the pass (D3, D9).
    if j > reached {
        work += coords(fold, point, sc, reached, j, tables.held);
        work += sum_levels(fold, tables, piece, sc, making, reached, j);
        reached = j;
    }
    // D10 at the J chosen (its level) and most off the node as written; D11's check, a further term laid as its
    // increment (the next level less this one) while short.
    stage(6, &mut clock, work, &mut last);
    work += lay(fold, (&sc.sums, j - 1), &padded, Part::Dynamics, &point.grad_s, &sc.we, node);
    stage(10, &mut clock, work, &mut last);
    let mut beyond = false;
    let mut most = loop {
        let most = kinds(&sc.cells, node);
        work += most_work;
        stage(11, &mut clock, work, &mut last);
        match rule {
            TermsRule::Share(share) => {
                let x = tails(sc, &most, j);
                if x[0] <= share[0] && x[1] <= share[1] {
                    break most;
                }
                if j < tables.held {
                    if j + 1 > reached {
                        work += coords(fold, point, sc, reached, j + 1, tables.held);
                        work += sum_levels(fold, tables, piece, sc, making, reached, j + 1);
                        reached = j + 1;
                    }
                    // The increment J = j alone: level j less level j − 1, laid as one level.
                    let increment: Vec<Vec<f64>> = sc
                        .sums
                        .iter()
                        .enumerate()
                        .map(|(k, v)| if v.is_empty() { Vec::new() } else { level(&sc.sums, k, padded[k], j).iter().zip(level(&sc.sums, k, padded[k], j - 1)).map(|(a, b)| a - b).collect() })
                        .collect();
                    work += lay(fold, (&increment, 0), &padded, Part::Dynamics, &point.grad_s, &sc.we, node);
                    j += 1;
                } else {
                    beyond = true;
                    break most;
                }
            }
            TermsRule::Exactly(_) => break most,
        }
    };
    stage(7, &mut clock, work, &mut last);
    // The lift at its own terms (with the lift): the least J whose lift tails are within the share on the first term's
    // sizes (D8's look-ahead on the lift's kind), the given J under `Exactly`; its sums continued as far, the lift laid
    // there. The generator above is laid already and is not touched: a lifted node's generator is the unlifted one's.
    let mut lift_terms = None;
    if making.lift {
        let j_lift = match rule {
            TermsRule::Exactly(_) => j,
            TermsRule::Share(share) => (1..=tables.held)
                .find(|&jl| {
                    let x = tails_of(sc, &most0, jl, true);
                    x[0] <= share[0] && x[1] <= share[1]
                })
                .unwrap_or(tables.held),
        };
        if j_lift > reached {
            work += coords(fold, point, sc, reached, j_lift, tables.held);
            work += sum_levels(fold, tables, piece, sc, making, reached, j_lift);
            reached = j_lift;
        }
        work += lay(fold, (&sc.sums, j_lift - 1), &padded, Part::Lift, &point.grad_s, &sc.we, node);
        // Its tail there, absolute (the largest group's, over no most): the reading's account, not the node's deviation.
        node.lift_tail = tail_of(sc, lift_kind, row, j_lift, 1.0);
        lift_terms = Some(j_lift);
        most[lift_kind] = lift_most(node);
        work += Work(3.0 * node.lift.len() as f64);
    }
    let _ = reached;
    // D11: the deviation (spec §4) of the dynamics -- the lift is read, it does not move the trajectory.
    let tail = tails(sc, &most, j);
    let (interpolation, lift_interpolation) = interpolation(fold, tables, piece, point, sc, j, lift_terms, &most);
    // The lift's interpolation bound, absolute on each element, beside its tail: the reading's account (the shown rows').
    node.lift_tail += lift_interpolation;
    {
        // Per family and term its moduli (four a coordinate), per table and term twelve.
        let terms = j.min(tables.held);
        let coordinates: usize = fold.families.iter().map(|f| f.rank as usize * if matches!(f.kind, crate::fold::FamilyKind::Leg) { 1 } else { terms }).sum();
        let tabled = fold.tables.iter().filter(|t| making.lift || t.target != TableTarget::Lift).count();
        work += Work(4.0 * ELEMENTARY * coordinates as f64 + 12.0 * (tabled * terms) as f64);
    }
    let r_p = p.sample_norms.iter().copied().fold(0.0, f64::max);
    let x_tw = r_p * point.s * inputs.truncation[0];
    let eps = p.moved[0] + if x_tw < 1.0 { x_tw / (1.0 - x_tw) } else { f64::INFINITY };
    let rho = sc.rho.iter().copied().fold(0.0, f64::max);
    let mut shifted = 0.0f64;
    for k in (0..KINDS).filter(|&k| k != lift_kind) {
        if most[k][0] > 0.0 {
            shifted = shifted.max(eps / (1.0 - rho) * tail_of(sc, k, row, row - 1, most[k][0]));
        }
    }
    let w_most = sc.weights.iter().copied().fold(0.0, f64::max);
    let x_w = if most[1][0] > 0.0 && inputs.member_spread < 1.0 {
        let eps_w = 1.5 * inputs.member_spread * (1.0 + inputs.member_spread).sqrt();
        eps_w * tail_of(sc, 1, row, 0, most[1][0])
    } else if most[1][0] > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let direct_tw = {
        let g = if most[0][0] > 0.0 { point.s * inputs.truncation[0] / most[0][0] } else { 0.0 };
        let l = if most[1][0] > 0.0 { point.s.sqrt() * w_most * inputs.truncation[1] / most[1][0] } else { 0.0 };
        g.max(l)
    };
    let whole = shifted + tables.dropped + x_w + direct_tw;
    node.deviation = [tail[0] + interpolation[0] + whole, tail[1] + interpolation[1] + whole];
    stage(8, &mut clock, work, &mut last);
    #[cfg(test)]
    if KEEP_BEFORE_D12.with(|k| k.get()) {
        BEFORE_D12.with(|b| *b.borrow_mut() = Some((node.clone(), most)));
    }
    // D12.
    let n = node.dimension();
    for (a, &f) in fold.frame_diagonal.iter().enumerate().take(n) {
        node.elements[a * n + a] += C64::real(f);
    }
    work += match split {
        Some(sp) if sp.split => {
            let layout = node.layout.clone();
            crate::split::split_into_flat(sp, &layout, node)
        }
        _ => node.finish_decay(),
    };
    stage(9, &mut clock, work, &mut last);
    // The node's work is this sum (D12's decay, which also counts itself on the node, once).
    node.work = work;
    Ok(Made { tail, shifted, interpolation, terms: j, beyond, piece, most })
}

#[cfg(test)]
mod tests {
    use super::super::fit::testing::{exact, plan};
    use super::super::fit::{block_drifts, bounded, fill, Residuals, Run, Samples};
    use super::*;
    use crate::fold::{AtomKind, AtomTerm, Atoms};
    use crate::node::flat::NodeLayout;
    use crate::structure::Beat;
    use std::sync::Arc;

    /// The hand-made plan with two atoms (the amplitude family's and the leg family's), its tables bought on one piece
    /// [0.5, 1] at O terms.
    fn bought(orders: usize) -> (FoldPlan, Tables) {
        let mut p = plan();
        let atom = |kind| AtomTerm { kind, key: vec![0], factor: 0, coefficient: 0, scale: C64::ONE, matrix: Vec::new(), fast: [0, 0] };
        p.atoms = Arc::new(Atoms { atoms: vec![atom(AtomKind::Coupling { beam: 0 }), atom(AtomKind::Adjoint { beam: 0 })], ..Atoms::empty() });
        p.families[1].atoms = vec![1];
        p.families[0].shifts = vec![0.05];
        let residuals = Residuals { delta_g: vec![[1e-9, 0.0]], gradient: vec![0.0], delta_e: vec![[0.0, 0.0]] };
        let (drift, _) = block_drifts(&p).unwrap();
        let run = Run { plan: &p, residuals: &residuals, drift, reach_rho: 0.1 };
        let mut cache = Samples::new(&p, None);
        let (piece, _) = bounded(&run, &mut cache, 0.5, 1.0, orders, 9).unwrap();
        let (coef, _) = fill(&p, &mut cache, &piece, orders).unwrap();
        let segments = coef
            .into_iter()
            .enumerate()
            .map(|(k, c)| {
                let (rank_w, rank_z) = ranks(&p, k);
                SegmentTable { rank_w, rank_z, padded: p.segments[k].padded as usize, offset: vec![0, c.len()], coef: c }
            })
            .collect();
        let tp = TablePiece { range: piece.range, void: false, m: piece.m, samples: piece.samples, sample_norms: piece.sample_norms, drift: piece.drift, moved: piece.moved, worst: piece.worst, bounds: piece.bounds };
        let tables = Tables { held: orders, low: 0.5, pieces: vec![tp], segments, dropped: 0.0, share: [1e-6, 1e-4], pair: [2, 2], refused: AtomicU64::new(0), beyond: AtomicU64::new(0) };
        (p, tables)
    }

    fn point(s: f64, x: C64) -> Point {
        Point { r: [0.0; 3], kappa: [0.0; 3], t: 0.0, s, grad_s: [0.1, 0.0, 0.0], factors: vec![(x, [C64::new(0.2, 0.0), C64::ZERO, C64::ZERO])], coefficients: vec![1.0], members: vec![vec![0.0], vec![0.0]], tweezer_delta: 0.0, tweezer_terms: 0 }
    }

    /// The table node's generator equals the exact fold's value Re(φ·ψ·L R(z₀ − shift) U) within its deviation (times
    /// its most), at exactly J and at the share; below the tables it is refused.
    #[test]
    fn read_table_node_within_its_deviation() {
        let (fold, tables) = bought(4);
        let layout = Arc::new(NodeLayout { n: 1, beats: vec![Beat { coordinates: vec![0], value: 0.0 }], clears: (0..4).collect(), ..Default::default() });
        let x = C64::new(0.7, 0.2);
        let inputs = NodeInputs { truncation: [0.0, 0.0], member_spread: 0.0 };
        for s in [0.55, 0.8, 1.0] {
            let pt = point(s, x);
            // The exact value: Σ_J shift^J F_J to convergence.
            let shift: f64 = 0.05;
            let mut sum = C64::ZERO;
            for j in 0..40 {
                sum += exact(&fold, s, j) * shift.powi(j as i32);
            }
            let truth = (x * x * sum).re;
            for rule in [TermsRule::Exactly(3), TermsRule::Share(tables.share)] {
                let mut node = Node::template(&layout);
                node.start([0.0; 3], [0.0; 3], 0.0, Making::default());
                let mut sc = TableScratch::default();
                let made = node_into(&fold, &tables, &pt, Making::default(), rule, &inputs, None, &mut sc, &mut node).unwrap();
                let got = node.elements[0].re;
                let err = (got - truth).abs();
                let most = node.elements[0].abs();
                assert!(err <= node.deviation()[0] * most * (1.0 + 1e-12) + 1e-15, "s {s} {rule:?}: {err:e} > {:e}·{most:e} (J {})", node.deviation()[0], made.terms);
            }
        }
        let mut node = Node::template(&layout);
        let mut sc = TableScratch::default();
        assert_eq!(node_into(&fold, &tables, &point(0.3, x), Making::default(), TermsRule::Exactly(2), &inputs, None, &mut sc, &mut node), Err(Refused::Below));
    }
}

/// The node's tails [rates at J, friction at J − 1] at any J, past the table's terms too (spec §2.4 `terms_for`: the
/// tails are geometric in J), from the scratch a node at the point left (its norms, ρ, atom values, φ) and its kinds'
/// largest. Work: Σ_z Σ_a 4 + Σ_t 4.
pub(crate) fn tails_at(fold: &FoldPlan, point: &Point, sc: &TableScratch, j: usize, most: &[[f64; 2]; KINDS], making: Making) -> [f64; 2] {
    let side = |n: usize| -> f64 {
        let counts = group_counts(fold);
        let mut grouped: Vec<Vec<f64>> = counts.iter().map(|&c| vec![0.0; c]).collect();
        let power: Vec<f64> = fold
            .amplitudes
            .iter()
            .enumerate()
            .map(|(z, sum)| {
                let f = sum.family as usize;
                fold.families[f].atoms.iter().enumerate().fold(0.0, |acc, (i, &a)| {
                    let x = sc.x[a as usize].0.abs() * sum.column_norms.get(i).copied().unwrap_or(0.0);
                    let ra = shift_at(fold, point, f, i).abs() * sc.norms[z];
                    if ra < 1.0 {
                        acc + x * ra.powi(n as i32) / (1.0 - ra)
                    } else {
                        f64::INFINITY
                    }
                })
            })
            .collect();
        for (ti, t) in fold.tables.iter().enumerate() {
            let kind = kind_of(t.target);
            let w_t = if kind == 1 { sc.weights.get(t.group as usize).copied().unwrap_or(1.0) } else { 1.0 };
            grouped[kind][t.group as usize] += w_t * sc.scale[ti] * power[t.amplitude as usize];
        }
        (0..KINDS)
            .filter(|&k| k != 2 || making.lift)
            .map(|k| if most[k][0] > 0.0 { grouped[k].iter().copied().fold(0.0, f64::max) / most[k][0] } else { 0.0 })
            .fold(0.0, f64::max)
    };
    [side(j), side(j.saturating_sub(1))]
}

#[cfg(test)]
mod direct_tests {
    use super::*;

    /// D6's vector sums against the plain sums element by element: on odd and even counts, one basis vector and more
    /// than a block of them, equal to rounding (relative 1e-14 of the largest).
    #[test]
    fn read_direct_sums_are_the_plain_sums() {
        let z = |k: usize| C64::new(((k * 7919) % 101) as f64 / 50.0 - 1.0, ((k * 104729) % 97) as f64 / 48.0 - 1.0);
        for (r, count) in [(1usize, 7usize), (2, 8), (3, 1), (11, 13)] {
            let c: Vec<(C64, [C64; 3])> = (0..r).map(|k| (z(4 * k), [z(4 * k + 1), z(4 * k + 2), z(4 * k + 3)])).collect();
            let basis: Vec<Vec<C64>> = (0..r).map(|k| (0..count).map(|e| z(1000 + k * 31 + e)).collect()).collect();
            let mut out = vec![(C64::ZERO, [C64::ZERO; 3]); count];
            unsafe { direct_sums(&c, &basis, count, &mut out) };
            for e in 0..count {
                let (mut v, mut g) = (C64::ZERO, [C64::ZERO; 3]);
                for k in 0..r {
                    v += c[k].0 * basis[k][e];
                    for i in 0..3 {
                        g[i] += c[k].1[i] * basis[k][e];
                    }
                }
                let scale = v.abs().max(g.iter().map(|x| x.abs()).fold(0.0, f64::max)).max(1.0);
                assert!((out[e].0 - v).abs() <= 1e-14 * scale, "r {r} count {count} value {e}");
                for i in 0..3 {
                    assert!((out[e].1[i] - g[i]).abs() <= 1e-14 * scale, "r {r} count {count} gradient {i} {e}");
                }
            }
        }
    }
}
