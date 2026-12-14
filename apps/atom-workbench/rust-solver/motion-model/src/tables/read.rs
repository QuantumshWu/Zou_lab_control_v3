//! The bought tables' data and the table node (spec `13_node.md` §2.5, §3.1–§3.4, §4, §8, §9): D2–D12 on the fold's
//! plan, the point's coefficients (D1) given. The point fold writes through the same functions (`direct_into`, `lay`,
//! `finish`; 12 §7.2 N7).

use motion_core::larger;
use motion_core::smaller;
use super::fit::ranks;
use super::kernel::{sum_terms_levels, KernelSource, Taken, Term, ROWS};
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
    pub padded: usize,
    /// Per piece its start in `coef` (pieces + 1 entries; a void piece's length 0).
    pub offset: Vec<usize>,
    pub coef: Vec<f64>,
}

/// The bought tables (spec §2.5).
#[derive(Debug)]
pub struct Tables {
    /// The identity the per-thread caches key on (`crate::uid`).
    pub(crate) uid: crate::uid::Uid,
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
    /// The step's lean node's terms [generator, jump] (`crate::lean`), read once at the purchase on its points: the
    /// most any of them asks per kind (`Made::kind_terms`). 0: none read (the full node everywhere).
    pub(crate) lean_j: [usize; 2],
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
        let lean = if self.lean_j[0] > 0 { format!("; lean terms (generator, jump) {:?}", self.lean_j) } else { String::new() };
        format!(
            "{} pieces ({} void) from s = {:.4}, bounds at most [{:.1e}, {:.1e}]: {}; terms held {}, chosen {:?}, share [{:.2e}, {:.2e}], dropped {:.1e}{lean}",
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
    /// Per leg its Σ_k |φ_k|·n_k at the node (`tail_prep`), taken at its first table.
    leg_scale: Vec<Option<f64>>,
    /// Per atom its |x| at the node (`tail_prep`), taken at its first amplitude sum.
    x_abs: Vec<Option<f64>>,
    /// Per kind (0 generator, 1 jump, 2 lift) and group: [J·(O + 2)] grouped tails.
    grouped: [Vec<f64>; 3],
    /// Per kind and J the largest over its groups of grouped[J] (`tail_of`), none where the kind has no group.
    grouped_top: [Vec<f64>; 3],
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
    /// The lean node's single-precision tables, per (piece, segment, terms) (`LeanSeg`), and its ten sum rows.
    lean_segs: Vec<((usize, usize, usize), LeanSeg)>,
    lean_acc: Vec<f64>,
    /// The tables `lean_segs` were read from (a model's clones share its scratch, each its own tables).
    lean_of: usize,
    /// Per non-lift segment, the value and gradient bounds accumulated from the
    /// terms of this node, including any increment requested by the tail check.
    lean_bounds: Vec<[f64; 2]>,
    /// Per (piece, segment, j0, j) its place in `lean_segs` (u32::MAX: not made yet), (held + 1)² a segment
    /// (`lean_slot`): the lay and its error bound take a segment by index, not by a search of `lean_segs`.
    lean_index: Vec<u32>,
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
    /// cells `most` scans (`written_cells`); made once for the plan whose address `cells_of` holds, as are `pairs`.
    cells: Vec<u32>,
    cells_of: usize,
    /// Per amplitude sum whether a lift table reads it (`tail_prep` on a reading's lift alone), made with `cells`.
    lift_amplitudes: Vec<bool>,
    /// The jump elements' distinct weight pairs (`group_weights`) and each pair's W_e at the point.
    pairs: WeightPairs,
    pair_w: Vec<f64>,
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
            .fold(f64::INFINITY, smaller);
        let f = sum.family as usize;
        let delta = (0..fold.families[f].atoms.len()).map(|i| shift_at(fold, point, f, i).abs()).fold(0.0, larger);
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
/// `lift_only` (a reading's lift alone, whose only reader of these is the lift's tail): the lift's amplitude sums'
/// powers and the lift's groups alone; the rest left zero. Work: Σ_z Σ_a (O + 2) + 4·tables + Σ_t 2(O + 2), over what
/// is made.
fn tail_prep(fold: &FoldPlan, tables: &Tables, point: &Point, sc: &mut TableScratch, lift_only: bool) -> Work {
    let row = tables.held + 2;
    let nz = fold.amplitudes.len();
    sc.powers.clear();
    sc.powers.resize(nz * row, 0.0);
    let mut work = 0usize;
    // An atom's |x_a| is the same in every amplitude sum on its family: taken once per atom, at its first sum.
    sc.x_abs.clear();
    sc.x_abs.resize(sc.x.len(), None);
    for (z, sum) in fold.amplitudes.iter().enumerate() {
        if lift_only && !sc.lift_amplitudes[z] {
            continue;
        }
        let f = sum.family as usize;
        let fam = &fold.families[f];
        for (i, &a) in fam.atoms.iter().enumerate() {
            let x = *sc.x_abs[a as usize].get_or_insert_with(|| sc.x[a as usize].0.abs()) * sum.column_norms.get(i).copied().unwrap_or(0.0);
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
    // A leg's Σ_k |φ_k|·n_k depends on the leg alone: taken once per leg, at its first table (many tables share a leg).
    sc.leg_scale.clear();
    sc.leg_scale.resize(fold.legs.len(), None);
    for t in &fold.tables {
        if lift_only && t.target != TableTarget::Lift {
            sc.scale.push(f64::NAN);
            continue;
        }
        let z = t.amplitude as usize;
        let legs = match t.leg {
            Some(w) => *sc.leg_scale[w as usize].get_or_insert_with(|| {
                let leg = &fold.legs[w as usize];
                let f = leg.family as usize;
                (0..fold.families[f].rank as usize).map(|k| sc.phi[f][k].0.abs() * leg.row_norms.get(k).copied().unwrap_or(0.0)).sum()
            }),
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
    for (top, g) in sc.grouped_top.iter_mut().zip(&sc.grouped) {
        top.clear();
        if !g.is_empty() {
            top.extend((0..row).map(|j| (0..g.len() / row).map(|i| g[i * row + j]).fold(0.0, larger)));
        }
    }
    Work(work as f64)
}

/// The largest over a kind's groups of grouped[J]/most: the largest grouped[J] (`TableScratch::grouped_top`) over
/// most. A division by most > 0 keeps the order of its numbers (a correctly rounded quotient is monotone), and a NaN
/// stays a NaN, so the largest quotient is the quotient of the largest, to the bit.
fn tail_of(sc: &TableScratch, kind: usize, j: usize, most: f64) -> f64 {
    if most == 0.0 {
        return 0.0;
    }
    let top = &sc.grouped_top[kind];
    if top.is_empty() { 0.0 } else { top[j] / most }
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
        if (seg.target == TableTarget::Lift && !making.lift) || (making.lift_only && seg.target != TableTarget::Lift) {
            continue;
        }
        let st = &tables.segments[k];
        let padded = st.padded;
        // The lift's reader takes its values alone (`Ctx::rows`): its segments' sums are the value rows.
        let taken = if seg.target == TableTarget::Lift { Taken::Values } else { Taken::All };
        if j0 == 0 {
            // The levels are written whole by the pass before they are read: sized, not cleared.
            if sc.sums[k].len() != held * ROWS * padded {
                sc.sums[k].resize(held * ROWS * padded, 0.0);
            }
            // The running sums start at zero in the rows the pass takes; the others it neither reads nor writes.
            let rows = match taken {
                Taken::All => ROWS,
                Taken::Values => 2,
            };
            sc.whole[k].resize(ROWS * padded, 0.0);
            sc.whole[k][..rows * padded].fill(0.0);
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
        let src = KernelSource { table, m: p.m, padded, t: &sc.t, dt: &sc.dt };
        let terms = std::mem::take(&mut sc.terms);
        let block = ROWS * padded;
        work += sum_terms_levels(&src, &terms, &sc.after, &mut sc.sums[k][j0 * block..j1 * block], &mut sc.whole[k], taken);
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
/// Lift its value alone at row·n + col (its sums are the value rows, `Taken::Values`). Additive: sums of further terms
/// alone lay their increment. Work: per element 3 + 8·`MOVED`, a lift element 3 + 2·`MOVED`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lay(fold: &FoldPlan, (sums, at): (&[Vec<f64>], usize), part: Part, grad_s: &[f64; 3], we: &[f64], node: &mut Node) -> Work {
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let (mut count, mut values) = (0usize, 0usize);
    for t in &fold.tables {
        let seg = &fold.segments[t.segment as usize];
        if (seg.target == TableTarget::Lift) != (part == Part::Lift) {
            continue;
        }
        let padded = fold.segments[t.segment as usize].padded as usize;
        let sum = level(sums, t.segment as usize, padded, at);
        let size = (t.rows * t.cols) as usize;
        let offset = t.offset as usize;
        // One loop per target, the target's own operations on each placed element in the elements' order.
        match t.target {
            TableTarget::Lift => {
                let (re, im) = (&sum[offset..offset + size], &sum[padded + offset..padded + offset + size]);
                for ((&place, &re), &im) in t.place[..size].iter().zip(re).zip(im) {
                    if place != u32::MAX {
                        node.lift[place as usize] += C64::new(re, im);
                        values += 1;
                    }
                }
            }
            TableTarget::Generator => {
                for e in (0..size).filter(|&e| t.place[e] != u32::MAX) {
                    let (place, conj) = (t.place[e] as usize, t.conjugate_place[e] as usize);
                    let (v, g) = element(sum, padded, offset + e, grad_s);
                    node.elements[place] += v * 0.5;
                    node.elements[conj] += v.conj() * 0.5;
                    for i in 0..3 {
                        let off = (1 + i) * slots * n2;
                        node.elements[off + place] += g[i] * 0.5;
                        node.elements[off + conj] += g[i].conj() * 0.5;
                    }
                    count += 1;
                }
            }
            TableTarget::Jump => {
                for e in (0..size).filter(|&e| t.place[e] != u32::MAX) {
                    let place = t.place[e] as usize;
                    let (v, g) = element(sum, padded, offset + e, grad_s);
                    let w = we[place];
                    node.jump[place] += v.scale(w);
                    for i in 0..3 {
                        node.jump_grad[place][i] += g[i].scale(w);
                    }
                    count += 1;
                }
            }
        }
    }
    Work((3.0 + 8.0 * MOVED) * count as f64 + (3.0 + 2.0 * MOVED) * values as f64)
}

/// D6's direct terms (spec 12 §5.9): each direct output's value Σ_k (Σ_atoms coords·x)·basis_k at its places (every
/// element its own place, a jump element times its W_e, as the point fold writes them; a masked place skipped). `c`
/// and `out` the coefficients' and the elements' buffers (`direct_sums`). Work: per atom and basis vector, and per
/// element and basis vector, four `COMPLEX` (the value and three gradients).
pub(crate) fn direct_into(fold: &FoldPlan, x: &[(C64, [C64; 3])], we: &[f64], (c, out): (&mut Vec<(C64, [C64; 3])>, &mut Vec<(C64, [C64; 3])>), node: &mut Node) -> Work {
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let mut work = 0usize;
    if crate::lean::step_node() {
        // the step's node (`crate::lean`): one flat program. SAFETY: AVX2 and FMA in the build; the bounds checked
        // inside.
        return unsafe { direct_flat(fold, x, we, slots * n2, node) };
    }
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

/// D6, one direct output, both of its sums by one kernel: "a complex number times four complex numbers
/// (value, three gradients) added on", the four as two 256-bit vectors, with their swapped copy kept beside, so a term
/// is two broadcasts and four FMAs (the products' z.re and z.im halves kept apart, joined by one add-subtract per
/// output). First c_k = Σ_i q_ik·x_i (atoms), then per element Σ_k basis_k[e]·c_k, added straight to the node's places
/// (the jump's weighed). `block` is the node's slots·n².
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn direct_fast(d: &crate::fold::Direct, x: &[(C64, [C64; 3])], we: &[f64], block: usize, node: &mut Node) {
    use std::arch::x86_64::*;
    const R: usize = 16;
    let r = d.basis.len();
    let count = d.places.len();
    assert!(r <= R && d.basis.iter().all(|b| b.len() >= count) && d.coords.iter().all(|q| q.len() >= r) && d.atoms.iter().all(|&a| (a as usize) < x.len()));
    if d.target == TableTarget::Lift {
        return;
    }
    #[inline(always)]
    unsafe fn four(z: &(C64, [C64; 3])) -> ([__m256d; 2], [__m256d; 2]) {
        let lo = _mm256_set_pd(z.1[0].im, z.1[0].re, z.0.im, z.0.re);
        let hi = _mm256_set_pd(z.1[2].im, z.1[2].re, z.1[1].im, z.1[1].re);
        ([lo, hi], [_mm256_permute_pd(lo, 0b0101), _mm256_permute_pd(hi, 0b0101)])
    }
    // acc (z.re halves a, z.im halves b) += q·X
    #[inline(always)]
    unsafe fn onto(a: &mut [__m256d; 2], b: &mut [__m256d; 2], q: C64, xs: &([__m256d; 2], [__m256d; 2])) {
        let (qr, qi) = (_mm256_set1_pd(q.re), _mm256_set1_pd(q.im));
        a[0] = _mm256_fmadd_pd(qr, xs.0[0], a[0]);
        a[1] = _mm256_fmadd_pd(qr, xs.0[1], a[1]);
        b[0] = _mm256_fmadd_pd(qi, xs.1[0], b[0]);
        b[1] = _mm256_fmadd_pd(qi, xs.1[1], b[1]);
    }
    let z = _mm256_setzero_pd();
    // only the r coefficients in use are written (zeroing R of them a call costs more than the sums on small outputs)
    let mut c: [std::mem::MaybeUninit<([__m256d; 2], [__m256d; 2])>; R] = [const { std::mem::MaybeUninit::uninit() }; R];
    for k in 0..r {
        let (mut a, mut b) = ([z; 2], [z; 2]);
        for (i, &at) in d.atoms.iter().enumerate() {
            onto(&mut a, &mut b, *d.coords.get_unchecked(i).get_unchecked(k), &four(x.get_unchecked(at as usize)));
        }
        let lo = _mm256_addsub_pd(a[0], b[0]);
        let hi = _mm256_addsub_pd(a[1], b[1]);
        c.get_unchecked_mut(k).write(([lo, hi], [_mm256_permute_pd(lo, 0b0101), _mm256_permute_pd(hi, 0b0101)]));
    }
    let jump = d.target == TableTarget::Jump;
    let el = node.elements.as_mut_ptr() as *mut f64;
    let (jv, jg) = (node.jump.as_mut_ptr() as *mut f64, node.jump_grad.as_mut_ptr() as *mut f64);
    let (ne, nj) = (node.elements.len(), node.jump.len());
    for e in 0..count {
        let place = *d.places.get_unchecked(e);
        if place == u32::MAX {
            continue;
        }
        let (mut a, mut b) = ([z; 2], [z; 2]);
        for k in 0..r {
            onto(&mut a, &mut b, *d.basis.get_unchecked(k).get_unchecked(e), c.get_unchecked(k).assume_init_ref());
        }
        let (lo, hi) = (_mm256_addsub_pd(a[0], b[0]), _mm256_addsub_pd(a[1], b[1]));
        let p = place as usize;
        if jump {
            assert!(p < nj);
            let w = _mm256_set1_pd(*we.get_unchecked(p));
            let (lo, hi) = (_mm256_mul_pd(lo, w), _mm256_mul_pd(hi, w));
            let v = jv.add(2 * p);
            _mm_storeu_pd(v, _mm_add_pd(_mm_loadu_pd(v), _mm256_castpd256_pd128(lo)));
            let g = jg.add(6 * p);
            _mm_storeu_pd(g, _mm_add_pd(_mm_loadu_pd(g), _mm256_extractf128_pd(lo, 1)));
            _mm256_storeu_pd(g.add(2), _mm256_add_pd(_mm256_loadu_pd(g.add(2)), hi));
        } else {
            assert!(3 * block + p < ne);
            let parts = [_mm256_castpd256_pd128(lo), _mm256_extractf128_pd(lo, 1), _mm256_castpd256_pd128(hi), _mm256_extractf128_pd(hi, 1)];
            for (i, v) in parts.into_iter().enumerate() {
                let o = el.add(2 * (i * block + p));
                _mm_storeu_pd(o, _mm_add_pd(_mm_loadu_pd(o), v));
            }
        }
    }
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
fn most_values(fold: &FoldPlan, cells: &[u32], (sums, at): (&[Vec<f64>], usize), making: Making, node: &Node, sc_we: &[f64], aside: &mut Vec<C64>, aside_jump: &mut Vec<C64>) -> [[f64; 2]; KINDS] {
    let values = node.slots() * node.dimension() * node.dimension();
    aside.clear();
    aside.extend_from_slice(&node.elements[..values]);
    aside_jump.clear();
    aside_jump.extend_from_slice(&node.jump);
    for t in &fold.tables {
        if t.target == TableTarget::Lift {
            continue;
        }
        let pd = fold.segments[t.segment as usize].padded as usize;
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
                TableTarget::Lift => {}
            }
        }
    }
    // The largest |z|², its root once (as `kinds`).
    let mut most = [[0.0f64; 2]; KINDS];
    most[0][0] = widest(cells.len(), |i| aside[cells[i] as usize].norm_sqr(), f64::max);
    most[1][0] = widest(aside_jump.len(), |i| aside_jump[i].norm_sqr(), larger);
    for k in most.iter_mut().take(2) {
        k[0] = k[0].sqrt();
    }
    if making.lift {
        most[2][0] = lift_level_most(fold, (sums, at));
    }
    most
}

/// The largest of x(i), i < n, as `join` folds it from zero (`f64::max` or `larger`, the caller's own fold): four
/// running folds side by side, joined at the end. One running fold is one chain of dependent comparisons, about seven
/// cycles a number; a largest value does not depend on the order it is taken in, so the four give its number.
#[inline(always)]
fn widest(n: usize, x: impl Fn(usize) -> f64, join: impl Fn(f64, f64) -> f64) -> f64 {
    let mut m = [0.0f64; 4];
    let whole = n - n % 4;
    for i in (0..whole).step_by(4) {
        for (k, m) in m.iter_mut().enumerate() {
            *m = join(*m, x(i + k));
        }
    }
    for i in whole..n {
        m[i - whole] = join(m[i - whole], x(i));
    }
    join(join(m[0], m[1]), join(m[2], m[3]))
}

/// The lift's largest value modulus at a level of the sums (`most_values`' lift part, D8's look-ahead on the lift's
/// kind): the largest |v|² over the lift tables' written elements, its root once.
fn lift_level_most(fold: &FoldPlan, (sums, at): (&[Vec<f64>], usize)) -> f64 {
    let mut lift = 0.0f64;
    for t in fold.tables.iter().filter(|t| t.target == TableTarget::Lift) {
        let pd = fold.segments[t.segment as usize].padded as usize;
        let sum = level(sums, t.segment as usize, pd, at);
        let (size, offset) = ((t.rows * t.cols) as usize, t.offset as usize);
        let (re, im, place) = (&sum[offset..offset + size], &sum[pd + offset..pd + offset + size], &t.place[..size]);
        // a masked element as zero: below every modulus, it moves no maximum
        lift = lift.max(widest(size, |e| if place[e] == u32::MAX { 0.0 } else { C64::new(re[e], im[e]).norm_sqr() }, f64::max));
    }
    lift.sqrt()
}

/// The lift at its own terms (a node made with the lift): the least J whose lift tails [at J, at J − 1] are within the
/// share on the first term's largest lift value `most0` (D8's look-ahead on the lift's kind), `j` under `Exactly`; its
/// sums continued as far, the lift laid there, its tail there (absolute: the largest group's, over no most -- the
/// reading's account, not the node's deviation). The generator is not touched: a lifted node's generator is the
/// unlifted one's. Returns the work and J_lift.
#[allow(clippy::too_many_arguments)]
fn lift_into(fold: &FoldPlan, tables: &Tables, piece: usize, point: &Point, sc: &mut TableScratch, making: Making, rule: TermsRule, j: usize, most0: f64, reached: &mut usize, node: &mut Node) -> (Work, usize) {
    let lift_kind = kind_of(TableTarget::Lift);
    let mut work = Work(0.0);
    let j_lift = match rule {
        TermsRule::Exactly(_) => j,
        TermsRule::Share(share) => (1..=tables.held)
            .find(|&jl| 0.0f64.max(tail_of(sc, lift_kind, jl, most0)) <= share[0] && 0.0f64.max(tail_of(sc, lift_kind, jl - 1, most0)) <= share[1])
            .unwrap_or(tables.held),
    };
    if j_lift > *reached {
        work += coords(fold, point, sc, *reached, j_lift, tables.held);
        work += sum_levels(fold, tables, piece, sc, making, *reached, j_lift);
        *reached = j_lift;
    }
    work += lay(fold, (&sc.sums, j_lift - 1), Part::Lift, &point.grad_s, &sc.we, node);
    node.lift_tail = tail_of(sc, lift_kind, j_lift, 1.0);
    work += Work(3.0 * node.lift.len() as f64);
    (work, j_lift)
}

/// The lift's largest moduli [value, gradient] on the node as written (`kinds`' lift part): the value's; the lift has
/// no gradient (its reader takes none), so zero; both zero without the lift.
fn lift_most(node: &Node) -> [f64; 2] {
    [widest(node.lift.len(), |i| node.lift[i].norm_sqr(), larger).sqrt(), 0.0]
}

/// most (spec §3.2, the s₂′ denominator; PLAN l.265): the largest moduli per kind [value, gradient] on the node as
/// written, the tables' and directs' terms in and before θ and the decay -- the generator's entries the tables (places
/// and conjugate places) and directs write, the jump elements (weighed), the lift. One pass over the written places,
/// the largest |z|² taken and its root once (the prototype's `largest`, impl-n fold_tabled.rs l.455–476). Work: three
/// per number scanned (counted by the caller, `node_into`).
pub(crate) fn kinds(cells: &[u32], node: &Node) -> [[f64; 2]; KINDS] {
    [kind_most(cells, node, 0), kind_most(cells, node, 1), kind_most(cells, node, 2)]
}

/// `kinds` of one kind (0 the generator, 1 the jumps, 2 the lift): its largest moduli [value, gradient] on the node as
/// written. The generator's and the jumps' by `largest_sq` (four moduli a step), the gradients' as the largest over
/// their three components together (the largest of the three per element, then over the elements, is the same
/// number); the lift's by `widest` with `larger` (a NaN carried).
fn kind_most(cells: &[u32], node: &Node, kind: usize) -> [f64; 2] {
    let sn2 = node.slots() * node.dimension() * node.dimension();
    let sq = match kind {
        0 => {
            let rows: [&[C64]; 4] = std::array::from_fn(|i| &node.elements[i * sn2..(i + 1) * sn2]);
            let [value, x, y, z] = largest_sq_at(rows, cells);
            [value, x.max(y).max(z)]
        }
        1 => {
            let jumps = node.jump.len().min(node.jump_grad.len());
            [largest_sq(&node.jump[..jumps]), largest_sq(node.jump_grad[..jumps].as_flattened())]
        }
        // The lift: its values (it has no gradient).
        _ => [widest(node.lift.len(), |i| node.lift[i].norm_sqr(), larger), 0.0],
    };
    sq.map(f64::sqrt)
}

/// The largest |z|² over `z`, from zero, a NaN skipped: the number `widest(z.len(), |i| z[i].norm_sqr(), f64::max)`
/// gives. Eight moduli a step on two vectors of four: the real and imaginary parts apart (`unpack`), each squared and
/// the two added (re·re + im·im, rounded as `norm_sqr` rounds them, no fused multiply-add), the largest kept by
/// `max_pd(x, acc)`, which keeps acc where x is NaN as `f64::max` does; the rest one by one. A largest value does not
/// depend on the order it is taken in, so the number is `widest`'s (same bits).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn largest_sq(z: &[C64]) -> f64 {
    let whole = z.len() - z.len() % 8;
    let p = z.as_ptr() as *const f64;
    // SAFETY: C64 is two f64 side by side, re first (`repr(C)`); every load lies within z (i + 8 ≤ whole); AVX2 in the
    // build.
    let mut m = unsafe {
        let mut acc = [std::arch::x86_64::_mm256_setzero_pd(); 2];
        for i in (0..whole).step_by(8) {
            for (h, acc) in acc.iter_mut().enumerate() {
                let q = p.add(2 * (i + 4 * h));
                *acc = four_sq_onto(std::arch::x86_64::_mm256_loadu_pd(q), std::arch::x86_64::_mm256_loadu_pd(q.add(4)), *acc);
            }
        }
        lanes_largest(acc)
    };
    for x in &z[whole..] {
        m = m.max(x.norm_sqr());
    }
    m
}

/// The same cells in every row. Validate the indices once and reuse each group of
/// four in all rows, retaining each row's reduction order and NaN handling.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn largest_sq_at<const N: usize>(rows: [&[C64]; N], cells: &[u32]) -> [f64; N] {
    use std::arch::x86_64::{_mm256_loadu2_m128d, _mm256_setzero_pd};
    let len = rows.iter().map(|r| r.len()).min().unwrap_or(0);
    assert!(cells.iter().all(|&c| (c as usize) < len));
    let whole = cells.len() - cells.len() % 4;
    // SAFETY: every index fits even the shortest row; C64 is two f64, re first; AVX2 in the build.
    let mut m = unsafe {
        let mut acc = [_mm256_setzero_pd(); N];
        for c in cells[..whole].chunks_exact(4) {
            for (row, a) in rows.iter().zip(&mut acc) {
                let at = |i: usize| row.as_ptr().add(c[i] as usize) as *const f64;
                *a = four_sq_onto(_mm256_loadu2_m128d(at(1), at(0)), _mm256_loadu2_m128d(at(3), at(2)), *a);
            }
        }
        acc.map(|v| lanes_largest([v]))
    };
    for &c in &cells[whole..] {
        for (row, a) in rows.iter().zip(&mut m) {
            *a = a.max(row[c as usize].norm_sqr());
        }
    }
    m
}

/// The four |z|² of the complex numbers in `a` and `b` (two each, re first) kept into `acc` (`largest_sq`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn four_sq_onto(a: std::arch::x86_64::__m256d, b: std::arch::x86_64::__m256d, acc: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_max_pd, _mm256_mul_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd};
    let (re, im) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
    _mm256_max_pd(_mm256_add_pd(_mm256_mul_pd(re, re), _mm256_mul_pd(im, im)), acc)
}

/// The largest of the lanes of the vectors (`largest_sq`'s close; no lane holds a NaN).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lanes_largest<const V: usize>(acc: [std::arch::x86_64::__m256d; V]) -> f64 {
    let mut m = 0.0f64;
    for v in acc {
        let mut l = [0.0f64; 4];
        std::arch::x86_64::_mm256_storeu_pd(l.as_mut_ptr(), v);
        m = l.iter().fold(m, |m, &x| m.max(x));
    }
    m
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
            // |c| as √(re² + im²), no `hypot` call: these moduli are of order one (no overflow), and a modulus that
            // underflows adds below the sum's last place
            let modulus = |c: C64| (c.re * c.re + c.im * c.im).sqrt();
            mods.push((0..r).fold((0.0, 0.0), |(a, b), k| {
                let (v, g) = sc.phi[f][j * r + k];
                (a + modulus(v), b + g.iter().map(|&x| modulus(x)).fold(0.0, larger))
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
    let ds = point.grad_s.iter().map(|x| x.abs()).fold(0.0, larger);
    for (ti, t) in fold.tables.iter().enumerate() {
        let kind = kind_of(t.target);
        // a kind without terms (the lift where the node has none, the dynamics on a reading's lift alone) adds nothing
        if terms_of(kind) == 0 {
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
    let top = |k: usize, i: usize| groups[k].iter().skip(i).step_by(4).copied().fold(0.0, larger);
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

/// The jump groups' W_g = max over the group's elements of W_e (spec §3.2), and X for x_W (spec 12 §5.10). W_e is a
/// function of the element's (Doppler, rest frequency) pair and κ alone: each distinct pair is taken once
/// (`FoldPlan::photon_weight_of`; far fewer pairs than elements) and handed to its elements, and a group's
/// largest is over its distinct pairs (`WeightPairs`, made once per plan). Work: per distinct pair its w̄(κ) (4), the
/// difference (1) and W (`ELEMENTARY` + 1); per element its move (1); per group and distinct pair a comparison (1).
fn group_weights(point: &Point, sc: &mut TableScratch) -> Work {
    let pairs = &sc.pairs;
    sc.pair_w.clear();
    sc.pair_w.extend(pairs.pairs.iter().map(|(d, rest)| FoldPlan::photon_weight_of(d, *rest, &point.kappa)));
    let u = &sc.pair_w;
    sc.we.clear();
    sc.we.extend(pairs.of_element.iter().map(|&i| u[i as usize]));
    sc.weights.clear();
    sc.weights.extend(pairs.of_group.iter().map(|g| g.iter().fold(0.0f64, |a, &i| a.max(u[i as usize]))));
    let compared: usize = pairs.of_group.iter().map(Vec::len).sum();
    Work((6.0 + ELEMENTARY) * pairs.pairs.len() as f64 + pairs.of_element.len() as f64 + compared as f64)
}

/// The jump elements' distinct (Doppler, rest frequency) pairs (bit for bit), per element its pair, and per jump group
/// the distinct pairs of its placed elements.
#[derive(Default)]
struct WeightPairs {
    pairs: Vec<([f64; 4], f64)>,
    of_element: Vec<u32>,
    of_group: Vec<Vec<u32>>,
}

impl WeightPairs {
    fn of(fold: &FoldPlan) -> WeightPairs {
        let mut seen: std::collections::HashMap<[u64; 5], u32> = Default::default();
        let mut pairs = Vec::new();
        let of_element = fold
            .jump_elements
            .iter()
            .map(|e| {
                let d = e.doppler;
                let key = [d[0].to_bits(), d[1].to_bits(), d[2].to_bits(), d[3].to_bits(), e.rest_frequency.to_bits()];
                *seen.entry(key).or_insert_with(|| {
                    pairs.push((d, e.rest_frequency));
                    (pairs.len() - 1) as u32
                })
            })
            .collect::<Vec<u32>>();
        let mut of_group = vec![Vec::new(); fold.jump_groups as usize];
        for t in fold.tables.iter().filter(|t| t.target == TableTarget::Jump) {
            for &e in t.place.iter().filter(|&&e| e != u32::MAX) {
                of_group[t.group as usize].push(of_element[e as usize]);
            }
        }
        for g in &mut of_group {
            g.sort_unstable();
            g.dedup();
        }
        WeightPairs { pairs, of_element, of_group }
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
    /// Per kind [generator, jump] its own least terms at the share (only where `Making::kind_terms` asks).
    pub kind_terms: [usize; 2],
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
#[inline(always)]
fn stage(k: usize, _clock: &mut std::time::Instant, _work: Work, _last: &mut f64) {
    // The measurement rows (`motion_core::parts::STAGE_NAMES` names these numbers).
    motion_core::parts::node_stage(k);
}

/// D2–D12 (spec §8): the table node at the point into `node` (taken from the pool and started by the caller). Refused
/// where the tables do not read the point. `split` the model's split where it splits: D12 then hands the node, at −θ
/// and without the decay, to `split_into_flat`, which makes the decay after the dressing. Work: the node's `work`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn node_into(fold: &FoldPlan, tables: &Tables, point: &Point, making: Making, rule: TermsRule, inputs: &NodeInputs, split: Option<&crate::split::Split>, sc: &mut TableScratch, node: &mut Node) -> Result<Made, Refused> {
    let mut work = Work(0.0);
    motion_core::parts::node_begin(making.lift);
    let mut clock = std::time::Instant::now();
    let mut last = 0.0f64;
    if sc.cells_of != fold.uid.get() as usize {
        sc.cells = written_cells(fold);
        sc.pairs = WeightPairs::of(fold);
        sc.lift_amplitudes = vec![false; fold.amplitudes.len()];
        for t in fold.tables.iter().filter(|t| t.target == TableTarget::Lift) {
            sc.lift_amplitudes[t.amplitude as usize] = true;
        }
        sc.cells_of = fold.uid.get() as usize;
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
    // The step's node (`crate::lean`): the tables' terms per kind (`Tables::lean_j`) on the single-precision tables,
    // its own deviation booked (its kinds' tails at their terms, the degrees cut and the rounding). A reading's lifted
    // node is the full one (D8–D11 at its own point).
    let lean = crate::lean::lean_node() && tables.lean_j[0] > 0;
    let lean_piece = lean && !making.lift;
    let lean_j = tables.lean_j;
    if lean && sc.lean_of != tables.uid.get() as usize {
        sc.lean_segs.clear();
        sc.lean_of = tables.uid.get() as usize;
        sc.lean_index.clear();
        sc.lean_index.resize(tables.pieces.len() * fold.segments.len() * (tables.held + 1) * (tables.held + 1), u32::MAX);
    }
    work += read_norms(fold, tables, piece, point, sc)?;
    stage(0, &mut clock, work, &mut last);
    // D3 (the terms J < J*, the bought pair's larger: the kernel's one pass reads them), the weights, D4.
    let reach = tables.pair[0].max(tables.pair[1]).clamp(1, tables.held);
    work += atom_values(fold, point, &mut sc.x);
    stage(12, &mut clock, work, &mut last);
    work += coords(fold, point, sc, 0, reach, tables.held);
    stage(13, &mut clock, work, &mut last);
    // The jumps' weights: none on a reading's lift alone (its tails, bound and values read the lift's kind only).
    if !making.lift_only {
        work += group_weights(point, sc);
    }
    stage(14, &mut clock, work, &mut last);
    // D4 needs ψ at J = 0 only (its powers are of the atoms' shifts).
    work += tail_prep(fold, tables, point, sc, making.lift_only);
    stage(1, &mut clock, work, &mut last);
    // D5.
    let p = &tables.pieces[piece];
    let (mut t, mut dt) = (std::mem::take(&mut sc.t), std::mem::take(&mut sc.dt));
    work += chebyshev_at(p.range, p.m, point.s, &mut t, &mut dt);
    (sc.t, sc.dt) = (t, dt);
    stage(2, &mut clock, work, &mut last);
    // D6.
    if !making.lift_only {
        let (mut cbuf, mut obuf) = (std::mem::take(&mut sc.direct), std::mem::take(&mut sc.direct_sums));
        work += direct_into(fold, &sc.x, &sc.we, (&mut cbuf, &mut obuf), node);
        (sc.direct, sc.direct_sums) = (cbuf, obuf);
    }
    stage(3, &mut clock, work, &mut last);
    // A reading's lift alone (`Making::lift_only`; LIMIT_A §4.1, §4.3 "提升只算值"): the lift's sums at its own terms,
    // laid, its tail and its interpolation bound -- all the shown rows read (`Ctx::rows`), the same numbers in the same
    // order as the lifted full node's lift; no direct terms, generator, jumps, D11 or D12.
    if making.lift_only {
        work += sum_levels(fold, tables, piece, sc, making, 0, reach);
        stage(4, &mut clock, work, &mut last);
        let mut reached = reach;
        let lift_kind = kind_of(TableTarget::Lift);
        let most0 = lift_level_most(fold, (&sc.sums, 0));
        let j_rule = match rule {
            TermsRule::Exactly(j) => j.clamp(1, tables.held),
            TermsRule::Share(_) => reach,
        };
        let (w, j_lift) = lift_into(fold, tables, piece, point, sc, making, rule, j_rule, most0, &mut reached, node);
        work += w;
        let mut most = [[0.0f64; 2]; KINDS];
        most[lift_kind] = lift_most(node);
        let (_, lift_interpolation) = interpolation(fold, tables, piece, point, sc, 0, Some(j_lift), &most);
        node.lift_tail += lift_interpolation;
        stage(8, &mut clock, work, &mut last);
        node.work = work;
        return Ok(Made { tail: [0.0; 2], shifted: 0.0, interpolation: [0.0; 4], terms: j_lift, beyond: false, piece, most, kind_terms: [j_lift; 2] });
    }
    // D7 with D9 (【判定 第十三轮】): the kernel once over J < J*, the sums at each J kept (`sum_levels`); most₀ reads
    // the level J = 0 -- the same numbers as a pass of the first term alone, before any choice of J.
    if !lean_piece {
        work += sum_levels(fold, tables, piece, sc, making, 0, reach);
    }
    let mut reached = reach;
    stage(4, &mut clock, work, &mut last);
    let row = tables.held + 2;
    // most₀: the values with the first term laid aside.
    let most_with = |sc: &mut TableScratch, node: &Node| -> [[f64; 2]; KINDS] {
        let (mut aside, mut aside_jump) = (std::mem::take(&mut sc.aside), std::mem::take(&mut sc.aside_jump));
        let most = most_values(fold, &sc.cells, (&sc.sums, 0), making, node, &sc.we, &mut aside, &mut aside_jump);
        (sc.aside, sc.aside_jump) = (aside, aside_jump);
        most
    };
    let most0 = if lean_piece { [[0.0f64; 2]; KINDS] } else { most_with(sc, node) };
    work += most0_work;
    // The tails [rates at j, friction at j − 1] of the given kinds: the generator's and the jumps' choose the node's
    // terms, the lift's its own (a reading is a bystander: the lift never adds a term to the generator).
    let lift_kind = kind_of(TableTarget::Lift);
    let tails_of = |sc: &TableScratch, most: &[[f64; 2]; KINDS], j: usize, lift: bool| -> [f64; 2] {
        let mut x = [0.0f64; 2];
        for k in (0..KINDS).filter(|&k| (k == lift_kind) == lift) {
            x[0] = x[0].max(tail_of(sc, k, j, most[k][0]));
            x[1] = x[1].max(tail_of(sc, k, j.saturating_sub(1), most[k][0]));
        }
        x
    };
    let tails = |sc: &TableScratch, most: &[[f64; 2]; KINDS], j: usize| tails_of(sc, most, j, false);
    // D8.
    let mut j = match rule {
        _ if lean_piece => lean_j[0].max(lean_j[1]),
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
    if lean_piece {
        if j > reached {
            work += coords(fold, point, sc, reached, j, tables.held);
            reached = j;
        }
        sc.lean_bounds.clear();
        sc.lean_bounds.resize(fold.segments.len(), [0.0; 2]);
        work += lean_lay(fold, tables, piece, [0; 2], lean_j, &point.grad_s, sc, node);
    } else if j > reached {
        work += coords(fold, point, sc, reached, j, tables.held);
        work += sum_levels(fold, tables, piece, sc, making, reached, j);
        reached = j;
    }
    // D10 at the J chosen (its level) and most off the node as written; D11's check, a further term laid as its
    // increment (the next level less this one) while short.
    stage(6, &mut clock, work, &mut last);
    if !lean_piece {
        work += lay(fold, (&sc.sums, j - 1), Part::Dynamics, &point.grad_s, &sc.we, node);
    }
    stage(10, &mut clock, work, &mut last);
    let mut beyond = false;
    // The lean node: its own largest values (D11's `kinds`), its kinds' own tails at their terms; short of the share
    // the terms its tails ask are laid on top, once; beyond the share still, it is read again in full (the full node
    // takes a term more there)
    let mut lean_tails = [[0.0f64; 2]; 2];
    let mut lean_most = [[0.0f64; 2]; KINDS];
    if lean_piece {
        let share = tables.share;
        let within = |x: [f64; 2]| x[0] <= share[0] && x[1] <= share[1];
        let mut laid = lean_j;
        let mut most = kinds(&sc.cells, node);
        work += most_work;
        let mut more = 0;
        loop {
            let (mut over, mut need) = (false, laid);
            for kind in 0..2 {
                let at = |jj: usize| [tail_of(sc, kind, jj, most[kind][0]), tail_of(sc, kind, jj.saturating_sub(1), most[kind][0])];
                lean_tails[kind] = at(laid[kind]);
                if !within(lean_tails[kind]) {
                    over = true;
                    need[kind] = (laid[kind] + 1..=tables.held).find(|&j2| within(at(j2))).unwrap_or(0);
                }
            }
            if !over {
                break;
            }
            if more > 0 || need[0] == 0 || need[1] == 0 {
                // no lean terms bring it within the share: the full node (its D11 goes on to the held terms, beyond)
                let again = node.start(point.r, point.kappa, point.t, making);
                motion_core::parts::count(motion_core::parts::Part::LeanFellBack);
                let made = crate::lean::full(|| node_into(fold, tables, point, making, rule, inputs, split, sc, node));
                // the lean try's work and the restart's are spent too
                node.work += work + again;
                return made;
            }
            // the terms its own tails ask, laid on top (as the full node's D11 lays a term more)
            more += 1;
            let top = need[0].max(need[1]);
            if top > reached {
                work += coords(fold, point, sc, reached, top, tables.held);
                reached = top;
            }
            work += lean_lay(fold, tables, piece, laid, need, &point.grad_s, sc, node);
            // a kind laid on top is read again; one with no term laid (its own elements untouched: a segment writes its
            // own kind only, `lean_write`) and the lift keep theirs
            for kind in (0..2).filter(|&k| need[k] != laid[k]) {
                most[kind] = kind_most(&sc.cells, node, kind);
            }
            laid = need;
            work += most_work;
        }
        j = laid[0].max(laid[1]);
        lean_most = most;
    }
    let mut most = if lean_piece { lean_most } else { loop {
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
                        .map(|(k, v)| if v.is_empty() { Vec::new() } else { level(&sc.sums, k, fold.segments[k].padded as usize, j).iter().zip(level(&sc.sums, k, fold.segments[k].padded as usize, j - 1)).map(|(a, b)| a - b).collect() })
                        .collect();
                    work += lay(fold, (&increment, 0), Part::Dynamics, &point.grad_s, &sc.we, node);
                    j += 1;
                } else {
                    beyond = true;
                    break most;
                }
            }
            TermsRule::Exactly(_) => break most,
        }
    } };
    stage(7, &mut clock, work, &mut last);
    // The lift at its own terms (with the lift): the least J whose lift tails are within the share on the first term's
    // sizes (D8's look-ahead on the lift's kind), the given J under `Exactly`; its sums continued as far, the lift laid
    // there. The generator above is laid already and is not touched: a lifted node's generator is the unlifted one's.
    let mut lift_terms = None;
    let mut kind_terms = [j; 2];
    if making.lift {
        let (w, j_lift) = lift_into(fold, tables, piece, point, sc, making, rule, j, most0[lift_kind][0], &mut reached, node);
        work += w;
        lift_terms = Some(j_lift);
        most[lift_kind] = lift_most(node);
    }
    let _ = reached;
    // D11: the deviation (spec §4) of the dynamics -- the lift is read, it does not move the trajectory. The lean node
    // books its kinds' own tails at their own terms.
    let tail = if lean_piece { [lean_tails[0][0].max(lean_tails[1][0]), lean_tails[0][1].max(lean_tails[1][1])] } else { tails(sc, &most, j) };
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
    let r_p = p.sample_norms.iter().copied().fold(0.0, larger);
    let x_tw = r_p * point.s * inputs.truncation[0];
    let eps = p.moved[0] + if x_tw < 1.0 { x_tw / (1.0 - x_tw) } else { f64::INFINITY };
    let rho = sc.rho.iter().copied().fold(0.0, larger);
    let mut shifted = 0.0f64;
    for k in (0..KINDS).filter(|&k| k != lift_kind) {
        if most[k][0] > 0.0 {
            shifted = shifted.max(eps / (1.0 - rho) * tail_of(sc, k, row - 1, most[k][0]));
        }
    }
    let w_most = sc.weights.iter().copied().fold(0.0, larger);
    let x_w = if most[1][0] > 0.0 && inputs.member_spread < 1.0 {
        let eps_w = 1.5 * inputs.member_spread * (1.0 + inputs.member_spread).sqrt();
        eps_w * tail_of(sc, 1, 0, most[1][0])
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
    if lean_piece {
        // the Chebyshev degrees cut (m' < m) and the single-precision table, bounded per term (`LeanSeg::err`)
        let b = lean_err(fold, sc, &most);
        node.deviation = [node.deviation[0] + b[0], node.deviation[1] + b[1]];
    }
    if making.kind_terms {
        if let TermsRule::Share(share) = rule {
            kind_terms = kinds_own_terms(sc, &most0, share, tables.held, j);
        }
    }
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
            // The deviation is a share of `most` (its values x_pop's, its gradients x_T's, `13_node.md` §4).
            crate::split::split_into_flat(sp, &layout, node, [most[0], most[1]])
        }
        _ => node.finish_decay(),
    };
    stage(9, &mut clock, work, &mut last);
    // A reading step's lift beside the node (`Making::lift_beside`): the lift alone's, on this point's D2–D5.
    if making.lift_beside {
        motion_core::parts::node_begin(true);
        work += lift_beside(fold, tables, piece, point, sc, rule, reach, &mut clock, &mut last, node);
    }
    // The node's work is this sum (D12's decay, which also counts itself on the node, once).
    node.work = work;
    Ok(Made { tail, shifted, interpolation, terms: j, beyond, piece, most, kind_terms })
}

/// The lift beside a node (`Making::lift_beside`): what a node made with the lift alone (`Making::lift_only`) makes at
/// the same point -- the lift's sums over the terms J < J*, its terms by its own tails, its lay, tail and interpolation
/// bound --, the same operations in the same order, on the point's numbers the node made already: the norms (D2), the
/// atoms and coordinates (D3; the lift's further terms continued here as the lift alone continues them), the tails'
/// preparation (D4: the full node's holds the lift's groups, each the same sum in the same order) and the Chebyshev
/// values (D5). The node's dynamics are not touched. Work: the lift's own.
#[allow(clippy::too_many_arguments)]
fn lift_beside(fold: &FoldPlan, tables: &Tables, piece: usize, point: &Point, sc: &mut TableScratch, rule: TermsRule, reach: usize, clock: &mut std::time::Instant, last: &mut f64, node: &mut Node) -> Work {
    let making = Making { lift: true, lift_only: true, ..Making::default() };
    let mut work = sum_levels(fold, tables, piece, sc, making, 0, reach);
    stage(4, clock, work, last);
    let mut reached = reach;
    let most0 = lift_level_most(fold, (&sc.sums, 0));
    let j_rule = match rule {
        TermsRule::Exactly(j) => j.clamp(1, tables.held),
        TermsRule::Share(_) => reach,
    };
    let (w, j_lift) = lift_into(fold, tables, piece, point, sc, making, rule, j_rule, most0, &mut reached, node);
    work += w;
    let mut most = [[0.0f64; 2]; KINDS];
    most[kind_of(TableTarget::Lift)] = lift_most(node);
    let (_, lift_interpolation) = interpolation(fold, tables, piece, point, sc, 0, Some(j_lift), &most);
    node.lift_tail += lift_interpolation;
    stage(8, clock, work, last);
    work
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
            .map(|(k, c)| SegmentTable { padded: p.segments[k].padded as usize, offset: vec![0, c.len()], coef: c })
            .collect();
        let tp = TablePiece { range: piece.range, void: false, m: piece.m, samples: piece.samples, sample_norms: piece.sample_norms, drift: piece.drift, moved: piece.moved, worst: piece.worst, bounds: piece.bounds };
        let tables = Tables { held: orders, low: 0.5, pieces: vec![tp], segments, dropped: 0.0, share: [1e-6, 1e-4], pair: [2, 2], refused: AtomicU64::new(0), beyond: AtomicU64::new(0), lean_j: [0; 2], uid: Default::default() };
        (p, tables)
    }

    fn point(s: f64, x: C64) -> Point {
        Point { r: [0.0; 3], kappa: [0.0; 3], t: 0.0, s, grad_s: [0.1, 0.0, 0.0], factors: vec![(x, [C64::new(0.2, 0.0), C64::ZERO, C64::ZERO])], coefficients: vec![1.0], members: vec![vec![0.0], vec![0.0]], tweezer_delta: 0.0, tweezer_terms: 0 }
    }

    #[test]
    fn an_extra_lean_range_packs_the_matching_terms_and_preserves_the_tail_bounds() {
        let (mut fold, mut tables) = bought(4);
        fold.families[0].rank = 3;
        fold.families[1].rank = 2;
        let (rw, rz) = ranks(&fold, 0);
        assert_eq!((rw, rz), (2, 3));
        let m = tables.pieces[0].m;
        let p = tables.segments[0].padded;
        let len = rw * rz * tables.held * m * 2 * p;
        tables.segments[0].offset = vec![0, len];
        tables.segments[0].coef = (0..len).map(|i| i as f64 + 0.25).collect();
        let full = lean_build(&fold, &tables, 0, 0, 0, 4);
        let extra = lean_build(&fold, &tables, 0, 0, 1, 3);
        assert_eq!((extra.kept, extra.padded, extra.terms), (1, 4, 12));
        for j in 1..3 {
            for pair in 0..rw * rz {
                // Coefficients are consumed by order then pair, error bounds by pair then order.
                let term = (j - 1) * rw * rz + pair;
                let original = pair * tables.held + j;
                assert_eq!(extra.err[pair * 2 + (j - 1)], full.err[original]);
                for d in 0..extra.m {
                    for part in 0..2 {
                        let dst = ((term * extra.m + d) * 2 + part) * extra.padded;
                        let src = ((original * m + d) * 2 + part) * p;
                        assert_eq!(extra.coef[dst], tables.segments[0].coef[src] as f32);
                        assert_eq!(&extra.coef[dst + 1..dst + 4], &[0.0; 3]);
                    }
                }
            }
        }
    }

    /// The table node's generator equals the exact fold's value Re(φ·ψ·L R(z₀ − shift) U) within its deviation (times
    /// its most), at exactly J and at the share; below the tables it is refused.
    #[test]
    fn read_table_node_within_its_deviation() {
        let (fold, tables) = bought(4);
        let layout = Arc::new(NodeLayout { n: 1, beats: vec![Beat { coordinates: vec![0], value: 0.0, wave: [0.0; 3] }], clears: (0..4).collect(), ..Default::default() });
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
            .map(|k| if most[k][0] > 0.0 { grouped[k].iter().copied().fold(0.0, larger) / most[k][0] } else { 0.0 })
            .fold(0.0, larger)
    };
    [side(j), side(j.saturating_sub(1))]
}

#[cfg(test)]
mod direct_tests {
    use super::*;

    /// Evaluate the same ten real sums with scalar FMA in J-major order.
    /// Include several tiles, a partially populated tail and reused output.
    #[test]
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    fn tiled_f32_matches_the_scalar_chebyshev_and_gradient_sums() {
        let z = |i: usize| C64::new((i * 19 % 17) as f64 / 7.0 - 1.1, (i * 43 % 23) as f64 / 9.0 - 1.2);
        let (t, dt) = ([1.0, -0.375, -0.71875], [0.0, 3.0, -4.5]);
        for (m, kept, nj, pairs) in [(1, 1, 1, 1), (2, 15, 2, 3), (3, 34, 2, 9), (3, 64, 3, 3)] {
            let p = (kept + 3) / 4 * 4;
            let count = nj * pairs;
            let mut table = vec![0.0f32; 2 * m * p * count];
            let mut expected = vec![0.0f64; 10 * p];
            let mut terms = Vec::new();
            for j in 0..nj {
                for k in 0..pairs {
                    let index = k * nj + j;
                    let term = Term { index, c: z(index), grad: std::array::from_fn(|i| z(7 * i + index + 1)) };
                    for e in 0..kept {
                        let (mut x, mut y) = (C64::ZERO, C64::ZERO);
                        for d in 0..m {
                            let v = z(index * 13 + e * 31 + d);
                            let re = if e == 0 { -0.0 } else { v.re as f32 };
                            let im = v.im as f32;
                            let at = ((e / 4 * count + terms.len()) * m + d) * 8 + e % 4;
                            table[at] = re;
                            table[at + 4] = im;
                            for (a, f) in [(&mut x, t[d]), (&mut y, dt[d])] {
                                a.re = (re as f64).mul_add(f, a.re);
                                a.im = (im as f64).mul_add(f, a.im);
                            }
                        }
                        for (row, c) in [term.c, term.c, term.grad[0], term.grad[1], term.grad[2]].into_iter().enumerate() {
                            let a = if row == 1 { y } else { x };
                            let q = 2 * row * p + e;
                            expected[q] = c.re.mul_add(a.re, (-c.im).mul_add(a.im, expected[q]));
                            expected[q + p] = c.re.mul_add(a.im, c.im.mul_add(a.re, expected[q + p]));
                        }
                    }
                    terms.push(term);
                }
            }
            let mut got = vec![f64::NAN; 10 * p];
            // SAFETY: table, terms, basis and output sizes are constructed above.
            unsafe {
                if m == 3 {
                    lean_f32_lanes::<3>(&table, m, p, &t, &dt, &terms, &mut got);
                } else {
                    lean_f32_lanes::<0>(&table, m, p, &t, &dt, &terms, &mut got);
                }
            }
            for (i, (v, w)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(v.to_bits(), w.to_bits(), "m={m}, element {i}");
            }
        }
    }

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
                let scale = v.abs().max(g.iter().map(|x| x.abs()).fold(0.0, larger)).max(1.0);
                assert!((out[e].0 - v).abs() <= 1e-14 * scale, "r {r} count {count} value {e}");
                for i in 0..3 {
                    assert!((out[e].1[i] - g[i]).abs() <= 1e-14 * scale, "r {r} count {count} gradient {i} {e}");
                }
            }
        }
    }

    /// The bound iterates coordinate pairs first, the contraction J first. A second
    /// range must add to the same running sum without changing its rounding.
    #[test]
    fn read_lean_bound_keeps_pair_major_order_across_increments() {
        let mut actual = [0.0_f64; 2];
        let mut expected = [0.0_f64; 2];
        let gs = 0.125;
        for (stride, nj) in [(6, 3), (6, 1)] {
            let mut terms = Vec::new();
            let mut errors = vec![[0.0; 2]; stride * nj];
            for j in 0..nj {
                for k in 0..stride {
                    let index = k * nj + j;
                    let c = C64::new((k + 1) as f64, (j + 1) as f64);
                    let grad = [c, c.conj(), c.scale((1 + index) as f64)];
                    terms.push(Term { index, c, grad });
                    errors[index] = [1.0 / (1 + index) as f64, 1.0 / (3 + 2 * index) as f64];
                }
            }
            lean_bound(&mut actual, &errors, &terms, stride, nj, gs);
            terms.sort_by_key(|t| t.index);
            for (t, [e0, e2]) in terms.iter().zip(errors) {
                let c = t.c.abs();
                let gc = (0..3).map(|i| t.grad[i].norm_sqr()).sum::<f64>().sqrt();
                expected[0] += c * e0;
                expected[1] += gc * e0 + c * gs * e2;
            }
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }

    /// `largest_sq` and `largest_sq_at` give `widest`'s number with `f64::max` to the bit, at every length about the
    /// vector widths, a NaN skipped and zeros of either sign among the numbers.
    #[test]
    fn read_largest_sq_is_widest() {
        let z = |k: usize| match k % 13 {
            5 => C64::new(f64::NAN, 1.0),
            9 => C64::new(-0.0, 0.0),
            _ => C64::new(((k * 7919) % 101) as f64 / 50.0 - 1.0, ((k * 104729) % 97) as f64 / 48.0 - 1.0),
        };
        for n in 0..40 {
            let v: Vec<C64> = (0..n).map(z).collect();
            let want = widest(n, |i| v[i].norm_sqr(), f64::max);
            assert_eq!(largest_sq(&v).to_bits(), want.to_bits(), "n {n}");
            let cells: Vec<u32> = (0..n as u32).filter(|c| c % 3 != 1).collect();
            let rows: [Vec<C64>; 4] = std::array::from_fn(|j| (0..n).map(|i| z(i + 3 * j)).collect());
            let expected = rows.each_ref().map(|v| widest(cells.len(), |i| v[cells[i] as usize].norm_sqr(), f64::max));
            let actual = largest_sq_at(rows.each_ref().map(Vec::as_slice), &cells);
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits), "n {n} at");
        }
    }
}

/// The lean node's table (`crate::lean`) of one segment for one piece at the terms j0..j: the elements that have a place and a nonzero
/// coefficient, contiguous, single precision, `[tile][term][d][re | im][4]` in the same J-major order as lean_lay; per kept
/// element its target, place and conjugate place.
#[derive(Clone, Debug, Default)]
pub(crate) struct LeanSeg {
    kept: usize,
    padded: usize,
    terms: usize,
    m: usize,
    coef: Vec<f32>,
    finite: bool,
    dest: Vec<(u8, u32, u32)>,
    /// Per term [value, slope] the largest over the segment's placed elements of Σ_{d ≥ m'} |a_d| and
    /// Σ_{d ≥ m'} d²|a_d|·2/(b − a) (the degrees cut) plus u·Σ_{d < m'} the same (the f32 table, u = 2⁻²⁴).
    err: Vec<[f64; 2]>,
}

/// `LeanSeg` of segment k, piece `piece`, the terms j0..j (j0 > 0: a node's increment, laid on top), its Chebyshev
/// degrees cut to `crate::lean::LEAN_M`.
fn lean_build(fold: &FoldPlan, tables: &Tables, piece: usize, k: usize, j0: usize, j: usize) -> LeanSeg {
    let st = &tables.segments[k];
    let p = &tables.pieces[piece];
    let (m_full, padded, held) = (p.m, st.padded, tables.held);
    let m = crate::lean::LEAN_M.min(m_full);
    let (rw, rz) = ranks(fold, k);
    let table = &st.coef[st.offset[piece]..st.offset[piece + 1]];
    let mut dest_of: Vec<Option<(u8, u32, u32)>> = vec![None; padded];
    for t in fold.tables.iter().filter(|t| t.segment as usize == k) {
        for e in 0..(t.rows * t.cols) as usize {
            if t.place[e] == u32::MAX {
                continue;
            }
            let tg = match t.target {
                TableTarget::Generator => 0u8,
                TableTarget::Jump => 1,
                TableTarget::Lift => continue,
            };
            let conj = if tg == 0 { t.conjugate_place[e] } else { 0 };
            dest_of[t.offset as usize + e] = Some((tg, t.place[e], conj));
        }
    }
    let term_span = m_full * 2 * padded;
    let old_term = |kk: usize, jj: usize| kk * held + jj;
    let keep: Vec<usize> = (0..padded)
        .filter(|&e| dest_of[e].is_some() && (0..rw * rz).any(|kk| (j0..j).any(|jj| (0..m).any(|d| {
            let b = old_term(kk, jj) * term_span + d * 2 * padded;
            table[b + e] != 0.0 || table[b + padded + e] != 0.0
        }))))
        .collect();
    let kept = keep.len();
    let kp = kept.div_ceil(4) * 4;
    let nj = j - j0;
    let terms = rw * rz * nj;
    let mut coef = vec![0.0f32; terms * m * 2 * kp];
    for kk in 0..rw * rz {
        for jj in j0..j {
            let src = old_term(kk, jj) * term_span;
            // Pack in evaluation order. Only the coefficient table changes
            // layout. The error bounds below retain their pair-major order.
            let term = (jj - j0) * rw * rz + kk;
            for d in 0..m {
                for (i, &e) in keep.iter().enumerate() {
                    let at = (((i / 4) * terms + term) * m + d) * 8 + i % 4;
                    coef[at] = table[src + d * 2 * padded + e] as f32;
                    coef[at + 4] = table[src + d * 2 * padded + padded + e] as f32;
                }
            }
        }
    }
    let dest: Vec<(u8, u32, u32)> = keep.iter().map(|&e| dest_of[e].unwrap()).collect();
    // The per-term error bounds (every placed element, kept or not)
    let scale = if p.range[1] > p.range[0] { 2.0 / (p.range[1] - p.range[0]) } else { 0.0 };
    let u = f32::EPSILON as f64 * 0.5;
    let mut err = vec![[0.0f64; 2]; terms];
    for kk in 0..rw * rz {
        for jj in j0..j {
            let src = old_term(kk, jj) * term_span;
            let mut top = [0.0f64; 2];
            for e in (0..padded).filter(|&e| dest_of[e].is_some()) {
                let mut x = [0.0f64; 2];
                for d in 0..m_full {
                    let a = C64::new(table[src + d * 2 * padded + e], table[src + d * 2 * padded + padded + e]).abs();
                    let w = if d < m { u } else { 1.0 };
                    x[0] += w * a;
                    x[1] += w * (d * d) as f64 * scale * a;
                }
                top = [top[0].max(x[0]), top[1].max(x[1])];
            }
            err[kk * nj + jj - j0] = top;
        }
    }
    let finite = coef.iter().all(|v| v.is_finite());
    LeanSeg { kept, padded: kp, terms, m, coef, dest, err, finite }
}

/// The lean node's D7 and D10 (`crate::lean`): the terms jfrom..jk per kind [generator, jump] of every non-lift segment
/// from its single-precision table (`LeanSeg`), the ten sums per kept element in f64, added straight to the node's
/// places (as `lay`). Work: the kernel's per element and term (m + 5) `COMPLEX` + 4 a term, the write-out's
/// 3 + 8·`MOVED` an element, as `sum_terms` and `lay` count theirs.
#[allow(clippy::too_many_arguments)]
fn lean_lay(fold: &FoldPlan, tables: &Tables, piece: usize, jfrom: [usize; 2], jk: [usize; 2], grad_s: &[f64; 3], sc: &mut TableScratch, node: &mut Node) -> Work {
    let mut counted = 0.0f64;
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let gs = (grad_s[0] * grad_s[0] + grad_s[1] * grad_s[1] + grad_s[2] * grad_s[2]).sqrt();
    let mut acc = std::mem::take(&mut sc.lean_acc);
    for (k, seg) in fold.segments.iter().enumerate() {
        if seg.target == TableTarget::Lift {
            continue;
        }
        let j = if seg.target == TableTarget::Generator { jk[0] } else { jk[1] };
        let j0 = if seg.target == TableTarget::Generator { jfrom[0] } else { jfrom[1] };
        if j0 >= j {
            continue;
        }
        let nterm = j - j0;
        let slot = lean_slot(fold, tables, piece, k, j0, j);
        let at = match sc.lean_index[slot] {
            u32::MAX => {
                sc.lean_segs.push(((piece, k, lean_key(j0, j)), lean_build(fold, tables, piece, k, j0, j)));
                sc.lean_index[slot] = (sc.lean_segs.len() - 1) as u32;
                sc.lean_segs.len() - 1
            }
            i => i as usize,
        };
        let (rw, rz) = ranks(fold, k);
        let zf = seg.amplitude_family as usize;
        let ls = &sc.lean_segs[at].1;
        let (kp, m) = (ls.padded, ls.m);
        counted += (m as f64 + 5.0) * COMPLEX * (kp * ls.terms) as f64 + 4.0 * ls.terms as f64 + (3.0 + 8.0 * MOVED) * ls.kept as f64;
        // The lane kernel overwrites all ten rows, including the padding.
        if acc.len() < 10 * kp {
            acc.resize(10 * kp, 0.0);
        }
        let mut terms = std::mem::take(&mut sc.terms);
        terms.clear();
        for jj in j0..j {
            for kpp in 0..rw {
                let (phi, dphi) = match seg.leg_family {
                    Some(wf) => sc.phi[wf as usize][kpp],
                    None => (C64::ONE, [C64::ZERO; 3]),
                };
                for kz in 0..rz {
                    let (psi, dpsi) = sc.phi[zf][jj * rz + kz];
                    let c = phi * psi;
                    let grad = [dphi[0] * psi + phi * dpsi[0], dphi[1] * psi + phi * dpsi[1], dphi[2] * psi + phi * dpsi[2]];
                    terms.push(Term { index: (kpp * rz + kz) * nterm + jj - j0, c, grad });
                }
            }
        }
        // Book the same terms used for the node, even if all destinations
        // vanished on truncating the table. The bounds include the cut degrees.
        lean_bound(&mut sc.lean_bounds[k], &ls.err, &terms, rw * rz, nterm, gs);
        if ls.kept == 0 {
            sc.terms = terms;
            continue;
        }
        assert_eq!(terms.len(), ls.terms);
        assert!(kp % 4 == 0 && ls.coef.len() == ls.terms * m * 2 * kp && sc.t.len() >= m && sc.dt.len() >= m && acc.len() >= 10 * kp);
        // SAFETY: the bounds asserted above; AVX2 and FMA in the build.
        unsafe {
            if m == 3 && ls.finite && sc.t[0] == 1.0 && sc.dt[0] == 0.0 && !terms.is_empty() {
                lean_f32_lanes::<3>(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, &mut acc);
            } else {
                lean_f32_lanes::<0>(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, &mut acc);
            }
        }
        sc.terms = terms;
        // SAFETY: every destination within the node (asserted inside), `acc` holds the ten rows of `kp`.
        unsafe { lean_write(&ls.dest, &acc, kp, grad_s, &sc.we, slots * n2, node) };
    }
    sc.lean_acc = acc;
    Work(counted)
}

/// The lean node's D7 on a single-precision table `[tile][term][d][re | im][4]`: four elements a step, the ten sums in
/// registers over all terms, each table number loaded as f32 and widened.
/// M=0 uses the runtime degree count. M=3 requires finite coefficients
/// and the standard constant basis term. Safety: padded is a multiple of
/// four, table covers padded × terms.len() × 2m floats, t and dt cover m,
/// and sums holds at least ten rows of padded doubles.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(never)]
unsafe fn lean_f32_lanes<const M: usize>(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term], sums: &mut [f64]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let m = if M == 0 { m } else { M };
    let mut tp = table.as_ptr();
    let ap = sums.as_mut_ptr();
    let mut e0 = 0;
    while e0 < padded {
        let at = |k: usize| ap.add(k * padded + e0);
        let zero = _mm256_setzero_pd();
        let mut acc = [(zero, zero); 5];
        for term in terms {
            let base = tp;
            tp = tp.add(m * 8);
            let (mut xr, mut xi, mut yr, mut yi) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
            // T₀ = 1 and T′₀ = 0. For finite coefficients, adding +0
            // reproduces the sign of the initial FMA even for −0 inputs.
            let start = if M == 3 {
                xr = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(base)));
                xi = _mm256_add_pd(zero, _mm256_cvtps_pd(_mm_loadu_ps(base.add(4))));
                1
            } else { 0 };
            for d in start..m {
                let re = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 8)));
                let im = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 8 + 4)));
                let (td, tdd) = (_mm256_set1_pd(*t.get_unchecked(d)), _mm256_set1_pd(*dt.get_unchecked(d)));
                xr = _mm256_fmadd_pd(td, re, xr);
                xi = _mm256_fmadd_pd(td, im, xi);
                yr = _mm256_fmadd_pd(tdd, re, yr);
                yi = _mm256_fmadd_pd(tdd, im, yi);
            }
            onto(&mut acc[0], term.c, (xr, xi));
            onto(&mut acc[1], term.c, (yr, yi));
            for i in 0..3 {
                onto(&mut acc[2 + i], term.grad[i], (xr, xi));
            }
        }
        for (k, (re, im)) in acc.into_iter().enumerate() {
            _mm256_storeu_pd(at(2 * k), re);
            _mm256_storeu_pd(at(2 * k + 1), im);
        }
        e0 += 4;
    }
}

/// The lean node's D10, the write-out without bounds checks, the kind hoisted (a segment is one kind): per kept
/// element its value, s-slope and three gradients from the ten sum rows, the generator's to its place and conjugate
/// place halved (value and gradients), the jump's weighed into the jump element and its gradients.
unsafe fn lean_write(dest: &[(u8, u32, u32)], acc: &[f64], kp: usize, grad_s: &[f64; 3], we: &[f64], block: usize, node: &mut Node) {
    if dest.is_empty() {
        return;
    }
    assert!(acc.len() >= 10 * kp && dest.len() <= kp);
    let a = acc.as_ptr();
    let rd = |r: usize, e: usize| *a.add(r * kp + e);
    let (gs0, gs1, gs2) = (grad_s[0], grad_s[1], grad_s[2]);
    if dest[0].0 == 0 {
        let ne = node.elements.len();
        assert!(dest.iter().all(|d| d.0 == 0 && 3 * block + (d.1.max(d.2) as usize) < ne));
        let el = node.elements.as_mut_ptr();
        for (e, &(_, place, conj)) in dest.iter().enumerate() {
            let (p, c) = (place as usize, conj as usize);
            let v = C64::new(rd(0, e), rd(1, e)) * 0.5;
            let (yr, yi) = (rd(2, e), rd(3, e));
            *el.add(p) += v;
            *el.add(c) += v.conj();
            for (i, gs) in [gs0, gs1, gs2].into_iter().enumerate() {
                let g = C64::new(rd(4 + 2 * i, e) + yr * gs, rd(5 + 2 * i, e) + yi * gs) * 0.5;
                let off = (1 + i) * block;
                *el.add(off + p) += g;
                *el.add(off + c) += g.conj();
            }
        }
    } else {
        let nj = node.jump.len();
        assert!(dest.iter().all(|d| d.0 == 1 && (d.1 as usize) < nj && (d.1 as usize) < we.len()) && node.jump_grad.len() == nj);
        let (jv, jg) = (node.jump.as_mut_ptr(), node.jump_grad.as_mut_ptr());
        for (e, &(_, place, _)) in dest.iter().enumerate() {
            let p = place as usize;
            let w = *we.get_unchecked(p);
            *jv.add(p) += C64::new(rd(0, e) * w, rd(1, e) * w);
            let (yr, yi) = (rd(2, e), rd(3, e));
            let g = &mut *jg.add(p);
            for (i, gs) in [gs0, gs1, gs2].into_iter().enumerate() {
                g[i] += C64::new((rd(4 + 2 * i, e) + yr * gs) * w, (rd(5 + 2 * i, e) + yi * gs) * w);
            }
        }
    }
}

/// The step's node's D6 as one program made once per fold: every output whose flat form (atoms × places) is not
/// dearer than its factored one (r·(atoms + places)) expanded to per place W = Σ_k q_ik·basis_k[e] and merged with the
/// other outputs on the same place (one row a place, its atoms' terms in a register, one write); the rest by
/// `direct_fast`.
#[derive(Default)]
struct FlatDirect {
    key: usize,
    /// (place, jump, first entry); a closing row.
    rows: Vec<(u32, bool, u32)>,
    ents: Vec<(u32, C64)>,
    factored: Vec<usize>,
    flat_terms: usize,
}
thread_local! {
    static FLAT_DIRECT: std::cell::RefCell<(FlatDirect, Vec<([std::arch::x86_64::__m256d; 2], [std::arch::x86_64::__m256d; 2])>)> = std::cell::RefCell::new((FlatDirect::default(), Vec::new()));
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn direct_flat(fold: &FoldPlan, x: &[(C64, [C64; 3])], we: &[f64], block: usize, node: &mut Node) -> Work {
    use std::arch::x86_64::*;
    FLAT_DIRECT.with(|f| {
        let mut f = f.borrow_mut();
        let (prog, xs) = &mut *f;
        let key = fold.uid.get() as usize;
        if prog.key != key {
            let mut by: std::collections::BTreeMap<(bool, u32), Vec<(u32, C64)>> = Default::default();
            let mut factored = Vec::new();
            for (di, d) in fold.directs.iter().enumerate() {
                if d.target == TableTarget::Lift {
                    continue;
                }
                let held = d.places.iter().filter(|&&p| p != u32::MAX).count();
                let r = d.basis.len();
                if d.atoms.len() * held > r * (d.atoms.len() + held) {
                    factored.push(di);
                    continue;
                }
                let jump = d.target == TableTarget::Jump;
                for (e, &place) in d.places.iter().enumerate() {
                    if place == u32::MAX {
                        continue;
                    }
                    let row = by.entry((jump, place)).or_default();
                    for (i, &a) in d.atoms.iter().enumerate() {
                        let mut w = C64::ZERO;
                        for k in 0..r {
                            w += d.coords[i][k] * d.basis[k][e];
                        }
                        row.push((a, w));
                    }
                }
            }
            let mut rows = Vec::new();
            let mut ents = Vec::new();
            for ((jump, place), es) in by {
                rows.push((place, jump, ents.len() as u32));
                ents.extend(es);
            }
            rows.push((u32::MAX, false, ents.len() as u32));
            *prog = FlatDirect { key, rows, ents, factored: factored.clone(), flat_terms: 0 };
            prog.flat_terms = prog.ents.len();
        }
        #[inline(always)]
        unsafe fn four(z: &(C64, [C64; 3])) -> ([__m256d; 2], [__m256d; 2]) {
            let lo = _mm256_set_pd(z.1[0].im, z.1[0].re, z.0.im, z.0.re);
            let hi = _mm256_set_pd(z.1[2].im, z.1[2].re, z.1[1].im, z.1[1].re);
            ([lo, hi], [_mm256_permute_pd(lo, 0b0101), _mm256_permute_pd(hi, 0b0101)])
        }
        xs.clear();
        xs.extend(x.iter().map(|z| four(z)));
        let z = _mm256_setzero_pd();
        let el = node.elements.as_mut_ptr() as *mut f64;
        let (jv, jg) = (node.jump.as_mut_ptr() as *mut f64, node.jump_grad.as_mut_ptr() as *mut f64);
        let (ne, nj) = (node.elements.len(), node.jump.len());
        for w in prog.rows.windows(2) {
            let (place, jump, s0) = w[0];
            let s1 = w[1].2;
            let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
            for &(at, q) in prog.ents.get_unchecked(s0 as usize..s1 as usize) {
                let xa = xs.get_unchecked(at as usize);
                let (qr, qi) = (_mm256_set1_pd(q.re), _mm256_set1_pd(q.im));
                a0 = _mm256_fmadd_pd(qr, xa.0[0], a0);
                a1 = _mm256_fmadd_pd(qr, xa.0[1], a1);
                b0 = _mm256_fmadd_pd(qi, xa.1[0], b0);
                b1 = _mm256_fmadd_pd(qi, xa.1[1], b1);
            }
            let (lo, hi) = (_mm256_addsub_pd(a0, b0), _mm256_addsub_pd(a1, b1));
            let p = place as usize;
            if jump {
                assert!(p < nj);
                let w = _mm256_set1_pd(*we.get_unchecked(p));
                let (lo, hi) = (_mm256_mul_pd(lo, w), _mm256_mul_pd(hi, w));
                let v = jv.add(2 * p);
                _mm_storeu_pd(v, _mm_add_pd(_mm_loadu_pd(v), _mm256_castpd256_pd128(lo)));
                let g = jg.add(6 * p);
                _mm_storeu_pd(g, _mm_add_pd(_mm_loadu_pd(g), _mm256_extractf128_pd(lo, 1)));
                _mm256_storeu_pd(g.add(2), _mm256_add_pd(_mm256_loadu_pd(g.add(2)), hi));
            } else {
                assert!(3 * block + p < ne);
                let parts = [_mm256_castpd256_pd128(lo), _mm256_extractf128_pd(lo, 1), _mm256_castpd256_pd128(hi), _mm256_extractf128_pd(hi, 1)];
                for (i, v) in parts.into_iter().enumerate() {
                    let o = el.add(2 * (i * block + p));
                    _mm_storeu_pd(o, _mm_add_pd(_mm_loadu_pd(o), v));
                }
            }
        }
        let mut work = 4 * prog.flat_terms;
        for &di in &prog.factored {
            let d = &fold.directs[di];
            work += 4 * d.basis.len() * (d.atoms.len() + d.places.iter().filter(|&&p| p != u32::MAX).count());
            direct_fast(d, x, we, block, node);
        }
        Work(COMPLEX * work as f64)
    })
}

/// Per kind [generator, jump] the least terms whose own tails are within the share, as D8 takes them
/// for all kinds together (over the first term's largest values, the tail at J = 1 grown), at most the node's J.
fn kinds_own_terms(sc: &TableScratch, most0: &[[f64; 2]; KINDS], share: [f64; 2], held: usize, j: usize) -> [usize; 2] {
    let mut jk = [j; 2];
    for kind in 0..2 {
        let t_at = |jj: usize| [tail_of(sc, kind, jj, most0[kind][0]), tail_of(sc, kind, jj.saturating_sub(1), most0[kind][0])];
        let t1 = t_at(1);
        let grown = 1.0 + t1[0];
        let jj = if t1[0] <= share[0] && t1[1] <= share[1] {
            1
        } else {
            (2..=held).find(|&jj| {
                let x = t_at(jj);
                x[0] / grown <= share[0] && x[1] / grown <= share[1]
            })
            .unwrap_or(held)
        };
        jk[kind] = jj.min(j).max(1);
    }
    jk
}

/// The place of (piece, segment k, terms j0..j) in `TableScratch::lean_index`.
#[inline(always)]
fn lean_slot(fold: &FoldPlan, tables: &Tables, piece: usize, k: usize, j0: usize, j: usize) -> usize {
    let h = tables.held + 1;
    ((piece * fold.segments.len() + k) * h + j0) * h + j
}

/// A lean segment's key for the terms j0..j.
fn lean_key(j0: usize, j: usize) -> usize {
    j0 * 1000 + j
}

/// Coefficients and gradients for the lay are J-major. Read them in the
/// bound's original (leg, amplitude, J) order, continuing the same sum if a
/// later pass adds terms to the segment. No coefficient is reused across nodes.
fn lean_bound(acc: &mut [f64; 2], errors: &[[f64; 2]], terms: &[Term], stride: usize, nj: usize, gs: f64) {
    for (k, row) in errors.chunks_exact(nj).enumerate() {
        for (j, &[e0, e2]) in row.iter().enumerate() {
            let term = &terms[j * stride + k];
            let c = term.c.abs();
            let gc = term.grad.iter().map(|g| g.norm_sqr()).sum::<f64>().sqrt();
            acc[0] += c * e0;
            acc[1] += gc * e0 + c * gs * e2;
        }
    }
}

/// The lean node's error beside the full node's [values, gradients], relative to each kind's largest
/// value (the tails' unit): per term (`LeanSeg::err`) the Chebyshev degrees m'..m cut and the single-precision table's
/// rounding, times the term's coefficient |φψ| (values) and |∇(φψ)| plus |φψ|·|∇s| (gradients, the slope's degree
/// weight d² with the piece's 2/(b − a)), on the jump kind times the segment's largest W_g (the node's jump
/// elements carry W_e). Σ over terms of the largest element's bound ≥ the largest element's sum.
fn lean_err(fold: &FoldPlan, sc: &TableScratch, most: &[[f64; 2]; KINDS]) -> [f64; 2] {
    let mut acc = [[0.0f64; 2]; 2];
    for (k, seg) in fold.segments.iter().enumerate() {
        let kind = match seg.target {
            TableTarget::Generator => 0usize,
            TableTarget::Jump => 1,
            TableTarget::Lift => continue,
        };
        // A jump element is written times its W_e (`lean_write`) and the jump kind's largest is taken after it: the
        // segment's bound carries the largest W_g of its tables' groups (≥ every W_e it writes), as the tails do.
        let w = match kind {
            0 => 1.0,
            _ => seg.tables.iter().map(|&t| sc.weights[fold.tables[t as usize].group as usize]).fold(0.0, larger),
        };
        let seg_acc = sc.lean_bounds[k];
        acc[kind] = [acc[kind][0] + w * seg_acc[0], acc[kind][1] + w * seg_acc[1]];
    }
    let mut out = [0.0f64; 2];
    for kind in 0..2 {
        if most[kind][0] > 0.0 {
            out = [out[0].max(acc[kind][0] / most[kind][0]), out[1].max(acc[kind][1] / most[kind][0])];
        }
    }
    out
}
