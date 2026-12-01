//! The bought tables' data and the table node (spec `13_node.md` §2.5, §3.1–§3.4, §4, §8, §9): D2–D12 on the fold's
//! plan, the point's coefficients (D1) given. The point fold writes through the same functions (`direct_into`, `lay`,
//! `finish`; 12 §7.2 N7).

use super::fit::ranks;
use super::kernel::{sum_terms, sum_terms_levels, KernelSource, Slopes, Term, ROWS};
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
    /// LIMIT_S part 2: the lean node's terms [generator, jump] (0: none read; `limit_a_counters::LEAN_PIECE`).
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
    /// LIMIT STUDY F: the lean single-precision tables, per (piece, segment, J) (`LEAN_F32`).
    lean_segs: Vec<((usize, usize, usize), LeanSeg)>,
    lean_acc: Vec<f64>,
    /// LIMIT F round 27 (`JDIRECT`): the node-wide jump sums `[10][stride]` by place.
    jacc: Vec<f64>,
    /// LIMIT F round 27 (`JSOA`): the jump store in segment order, `[8][kept]` per segment.
    jsoa: Vec<f64>,
    /// LIMIT STUDY F: per piece read so far, the terms J and the deviation of its first node (`LEAN_NODE`).
    lean: Vec<(usize, usize, [f64; 2], [usize; 2], [f64; 2])>,
    /// LIMIT_S: the tables the lean caches were read from (a model's clones share its scratch, each its own tables).
    lean_of: usize,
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
    let fast = crate::limit_a_counters::node_fast();
    if fast & 4 != 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let v: Vec<String> = fold.directs.iter().map(|d| format!("{:?} r {} atoms {} places {} (held {})", d.target, d.basis.len(), d.atoms.len(), d.places.len(), d.places.iter().filter(|&&p| p != u32::MAX).count())).collect();
            eprintln!("LIMF   direct shapes ({} outputs): {}", fold.directs.len(), v.join("; "));
        });
    }
    if fast & 2 != 0 && crate::limit_a_counters::direct_flat() {
        // SAFETY: AVX2 and FMA in the build; the bounds checked inside.
        return unsafe { direct_flat(fold, x, we, slots * n2, node) };
    }
    if fast & 2 != 0 {
        for d in &fold.directs {
            work += 4 * d.basis.len() * (d.atoms.len() + d.places.iter().filter(|&&p| p != u32::MAX).count());
            // SAFETY: AVX2 and FMA in the build; the bounds checked inside.
            unsafe { direct_fast(d, x, we, slots * n2, node) };
        }
        return Work(COMPLEX * work as f64);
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

/// LIMIT F round 24: one direct output, both of its sums by one kernel: "a complex number times four complex numbers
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
    /// LIMIT_S part 2: per kind [generator, jump] its own least terms at the share (only where `KIND_TERMS` asks).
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
fn stage(k: usize, clock: &mut std::time::Instant, work: Work, last: &mut f64) {
    if crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed) {
        let now = std::time::Instant::now();
        crate::limit_a_counters::NODE_STAGES[k].fetch_add((now - *clock).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        crate::limit_a_counters::NODE_WORK[k].fetch_add((work.0 - *last).max(0.0) as u64, std::sync::atomic::Ordering::Relaxed);
        *clock = now;
        *last = work.0;
    }
}

/// D2–D12 (spec §8): the table node at the point into `node` (taken from the pool and started by the caller). Refused
/// where the tables do not read the point. `split` the model's split where it splits: D12 then hands the node, at −θ
/// and without the decay, to `split_into_flat`, which makes the decay after the dressing. Work: the node's `work`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn node_into(fold: &FoldPlan, tables: &Tables, point: &Point, making: Making, rule: TermsRule, inputs: &NodeInputs, split: Option<&crate::split::Split>, sc: &mut TableScratch, node: &mut Node) -> Result<Made, Refused> {
    let mut work = Work(0.0);
    #[cfg(test)]
    let mut clock = std::time::Instant::now();
    #[cfg(not(test))]
    let mut clock = std::time::Instant::now();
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
    let lean = crate::limit_a_counters::lean_node();
    // LIMIT_S part 2: the lean node by piece -- the tables' terms per kind, every node's own deviation (no cache)
    // (by piece, the prototype's first-node cache is never read, a reading's lifted node included: that node is the
    // full one, D8–D11 at its own point)
    let by_piece = lean && tables.lean_j[0] > 0 && crate::limit_a_counters::LEAN_PIECE.load(std::sync::atomic::Ordering::Relaxed);
    let lean_piece = by_piece && !making.lift && crate::limit_a_counters::LEAN_F32.load(std::sync::atomic::Ordering::Relaxed);
    // the terms per kind: the tables' (`LEAN_J_AT` a research override, unset)
    let lean_j = crate::limit_a_counters::LEAN_J_AT.with(|c| c.get()).unwrap_or(tables.lean_j);
    if lean && sc.lean_of != tables as *const Tables as usize {
        sc.lean.clear();
        sc.lean_segs.clear();
        sc.lean_of = tables as *const Tables as usize;
    }
    let cached = if lean && !by_piece { sc.lean.iter().find(|c| c.0 == piece).map(|c| (c.0, c.1, c.2)) } else { None };
    let cached_jk = if lean && !by_piece { sc.lean.iter().find(|c| c.0 == piece).map(|c| (c.3, c.4)) } else { None };
    work += read_norms(fold, tables, piece, point, sc)?;
    stage(0, &mut clock, work, &mut last);
    // D3 (the terms J < J*, the bought pair's larger: the kernel's one pass reads them), the weights, D4.
    let reach = tables.pair[0].max(tables.pair[1]).clamp(1, tables.held);
    work += atom_values(fold, point, &mut sc.x);
    stage(12, &mut clock, work, &mut last);
    work += coords(fold, point, sc, 0, reach, tables.held);
    stage(13, &mut clock, work, &mut last);
    let lean_fast = lean_piece || (cached.is_some() && !making.lift && crate::limit_a_counters::LEAN_F32.load(std::sync::atomic::Ordering::Relaxed));
    if lean && !lean_fast {
        let i = if making.lift { 0 } else if cached.is_none() { 1 } else { 2 };
        crate::limit_a_counters::LEAN_MISS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if !(cached.is_some() && !making.lift) || sc.we.len() != fold.jump_elements.len() {
        // W_e: once a run on the lean path (it moves 1e-8 with κ)
        group_weights(fold, point, sc);
    }
    work += Work(24.0 * node.jump.len() as f64);
    stage(14, &mut clock, work, &mut last);
    // D4 needs ψ at J = 0 only (its powers are of the atoms' shifts).
    if !lean_fast || lean_piece {
        work += tail_prep(fold, tables, point, sc);
    }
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
    if !lean_fast {
        work += sum_levels(fold, tables, piece, sc, making, 0, reach);
    }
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
    let most0 = if (cached.is_some() && !making.lift) || lean_piece { [[0.0f64; 2]; KINDS] } else { most_with(sc, node) };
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
        _ if lean_piece => lean_j[0].max(lean_j[1]),
        _ if cached.is_some() => cached.unwrap().1,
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
    if lean_fast {
        if j > reached {
            work += coords(fold, point, sc, reached, j, tables.held);
            reached = j;
        }
        // the lean path's J: the piece's first node's, or (LEAN_JMAX) every term held
        let jl = if crate::limit_a_counters::LEAN_JMAX.load(std::sync::atomic::Ordering::Relaxed) { tables.held } else { j };
        if jl > reached {
            work += coords(fold, point, sc, reached, jl, tables.held);
            reached = jl;
        }
        let per_kind = crate::limit_a_counters::LEAN_JK.load(std::sync::atomic::Ordering::Relaxed);
        let jk = if lean_piece { lean_j } else { match cached_jk {
            Some((jk, tk)) if per_kind && jl == j => {
                node.deviation = tk;
                jk
            }
            _ => [jl, jl],
        } };
        work += lean_lay(fold, tables, piece, [0; 2], jk, &point.grad_s, sc, node);
    } else if j > reached {
        work += coords(fold, point, sc, reached, j, tables.held);
        work += sum_levels(fold, tables, piece, sc, making, reached, j);
        reached = j;
    }
    // D10 at the J chosen (its level) and most off the node as written; D11's check, a further term laid as its
    // increment (the next level less this one) while short.
    stage(6, &mut clock, work, &mut last);
    if !lean_fast {
        work += lay(fold, (&sc.sums, j - 1), &padded, Part::Dynamics, &point.grad_s, &sc.we, node);
    }
    stage(10, &mut clock, work, &mut last);
    let mut beyond = false;
    // LIMIT_S part 2: the lean node by piece -- its own largest values (D11's `kinds`), its kinds' own tails at their
    // terms; beyond the share it is read again in full (the full node takes a term more there)
    let mut lean_tails = [[0.0f64; 2]; 2];
    let mut lean_most = [[0.0f64; 2]; KINDS];
    let mut lean_ranges: Vec<([usize; 2], [usize; 2])> = Vec::new();
    if lean_piece {
        lean_ranges.push(([0; 2], lean_j));
        let share = tables.share;
        let within = |x: [f64; 2]| x[0] <= share[0] && x[1] <= share[1];
        let mut laid = lean_j;
        let mut most = kinds(&sc.cells, node);
        work += most_work;
        let mut more = 0;
        loop {
            let (mut over, mut need) = (false, laid);
            for kind in 0..2 {
                let at = |jj: usize| [tail_of(sc, kind, row, jj, most[kind][0]), tail_of(sc, kind, row, jj.saturating_sub(1), most[kind][0])];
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
                crate::limit_a_counters::LEAN_AGAIN.with(|c| c.set(c.get() + 1));
                let again = node.start(point.r, point.kappa, point.t, making);
                crate::limit_a_counters::NO_LEAN.with(|c| c.set(true));
                let made = node_into(fold, tables, point, making, rule, inputs, split, sc, node);
                crate::limit_a_counters::NO_LEAN.with(|c| c.set(false));
                // the lean try's work and the restart's are spent too
                node.work += work + again;
                return made;
            }
            // the terms its own tails ask, laid on top (as the full node's D11 lays a term more)
            more += 1;
            crate::limit_a_counters::LEAN_MORE.with(|c| c.set(c.get() + 1));
            let top = need[0].max(need[1]);
            if top > reached {
                work += coords(fold, point, sc, reached, top, tables.held);
                reached = top;
            }
            work += lean_lay(fold, tables, piece, laid, need, &point.grad_s, sc, node);
            lean_ranges.push((laid, need));
            laid = need;
            most = kinds(&sc.cells, node);
            work += most_work;
        }
        j = laid[0].max(laid[1]);
        lean_most = most;
        crate::limit_a_counters::LEAN_LAID.with(|c| c.set(c.get() + 1));
    }
    let mut most = if cached.is_some() { [[0.0f64; 2]; KINDS] } else if lean_piece { lean_most } else { loop {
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
    } };
    stage(7, &mut clock, work, &mut last);
    // The lift at its own terms (with the lift): the least J whose lift tails are within the share on the first term's
    // sizes (D8's look-ahead on the lift's kind), the given J under `Exactly`; its sums continued as far, the lift laid
    // there. The generator above is laid already and is not touched: a lifted node's generator is the unlifted one's.
    let mut lift_terms = None;
    let mut kind_terms = [j; 2];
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
    let (tail, shifted, interpolation) = if let Some(c) = cached {
        node.deviation = c.2;
        ([0.0f64; 2], 0.0f64, [0.0f64; 4])
    } else {
    // D11: the deviation (spec §4) of the dynamics -- the lift is read, it does not move the trajectory.
    // LIMIT_S part 2: the lean node by piece books its kinds' own tails at their own terms.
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
    if lean_piece {
        // the Chebyshev degrees cut (m' < m) and the single-precision table, bounded per term (`LeanSeg::err`)
        let b = lean_err(fold, tables, piece, sc, &lean_ranges, &point.grad_s, &most);
        node.deviation = [node.deviation[0] + b[0], node.deviation[1] + b[1]];
    }
    if crate::limit_a_counters::KIND_TERMS.with(|c| c.get()) {
        if let TermsRule::Share(share) = rule {
            kind_terms = kinds_own_terms(sc, row, &most0, share, tables.held, j);
        }
    }
    if lean && !by_piece {
        // per kind (generator, jump) the least J whose own tails are within the share, as D8 does for all kinds
        // together; the deviation with the kinds' own tails in place of the common one (the account)
        let mut jk = [j; 2];
        let mut tk = [0.0f64; 2];
        if let TermsRule::Share(share) = rule {
            let mut tmax = [0.0f64; 2];
            for kind in 0..2 {
                let t_at = |jj: usize| [tail_of(sc, kind, row, jj, most0[kind][0]), tail_of(sc, kind, row, jj.saturating_sub(1), most0[kind][0])];
                let t1 = t_at(1);
                let grown = 1.0 + t1[0];
                let jj = if t1[0] <= share[0] && t1[1] <= share[1] {
                    1
                } else {
                    (2..=tables.held).find(|&jj| {
                        let x = t_at(jj);
                        x[0] / grown <= share[0] && x[1] / grown <= share[1]
                    })
                    .unwrap_or(tables.held)
                };
                jk[kind] = jj.min(j).max(1);
                if kind == 1 && crate::limit_a_counters::LEAN_JUMP1.load(std::sync::atomic::Ordering::Relaxed) {
                    jk[kind] = 1;
                }
                let x = t_at(jk[kind]);
                tmax = [tmax[0].max(x[0]), tmax[1].max(x[1])];
            }
            tk = [node.deviation[0] - tail[0] + tmax[0], node.deviation[1] - tail[1] + tmax[1]];
            // the Chebyshev degrees cut to m' (LEAN_M): the dropped coefficients' bound, relative to each kind's largest
            let mcut = crate::limit_a_counters::LEAN_M.load(std::sync::atomic::Ordering::Relaxed) as usize;
            let mut log_cheb = String::new();
            for mm in [tables.pieces[piece].m.saturating_sub(1), tables.pieces[piece].m.saturating_sub(2)] {
                let b = cheb_bound(fold, tables, piece, sc, jk, mm, &point.grad_s, &most0);
                log_cheb += &format!(" m {mm}: [{:.2e}, {:.2e}];", b[0], b[1]);
                if mcut > 0 && mm == mcut {
                    tk = [tk[0] + b[0], tk[1] + b[1]];
                }
            }
            let t1 = [tail_of(sc, 1, row, 1, most0[1][0]), tail_of(sc, 1, row, 0, most0[1][0])];
            let tj2 = [tail_of(sc, 1, row, j, most0[1][0]), tail_of(sc, 1, row, j.saturating_sub(1), most0[1][0])];
            let tg = [tail_of(sc, 0, row, jk[0], most0[0][0]), tail_of(sc, 0, row, jk[0].saturating_sub(1), most0[0][0])];
            if let Ok(mut log) = crate::limit_a_counters::LEAN_LOG.lock() {
                log.push(format!("piece {piece} m {}: tails (relative) generator at J {}: [{:.2e}, {:.2e}]; jump at J {j}: [{:.2e}, {:.2e}], at J 1: [{:.2e}, {:.2e}]; Chebyshev cut{log_cheb}", tables.pieces[piece].m, jk[0], tg[0], tg[1], tj2[0], tj2[1], t1[0], t1[1]));
            }
        }
        sc.lean.push((piece, j, node.deviation, jk, tk));
        if let Ok(mut log) = crate::limit_a_counters::LEAN_LOG.lock() {
            log.push(format!("piece {piece}: J {j} (all kinds), generator {}, jump {}; deviation now [{:.2e}, {:.2e}], with the kinds' own J [{:.2e}, {:.2e}]", jk[0], jk[1], node.deviation[0], node.deviation[1], tk[0], tk[1]));
        }
    }
    (tail, shifted, interpolation)
    };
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
    let t12 = std::time::Instant::now();
    work += match split {
        Some(sp) if sp.split => {
            let layout = node.layout.clone();
            crate::split::split_into_flat(sp, &layout, node)
        }
        _ => node.finish_decay(),
    };
    if crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed) {
        crate::limit_a_counters::DECAY_NS[3].fetch_add(t12.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    stage(9, &mut clock, work, &mut last);
    // The node's work is this sum (D12's decay, which also counts itself on the node, once).
    node.work = work;
    Ok(Made { tail, shifted, interpolation, terms: j, beyond, piece, most, kind_terms })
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
        let tables = Tables { held: orders, low: 0.5, pieces: vec![tp], segments, dropped: 0.0, share: [1e-6, 1e-4], pair: [2, 2], refused: AtomicU64::new(0), beyond: AtomicU64::new(0), lean_j: [0; 2] };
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

/// LIMIT STUDY F: one segment's lean table for one piece at J terms: the elements that have a place and a nonzero
/// coefficient, contiguous, single precision, `[term][d][re | im][kept_padded]`, term = (k′·r_z + k)·J + j; per kept
/// element its target, place and conjugate place.
#[derive(Clone, Debug, Default)]
pub(crate) struct LeanSeg {
    kept: usize,
    padded: usize,
    terms: usize,
    m: usize,
    coef: Vec<f32>,
    coef64: Vec<f64>,
    dest: Vec<(u8, u32, u32)>,
    /// LIMIT F round 27: a jump segment whose places are one ascending run lo..lo + kept (`JDIRECT` adds into it)
    jrun: Option<u32>,
    /// LIMIT_S part 2: per term [value, slope] the largest over the segment's placed elements of Σ_{d ≥ m'} |a_d| and
    /// Σ_{d ≥ m'} d²|a_d|·2/(b − a) (the degrees cut) plus u·Σ_{d < m'} the same (the f32 table, u = 2⁻²⁴).
    err: Vec<[f64; 2]>,
}

/// (LIMIT_S part 2: the terms j0..j, j0 = 0 the prototype's; a later range is a node's increment, laid on top.)
fn lean_build(fold: &FoldPlan, tables: &Tables, piece: usize, k: usize, j0: usize, j: usize) -> LeanSeg {
    let st = &tables.segments[k];
    let p = &tables.pieces[piece];
    let (m_full, padded, held) = (p.m, st.padded, tables.held);
    let mcut = crate::limit_a_counters::LEAN_M.load(std::sync::atomic::Ordering::Relaxed) as usize;
    let m = if mcut > 0 { mcut.min(m_full) } else { m_full };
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
    let mut keep: Vec<usize> = (0..padded)
        .filter(|&e| dest_of[e].is_some() && (0..rw * rz).any(|kk| (j0..j).any(|jj| (0..m).any(|d| {
            let b = old_term(kk, jj) * term_span + d * 2 * padded;
            table[b + e] != 0.0 || table[b + padded + e] != 0.0
        }))))
        .collect();
    // LIMIT F round 26 (LEAN_SORT): the kept elements in their destinations' order (the write-out then walks the node in
    // order; each element is its own sum, so no value changes)
    if crate::limit_a_counters::LEAN_SORT.load(std::sync::atomic::Ordering::Relaxed) {
        keep.sort_by_key(|&e| { let d = dest_of[e].unwrap(); (d.0, d.1) });
    }
    let kept = keep.len();
    let kp = kept.div_ceil(4) * 4;
    let nj = j - j0;
    let terms = rw * rz * nj;
    let mut coef = vec![0.0f32; terms * m * 2 * kp];
    for kk in 0..rw * rz {
        for jj in j0..j {
            let (src, dst) = (old_term(kk, jj) * term_span, (kk * nj + jj - j0) * m * 2 * kp);
            for d in 0..m {
                for (i, &e) in keep.iter().enumerate() {
                    coef[dst + d * 2 * kp + i] = table[src + d * 2 * padded + e] as f32;
                    coef[dst + d * 2 * kp + kp + i] = table[src + d * 2 * padded + padded + e] as f32;
                }
            }
        }
    }
    let coef64 = coef.iter().map(|&x| x as f64).collect();
    let mut coef64: Vec<f64> = coef64;
    // the f64 copy from the f64 table (not through f32)
    for kk in 0..rw * rz {
        for jj in j0..j {
            let (src, dst) = (old_term(kk, jj) * term_span, (kk * nj + jj - j0) * m * 2 * kp);
            for d in 0..m {
                for (i, &e) in keep.iter().enumerate() {
                    coef64[dst + d * 2 * kp + i] = table[src + d * 2 * padded + e];
                    coef64[dst + d * 2 * kp + kp + i] = table[src + d * 2 * padded + padded + e];
                }
            }
        }
    }
    // LIMIT F round 27: the segment's destinations (for the layout study): kind, kept, place range, ascending, contiguous
    if crate::limit_a_counters::LEAN_BENCH.load(std::sync::atomic::Ordering::Relaxed) || std::env::var("LIMF_SEGDIAG").is_ok() {
        let d: Vec<(u8, u32, u32)> = keep.iter().map(|&e| dest_of[e].unwrap()).collect();
        let pl: Vec<u32> = d.iter().map(|x| x.1).collect();
        let asc = pl.windows(2).all(|w| w[0] < w[1]);
        let (lo, hi) = (pl.iter().copied().min().unwrap_or(0), pl.iter().copied().max().unwrap_or(0));
        let cont = asc && (hi - lo + 1) as usize == pl.len();
        let cj: Vec<u32> = d.iter().map(|x| x.2).collect();
        let line = format!("segdiag piece {piece} segment {k} kind {} kept {kept} terms {terms} m {m}: places {lo}..={hi} ascending {asc} contiguous {cont}; conj places {}..={}", d.first().map_or(9, |x| x.0), cj.iter().min().unwrap_or(&0), cj.iter().max().unwrap_or(&0));
        if let Ok(mut log) = crate::limit_a_counters::LEAN_LOG.lock() {
            if !log.iter().any(|l| l.starts_with(&format!("segdiag piece 0 segment {k} "))) && piece == 0 {
                log.push(line);
            }
        }
    }
    let dest: Vec<(u8, u32, u32)> = keep.iter().map(|&e| dest_of[e].unwrap()).collect();
    let jrun = (!dest.is_empty() && dest.iter().all(|d| d.0 == 1) && dest.windows(2).all(|w| w[1].1 == w[0].1 + 1)).then(|| dest[0].1);
    // LIMIT_S part 2: the per-term error bounds (every placed element, kept or not)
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
    LeanSeg { kept, padded: kp, terms, m, coef, coef64, dest, jrun, err }
}

/// LIMIT STUDY F: D7 and D10 on the lean tables: the terms J < j of every non-lift segment, the ten sums per kept
/// element in f64 from the f32 table, laid straight to the node's places (as `lay`).
/// (LIMIT_S part 2: the terms jfrom..jk per kind [generator, jump], added to the node; jfrom = 0 the prototype's.)
/// Work (part 2; the prototype counted none): the kernel's per element and term (m + 5) `COMPLEX` + 4 a term, the
/// write-out's 3 + 8·`MOVED` an element, as `sum_terms` and `lay` count theirs.
fn lean_lay(fold: &FoldPlan, tables: &Tables, piece: usize, jfrom: [usize; 2], jk: [usize; 2], grad_s: &[f64; 3], sc: &mut TableScratch, node: &mut Node) -> Work {
    let mut counted = 0.0f64;
    let (n2, slots) = (node.dimension() * node.dimension(), node.slots());
    let mut acc = std::mem::take(&mut sc.lean_acc);
    let jdirect = crate::limit_a_counters::JDIRECT.load(std::sync::atomic::Ordering::Relaxed) && !crate::limit_a_counters::LEAN_K8.load(std::sync::atomic::Ordering::Relaxed) && !crate::limit_a_counters::LEAN_I8.load(std::sync::atomic::Ordering::Relaxed) && !crate::limit_a_counters::F64_KERNEL.load(std::sync::atomic::Ordering::Relaxed);
    let nj = node.jump.len();
    let jstride = nj.div_ceil(4) * 4 + 8;
    let mut jacc = std::mem::take(&mut sc.jacc);
    let mut jused = false;
    let jsoa_on = crate::limit_a_counters::JSOA.load(std::sync::atomic::Ordering::Relaxed);
    let mut jtot = 0usize;
    let mut jweigh = 0u64;
    let mut jsegs: Vec<(u32, u32)> = Vec::new();
    let tj0 = std::time::Instant::now();
    if jdirect {
        jacc.clear();
        jacc.resize(10 * jstride, 0.0);
    }
    let mut tz = tj0.elapsed().as_nanos() as u64;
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
        let at = match sc.lean_segs.iter().position(|(key, _)| *key == (piece, k, lean_key(j0, j))) {
            Some(i) => i,
            None => {
                sc.lean_segs.push(((piece, k, lean_key(j0, j)), lean_build(fold, tables, piece, k, j0, j)));
                sc.lean_segs.len() - 1
            }
        };
        let (rw, rz) = ranks(fold, k);
        let zf = seg.amplitude_family as usize;
        let ls = &sc.lean_segs[at].1;
        let (kp, m) = (ls.padded, ls.m);
        counted += (m as f64 + 5.0) * COMPLEX * (kp * ls.terms) as f64 + 4.0 * ls.terms as f64 + (3.0 + 8.0 * MOVED) * ls.kept as f64;
        if crate::limit_a_counters::LEAN_BENCH.load(std::sync::atomic::Ordering::Relaxed) {
            if let Ok(mut log) = crate::limit_a_counters::LEAN_LOG.lock() {
                let line = format!("lean segment {k} ({:?}): kept {} (padded {kp}), terms {} = rw {rw} x rz {rz} x J {j}, m {m}, bytes {}", seg.target, ls.kept, ls.terms, ls.terms * m * 2 * kp * 4);
                if !log.contains(&line) {
                    log.push(line);
                }
            }
        }
        // part 2: the process-wide counters only while counting (16 threads on one cache line cost the lean node its gain)
        if crate::limit_a_counters::on() {
            crate::limit_a_counters::LEAN_BYTES.fetch_add((ls.terms * m * 2 * kp * 4) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        if ls.kept == 0 {
            continue;
        }
        acc.clear();
        acc.resize(10 * kp, 0.0);
        let timed = crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed);
        let tl0 = std::time::Instant::now();
        let mut tl1 = tl0;
        if crate::limit_a_counters::F64_KERNEL.load(std::sync::atomic::Ordering::Relaxed) {
            // the AVX kernel of D7 on the lean f64 copy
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
            let src = KernelSource { table: &ls.coef64, m, padded: kp, t: &sc.t, slopes: Slopes::Basis(&sc.dt), inner: None };
            sum_terms(&src, &terms, &mut acc);
            sc.terms = terms;
        } else {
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
            assert!(terms.iter().all(|t| (t.index + 1) * m * 2 * kp <= ls.coef.len()) && sc.t.len() >= m && sc.dt.len() >= m && acc.len() >= 10 * kp);
            tl1 = std::time::Instant::now();
            // SAFETY: the bounds asserted above; AVX2 and FMA in the build.
            if let (true, Some(lo)) = (jdirect, ls.jrun) {
                // SAFETY: lo + kp ≤ nj + 3 < jstride (the run lies in the jump elements, kp ≤ kept + 3); AVX2, FMA
                assert!(lo as usize + kp <= jstride && jacc.len() == 10 * jstride);
                unsafe { lean_f32_into(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, jacc.as_mut_ptr().add(lo as usize), jstride) };
                jused = true;
            } else if crate::limit_a_counters::LEAN_I8.load(std::sync::atomic::Ordering::Relaxed) {
                unsafe { lean_i8(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, &mut acc) };
            } else if crate::limit_a_counters::LEAN_K8.load(std::sync::atomic::Ordering::Relaxed) {
                unsafe { lean_f32_8(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, &mut acc) };
            } else {
                unsafe { lean_f32_lanes(&ls.coef, m, kp, &sc.t, &sc.dt, &terms, &mut acc, 0) };
            }
            if crate::limit_a_counters::LEAN_BENCH.load(std::sync::atomic::Ordering::Relaxed) {
                // SAFETY: as the call above.
                unsafe { lean_bench(&ls.coef, m, kp, &sc.t, &sc.dt, &terms) };
            }
            sc.terms = terms;
        }
        let tl2 = std::time::Instant::now();
        let wfast = crate::limit_a_counters::node_fast() & 8 != 0;
        let direct_done = jdirect && ls.jrun.is_some();
        let jw_before = jweigh;
        // LIMIT F round 27 (JDIRECT 2): the segment's own sum rows kept as the node's jump store (segment order, SoA):
        // in place of the write-out, one contiguous pass weighs them (value, three gradients with the s-slope's share)
        if jsoa_on && seg.target == TableTarget::Jump && ls.kept > 0 {
            let tw = std::time::Instant::now();
            let kept = ls.kept;
            let off = jtot;
            jtot += kept;
            if sc.jsoa.len() < 8 * (off + kept) + 8 * 1024 {
                sc.jsoa.resize(8 * (off + kept) + 8 * 1024, 0.0);
            }
            let (gs0, gs1, gs2) = (grad_s[0], grad_s[1], grad_s[2]);
            assert!(kept <= 256 && ls.dest.len() == kept);
            let mut wbuf = [0.0f64; 256];
            let wv = &mut wbuf[..kept];
            for (w, d) in wv.iter_mut().zip(&ls.dest) {
                *w = sc.we[d.1 as usize];
            }
            let wv = &wv[..kept];
            let r = |row: usize| &acc[row * kp..row * kp + kept];
            let (v0, v1, y0, y1, a0, a1, b0, b1, c0, c1) = (r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7), r(8), r(9));
            let js = &mut sc.jsoa[8 * off..8 * (off + kept)];
            let (o0, rest) = js.split_at_mut(kept);
            let (o1, rest) = rest.split_at_mut(kept);
            let (o2, rest) = rest.split_at_mut(kept);
            let (o3, rest) = rest.split_at_mut(kept);
            let (o4, rest) = rest.split_at_mut(kept);
            let (o5, rest) = rest.split_at_mut(kept);
            let (o6, o7) = rest.split_at_mut(kept);
            let (o0, o1, o2, o3, o4, o5, o6, o7) = (&mut o0[..kept], &mut o1[..kept], &mut o2[..kept], &mut o3[..kept], &mut o4[..kept], &mut o5[..kept], &mut o6[..kept], &mut o7[..kept]);
            for e in 0..kept {
                let w = wv[e];
                o0[e] = v0[e] * w;
                o1[e] = v1[e] * w;
                o2[e] = (a0[e] + y0[e] * gs0) * w;
                o3[e] = (a1[e] + y1[e] * gs0) * w;
                o4[e] = (b0[e] + y0[e] * gs1) * w;
                o5[e] = (b1[e] + y1[e] * gs1) * w;
                o6[e] = (c0[e] + y0[e] * gs2) * w;
                o7[e] = (c1[e] + y1[e] * gs2) * w;
            }
            jweigh += tw.elapsed().as_nanos() as u64;
            jsegs.push((off as u32, at as u32));
        }
        if direct_done {
        } else if wfast {
            // SAFETY: every destination within the node (asserted), `acc` holds the ten rows of `kp`.
            unsafe { lean_write(&ls.dest, &acc, kp, grad_s, &sc.we, slots * n2, node) };
        }
        for (e, &(tg, place, conj)) in ls.dest.iter().enumerate().filter(|_| !wfast && !direct_done) {
            let v = C64::new(acc[e], acc[kp + e]);
            let y = C64::new(acc[2 * kp + e], acc[3 * kp + e]);
            let g: [C64; 3] = std::array::from_fn(|i| C64::new(acc[(4 + 2 * i) * kp + e], acc[(5 + 2 * i) * kp + e]) + y * grad_s[i]);
            let place = place as usize;
            if tg == 0 {
                let conj = conj as usize;
                node.elements[place] += v * 0.5;
                node.elements[conj] += v.conj() * 0.5;
                for i in 0..3 {
                    let off = (1 + i) * slots * n2;
                    node.elements[off + place] += g[i] * 0.5;
                    node.elements[off + conj] += g[i].conj() * 0.5;
                }
            } else {
                let w = sc.we[place];
                node.jump[place] += v.scale(w);
                for i in 0..3 {
                    node.jump_grad[place][i] += g[i].scale(w);
                }
            }
        }
        if timed {
            use std::sync::atomic::Ordering::Relaxed;
            let c = &crate::limit_a_counters::LEAN_NS;
            c[0].fetch_add((tl1 - tl0).as_nanos() as u64, Relaxed);
            c[1].fetch_add((tl2 - tl1).as_nanos() as u64, Relaxed);
            let wo = (tl2.elapsed().as_nanos() as u64).saturating_sub(jweigh - jw_before);
            c[2].fetch_add(wo, Relaxed);
            if seg.target == TableTarget::Jump {
                crate::limit_a_counters::LEAN_NS[4].fetch_add(wo, Relaxed);
            }
        }
    }
    sc.lean_acc = acc;
    if jused {
        // the finishing pass: every jump element once, weighed, its gradients with the s-slope's share
        let tf = std::time::Instant::now();
        let (gs0, gs1, gs2) = (grad_s[0], grad_s[1], grad_s[2]);
        let r = |row: usize| &jacc[row * jstride..row * jstride + nj];
        let (v0, v1, y0, y1) = (r(0), r(1), r(2), r(3));
        let (a0, a1, b0, b1, c0, c1) = (r(4), r(5), r(6), r(7), r(8), r(9));
        let we = &sc.we[..nj];
        for (p, (jv, jg)) in node.jump.iter_mut().zip(node.jump_grad.iter_mut()).enumerate() {
            let w = we[p];
            *jv += C64::new(v0[p] * w, v1[p] * w);
            jg[0] += C64::new((a0[p] + y0[p] * gs0) * w, (a1[p] + y1[p] * gs0) * w);
            jg[1] += C64::new((b0[p] + y0[p] * gs1) * w, (b1[p] + y1[p] * gs1) * w);
            jg[2] += C64::new((c0[p] + y0[p] * gs2) * w, (c1[p] + y1[p] * gs2) * w);
        }
        tz += tf.elapsed().as_nanos() as u64;
    }
    if jdirect && crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed) {
        crate::limit_a_counters::LEAN_NS[3].fetch_add(tz, std::sync::atomic::Ordering::Relaxed);
    }
    sc.jacc = jacc;
    if jsoa_on {
        if crate::limit_a_counters::NODE_STAGES_ON.load(std::sync::atomic::Ordering::Relaxed) {
            crate::limit_a_counters::LEAN_NS[3].fetch_add(jweigh, std::sync::atomic::Ordering::Relaxed);
        }
        if crate::limit_a_counters::JSOA_CHECK.load(std::sync::atomic::Ordering::Relaxed) {
            // every element against the node's jump store at its place (places written by one segment only)
            let nj = node.jump.len();
            let mut mult = vec![0u32; nj];
            for &(_, at) in &jsegs {
                for d in &sc.lean_segs[at as usize].1.dest {
                    mult[d.1 as usize] += 1;
                }
            }
            let (mut worst, mut shared, mut total) = (0.0f64, 0u64, 0u64);
            let scale = node.jump.iter().map(|z| z.abs()).fold(1e-300, f64::max);
            let gscale = node.jump_grad.iter().flatten().map(|z| z.abs()).fold(1e-300, f64::max);
            for &(off, at) in &jsegs {
                let ls = &sc.lean_segs[at as usize].1;
                let kept = ls.kept;
                let off = off as usize;
                for (e, d) in ls.dest.iter().enumerate() {
                    total += 1;
                    let p = d.1 as usize;
                    if mult[p] != 1 {
                        shared += 1;
                        continue;
                    }
                    let js = &sc.jsoa[8 * off..8 * (off + kept)];
                    let v = C64::new(js[e], js[kept + e]);
                    worst = worst.max((v - node.jump[p]).abs() / scale);
                    for i in 0..3 {
                        let g = C64::new(js[(2 + 2 * i) * kept + e], js[(3 + 2 * i) * kept + e]);
                        worst = worst.max((g - node.jump_grad[p][i]).abs() / gscale);
                    }
                }
            }
            let mut c = crate::limit_a_counters::JSOA_DIFF.lock().unwrap();
            c.0 = c.0.max(worst);
            c.1 += shared;
            c.2 += total;
            c.3 = nj as u64;
        }
    }
    if crate::limit_a_counters::on() {
        crate::limit_a_counters::LEAN_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Work(counted)
}

/// LIMIT F round 27: `lean_f32_lanes` adding into sums of another row stride (`JDIRECT`: the node-wide jump sums).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lean_f32_into(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term], ap: *mut f64, stride: usize) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let term_span = m * 2 * padded;
    let tp = table.as_ptr();
    let mut e0 = 0;
    while e0 < padded {
        let at = |k: usize| ap.add(k * stride + e0);
        let mut acc: [(__m256d, __m256d); 5] = std::array::from_fn(|k| (_mm256_loadu_pd(at(2 * k)), _mm256_loadu_pd(at(2 * k + 1))));
        for term in terms {
            let base = tp.add(term.index * term_span + e0);
            let (mut xr, mut xi, mut yr, mut yi) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
            for d in 0..m {
                let re = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 2 * padded)));
                let im = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 2 * padded + padded)));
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


/// LIMIT STUDY F: D7 on a single-precision table `[term][d][re | im][padded]`: four elements a step, the ten sums in
/// registers over all terms, each table number loaded as f32 and widened (half the bytes of the f64 table).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lean_f32_lanes(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term], sums: &mut [f64], e_start: usize) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let term_span = m * 2 * padded;
    let tp = table.as_ptr();
    let ap = sums.as_mut_ptr();
    let mut e0 = e_start;
    while e0 < padded {
        let at = |k: usize| ap.add(k * padded + e0);
        let mut acc: [(__m256d, __m256d); 5] = std::array::from_fn(|k| (_mm256_loadu_pd(at(2 * k)), _mm256_loadu_pd(at(2 * k + 1))));
        for term in terms {
            let base = tp.add(term.index * term_span + e0);
            let (mut xr, mut xi, mut yr, mut yi) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
            for d in 0..m {
                let re = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 2 * padded)));
                let im = _mm256_cvtps_pd(_mm_loadu_ps(base.add(d * 2 * padded + padded)));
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

/// LIMIT F round 25: the lean kernel in f32 arithmetic, eight elements a step (the table's numbers used as stored,
/// the ten sums accumulated in f32 over the terms and added to `sums` in f64 at the end); the last block of four by
/// the f64 kernel.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lean_f32_8(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term], sums: &mut [f64]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256, __m256), c: C64, x: (__m256, __m256)) {
        let (cr, ci, nci) = (_mm256_set1_ps(c.re as f32), _mm256_set1_ps(c.im as f32), _mm256_set1_ps(-c.im as f32));
        y.0 = _mm256_fmadd_ps(cr, x.0, _mm256_fmadd_ps(nci, x.1, y.0));
        y.1 = _mm256_fmadd_ps(cr, x.1, _mm256_fmadd_ps(ci, x.0, y.1));
    }
    let term_span = m * 2 * padded;
    let tp = table.as_ptr();
    let ap = sums.as_mut_ptr();
    let end8 = padded / 8 * 8;
    let mut e0 = 0;
    while e0 < end8 {
        let z = _mm256_setzero_ps();
        let mut acc: [(__m256, __m256); 5] = [(z, z); 5];
        for term in terms {
            let base = tp.add(term.index * term_span + e0);
            let (mut xr, mut xi, mut yr, mut yi) = (z, z, z, z);
            for d in 0..m {
                let re = _mm256_loadu_ps(base.add(d * 2 * padded));
                let im = _mm256_loadu_ps(base.add(d * 2 * padded + padded));
                let (td, tdd) = (_mm256_set1_ps(*t.get_unchecked(d) as f32), _mm256_set1_ps(*dt.get_unchecked(d) as f32));
                xr = _mm256_fmadd_ps(td, re, xr);
                xi = _mm256_fmadd_ps(td, im, xi);
                yr = _mm256_fmadd_ps(tdd, re, yr);
                yi = _mm256_fmadd_ps(tdd, im, yi);
            }
            onto(&mut acc[0], term.c, (xr, xi));
            onto(&mut acc[1], term.c, (yr, yi));
            for i in 0..3 {
                onto(&mut acc[2 + i], term.grad[i], (xr, xi));
            }
        }
        for (k, (re, im)) in acc.into_iter().enumerate() {
            for (row, v) in [(2 * k, re), (2 * k + 1, im)] {
                let o = ap.add(row * padded + e0);
                _mm256_storeu_pd(o, _mm256_add_pd(_mm256_loadu_pd(o), _mm256_cvtps_pd(_mm256_castps256_ps128(v))));
                _mm256_storeu_pd(o.add(4), _mm256_add_pd(_mm256_loadu_pd(o.add(4)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
            }
        }
        e0 += 8;
    }
    if end8 < padded {
        lean_f32_lanes(table, m, padded, t, dt, terms, sums, end8);
    }
}

/// LIMIT F round 25: the lean write-out without bounds checks, the kind hoisted (a segment is one kind): per kept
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

/// LIMIT F round 25: the lean kernel with the interpolation x = Σ_d t_d·T_d (and its s-slope) in f32 over eight
/// elements, widened once to two f64 halves for the five complex products (as `lean_f32_lanes`); the last block of
/// four by the f64 kernel.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lean_i8(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term], sums: &mut [f64]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn onto(y: &mut (__m256d, __m256d), c: C64, x: (__m256d, __m256d)) {
        let (cr, ci, nci) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im), _mm256_set1_pd(-c.im));
        y.0 = _mm256_fmadd_pd(cr, x.0, _mm256_fmadd_pd(nci, x.1, y.0));
        y.1 = _mm256_fmadd_pd(cr, x.1, _mm256_fmadd_pd(ci, x.0, y.1));
    }
    let term_span = m * 2 * padded;
    let tp = table.as_ptr();
    let ap = sums.as_mut_ptr();
    let end8 = padded / 8 * 8;
    let tf: Vec<f32> = t.iter().take(m).map(|&x| x as f32).collect();
    let dtf: Vec<f32> = dt.iter().take(m).map(|&x| x as f32).collect();
    let mut e0 = 0;
    while e0 < end8 {
        let at = |k: usize, h: usize| ap.add(k * padded + e0 + 4 * h);
        let mut acc: [[(__m256d, __m256d); 5]; 2] = std::array::from_fn(|h| std::array::from_fn(|k| (_mm256_loadu_pd(at(2 * k, h)), _mm256_loadu_pd(at(2 * k + 1, h)))));
        for term in terms {
            let base = tp.add(term.index * term_span + e0);
            let z = _mm256_setzero_ps();
            let (mut xr, mut xi, mut yr, mut yi) = (z, z, z, z);
            for d in 0..m {
                let re = _mm256_loadu_ps(base.add(d * 2 * padded));
                let im = _mm256_loadu_ps(base.add(d * 2 * padded + padded));
                let (td, tdd) = (_mm256_set1_ps(*tf.get_unchecked(d)), _mm256_set1_ps(*dtf.get_unchecked(d)));
                xr = _mm256_fmadd_ps(td, re, xr);
                xi = _mm256_fmadd_ps(td, im, xi);
                yr = _mm256_fmadd_ps(tdd, re, yr);
                yi = _mm256_fmadd_ps(tdd, im, yi);
            }
            let lo = |v: __m256| _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            let hi = |v: __m256| _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            for h in 0..2 {
                let (x, y) = if h == 0 { ((lo(xr), lo(xi)), (lo(yr), lo(yi))) } else { ((hi(xr), hi(xi)), (hi(yr), hi(yi))) };
                let a = &mut acc[h];
                onto(&mut a[0], term.c, x);
                onto(&mut a[1], term.c, y);
                for i in 0..3 {
                    onto(&mut a[2 + i], term.grad[i], x);
                }
            }
        }
        for h in 0..2 {
            for (k, (re, im)) in acc[h].into_iter().enumerate() {
                _mm256_storeu_pd(at(2 * k, h), re);
                _mm256_storeu_pd(at(2 * k + 1, h), im);
            }
        }
        e0 += 8;
    }
    if end8 < padded {
        lean_f32_lanes(table, m, padded, t, dt, terms, sums, end8);
    }
}

/// LIMIT F round 25: the lean kernel's bench on the real segment (`LEAN_BENCH`), each variant repeated: the kernel
/// itself; a plain read of the same bytes in the same order (eight vector adds in flight, no other arithmetic); the
/// kernel with every term on term 0's bytes (the same arithmetic, its numbers in the first-level cache); the f32
/// kernel (with its largest difference to the f64 sums).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn lean_bench(table: &[f32], m: usize, padded: usize, t: &[f64], dt: &[f64], terms: &[Term]) {
    use std::arch::x86_64::*;
    use std::sync::atomic::Ordering::Relaxed;
    const REPS: usize = 20;
    let span = m * 2 * padded;
    let mut a = vec![0.0f64; 10 * padded];
    let mut b = vec![0.0f64; 10 * padded];
    let ns = &crate::limit_a_counters::LEAN_BENCH_NS;
    let t0 = std::time::Instant::now();
    for _ in 0..REPS {
        a.iter_mut().for_each(|x| *x = 0.0);
        lean_f32_lanes(table, m, padded, t, dt, terms, &mut a, 0);
        std::hint::black_box(&a);
    }
    ns[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    let t1 = std::time::Instant::now();
    let tp = table.as_ptr();
    for _ in 0..REPS {
        let z = _mm256_setzero_ps();
        let mut s = [z; 8];
        for term in terms {
            let base = tp.add(term.index * span);
            let mut i = 0;
            while i + 64 <= span {
                for (q, sq) in s.iter_mut().enumerate() {
                    *sq = _mm256_add_ps(*sq, _mm256_loadu_ps(base.add(i + 8 * q)));
                }
                i += 64;
            }
            while i + 8 <= span {
                s[0] = _mm256_add_ps(s[0], _mm256_loadu_ps(base.add(i)));
                i += 8;
            }
        }
        std::hint::black_box(&s);
    }
    ns[1].fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
    let zero_terms: Vec<Term> = terms.iter().map(|x| Term { index: 0, ..*x }).collect();
    let t2 = std::time::Instant::now();
    for _ in 0..REPS {
        b.iter_mut().for_each(|x| *x = 0.0);
        lean_f32_lanes(table, m, padded, t, dt, &zero_terms, &mut b, 0);
        std::hint::black_box(&b);
    }
    ns[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
    let t3 = std::time::Instant::now();
    for _ in 0..REPS {
        b.iter_mut().for_each(|x| *x = 0.0);
        lean_f32_8(table, m, padded, t, dt, terms, &mut b);
        std::hint::black_box(&b);
    }
    ns[3].fetch_add(t3.elapsed().as_nanos() as u64, Relaxed);
    let mut worst = 0.0f64;
    for row in 0..10 {
        let ra = &a[row * padded..(row + 1) * padded];
        let rb = &b[row * padded..(row + 1) * padded];
        let scale = ra.iter().fold(0.0f64, |x, y| x.max(y.abs()));
        if scale > 0.0 {
            worst = worst.max(ra.iter().zip(rb).fold(0.0f64, |x, (p, q)| x.max((p - q).abs())) / scale);
        }
    }
    crate::limit_a_counters::LEAN_BENCH_ERR.fetch_max(worst.to_bits(), Relaxed);
    crate::limit_a_counters::LEAN_BENCH_REPS.fetch_add(REPS as u64, Relaxed);
    crate::limit_a_counters::LEAN_BENCH_BYTES.fetch_add((terms.len() * span * 4) as u64, Relaxed);
    // per term and block of four: 4m FMAs for the interpolation, 20 for the five complex products
    crate::limit_a_counters::LEAN_BENCH_FMA.fetch_add((terms.len() * (padded / 4) * (4 * m + 20)) as u64, Relaxed);
}

/// LIMIT F round 25: D6 as one program made once per fold: every output whose flat form (atoms × places) is not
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
        let key = fold as *const FoldPlan as usize;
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
            if let Ok(mut log) = crate::limit_a_counters::LEAN_LOG.lock() {
                log.push(format!("flat direct: {} rows, {} entries flat; {} outputs factored", prog.rows.len() - 1, prog.ents.len(), factored.len()));
            }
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

/// LIMIT STUDY F: the bound the Chebyshev degrees d ≥ mm put on each kind's elements (generator 0, jump 1) at the
/// node's coefficients: per element Σ_terms |c|·Σ_{d≥mm} |coef| for the value (|T_d| ≤ 1), and Σ_terms (|∇c| + |c|·d²·|∇s|)
/// ·Σ |coef| for the gradient (|T'_d| ≤ d²); the largest over the elements, relative to the kind's largest value
/// (`most0`, as the tails are). Returns [value, gradient] as the larger over the two kinds.
/// LIMIT_S part 2: per kind [generator, jump] the least terms whose own tails are within the share, as D8 takes them
/// for all kinds together (over the first term's largest values, the tail at J = 1 grown), at most the node's J.
fn kinds_own_terms(sc: &TableScratch, row: usize, most0: &[[f64; 2]; KINDS], share: [f64; 2], held: usize, j: usize) -> [usize; 2] {
    let mut jk = [j; 2];
    for kind in 0..2 {
        let t_at = |jj: usize| [tail_of(sc, kind, row, jj, most0[kind][0]), tail_of(sc, kind, row, jj.saturating_sub(1), most0[kind][0])];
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

/// LIMIT_S part 2: a lean segment's key for the terms j0..j.
fn lean_key(j0: usize, j: usize) -> usize {
    j0 * 1000 + j
}

/// LIMIT_S part 2: the lean node's error beside the full node's [values, gradients], relative to each kind's largest
/// value (the tails' unit): per term (`LeanSeg::err`) the Chebyshev degrees m'..m cut and the single-precision table's
/// rounding, times the term's coefficient |φψ| (values) and |∇(φψ)| plus |φψ|·|∇s| (gradients, the slope's degree
/// weight d² with the piece's 2/(b − a)). Σ over terms of the largest element's bound ≥ the largest element's sum.
fn lean_err(fold: &FoldPlan, tables: &Tables, piece: usize, sc: &TableScratch, ranges: &[([usize; 2], [usize; 2])], grad_s: &[f64; 3], most: &[[f64; 2]; KINDS]) -> [f64; 2] {
    let gs = (grad_s[0] * grad_s[0] + grad_s[1] * grad_s[1] + grad_s[2] * grad_s[2]).sqrt();
    let mut acc = [[0.0f64; 2]; 2];
    for (k, seg) in fold.segments.iter().enumerate() {
        let kind = match seg.target {
            TableTarget::Generator => 0usize,
            TableTarget::Jump => 1,
            TableTarget::Lift => continue,
        };
        for &(jfrom, jto) in ranges {
        let (j0, j) = (jfrom[kind], jto[kind]);
        if j0 >= j {
            continue;
        }
        let nj = j - j0;
        let Some(ls) = sc.lean_segs.iter().find(|(key, _)| *key == (piece, k, lean_key(j0, j))).map(|x| &x.1) else { continue };
        let (rw, rz) = ranks(fold, k);
        let zf = seg.amplitude_family as usize;
        for kp in 0..rw {
            let (phi, dphi) = match seg.leg_family {
                Some(wf) => sc.phi[wf as usize][kp],
                None => (C64::ONE, [C64::ZERO; 3]),
            };
            for kz in 0..rz {
                for jj in j0..j {
                    let (psi, dpsi) = sc.phi[zf][jj * rz + kz];
                    let c = (phi * psi).abs();
                    let gc = (0..3).map(|i| (dphi[i] * psi + phi * dpsi[i]).norm_sqr()).sum::<f64>().sqrt();
                    let [e0, e2] = ls.err[(kp * rz + kz) * nj + jj - j0];
                    acc[kind][0] += c * e0;
                    acc[kind][1] += gc * e0 + c * gs * e2;
                }
            }
        }
        }
    }
    let _ = tables;
    let mut out = [0.0f64; 2];
    for kind in 0..2 {
        if most[kind][0] > 0.0 {
            out = [out[0].max(acc[kind][0] / most[kind][0]), out[1].max(acc[kind][1] / most[kind][0])];
        }
    }
    out
}

fn cheb_bound(fold: &FoldPlan, tables: &Tables, piece: usize, sc: &TableScratch, jk: [usize; 2], mm: usize, grad_s: &[f64; 3], most: &[[f64; 2]; KINDS]) -> [f64; 2] {
    let p = &tables.pieces[piece];
    let (m, held) = (p.m, tables.held);
    let gs = (grad_s[0] * grad_s[0] + grad_s[1] * grad_s[1] + grad_s[2] * grad_s[2]).sqrt();
    let mut out = [0.0f64; 2];
    for (k, seg) in fold.segments.iter().enumerate() {
        let kind = match seg.target {
            TableTarget::Generator => 0usize,
            TableTarget::Jump => 1,
            TableTarget::Lift => continue,
        };
        if most[kind][0] == 0.0 {
            continue;
        }
        let j = jk[kind];
        let st = &tables.segments[k];
        let padded = st.padded;
        let (rw, rz) = ranks(fold, k);
        let zf = seg.amplitude_family as usize;
        let table = &st.coef[st.offset[piece]..st.offset[piece + 1]];
        let term_span = m * 2 * padded;
        let mut bv = vec![0.0f64; padded];
        let mut bg = vec![0.0f64; padded];
        for jj in 0..j {
            for kp in 0..rw {
                let (phi, dphi) = match seg.leg_family {
                    Some(wf) => sc.phi[wf as usize][kp],
                    None => (C64::ONE, [C64::ZERO; 3]),
                };
                for kz in 0..rz {
                    let (psi, dpsi) = sc.phi[zf][jj * rz + kz];
                    let c = (phi * psi).abs();
                    let gc = (0..3).map(|i| (dphi[i] * psi + phi * dpsi[i]).norm_sqr()).sum::<f64>().sqrt();
                    let base = ((kp * rz + kz) * held + jj) * term_span;
                    for d in mm..m {
                        let w2 = (d * d) as f64;
                        for e in 0..padded {
                            let a = C64::new(table[base + d * 2 * padded + e], table[base + d * 2 * padded + padded + e]).abs();
                            bv[e] += c * a;
                            bg[e] += (gc + c * w2 * gs) * a;
                        }
                    }
                }
            }
        }
        let mv = bv.iter().copied().fold(0.0, f64::max) / most[kind][0];
        let mg = bg.iter().copied().fold(0.0, f64::max) / most[kind][0];
        out = [out[0].max(mv), out[1].max(mg)];
    }
    out
}
