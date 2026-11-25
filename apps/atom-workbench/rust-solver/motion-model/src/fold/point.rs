//! The point fold N1–N8 (spec `12_structure_fold.md` §7): the model's node at one point from the plan's families, one
//! exact spectrum per folded block, ŵ and Λ shared by every segment, the values, slopes and inner terms per
//! (sum, basis vector, column, member), the one kernel `sum_terms` (`13_node.md` §8) and the one write.

use super::atoms::Factor;
use super::dense::{from_fn, Spectrum};
use super::fold_plan::*;
use crate::node::flat::{Making, Node};
use crate::split::Split;
use super::spectra::SpectralTables;
use motion_core::Mat;
use motion_atom::Scene;
use motion_core::{Vec3, Work, C64, COMPLEX, DIVISION, MOVED as MOVED_F};

/// The point fold's scratch (§7.4): sized on first use, reused for every node of the model on the thread.
#[derive(Default)]
pub struct FoldScratch {
    /// φ per leg family: rank × (value, ∇).
    phi: Vec<Vec<(C64, [C64; 3])>>,
    /// ψ per amplitude family: [k·M + m] × (value, ∇).
    psi: Vec<Vec<(C64, [C64; 3])>>,
    /// The plan's fixed lookups, made on first use (the plan is the model's, fixed for the scratch's life).
    cache: Option<Cache>,
    /// The s table's read scratch (the clusters' spectra).
    read: super::spectra::ReadScratch,
    /// The blocks the s table refused at a node (x ≥ 1, or the read failed), counted (as the table node's refusals).
    pub refusals: u64,
    /// The block loop's matrices, kept from node to node (core's products write into them).
    mats: BlockMats,
}

/// The block loop's matrices (`point_into`), shaped per block on their kept buffers.
#[derive(Default)]
struct BlockMats {
    /// W·X, the sandwich's half (the whole road).
    tmp: Mat,
    /// [x | ∂x] of the general members (d × 4·nc) and A of the single-atom members (d × nc).
    xg: Mat,
    xa: Mat,
    /// ŵ = W·[x | ∂x] and W·A.
    what: Mat,
    wa: Mat,
    /// M = D∘ŵ₀ (d × nc), Ŝ·M and Ĝ_i·M.
    m: Mat,
    ps: Mat,
    pg: Vec<Mat>,
    /// Y = [Y | ∂Y] per amplitude sum of the block side by side (d × 4·ny) and V·Y; per sum its slice of V·Y
    /// (d × 4·cols) and that slice's first cols columns (V·Y₀).
    y: Mat,
    mall: Mat,
    mz: Vec<Mat>,
    m0: Vec<Mat>,
    /// Per leg sum (the unit last) its X, and per (leg sum, amplitude sum) their products; made at this block where on.
    legs: Vec<LegX>,
    legs_on: Vec<bool>,
    products: Vec<LegProducts>,
    products_on: Vec<bool>,
}

/// What the point fold looks up per node, laid once per model.
struct Cache {
    /// Per block its outside atoms' entries within the block: (atom, [(i, j, x)]) (local indices).
    outside: Vec<Vec<(usize, Vec<(usize, usize, C64)>)>>,
    /// Per state of P its outside atoms' diagonal entries: (atom, x).
    diagonal: Vec<Vec<(usize, C64)>>,
    /// Per block its outside atoms' Frobenius norms on it (ΔG's bound, `13_node.md` §3.3's N per group).
    outside_norms: Vec<Vec<(usize, f64)>>,
    /// ΔG's atoms and norms (`FoldPlan::residual_atoms`, the one implementation).
    residual: super::fold_plan::ResidualAtoms,
    /// Per amplitude sum its tables: [without the lift, with it].
    tables: Vec<[Vec<usize>; 2]>,
    /// Per amplitude sum its family's atoms' entries on it: (atom, member, [(row in the block, column in the sum, x)]).
    amplitude_entries: Vec<Vec<(u32, u16, Vec<(u16, u16, C64)>)>>,
    /// Per amplitude sum, per member: whether the member is one atom (its X column A alone, the factor after).
    single: Vec<Vec<bool>>,
    /// Per jump element its members' set (an index into `member_sets`), and per set an element of it: the members'
    /// moments made once per set at a node (`FoldPlan::member_moments`).
    member_set: Vec<usize>,
    member_sets: Vec<usize>,
}

impl Cache {
    fn of(plan: &FoldPlan) -> Cache {
        let atoms = &plan.atoms.atoms;
        // ΔG's atoms (the outside forms' changes and the tweezer's Doppler powers j ≥ 1), entries times their scale.
        let residual = plan.residual_atoms();
        let outside_atoms = residual.atoms.clone();
        let outside: Vec<Vec<(usize, Vec<(usize, usize, C64)>)>> = plan
            .blocks
            .iter()
            .map(|blk| {
                let mut at = vec![usize::MAX; 64];
                for (i, &s) in blk.states.iter().enumerate() {
                    at[s] = i;
                }
                outside_atoms
                    .iter()
                    .map(|&a| (a, atoms[a].matrix.iter().filter(|e| at[e.0 as usize] != usize::MAX && at[e.1 as usize] != usize::MAX).map(|e| (at[e.0 as usize], at[e.1 as usize], atoms[a].scale * e.2)).collect::<Vec<_>>()))
                    .filter(|(_, v)| !v.is_empty())
                    .collect()
            })
            .collect();
        let diagonal = plan.k.iter().map(|&s| outside_atoms.iter().filter_map(|&a| atoms[a].matrix.iter().find(|e| e.0 as usize == s && e.1 as usize == s).map(|e| (a, atoms[a].scale * e.2))).collect()).collect();
        let tables = (0..plan.amplitudes.len())
            .map(|z| {
                let all: Vec<usize> = (0..plan.tables.len()).filter(|&t| plan.tables[t].amplitude as usize == z).collect();
                [all.iter().copied().filter(|&t| plan.tables[t].target != TableTarget::Lift).collect(), all]
            })
            .collect();
        let outside_norms = residual.blocks.iter().map(|b| residual.atoms.iter().copied().zip(b.iter().copied()).filter(|(_, n)| *n > 0.0).collect()).collect();
        let amplitude_entries = plan
            .amplitudes
            .iter()
            .map(|z| {
                let blk = &plan.blocks[z.block as usize];
                let fam = &plan.families[z.family as usize];
                fam.atoms
                    .iter()
                    .zip(&fam.member)
                    .map(|(&a, &m)| {
                        let entries = atoms[a as usize]
                            .matrix
                            .iter()
                            .filter_map(|&(i, j, v)| {
                                let row = blk.states.binary_search(&(i as usize)).ok()?;
                                let col = z.columns.iter().position(|&c| plan.k[c as usize] == j as usize)?;
                                Some((row as u16, col as u16, v))
                            })
                            .collect();
                        (a, m, entries)
                    })
                    .collect()
            })
            .collect();
        let mut member_sets: Vec<usize> = Vec::new();
        let member_set = (0..plan.jump_elements.len())
            .map(|e| match member_sets.iter().position(|&r| plan.jump_elements[r].members == plan.jump_elements[e].members) {
                Some(k) => k,
                None => {
                    member_sets.push(e);
                    member_sets.len() - 1
                }
            })
            .collect();
        let single = plan
            .amplitudes
            .iter()
            .map(|z| {
                let f = &plan.families[z.family as usize];
                (0..f.members.max(1)).map(|m| f.member.iter().filter(|&&x| x == m).count() == 1).collect()
            })
            .collect();
        Cache { outside, diagonal, outside_norms, residual, tables, amplitude_entries, single, member_set, member_sets }
    }
}

impl Point {
    /// N1 (§7.2). Work: per beam its amplitude, per factor a few `COMPLEX`.
    pub fn of(plan: &FoldPlan, scene: &Scene, r: Vec3, kappa: Vec3, t: f64) -> (Point, Work) {
        let beams = scene.light().field.beams();
        let tw = scene.light().trap_beam;
        let mut work = Work::default();
        let mut amps: Vec<Option<(C64, [C64; 3])>> = vec![None; beams.len()];
        let mut amp = |l: usize, work: &mut Work| -> (C64, [C64; 3]) {
            if let Some(v) = amps[l] {
                return v;
            }
            let (a, w) = beams[l].amplitude(&r);
            *work += w;
            amps[l] = Some((a.a, a.gradient));
            (a.a, a.gradient)
        };
        let atoms = &plan.atoms;
        let mut factors = Vec::with_capacity(atoms.factor_kinds.len());
        for k in &atoms.factor_kinds {
            let v = match *k {
                Factor::One => (C64::ONE, [C64::ZERO; 3]),
                Factor::Amplitude(l) => amp(l as usize, &mut work),
                Factor::Conjugate(l) => {
                    let (a, g) = amp(l as usize, &mut work);
                    (a.conj(), g.map(|x| x.conj()))
                }
                Factor::Product(l, m) => {
                    let (a, ga) = amp(l as usize, &mut work);
                    let (b, gb) = amp(m as usize, &mut work);
                    (a.conj() * b, std::array::from_fn(|i| ga[i].conj() * b + a.conj() * gb[i]))
                }
                Factor::Intensity => {
                    let (a, g) = amp(tw, &mut work);
                    (C64::real(a.norm_sqr()), std::array::from_fn(|i| C64::real(2.0 * (a.conj() * g[i]).re)))
                }
                Factor::Tweezer => amp(tw, &mut work),
            };
            factors.push(v);
        }
        work += Work(4.0 * COMPLEX * factors.len() as f64);
        let (a, g) = amp(tw, &mut work);
        let s = a.norm_sqr();
        let grad_s = std::array::from_fn(|i| 2.0 * (a.conj() * g[i]).re);
        let members = plan.families.iter().map(|f| f.member_keys.iter().map(|k| -scene.doppler(k, &kappa)).collect()).collect();
        // The tweezer's Doppler powers δ_tw^j, j < j_pt (spec §5.2); zero beyond.
        let delta = if atoms.tweezer_key.is_empty() { 0.0 } else { scene.doppler(&atoms.tweezer_key, &kappa) };
        let (j_pt, _) = super::truncation_of(&atoms.power_sizes, &atoms.power_coefficients, atoms.radius, atoms.recoil, atoms.terms, delta);
        let coefficients: Vec<f64> = (0..atoms.coefficients.max(1)).map(|j| if j < j_pt { delta.powi(j as i32) } else { 0.0 }).collect();
        let point = Point { r, kappa, t, s, grad_s, factors, coefficients, members, tweezer_delta: delta, tweezer_terms: j_pt as u32 };
        (point, work)
    }

    /// c_atom = scale·factor·coefficient and its gradient (N2).
    fn atom(&self, a: &AtomTerm) -> (C64, [C64; 3]) {
        let (x, g) = self.factors[a.factor as usize];
        let c = a.scale * self.coefficients[a.coefficient as usize];
        (c * x, g.map(|y| c * y))
    }
}

#[cfg(test)]
thread_local! {
    /// Per stage (N1–N2, N3, N4, N5, N6, N7) its time and work, the tests' profile.
    pub(crate) static STAGES: std::cell::RefCell<[(f64, f64); 24]> = const { std::cell::RefCell::new([(0.0, 0.0); 24]) };
}
#[cfg(test)]
thread_local! {
    /// The table road's largest booked term of the last node: (class, numerator, denominator) -- the tests' look.
    pub(crate) static SHIFTED: std::cell::Cell<(usize, f64, f64)> = const { std::cell::Cell::new((0, 0.0, 0.0)) };
    /// The table road's x2 terms, the largest since the tests reset it: [max|D|·|z − c|·‖N − 1‖, max|D|·‖M − Λ‖].
    pub(crate) static X2_TERMS: std::cell::Cell<[f64; 2]> = const { std::cell::Cell::new([0.0; 2]) };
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
fn stage(_: usize, _: &mut std::time::Instant, _: Work, _: &mut f64) {}

/// The point fold into `node` (§7.2). Precondition: `node` started on this model's layout, its slots the plan's beats.
/// Guarantee: every cell the plan's formula at the point, up to rounding and the booked span (`dropped`). Work: counted
/// (§7.3).
#[allow(clippy::too_many_arguments)]
pub fn point_into(plan: &FoldPlan, spectra: Option<&SpectralTables>, scene: &Scene, r: Vec3, kappa: Vec3, t: f64, making: Making, split: Option<&Split>, buf: &mut FoldScratch, node: &mut Node) -> Result<Work, String> {
    let mut work = node.start(r, kappa, t, making);
    let (point, w) = Point::of(plan, scene, r, kappa, t);
    work += w;
    let atoms = &plan.atoms;
    let mut clock = std::time::Instant::now();
    let mut last = 0.0;
    let n = plan.k.len();
    let slots = node.layout.beats.len();
    let sn2 = slots * n * n;
    // ---- N2: φ, ψ
    buf.phi.resize_with(plan.families.len(), Vec::new);
    buf.psi.resize_with(plan.families.len(), Vec::new);
    for (fi, f) in plan.families.iter().enumerate() {
        let r = f.rank as usize;
        let m = f.members.max(1) as usize;
        let len = if f.kind == FamilyKind::Leg { r } else { r * m };
        let out = if f.kind == FamilyKind::Leg { &mut buf.phi[fi] } else { &mut buf.psi[fi] };
        out.clear();
        out.resize(len, (C64::ZERO, [C64::ZERO; 3]));
        for (ai, &a) in f.atoms.iter().enumerate() {
            let (c, g) = point.atom(&atoms.atoms[a as usize]);
            let mem = if f.kind == FamilyKind::Leg { 0 } else { f.member[ai] as usize };
            for k in 0..r {
                let x = f.coords[ai][k];
                let o = &mut out[if f.kind == FamilyKind::Leg { k } else { k * m + mem }];
                o.0 += x * c;
                for i in 0..3 {
                    o.1[i] += x * g[i];
                }
            }
        }
        work += Work(4.0 * COMPLEX * (f.atoms.len() * r) as f64);
    }
    stage(0, &mut clock, work, &mut last);
    // ΔG on the 32 states (the other forms' change from rest) and its gradient, as sparse sums over the outside atoms.
    if buf.cache.is_none() {
        buf.cache = Some(Cache::of(plan));
    }
    let cache = buf.cache.take().expect("the cache");
    let mut mats = std::mem::take(&mut buf.mats);
    // Each ΔG atom's change at the point (its scale in the entries): an outside atom's factor less its rest value, a
    // Doppler power's coefficient times its factor (spec §7.2 N3: ΔG holds Σ_{1≤j<j_pt} δ_tw^j·s·T_j).
    let outside: Vec<(usize, C64, [C64; 3])> = cache
        .residual
        .atoms
        .iter()
        .map(|&i| {
            let a = &atoms.atoms[i];
            let (x, g) = point.factors[a.factor as usize];
            match a.kind {
                AtomKind::Outside { .. } => (i, x - atoms.rest[a.factor as usize], g),
                _ => {
                    let c = point.coefficients[a.coefficient as usize];
                    (i, x.scale(c), g.map(|y| y.scale(c)))
                }
            }
        })
        .collect();
    // Per outside atom its factor's change from rest and its gradient.
    let mut change = vec![(C64::ZERO, [C64::ZERO; 3]); atoms.atoms.len()];
    for &(ai, x, g) in &outside {
        change[ai] = (x, g);
    }
    let axes: Vec<usize> = (0..3).filter(|&i| outside.iter().any(|o| o.2[i] != C64::ZERO)).collect();
    // W_e per jump element at the point (`photon_weight_at`), once: the write and N8's x_W read it.
    let weights: Vec<f64> = (0..plan.jump_elements.len()).map(|e| plan.photon_weight_at(e, &point)).collect();
    let mut w_most = 0.0_f64;
    let half = 0.5;
    let nq = node.layout.n_q * n;
    // ---- N3–N5 per block
    // r = max over the blocks of ‖V‖·‖W‖·max|D| (‖·‖ as √(‖·‖₁‖·‖∞)): the fold's resolvent size for x_tw (spec §5.2).
    let mut r_fold = 0.0_f64;
    // Per jump element Σ_m |A_m|, the members' moduli summed (spec §5.10's x_W): bounded per table by
    // Σ_k′ |φ_k′|·(|Λ_k′|·Σ_m |y_m|)[b, a] (the triangle inequality on F = Λ_k′·y), per direct by its modulus.
    let mut members_abs = vec![0.0_f64; plan.jump_elements.len()];
    // The table road's booked shifts per generator value cell and per jump element: (ε-part, g-part) (N8).
    let mut shifted_h = vec![(0.0_f64, 0.0_f64); if spectra.is_some() { sn2 } else { 0 }];
    let mut shifted_j = vec![(0.0_f64, 0.0_f64); if spectra.is_some() { plan.jump_elements.len() } else { 0 }];
    for (xi, blk) in plan.blocks.iter().enumerate() {
        let zs: Vec<usize> = (0..plan.amplitudes.len()).filter(|&z| plan.amplitudes[z].block as usize == xi).collect();
        if zs.is_empty() {
            continue;
        }
        let d = blk.states.len();
        // ---- N3: the block's spectrum, off its s table where it reads (the table road), else decomposed whole.
        // The table road (spec §7.2 N3, §7.5; the eleventh ruling): G₀ = B + s·S on the table's spectrum, ΔG and ΔE out
        // of the denominator, booked by x = r·(‖ΔG‖ + |ΔE|), ε = x/(1 − x), g = r·(‖∇ΔG‖ + |∇ΔE|) per amplitude sum,
        // r(s) the table's Neumann bound inflated by the members' offsets, r/(1 − |f_m|·r). x ≥ 1 for a sum: refused.
        // The table's decomposition is the exact one of G₀ up to its residual: with N = V⁻¹V and M = V⁻¹G₀V as made,
        // (z − G₀)⁻¹ = V(zN − M)⁻¹V⁻¹ exactly, and about any centre c, zN − M = (z − c)N − V⁻¹(G₀ − c)V, so against
        // V(z − Λ)⁻¹V⁻¹ the change is booked by x2 = max|D|·(max|z − c|·‖N − 1‖ + ‖V⁻¹(G₀ − c)V − (Λ − c)‖) (round 18:
        // c the sum's centre, the bound unchanged by a shift of every energy), ε2 = x2/(1 − x2), on the eigenbasis's size
        // ‖V‖‖V⁻¹‖·max|D|; the residuals bounded on the whole piece from its series when the table is made
        // (`spectra::residuals`), through the clusters' U at the node.
        // The slope read off the table, T̂_s, differs from V⁻¹SV by its residual δT (`Read::residual`): the gradient's
        // term V·D·(T̂_s·∂_is)·D·ŵ moves by at most ‖V‖‖V⁻¹‖·max|D|²·δT·max|∂_is| per unit of L·A.
        // Per amplitude sum: (ε, g, r, ε2, ‖V‖‖V⁻¹‖·max|D|, ‖V‖‖V⁻¹‖·max|D|²·δT).
        let mut road: Option<(super::spectra::Read, Vec<(f64, f64, f64, f64, f64, f64)>)> = None;
        if let Some(table) = spectra.and_then(|t| t.blocks.get(xi)).and_then(|b| b.as_ref()) {
            match table.read(point.s, &mut buf.read) {
                Ok((read, w)) => {
                    work += w;
                    stage(19, &mut clock, work, &mut last);
                    // The decomposition's residual, bounded on the piece at the table's making (no product here).
                    let [n_res, t_res] = read.residual;
                    let vw = norm_bound(&read.right.data, d) * norm_bound(&read.left.data, d);
                    // The eigenvalues sorted by their real parts, for the exact nearest |z − λ| (below).
                    let mut by_re: Vec<C64> = read.values.clone();
                    by_re.sort_by(|a, b| a.re.total_cmp(&b.re));
                    // ‖ΔG‖ and ‖∇ΔG‖ by the outside atoms' Frobenius norms on the block, at this point's changes.
                    let (mut dg_norm, mut dg_grad) = (0.0_f64, 0.0_f64);
                    for &(ai, n) in &cache.outside_norms[xi] {
                        let (x, gx) = change[ai];
                        dg_norm += x.abs() * n;
                        dg_grad += gx.iter().map(|z| z.abs()).fold(0.0, f64::max) * n;
                    }
                    let mut bounds = Vec::with_capacity(zs.len());
                    let mut held = true;
                    for (q, &zi) in zs.iter().enumerate() {
                        let z = &plan.amplitudes[zi];
                        let zf = &plan.families[z.family as usize];
                        let mm = zf.members.max(1) as usize;
                        // Each member's offset from the column energy: its frequency shift and its Doppler.
                        let offs: Vec<f64> = (0..mm)
                            .map(|m| zf.member.iter().position(|&x| x as usize == m).map_or(0.0, |a| -zf.shifts[a]) + point.members[z.family as usize].get(m).copied().unwrap_or(0.0))
                            .collect();
                        let far = offs.iter().map(|f| f.abs()).fold(0.0, f64::max);
                        let r0 = read.norms[q];
                        let r = if far * r0 < 1.0 { r0 / (1.0 - far * r0) } else { f64::INFINITY };
                        // max|D| and max|z| over the sum's columns and members, z = z_a(s) + f_m (the table road's), once per
                        // (column, member): the exact min_λ |z − λ|, from the nearest real part outward, stopping where
                        // |z − Re λ| alone reaches the best so far (|z − λ| ≥ |z − Re λ| for a real z).
                        // About the sum's centre c_z (round 18): x2 = max|D|·(max|z − c_z|·‖N − 1‖ + ‖V⁻¹(G₀ − c_z)V − (Λ − c_z)‖),
                        // invariant under a shift of every energy.
                        let (centre, m_res) = (table.centres[q], read.shifted[q]);
                        let (mut dmax, mut zmax) = (0.0_f64, 0.0_f64);
                        for e in &z.energies {
                            for &f in &offs {
                                let zz = e[0] + e[1] * point.s + f;
                                zmax = zmax.max((zz - centre).abs());
                                let k = by_re.partition_point(|l| l.re < zz);
                                let mut best = f64::INFINITY;
                                let (mut lo, mut hi) = (k, k);
                                loop {
                                    let left = (lo > 0).then(|| (zz - by_re[lo - 1].re).abs());
                                    let right = (hi < by_re.len()).then(|| (by_re[hi].re - zz).abs());
                                    let take_left = match (left, right) {
                                        (Some(l), Some(r)) => l <= r,
                                        (Some(_), None) => true,
                                        (None, Some(_)) => false,
                                        (None, None) => break,
                                    };
                                    let (gap, i) = if take_left { (left.unwrap_or(0.0), lo - 1) } else { (right.unwrap_or(0.0), hi) };
                                    if gap >= best {
                                        break;
                                    }
                                    best = best.min((C64::real(zz) - by_re[i]).abs());
                                    if take_left {
                                        lo -= 1;
                                    } else {
                                        hi += 1;
                                    }
                                }
                                dmax = dmax.max(1.0 / best);
                            }
                        }
                        let x2 = dmax * (zmax * n_res + m_res);
                        #[cfg(test)]
                        X2_TERMS.with(|c| {
                            let [a, b] = c.get();
                            c.set([a.max(dmax * zmax * n_res), b.max(dmax * m_res)]);
                        });
                        let (mut de, mut dde) = (0.0_f64, 0.0_f64);
                        for &col in &z.columns {
                            let (mut e, mut g) = (C64::ZERO, [C64::ZERO; 3]);
                            for &(atom, y) in &cache.diagonal[col as usize] {
                                let (x, gx) = change[atom];
                                e += x * y;
                                for a in 0..3 {
                                    g[a] += gx[a] * y;
                                }
                            }
                            de = de.max(e.re.abs());
                            dde = dde.max(g.iter().map(|z| z.re.abs()).fold(0.0, f64::max));
                        }
                        let x = r * (dg_norm + de);
                        if !(x < 1.0 && x2 < 1.0) {
                            held = false;
                            break;
                        }
                        bounds.push((x / (1.0 - x), r * (dg_grad + dde), r, x2 / (1.0 - x2), vw * dmax, vw * dmax * dmax * t_res));
                    }
                    work += Work(4.0 * (cache.outside_norms[xi].len() + zs.len()) as f64);
                    if held {
                        road = Some((read, bounds));
                    } else {
                        buf.refusals += 1;
                    }
                }
                Err(_) => buf.refusals += 1,
            }
        }
        let on_table = road.is_some();
        let mut dg = vec![(C64::ZERO, [C64::ZERO; 3]); if on_table { 0 } else { d * d }];
        let (lam, v, wl, s_hat, g_hat): (Vec<C64>, Mat, Mat, Mat, Vec<(usize, Mat)>);
        let mut road_bounds = None;
        if let Some((read, bounds)) = road {
            // The table's read moved in, not copied.
            lam = read.values;
            v = read.right;
            wl = read.left;
            s_hat = Mat { rows: d, cols: d, data: read.s_hat };
            g_hat = Vec::new();
            road_bounds = Some(bounds);
            stage(6, &mut clock, work, &mut last);
        } else {
            for (ai, entries) in &cache.outside[xi] {
                let (x, gx) = change[*ai];
                for &(i, j, y) in entries {
                    let o = &mut dg[i * d + j];
                    o.0 += x * y;
                    for a in 0..3 {
                        o.1[a] += gx[a] * y;
                    }
                }
                work += Work(4.0 * COMPLEX * entries.len() as f64);
            }
            let g = from_fn(d, d, |i, j| blk.b[i * d + j] + blk.s[i * d + j] * point.s + dg[i * d + j].0);
            stage(7, &mut clock, work, &mut last);
            let (sp, w) = Spectrum::of_no_kappa(&g).map_err(|e| format!("a folded block's spectrum did not converge ({e:?})"))?;
            work += w;
            stage(6, &mut clock, work, &mut last);
            lam = sp.eig.values;
            v = sp.eig.right;
            wl = sp.eig.left;
            s_hat = Mat::default();
            g_hat = Vec::new();
        }
        let nvw = norm_bound(&v.data, d) * norm_bound(&wl.data, d);
        work += Work(4.0 * (d * d) as f64);
        // Ŝ = W S V, Ĝ_i = W ∂ΔG_i V (the whole road).
        // W·X·V by core's product (`Mat::mul_into`), W·X into the kept `tmp`.
        let sandwich = |x: Mat, tmp: &mut Mat| -> Mat {
            let _ = Mat::mul_into(&wl, &x, tmp);
            let mut out = x;
            let _ = Mat::mul_into(tmp, &v, &mut out);
            out
        };
        let (s_hat, g_hat) = if on_table {
            (s_hat, g_hat)
        } else {
            let sh = sandwich(Mat { rows: d, cols: d, data: blk.s.clone() }, &mut mats.tmp);
            // Only where ΔG reaches this block (its outside atoms' entries).
            let block_axes: &[usize] = if cache.outside[xi].is_empty() { &[] } else { &axes };
            let gh: Vec<(usize, Mat)> = block_axes.iter().map(|&a| (a, sandwich(Mat { rows: d, cols: d, data: dg.iter().map(|x| x.1[a]).collect() }, &mut mats.tmp))).collect();
            work += Work(COMPLEX * (2 * d * d * d * (1 + gh.len())) as f64);
            (sh, gh)
        };
        let lam = &lam;
        stage(1, &mut clock, work, &mut last);
        // The table road's booking per table of the block (N8's shifted), elementwise by |L R A| ≤ ‖L_b‖‖R‖‖A_a‖ with
        // L = Σ_k′ |φ_k′|·n_k′ and A = Σ_a |c_a|·n_a (their gradients' likewise):
        // - values: (ε·r + ε2·ρ)·L·A, ρ = ‖V‖‖V⁻¹‖·max|D| (the eigenbasis's size);
        // - gradients: g·r·L·A (∇ΔG, ∇ΔE out), and each resolvent's change in the gradient's terms, ((1 + ε)² − 1)·S_g(r)
        //   + ((1 + ε2)² − 1)·S_g(ρ), S_g(R) = R·(L_g·A + L·A_g) + R²·L·A·‖S‖·max|∂_is|; and the slope's residual,
        //   (1 + ε)²(1 + ε2)²·‖V‖‖V⁻¹‖·max|D|²·δT·L·A·max|∂_is| (the samples' own errors, round 16).
        // An H place takes ½ of it, its conjugate place ½; a jump element whole (× W_e at N8).
        if let Some(bounds) = &road_bounds {
            let s_norm = norm_bound(&blk.s, d);
            let ds = point.grad_s.iter().map(|x| x.abs()).fold(0.0, f64::max);
            for (q, &zi) in zs.iter().enumerate() {
                let z = &plan.amplitudes[zi];
                let zf = &plan.families[z.family as usize];
                let (eps, g, r, eps2, rho, slope) = bounds[q];
                let (mut amp, mut amp_g) = (0.0_f64, 0.0_f64);
                for (&a, &n) in zf.atoms.iter().zip(&z.column_norms) {
                    let (c, gc) = point.atom(&atoms.atoms[a as usize]);
                    amp += c.abs() * n;
                    amp_g += gc.iter().map(|x| x.abs()).fold(0.0, f64::max) * n;
                }
                for &ti in &cache.tables[zi][making.lift as usize] {
                    let t = &plan.tables[ti];
                    let (leg, leg_g) = match t.leg {
                        Some(w) => {
                            let wsum = &plan.legs[w as usize];
                            let f = &buf.phi[wsum.family as usize];
                            (
                                f.iter().zip(&wsum.row_norms).map(|(p, &n)| p.0.abs() * n).sum::<f64>(),
                                f.iter().zip(&wsum.row_norms).map(|(p, &n)| p.1.iter().map(|x| x.abs()).fold(0.0, f64::max) * n).sum::<f64>(),
                            )
                        }
                        None => (1.0, 0.0),
                    };
                    let sg = |rr: f64| rr * (leg_g * amp + leg * amp_g) + rr * rr * leg * amp * s_norm * ds;
                    let value = (eps * r + eps2 * rho) * leg * amp;
                    let grad = g * r * leg * amp + ((1.0 + eps).powi(2) - 1.0) * sg(r) + ((1.0 + eps2).powi(2) - 1.0) * sg(rho) + (1.0 + eps).powi(2) * (1.0 + eps2).powi(2) * slope * leg * amp * ds;
                    match t.target {
                        TableTarget::Generator => {
                            for (k, &p) in t.place.iter().enumerate() {
                                if p == u32::MAX {
                                    continue;
                                }
                                for c in [p, t.conjugate_place[k]] {
                                    shifted_h[c as usize].0 += 0.5 * value;
                                    shifted_h[c as usize].1 += 0.5 * grad;
                                }
                            }
                        }
                        TableTarget::Jump => {
                            for &p in t.place.iter().filter(|&&p| p != u32::MAX) {
                                shifted_j[p as usize].0 += value;
                                shifted_j[p as usize].1 += grad;
                            }
                        }
                        TableTarget::Lift => {}
                    }
                }
            }
        }
        stage(2, &mut clock, work, &mut last);
        // ---- N4: every (amplitude sum, column a, member m) of the block side by side, x and its three gradients
        // beside (the prototype's batch, impl-n fold.rs l.1143–1185); per sum z its columns from col0[q], its Y columns
        // from ycol0[q].
        let mut col0 = Vec::with_capacity(zs.len());
        let mut ycol0 = Vec::with_capacity(zs.len());
        let (mut nc, mut ny) = (0usize, 0usize);
        for &zi in &zs {
            let z = &plan.amplitudes[zi];
            let mm = plan.families[z.family as usize].members.max(1) as usize;
            col0.push(nc);
            ycol0.push(ny);
            nc += z.columns.len() * mm;
            ny += z.columns.len();
        }
        let w4 = 4 * nc;
        zeroed(&mut mats.xg, d, w4);
        // A member of one atom (each beam of a frequency, PGC3D's every column): x = c·A[:, a] and ∂x = ∇c·A[:, a], so
        // W·[x, ∂x] = [c, ∇c]·(W·A[:, a]): its column is A alone, multiplied once and scaled after (impl-n fold.rs
        // l.1165–1167, l.1202–1209: a `single` component's X without its factor, the factor on X̂ and its gradients).
        zeroed(&mut mats.xa, d, nc);
        let mut factor_of: Vec<Option<(C64, [C64; 3])>> = vec![None; nc];
        let mut general = false;
        // Per column its z_a + f_m, e_a and ∂_iΔE_a.
        let mut zc = vec![0.0; nc];
        let mut ec = vec![0.0; nc];
        let mut dec = vec![[0.0; 3]; nc];
        for (q, &zi) in zs.iter().enumerate() {
            let z = &plan.amplitudes[zi];
            let zf = &plan.families[z.family as usize];
            let (rz, mm) = (zf.rank as usize, zf.members.max(1) as usize);
            let cols = z.columns.len();
            let offsets: Vec<f64> = (0..mm).map(|m| zf.member.iter().position(|&x| x as usize == m).map_or(0.0, |a| -zf.shifts[a])).collect();
            let psi = &buf.psi[z.family as usize];
            for (ai, &col) in z.columns.iter().enumerate() {
                let (mut de, mut dde) = (C64::ZERO, [C64::ZERO; 3]);
                for &(atom, y) in &cache.diagonal[col as usize] {
                    let (x, gx) = change[atom];
                    de += x * y;
                    for a in 0..3 {
                        dde[a] += gx[a] * y;
                    }
                }
                let [c0, c1] = z.energies[ai];
                // The table road keeps ΔE out of the denominator (booked in ε, g).
                let za = c0 + c1 * point.s + if on_table { 0.0 } else { de.re };
                for m in 0..mm {
                    let c = col0[q] + ai * mm + m;
                    zc[c] = za + offsets[m] + point.members[z.family as usize].get(m).copied().unwrap_or(0.0);
                    ec[c] = c1;
                    dec[c] = if on_table { [0.0; 3] } else { dde.map(|x| x.re) };
                }
            }
            // X from the family's atoms' own sparse entries at their point coefficients (impl-n fold.rs l.1158–1176:
            // each `rest` entry onto its column, its factor's three gradients beside), not through the span's basis.
            let _ = (rz, psi);
            for (atom, m, entries) in &cache.amplitude_entries[zi] {
                let (c, g) = point.atom(&atoms.atoms[*atom as usize]);
                if cache.single[zi][*m as usize] {
                    for &(i, ai, v) in entries {
                        let col = col0[q] + ai as usize * mm + *m as usize;
                        mats.xa.data[i as usize * nc + col] += v;
                        factor_of[col] = Some((c, g));
                    }
                    work += Work(MOVED_F * entries.len() as f64);
                    continue;
                }
                general = true;
                for &(i, ai, v) in entries {
                    let (i, ai) = (i as usize, ai as usize);
                    let row = i * w4;
                    let col = col0[q] + ai * mm + *m as usize;
                    mats.xg.data[row + col] += c * v;
                    for a in 0..3 {
                        mats.xg.data[row + (1 + a) * nc + col] += g[a] * v;
                    }
                }
                work += Work(COMPLEX * (4 * entries.len()) as f64);
            }
        }
        stage(12, &mut clock, work, &mut last);
        if general {
            work += Mat::mul_into(&wl, &mats.xg, &mut mats.what);
        } else {
            zeroed(&mut mats.what, d, w4);
        }
        if factor_of.iter().any(Option::is_some) {
            let _ = Mat::mul_into(&wl, &mats.xa, &mut mats.wa);
            let what = &mut mats.what.data;
            for i in 0..d {
                for (c, f) in factor_of.iter().enumerate() {
                    let Some((cv, g)) = f else { continue };
                    let y = mats.wa.data[i * nc + c];
                    what[i * w4 + c] = *cv * y;
                    for a in 0..3 {
                        what[i * w4 + (1 + a) * nc + c] = g[a] * y;
                    }
                }
            }
            work += Work(COMPLEX * (d * d * nc + 4 * d * nc) as f64);
        }
        stage(13, &mut clock, work, &mut last);
        // ---- N5: D, M = D∘ŵ₀ and ∂_iM = D∘(ŵ_i + (T̂_s·∂_is + Ĝ_i)M − (e_a·∂_is + ∂_iΔE_a)M) (impl-n fold.rs
        // l.1199–1247): the slope in s joins the gradient once, e_a·∂_is in this one place (SPEC_REVIEW l.178).
        let mut inv = vec![C64::ZERO; d * nc];
        zeroed(&mut mats.m, d, nc);
        for i in 0..d {
            for c in 0..nc {
                let dn = C64::ONE / (C64::real(zc[c]) - lam[i]);
                r_fold = r_fold.max(nvw * dn.norm_sqr().sqrt());
                inv[i * nc + c] = dn;
                mats.m.data[i * nc + c] = mats.what.data[i * w4 + c] * dn;
            }
        }
        work += Work((COMPLEX + DIVISION) * (d * nc) as f64);
        stage(8, &mut clock, work, &mut last);
        work += Mat::mul_into(&s_hat, &mats.m, &mut mats.ps);
        if mats.pg.len() < g_hat.len() {
            mats.pg.resize_with(g_hat.len(), Mat::default);
        }
        for (k, (_, g)) in g_hat.iter().enumerate() {
            work += Mat::mul_into(g, &mats.m, &mut mats.pg[k]);
        }
        stage(9, &mut clock, work, &mut last);
        // Summed over the members: Y on each row [Y | ∂_1Y | ∂_2Y | ∂_3Y] (d × 4·ny), Y₀ apart (d × ny); and Σ_m |M|
        // (x_W's member sums).
        zeroed(&mut mats.y, d, 4 * ny);
        if mats.mz.len() < zs.len() {
            mats.mz.resize_with(zs.len(), Mat::default);
            mats.m0.resize_with(zs.len(), Mat::default);
        }
        let mut yabs = vec![0.0_f64; d * ny];
        let ds = point.grad_s;
        for (q, &zi) in zs.iter().enumerate() {
            let z = &plan.amplitudes[zi];
            let mm = plan.families[z.family as usize].members.max(1) as usize;
            let cols = z.columns.len();
            for i in 0..d {
                for ai in 0..cols {
                    let mut acc = [C64::ZERO; 4];
                    let mut abs = 0.0;
                    for m in 0..mm {
                        let c = col0[q] + ai * mm + m;
                        let at = i * nc + c;
                        let y = mats.m.data[at];
                        let dn = inv[at];
                        let sy = mats.ps.data[at];
                        acc[0] += y;
                        abs += y.re.hypot(y.im);
                        let mut g = [C64::ZERO; 3];
                        for a in 0..3 {
                            let w = i * w4 + (1 + a) * nc + c;
                            g[a] = mats.what.data[w] + sy.scale(ds[a]) - y.scale(ec[c] * ds[a] + dec[c][a]);
                        }
                        for (k, (a, _)) in g_hat.iter().enumerate() {
                            g[*a] += mats.pg[k].data[at];
                        }
                        for a in 0..3 {
                            acc[1 + a] += g[a] * dn;
                        }
                    }
                    // Y per amplitude sum, [Y | ∂_1Y | ∂_2Y | ∂_3Y] of its columns side by side (d × 4·cols): a leg sum
                    // multiplies only the sums it pairs with.
                    let o = ycol0[q] + ai;
                    for (kind, x) in acc.iter().enumerate() {
                        mats.y.data[i * 4 * ny + 4 * ycol0[q] + kind * cols + ai] = *x;
                    }
                    yabs[i * ny + o] = abs;
                }
            }
        }
        work += Work(COMPLEX * (d * nc * (8 + g_hat.len())) as f64);
        stage(10, &mut clock, work, &mut last);
        // ---- The amplitudes taken to the states' basis once per block, M = V·[Y | ∂Y] (impl-n Out::contract, M = V Ẑ,
        // l.1737–1743), M₀ = V·Y apart; and |V|·Σ_m|M_m| for x_W's member sums.
        // One product for every sum of the block, each sum's slice then laid apart (M and M₀) for its leg products.
        work += Mat::mul_into(&v, &mats.y, &mut mats.mall);
        for (q, &zi) in zs.iter().enumerate() {
            let cols = plan.amplitudes[zi].columns.len();
            let (mall, mz, m0) = (&mats.mall.data, &mut mats.mz[q], &mut mats.m0[q]);
            zeroed(mz, d, 4 * cols);
            zeroed(m0, d, cols);
            for i in 0..d {
                let row = &mall[i * 4 * ny + 4 * ycol0[q]..i * 4 * ny + 4 * ycol0[q] + 4 * cols];
                mz.data[i * 4 * cols..(i + 1) * 4 * cols].copy_from_slice(row);
                m0.data[i * cols..(i + 1) * cols].copy_from_slice(&row[..cols]);
            }
        }
        stage(21, &mut clock, work, &mut last);
        let mut vabs = vec![0.0_f64; d * ny];
        for i in 0..d {
            for k in 0..d {
                let a = v.data[i * d + k].re.hypot(v.data[i * d + k].im);
                if a != 0.0 {
                    for o in 0..ny {
                        vabs[i * ny + o] += a * yabs[k * ny + o];
                    }
                }
            }
        }
        work += Work((2 * d * d * ny) as f64);
        // ---- The legs, summed at the point (impl-n Out::legs, l.1841–1876): X = Σ_k′ φ_k′ L_k′, ∂X = Σ_k′ ∂φ_k′ L_k′;
        // one product of the leg sum with the block's M side by side, ∂X·M₀ where it moves (impl-n l.1878–1892); the
        // unit leg is the identity (M itself).
        stage(22, &mut clock, work, &mut last);
        // The legs summed once each; their products per (leg sum, amplitude sum) it pairs with.
        let unit = plan.legs.len();
        let keys = plan.legs.len() + 1;
        mats.legs_on.clear();
        mats.legs_on.resize(keys, false);
        if mats.legs.len() < keys {
            mats.legs.resize_with(keys, LegX::default);
        }
        mats.products_on.clear();
        mats.products_on.resize(keys * zs.len(), false);
        if mats.products.len() < keys * zs.len() {
            mats.products.resize_with(keys * zs.len(), LegProducts::default);
        }
        for (q, &zi) in zs.iter().enumerate() {
            for &ti in &cache.tables[zi][making.lift as usize] {
                let t = &plan.tables[ti];
                let key = t.leg.map_or(unit, |w| w as usize);
                if !mats.legs_on[key] {
                    work += leg_sum(plan, &buf.phi, t.leg, d, &mut mats.legs[key]);
                    mats.legs_on[key] = true;
                }
                if !mats.products_on[key * zs.len() + q] {
                    work += leg_products(&mats.legs[key], &mats.mz[q], &mats.m0[q], &mut mats.products[key * zs.len() + q]);
                    mats.products_on[key * zs.len() + q] = true;
                }
            }
        }
        stage(11, &mut clock, work, &mut last);
        for (q, &zi) in zs.iter().enumerate() {
            let cols = plan.amplitudes[zi].columns.len();
            for &ti in &cache.tables[zi][making.lift as usize] {
                let t = &plan.tables[ti];
                let key = t.leg.map_or(unit, |w| w as usize);
                let (lx, lp) = (&mats.legs[key], &mats.products[key * zs.len() + q]);
                // The unit leg's products are M itself.
                let all = if lx.unit { &mats.mz[q].data } else { &lp.all.data };
                let rows = t.rows as usize;
                // Written straight into the node (impl-n Out::contract l.1745–1807: each pair's slice of the leg sum's
                // products onto its outputs): H half on its place and half conjugate on the conjugate place, a jump
                // element times W_e, the lift as it is.
                for b in 0..rows {
                    for ai in 0..cols {
                        let k = b * cols + ai;
                        let place = t.place[k];
                        if place == u32::MAX {
                            continue;
                        }
                        let at = b * 4 * cols + ai;
                        let v = all[at];
                        let g: [C64; 3] = std::array::from_fn(|a| {
                            let x = all[at + (1 + a) * cols];
                            if lp.moving {
                                x + lp.dmoving.data[(a * rows + b) * cols + ai]
                            } else {
                                x
                            }
                        });
                        let p = place as usize;
                        match t.target {
                            TableTarget::Generator => {
                                let c = t.conjugate_place[k] as usize;
                                node.elements[p] += v.scale(half);
                                node.elements[c] += v.conj().scale(half);
                                for i in 0..3 {
                                    node.elements[(1 + i) * sn2 + p] += g[i].scale(half);
                                    node.elements[(1 + i) * sn2 + c] += g[i].conj().scale(half);
                                }
                            }
                            TableTarget::Jump => {
                                let we = weights[p];
                                w_most = w_most.max(we);
                                node.jump[p] += v.scale(we);
                                for i in 0..3 {
                                    node.jump_grad[p][i] += g[i].scale(we);
                                }
                            }
                            TableTarget::Lift => {
                                node.lift[p] += v;
                                for i in 0..3 {
                                    node.lift[(1 + i) * nq + p] += g[i];
                                }
                            }
                        }
                    }
                }
                work += Work(COMPLEX * 8.0 * t.place.len() as f64);
                if t.target == TableTarget::Jump {
                    for b in 0..rows {
                        for ai in 0..cols {
                            let p = t.place[b * cols + ai];
                            if p == u32::MAX {
                                continue;
                            }
                            let o = ycol0[q] + ai;
                            let x: f64 = (0..d).map(|x| lx.moduli[b * d + x] * vabs[x * ny + o]).sum();
                            members_abs[p as usize] += x;
                        }
                    }
                    work += Work(2.0 * (rows * d * cols) as f64);
                }
            }
        }
        stage(17, &mut clock, work, &mut last);
    }
    stage(3, &mut clock, work, &mut last);
    buf.cache = Some(cache);
    buf.mats = mats;
    // ---- N6–N7: the tables' elements were written straight into the node above; the direct terms here.
    for dct in &plan.directs {
        let r = dct.basis.len();
        let mut coef = vec![(C64::ZERO, [C64::ZERO; 3]); r];
        for (ai, &a) in dct.atoms.iter().enumerate() {
            let (c, g) = point.atom(&atoms.atoms[a as usize]);
            for k in 0..r {
                let x = dct.coords[ai][k];
                coef[k].0 += x * c;
                for i in 0..3 {
                    coef[k].1[i] += x * g[i];
                }
            }
        }
        for (e, &place) in dct.places.iter().enumerate() {
            if place == u32::MAX {
                continue;
            }
            let mut v = C64::ZERO;
            let mut g = [C64::ZERO; 3];
            for k in 0..r {
                let u = dct.basis[k][e];
                v += coef[k].0 * u;
                for i in 0..3 {
                    g[i] += coef[k].1[i] * u;
                }
            }
            let p = place as usize;
            match dct.target {
                TableTarget::Jump => {
                    let we = weights[p];
                    w_most = w_most.max(we);
                    members_abs[p] += v.abs();
                    node.jump[p] += v.scale(we);
                    for i in 0..3 {
                        node.jump_grad[p][i] += g[i].scale(we);
                    }
                }
                _ => {
                    node.elements[p] += v;
                    for i in 0..3 {
                        node.elements[(1 + i) * sn2 + p] += g[i];
                    }
                }
            }
        }
        work += Work(COMPLEX * (4 * r * (dct.atoms.len() + dct.places.len())) as f64);
    }
    for (s, &f) in plan.frame_diagonal.iter().enumerate() {
        node.elements[s * n + s] += C64::real(f);
    }
    // N8's sizes: the largest generator value and jump element before the decay.
    let most_h = node.elements[..sn2].iter().map(|z| z.norm_sqr()).fold(0.0, f64::max).sqrt();
    let most_l = node.jump.iter().map(|z| z.norm_sqr()).fold(0.0, f64::max).sqrt();
    stage(20, &mut clock, work, &mut last);
    // The decay once: Σ L†L here, or where the run splits after the dressing (spec §6.2, `13_node.md` §8 D12).
    work += match split {
        Some(sp) if sp.split => {
            let layout = node.layout.clone();
            crate::split::split_into_flat(sp, &layout, node)
        }
        _ => node.finish_decay(),
    };
    stage(5, &mut clock, work, &mut last);
    // ---- N8: the deviation (spec §5.2, §5.10, §7.2 N8): the span's dropped share; the tweezer's truncation, its
    // direct part s·Δ_T/most_H and √s·W·Δ_Λ/most_L (the larger) and through the folded blocks ε_tw = x_tw/(1 − x_tw),
    // x_tw = r·s·Δ_T; the members' W spread x_W. The most are the node's largest generator value and jump element
    // (before the decay).
    let (_, tail) = super::truncation_of(&atoms.power_sizes, &atoms.power_coefficients, atoms.radius, atoms.recoil, atoms.terms, point.tweezer_delta);
    let direct_h = if most_h > 0.0 { point.s * tail[0] / most_h } else { 0.0 };
    let direct_l = if most_l > 0.0 { point.s.sqrt() * w_most * tail[1] / most_l } else { 0.0 };
    let x_tw = r_fold * point.s * tail[0];
    let folded = if x_tw < 1.0 { x_tw / (1.0 - x_tw) } else { f64::INFINITY };
    // x_W (spec §5.10): per jump element ε_W·W_e·Σ_m|A_m|/most_L, ε_W = (3/2)X√(1 + X), X its members' spread at κ
    // (`FoldPlan::member_spread`); an element with X ≥ 1 is not bounded so (the exact W per member is not made here):
    // +∞.
    let mut x_w = 0.0_f64;
    if most_l > 0.0 {
        let cache = buf.cache.as_ref().expect("the cache");
        let moments: Vec<(f64, f64)> = cache.member_sets.iter().map(|&e| plan.member_moments(e, &kappa)).collect();
        for (e, &a) in members_abs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            let we = weights[e];
            if we == 0.0 {
                continue;
            }
            // `FoldPlan::member_spread`, its moments once per members' set.
            let (mean, deviation) = moments[cache.member_set[e]];
            let omega = plan.jump_elements[e].rest_frequency - mean;
            let spread = if omega > 0.0 { deviation / omega } else { f64::INFINITY };
            let eps = if spread < 1.0 { 1.5 * spread * (1.0 + spread).sqrt() } else { f64::INFINITY };
            if eps > 0.0 {
                x_w = x_w.max(eps * we * a / most_l);
            }
        }
        work += Work(8.0 * members_abs.len() as f64);
    }
    // The table road's shifted (spec §7.2 N8): its booked shifts over the class's largest value and gradient.
    let mut shifted = 0.0_f64;
    if spectra.is_some() {
        // The classes' largest moduli as the table node takes them (13 §3.2: one class per kind of node element, its
        // gradients each a class of their own).
        let most_hg = node.elements[sn2..4 * sn2].iter().map(|z| z.norm_sqr()).fold(0.0, f64::max).sqrt();
        let most_lg = node.jump_grad.iter().flat_map(|g| g.iter()).map(|z| z.norm_sqr()).fold(0.0, f64::max).sqrt();
        let over = |x: f64, m: f64| if x == 0.0 { 0.0 } else if m > 0.0 { x / m } else { f64::INFINITY };
        let mut worst = (0usize, 0.0_f64, 0.0_f64);
        let mut note = |class: usize, x: f64, m: f64, shifted: &mut f64| {
            let r = over(x, m);
            if r > *shifted {
                *shifted = r;
                worst = (class, x, m);
            }
        };
        for &(e, g) in &shifted_h {
            note(0, e, most_h, &mut shifted);
            note(1, g, most_hg, &mut shifted);
        }
        for (p, &(e, g)) in shifted_j.iter().enumerate() {
            note(2, e * weights[p], most_l, &mut shifted);
            note(3, g * weights[p], most_lg, &mut shifted);
        }
        #[cfg(test)]
        SHIFTED.with(|c| c.set(worst));
        let _ = worst;
        work += Work(2.0 * (shifted_h.len() + shifted_j.len()) as f64);
    }
    let x = plan.dropped + direct_h.max(direct_l) + folded + x_w + shifted;
    work += Work((2 * (sn2 + node.jump.len())) as f64);
    node.deviation = [x, x];
    stage(16, &mut clock, work, &mut last);
    node.work = work;
    Ok(work)
}

/// out = M·x (d × d row-major).
fn mat_vec(m: &[C64], x: &[C64], out: &mut [C64], d: usize) {
    for i in 0..d {
        let mut acc = C64::ZERO;
        for j in 0..d {
            acc += m[i * d + j] * x[j];
        }
        out[i] = acc;
    }
}

/// √(‖M‖₁‖M‖∞) of a d × d row-major matrix, an upper bound on ‖M‖₂. Work: 2d² (the caller counts).
fn norm_bound(m: &[C64], d: usize) -> f64 {
    let one = (0..d).map(|j| (0..d).map(|i| m[i * d + j].abs()).sum::<f64>()).fold(0.0, f64::max);
    let inf = (0..d).map(|i| m[i * d..(i + 1) * d].iter().map(|z| z.abs()).sum::<f64>()).fold(0.0, f64::max);
    (one * inf).sqrt()
}

/// The matrix shaped rows × cols on its kept buffer, every element zero.
fn zeroed(m: &mut Mat, rows: usize, cols: usize) {
    m.rows = rows;
    m.cols = cols;
    m.data.clear();
    m.data.resize(rows * cols, C64::ZERO);
}

/// A leg sum summed at the point (impl-n `Out::legs`, fold.rs l.1841–1876): X = Σ_k′ φ_k′ L_k′ (rows × d), ∂X where
/// it moves (3·rows × d, the axes stacked), |X| for a jump leg (x_W); `unit` the unit leg (the lift's identity).
#[derive(Default)]
struct LegX {
    unit: bool,
    x: Mat,
    moving: bool,
    dx: Mat,
    rows: usize,
    moduli: Vec<f64>,
}

/// One leg sum's X (`LegX`) into `out`'s kept buffers. Work: counted.
fn leg_sum(plan: &FoldPlan, phi: &[Vec<(C64, [C64; 3])>], leg: Option<u32>, d: usize, out: &mut LegX) -> Work {
    let Some(w) = leg else {
        out.unit = true;
        out.moving = false;
        out.rows = d;
        out.moduli.clear();
        return Work::default();
    };
    let wsum = &plan.legs[w as usize];
    let rows = wsum.rows.len();
    let f = &phi[wsum.family as usize];
    out.unit = false;
    out.rows = rows;
    out.moving = (0..wsum.basis.len()).any(|kp| f[kp].1.iter().any(|x| *x != C64::ZERO));
    zeroed(&mut out.x, rows, d);
    if out.moving {
        zeroed(&mut out.dx, 3 * rows, d);
    }
    let mut work = 0usize;
    for (kp, basis) in wsum.basis.iter().enumerate() {
        let (c, g) = f[kp];
        let moves = g.iter().any(|x| *x != C64::ZERO);
        for (e, &u) in basis.iter().enumerate() {
            if u == C64::ZERO {
                continue;
            }
            out.x.data[e] += c * u;
            if moves {
                for a in 0..3 {
                    out.dx.data[a * rows * d + e] += g[a] * u;
                }
            }
        }
        work += 4 * basis.len();
    }
    out.moduli.clear();
    if wsum.channel.is_some() {
        out.moduli.extend(out.x.data.iter().map(|z| z.re.hypot(z.im)));
    }
    Work(COMPLEX * work as f64)
}

/// A leg sum's products with one amplitude sum's M = V·[Y | ∂Y] (spec §7.2): X·M (rows × 4·cols), where the leg moves
/// ∂X·M₀ (3·rows × cols, the axes stacked); the unit leg's are M itself (not made).
#[derive(Default)]
struct LegProducts {
    all: Mat,
    moving: bool,
    dmoving: Mat,
}

/// The products of `leg` with the amplitude sum's M and M₀ (impl-n l.1878–1892, the pair's made alone), by core's
/// product into `out`'s kept buffers. Work: counted.
fn leg_products(leg: &LegX, m: &Mat, m0: &Mat, out: &mut LegProducts) -> Work {
    let mut work = Work::default();
    if !leg.unit {
        work += Mat::mul_into(&leg.x, m, &mut out.all);
    }
    out.moving = leg.moving;
    if leg.moving {
        work += Mat::mul_into(&leg.dx, m0, &mut out.dmoving);
    }
    work
}
