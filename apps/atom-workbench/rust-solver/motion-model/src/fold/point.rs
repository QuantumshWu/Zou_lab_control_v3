//! The point fold N1–N8 (spec `12_structure_fold.md` §7): the model's node at one point from the plan's families, one
//! exact spectrum per folded block, ŵ and Λ shared by every segment, the values, slopes and inner terms per
//! (sum, basis vector, column, member), the one kernel `sum_terms` (`13_node.md` §8) and the one write.

use super::atoms::Factor;
use super::dense::{from_fn, Spectrum};
use super::fold_plan::*;
use crate::node::flat::{Making, Node};
use crate::split::Split;
use crate::tables::kernel::{sum_terms, KernelSource, Slopes, Term, ROWS};
use motion_atom::Scene;
use motion_core::{Vec3, Work, C64, COMPLEX, DIVISION};

/// The point fold's scratch (§7.4): sized on first use, reused for every node of the model on the thread.
#[derive(Default)]
pub struct FoldScratch {
    /// φ per leg family: rank × (value, ∇).
    phi: Vec<Vec<(C64, [C64; 3])>>,
    /// ψ per amplitude family: [k·M + m] × (value, ∇).
    psi: Vec<Vec<(C64, [C64; 3])>>,
    /// Per segment F, F′ and F^{(i)}: [term][re | im][padded].
    f: Vec<Vec<f64>>,
    fs: Vec<Vec<f64>>,
    fi: Vec<[Vec<f64>; 3]>,
    /// The kernel's sums, [10][padded] per segment.
    sums: Vec<Vec<f64>>,
    terms: Vec<Term>,
    /// The plan's fixed lookups, made on first use (the plan is the model's, fixed for the scratch's life).
    cache: Option<Cache>,
}

/// What the point fold looks up per node, laid once per model.
struct Cache {
    /// Per block its outside atoms' entries within the block: (atom, [(i, j, x)]) (local indices).
    outside: Vec<Vec<(usize, Vec<(usize, usize, C64)>)>>,
    /// Per state of P its outside atoms' diagonal entries: (atom, x).
    diagonal: Vec<Vec<(usize, C64)>>,
    /// Per amplitude sum its tables: [without the lift, with it].
    tables: Vec<[Vec<usize>; 2]>,
}

impl Cache {
    fn of(plan: &FoldPlan) -> Cache {
        let atoms = &plan.atoms.atoms;
        let outside_atoms: Vec<usize> = (0..atoms.len()).filter(|&a| matches!(atoms[a].kind, AtomKind::Outside { .. })).collect();
        let outside = plan
            .blocks
            .iter()
            .map(|blk| {
                let mut at = vec![usize::MAX; 64];
                for (i, &s) in blk.states.iter().enumerate() {
                    at[s] = i;
                }
                outside_atoms
                    .iter()
                    .map(|&a| (a, atoms[a].matrix.iter().filter(|e| at[e.0 as usize] != usize::MAX && at[e.1 as usize] != usize::MAX).map(|e| (at[e.0 as usize], at[e.1 as usize], e.2)).collect::<Vec<_>>()))
                    .filter(|(_, v)| !v.is_empty())
                    .collect()
            })
            .collect();
        let diagonal = plan.k.iter().map(|&s| outside_atoms.iter().filter_map(|&a| atoms[a].matrix.iter().find(|e| e.0 as usize == s && e.1 as usize == s).map(|e| (a, e.2))).collect()).collect();
        let tables = (0..plan.amplitudes.len())
            .map(|z| {
                let all: Vec<usize> = (0..plan.tables.len()).filter(|&t| plan.tables[t].amplitude as usize == z).collect();
                [all.iter().copied().filter(|&t| plan.tables[t].target != TableTarget::Lift).collect(), all]
            })
            .collect();
        Cache { outside, diagonal, tables }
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
    pub(crate) static STAGES: std::cell::RefCell<[(f64, f64); 20]> = const { std::cell::RefCell::new([(0.0, 0.0); 20]) };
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
pub fn point_into(plan: &FoldPlan, scene: &Scene, r: Vec3, kappa: Vec3, t: f64, making: Making, split: Option<&Split>, buf: &mut FoldScratch, node: &mut Node) -> Result<Work, String> {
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
    let outside: Vec<(usize, C64, [C64; 3])> = atoms
        .atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| matches!(a.kind, AtomKind::Outside { .. }))
        .map(|(i, a)| {
            let (x, g) = point.factors[a.factor as usize];
            (i, x - atoms.rest[a.factor as usize], g)
        })
        .collect();
    if buf.cache.is_none() {
        buf.cache = Some(Cache::of(plan));
    }
    let cache = buf.cache.take().expect("the cache");
    // Per outside atom its factor's change from rest and its gradient.
    let mut change = vec![(C64::ZERO, [C64::ZERO; 3]); atoms.atoms.len()];
    for &(ai, x, g) in &outside {
        change[ai] = (x, g);
    }
    let axes: Vec<usize> = (0..3).filter(|&i| outside.iter().any(|o| o.2[i] != C64::ZERO)).collect();
    // ---- segments' buffers
    let nseg = plan.segments.len();
    buf.f.resize_with(nseg, Vec::new);
    buf.fs.resize_with(nseg, Vec::new);
    buf.fi.resize_with(nseg, Default::default);
    buf.sums.resize_with(nseg, Vec::new);
    let terms_of = |s: &SegmentShape| -> usize {
        let rz = plan.families[s.amplitude_family as usize].rank as usize;
        let m = plan.families[s.amplitude_family as usize].members.max(1) as usize;
        let rw = s.leg_family.map_or(1, |w| plan.families[w as usize].rank as usize);
        let _ = m;
        let _ = (m, rz);
        rw
    };
    let wanted = |s: &SegmentShape| s.target != TableTarget::Lift || making.lift;
    for (si, s) in plan.segments.iter().enumerate() {
        // Laid zero once per length: every node writes each of its tables' elements for every k′ (the tables tile the
        // segment), and the padding past them stays zero.
        let len = if wanted(s) { terms_of(s) * 2 * s.padded as usize } else { 0 };
        for v in [&mut buf.f[si], &mut buf.fs[si]].into_iter().chain(buf.fi[si].iter_mut()) {
            if v.len() != len {
                v.clear();
                v.resize(len, 0.0);
            }
        }
    }
    // ---- N3–N5 per block
    // r = max over the blocks of ‖V‖·‖W‖·max|D| (‖·‖ as √(‖·‖₁‖·‖∞)): the fold's resolvent size for x_tw (spec §5.2).
    let mut r_fold = 0.0_f64;
    // Per jump element Σ_m |A_m|, the members' moduli summed (spec §5.10's x_W): bounded per table by
    // Σ_k′ |φ_k′|·(|Λ_k′|·Σ_m |y_m|)[b, a] (the triangle inequality on F = Λ_k′·y), per direct by its modulus.
    let mut members_abs = vec![0.0_f64; plan.jump_elements.len()];
    for (xi, blk) in plan.blocks.iter().enumerate() {
        let zs: Vec<usize> = (0..plan.amplitudes.len()).filter(|&z| plan.amplitudes[z].block as usize == xi).collect();
        if zs.is_empty() {
            continue;
        }
        let d = blk.states.len();
        let mut dg = vec![(C64::ZERO, [C64::ZERO; 3]); d * d];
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
        let (lam, v, wl) = (&sp.eig.values, &sp.eig.right, &sp.eig.left);
        let nvw = norm_bound(&v.data, d) * norm_bound(&wl.data, d);
        work += Work(4.0 * (d * d) as f64);
        // Ŝ = W S V, Ĝ_i = W ∂ΔG_i V.
        let w_soa = (wl.data.iter().map(|z| z.re).collect::<Vec<f64>>(), wl.data.iter().map(|z| z.im).collect::<Vec<f64>>());
        let v_soa0 = (v.data.iter().map(|z| z.re).collect::<Vec<f64>>(), v.data.iter().map(|z| z.im).collect::<Vec<f64>>());
        let sandwich = |m: &dyn Fn(usize, usize) -> C64| -> Vec<C64> {
            let mr: Vec<f64> = (0..d * d).map(|x| m(x / d, x % d).re).collect();
            let mi: Vec<f64> = (0..d * d).map(|x| m(x / d, x % d).im).collect();
            let mut tmp = (vec![0.0; d * d], vec![0.0; d * d]);
            cgemm(&w_soa, (&mr, &mi), &mut tmp, d, d, d);
            let mut out = (vec![0.0; d * d], vec![0.0; d * d]);
            cgemm(&tmp, (&v_soa0.0, &v_soa0.1), &mut out, d, d, d);
            out.0.iter().zip(&out.1).map(|(&r, &i)| C64::new(r, i)).collect()
        };
        let s_hat = sandwich(&|i, j| blk.s[i * d + j]);
        // Only where ΔG reaches this block (its outside atoms' entries).
        let block_axes: &[usize] = if cache.outside[xi].is_empty() { &[] } else { &axes };
        let g_hat: Vec<(usize, Vec<C64>)> = block_axes.iter().map(|&a| (a, sandwich(&|i, j| dg[i * d + j].1[a]))).collect();
        work += Work(COMPLEX * (2 * d * d * d * (1 + g_hat.len())) as f64);
        stage(1, &mut clock, work, &mut last);
        // Λ_k′ = L_k′·V per leg sum on this block (the unit leg: V).
        let mut lambda: Vec<(usize, Vec<Vec<C64>>)> = Vec::new();
        for (wi, wsum) in plan.legs.iter().enumerate().filter(|(_, w)| w.block as usize == xi) {
            let rows = wsum.rows.len();
            let l: Vec<Vec<C64>> = wsum
                .basis
                .iter()
                .map(|u| {
                    let mut o = vec![C64::ZERO; rows * d];
                    for b in 0..rows {
                        for k in 0..d {
                            let x = u[b * d + k];
                            if x == C64::ZERO {
                                continue;
                            }
                            for j in 0..d {
                                o[b * d + j] += x * v[(k, j)];
                            }
                        }
                    }
                    o
                })
                .collect();
            work += Work(COMPLEX * (wsum.basis.len() * rows * d * d) as f64);
            lambda.push((wi, l));
        }
        stage(2, &mut clock, work, &mut last);
        let vrows: Vec<C64> = v.data.clone();
        let mut what = vec![C64::ZERO; d];
        let mut y = vec![C64::ZERO; d];
        let mut ys = vec![C64::ZERO; d];
        let mut yy = vec![C64::ZERO; d];
        let mut yys = vec![C64::ZERO; d];
        let mut yyi: [Vec<C64>; 3] = [vec![C64::ZERO; d], vec![C64::ZERO; d], vec![C64::ZERO; d]];
        let mut tmp = vec![C64::ZERO; d];
        // Λ per leg sum as split real and imaginary rows (rows × d each basis vector); the unit leg is V.
        let split = |m: &[C64]| -> (Vec<f64>, Vec<f64>) { (m.iter().map(|z| z.re).collect(), m.iter().map(|z| z.im).collect()) };
        let lambda_soa: Vec<(usize, Vec<(Vec<f64>, Vec<f64>)>)> = lambda.iter().map(|(w, l)| (*w, l.iter().map(|x| split(x)).collect())).collect();
        // |Λ_k′| elementwise per jump leg sum, once per block (x_W's member sums).
        let lambda_abs: Vec<(usize, Vec<Vec<f64>>)> = lambda_soa
            .iter()
            .filter(|(w, _)| plan.legs[*w].channel.is_some())
            .map(|(w, l)| (*w, l.iter().map(|(re, im)| re.iter().zip(im).map(|(a, b)| a.hypot(*b)).collect()).collect()))
            .collect();
        let v_soa = split(&vrows);
        let s_soa = split(&s_hat);
        let g_soa: Vec<(usize, (Vec<f64>, Vec<f64>))> = g_hat.iter().map(|(a, g)| (*a, split(g))).collect();
        for &zi in &zs {
            let z = &plan.amplitudes[zi];
            let zf = &plan.families[z.family as usize];
            let (rz, mm) = (zf.rank as usize, zf.members.max(1) as usize);
            let cols = z.columns.len();
            let offsets: Vec<f64> = (0..mm).map(|m| zf.member.iter().position(|&x| x as usize == m).map_or(0.0, |a| -zf.shifts[a])).collect();
            let tables = &cache.tables[zi][making.lift as usize];
            let psi: Vec<(C64, [C64; 3])> = buf.psi[z.family as usize].clone();
            // The prototype's columns (impl-n fold.rs l.1143–1225): one per (column a, member m), the member's amplitude
            // x = Σ_k ψ_{k,m}·U_k[:, a] and its three gradients side by side; Ŵ = W·[x, ∂x] one product.
            let nm = cols * mm; // the (a, m) columns
            let mut za = vec![0.0; cols];
            let mut ea = vec![0.0; cols];
            let mut dea = vec![[0.0; 3]; cols];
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
                za[ai] = c0 + c1 * point.s + de.re;
                ea[ai] = c1;
                dea[ai] = dde.map(|x| x.re);
            }
            stage(18, &mut clock, work, &mut last);
            let mut inv = vec![C64::ZERO; d * nm];
            let mut fr: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            let mut xr = vec![0.0; d * 4 * nm];
            let mut xi_ = vec![0.0; d * 4 * nm];
            // Each entry (i, (a, m)) sums its k in order (the loops over k outermost keep it): U_k's zeros skipped once.
            for k in 0..rz {
                let basis = &z.basis[k];
                for i in 0..d {
                    let row = i * 4 * nm;
                    for ai in 0..cols {
                        let u = basis[i * cols + ai];
                        if u == C64::ZERO {
                            continue;
                        }
                        for m in 0..mm {
                            let (q, gq) = psi[k * mm + m];
                            let c = ai * mm + m;
                            let v0 = q * u;
                            xr[row + c] += v0.re;
                            xi_[row + c] += v0.im;
                            for a in 0..3 {
                                let v1 = gq[a] * u;
                                xr[row + (1 + a) * nm + c] += v1.re;
                                xi_[row + (1 + a) * nm + c] += v1.im;
                            }
                        }
                    }
                }
            }
            stage(12, &mut clock, work, &mut last);
            let mut what = (vec![0.0; d * 4 * nm], vec![0.0; d * 4 * nm]);
            cgemm(&w_soa, (&xr, &xi_), &mut what, d, d, 4 * nm);
            stage(13, &mut clock, work, &mut last);
            // D per (a, m) and y = D ∘ ŵ.
            let (mut yr, mut yim) = (vec![0.0; d * nm], vec![0.0; d * nm]);
            for ai in 0..cols {
                for m in 0..mm {
                    let fm = offsets[m] + point.members[z.family as usize].get(m).copied().unwrap_or(0.0);
                    for i in 0..d {
                        let c = ai * mm + m;
                        let dn = C64::ONE / (C64::real(za[ai] + fm) - lam[i]);
                        r_fold = r_fold.max(nvw * dn.norm_sqr().sqrt());
                        inv[i * cols * mm + c] = dn;
                        let y = C64::new(what.0[i * 4 * nm + c], what.1[i * 4 * nm + c]) * dn;
                        yr[i * nm + c] = y.re;
                        yim[i * nm + c] = y.im;
                    }
                }
            }
            work += Work(COMPLEX * (rz * d * nm * 4 + 4 * nm * d * d + d * nm) as f64 + DIVISION * (d * nm) as f64);
            stage(8, &mut clock, work, &mut last);
            let mut ps = (vec![0.0; d * nm], vec![0.0; d * nm]);
            cgemm(&s_soa, (&yr, &yim), &mut ps, d, d, nm);
            let mut pg: Vec<(usize, (Vec<f64>, Vec<f64>))> = Vec::with_capacity(g_soa.len());
            for (a, g) in &g_soa {
                let mut out = (vec![0.0; d * nm], vec![0.0; d * nm]);
                cgemm(g, (&yr, &yim), &mut out, d, d, nm);
                pg.push((*a, out));
            }
            work += Work(COMPLEX * ((1 + g_soa.len()) * d * d * nm) as f64);
            stage(9, &mut clock, work, &mut last);
            // YY (5 kinds × d × cols), summed over the members: y; D∘(Ŝy − e y); D∘(W∂_i x) + D∘(Ĝ_i y − ∂_iΔE y).
            // The five kinds side by side on each row (d × 5·cols): one leg product per (table, k′) for all of them.
            let mut yy: (Vec<f64>, Vec<f64>) = (vec![0.0; d * 5 * cols], vec![0.0; d * 5 * cols]);
            for i in 0..d {
                for ai in 0..cols {
                    let mut acc = [C64::ZERO; 5];
                    for m in 0..mm {
                        let c = ai * mm + m;
                        let at = i * nm + c;
                        let y = C64::new(yr[at], yim[at]);
                        let dn = inv[i * cols * mm + c];
                        acc[0] += y;
                        acc[1] += (C64::new(ps.0[at], ps.1[at]) - y.scale(ea[ai])) * dn;
                        for a in 0..3 {
                            let w = i * 4 * nm + (1 + a) * nm + c;
                            acc[2 + a] += C64::new(what.0[w], what.1[w]) * dn;
                        }
                        for (a, g) in &pg {
                            acc[2 + a] += (C64::new(g.0[at], g.1[at]) - y.scale(dea[ai][*a])) * dn;
                        }
                    }
                    for (kind, x) in acc.iter().enumerate() {
                        yy.0[i * 5 * cols + kind * cols + ai] = x.re;
                        yy.1[i * 5 * cols + kind * cols + ai] = x.im;
                    }
                }
            }
            work += Work(COMPLEX * (d * nm * (6 + 2 * pg.len())) as f64);
            stage(10, &mut clock, work, &mut last);
            // Σ_m |y_m| per (state, column), for the jump tables' member sums.
            let has_jump = tables.iter().any(|&ti| plan.tables[ti].target == TableTarget::Jump);
            let mut yabs = vec![0.0_f64; if has_jump { d * cols } else { 0 }];
            if has_jump {
                for i in 0..d {
                    for ai in 0..cols {
                        yabs[i * cols + ai] = (0..mm).map(|m| { let at = i * nm + ai * mm + m; yr[at].hypot(yim[at]) }).sum();
                    }
                }
                work += Work(4.0 * (d * nm) as f64);
            }
            stage(14, &mut clock, work, &mut last);
            // F = Λ_k′·YY per table, every column and the five kinds at once; the term is k′ alone (ψ is in F).
            for &ti in tables {
                let t = &plan.tables[ti];
                let seg = &plan.segments[t.segment as usize];
                let padded = seg.padded as usize;
                let si = t.segment as usize;
                let legs: Vec<&(Vec<f64>, Vec<f64>)> = match t.leg {
                    Some(w) => lambda_soa.iter().find(|x| x.0 == w as usize).map(|x| x.1.iter().collect()).unwrap_or_default(),
                    None => vec![&v_soa],
                };
                let rows = t.rows as usize;
                for (kp, l) in legs.iter().enumerate() {
                    fr.resize_with(1, || (Vec::new(), Vec::new()));
                    let out = &mut fr[0];
                    out.0.clear();
                    out.0.resize(rows * 5 * cols, 0.0);
                    out.1.clear();
                    out.1.resize(rows * 5 * cols, 0.0);
                    cgemm(l, (&yy.0, &yy.1), out, rows, d, 5 * cols);
                    work += Work(COMPLEX * (5 * rows * d * cols) as f64);
                    stage(11, &mut clock, work, &mut last);
                    if t.target == TableTarget::Jump {
                        let phi = t.leg.map_or(1.0, |w| buf.phi[plan.legs[w as usize].family as usize][kp].0.abs());
                        let la = &lambda_abs.iter().find(|x| Some(x.0 as u32) == t.leg).expect("a jump leg's moduli").1[kp];
                        for b in 0..rows {
                            for ai in 0..cols {
                                let x: f64 = (0..d).map(|x| la[b * d + x] * yabs[x * cols + ai]).sum();
                                let p = t.place[b * cols + ai];
                                if p != u32::MAX {
                                    members_abs[p as usize] += phi * x;
                                }
                            }
                        }
                        work += Work(4.0 * (rows * d * cols) as f64);
                    }
                    stage(15, &mut clock, work, &mut last);
                    let base = kp * 2 * padded;
                    for b in 0..rows {
                        for ai in 0..cols {
                            let e = t.offset as usize + b * cols + ai;
                            let at = b * 5 * cols + ai;
                            let o = &fr[0];
                            buf.f[si][base + e] = o.0[at];
                            buf.f[si][base + padded + e] = o.1[at];
                            buf.fs[si][base + e] = o.0[at + cols];
                            buf.fs[si][base + padded + e] = o.1[at + cols];
                            for a in 0..3 {
                                buf.fi[si][a][base + e] = o.0[at + (2 + a) * cols];
                                buf.fi[si][a][base + padded + e] = o.1[at + (2 + a) * cols];
                            }
                        }
                    }
                }
            }
            stage(17, &mut clock, work, &mut last);
        }
    }
    stage(3, &mut clock, work, &mut last);
    buf.cache = Some(cache);
    // ---- N6: the kernel per segment
    let one = [1.0];
    for (si, s) in plan.segments.iter().enumerate() {
        if !wanted(s) {
            continue;
        }
        let zf = s.amplitude_family as usize;
        let rz = plan.families[zf].rank as usize;
        let mm = plan.families[zf].members.max(1) as usize;
        let rw = s.leg_family.map_or(1, |w| plan.families[w as usize].rank as usize);
        buf.terms.clear();
        for kp in 0..rw {
            let (p, gp) = match s.leg_family {
                Some(w) => buf.phi[w as usize][kp],
                None => (C64::ONE, [C64::ZERO; 3]),
            };
            {
                let _ = rz;
                buf.terms.push(Term { index: kp, c: p, grad: gp });
            }
        }
        let padded = s.padded as usize;
        buf.sums[si].clear();
        buf.sums[si].resize(ROWS * padded, 0.0);
        let src = KernelSource { table: &buf.f[si], m: 1, padded, t: &one, slopes: Slopes::Given(&buf.fs[si]), inner: Some([&buf.fi[si][0], &buf.fi[si][1], &buf.fi[si][2]]) };
        work += sum_terms(&src, &buf.terms, &mut buf.sums[si]);
    }
    stage(4, &mut clock, work, &mut last);
    // ---- N7: the write
    let half = 0.5;
    let mut w_most = 0.0_f64;
    // W_e per jump element at the point (`photon_weight_at`), once: the write and N8's x_W read it.
    let weights: Vec<f64> = (0..plan.jump_elements.len()).map(|e| plan.photon_weight_at(e, &point)).collect();
    for t in &plan.tables {
        let s = &plan.segments[t.segment as usize];
        if !wanted(s) {
            continue;
        }
        let sums = &buf.sums[t.segment as usize];
        let padded = s.padded as usize;
        for (k, &place) in t.place.iter().enumerate() {
            if place == u32::MAX {
                continue;
            }
            let e = t.offset as usize + k;
            let v = C64::new(sums[e], sums[padded + e]);
            let slope = C64::new(sums[2 * padded + e], sums[3 * padded + e]);
            let g: [C64; 3] = std::array::from_fn(|i| C64::new(sums[(4 + 2 * i) * padded + e], sums[(5 + 2 * i) * padded + e]) + slope.scale(point.grad_s[i]));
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
                    let nq = node.layout.n_q * n;
                    node.lift[p] += v;
                    for i in 0..3 {
                        node.lift[(1 + i) * nq + p] += g[i];
                    }
                }
            }
        }
        work += Work(COMPLEX * 8.0 * t.place.len() as f64);
    }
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
        for (e, &a) in members_abs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }
            let we = weights[e];
            if we == 0.0 {
                continue;
            }
            let spread = plan.member_spread(e, &kappa);
            let eps = if spread < 1.0 { 1.5 * spread * (1.0 + spread).sqrt() } else { f64::INFINITY };
            if eps > 0.0 {
                x_w = x_w.max(eps * we * a / most_l);
            }
        }
        work += Work(8.0 * members_abs.len() as f64);
    }
    let x = plan.dropped + direct_h.max(direct_l) + folded + x_w;
    work += Work((2 * (sn2 + node.jump.len())) as f64);
    node.deviation = [x, x];
    stage(16, &mut clock, work, &mut last);
    node.work = work;
    Ok(work)
}

/// C += A·B on split real and imaginary parts (A m × k, B k × n, C m × n, row-major): the inner loop over C's
/// contiguous row, which the compiler vectorizes. Work: counted by the caller (m·k·n `COMPLEX`).
fn cgemm(a: &(Vec<f64>, Vec<f64>), b: (&[f64], &[f64]), c: &mut (Vec<f64>, Vec<f64>), m: usize, k: usize, n: usize) {
    let (cr, ci) = (&mut c.0, &mut c.1);
    for i in 0..m {
        let (crow_r, crow_i) = (&mut cr[i * n..(i + 1) * n], &mut ci[i * n..(i + 1) * n]);
        for p in 0..k {
            let (ar, ai) = (a.0[i * k + p], a.1[i * k + p]);
            if ar == 0.0 && ai == 0.0 {
                continue;
            }
            let (br, bi) = (&b.0[p * n..(p + 1) * n], &b.1[p * n..(p + 1) * n]);
            for j in 0..n {
                crow_r[j] += ar * br[j] - ai * bi[j];
                crow_i[j] += ar * bi[j] + ai * br[j];
            }
        }
    }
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
