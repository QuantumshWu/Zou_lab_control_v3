//! The point fold N1–N8 (spec `12_structure_fold.md` §7): the model's node at one point from the plan's families, one
//! exact spectrum per folded block, ŵ and Λ shared by every segment, the values, slopes and inner terms per
//! (sum, basis vector, column, member), the one kernel `sum_terms` (`13_node.md` §8) and the one write.

use super::atoms::Factor;
use super::dense::{from_fn, Spectrum};
use super::fold_plan::*;
use crate::node::flat::{Making, Node};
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
        let point = Point { r, kappa, t, s, grad_s, factors, coefficients: vec![1.0; atoms.coefficients.max(1)], members, tweezer_delta: 0.0, tweezer_terms: 0 };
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
    pub(crate) static STAGES: std::cell::RefCell<[(f64, f64); 6]> = const { std::cell::RefCell::new([(0.0, 0.0); 6]) };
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
pub fn point_into(plan: &FoldPlan, scene: &Scene, r: Vec3, kappa: Vec3, t: f64, making: Making, buf: &mut FoldScratch, node: &mut Node) -> Result<Work, String> {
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
        rw * rz * m
    };
    let wanted = |s: &SegmentShape| s.target != TableTarget::Lift || making.lift;
    for (si, s) in plan.segments.iter().enumerate() {
        let len = if wanted(s) { terms_of(s) * 2 * s.padded as usize } else { 0 };
        for v in [&mut buf.f[si], &mut buf.fs[si]] {
            v.clear();
            v.resize(len, 0.0);
        }
        for v in buf.fi[si].iter_mut() {
            v.clear();
            v.resize(len, 0.0);
        }
    }
    // ---- N3–N5 per block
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
        let (sp, w) = Spectrum::of_no_kappa(&g).map_err(|e| format!("a folded block's spectrum did not converge ({e:?})"))?;
        work += w;
        let (lam, v, wl) = (&sp.eig.values, &sp.eig.right, &sp.eig.left);
        // Ŝ = W S V, Ĝ_i = W ∂ΔG_i V.
        let sandwich = |m: &dyn Fn(usize, usize) -> C64| -> Vec<C64> {
            let mut tmp = vec![C64::ZERO; d * d];
            for i in 0..d {
                for k in 0..d {
                    let x = wl[(i, k)];
                    if x == C64::ZERO {
                        continue;
                    }
                    for j in 0..d {
                        tmp[i * d + j] += x * m(k, j);
                    }
                }
            }
            let mut out = vec![C64::ZERO; d * d];
            for i in 0..d {
                for k in 0..d {
                    let x = tmp[i * d + k];
                    if x == C64::ZERO {
                        continue;
                    }
                    for j in 0..d {
                        out[i * d + j] += x * v[(k, j)];
                    }
                }
            }
            out
        };
        let s_hat = sandwich(&|i, j| blk.s[i * d + j]);
        let g_hat: Vec<(usize, Vec<C64>)> = axes.iter().map(|&a| (a, sandwich(&|i, j| dg[i * d + j].1[a]))).collect();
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
        let mut yi: [Vec<C64>; 3] = [vec![C64::ZERO; d], vec![C64::ZERO; d], vec![C64::ZERO; d]];
        let mut tmp = vec![C64::ZERO; d];
        for &zi in &zs {
            let z = &plan.amplitudes[zi];
            let zf = &plan.families[z.family as usize];
            let (rz, mm) = (zf.rank as usize, zf.members.max(1) as usize);
            let cols = z.columns.len();
            // Per member its rest offset from f₀ (−shift of one of its atoms).
            let offsets: Vec<f64> = (0..mm).map(|m| zf.member.iter().position(|&x| x as usize == m).map_or(0.0, |a| -zf.shifts[a])).collect();
            let tables = &cache.tables[zi][making.lift as usize];
            for (ai, &col) in z.columns.iter().enumerate() {
                let (mut de, mut dde) = (C64::ZERO, [C64::ZERO; 3]);
                for &(ai, y) in &cache.diagonal[col as usize] {
                    let (x, gx) = change[ai];
                    de += x * y;
                    for a in 0..3 {
                        dde[a] += gx[a] * y;
                    }
                }
                let [c0, c1] = z.energies[ai];
                let za = c0 + c1 * point.s + de.re;
                for k in 0..rz {
                    // ŵ = W·U_k[:, a].
                    for i in 0..d {
                        let mut acc = C64::ZERO;
                        for j in 0..d {
                            let u = z.basis[k][j * cols + ai];
                            if u != C64::ZERO {
                                acc += wl[(i, j)] * u;
                            }
                        }
                        what[i] = acc;
                    }
                    work += Work(COMPLEX * (d * d) as f64);
                    for m in 0..mm {
                        let fm = offsets[m] + point.members[z.family as usize].get(m).copied().unwrap_or(0.0);
                        for i in 0..d {
                            let den = C64::real(za + fm) - lam[i];
                            y[i] = if what[i] == C64::ZERO { C64::ZERO } else { what[i] / den };
                        }
                        // y_s = D ∘ ((Ŝ − e_a)·y); y_i = D ∘ ((Ĝ_i − ∂_iΔE_a)·y).
                        mat_vec(&s_hat, &y, &mut tmp, d);
                        for i in 0..d {
                            let den = C64::real(za + fm) - lam[i];
                            ys[i] = (tmp[i] - y[i].scale(c1)) / den;
                        }
                        for (gi, (a, gh)) in g_hat.iter().enumerate() {
                            mat_vec(gh, &y, &mut tmp, d);
                            for i in 0..d {
                                let den = C64::real(za + fm) - lam[i];
                                yi[gi][i] = (tmp[i] - y[i].scale(dde[*a].re)) / den;
                            }
                        }
                        work += Work((DIVISION + COMPLEX) * d as f64 * (2 + g_hat.len()) as f64 + COMPLEX * (d * d * (1 + g_hat.len())) as f64);
                        // F per table, row and leg basis vector.
                        for &ti in tables {
                            let t = &plan.tables[ti];
                            let seg = &plan.segments[t.segment as usize];
                            let padded = seg.padded as usize;
                            let si = t.segment as usize;
                            let (rows, unit): (usize, Option<&Vec<Vec<C64>>>) = match t.leg {
                                Some(w) => (plan.legs[w as usize].rows.len(), lambda.iter().find(|x| x.0 == w as usize).map(|x| &x.1)),
                                None => (d, None),
                            };
                            let rw = unit.map_or(1, |l| l.len());
                            for kp in 0..rw {
                                let term = (kp * rz + k) * mm + m;
                                let base = term * 2 * padded;
                                for b in 0..rows {
                                    let row: &[C64] = match unit {
                                        Some(l) => &l[kp][b * d..(b + 1) * d],
                                        None => &vrows[b * d..(b + 1) * d],
                                    };
                                    let e = t.offset as usize + b * cols + ai;
                                    let (mut fv, mut fsv) = (C64::ZERO, C64::ZERO);
                                    let mut fiv = [C64::ZERO; 3];
                                    for j in 0..d {
                                        fv += row[j] * y[j];
                                        fsv += row[j] * ys[j];
                                        for (gi, (a, _)) in g_hat.iter().enumerate() {
                                            fiv[*a] += row[j] * yi[gi][j];
                                        }
                                    }
                                    buf.f[si][base + e] = fv.re;
                                    buf.f[si][base + padded + e] = fv.im;
                                    buf.fs[si][base + e] = fsv.re;
                                    buf.fs[si][base + padded + e] = fsv.im;
                                    for a in 0..3 {
                                        buf.fi[si][a][base + e] = fiv[a].re;
                                        buf.fi[si][a][base + padded + e] = fiv[a].im;
                                    }
                                }
                                work += Work(COMPLEX * (rows * d * (2 + g_hat.len())) as f64);
                            }
                        }
                    }
                }
            }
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
            for k in 0..rz {
                for m in 0..mm {
                    let (q, gq) = buf.psi[zf][k * mm + m];
                    buf.terms.push(Term { index: (kp * rz + k) * mm + m, c: p * q, grad: std::array::from_fn(|i| gp[i] * q + p * gq[i]) });
                }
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
                    let we = plan.photon_weight_at(p, &point);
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
                    let we = plan.photon_weight_at(p, &point);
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
    work += node.finish_decay();
    stage(5, &mut clock, work, &mut last);
    // ---- N8: the deviation (the span's dropped share; the tweezer's truncation and x_W join with B3 and §5.10's ε_W)
    node.deviation = [plan.dropped, plan.dropped];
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
