//! B6 and B8: the folded blocks, the sums and slow pairs, the families with their span basis, the tables, the segments,
//! the direct terms, the output positions and the groups (spec `12_structure_fold.md` §5.4–§5.9).
//!
//! Indices: a state is a model state (0..32) unless named "into P"; a sum's columns and rows are into P.

use motion_core::larger;
use motion_core::smaller;
use super::dense::{from_fn, Spectrum};
use super::fold_plan::*;
use super::plan::components;
use super::slots::Slots;
use super::photon_frequency;
use crate::structure::{Beat, Retained};
use crate::tables::Reach;
use motion_atom::{Floquet as Frame, Scene, STATES};
use motion_core::units::UNIT_ROUNDOFF;
use motion_core::{Work, C64, COMPLEX};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Whether an atom is a part of H (an amplitude or an H leg) or a channel (its axis).
fn channel_axis(k: AtomKind) -> Option<u8> {
    match k {
        AtomKind::Emission { axis } | AtomKind::TweezerChannel { axis, .. } => Some(axis),
        _ => None,
    }
}

fn sub2(a: [i64; 2], b: [i64; 2]) -> [i64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn add2(a: [i64; 2], b: [i64; 2]) -> [i64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// A key over the generators as a vector over the frame's coordinates (α zero).
fn frame_vector(key: &[i32], coordinates: usize) -> Vec<i64> {
    let mut v: Vec<i64> = key.iter().map(|&x| i64::from(x)).collect();
    v.resize(coordinates, 0);
    v
}

/// Every atom dense (32 × 32 row-major), for the draft's lookups.
fn dense(atoms: &Atoms) -> Vec<Vec<C64>> {
    atoms
        .atoms
        .iter()
        .map(|a| {
            let mut m = vec![C64::ZERO; STATES * STATES];
            for &(i, j, x) in &a.matrix {
                m[i as usize * STATES + j as usize] = x;
            }
            m
        })
        .collect()
}

/// B6 (§5.4): Q's connected components under G₀'s graph; per fast part of K that some fast H element reaches, its
/// K states split by G₀'s K × K graph.
pub(crate) fn blocks_of(atoms: &Atoms, frame: &Frame, p: &Retained) -> Blocks {
    let [b, s] = &atoms.generator;
    let linked = |i: usize, j: usize| b[(i, j)] != C64::ZERO || s[(i, j)] != C64::ZERO;
    let k = p.states.clone();
    let in_k = |x: usize| k.binary_search(&x).is_ok();
    let q: Vec<usize> = (0..STATES).filter(|&x| !in_k(x)).collect();
    let d = dense(atoms);
    let fast = &frame.state_fast;
    let mut out = Vec::new();
    let affine = |states: &[usize]| -> (Vec<C64>, Vec<C64>) {
        let n = states.len();
        let mut bb = Vec::with_capacity(n * n);
        let mut ss = Vec::with_capacity(n * n);
        for &i in states {
            for &j in states {
                bb.push(b[(i, j)]);
                ss.push(s[(i, j)]);
            }
        }
        (bb, ss)
    };
    for states in components(&q, &linked) {
        let (bb, ss) = affine(&states);
        out.push(FoldBlock { states, part: [0, 0], of_q: true, b: bb, s: ss });
    }
    let mut parts: Vec<[i64; 2]> = k.iter().map(|&x| fast[x]).collect();
    parts.sort_unstable();
    parts.dedup();
    for part in parts {
        let members: Vec<usize> = k.iter().copied().filter(|&x| fast[x] == part).collect();
        // Built only where a fast element comes in: some H atom's element b ← a, b of this part, a in K, fast.
        let reached = atoms.atoms.iter().enumerate().filter(|(_, a)| channel_axis(a.kind).is_none()).any(|(ai, a)| {
            members.iter().any(|&bx| k.iter().any(|&ax| d[ai][bx * STATES + ax] != C64::ZERO && add2(sub2(a.fast, part), fast[ax]) != [0, 0]))
        });
        if !reached {
            continue;
        }
        for states in components(&members, &linked) {
            let (bb, ss) = affine(&states);
            out.push(FoldBlock { states, part, of_q: false, b: bb, s: ss });
        }
    }
    Blocks { blocks: out, k }
}

/// The span of a set of vectors (§5.7): Gram–Schmidt (two passes, Frobenius) in the order of ‖v_a‖·b_a descending,
/// a residual kept as a new direction where ‖r‖·b_a > n·u·top or ‖r‖·g_a > n·u·top_g (g_a the atom's gradient bound,
/// `gradient` = (g, top_g)); its share dropped otherwise, the larger of Σ‖r‖·b_a/top and Σ‖r‖·g_a/top_g: the values
/// and the gradients alike, the one truncation rule of the families' span and the direct terms' (§5.7, §5.9).
/// Returns the orthonormal basis, every vector's coordinates on it and the dropped share. Work: n²·length `COMPLEX`.
pub(crate) fn span(vectors: &[Vec<C64>], bounds: &[f64], top: f64, gradient: (&[f64], f64)) -> (Vec<Vec<C64>>, Vec<Vec<C64>>, f64, Work) {
    let n = vectors.len();
    let len = vectors.first().map_or(0, Vec::len);
    let norm = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| (norm(&vectors[b]) * bounds[b]).total_cmp(&(norm(&vectors[a]) * bounds[a])).then(a.cmp(&b)));
    let tolerance = n as f64 * UNIT_ROUNDOFF * top;
    let (gbounds, top_g) = gradient;
    let tolerance_g = n as f64 * UNIT_ROUNDOFF * top_g;
    let mut dropped_g = 0.0;
    let mut basis: Vec<Vec<C64>> = Vec::new();
    let mut dropped = 0.0;
    for &a in &order {
        let mut r = vectors[a].clone();
        for _ in 0..2 {
            for u in &basis {
                let c: C64 = u.iter().zip(&r).map(|(x, y)| x.conj() * *y).fold(C64::ZERO, |s, z| s + z);
                for (ri, ui) in r.iter_mut().zip(u) {
                    *ri -= c * *ui;
                }
            }
        }
        let rn = norm(&r);
        let kept = rn * bounds[a] > tolerance || (top_g > 0.0 && rn * gbounds[a] > tolerance_g);
        if kept && rn > 0.0 {
            let inv = 1.0 / rn;
            basis.push(r.into_iter().map(|z| z.scale(inv)).collect());
        } else {
            if top > 0.0 {
                dropped += rn * bounds[a] / top;
            }
            if top_g > 0.0 {
                dropped_g += rn * gbounds[a] / top_g;
            }
        }
    }
    let dropped = f64::max(dropped, dropped_g);
    let coords: Vec<Vec<C64>> = vectors.iter().map(|v| basis.iter().map(|u| u.iter().zip(v).map(|(x, y)| x.conj() * *y).fold(C64::ZERO, |s, z| s + z)).collect()).collect();
    let work = Work(COMPLEX * (3 * n * n.max(1) * len) as f64);
    (basis, coords, dropped, work)
}

/// A simple union-find.
struct Groups(Vec<usize>);
impl Groups {
    fn new(n: usize) -> Groups {
        Groups((0..n).collect())
    }
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.0[r] != r {
            r = self.0[r];
        }
        self.0[x] = r;
        r
    }
    fn join(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
    /// Dense group numbers in first-seen order.
    fn numbers(&mut self) -> (Vec<u32>, u32) {
        let mut map = BTreeMap::new();
        let mut out = Vec::with_capacity(self.0.len());
        for x in 0..self.0.len() {
            let r = self.find(x);
            let next = map.len() as u32;
            out.push(*map.entry(r).or_insert(next));
        }
        (out, map.len() as u32)
    }
}

/// A jump component's key: (channel fast index n, axis, the beat relative to the channel's reference, as a slot).
type ComponentKey = ([i64; 2], u8, usize);

/// B8 (§5.6–§5.9). Precondition: `blocks` from B6 for the same atoms and frame. Guarantee: only slow pairs; every
/// table's element has its node target; the families' span truncated at rounding with the share in `dropped`.
pub(crate) fn draft_of(scene: &Scene, atoms: Arc<Atoms>, frame: &Frame, blocks: Blocks, reach: &Reach) -> (FoldPlan, Work) {
    let mut work = Work::default();
    let d = dense(&atoms);
    let at = |a: usize, i: usize, j: usize| d[a][i * STATES + j];
    let k = blocks.k.clone();
    let n = k.len();
    let mut place = vec![usize::MAX; STATES];
    for (i, &x) in k.iter().enumerate() {
        place[x] = i;
    }
    let q: Vec<usize> = (0..STATES).filter(|&x| place[x] == usize::MAX).collect();
    let mut q_place = vec![usize::MAX; STATES];
    for (i, &x) in q.iter().enumerate() {
        q_place[x] = i;
    }
    let fast = &frame.state_fast;
    let coords_n = frame.values.len();
    let mut slots = Slots::of(scene, frame);
    let value = |key: &[i32]| -> f64 { key.iter().zip(&frame.values).map(|(&c, &v)| f64::from(c) * v).sum() };
    let lab = |slots: &Slots, key: &[i32]| slots.lab_of(&frame_vector(key, coords_n));
    let [gb, gs] = &atoms.generator;
    let bound_of = |a: usize| -> f64 {
        let t = &atoms.atoms[a];
        t.scale.abs() * atoms.rest[t.factor as usize].abs().max(1.0)
    };
    // An atom's factor's gradient over its modulus bound, over the reach (1/µm; the kinematics' bounds, as the
    // residuals read them): a beam's amplitude its own, a product the sum of its beams', the tweezer's intensity 2·g_tw.
    let kinematics = crate::tables::Kinematics::of(scene, reach.kappa_escape);
    let gradient_of = |a: usize| -> f64 {
        use super::Factor;
        match atoms.factor_kinds[atoms.atoms[a].factor as usize] {
            Factor::One => 0.0,
            Factor::Intensity => kinematics.intensity_gradient(),
            Factor::Amplitude(l) | Factor::Conjugate(l) => kinematics.beam_gradient(l as usize),
            Factor::Product(l, m) => kinematics.product_gradient(&[l as usize, m as usize]),
            Factor::Tweezer => kinematics.beam_gradient(kinematics.tweezer),
        }
    };
    // ---- sums (§5.6)
    type SumKey = (u32, [i64; 2], Vec<i32>, [i64; 2], Option<u8>);
    let mut amp_map: BTreeMap<SumKey, (BTreeSet<usize>, BTreeSet<usize>)> = BTreeMap::new();
    let mut leg_map: BTreeMap<SumKey, (BTreeSet<usize>, BTreeSet<usize>)> = BTreeMap::new();
    for (xi, blk) in blocks.blocks.iter().enumerate() {
        for (ai, a) in atoms.atoms.iter().enumerate() {
            let g = lab(&slots, &a.key);
            let axis = channel_axis(a.kind);
            if axis.is_none() {
                for &col in &k {
                    if !blk.of_q && add2(sub2(a.fast, blk.part), fast[col]) == [0, 0] {
                        continue;
                    }
                    if blk.states.iter().any(|&x| at(ai, x, col) != C64::ZERO) {
                        let e = amp_map.entry((xi as u32, a.fast, g.clone(), fast[col], None)).or_default();
                        e.0.insert(ai);
                        e.1.insert(place[col]);
                    }
                }
            }
            for &row in &k {
                if blk.states.iter().any(|&x| at(ai, row, x) != C64::ZERO) {
                    let e = leg_map.entry((xi as u32, a.fast, g.clone(), fast[row], axis)).or_default();
                    e.0.insert(ai);
                    e.1.insert(place[row]);
                }
            }
        }
    }
    // ---- families (§5.7): by signature
    let mut fam_index: BTreeMap<(FamilyKind, Vec<usize>), usize> = BTreeMap::new();
    let mut families: Vec<Family> = Vec::new();
    let mut amplitudes: Vec<AmplitudeSum> = Vec::new();
    let mut amp_atoms: Vec<Vec<usize>> = Vec::new();
    let mut amp_keys: Vec<SumKey> = Vec::new();
    for (key, (set, cols)) in &amp_map {
        let sig: Vec<usize> = set.iter().copied().collect();
        let f = *fam_index.entry((FamilyKind::Amplitude, sig.clone())).or_insert_with(|| {
            families.push(empty_family(FamilyKind::Amplitude, &sig));
            families.len() - 1
        });
        let blk = &blocks.blocks[key.0 as usize];
        let columns: Vec<u32> = cols.iter().map(|&c| c as u32).collect();
        let f0 = value(&atoms.atoms[sig[0]].key);
        let energies: Vec<[f64; 2]> = columns.iter().map(|&c| {
            let x = k[c as usize];
            [gb[(x, x)].re + f0, gs[(x, x)].re]
        }).collect();
        // gap_one: min over the columns and G₀(1)'s eigenvalues of |z₀_a(1) − λ|.
        let dd = blk.states.len();
        let g1 = from_fn(dd, dd, |i, j| blk.b[i * dd + j] + blk.s[i * dd + j]);
        let gap_one = match Spectrum::of_no_kappa(&g1) {
            Ok((sp, w)) => {
                work += w;
                let mut m = f64::INFINITY;
                for e in &energies {
                    for l in &sp.eig.values {
                        m = m.min((C64::real(e[0] + e[1]) - *l).abs());
                    }
                }
                m
            }
            Err(_) => 0.0,
        };
        families[f].sums.push(amplitudes.len() as u32);
        amplitudes.push(AmplitudeSum { block: key.0, family: f as u32, class: key.1, group: 0, columns, energies, column_norms: Vec::new(), basis: Vec::new(), gap_one });
        amp_atoms.push(sig);
        amp_keys.push(key.clone());
    }
    let mut legs: Vec<LegSum> = Vec::new();
    let mut leg_keys: Vec<SumKey> = Vec::new();
    for (key, (set, rows)) in &leg_map {
        let sig: Vec<usize> = set.iter().copied().collect();
        let f = *fam_index.entry((FamilyKind::Leg, sig.clone())).or_insert_with(|| {
            families.push(empty_family(FamilyKind::Leg, &sig));
            families.len() - 1
        });
        families[f].sums.push(legs.len() as u32);
        legs.push(LegSum { block: key.0, family: f as u32, class: key.1, group: 0, rows: rows.iter().map(|&r| r as u32).collect(), channel: key.4.map(u32::from), basis: Vec::new(), row_norms: Vec::new() });
        leg_keys.push(key.clone());
    }
    // The fixed matrix of atom a on a sum, row-major.
    let amp_matrix = |a: usize, z: &AmplitudeSum| -> Vec<C64> {
        let blk = &blocks.blocks[z.block as usize];
        let mut v = Vec::with_capacity(blk.states.len() * z.columns.len());
        for &x in &blk.states {
            for &c in &z.columns {
                v.push(at(a, x, k[c as usize]));
            }
        }
        v
    };
    let leg_matrix = |a: usize, w: &LegSum| -> Vec<C64> {
        let blk = &blocks.blocks[w.block as usize];
        let mut v = Vec::with_capacity(blk.states.len() * w.rows.len());
        for &r in &w.rows {
            for &x in &blk.states {
                v.push(at(a, k[r as usize], x));
            }
        }
        v
    };
    let fro = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    // The tops over the values' bounds b_a and over the gradients' g_a = b_a·G_a alike (the span's one rule).
    let gbound_of = |a: usize| bound_of(a) * gradient_of(a);
    let z_top_with = |b: &dyn Fn(usize) -> f64| amplitudes.iter().map(|z| families[z.family as usize].atoms.iter().map(|&a| fro(&amp_matrix(a as usize, z)) * b(a as usize)).fold(0.0, larger) / z.gap_one).fold(0.0, larger);
    let w_top_with = |b: &dyn Fn(usize) -> f64| legs.iter().map(|w| families[w.family as usize].atoms.iter().map(|&a| fro(&leg_matrix(a as usize, w)) * b(a as usize)).fold(0.0, larger)).fold(0.0, larger);
    let (z_top, w_top) = (z_top_with(&bound_of), w_top_with(&bound_of));
    let (z_top_g, w_top_g) = (z_top_with(&gbound_of), w_top_with(&gbound_of));
    let mut dropped = 0.0_f64;
    for fi in 0..families.len() {
        let fam = families[fi].clone();
        let atoms_f: Vec<usize> = fam.atoms.iter().map(|&a| a as usize).collect();
        let pieces: Vec<Vec<Vec<C64>>> = atoms_f
            .iter()
            .map(|&a| fam.sums.iter().map(|&s| if fam.kind == FamilyKind::Amplitude { amp_matrix(a, &amplitudes[s as usize]) } else { leg_matrix(a, &legs[s as usize]) }).collect())
            .collect();
        let vectors: Vec<Vec<C64>> = pieces.iter().map(|p| p.concat()).collect();
        let bounds: Vec<f64> = atoms_f.iter().map(|&a| bound_of(a)).collect();
        let gbounds: Vec<f64> = atoms_f.iter().map(|&a| gbound_of(a)).collect();
        let (top, top_g) = match fam.kind {
            FamilyKind::Amplitude => {
                let least = |t: f64| fam.sums.iter().map(|&s| t * amplitudes[s as usize].gap_one).fold(f64::INFINITY, smaller);
                (least(z_top), least(z_top_g))
            }
            FamilyKind::Leg => (w_top, w_top_g),
        };
        let (basis, coords, drop_f, w) = span(&vectors, &bounds, top, (&gbounds, top_g));
        work += w;
        dropped = dropped.max(drop_f);
        let rank = basis.len();
        // Split the basis over the sums.
        let mut offset = 0;
        for &s in &fam.sums {
            let len = if fam.kind == FamilyKind::Amplitude { amp_matrix(atoms_f[0], &amplitudes[s as usize]).len() } else { leg_matrix(atoms_f[0], &legs[s as usize]).len() };
            let slice: Vec<Vec<C64>> = basis.iter().map(|u| u[offset..offset + len].to_vec()).collect();
            offset += len;
            match fam.kind {
                FamilyKind::Amplitude => {
                    let z = &mut amplitudes[s as usize];
                    let cols = z.columns.len();
                    z.column_norms = atoms_f.iter().map(|&a| {
                        let m = amp_matrix(a, z);
                        (0..cols).map(|j| m.iter().skip(j).step_by(cols).map(|x| x.norm_sqr()).sum::<f64>().sqrt()).fold(0.0, larger)
                    }).collect();
                    z.basis = slice;
                }
                FamilyKind::Leg => {
                    let wsum = &mut legs[s as usize];
                    let dd = blocks.blocks[wsum.block as usize].states.len();
                    wsum.row_norms = slice.iter().map(|u| u.chunks(dd).map(|r| r.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()).fold(0.0, larger)).collect();
                    wsum.basis = slice;
                }
            }
        }
        // Members: the distinct keys.
        let mut member_keys: Vec<Vec<i32>> = atoms_f.iter().map(|&a| atoms.atoms[a].key.clone()).collect();
        member_keys.sort();
        member_keys.dedup();
        let member: Vec<u16> = atoms_f.iter().map(|&a| member_keys.iter().position(|m| *m == atoms.atoms[a].key).unwrap() as u16).collect();
        let reference = value(&atoms.atoms[atoms_f[0]].key);
        let f = &mut families[fi];
        f.rank = rank as u8;
        f.coords = coords;
        f.shifts = atoms_f.iter().map(|&a| reference - value(&atoms.atoms[a].key)).collect();
        f.member = member;
        f.members = member_keys.len() as u16;
        f.member_keys = member_keys;
        f.reference = reference;
        f.dropped = drop_f;
    }
    // ---- pairs (§5.6) and tables (§5.8)
    let theta = |x: usize| &frame.states[x];
    let key_sum = |a: &[i32], b: &[i32]| -> Vec<i32> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    let mut tables: Vec<Table> = Vec::new();
    let mut table_jumps: Vec<Vec<(ComponentKey, u32, u32)>> = Vec::new();
    let mut jump_keys: BTreeMap<(ComponentKey, u32, u32), BTreeSet<Vec<i32>>> = BTreeMap::new();
    let mut references: BTreeMap<[i64; 2], Vec<i64>> = BTreeMap::new();
    let n2 = n * n;
    for (zi, z) in amplitudes.iter().enumerate() {
        let zkey = &atoms.atoms[amp_atoms[zi][0]].key;
        let zf = &families[z.family as usize];
        for (wi, w) in legs.iter().enumerate() {
            if w.block != z.block {
                continue;
            }
            let wkey = &atoms.atoms[families[w.family as usize].atoms[0] as usize].key;
            let total = key_sum(wkey, zkey);
            let nidx = sub2(add2(w.class, z.class), sub2(leg_keys[wi].3, amp_keys[zi].3));
            let mut t = Table { target: TableTarget::Generator, leg: Some(wi as u32), amplitude: zi as u32, rows: w.rows.len() as u32, cols: z.columns.len() as u32, segment: 0, offset: 0, group: 0, place: Vec::new(), conjugate_place: Vec::new() };
            let mut jumps = Vec::new();
            match w.channel {
                None => {
                    if nidx != [0, 0] {
                        continue;
                    }
                    for &b in &w.rows {
                        for &a in &z.columns {
                            let (sb, sa) = (k[b as usize], k[a as usize]);
                            let s = slots.slot(&total, theta(sb), theta(sa));
                            let minus: Vec<i32> = total.iter().map(|x| -x).collect();
                            let c = slots.slot(&minus, theta(sa), theta(sb));
                            t.place.push((s * n2 + b as usize * n + a as usize) as u32);
                            t.conjugate_place.push((c * n2 + a as usize * n + b as usize) as u32);
                        }
                    }
                }
                Some(axis) => {
                    t.target = TableTarget::Jump;
                    for &b in &w.rows {
                        for &a in &z.columns {
                            let (sb, sa) = (k[b as usize], k[a as usize]);
                            let v = Slots::beat(&total, theta(sb), theta(sa));
                            let reference = references.entry(nidx).or_insert_with(|| v.clone()).clone();
                            let rel: Vec<i64> = v.iter().zip(&reference).map(|(x, y)| x - y).collect();
                            let slot = slots.slot_of_vector(&rel);
                            let ck = (nidx, axis as u8, slot);
                            jumps.push((ck, sb as u32, sa as u32));
                            let e = jump_keys.entry((ck, sb as u32, sa as u32)).or_default();
                            for m in &zf.member_keys {
                                e.insert(key_sum(wkey, m));
                            }
                        }
                    }
                }
            }
            tables.push(t);
            table_jumps.push(jumps);
        }
        // The lift (Q blocks).
        let blk = &blocks.blocks[z.block as usize];
        if blk.of_q {
            let mut t = Table { target: TableTarget::Lift, leg: None, amplitude: zi as u32, rows: blk.states.len() as u32, cols: z.columns.len() as u32, segment: 0, offset: 0, group: 0, place: Vec::new(), conjugate_place: Vec::new() };
            for &x in &blk.states {
                for &a in &z.columns {
                    t.place.push((q_place[x] * n + a as usize) as u32);
                }
            }
            tables.push(t);
            table_jumps.push(Vec::new());
        }
    }
    // ---- direct terms (§5.9)
    type DirectKey = (u8, Vec<i32>, Option<(u8, [i64; 2])>);
    let mut direct_map: BTreeMap<DirectKey, (BTreeSet<usize>, BTreeSet<(usize, usize)>)> = BTreeMap::new();
    for (ai, a) in atoms.atoms.iter().enumerate() {
        let axis = channel_axis(a.kind);
        for &sb in &k {
            for &sa in &k {
                if at(ai, sb, sa) == C64::ZERO {
                    continue;
                }
                let nidx = add2(sub2(a.fast, fast[sb]), fast[sa]);
                let key = match axis {
                    None if nidx != [0, 0] => continue,
                    None => (0u8, a.key.clone(), None),
                    Some(x) => (1u8, a.key.clone(), Some((x, nidx))),
                };
                let e = direct_map.entry(key).or_default();
                e.0.insert(ai);
                e.1.insert((sb, sa));
            }
        }
    }
    // The outputs by where they land (【计划 N l.185、l.846】【判定 第十三轮】): each (atom, entry) of a key's output
    // takes its node place's slot -- H by (slot), a channel by its component (fast index, axis, slot) --, resolved in
    // the keys' order (the channels' reference beats as before); the atoms of every key landing on one (slot) or one
    // component make one output, spanned together.
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum Landing {
        H(usize),
        Jump(ComponentKey),
    }
    let mut landed: BTreeMap<Landing, (BTreeSet<usize>, BTreeSet<(usize, usize)>)> = BTreeMap::new();
    let mut landing_of: BTreeMap<(usize, usize, usize), Landing> = BTreeMap::new();
    for ((_, key, ch), (set, entries)) in &direct_map {
        for &(sb, sa) in entries {
            let l = match ch {
                None => Landing::H(slots.slot(key, theta(sb), theta(sa))),
                Some((axis, nidx)) => {
                    let v = Slots::beat(key, theta(sb), theta(sa));
                    let reference = references.entry(*nidx).or_insert_with(|| v.clone()).clone();
                    let rel: Vec<i64> = v.iter().zip(&reference).map(|(x, y)| x - y).collect();
                    let ck = (*nidx, *axis, slots.slot_of_vector(&rel));
                    jump_keys.entry((ck, sb as u32, sa as u32)).or_default().insert(key.clone());
                    Landing::Jump(ck)
                }
            };
            let e = landed.entry(l).or_default();
            e.1.insert((sb, sa));
            for &ai in set {
                if at(ai, sb, sa) != C64::ZERO {
                    e.0.insert(ai);
                    landing_of.insert((ai, sb, sa), l);
                }
            }
        }
    }
    let mut directs: Vec<Direct> = Vec::new();
    let mut direct_jumps: Vec<Vec<(ComponentKey, u32, u32)>> = Vec::new();
    for (l, (set, entries)) in &landed {
        let list: Vec<usize> = set.iter().copied().collect();
        let entries: Vec<(usize, usize)> = entries.iter().copied().collect();
        // An atom's vector over the output's entries: its value where it lands here, zero where it lands elsewhere.
        let vectors: Vec<Vec<C64>> = list
            .iter()
            .map(|&a| entries.iter().map(|&(b, c)| if landing_of.get(&(a, b, c)) == Some(l) { at(a, b, c) } else { C64::ZERO }).collect())
            .collect();
        let bounds: Vec<f64> = list.iter().map(|&a| bound_of(a)).collect();
        let top = vectors.iter().zip(&bounds).map(|(v, b)| fro(v) * b).fold(0.0, larger);
        // The gradients' bounds alike: the node writes Σ_a ∇x_a·v_a with the same coordinates (§5.9).
        let gbounds: Vec<f64> = list.iter().map(|&a| bound_of(a) * gradient_of(a)).collect();
        let top_g = vectors.iter().zip(&gbounds).map(|(v, g)| fro(v) * g).fold(0.0, larger);
        let (basis, coords, drop_d, w) = span(&vectors, &bounds, top, (&gbounds, top_g));
        work += w;
        dropped = dropped.max(drop_d);
        let target = if matches!(l, Landing::H(_)) { TableTarget::Generator } else { TableTarget::Jump };
        let mut dct = Direct { target, atoms: list.iter().map(|&a| a as u32).collect(), coords, basis, places: Vec::new(), conjugate_places: Vec::new(), group: 0 };
        let mut jumps = Vec::new();
        for &(sb, sa) in &entries {
            match l {
                Landing::H(s) => dct.places.push((s * n2 + place[sb] * n + place[sa]) as u32),
                Landing::Jump(ck) => jumps.push((*ck, sb as u32, sa as u32)),
            }
        }
        directs.push(dct);
        direct_jumps.push(jumps);
    }
    // ---- the jump elements, component by component (class → axis → component)
    let mut jump_index: BTreeMap<(ComponentKey, u32, u32), u32> = BTreeMap::new();
    let mut jump_elements = Vec::new();
    for ((ck, b, a), keys) in &jump_keys {
        jump_index.insert((*ck, *b, *a), jump_elements.len() as u32);
        let f = value(keys.iter().next().unwrap());
        let rest_frequency = photon_frequency(&atoms.energies, atoms.carrier, *b as usize, *a as usize, f, 0.0);
        let mean = |kappa: &[f64; 3]| keys.iter().map(|key| scene.doppler(key, kappa)).sum::<f64>() / keys.len() as f64;
        let b0 = mean(&[0.0; 3]);
        let doppler = [mean(&[1.0, 0.0, 0.0]) - b0, mean(&[0.0, 1.0, 0.0]) - b0, mean(&[0.0, 0.0, 1.0]) - b0, b0];
        jump_elements.push(JumpElement { b: *b, a: *a, rest_frequency, keys: keys.iter().cloned().collect(), channel: ck.0, axis: ck.1, slot: ck.2 as u32, doppler, members: keys.iter().map(|k| super::fold_plan::doppler_terms(scene, k)).collect() });
    }
    for (t, js) in tables.iter_mut().zip(&table_jumps) {
        if t.target == TableTarget::Jump {
            t.place = js.iter().map(|j| jump_index[j]).collect();
        }
    }
    for (dct, js) in directs.iter_mut().zip(&direct_jumps) {
        if dct.target == TableTarget::Jump {
            dct.places = js.iter().map(|j| jump_index[j]).collect();
        }
    }
    // ---- groups (§5.9): outputs on one node position
    let (h_groups, jump_groups, lift_groups) = group_outputs(&mut tables, &mut directs);
    // ---- segments (§5.8): (target, leg family, amplitude family)
    let mut seg_index: BTreeMap<(u8, Option<u32>, u32), usize> = BTreeMap::new();
    let mut segments: Vec<SegmentShape> = Vec::new();
    for (ti, t) in tables.iter_mut().enumerate() {
        let wf = t.leg.map(|w| legs[w as usize].family);
        let zf = amplitudes[t.amplitude as usize].family;
        let tk = match t.target {
            TableTarget::Generator => 0u8,
            TableTarget::Jump => 1,
            TableTarget::Lift => 2,
        };
        let si = *seg_index.entry((tk, wf, zf)).or_insert_with(|| {
            let hermitian_half = t.target == TableTarget::Generator && wf.is_some_and(|w| adjoint_families(&atoms, &families[w as usize], &families[zf as usize]));
            segments.push(SegmentShape { leg_family: wf, amplitude_family: zf, target: t.target, tables: Vec::new(), elements: 0, padded: 0, hermitian_half });
            segments.len() - 1
        });
        let s = &mut segments[si];
        t.segment = si as u32;
        t.offset = s.elements;
        s.elements += t.rows * t.cols;
        s.tables.push(ti as u32);
    }
    for s in &mut segments {
        s.padded = s.elements.div_ceil(4) * 4;
    }
    let frame_diagonal: Vec<f64> = k.iter().map(|&x| -slots.value_of(&frame.states[x])).collect();
    let beats: Vec<Beat> = (0..slots.keys.len()).map(|k| Beat { coordinates: slots.keys[k].clone(), value: slots.values_of[k], wave: slots.waves[k] }).collect();
    let mut parts: Vec<[i64; 2]> = blocks.blocks.iter().filter(|b| !b.of_q).map(|b| b.part).collect();
    parts.sort_unstable();
    parts.dedup();
    let plan = FoldPlan {
        uid: Default::default(),
        atoms,
        blocks: blocks.blocks,
        k,
        amplitudes,
        legs,
        families,
        tables,
        segments,
        directs,
        jump_elements,
        beats,
        channels: vec![0, 1, 2],
        parts,
        h_groups,
        jump_groups,
        lift_groups,
        frame_diagonal,
        q,
        dropped,
    };
    (plan, work)
}

fn empty_family(kind: FamilyKind, sig: &[usize]) -> Family {
    Family { kind, sums: Vec::new(), atoms: sig.iter().map(|&a| a as u32).collect(), rank: 0, coords: Vec::new(), shifts: Vec::new(), member: Vec::new(), members: 0, member_keys: Vec::new(), reference: 0.0, dropped: 0.0 }
}

/// Whether a leg family is the adjoint of an amplitude family of one carrier (§5.8 the Hermitian half): every leg atom
/// the adjoint of an amplitude atom and back.
fn adjoint_families(atoms: &Atoms, w: &Family, z: &Family) -> bool {
    let partner = |k: AtomKind| match k {
        AtomKind::Coupling { beam } => Some(AtomKind::Adjoint { beam }),
        AtomKind::Adjoint { beam } => Some(AtomKind::Coupling { beam }),
        _ => None,
    };
    let zk: BTreeSet<String> = z.atoms.iter().map(|&a| format!("{:?}", atoms.atoms[a as usize].kind)).collect();
    let wk: Vec<Option<AtomKind>> = w.atoms.iter().map(|&a| partner(atoms.atoms[a as usize].kind)).collect();
    w.atoms.len() == z.atoms.len() && wk.iter().all(|p| p.is_some_and(|p| zk.contains(&format!("{p:?}"))))
}

/// The groups of the outputs: H tables and directs by shared places, jumps by shared elements, lifts by places.
fn group_outputs(tables: &mut [Table], directs: &mut [Direct]) -> (u32, u32, u32) {
    let mut out = [0u32; 3];
    for (kind, target) in [TableTarget::Generator, TableTarget::Jump, TableTarget::Lift].into_iter().enumerate() {
        let ti: Vec<usize> = (0..tables.len()).filter(|&i| tables[i].target == target).collect();
        let di: Vec<usize> = (0..directs.len()).filter(|&i| directs[i].target == target).collect();
        let mut g = Groups::new(ti.len() + di.len());
        let mut owner: BTreeMap<u32, usize> = BTreeMap::new();
        let mut visit = |g: &mut Groups, item: usize, places: &[u32]| {
            for &p in places {
                match owner.get(&p) {
                    Some(&o) => g.join(o, item),
                    None => {
                        owner.insert(p, item);
                    }
                }
            }
        };
        for (i, &t) in ti.iter().enumerate() {
            let mut p = tables[t].place.clone();
            p.extend_from_slice(&tables[t].conjugate_place);
            visit(&mut g, i, &p);
        }
        for (i, &dx) in di.iter().enumerate() {
            visit(&mut g, ti.len() + i, &directs[dx].places.clone());
        }
        let (numbers, count) = g.numbers();
        for (i, &t) in ti.iter().enumerate() {
            tables[t].group = numbers[i];
        }
        for (i, &dx) in di.iter().enumerate() {
            directs[dx].group = numbers[ti.len() + i];
        }
        out[kind] = count;
    }
    (out[0], out[1], out[2])
}
